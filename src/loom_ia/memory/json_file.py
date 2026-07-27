from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

from loguru import logger

from loom_ia.memory.base import to_jsonable

# Suffixe des fichiers mis en quarantaine. Volontairement PAS ".json" :
# sinon sessions() les remonterait comme des sessions fantômes.
CORRUPT_SUFFIX = ".corrupt"


class JsonFileStore:
    """Un fichier JSON par session, dans un dossier.

    - Le nom de fichier est le `session_id` encodé (quote), donc réversible :
      `sessions()` peut le retrouver. Aucun caractère dangereux ne fuite vers
      le système de fichiers.
    - Écriture ATOMIQUE (temporaire unique + `os.replace`), précédée d'un
      `fsync` : ni fichier à moitié écrit, ni fichier de taille nulle après
      une coupure. Le temporaire porte un nom unique (`mkstemp`) pour que
      deux processus partageant le dossier ne se marchent pas dessus — le
      verrou `_locks` ne protège que dans un processus.
    - Lecture TOLÉRANTE : fichier absent, vide et corrompu sont trois cas
      distincts. Le corrompu est mis en quarantaine plutôt qu'écrasé au
      prochain append.
    - I/O déportées dans un thread (`asyncio.to_thread`) pour ne pas bloquer
      la boucle asyncio ; un verrou par session sérialise les écritures.
      `load()` n'a pas besoin du verrou : le `replace` étant atomique, une
      lecture concurrente voit soit l'ancien fichier, soit le nouveau.
    """

    def __init__(self, path: str | Path) -> None:
        self._dir = Path(path).expanduser()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        logger.info("Mémoire JSON dans {}", self._dir)

    def _file(self, session_id: str) -> Path:
        return self._dir / f"{quote(session_id, safe='')}.json"

    def _quarantine(self, path: Path) -> Path:
        """Écarte un fichier illisible sans le détruire, sous un nom non globbé."""
        target = path.with_name(f"{path.name}{CORRUPT_SUFFIX}.{int(time.time())}")
        path.replace(target)
        return target

    def _read(self, session_id: str) -> list[dict[str, Any]]:
        """Lit l'historique d'une session.

        Retourne toujours une liste. Les trois cas d'échec sont distingués :
        absent (nominal), vide (anormal mais sans perte), corrompu (préservé).
        """
        path = self._file(session_id)

        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            # Session neuve : cas nominal, pas une erreur.
            logger.debug("Mémoire {} inexistante — nouvelle session", path.name)
            return []
        except OSError as exc:
            # Droits, disque, chemin invalide… on ne peut rien réparer ici,
            # mais il ne faut SURTOUT pas retourner [] : l'append écraserait.
            logger.error("Mémoire {} illisible ({})", path.name, exc)
            raise

        if not raw.strip():
            logger.warning("Mémoire {} vide — historique réinitialisé", path.name)
            return []

        try:
            data: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            target = self._quarantine(path)
            logger.error(
                "Mémoire {} corrompue ({}) — mise en quarantaine dans {}",
                path.name,
                exc,
                target.name,
            )
            return []

        if not isinstance(data, list):
            target = self._quarantine(path)
            logger.error(
                "Mémoire {} : liste attendue, {} trouvé — mise en quarantaine dans {}",
                path.name,
                type(data).__name__,
                target.name,
            )
            return []

        logger.debug("Mémoire {} lue ({} message(s))", path.name, len(data))
        return data

    def _write(self, session_id: str, history: list[dict[str, Any]]) -> None:
        """Écrit l'historique. Le fichier existant n'est remplacé qu'en cas de succès."""
        path = self._file(session_id)

        # Sérialiser avant toute I/O : une erreur ici laisse le fichier intact.
        # default=str évite qu'un objet exotique fasse échouer tout le run.
        payload = json.dumps(history, ensure_ascii=False, default=str)

        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

        logger.debug(
            "Mémoire {} écrite ({} message(s), {} octets)",
            path.name,
            len(history),
            len(payload),
        )

    def _append_sync(self, session_id: str, norm: list[dict[str, Any]]) -> None:
        history = self._read(session_id)
        history.extend(norm)
        self._write(session_id, history)

    async def load(self, session_id: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._read, session_id)

    async def append(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        norm = to_jsonable(list(messages))
        async with self._locks[session_id]:
            await asyncio.to_thread(self._append_sync, session_id, norm)

    async def clear(self, session_id: str) -> None:
        async with self._locks[session_id]:
            await asyncio.to_thread(self._file(session_id).unlink, True)
        # Le verrou n'a plus d'objet : sans ça, _locks croît indéfiniment
        # sur un service long-vivant qui voit beaucoup de sessions.
        self._locks.pop(session_id, None)

    async def sessions(self) -> list[str]:
        # glob = I/O disque : déporté dans un thread comme les autres accès.
        # Les fichiers de quarantaine ne se terminent pas par .json et sont
        # donc naturellement exclus.
        return await asyncio.to_thread(
            lambda: [unquote(p.stem) for p in self._dir.glob("*.json")]
        )

    async def aclose(self) -> None:
        """Rien à fermer (I/O synchrones ponctuelles)."""
        

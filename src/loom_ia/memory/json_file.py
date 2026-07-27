from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote, unquote

from loguru import logger

from loom_ia.memory.base import to_jsonable


class JsonFileStore:
    """Un fichier JSON par session, dans un dossier.

    - Le nom de fichier est le `session_id` encodé (quote), donc réversible :
      `sessions()` peut le retrouver. Aucun caractère dangereux ne fuite vers
      le système de fichiers.
    - Écriture ATOMIQUE (fichier temporaire puis rename) : jamais de fichier à
      moitié écrit si le process meurt en plein flush.
    - I/O déportées dans un thread (`asyncio.to_thread`) pour ne pas bloquer la
      boucle asyncio ; un verrou par session sérialise les écritures.
    """

    def __init__(self, path: str | Path) -> None:
        self._dir = Path(path).expanduser()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        logger.info("Mémoire JSON dans {}", self._dir)

    def _file(self, session_id: str) -> Path:
        return self._dir / f"{quote(session_id, safe='')}.json"

    def _read(self, session_id: str) -> list[dict]:
        f = self._file(session_id)
        if not f.is_file():
            return []
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("Lecture mémoire {} échouée : {}", f.name, exc)
            return []

    def _write(self, session_id: str, history: list[dict]) -> None:
        f = self._file(session_id)
        tmp = f.parent / (f.name + ".tmp")
        tmp.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)  # rename atomique sur le même volume

    def _append_sync(self, session_id: str, norm: list[dict]) -> None:
        history = self._read(session_id)
        history.extend(norm)
        self._write(session_id, history)

    async def load(self, session_id: str) -> list[dict]:
        return await asyncio.to_thread(self._read, session_id)

    async def append(self, session_id: str, messages: list[dict]) -> None:
        norm = to_jsonable(list(messages))
        async with self._locks[session_id]:
            await asyncio.to_thread(self._append_sync, session_id, norm)

    async def clear(self, session_id: str) -> None:
        async with self._locks[session_id]:
            await asyncio.to_thread(self._file(session_id).unlink, True)

    async def sessions(self) -> list[str]:
        # glob = I/O disque : déporté dans un thread comme les autres accès.
        return await asyncio.to_thread(
            lambda: [unquote(p.stem) for p in self._dir.glob("*.json")]
        )

    async def aclose(self) -> None:
        """Rien à fermer (I/O synchrones ponctuelles)."""

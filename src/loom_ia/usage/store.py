from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import quote

from loguru import logger

from loom_ia.usage.base import Usage
from loom_ia.usage.ledger import Entry


@runtime_checkable
class UsageStore(Protocol):
    """Cumul de consommation par session, persisté entre les runs.

    Séparé du MemoryStore, alors que les deux sont indexés par session_id :
    la mémoire est REJOUÉE à chaque tour (elle repart dans le prompt), les
    compteurs ne le sont jamais. Les mélanger ferait payer des tokens pour
    transporter des chiffres de facturation, et empêcherait de purger une
    conversation sans perdre sa comptabilité.
    """

    async def load(self, session_id: str) -> Entry: ...
    async def add(self, session_id: str, usage: Usage, cost: float) -> None: ...
    async def aclose(self) -> None: ...


class InMemoryUsageStore:
    """Cumul en RAM. Défaut : suffisant pour un process unique et un plafond
    de session valable le temps de vie de l'agent."""

    def __init__(self) -> None:
        self._data: dict[str, Entry] = defaultdict(Entry)

    async def load(self, session_id: str) -> Entry:
        """Renvoie une COPIE du cumul, jamais l'objet stocké.

        Entry est mutable et `add()` l'incremente en place. Rendre la
        reference vive ferait grandir retroactivement le `session_before` du
        registre au moment ou le run ecrit son propre total : la consommation
        du run courant serait comptee DEUX FOIS dans `session_total`.
        Meme discipline que InMemoryStore.load pour l'historique — un backend
        RAM doit se comporter comme un backend persistant, qui lui ne peut
        pas partager de reference.

        `Usage` etant frozen, seul l'Entry a besoin d'etre copie.
        """
        entry = self._data.get(session_id)
        return Entry(usage=entry.usage, cost=entry.cost) if entry else Entry()

    async def add(self, session_id: str, usage: Usage, cost: float) -> None:
        self._data[session_id].add(usage, cost)

    async def aclose(self) -> None:
        return None


class JsonUsageStore:
    """Un fichier JSON par session, même contrat que JsonFileStore.

    Écriture atomique (.tmp + replace), I/O en thread, verrou par session.
    Un plafond de coût par session n'a de valeur que s'il survit au
    redémarrage du process : sinon il suffit d'un déploiement pour le
    remettre à zéro.
    """

    def __init__(self, path: str | Path) -> None:
        self._dir = Path(path).expanduser()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        logger.info("Compteurs d'usage dans {}", self._dir)

    def _file(self, session_id: str) -> Path:
        return self._dir / f"{quote(session_id, safe='')}.usage.json"

    def _read(self, session_id: str) -> Entry:
        path = self._file(session_id)
        if not path.is_file():
            return Entry()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            usage = data.get("usage", {})
            return Entry(
                usage=Usage(
                    input=usage.get("input", 0),
                    output=usage.get("output", 0),
                    cache_read=usage.get("cache_read", 0),
                    cache_write=usage.get("cache_write", 0),
                    reasoning=usage.get("reasoning", 0),
                    calls=usage.get("calls", 0),
                    estimated=usage.get("estimated", False),
                ),
                cost=float(data.get("cost_usd", 0.0)),
            )
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            # Compteur illisible => on repart de zéro plutôt que de faire
            # échouer le run. Même arbitrage que pour la mémoire : un fichier
            # corrompu ne doit pas rendre une session inutilisable. Le
            # plafond de session est temporairement relâché, c'est le moindre
            # mal, et le log garde la trace.
            logger.error("Compteur d'usage {} illisible : {}", path.name, exc)
            return Entry()

    def _write(self, session_id: str, entry: Entry) -> None:
        path = self._file(session_id)
        tmp = path.parent / (path.name + ".tmp")
        payload = {
            "session_id": session_id,
            "usage": entry.usage.as_dict(),
            "cost_usd": round(entry.cost, 6),
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    async def load(self, session_id: str) -> Entry:
        async with self._locks[session_id]:
            return await asyncio.to_thread(self._read, session_id)

    async def add(self, session_id: str, usage: Usage, cost: float) -> None:
        # Lecture-modification-écriture SOUS VERROU : deux run() concurrents
        # sur la même session se marcheraient dessus, et le perdant verrait
        # sa consommation disparaître du cumul — donc du plafond.
        async with self._locks[session_id]:
            entry = await asyncio.to_thread(self._read, session_id)
            entry.add(usage, cost)
            await asyncio.to_thread(self._write, session_id, entry)

    async def aclose(self) -> None:
        return None


def build_usage_store(cfg) -> UsageStore:
    """Construit le store depuis le bloc `usage` de settings.json."""
    if cfg is None or cfg.backend == "memory":
        return InMemoryUsageStore()
    if cfg.backend == "json":
        if not cfg.path:
            raise ValueError("usage.backend='json' requiert 'path'")
        return JsonUsageStore(cfg.path)
    raise ValueError(f"Backend d'usage inconnu : {cfg.backend!r}")

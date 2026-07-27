from __future__ import annotations

import asyncio
import copy

from loom_ia.memory.base import to_jsonable


class InMemoryStore:
    """Historique volatile, en RAM. Perdu à l'arrêt du process.

    Parfait pour les tests et le développement. Satisfait `MemoryStore` par
    structure (pas d'héritage nécessaire).
    """

    def __init__(self) -> None:
        self._data: dict[str, list[dict]] = {}
        self._lock = asyncio.Lock()

    async def load(self, session_id: str) -> list[dict]:
        async with self._lock:
            # Copie défensive PROFONDE : une copie superficielle partagerait
            # les listes/dicts imbriqués (content, blocs...) avec l'appelant.
            # Les données sont du JSON pur (to_jsonable), deepcopy est sûr.
            return copy.deepcopy(self._data.get(session_id, []))

    async def append(self, session_id: str, messages: list[dict]) -> None:
        norm = to_jsonable(list(messages))
        async with self._lock:
            self._data.setdefault(session_id, []).extend(norm)

    async def clear(self, session_id: str) -> None:
        async with self._lock:
            self._data.pop(session_id, None)

    async def sessions(self) -> list[str]:
        async with self._lock:
            return list(self._data)

    async def aclose(self) -> None:
        """Rien à fermer."""

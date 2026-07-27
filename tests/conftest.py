"""Configuration pytest commune.

- Ajoute src/ au sys.path : la suite tourne même sans installation préalable
  du package (avec `uv sync`, l'insertion est simplement inoffensive).
- Exécute nativement les tests `async def` via asyncio.run : AUCUNE dépendance
  à pytest-asyncio. Chaque test async tourne dans une boucle neuve et isolée.
- Coupe le sink loguru par défaut pour garder la sortie pytest lisible.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:  # sortie de test propre ; sans effet si loguru est stubbé/absent
    from loguru import logger

    logger.remove()
except Exception:
    pass


def pytest_pyfunc_call(pyfuncitem):
    """Exécute les coroutines de test via asyncio.run (pas de plugin requis)."""
    fn = pyfuncitem.obj
    if inspect.iscoroutinefunction(fn):
        kwargs = {
            name: pyfuncitem.funcargs[name]
            for name in pyfuncitem._fixtureinfo.argnames
        }
        asyncio.run(fn(**kwargs))
        return True
    return None

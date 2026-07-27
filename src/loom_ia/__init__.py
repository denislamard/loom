"""loom-ia — harness d'agents IA multi-modèles, outillés, avec mémoire.

Point d'entrée public du package :

    from loom_ia import Agent, Image, FunctionTool

Les exports sont PARESSEUX (PEP 562) : `import loom_ia` ne tire pas les SDK
anthropic/openai/mcp tant qu'on n'accède pas aux symboles — cohérent avec la
philosophie d'imports différés du reste du package (Firestore, transports
MCP http/sse). Le bloc TYPE_CHECKING garde l'autocomplétion et Pyright.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loom_ia.agent import Agent
    from loom_ia.llm import Image
    from loom_ia.tools import FunctionTool

__version__ = "0.1.0"

__all__ = ["Agent", "Image", "FunctionTool", "__version__"]

_LAZY = {
    "Agent": ("loom_ia.agent", "Agent"),
    "Image": ("loom_ia.llm", "Image"),
    "FunctionTool": ("loom_ia.tools", "FunctionTool"),
}


def __getattr__(name: str):
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'loom_ia' has no attribute {name!r}") from None
    from importlib import import_module

    return getattr(import_module(module_name), attr)

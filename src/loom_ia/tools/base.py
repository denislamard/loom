from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from loom_ia.llm.base import Image, LLMProvider


@runtime_checkable
class ToolContext(Protocol):
    """Ce dont un tool a besoin du harness pour s'executer.

    L'Agent satisfait ce protocole (provider_by_id + images). On passe un
    contexte plutot qu'une reference a l'Agent pour eviter les imports
    circulaires et garder les tools decouples.
    """

    def provider_by_id(self, llm_id: str) -> LLMProvider: ...

    @property
    def images(self) -> list[Image]:
        """Images envoyees a l'agent pour le tour courant (peut etre vide)."""
        ...


class Tool(ABC):
    """Ce que le LLM principal voit d'un tool : nom, description, schema.

    La MANIERE de l'executer est propre a chaque sous-classe (code Python,
    delegation a un LLM specialise, appel MCP...). Le principal ne fait
    aucune difference : pour lui, tous les tools ont la meme forme.
    """

    name: str
    description: str
    input_schema: dict

    @abstractmethod
    async def run(self, ctx: ToolContext, **params: Any) -> str:
        """Execute le tool avec les arguments choisis par le LLM et renvoie
        un resultat textuel (destine a repartir en tool_result)."""

    def to_spec(self) -> dict:
        """Representation neutre exposee au LLM principal.

        (La conversion vers le format exact d'un provider - Anthropic vs
        OpenAI - se fera au niveau du provider.)
        """
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

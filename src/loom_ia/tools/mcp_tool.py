from __future__ import annotations

from typing import Any, Protocol

from loom_ia.tools.base import Tool, ToolContext


class MCPCaller(Protocol):
    """Ce dont un MCPTool a besoin : appeler un tool par son nom."""

    async def call_tool(self, name: str, arguments: dict) -> str: ...


class MCPTool(Tool):
    """Tool de TRAITEMENT fourni par un serveur MCP.

    Decouvert dynamiquement via le client MCP. Son execution delegue au
    serveur (recherche, fichiers, base de donnees...). Vu du LLM principal,
    c'est un tool comme un autre.
    """

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict,
        caller: MCPCaller,
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self._caller = caller

    async def run(self, ctx: ToolContext, **params: Any) -> str:
        # ctx inutilise : un MCPTool ne route vers aucun role LLM.
        return await self._caller.call_tool(self.name, params)

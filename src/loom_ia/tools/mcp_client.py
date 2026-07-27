from __future__ import annotations

import sys
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from loom_ia.tools.mcp_tool import MCPTool

if TYPE_CHECKING:
    from loom_ia.utils.settings import MCPServerConfig


class MCPClient:
    """Client multi-serveurs MCP.

    Se connecte aux serveurs configures, agrege leurs tools et route les
    appels vers le bon serveur. A utiliser comme context manager async :

        async with MCPClient(settings.mcp) as mcp:
            tools = mcp.tools
            result = await mcp.call_tool("web_search", {"query": "..."})
    """

    def __init__(self, servers: list[MCPServerConfig]) -> None:
        self._servers = servers
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}  # nom serveur -> session
        self._tool_session: dict[str, ClientSession] = {}  # nom tool -> session
        self._tools: list[MCPTool] = []

    @property
    def tools(self) -> list[MCPTool]:
        """Tous les tools MCP decouverts, prets a etre exposes au LLM."""
        return self._tools

    async def connect(self) -> None:
        """Ouvre les sessions et decouvre les tools de chaque serveur."""
        for srv in self._servers:
            try:
                session = await self._open(srv)
                await session.initialize()
            except Exception as exc:  # un serveur KO ne doit pas tout bloquer
                logger.error("Connexion MCP échouée pour {} : {}", srv.name, exc)
                continue

            self._sessions[srv.name] = session
            listed = await session.list_tools()
            for t in listed.tools:
                if t.name in self._tool_session:
                    logger.warning(
                        "Tool MCP {!r} en double (serveur {}), ignoré", t.name, srv.name
                    )
                    continue
                self._tool_session[t.name] = session
                self._tools.append(
                    MCPTool(
                        name=t.name,
                        description=t.description or "",
                        input_schema=t.inputSchema,
                        caller=self,
                    )
                )
            logger.info("Serveur MCP {} : {} tool(s)", srv.name, len(listed.tools))

    async def _open(self, srv: MCPServerConfig) -> ClientSession:
        if srv.transport == "stdio":
            # "python" est remplace par l'interpreteur COURANT : garantit que
            # les serveurs internes tournent dans le meme venv que l'agent
            # (l'env du sous-processus MCP est assaini, PATH peu fiable).
            command = srv.stdio_command
            if command in ("python", "python3"):
                command = sys.executable
            params = StdioServerParameters(
                command=command, args=srv.args, env=srv.env or None
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        elif srv.transport == "http":
            from mcp.client.streamable_http import streamablehttp_client

            read, write, _ = await self._stack.enter_async_context(
                streamablehttp_client(srv.endpoint_url)
            )
        else:  # sse
            from mcp.client.sse import sse_client

            read, write = await self._stack.enter_async_context(
                sse_client(srv.endpoint_url)
            )

        return await self._stack.enter_async_context(ClientSession(read, write))

    async def call_tool(self, name: str, arguments: dict) -> str:
        """Appelle un tool MCP et renvoie son resultat en texte."""
        session = self._tool_session.get(name)
        if session is None:
            raise KeyError(f"Tool MCP inconnu : {name!r}")

        result = await session.call_tool(name, arguments)

        # isinstance plutot que getattr(block, "type") == "text" : le SDK
        # renvoie une UNION (TextContent | ImageContent | EmbeddedResource...),
        # et une comparaison de chaine est un test d'execution que le
        # verificateur de types ne peut pas suivre — `block.text` reste donc
        # invalide sur les autres variantes. isinstance narrowe reellement, et
        # s'appuie sur le type du protocole plutot que sur une convention de
        # nommage.
        blocks = [b for b in result.content if isinstance(b, TextContent)]
        text = "\n".join(b.text for b in blocks)

        # Resultat NON textuel uniquement (image, ressource embarquee) : la
        # chaine renvoyee serait vide, et l'orchestrateur recevrait un
        # tool_result sans contenu — sans rien pour l'expliquer. On ne change
        # pas le comportement (le harness ne transporte que du texte), mais on
        # le rend diagnosticable.
        if result.content and not blocks:
            kinds = sorted({type(b).__name__ for b in result.content})
            logger.warning(
                "Tool MCP {!r} : aucun contenu textuel dans le resultat "
                "(types recus : {}) — resultat vide renvoye au LLM",
                name,
                ", ".join(kinds),
            )

        if result.isError:
            raise RuntimeError(f"Tool MCP {name!r} a échoué : {text}")
        return text

    async def aclose(self) -> None:
        """Ferme toutes les sessions MCP et réinitialise l'état : le client
        peut être reconnecté (nouvel appel à connect()) après fermeture.

        Contrainte anyio (transports stdio) : connect() et aclose() doivent
        s'exécuter dans la MÊME tâche asyncio, sinon la sortie des cancel
        scopes lève RuntimeError. C'est garanti par `async with` ; attention
        si le client est piloté manuellement depuis plusieurs tâches.
        """
        await self._stack.aclose()
        self._stack = AsyncExitStack()
        self._sessions.clear()
        self._tool_session.clear()
        self._tools = []

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

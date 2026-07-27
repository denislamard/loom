"""Tests du client MCP multi-serveurs (sessions factices, aucun transport)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from mcp.types import ImageContent, TextContent

from loom_ia.tools.mcp_client import MCPClient
from loom_ia.tools.mcp_tool import MCPTool


def tool_def(name: str, description: str | None = "d") -> SimpleNamespace:
    return SimpleNamespace(
        name=name, description=description, inputSchema={"type": "object"}
    )


class FakeSession:
    def __init__(self, tools, reply: str = "42", is_error: bool = False):
        self._tools = tools
        self._reply = reply
        self._is_error = is_error
        self.initialized = False
        self.calls: list[tuple] = []

    async def initialize(self):
        self.initialized = True

    async def list_tools(self):
        return SimpleNamespace(tools=self._tools)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        # Vrais types du protocole et non des SimpleNamespace : le client
        # filtre par isinstance, donc un double qui ne fait qu'imiter la forme
        # ne testerait plus rien. Bénéfice : un renommage de champ côté SDK
        # fait échouer les tests au lieu de passer inaperçu.
        return SimpleNamespace(
            content=[TextContent(type="text", text=self._reply)],
            isError=self._is_error,
        )


def srv(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name, transport="stdio", command="python", args=[], env={}
    )


def client_avec(
    sessions: dict[str, FakeSession | Exception], servers: list
) -> MCPClient:
    """MCPClient dont _open est court-circuité vers des sessions factices."""
    client = MCPClient(servers)

    async def fake_open(s):
        result = sessions[s.name]
        if isinstance(result, Exception):
            raise result
        return result

    client._open = fake_open
    return client


async def test_decouverte_des_tools():
    session = FakeSession([tool_def("mult"), tool_def("add", description=None)])
    client = client_avec({"math": session}, [srv("math")])
    await client.connect()
    assert session.initialized
    assert [t.name for t in client.tools] == ["mult", "add"]
    assert all(isinstance(t, MCPTool) for t in client.tools)
    assert client.tools[1].description == ""  # None -> chaîne vide


async def test_serveur_en_panne_ignore_les_autres_connectes():
    ok = FakeSession([tool_def("mult")])
    client = client_avec(
        {"math": ok, "casse": ConnectionError("injoignable")},
        [srv("casse"), srv("math")],
    )
    await client.connect()  # ne lève pas
    assert [t.name for t in client.tools] == ["mult"]


async def test_tool_en_double_entre_serveurs_le_premier_gagne():
    s1 = FakeSession([tool_def("mult")], reply="premier")
    s2 = FakeSession([tool_def("mult")], reply="second")
    client = client_avec({"a": s1, "b": s2}, [srv("a"), srv("b")])
    await client.connect()
    assert len(client.tools) == 1
    assert await client.call_tool("mult", {}) == "premier"
    assert s2.calls == []


async def test_call_tool_route_et_renvoie_le_texte():
    session = FakeSession([tool_def("mult")], reply="4096")
    client = client_avec({"math": session}, [srv("math")])
    await client.connect()
    assert await client.call_tool("mult", {"a": 64, "b": 64}) == "4096"
    assert session.calls == [("mult", {"a": 64, "b": 64})]


async def test_call_tool_blocs_multiples_joints_non_texte_ignores():
    class MultiSession(FakeSession):
        async def call_tool(self, name, arguments):
            return SimpleNamespace(
                content=[
                    TextContent(type="text", text="ligne 1"),
                    ImageContent(type="image", data="Qk0=", mimeType="image/png"),
                    TextContent(type="text", text="ligne 2"),
                ],
                isError=False,
            )

    client = client_avec({"m": MultiSession([tool_def("t")])}, [srv("m")])
    await client.connect()
    assert await client.call_tool("t", {}) == "ligne 1\nligne 2"


async def test_call_tool_resultat_sans_texte_renvoie_chaine_vide():
    """Un résultat uniquement non textuel donne une chaîne vide. Comportement
    inchangé (le harness ne transporte que du texte), mais désormais
    journalisé : un tool_result vide sans explication est très dur à
    diagnostiquer depuis le côté LLM."""

    class ImageSession(FakeSession):
        async def call_tool(self, name, arguments):
            return SimpleNamespace(
                content=[ImageContent(type="image", data="Qk0=", mimeType="image/png")],
                isError=False,
            )

    client = client_avec({"m": ImageSession([tool_def("t")])}, [srv("m")])
    await client.connect()
    assert await client.call_tool("t", {}) == ""


async def test_call_tool_inconnu_leve_keyerror():
    client = client_avec({"m": FakeSession([tool_def("t")])}, [srv("m")])
    await client.connect()
    with pytest.raises(KeyError, match="fantome"):
        await client.call_tool("fantome", {})


async def test_call_tool_erreur_serveur_leve_runtimeerror():
    session = FakeSession([tool_def("t")], reply="détail du problème", is_error=True)
    client = client_avec({"m": session}, [srv("m")])
    await client.connect()
    with pytest.raises(RuntimeError, match="détail du problème"):
        await client.call_tool("t", {})


async def test_aclose_reinitialise_et_permet_la_reconnexion():
    sessions = {"m": FakeSession([tool_def("t")])}
    client = client_avec(sessions, [srv("m")])
    await client.connect()
    assert client.tools
    await client.aclose()
    assert client.tools == []
    # Reconnexion : l'état a bien été réinitialisé (régression : _stack mort).
    sessions["m"] = FakeSession([tool_def("t2")])
    await client.connect()
    assert [t.name for t in client.tools] == ["t2"]
    await client.aclose()

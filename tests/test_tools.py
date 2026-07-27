"""Tests de la couche outils : FunctionTool, LLMTool, MCPTool, protocoles."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from loom_ia.llm.base import Image, LLMResponse
from loom_ia.tools.base import ToolContext
from loom_ia.tools.function_tool import FunctionTool
from loom_ia.tools.llm_tool import LLMTool
from loom_ia.tools.mcp_tool import MCPTool
from loom_ia.usage import Usage

SCHEMA = {"type": "object", "properties": {}}


class FakeSpecialist:
    """Provider factice pour LLMTool : enregistre l'appel, renvoie un texte."""

    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    async def generate(self, system, messages, tools=None, tool_choice=None,
                       *, max_tokens=None, params=None):
        self.calls.append({
            "system": system, "messages": messages,
            "max_tokens": max_tokens, "params": params,
        })
        return LLMResponse(
            text=self.reply, usage=Usage(input=1, output=1, calls=1), model="fake-spec"
        )

    def image_block(self, image: Image) -> dict:
        return {"type": "fake_image", "media_type": image.media_type}


class FakeCtx:
    """Contexte factice satisfaisant ToolContext par structure."""

    def __init__(self, provider=None, images=()):
        self.provider = provider or FakeSpecialist()
        self._images = list(images)
        self.requested_llm: str | None = None

    def provider_by_id(self, llm_id: str):
        self.requested_llm = llm_id
        return self.provider

    @property
    def images(self):
        return self._images


# ----------------------------------------------------------------- protocole
def test_fake_ctx_satisfait_le_protocole_par_structure():
    assert isinstance(FakeCtx(), ToolContext)


def test_to_spec_expose_le_format_neutre():
    tool = FunctionTool("t", "desc", SCHEMA, lambda: "x")
    assert tool.to_spec() == {
        "name": "t",
        "description": "desc",
        "input_schema": SCHEMA,
    }


# -------------------------------------------------------------- FunctionTool
async def test_function_tool_fonction_async():
    async def fn(a: int, b: int) -> int:
        return a * b

    tool = FunctionTool("mult", "d", SCHEMA, fn)
    assert await tool.run(FakeCtx(), a=6, b=7) == "42"


async def test_function_tool_fonction_sync_deportee_dans_un_thread():
    """Une fn SYNC ne doit pas tourner sur la boucle (elle la bloquerait)."""
    principal = threading.current_thread()
    vu: dict = {}

    def fn() -> str:
        vu["thread"] = threading.current_thread()
        return "x"

    tool = FunctionTool("t", "d", SCHEMA, fn)
    assert await tool.run(FakeCtx()) == "x"
    assert vu["thread"] is not principal


async def test_function_tool_sync_ne_bloque_pas_la_boucle():
    """Pendant qu'une fn sync dort dans son thread, la boucle reste vivante."""
    import time

    def lente() -> str:
        time.sleep(0.2)
        return "fini"

    tool = FunctionTool("t", "d", SCHEMA, lente)
    top_vivant = asyncio.Event()

    async def temoin():
        await asyncio.sleep(0.05)  # doit pouvoir s'exécuter PENDANT la fn sync
        top_vivant.set()

    resultat, _ = await asyncio.gather(tool.run(FakeCtx()), temoin())
    assert resultat == "fini"
    assert top_vivant.is_set()


async def test_function_tool_convertit_le_resultat_en_texte():
    tool = FunctionTool("t", "d", SCHEMA, lambda: {"a": 1})
    assert await tool.run(FakeCtx()) == "{'a': 1}"


# ------------------------------------------------------------------- LLMTool
def make_llm_tool(**kw) -> LLMTool:
    base = dict(
        name="spec", description="d", input_schema=SCHEMA, llm="SPEC", system="SYS"
    )
    base.update(kw)
    return LLMTool(**base)


async def test_llm_tool_route_vers_le_bon_llm_avec_son_system():
    ctx = FakeCtx(FakeSpecialist("réponse"))
    out = await make_llm_tool().run(ctx, input="texte")
    assert out == "réponse"
    assert ctx.requested_llm == "SPEC"
    call = ctx.provider.calls[0]
    assert call["system"] == "SYS"
    assert call["messages"] == [{"role": "user", "content": "texte"}]


def test_to_message_priorite_des_cles_textuelles():
    tool = make_llm_tool()
    # "input" gagne sur "query" (ordre de _TEXT_KEYS)
    assert tool._to_message({"query": "q", "input": "i"}) == "i"
    assert tool._to_message({"text": "t"}) == "t"
    assert tool._to_message({"prompt": "p"}) == "p"


def test_to_message_serialise_les_arguments_non_textuels():
    tool = make_llm_tool()
    out = tool._to_message({"ville": "Paris", "n": 3})
    assert json.loads(out) == {"ville": "Paris", "n": 3}


async def test_llm_tool_vision_joint_les_images_au_format_du_provider():
    img = Image(data="AAA", media_type="image/png")
    ctx = FakeCtx(FakeSpecialist("vu"), images=[img])
    out = await make_llm_tool(vision=True).run(ctx, input="décris")
    assert out == "vu"
    content = ctx.provider.calls[0]["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "décris"}
    assert content[1] == {"type": "fake_image", "media_type": "image/png"}


async def test_llm_tool_vision_sans_image_leve_une_erreur_claire():
    ctx = FakeCtx(FakeSpecialist())
    with pytest.raises(ValueError, match="sans image"):
        await make_llm_tool(vision=True).run(ctx, input="décris")
    assert ctx.provider.calls == []  # aucun appel LLM parti


async def test_llm_tool_non_vision_ignore_les_images_presentes():
    img = Image(data="AAA", media_type="image/png")
    ctx = FakeCtx(FakeSpecialist(), images=[img])
    await make_llm_tool(vision=False).run(ctx, input="texte")
    assert ctx.provider.calls[0]["messages"][0]["content"] == "texte"


async def test_llm_tool_transmet_les_surcharges_du_role():
    """Deux roles sur le meme LLM, reglages differents : le tool les passe."""
    ctx = FakeCtx(FakeSpecialist())
    tool = make_llm_tool(max_tokens=64, params={"temperature": 0})
    await tool.run(ctx, input="x")
    call = ctx.provider.calls[0]
    assert call["max_tokens"] == 64
    assert call["params"] == {"temperature": 0}


async def test_llm_tool_sans_surcharge_passe_none():
    """None => generate() retombe sur les valeurs du LLM."""
    ctx = FakeCtx(FakeSpecialist())
    await make_llm_tool().run(ctx, input="x")
    call = ctx.provider.calls[0]
    assert call["max_tokens"] is None
    assert call["params"] is None


def test_llm_tool_expose_terminal():
    assert make_llm_tool(terminal=True).terminal is True
    assert make_llm_tool().terminal is False


# ------------------------------------------------------------------- MCPTool
async def test_mcp_tool_delegue_au_caller():
    class FakeCaller:
        def __init__(self):
            self.calls = []

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return "résultat"

    caller = FakeCaller()
    tool = MCPTool("srv_tool", "d", SCHEMA, caller)
    assert await tool.run(FakeCtx(), a=1) == "résultat"
    assert caller.calls == [("srv_tool", {"a": 1})]


# ------------------------------------------------------------------- exports
def test_le_paquet_tools_exporte_les_classes():
    """Régression : tools/__init__.py contenait le contenu de memory."""
    from loom_ia import tools

    for nom in ("Tool", "ToolContext", "FunctionTool", "LLMTool", "MCPTool",
                "MCPClient", "MCPCaller"):
        assert hasattr(tools, nom), nom

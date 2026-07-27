"""Tests des providers Anthropic et OpenAI : traduction des formats.

Le client HTTP est remplacé par un faux objet — aucun réseau, aucune clé
réelle. On teste la COUCHE DE TRADUCTION : kwargs construits, parsing des
réponses, normalisation du stop_reason, build_tool_turn, blocs image.
"""

from __future__ import annotations

from types import SimpleNamespace

from loom_ia.llm.anthropic import AnthropicProvider
from loom_ia.llm.base import Image, LLMResponse, ToolCall, ToolResult
from loom_ia.llm.openai import OpenAIProvider
from loom_ia.usage import Usage

IMG = Image(data="QUJD", media_type="image/png")


# ================================================================= Anthropic
def a_provider(**kw) -> AnthropicProvider:
    base = dict(model="modele-a", api_key="clé-factice",
                base_url="https://endpoint.invalid")
    base.update(kw)
    return AnthropicProvider(**base)


class FakeAnthropicClient:
    def __init__(self, resp):
        self._resp = resp
        self.kwargs: dict | None = None
        self.messages = self  # provider appelle _client.messages.create

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self._resp


def a_resp(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(
        content=list(blocks),
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model="modele-a",
        stop_reason=stop_reason,
    )


def block(**kw):
    return SimpleNamespace(**kw)


async def test_anthropic_parse_texte_et_tool_calls():
    resp = a_resp(
        block(type="text", text="bon"),
        block(type="text", text="jour"),
        block(type="tool_use", id="c1", name="mult", input={"a": 2}),
        stop_reason="tool_use",
    )
    p = a_provider()
    p._client = FakeAnthropicClient(resp)
    out = await p.generate("sys", [{"role": "user", "content": "x"}])
    assert out.text == "bonjour"
    assert out.tool_calls == [ToolCall(id="c1", name="mult", arguments={"a": 2})]
    assert out.stop_reason == "tool_use"
    assert out.raw is resp.content
    assert (out.input_tokens, out.output_tokens) == (10, 5)


async def test_anthropic_tool_use_input_none_devient_dict_vide():
    resp = a_resp(block(type="tool_use", id="c1", name="f", input=None),
                  stop_reason="tool_use")
    p = a_provider()
    p._client = FakeAnthropicClient(resp)
    out = await p.generate("", [])
    assert out.tool_calls[0].arguments == {}


async def test_anthropic_stop_reason_normalise():
    for brut, attendu in [("tool_use", "tool_use"), ("max_tokens", "max_tokens"),
                          ("end_turn", "end"), ("stop_sequence", "end")]:
        p = a_provider()
        p._client = FakeAnthropicClient(a_resp(block(type="text", text="x"),
                                               stop_reason=brut))
        assert (await p.generate("", [])).stop_reason == attendu, brut


async def test_anthropic_system_vide_omis_du_payload():
    p = a_provider()
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [])
    assert "system" not in p._client.kwargs
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("SYS", [])
    assert p._client.kwargs["system"] == "SYS"


async def test_anthropic_params_fusionnes_champs_structurels_gagnants():
    p = a_provider(params={"temperature": 0.3, "model": "PIRATE"})
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [])
    kwargs = p._client.kwargs
    assert kwargs["temperature"] == 0.3       # param transmis tel quel
    assert kwargs["model"] == "modele-a"      # le champ structurel écrase


async def test_anthropic_tools_et_tool_choice():
    outils = [{"name": "f", "description": "d", "input_schema": {}}]
    p = a_provider()
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [], tools=outils, tool_choice="any")
    assert p._client.kwargs["tools"] is outils  # format neutre == format natif
    assert p._client.kwargs["tool_choice"] == {"type": "any"}
    # Sans tool_choice explicite : clé absente (défaut auto côté API).
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [], tools=outils)
    assert "tool_choice" not in p._client.kwargs


async def test_anthropic_surcharges_de_role_appliquees():
    p = a_provider(max_tokens=1024, params={"temperature": 0.7})
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [], max_tokens=64, params={"temperature": 0})
    assert p._client.kwargs["max_tokens"] == 64
    assert p._client.kwargs["temperature"] == 0
    # Défauts du LLM retrouvés à l'appel suivant (aucune mutation).
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [])
    assert p._client.kwargs["max_tokens"] == 1024
    assert p._client.kwargs["temperature"] == 0.7


async def test_anthropic_surcharge_ne_casse_pas_les_champs_structurels():
    p = a_provider()
    p._client = FakeAnthropicClient(a_resp(block(type="text", text="x")))
    await p.generate("", [], params={"model": "PIRATE", "temperature": 0})
    assert p._client.kwargs["model"] == "modele-a"  # structurel : gagne toujours


def test_anthropic_build_tool_turn_groupe_les_resultats():
    p = a_provider()
    resp = LLMResponse(text="", usage=Usage(input=1, output=1, calls=1), model="m",
                       raw=[{"type": "tool_use", "id": "c1"}])
    resultats = [ToolResult("c1", "4"), ToolResult("c2", "boom", is_error=True)]
    tour = p.build_tool_turn(resp, resultats)
    assert tour[0] == {"role": "assistant", "content": resp.raw}
    assert tour[1]["role"] == "user"
    assert tour[1]["content"] == [
        {"type": "tool_result", "tool_use_id": "c1", "content": "4",
         "is_error": False},
        {"type": "tool_result", "tool_use_id": "c2", "content": "boom",
         "is_error": True},
    ]


def test_anthropic_image_block():
    assert a_provider().image_block(IMG) == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"},
    }


# ==================================================================== OpenAI
def o_provider(**kw) -> OpenAIProvider:
    base = dict(model="modele-o", api_key="clé-factice",
                base_url="https://endpoint.invalid")
    base.update(kw)
    return OpenAIProvider(**base)


class FakeOpenAIClient:
    def __init__(self, resp):
        self._resp = resp
        self.kwargs: dict | None = None
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self._resp


def o_resp(message, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
        model="modele-o",
    )


async def test_openai_system_prepose_sans_muter_les_messages():
    ms = [{"role": "user", "content": "x"}]
    p = o_provider()
    p._client = FakeOpenAIClient(o_resp(SimpleNamespace(content="ok",
                                                        tool_calls=None)))
    await p.generate("SYS", ms)
    envoyes = p._client.kwargs["messages"]
    assert envoyes[0] == {"role": "system", "content": "SYS"}
    assert envoyes[1:] == ms
    assert ms == [{"role": "user", "content": "x"}]  # l'original est intact


async def test_openai_conversion_des_tools_et_tool_choice():
    outils = [{"name": "f", "description": "d", "input_schema": {"type": "object"}}]
    p = o_provider()
    p._client = FakeOpenAIClient(o_resp(SimpleNamespace(content="ok",
                                                        tool_calls=None)))
    await p.generate("", [], tools=outils, tool_choice="any")
    assert p._client.kwargs["tools"] == [{
        "type": "function",
        "function": {"name": "f", "description": "d",
                     "parameters": {"type": "object"}},
    }]
    assert p._client.kwargs["tool_choice"] == "required"  # "any" traduit
    p._client = FakeOpenAIClient(o_resp(SimpleNamespace(content="ok",
                                                        tool_calls=None)))
    await p.generate("", [], tools=outils, tool_choice="none")
    assert p._client.kwargs["tool_choice"] == "none"


async def test_openai_arguments_json_parses_et_repli_sur_vide():
    tcs = [
        SimpleNamespace(id="c1", function=SimpleNamespace(
            name="f", arguments='{"a": 2}')),
        SimpleNamespace(id="c2", function=SimpleNamespace(
            name="g", arguments="{cassé")),
        SimpleNamespace(id="c3", function=SimpleNamespace(
            name="h", arguments=None)),
    ]
    p = o_provider()
    p._client = FakeOpenAIClient(
        o_resp(SimpleNamespace(content=None, tool_calls=tcs),
               finish_reason="tool_calls"))
    out = await p.generate("", [])
    assert out.text == ""  # content None -> chaîne vide
    assert [c.arguments for c in out.tool_calls] == [{"a": 2}, {}, {}]
    assert out.stop_reason == "tool_use"


async def test_openai_stop_reason_normalise():
    for brut, attendu in [("tool_calls", "tool_use"), ("length", "max_tokens"),
                          ("stop", "end")]:
        p = o_provider()
        p._client = FakeOpenAIClient(
            o_resp(SimpleNamespace(content="x", tool_calls=None),
                   finish_reason=brut))
        assert (await p.generate("", [])).stop_reason == attendu, brut


async def test_openai_champs_structurels_gagnent_sur_params():
    p = o_provider(params={"model": "PIRATE", "top_p": 0.9})
    p._client = FakeOpenAIClient(o_resp(SimpleNamespace(content="x",
                                                        tool_calls=None)))
    await p.generate("", [])
    assert p._client.kwargs["model"] == "modele-o"
    assert p._client.kwargs["top_p"] == 0.9


async def test_openai_surcharges_de_role_appliquees():
    p = o_provider(max_tokens=1024, params={"temperature": 0.5})
    p._client = FakeOpenAIClient(o_resp(SimpleNamespace(content="x",
                                                        tool_calls=None)))
    await p.generate("", [], max_tokens=64, params={"temperature": 0})
    assert p._client.kwargs["max_tokens"] == 64
    assert p._client.kwargs["temperature"] == 0
    p._client = FakeOpenAIClient(o_resp(SimpleNamespace(content="x",
                                                        tool_calls=None)))
    await p.generate("", [])
    assert p._client.kwargs["max_tokens"] == 1024
    assert p._client.kwargs["temperature"] == 0.5


def test_openai_build_tool_turn_un_message_par_resultat():
    p = o_provider()
    brut = {"role": "assistant", "tool_calls": ["..."]}
    resp = LLMResponse(text="", usage=Usage(input=1, output=1, calls=1), model="m",
                       raw=brut)
    tour = p.build_tool_turn(resp, [ToolResult("c1", "4"),
                                    ToolResult("c2", "9")])
    assert tour == [
        brut,
        {"role": "tool", "tool_call_id": "c1", "content": "4"},
        {"role": "tool", "tool_call_id": "c2", "content": "9"},
    ]


def test_openai_image_block_data_url():
    assert o_provider().image_block(IMG) == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,QUJD"},
    }

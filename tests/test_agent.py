"""Tests de la boucle agentique (Agent), avec providers et outils factices.

L'Agent est construit via __new__ + attributs posés à la main : on teste la
BOUCLE (run/_loop/_exec_tool) sans Settings, sans MCP réel, sans réseau.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

import pytest

from loom_ia.agent import MAX_TOOL_OUTPUT, Agent
from loom_ia.llm.base import Image, LLMResponse, ToolCall
from loom_ia.memory.in_memory import InMemoryStore
from loom_ia.tools.base import Tool
from loom_ia.tools.llm_tool import LLMTool
from loom_ia.usage import (
    Budget,
    InMemoryUsageStore,
    Pricing,
    Usage,
    record_usage,
)

SCHEMA = {"type": "object", "properties": {}}


# ------------------------------------------------------------------- fakes
def resp(
    text: str = "", calls: list[ToolCall] | None = None, stop: str | None = None
) -> LLMResponse:
    calls = calls or []
    if stop is None:
        stop = "tool_use" if calls else "end"
    raw = [{"type": "text", "text": text}] + [
        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
        for c in calls
    ]
    return LLMResponse(
        text=text,
        usage=Usage(input=1, output=1, calls=1),
        model="fake-main",
        tool_calls=calls,
        stop_reason=stop,
        raw=raw,
    )


class FakeMain:
    """Orchestrateur scripté : rejoue une file de réponses (ou d'exceptions)."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.id = "FAKE"
        self.model = "fake-main"
        self.log_response = False

    async def generate(
        self,
        system,
        messages,
        tools=None,
        tool_choice=None,
        *,
        max_tokens=None,
        params=None,
    ):
        self.calls.append(
            {
                "system": system,
                "messages": [*messages],
                "tools": tools,
                "tool_choice": tool_choice,
                "max_tokens": max_tokens,
                "params": params,
            }
        )
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def build_tool_turn(self, response, results):
        # Style Anthropic : 1 assistant + 1 user groupant les tool_result.
        return [
            {"role": "assistant", "content": response.raw},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": x.call_id,
                        "content": x.content,
                        "is_error": x.is_error,
                    }
                    for x in results
                ],
            },
        ]

    def image_block(self, image: Image) -> dict:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image.media_type,
                "data": image.data,
            },
        }


class FakeSpecialist:
    """LLM spécialisé factice (pour les LLMTool)."""

    def __init__(self, reply: str = "SPÉCIALISÉ"):
        self.reply = reply
        self.calls: list[dict] = []

    async def generate(
        self,
        system,
        messages,
        tools=None,
        tool_choice=None,
        *,
        max_tokens=None,
        params=None,
    ):
        self.calls.append(
            {
                "system": system,
                "messages": messages,
                "max_tokens": max_tokens,
                "params": params,
            }
        )
        return LLMResponse(
            text=self.reply, usage=Usage(input=1, output=1, calls=1), model="fake-spec"
        )

    def image_block(self, image: Image) -> dict:
        return {"type": "image", "media_type": image.media_type}


class SettingsStub:
    main_llm_id = "FAKE"

    def __init__(
        self,
        has_vision_role: bool = False,
        max_iterations: int = 5,
        main_system: str = "SYS",
        main_max_tokens: int | None = None,
        main_params: dict | None = None,
        report_usage: bool = False,
        tool_timeout: float | None = None,
        validate_arguments: bool = False,
        compact_over_tokens: int | None = None,
    ):
        self.has_vision_role = has_vision_role
        # Blocs de configuration lus par Agent._build_runtime(). Toutes les
        # fabriques lisent par attributs : un SimpleNamespace suffit.
        # report=False par défaut : le rapport de consommation est utile en
        # production, pas dans la sortie des tests.
        self.usage = SimpleNamespace(report=report_usage, backend="memory")
        self.budget = SimpleNamespace(
            max_tokens_run=None,
            max_cost_run=None,
            max_calls_run=None,
            max_tokens_session=None,
            max_cost_session=None,
            on_exceed="finish",
        )
        self.metrics = SimpleNamespace(enabled=False, file="", buffer_size=20)
        self.tools = SimpleNamespace(
            timeout=tool_timeout, validate_arguments=validate_arguments
        )
        self.memory = SimpleNamespace(
            backend="memory",
            path=None,
            compact_over_tokens=compact_over_tokens,
            compact_keep_last=2,
            compact_llm=None,
            compact_max_tokens=256,
        )
        self._max_iterations = max_iterations
        self._main_system = main_system
        self._main_max_tokens = main_max_tokens
        self._main_params = main_params

    def get_llm(self, llm_id: str):
        return SimpleNamespace(max_iterations=self._max_iterations)

    def get_role(self, name: str):
        if name == "main" and self._main_system:
            return SimpleNamespace(
                system=self._main_system,
                override_max_tokens=self._main_max_tokens,
                override_params=self._main_params,
            )
        return None


class EchoTool(Tool):
    """Outil de test : renvoie ses arguments (ou lève, ou dort, ou déborde)."""

    def __init__(
        self,
        name: str = "echo",
        delay: float = 0.0,
        output: str | None = None,
        exc: Exception | None = None,
    ):
        self.name = name
        self.description = "echo"
        self.input_schema = SCHEMA
        self._delay = delay
        self._output = output
        self._exc = exc
        self.started_at: float | None = None

    async def run(self, ctx, **params: Any) -> str:
        self.started_at = time.monotonic()
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        if self._output is not None:
            return self._output
        return json.dumps(params, sort_keys=True)


def make_agent(
    provider,
    tools=(),
    extra_providers=None,
    memory=None,
    settings=None,
    budget=None,
    usage_store=None,
) -> Agent:
    agent = Agent.__new__(Agent)
    agent._settings = settings or SettingsStub()
    agent._providers = {"FAKE": provider, **(extra_providers or {})}
    agent._tools = {t.name: t for t in tools}
    agent._connected = True
    agent._images_var = ContextVar("test_images", default=())
    # UN SEUL point de vérité : _build_runtime() construit tous les composants
    # runtime depuis la configuration. Le double suit donc automatiquement
    # tout nouvel attribut ajouté à l'Agent, au lieu de casser la suite sur un
    # AttributeError sans rapport avec ce qui est testé.
    agent._build_runtime()
    # Surcharges explicites, pour les tests qui inspectent le composant.
    if memory is not None:
        agent._memory = memory
    if usage_store is not None:
        agent._usage_store = usage_store
    if budget is not None:
        agent._budget = budget
    return agent


# -------------------------------------------------------------------- tests
async def test_run_avant_connect_leve():
    agent = make_agent(FakeMain([resp(text="jamais")]))
    agent._connected = False
    with pytest.raises(RuntimeError, match="connect"):
        await agent.run("salut")


async def test_reponse_directe_et_persistance():
    main = FakeMain([resp(text="bonjour")])
    agent = make_agent(main)
    out = await agent.run("salut", session_id="s")
    assert out == "bonjour"
    assert main.calls[0]["system"] == "SYS"
    assert main.calls[0]["tools"] is None  # aucun outil enregistré
    hist = await agent._memory.load("s")
    assert [(m["role"], m["content"]) for m in hist] == [
        ("user", "salut"),
        ("assistant", "bonjour"),
    ]


async def test_boucle_outil_puis_synthese():
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "echo", {"a": 1})]),
            resp(text="fini"),
        ]
    )
    agent = make_agent(main, tools=[EchoTool()])
    out = await agent.run("vas-y", session_id="s")
    assert out == "fini"
    assert len(main.calls) == 2
    # Le 2e appel voit le tool_result avec le résultat de l'outil.
    tool_result = main.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert json.loads(tool_result["content"]) == {"a": 1}
    assert tool_result["is_error"] is False
    # Persistance : tour d'outil aplati en trace textuelle, fusionné avec la
    # réponse finale -> alternance stricte user/assistant.
    hist = await agent._memory.load("s")
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert hist[1]["content"] == '[outil echo(a=1) → {"a": 1}]\nfini'


async def test_outil_inconnu_devient_erreur_et_la_boucle_continue():
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "fantome", {})]),
            resp(text="corrigé"),
        ]
    )
    agent = make_agent(main, tools=[EchoTool()])
    assert await agent.run("x") == "corrigé"
    tool_result = main.calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "Tool inconnu" in tool_result["content"]


async def test_outil_qui_leve_devient_erreur_et_la_boucle_continue():
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "echo", {})]),
            resp(text="corrigé"),
        ]
    )
    agent = make_agent(main, tools=[EchoTool(exc=ValueError("kaput"))])
    assert await agent.run("x") == "corrigé"
    tool_result = main.calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "kaput" in tool_result["content"]


async def test_outils_executes_en_parallele():
    t1, t2 = EchoTool("lent1", delay=0.15), EchoTool("lent2", delay=0.15)
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "lent1", {}), ToolCall("c2", "lent2", {})]),
            resp(text="ok"),
        ]
    )
    agent = make_agent(main, tools=[t1, t2])
    debut = time.monotonic()
    await agent.run("x")
    duree = time.monotonic() - debut
    assert duree < 0.28, f"exécution séquentielle suspectée ({duree:.2f}s)"


async def test_outil_terminal_seul_court_circuite():
    spec = FakeSpecialist("REFORMULÉ")
    outil = LLMTool("reformulate", "d", SCHEMA, llm="SPEC", system="RS", terminal=True)
    main = FakeMain([resp(calls=[ToolCall("c1", "reformulate", {"input": "brut"})])])
    agent = make_agent(main, tools=[outil], extra_providers={"SPEC": spec})
    out = await agent.run("reformule", session_id="s")
    assert out == "REFORMULÉ"
    assert len(main.calls) == 1  # l'orchestrateur n'a PAS repris la main
    hist = await agent._memory.load("s")
    assert [m["role"] for m in hist] == ["user", "assistant"]
    trace, finale = hist[1]["content"].split("\n")
    # Marqueur dans la trace (pas de duplication du texte), réponse à la suite.
    assert "terminale" in trace and "REFORMULÉ" not in trace
    assert finale == "REFORMULÉ"


async def test_outil_terminal_pas_seul_ne_court_circuite_pas():
    spec = FakeSpecialist("REFORMULÉ")
    terminal = LLMTool("reformulate", "d", SCHEMA, llm="SPEC", terminal=True)
    main = FakeMain(
        [
            resp(
                calls=[
                    ToolCall("c1", "reformulate", {"input": "brut"}),
                    ToolCall("c2", "echo", {"n": 1}),
                ]
            ),
            resp(text="SYNTHÈSE"),
        ]
    )
    agent = make_agent(
        main, tools=[terminal, EchoTool()], extra_providers={"SPEC": spec}
    )
    assert await agent.run("les deux") == "SYNTHÈSE"
    assert len(main.calls) == 2
    # Le vrai résultat du spécialiste est bien passé à l'orchestrateur.
    contents = [b["content"] for b in main.calls[1]["messages"][-1]["content"]]
    assert "REFORMULÉ" in contents


async def test_outil_terminal_en_erreur_ne_court_circuite_pas():
    outil = LLMTool("reformulate", "d", SCHEMA, llm="ABSENT", terminal=True)
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "reformulate", {"input": "x"})]),
            resp(text="rattrapé"),
        ]
    )
    agent = make_agent(main, tools=[outil])  # "ABSENT" -> KeyError -> is_error
    assert await agent.run("x") == "rattrapé"
    assert len(main.calls) == 2


async def test_max_iterations_force_une_reponse_textuelle():
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "echo", {})]),
            resp(calls=[ToolCall("c2", "echo", {})]),
            resp(text="forcé", stop="end"),
        ]
    )
    agent = make_agent(
        main, tools=[EchoTool()], settings=SettingsStub(max_iterations=2)
    )
    assert await agent.run("x") == "forcé"
    assert len(main.calls) == 3
    assert main.calls[0]["tool_choice"] is None
    assert main.calls[2]["tool_choice"] == "none"


async def test_stop_max_tokens_rend_le_texte_partiel_sans_reboucler():
    main = FakeMain([resp(text="partiel", stop="max_tokens"), resp(text="jamais")])
    agent = make_agent(main)
    assert await agent.run("x") == "partiel"
    assert len(main.calls) == 1


async def test_reponse_vide_non_persistee():
    main = FakeMain([resp(text="")])
    agent = make_agent(main)
    assert await agent.run("x", session_id="s") == ""
    hist = await agent._memory.load("s")
    assert [m["role"] for m in hist] == ["user"]  # pas de « poison pill »


async def test_persistance_du_delta_sur_exception():
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "echo", {"a": 1})]),
            RuntimeError("API morte"),
        ]
    )
    agent = make_agent(main, tools=[EchoTool()])
    with pytest.raises(RuntimeError, match="API morte"):
        await agent.run("x", session_id="s")
    hist = await agent._memory.load("s")
    # Le tour d'outil déjà exécuté est conservé, avec son résultat.
    assert [m["role"] for m in hist] == ["user", "assistant"]
    assert hist[1]["content"] == '[outil echo(a=1) → {"a": 1}]'


async def test_resultat_outil_tronque():
    enorme = "x" * (MAX_TOOL_OUTPUT + 5_000)
    main = FakeMain([resp(calls=[ToolCall("c1", "echo", {})]), resp(text="ok")])
    agent = make_agent(main, tools=[EchoTool(output=enorme)])
    await agent.run("x")
    contenu = main.calls[1]["messages"][-1]["content"][0]["content"]
    assert contenu.endswith("car. au total]")
    assert str(len(enorme)) in contenu
    assert len(contenu) < MAX_TOOL_OUTPUT + 100


async def test_surcharges_du_role_main_transmises_a_chaque_iteration():
    main = FakeMain([resp(calls=[ToolCall("c1", "echo", {})]), resp(text="ok")])
    agent = make_agent(
        main,
        tools=[EchoTool()],
        settings=SettingsStub(main_max_tokens=2048, main_params={"temperature": 0.2}),
    )
    await agent.run("x")
    assert len(main.calls) == 2
    for call in main.calls:  # y compris après un tour d'outil
        assert call["max_tokens"] == 2048
        assert call["params"] == {"temperature": 0.2}


async def test_surcharges_du_role_main_absentes_passent_none():
    main = FakeMain([resp(text="ok")])
    agent = make_agent(main, settings=SettingsStub())
    await agent.run("x")
    assert main.calls[0]["max_tokens"] is None
    assert main.calls[0]["params"] is None


async def test_surcharges_du_main_sur_la_sortie_forcee():
    """L'appel de secours (tool_choice='none') garde les mêmes réglages."""
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "echo", {})]),
            resp(calls=[ToolCall("c2", "echo", {})]),
            resp(text="forcé"),
        ]
    )
    agent = make_agent(
        main,
        tools=[EchoTool()],
        settings=SettingsStub(max_iterations=2, main_max_tokens=512),
    )
    assert await agent.run("x") == "forcé"
    assert main.calls[2]["tool_choice"] == "none"
    assert main.calls[2]["max_tokens"] == 512


async def test_deux_roles_meme_llm_reglages_differents():
    """Le cas d'usage : extraction à temperature 0 et prose à 0.7, un modèle."""
    spec = FakeSpecialist("OK")
    extraction = LLMTool(
        "extract",
        "d",
        SCHEMA,
        llm="SPEC",
        system="E",
        max_tokens=64,
        params={"temperature": 0},
    )
    prose = LLMTool(
        "prose", "d", SCHEMA, llm="SPEC", system="P", params={"temperature": 0.7}
    )
    main = FakeMain(
        [
            resp(
                calls=[
                    ToolCall("c1", "extract", {"input": "a"}),
                    ToolCall("c2", "prose", {"input": "b"}),
                ]
            ),
            resp(text="fini"),
        ]
    )
    agent = make_agent(main, tools=[extraction, prose], extra_providers={"SPEC": spec})
    await agent.run("les deux")
    reglages = {(c["max_tokens"], c["params"]["temperature"]) for c in spec.calls}
    assert reglages == {(64, 0), (None, 0.7)}


async def test_delegation_vision_en_aveugle():
    main = FakeMain([resp(text="délégué")])
    agent = make_agent(main, settings=SettingsStub(has_vision_role=True))
    img = Image(data="QUJD", media_type="image/png")
    await agent.run("regarde ça", images=[img])
    contenu = main.calls[0]["messages"][-1]["content"]
    assert isinstance(contenu, str)  # l'orchestrateur ne reçoit PAS l'image
    assert contenu.startswith("regarde ça")
    assert "1 image(s) jointe(s)" in contenu


async def test_sans_role_vision_l_image_part_a_l_orchestrateur():
    main = FakeMain([resp(text="vu")])
    agent = make_agent(main, settings=SettingsStub(has_vision_role=False))
    img = Image(data="QUJD", media_type="image/png")
    await agent.run("regarde", images=[img])
    contenu = main.calls[0]["messages"][-1]["content"]
    assert contenu[0] == {"type": "text", "text": "regarde"}
    assert contenu[1]["type"] == "image"


async def test_images_isolees_entre_runs_concurrents():
    """Deux run() concurrents sur le MÊME Agent : chacun voit SES images."""

    class PeekImagesTool(Tool):
        name = "peek"
        description = "d"
        input_schema = SCHEMA

        async def run(self, ctx, **params):
            await asyncio.sleep(0.02)  # force l'entrelacement des tâches
            return ",".join(i.media_type for i in ctx.images) or "aucune"

    class ScriptedByState:
        """Provider dont la réponse dépend du dernier message (pas d'une file,
        qui serait ambiguë entre deux runs concurrents)."""

        id = "FAKE"
        model = "fake-main"
        log_response = False

        async def generate(
            self,
            system,
            messages,
            tools=None,
            tool_choice=None,
            *,
            max_tokens=None,
            params=None,
        ):
            dernier = messages[-1].get("content")
            if (
                isinstance(dernier, list)
                and dernier
                and dernier[0].get("type") == "tool_result"
            ):
                return resp(text=dernier[0]["content"], stop="end")
            return resp(calls=[ToolCall("c1", "peek", {})])

        def build_tool_turn(self, response, results):
            return FakeMain.build_tool_turn(self, response, results)

    agent = make_agent(
        ScriptedByState(),
        tools=[PeekImagesTool()],
        settings=SettingsStub(has_vision_role=True),
    )
    png = Image(data="A", media_type="image/png")
    jpg = Image(data="B", media_type="image/jpeg")
    out_png, out_jpg = await asyncio.gather(
        agent.run("A", images=[png]),
        agent.run("B", images=[jpg]),
    )
    assert out_png == "image/png"
    assert out_jpg == "image/jpeg"


async def test_role_vision_sans_image_erreur_outil_puis_reprise():
    outil = LLMTool("describe", "d", SCHEMA, llm="SPEC", vision=True)
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "describe", {"input": "décris"})]),
            resp(text="je n'ai pas d'image"),
        ]
    )
    agent = make_agent(main, tools=[outil], extra_providers={"SPEC": FakeSpecialist()})
    assert await agent.run("décris la photo") == "je n'ai pas d'image"
    tool_result = main.calls[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "sans image" in tool_result["content"]


async def test_sanitize_applique_a_la_persistance():
    """Le raw (objets SDK + thinking) est normalisé et nettoyé au stockage."""

    class FakeSDKBlock:
        def __init__(self, payload):
            self._payload = payload

        def model_dump(self):
            return self._payload

    r1 = resp(calls=[ToolCall("c1", "echo", {})])
    r1.raw = [
        FakeSDKBlock({"type": "thinking", "thinking": "secret"}),
        FakeSDKBlock({"type": "tool_use", "id": "c1", "name": "echo", "input": {}}),
    ]
    main = FakeMain([r1, resp(text="fin")])
    agent = make_agent(main, tools=[EchoTool()])
    await agent.run("x", session_id="s")
    hist = await agent._memory.load("s")
    contenu = hist[1]["content"]
    assert isinstance(contenu, str)  # aplati (objets SDK normalisés)
    assert contenu.startswith("[outil echo()")
    assert "secret" not in contenu  # thinking retiré


async def test_les_images_ne_fuient_pas_apres_le_run():
    main = FakeMain([resp(text="ok")])
    agent = make_agent(main, settings=SettingsStub(has_vision_role=True))
    await agent.run("x", images=[Image(data="A", media_type="image/png")])
    assert agent.images == []  # ContextVar réinitialisée par le finally


# --------------------------------------------------------------------------- #
# Comptabilité des tokens
# --------------------------------------------------------------------------- #
# Les fakes ci-dessus n'appellent pas record_usage : c'est LLMProvider.generate
# qui le fait sur un vrai provider. Ces doubles-ci le reproduisent, pour que la
# boucle de l'Agent soit exercée avec un registre réellement alimenté.
TARIF = Pricing(input=1.0, output=1.0)


class CountingMain(FakeMain):
    async def generate(self, *args, **kwargs):
        record_usage("FAKE", Usage(input=1000, output=100, calls=1), TARIF)
        return await super().generate(*args, **kwargs)


class CountingSpecialist(FakeSpecialist):
    async def generate(self, *args, **kwargs):
        record_usage("SPEC", Usage(input=500, output=50, calls=1), TARIF)
        return await super().generate(*args, **kwargs)


async def test_consommation_ventilee_entre_orchestrateur_et_role():
    """La ventilation par rôle est la raison d'être du registre : elle répond à
    « quelle étape de mon agent coûte cher ». Sans role_scope sur la boucle,
    l'orchestrateur tomberait dans le seau anonyme."""
    spec = CountingSpecialist("REFORMULÉ")
    outil = LLMTool("reformulate", "d", SCHEMA, llm="SPEC")
    main = CountingMain(
        [
            resp(calls=[ToolCall("c1", "reformulate", {"input": "brut"})]),
            resp(text="fini"),
        ]
    )
    agent = make_agent(main, tools=[outil], extra_providers={"SPEC": spec})
    await agent.run("vas-y")

    ledger = agent.last_usage
    assert ledger is not None
    assert set(ledger.by_role) == {"main", "reformulate"}
    assert ledger.by_role["main"].usage.calls == 2
    assert ledger.by_role["reformulate"].usage.calls == 1
    assert set(ledger.by_model) == {"FAKE", "SPEC"}
    assert ledger.total.total == 2 * 1100 + 550
    assert ledger.cost == pytest.approx(ledger.total.total / 1e6)


async def test_role_courant_retabli_apres_un_outil():
    """Le role_scope d'un LLMTool s'empile sur celui de la boucle : les appels
    d'orchestration qui suivent doivent retrouver 'main', pas le nom du rôle."""
    spec = CountingSpecialist("ok")
    main = CountingMain(
        [
            resp(calls=[ToolCall("c1", "reformulate", {"input": "x"})]),
            resp(text="fini"),
        ]
    )
    agent = make_agent(
        main,
        tools=[LLMTool("reformulate", "d", SCHEMA, llm="SPEC")],
        extra_providers={"SPEC": spec},
    )
    await agent.run("vas-y")
    # 2 appels côté main : celui d'avant l'outil ET celui d'après.
    assert agent.last_usage.by_role["main"].usage.calls == 2


async def test_budget_epuise_force_une_reponse_finale():
    """Le plafond sort par la MÊME porte que max_iterations : un dernier appel
    avec tool_choice='none'. L'agent ne rend jamais None."""
    main = CountingMain(
        [
            resp(calls=[ToolCall("c1", "echo", {"a": 1})]),
            resp(text="repli"),
        ]
    )
    agent = make_agent(
        main, tools=[EchoTool()], budget=Budget(max_calls_run=1, on_exceed="finish")
    )
    assert await agent.run("vas-y") == "repli"
    assert main.calls[-1]["tool_choice"] == "none"
    assert len(main.calls) == 2


async def test_budget_en_mode_warn_nempeche_rien():
    main = CountingMain(
        [
            resp(calls=[ToolCall("c1", "echo", {"a": 1})]),
            resp(text="normal"),
        ]
    )
    agent = make_agent(
        main, tools=[EchoTool()], budget=Budget(max_calls_run=1, on_exceed="warn")
    )
    assert await agent.run("vas-y") == "normal"
    # Aucune sortie forcée : le second appel est un tour de boucle ordinaire.
    assert main.calls[-1]["tool_choice"] is None


async def test_budget_inactif_ne_coute_rien():
    """Par défaut aucun plafond : la boucle ne doit pas changer de forme."""
    main = CountingMain([resp(text="direct")])
    agent = make_agent(main)
    assert await agent.run("salut") == "direct"
    assert len(main.calls) == 1


async def test_consommation_cumulee_par_session():
    """Le plafond de session n'a de sens qu'agrégé : le run doit écrire son
    total dans le store, et le run suivant le relire."""
    store = InMemoryUsageStore()
    agent = make_agent(CountingMain([resp(text="a")]), usage_store=store)
    await agent.run("un", session_id="s")
    agent2 = make_agent(CountingMain([resp(text="b")]), usage_store=store)
    await agent2.run("deux", session_id="s")

    cumul = await store.load("s")
    assert cumul.usage.calls == 2
    # Le second run VOIT le premier : c'est ce qui rend le plafond opérant.
    assert agent2.last_usage.session_total.calls == 2
    assert agent2.last_usage.total.calls == 1


async def test_sans_session_rien_nest_cumule():
    store = InMemoryUsageStore()
    agent = make_agent(CountingMain([resp(text="a")]), usage_store=store)
    await agent.run("un")
    assert (await store.load("")).usage.calls == 0


async def test_consommation_persistee_meme_si_la_boucle_leve():
    """Les tokens ont été payés : les perdre relâcherait silencieusement le
    plafond de session à chaque erreur."""
    store = InMemoryUsageStore()
    main = CountingMain([RuntimeError("API morte")])
    agent = make_agent(main, usage_store=store)
    with pytest.raises(RuntimeError):
        await agent.run("boum", session_id="s")
    assert (await store.load("s")).usage.calls == 1

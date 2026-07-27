"""Tests des blocs B (garde-fous d'exécution), C (compaction) et D (métriques)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from loom_ia.llm.base import LLMResponse, ToolCall
from loom_ia.memory.compaction import SUMMARY_PREFIX, compact, needs_compaction
from loom_ia.memory.in_memory import InMemoryStore
from loom_ia.observability.metrics import (
    JsonlRecorder,
    Metrics,
    NullRecorder,
    metrics_scope,
)
from loom_ia.tools.base import Tool
from loom_ia.tools.llm_tool import LLMTool
from loom_ia.usage import Usage, run_scope
from test_agent import (
    EchoTool,
    FakeMain,
    FakeSpecialist,
    SettingsStub,
    make_agent,
    resp,
)

SCHEMA_STRICT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n"],
    "properties": {"n": {"type": "integer"}},
}


class SlowTool(Tool):
    """Outil qui ne rend jamais la main — un serveur MCP qui pend."""

    def __init__(self, delay: float = 10.0):
        self.name = "lent"
        self.description = "d"
        self.input_schema = {"type": "object"}
        self.delay = delay
        self.annule = False

    async def run(self, ctx, **params):
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            # wait_for ANNULE la tâche : les `finally` d'un outil s'exécutent,
            # donc une ressource détenue est bien libérée.
            self.annule = True
            raise
        return "trop tard"


class TypedTool(Tool):
    def __init__(self):
        self.name = "typed"
        self.description = "d"
        self.input_schema = SCHEMA_STRICT
        self.recu: list[dict] = []

    async def run(self, ctx, **params):
        self.recu.append(params)
        return "ok"


# --------------------------------------------------------------------------- #
# Bloc B — timeout
# --------------------------------------------------------------------------- #
async def test_outil_qui_pend_est_interrompu():
    """Sans borne, un serveur MCP qui pend fait durer le run indéfiniment —
    sur Cloud Run, un timeout d'infrastructure sans diagnostic applicatif."""
    lent = SlowTool()
    main = FakeMain(
        [resp(calls=[ToolCall("c1", "lent", {})]), resp(text="je continue")]
    )
    agent = make_agent(
        main, tools=[lent], settings=SettingsStub(tool_timeout=0.05)
    )
    assert await agent.run("vas-y") == "je continue"
    assert lent.annule is True

    # L'orchestrateur VOIT l'échec et peut réagir : la boucle continue.
    tool_turn = main.calls[1]["messages"][-1]
    # ensure_ascii=False : sinon "répondu" devient "r\u00e9pondu" et la
    # recherche échoue sur un détail de sérialisation.
    assert "n'a pas répondu" in json.dumps(
        tool_turn, default=str, ensure_ascii=False
    )


async def test_sans_timeout_configure_aucune_limite():
    lent = SlowTool(delay=0.01)
    main = FakeMain([resp(calls=[ToolCall("c1", "lent", {})]), resp(text="fini")])
    agent = make_agent(main, tools=[lent], settings=SettingsStub(tool_timeout=None))
    assert await agent.run("vas-y") == "fini"
    assert lent.annule is False


async def test_un_outil_lent_ne_bloque_pas_les_autres():
    """asyncio.gather : le timeout est par outil, pas pour le tour entier."""
    lent = SlowTool()
    main = FakeMain(
        [
            resp(
                calls=[
                    ToolCall("c1", "lent", {}),
                    ToolCall("c2", "echo", {"a": 1}),
                ]
            ),
            resp(text="fini"),
        ]
    )
    agent = make_agent(
        main, tools=[lent, EchoTool()], settings=SettingsStub(tool_timeout=0.05)
    )
    assert await agent.run("les deux") == "fini"
    trace = json.dumps(
        main.calls[1]["messages"][-1], default=str, ensure_ascii=False
    )
    assert "n'a pas répondu" in trace  # l'outil lent a bien été coupé
    assert '\\"a\\": 1' in trace  # …et le rapide a rendu son résultat


# --------------------------------------------------------------------------- #
# Bloc B — validation des arguments
# --------------------------------------------------------------------------- #
async def test_arguments_invalides_nappellent_pas_loutil():
    """`input_schema` n'est que déclaratif côté LLM : sans cette garde, du
    texte choisi par un modèle atteint le code métier."""
    outil = TypedTool()
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "typed", {"n": "deux"})]),
            resp(text="corrigé"),
        ]
    )
    agent = make_agent(
        main, tools=[outil], settings=SettingsStub(validate_arguments=True)
    )
    assert await agent.run("vas-y") == "corrigé"
    assert outil.recu == []  # l'outil n'a JAMAIS été exécuté

    trace = json.dumps(
        main.calls[1]["messages"][-1], default=str, ensure_ascii=False
    )
    assert "Arguments invalides" in trace
    assert "n" in trace  # le message nomme le champ fautif


async def test_arguments_valides_passent():
    outil = TypedTool()
    main = FakeMain(
        [resp(calls=[ToolCall("c1", "typed", {"n": 2})]), resp(text="fini")]
    )
    agent = make_agent(
        main, tools=[outil], settings=SettingsStub(validate_arguments=True)
    )
    await agent.run("vas-y")
    assert outil.recu == [{"n": 2}]


async def test_validation_desactivee_laisse_passer():
    outil = TypedTool()
    main = FakeMain(
        [resp(calls=[ToolCall("c1", "typed", {"n": "deux"})]), resp(text="fini")]
    )
    agent = make_agent(
        main, tools=[outil], settings=SettingsStub(validate_arguments=False)
    )
    await agent.run("vas-y")
    assert outil.recu == [{"n": "deux"}]


async def test_validateur_compile_une_seule_fois():
    """Compiler un JSON Schema à chaque appel serait un coût récurrent pour un
    schéma qui ne change jamais."""
    outil = TypedTool()
    main = FakeMain(
        [
            resp(calls=[ToolCall("c1", "typed", {"n": 1})]),
            resp(calls=[ToolCall("c2", "typed", {"n": 2})]),
            resp(text="fini"),
        ]
    )
    agent = make_agent(
        main, tools=[outil], settings=SettingsStub(validate_arguments=True)
    )
    await agent.run("vas-y")
    assert list(agent._arg_validators) == ["typed"]


# --------------------------------------------------------------------------- #
# Bloc C — compaction
# --------------------------------------------------------------------------- #
class SummarizerProvider:
    def __init__(self, summary: str = "L'utilisateur cherche un plombier."):
        self.summary = summary
        self.calls: list[dict] = []

    async def generate(self, system, messages, **kw):
        self.calls.append({"system": system, "messages": messages, **kw})
        return LLMResponse(
            text=self.summary, model="petit", usage=Usage(input=1, output=1, calls=1)
        )


def hist(n: int) -> list[dict]:
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"tour {i} " * 40}
        for i in range(n)
    ]


def test_seuil_de_compaction():
    assert needs_compaction(hist(20), None) is False
    assert needs_compaction([], 10) is False
    assert needs_compaction(hist(20), 100) is True
    assert needs_compaction(hist(1), 10_000) is False


async def test_compaction_conserve_les_derniers_tours():
    """Les derniers échanges portent le contexte immédiat, celui dont la
    formulation exacte compte."""
    provider = SummarizerProvider()
    out = await compact(hist(10), provider=provider, keep_last=3)
    assert out is not None
    assert len(out) == 4
    assert out[0]["content"].startswith(SUMMARY_PREFIX)
    assert out[1:] == hist(10)[-3:]


async def test_un_resume_nest_pas_re_resume():
    """Re-résumer un résumé dégraderait l'information à chaque compaction,
    sans limite."""
    provider = SummarizerProvider()
    historique = [
        {"role": "user", "content": f"{SUMMARY_PREFIX}\nfait durable A"},
        *hist(6),
    ]
    out = await compact(historique, provider=provider, keep_last=2)
    assert out is not None
    envoye = provider.calls[0]["messages"][0]["content"]
    # Le résumé précédent est réinjecté TEL QUEL, en tête, une seule fois : il
    # sert de contexte au nouveau résumé au lieu d'être re-résumé.
    assert "fait durable A" in envoye
    assert envoye.count(SUMMARY_PREFIX) == 1
    a_resumer = envoye.split("ÉCHANGES À RÉSUMER :")[1]
    assert SUMMARY_PREFIX not in a_resumer


async def test_compaction_ratee_conserve_lhistorique():
    """Une compaction impossible ne doit pas faire échouer le run : on
    continue avec l'historique complet, plus cher mais correct."""

    class Casse:
        async def generate(self, *a, **k):
            raise RuntimeError("503")

    assert await compact(hist(10), provider=Casse(), keep_last=2) is None
    assert await compact(hist(10), provider=SummarizerProvider(""), keep_last=2) is None


async def test_historique_trop_court_nest_pas_compacte():
    assert await compact(hist(2), provider=SummarizerProvider(), keep_last=3) is None


async def test_compaction_reecrit_la_session():
    """Sans réécriture, on repaierait un appel de compaction à chaque tour."""
    store = InMemoryStore()
    await store.append("s", hist(10))
    main = FakeMain([resp(text="ok")])
    agent = make_agent(
        main,
        memory=store,
        extra_providers={"PETIT": SummarizerProvider()},
        settings=SettingsStub(compact_over_tokens=50),
    )
    agent._settings.memory.compact_llm = "PETIT"
    await agent.run("suite", session_id="s")

    stored = await store.load("s")
    assert stored[0]["content"].startswith(SUMMARY_PREFIX)
    # 1 résumé + 2 tours conservés + le tour courant (user + assistant).
    assert len(stored) == 5


async def test_le_cout_de_la_compaction_est_compte():
    """L'appel de résumé consomme des tokens : il doit apparaître dans la
    ventilation, sinon on ne peut pas vérifier que l'opération est rentable."""
    store = InMemoryStore()
    await store.append("s", hist(10))

    class Counting(SummarizerProvider):
        async def generate(self, system, messages, **kw):
            from loom_ia.usage import Pricing, record_usage

            record_usage("PETIT", Usage(input=900, output=40, calls=1), Pricing(1.0, 1.0))
            return await super().generate(system, messages, **kw)

    agent = make_agent(
        FakeMain([resp(text="ok")]),
        memory=store,
        extra_providers={"PETIT": Counting()},
        settings=SettingsStub(compact_over_tokens=50),
    )
    agent._settings.memory.compact_llm = "PETIT"
    await agent.run("suite", session_id="s")
    assert "compaction" in agent.last_usage.by_role


# --------------------------------------------------------------------------- #
# Bloc D — métriques
# --------------------------------------------------------------------------- #
async def test_recorder_null_par_defaut():
    assert Metrics().enabled is False
    assert Metrics(NullRecorder()).enabled is False


async def test_jsonl_ecrit_des_lignes_plates(tmp_path):
    """Format plat : chargeable tel quel dans DuckDB ou pandas, sans étape de
    transformation."""
    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)
    metrics = Metrics(recorder)
    with run_scope("s1"), metrics_scope(metrics):
        await metrics.llm(
            "M3", usage=Usage(input=10, output=2, calls=1), latency_ms=12.0,
            stop_reason="end", cost_usd=0.001,
        )
        await metrics.tool("echo", latency_ms=3.0, ok=True, size=5)
    await metrics.aclose()

    lignes = [
        json.loads(x)
        for x in (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [x["kind"] for x in lignes] == ["llm", "tool"]
    assert lignes[0]["session_id"] == "s1"
    assert lignes[0]["total_tokens"] == 12
    assert lignes[1]["extra"]["output_chars"] == 5


async def test_evenement_de_run_porte_la_ventilation(tmp_path):
    from loom_ia.usage import Pricing, record_usage, role_scope

    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)
    metrics = Metrics(recorder)
    with run_scope("s"), metrics_scope(metrics):
        with role_scope("main"):
            record_usage("M3", Usage(input=100, output=10, calls=1), Pricing(1.0, 1.0))
        await metrics.run(latency_ms=5.0, iterations=1, ok=True)
    await metrics.aclose()

    event = json.loads((tmp_path / "m.jsonl").read_text(encoding="utf-8").strip())
    assert event["kind"] == "run"
    assert event["extra"]["by_role"] == {"main": 110}
    assert event["cost_usd"] > 0


async def test_tampon_vide_a_la_fermeture(tmp_path):
    """Les derniers événements d'un run court seraient sinon perdus."""
    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=100)
    metrics = Metrics(recorder)
    with run_scope("s"), metrics_scope(metrics):
        await metrics.tool("echo", latency_ms=1.0, ok=True)
    assert not (tmp_path / "m.jsonl").exists()
    await metrics.aclose()
    assert (tmp_path / "m.jsonl").read_text(encoding="utf-8").strip()


async def test_disque_indisponible_ne_fait_pas_tomber_lagent(tmp_path):
    """La mesure est accessoire, la réponse ne l'est pas."""
    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)

    def boom(lines):
        raise OSError("disque plein")

    recorder._append = boom
    metrics = Metrics(recorder)
    with run_scope("s"), metrics_scope(metrics):
        await metrics.tool("echo", latency_ms=1.0, ok=True)  # ne lève pas


async def test_outils_mesures_par_lagent(tmp_path):
    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)
    main = FakeMain([resp(calls=[ToolCall("c1", "echo", {"a": 1})]), resp(text="fini")])
    agent = make_agent(main, tools=[EchoTool()])
    agent._metrics = Metrics(recorder)
    await agent.run("vas-y")
    await agent._metrics.aclose()

    kinds = [
        json.loads(x)["kind"]
        for x in (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "tool" in kinds and "run" in kinds


# --------------------------------------------------------------------------- #
# Métriques — le compte de tours ne doit pas mentir
# --------------------------------------------------------------------------- #
async def test_iterations_compte_les_tours_pas_les_appels(tmp_path):
    """Un tour qui déclenche trois outils en parallèle vaut UN tour et quatre
    appels LLM. Confondre les deux ferait croire à une boucle qui s'emballe là
    où l'agent a simplement bien parallélisé."""
    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)
    main = FakeMain([
        resp(calls=[ToolCall("c1", "echo", {"a": 1}), ToolCall("c2", "b", {})]),
        resp(text="fini"),
    ])
    agent = make_agent(main, tools=[EchoTool(), EchoTool(name="b")])
    agent._metrics = Metrics(recorder)
    await agent.run("vas-y")
    await agent._metrics.aclose()

    run = next(
        json.loads(x)
        for x in (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(x)["kind"] == "run"
    )
    assert run["extra"]["iterations"] == 2  # deux tours de boucle
    assert run["extra"]["calls"] == 0  # les fakes ne comptabilisent pas


async def test_iterations_sur_court_circuit_terminal(tmp_path):
    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)
    spec = FakeSpecialist("REFORMULÉ")
    outil = LLMTool("reformulate", "d", SCHEMA_STRICT, llm="SPEC", terminal=True)
    main = FakeMain([resp(calls=[ToolCall("c1", "reformulate", {"n": 1})])])
    agent = make_agent(main, tools=[outil], extra_providers={"SPEC": spec})
    agent._metrics = Metrics(recorder)
    assert await agent.run("reformule") == "REFORMULÉ"
    await agent._metrics.aclose()

    run = next(
        json.loads(x)
        for x in (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(x)["kind"] == "run"
    )
    assert run["extra"]["iterations"] == 1


# --------------------------------------------------------------------------- #
# Masquage des rôles vision sans image
# --------------------------------------------------------------------------- #
class VisionRole(Tool):
    def __init__(self):
        self.name = "etat_des_lieux"
        self.description = "d"
        self.input_schema = {"type": "object"}
        self.vision = True

    async def run(self, ctx, **params):
        return "vu"


async def test_role_vision_masque_sans_image():
    """Mesuré en éval : sans ce filtre, l'orchestrateur appelle le rôle,
    récupère une erreur, puis refait un tour pour répondre — 2 itérations et
    ~6 s pour dire « envoyez une photo »."""
    main = FakeMain([resp(text="Merci de joindre une photo.")])
    agent = make_agent(main, tools=[VisionRole(), EchoTool()])
    await agent.run("fais l'état des lieux")

    exposes = [t["name"] for t in main.calls[0]["tools"]]
    assert exposes == ["echo"]
    assert len(main.calls) == 1  # un seul tour, pas d'aller-retour perdu


async def test_role_vision_expose_avec_image():
    from loom_ia.llm.base import Image

    main = FakeMain([resp(text="ok")])
    agent = make_agent(main, tools=[VisionRole(), EchoTool()])
    img = Image(data="AAAA", media_type="image/png")
    await agent.run("état des lieux", images=[img])

    exposes = sorted(t["name"] for t in main.calls[0]["tools"])
    assert exposes == ["echo", "etat_des_lieux"]


async def test_metrique_iterations_compte_les_tours_pas_les_appels(tmp_path):
    """Un rôle terminal court-circuite : 2 appels LLM pour 1 seul tour de
    boucle. Confondre les deux rendrait la métrique incomparable à
    max_iterations."""
    from loom_ia.usage import Pricing, record_usage

    class CountingSpec(FakeSpecialist):
        async def generate(self, *a, **k):
            record_usage("SPEC", Usage(input=1, output=1, calls=1), Pricing(1.0, 1.0))
            return await super().generate(*a, **k)

    class CountingMain2(FakeMain):
        async def generate(self, *a, **k):
            record_usage("FAKE", Usage(input=1, output=1, calls=1), Pricing(1.0, 1.0))
            return await super().generate(*a, **k)

    recorder = JsonlRecorder(tmp_path / "m.jsonl", buffer_size=1)
    terminal = LLMTool("reformulate", "d", {"type": "object"}, llm="SPEC", terminal=True)
    main = CountingMain2([resp(calls=[ToolCall("c1", "reformulate", {"input": "x"})])])
    agent = make_agent(
        main, tools=[terminal], extra_providers={"SPEC": CountingSpec("REFORMULÉ")}
    )
    agent._metrics = Metrics(recorder)
    await agent.run("reformule")
    await agent._metrics.aclose()

    run_ev = [
        json.loads(x)
        for x in (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(x)["kind"] == "run"
    ][0]
    assert run_ev["extra"]["calls"] == 2  # main + spécialiste
    assert run_ev["extra"]["iterations"] == 1  # un seul tour de boucle

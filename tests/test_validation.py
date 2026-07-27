"""Tests du contrat de sortie et du juge sémantique (bloc A)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from loom_ia.llm.base import LLMResponse
from loom_ia.usage import Usage
from loom_ia.validation.base import (
    JsonSchema,
    MaxChars,
    NonEmpty,
    OutputContract,
    Regex,
    ValidationResult,
    build_contract,
    extract_json,
)
from loom_ia.validation.judge import LONE, Criterion, LLMJudge, build_judge

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["piece", "proprete"],
    "properties": {
        "piece": {"type": "string"},
        "proprete": {"enum": ["propre", "acceptable", "sale"]},
    },
}


def cfg(**kw):
    base = dict(
        non_empty=True,
        json_schema=None,
        max_chars=None,
        must_match=None,
        must_not_match=None,
        repair_attempts=1,
        on_failure="error",
    )
    base.update(kw)
    return SimpleNamespace(**base)


# --------------------------------------------------------------- extract_json
def test_json_entoure_de_backticks_est_accepte():
    """On TOLÈRE à la lecture ce qu'on interdit dans le prompt : refuser une
    sortie correcte pour trois backticks coûte un tour de réparation."""
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_json_avec_preambule_est_extrait():
    assert extract_json('Voici le résultat :\n{"a": 1}\nVoilà.') == {"a": 1}


def test_tableau_racine_accepte():
    assert extract_json("[1, 2]") == [1, 2]


def test_texte_sans_json_leve():
    with pytest.raises(ValueError, match="aucun JSON"):
        extract_json("désolé, je n'ai pas compris")


# ---------------------------------------------------------------- validateurs
async def test_non_empty():
    assert (await NonEmpty().check("x")).ok
    assert not (await NonEmpty().check("   ")).ok


async def test_schema_conforme_renvoie_la_forme_canonique():
    """Le modèle a peut-être entouré son JSON de backticks : on renvoie la
    forme propre, pas la sienne."""
    result = await JsonSchema(SCHEMA).check('```json\n{"piece": "cuisine", "proprete": "propre"}\n```')
    assert result.ok
    assert result.value == '{"piece": "cuisine", "proprete": "propre"}'


async def test_cle_en_trop_refusee():
    """additionalProperties:false transforme « n'ajoute aucune clé » d'une
    consigne souvent suivie en une contrainte toujours tenue."""
    result = await JsonSchema(SCHEMA).check('{"piece": "x", "proprete": "propre", "avis": "sympa"}')
    assert not result.ok
    assert "avis" in result.reason


async def test_message_derreur_actionnable():
    """C'est ce message que le modèle lit pour se corriger : il doit nommer le
    champ, pas dire « schéma invalide »."""
    result = await JsonSchema(SCHEMA).check('{"piece": "x", "proprete": "nickel"}')
    assert "proprete" in result.reason


def test_schema_malforme_leve_a_la_construction():
    """Un schéma cassé dans settings.json doit échouer au démarrage de
    l'agent, pas au 400e appel."""
    with pytest.raises(Exception):
        JsonSchema({"type": "objet-qui-nexiste-pas"})


async def test_regex_et_max_chars():
    assert not (await Regex("```", must_match=False).check("```json")).ok
    assert (await Regex("^facture$").check("facture")).ok
    assert not (await MaxChars(5).check("beaucoup trop long")).ok


# -------------------------------------------------------------------- contrat
async def test_reparation_rejoue_en_conversation():
    """Le modèle doit voir sa propre sortie fautive ET le diagnostic. Un
    simple « recommence » reproduit la même erreur."""
    essais: list[list[dict]] = []
    sorties = ['{"piece": "x"}', '{"piece": "x", "proprete": "propre"}']

    async def produce(extra):
        essais.append(extra)
        return sorties[len(essais) - 1]

    contract = OutputContract([JsonSchema(SCHEMA)], repair_attempts=1)
    out = await contract.enforce(produce, role="edl")

    assert out == '{"piece": "x", "proprete": "propre"}'
    assert essais[0] == []  # premier essai : conversation vierge
    assert [m["role"] for m in essais[1]] == ["assistant", "user"]
    assert essais[1][0]["content"] == '{"piece": "x"}'
    assert "proprete" in essais[1][1]["content"]


async def test_echec_definitif_leve():
    """C'est la clé de voûte : ValueError devient ToolResult(is_error=True)
    dans _exec_tool, ce qui désactive le court-circuit terminal."""

    async def produce(extra):
        return "pas du json"

    contract = OutputContract([JsonSchema(SCHEMA)], repair_attempts=1)
    with pytest.raises(ValueError, match="invalide après 2"):
        await contract.enforce(produce, role="edl")


async def test_passthrough_laisse_passer():
    async def produce(extra):
        return "pas du json"

    contract = OutputContract([JsonSchema(SCHEMA)], repair_attempts=0, on_failure="passthrough")
    assert await contract.enforce(produce, role="edl") == "pas du json"


async def test_tous_les_validateurs_sont_evalues():
    """Le retour de réparation doit lister TOUS les problèmes d'un coup,
    plutôt que d'en faire découvrir un par tour."""
    contract = OutputContract([NonEmpty(), MaxChars(3), Regex("```", False)])
    ok, reason, _ = await contract.run_checks("```beaucoup trop long")
    assert not ok
    assert "max_chars" in reason
    assert "regex" in reason


async def test_zero_reparation_un_seul_essai():
    appels = []

    async def produce(extra):
        appels.append(1)
        return ""

    with pytest.raises(ValueError):
        await OutputContract([NonEmpty()], repair_attempts=0).enforce(produce, role="r")
    assert len(appels) == 1


# -------------------------------------------------------------------- fabrique
def test_role_sans_contrat_ne_coute_rien():
    assert build_contract(None) is None
    assert build_contract(cfg(non_empty=False)) is None


def test_fabrique_assemble_les_validateurs():
    contract = build_contract(cfg(json_schema=SCHEMA, max_chars=100, must_not_match="`"))
    assert contract is not None
    assert [v.name for v in contract.validators] == [
        "non_empty",
        "json_schema",
        "max_chars",
        "regex",
    ]


# ------------------------------------------------------------------------ juge
class FakeJudgeProvider:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0
        self.dernier_max_tokens = None

    async def generate(self, system, messages, **kw):
        self.calls += 1
        self.dernier_max_tokens = kw.get("max_tokens")
        return LLMResponse(text=self.reply, model="juge", usage=Usage(input=1, output=1, calls=1))


class Ctx:
    def __init__(self, provider):
        self._p = provider

    def provider_by_id(self, llm_id):
        return self._p

    @property
    def images(self):
        return []


async def test_juge_non_bloquant_mesure_sans_refuser():
    """Mode de production : un juge bloquant double la latence perçue et
    ajoute un point de défaillance non déterministe sur le chemin critique."""
    reponse = '{"verdicts": [{"critere": "principal", "score": 0.2, "raison": "flou"}]}'
    ctx = Ctx(FakeJudgeProvider(reponse))
    verdicts = await LLMJudge.single("J", "c").evaluate(ctx, "d", "r")
    assert [v.ok for v in verdicts] == [True]
    assert verdicts[0].score == 0.2


async def test_juge_bloquant_refuse_sous_le_seuil():
    reponse = '{"verdicts": [{"critere": "principal", "score": 0.2, "raison": "non"}]}'
    ctx = Ctx(FakeJudgeProvider(reponse))
    juge = LLMJudge.single("J", "c", blocking=True, min_score=0.7)
    assert [v.ok for v in await juge.evaluate(ctx, "d", "r")] == [False]


async def test_juge_en_panne_ne_bloque_rien():
    """Un juge muet ne doit pas faire tomber une réponse par ailleurs
    correcte, ni empoisonner la moyenne des métriques."""

    class Casse:
        async def generate(self, *a, **k):
            raise RuntimeError("503")

    verdicts = await LLMJudge.single("J", "c", blocking=True).evaluate(Ctx(Casse()), "d", "r")
    assert [v.ok for v in verdicts] == [True]
    assert verdicts[0].score is None


async def test_juge_reponse_illisible_ne_bloque_pas():
    ctx = Ctx(FakeJudgeProvider("je pense que c'est plutôt bien"))
    juge = LLMJudge.single("J", "c", blocking=True)
    assert [v.ok for v in await juge.evaluate(ctx, "d", "r")] == [True]


def test_echantillonnage():
    assert LLMJudge.single("J", "c", sample_rate=1.0).should_run()
    assert not LLMJudge.single("J", "c", sample_rate=0.0).should_run()


# --------------------------------------------------------------------------- #
# Réparation pilotée par le juge
# --------------------------------------------------------------------------- #
class JugeScripte(LLMJudge):
    """Juge dont les verdicts sont scriptés.

    Sous-classe plutôt que monkeypatch : LLMJudge est un dataclass `slots`,
    donc ses attributs ne se remplacent pas à chaud — et c'est très bien ainsi.
    """

    def __init__(self, scores, blocking=True, min_score=0.7, **kw):
        super().__init__(
            llm="J",
            criteria=[Criterion(LONE, "Aucun montant inventé.", min_score, blocking)],
            **kw,
        )
        self._scores = list(scores)

    async def evaluate(self, ctx, demande, reponse):
        """Un verdict par critère, comme le vrai evaluate().

        MÊME règle : un critère non bloquant vaut toujours ok — le juge
        mesure, il ne gêne pas. Un double qui s'écarte du contrat réel teste
        autre chose que le code livré.
        """
        verdicts = []
        for critere in self.criteria:
            score = self._scores.pop(0)
            ok = (not critere.blocking) or score >= critere.min_score
            verdicts.append(ValidationResult(ok, critere.name, reason=f"score {score}", score=score))
        return verdicts


def judge_rendant(scores, **kw):
    return JugeScripte(scores, **kw)


async def test_le_specialiste_reecrit_apres_un_refus():
    """C'est LUI qui porte le prompt système du rôle. Laisser l'orchestrateur
    corriger perdrait ce travail — ce que `terminal: true` cherche à éviter."""
    essais: list[list[dict]] = []
    # `enforce` REÇOIT la sortie initiale (produite par le contrat en amont) :
    # `validated` ne sert qu'aux réécritures.
    reecritures = ["selon les délais du devis"]

    async def validated(extra):
        essais.append(extra)
        return reecritures.pop(0)

    juge = judge_rendant([0.3, 0.9])
    out = await juge.enforce(
        validated,
        "intervention sous 48h",
        ctx=None,
        role="relance",
        demande="relance le client",
    )

    assert out == "selon les délais du devis"
    # Un seul appel de réécriture : la sortie initiale est fournie, pas produite.
    assert len(essais) == 1
    assert [m["role"] for m in essais[0]] == ["assistant", "user"]
    assert essais[0][0]["content"] == "intervention sous 48h"


async def test_le_message_de_reparation_rappelle_le_critere():
    """Sans le critère, le modèle connaît son erreur mais pas la règle, et
    corrige à l'aveugle."""
    essais: list[list[dict]] = []

    async def validated(extra):
        essais.append(extra)
        return "corrigé"

    juge = judge_rendant([0.2, 0.95])
    await juge.enforce(validated, "fautif", ctx=None, role="r", demande="d")

    message = essais[0][1]["content"]
    assert "Aucun montant inventé." in message  # la RÈGLE
    assert "score 0.2" in message  # le MOTIF


async def test_refus_persistant_leve():
    async def validated(extra):
        return "toujours faux"

    juge = judge_rendant([0.1, 0.2])
    with pytest.raises(ValueError, match="rejetée par le juge après 2"):
        await juge.enforce(validated, "faux", ctx=None, role="r", demande="d")


async def test_passthrough_laisse_partir_avec_un_log():
    async def validated(extra):
        return "toujours faux"

    juge = judge_rendant([0.1, 0.2], on_failure="passthrough")
    out = await juge.enforce(validated, "faux", ctx=None, role="r", demande="d")
    assert out == "toujours faux"


async def test_juge_non_bloquant_ne_reecrit_jamais():
    """Non bloquant = MESURE. Déclencher une réécriture serait interférer,
    donc facturer et ralentir un rôle qu'on avait choisi de ne pas gêner."""
    essais = []

    async def validated(extra):
        essais.append(extra)
        return "réécrit"

    juge = judge_rendant([0.1], blocking=False)
    out = await juge.enforce(validated, "original", ctx=None, role="r", demande="d")
    assert out == "original"
    assert essais == []


async def test_zero_reparation_refuse_directement():
    async def validated(extra):
        raise AssertionError("ne doit pas être appelé")

    juge = judge_rendant([0.1], repair_attempts=0)
    with pytest.raises(ValueError, match="après 1"):
        await juge.enforce(validated, "faux", ctx=None, role="r", demande="d")


async def test_chaque_verdict_est_mesure():
    """Sans le numéro d'essai, impossible de mesurer si la réparation
    fonctionne — la seule question qui compte pour régler repair_attempts."""

    class Metrics:
        def __init__(self):
            self.vus = []

        async def validation(self, role, **kw):
            self.vus.append(kw)

    async def validated(extra):
        return "corrigé"

    metrics = Metrics()
    await judge_rendant([0.3, 0.9]).enforce(validated, "f", ctx=None, role="r", demande="d", metrics=metrics)
    assert [v["attempt"] for v in metrics.vus] == [1, 2]
    assert [v["ok"] for v in metrics.vus] == [False, True]
    assert all(v["checker"].startswith("judge:") for v in metrics.vus)


async def test_la_reecriture_repasse_par_le_contrat():
    """Une correction sémantique peut casser la structure : le schéma doit
    être revérifié, sinon on échange un défaut contre un autre."""
    # Ce que le spécialiste produit APRÈS le refus du juge :
    productions = [
        "je retire le délai",  # correction sémantique… mais plus du JSON
        '{"montant": 100}',  # réparation déclenchée par le contrat
    ]
    appels: list[list[dict]] = []

    async def produce(extra):
        appels.append(extra)
        return productions.pop(0)

    contract = OutputContract([JsonSchema({"type": "object"})], repair_attempts=1)

    async def validated(extra):
        return await contract.enforce(produce, role="r", seed=extra)

    juge = judge_rendant([0.2, 0.9])
    out = await juge.enforce(
        validated,
        '{"montant": 100, "delai": "48h"}',  # valide, mais refusé par le juge
        ctx=None,
        role="r",
        demande="d",
    )
    # Le schéma est revérifié après la réécriture : la sortie finale est du
    # JSON valide, pas la prose que le modèle avait rendue.
    assert out == '{"montant": 100}'
    assert len(appels) == 2
    # Le premier essai porte le reproche du juge, le second celui du contrat.
    assert "évaluateur" in appels[0][1]["content"]
    assert "invalide" in appels[1][1]["content"]


# --------------------------------------------------------------------------- #
# Plusieurs critères d'acceptation
# --------------------------------------------------------------------------- #
ENGAGEMENTS = Criterion(
    "engagements",
    "Ne doit mentionner aucun montant, délai ou remise absent du devis.",
    min_score=0.8,
    blocking=True,
)
TON = Criterion("ton", "Vouvoiement, aucune formule familière.", min_score=0.6)


def verdicts_json(*paires):
    items = ", ".join(f'{{"critere": "{nom}", "score": {score}, "raison": "r-{nom}"}}' for nom, score in paires)
    return f'{{"verdicts": [{items}]}}'


async def test_n_criteres_en_un_seul_appel():
    """Des juges séparés multiplieraient le coût par le nombre de règles,
    alors qu'en noter plusieurs sur un même texte ne demande qu'une lecture."""
    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.9), ("ton", 0.5)))
    juge = LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON])
    verdicts = await juge.evaluate(Ctx(provider), "d", "r")

    assert provider.calls == 1
    assert [v.checker for v in verdicts] == ["engagements", "ton"]
    assert [v.score for v in verdicts] == [0.9, 0.5]


async def test_consequence_par_critere():
    """Le point de tout le format : « aucun montant inventé » doit empêcher
    l'envoi, « ton professionnel » doit seulement se mesurer. Un score unique
    obligerait à choisir entre les deux."""
    # Les deux sont sous leur seuil…
    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.3), ("ton", 0.2)))
    verdicts = await LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON]).evaluate(Ctx(provider), "d", "r")
    # …mais seul le critère bloquant refuse.
    assert [(v.checker, v.ok) for v in verdicts] == [("engagements", False), ("ton", True)]
    # Le score du critère non bloquant remonte quand même : il est mesuré.
    assert verdicts[1].score == 0.2


async def test_un_critere_non_bloquant_seul_ne_declenche_rien():
    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.95), ("ton", 0.1)))
    essais = []

    async def validated(extra):
        essais.append(extra)
        return "réécrit"

    juge = LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON])
    out = await juge.enforce(validated, "original", ctx=Ctx(provider), role="relance", demande="d")
    assert out == "original"
    assert essais == []


async def test_la_reparation_ne_porte_que_les_criteres_bloquants():
    """Y ajouter les autres diluerait la correction : on demande de retirer un
    délai inventé, pas de peaufiner le style au même moment."""
    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.2), ("ton", 0.1)))
    essais = []

    async def validated(extra):
        essais.append(extra)
        provider.reply = verdicts_json(("engagements", 0.95), ("ton", 0.1))
        return "corrigé"

    juge = LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON])
    out = await juge.enforce(validated, "fautif", ctx=Ctx(provider), role="relance", demande="d")

    assert out == "corrigé"
    message = essais[0][1]["content"]
    assert "engagements" in message
    assert "ton" not in message.replace("Ta réponse", "")  # le non-bloquant est absent
    assert "montant, délai ou remise" in message  # la règle, pas seulement le motif


async def test_un_critere_oublie_par_le_juge_devient_neutre():
    """Un modèle qui saute un critère ne doit pas faire tomber les autres."""
    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.9)))
    verdicts = await LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON]).evaluate(Ctx(provider), "d", "r")
    assert [v.ok for v in verdicts] == [True, True]
    assert verdicts[1].score is None
    assert verdicts[1].reason == "non évalué"


async def test_un_score_illisible_naffecte_que_son_critere():
    provider = FakeJudgeProvider(
        '{"verdicts": [{"critere": "engagements", "score": "beaucoup"}, '
        '{"critere": "ton", "score": 0.9, "raison": "ok"}]}'
    )
    verdicts = await LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON]).evaluate(Ctx(provider), "d", "r")
    assert verdicts[0].score is None and verdicts[0].ok is True
    assert verdicts[1].score == 0.9


async def test_un_evenement_de_metrique_par_critere():
    """C'est ce qui répond à « quel critère dérive depuis que j'ai changé de
    modèle ». Une moyenne agrégée ne le dirait pas."""

    class Metrics:
        def __init__(self):
            self.vus = []

        async def validation(self, role, **kw):
            self.vus.append(kw)

    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.9), ("ton", 0.4)))
    metrics = Metrics()
    await LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON]).enforce(
        lambda extra: None,
        "sortie",
        ctx=Ctx(provider),
        role="relance",
        demande="d",
        metrics=metrics,
    )
    assert [v["checker"] for v in metrics.vus] == ["judge:engagements", "judge:ton"]
    assert [v["score"] for v in metrics.vus] == [0.9, 0.4]


def test_la_forme_chaine_de_config_reste_equivalente():
    """La config existante ne doit pas bouger : une chaîne = un critère unique
    qui reprend les min_score/blocking du bloc.

    La normalisation vit dans build_judge — la CONFIG est permissive, l'objet
    runtime est strictement typé."""
    juge = build_judge(
        SimpleNamespace(
            llm="J",
            criteria="Aucun montant inventé.",
            min_score=0.8,
            blocking=True,
            sample_rate=1.0,
            repair_attempts=1,
            on_failure="error",
        )
    )
    assert juge is not None
    assert len(juge.criteria) == 1
    assert juge.criteria[0] == Criterion("principal", "Aucun montant inventé.", 0.8, True)
    assert juge.blocks is True


def test_la_forme_liste_de_config():
    juge = build_judge(
        SimpleNamespace(
            llm="J",
            criteria=[
                SimpleNamespace(name="a", rule="ra", min_score=0.9, blocking=True),
                SimpleNamespace(name="b", rule="rb", min_score=0.5, blocking=False),
            ],
            min_score=0.7,
            blocking=False,
            sample_rate=1.0,
            repair_attempts=1,
            on_failure="error",
        )
    )
    assert juge is not None
    assert [c.name for c in juge.criteria] == ["a", "b"]
    # Les seuils du BLOC sont ignorés : chaque critère porte les siens.
    assert [c.min_score for c in juge.criteria] == [0.9, 0.5]
    assert juge.blocks is True


async def test_blocks_est_faux_sans_critere_bloquant():
    assert LLMJudge(llm="J", criteria=[TON]).blocks is False
    assert LLMJudge(llm="J", criteria=[TON, ENGAGEMENTS]).blocks is True


async def test_le_budget_de_sortie_suit_le_nombre_de_criteres():
    """Un plafond fixe tronquerait le JSON dès le troisième verdict — et un
    JSON tronqué rend TOUS les verdicts illisibles, pas seulement le dernier."""
    provider = FakeJudgeProvider(verdicts_json(("engagements", 0.9), ("ton", 0.9)))
    await LLMJudge(llm="J", criteria=[ENGAGEMENTS, TON]).evaluate(Ctx(provider), "d", "r")
    assert provider.dernier_max_tokens == 128 + 128 * 2

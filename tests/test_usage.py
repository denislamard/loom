"""Tests du composant de comptabilité des tokens.

Le cœur : les deux fournisseurs ne comptent PAS la même chose (Anthropic
exclut le cache de son `input_tokens`, OpenAI l'inclut dans `prompt_tokens`).
Toute la valeur du module tient dans cette normalisation — c'est donc le
premier test.
"""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError
from types import SimpleNamespace as NS

import pytest

from loom_ia.usage import (
    Budget,
    ContextOverflow,
    Entry,
    InMemoryUsageStore,
    JsonUsageStore,
    Pricing,
    Usage,
    build_usage_store,
    check_context,
    estimate_tokens,
    format_cost,
    record_usage,
    role_scope,
    run_scope,
)


def anthropic_resp(input_=1200, output=300, read=8000, write=500):
    return NS(
        model="claude-haiku",
        usage=NS(
            input_tokens=input_,
            output_tokens=output,
            cache_read_input_tokens=read,
            cache_creation_input_tokens=write,
        ),
    )


def openai_resp(prompt=9700, completion=300, cached=8500, reasoning=180):
    return NS(
        model="gpt-oss",
        usage=NS(
            prompt_tokens=prompt,
            completion_tokens=completion,
            prompt_tokens_details=NS(cached_tokens=cached),
            completion_tokens_details=NS(reasoning_tokens=reasoning),
        ),
    )


# --------------------------------------------------------------- normalisation
def test_les_deux_providers_donnent_le_meme_prompt():
    """9 700 tokens de prompt des deux côtés, exprimés différemment par les
    APIs. Sans normalisation, additionner M3 et GPT-OSS donne un nombre faux."""
    a = Usage.from_anthropic(anthropic_resp(1200, 300, 8000, 500))
    o = Usage.from_openai(openai_resp(9700, 300, 8500, 180))
    assert a.prompt == o.prompt == 9700
    # prompt_tokens INCLUAIT les 8 500 tokens de cache : ils sont retirés.
    assert o.input == 1200
    assert a.input == 1200


def test_reasoning_nest_pas_ajoute_au_total():
    """Les tokens de raisonnement sont DÉJÀ dans output. Les additionner
    doublerait le coût affiché de tout modèle à thinking."""
    u = Usage.from_openai(openai_resp(1000, 400, 0, 250))
    assert u.output == 400
    assert u.reasoning == 250
    assert u.total == 1400


def test_usage_absent_marque_estimated_sans_lever():
    """Un endpoint compatible qui omet `usage` ne doit pas jeter une réponse
    correcte — et déjà payée — sur un AttributeError."""
    u = Usage.from_openai(NS(model="local-qwen"))
    assert u == Usage(calls=1, estimated=True)
    assert Usage.from_anthropic(NS(model="x")).estimated is True


def test_cached_tokens_incoherent_ne_donne_pas_dinput_negatif():
    u = Usage.from_openai(openai_resp(prompt=100, cached=500))
    assert u.input == 0


def test_addition_propage_le_drapeau_estime():
    total = Usage(input=10, calls=1) + Usage(calls=1, estimated=True)
    assert total.estimated is True
    assert total.calls == 2


def test_usage_est_immuable():
    """Un Usage est un FAIT mesuré : le muter en place corromprait les totaux
    de tout registre qui en détient une référence."""
    u = Usage(input=1)
    with pytest.raises(FrozenInstanceError):
        u.input = 2  # type: ignore[misc]


def test_somme_native():
    assert sum([Usage(input=1), Usage(input=2)], Usage()).input == 3


# ------------------------------------------------------------------- tarifs
def test_paliers_de_cache_appliques():
    """Facturer le cache au tarif plein surestime massivement : ici 2,7x."""
    p = Pricing(input=1.0, output=5.0)
    reel = p.cost(Usage(input=1200, output=300, cache_read=8000, cache_write=500))
    naif = p.cost(Usage(input=9700, output=300))
    assert reel == pytest.approx(
        (1200 * 1.0 + 300 * 5.0 + 8000 * 0.10 + 500 * 1.25) / 1e6
    )
    assert naif > reel * 2.5


def test_multiplicateurs_surchargeables():
    p = Pricing.from_config({"input": 1.0, "output": 2.0, "cache_read": 0.0})
    assert p.cost(Usage(cache_read=1_000_000)) == 0.0


def test_sans_tarif_le_cout_est_nul_pas_une_erreur():
    """Un modèle local n'a pas de grille : refuser de tourner serait absurde."""
    assert Pricing.from_config(None).cost(Usage(input=10**6)) == 0.0
    assert Pricing.from_config({}).known is False


def test_format_cout_lisible_sur_de_petits_montants():
    assert format_cost(0.0000123) == "$0.000012"
    assert format_cost(1.5) == "$1.50"


# ------------------------------------------------------------------ registre
def test_ventilation_par_role_et_par_modele():
    a = Usage.from_anthropic(anthropic_resp())
    p = Pricing(input=1.0, output=5.0)
    with run_scope("s1") as ledger:
        with role_scope("main"):
            record_usage("M3", a, p)
            record_usage("M3", a, p)
        with role_scope("to_json"):
            record_usage("HAIKU", a, p)

    assert ledger.total.calls == 3
    assert ledger.by_role["main"].usage.calls == 2
    assert ledger.by_role["to_json"].usage.calls == 1
    assert set(ledger.by_model) == {"M3", "HAIKU"}
    assert ledger.cost == pytest.approx(
        ledger.by_role["main"].cost + ledger.by_role["to_json"].cost
    )


def test_hors_run_scope_aucun_effet_de_bord():
    """Un provider utilisé seul (script, test) doit fonctionner sans registre."""
    cost = record_usage("M3", Usage(input=100), Pricing(input=1.0))
    assert cost == pytest.approx(0.0001)


def test_runs_concurrents_ne_melangent_pas_leurs_compteurs():
    """La ContextVar isole : c'est toute la raison de ne pas mettre le
    registre sur l'Agent, qui est partagé."""

    async def un_run(name: str, n: int) -> int:
        with run_scope(name) as ledger:
            for _ in range(n):
                await asyncio.sleep(0)
                record_usage("M3", Usage(input=1, calls=1))
            return ledger.total.calls

    async def scenario():
        return await asyncio.gather(un_run("a", 3), un_run("b", 7))

    assert asyncio.run(scenario()) == [3, 7]


def test_rapport_mentionne_les_valeurs_estimees():
    with run_scope("s") as ledger:
        record_usage("local", Usage(calls=1, estimated=True))
        assert "estimé" in ledger.report()


# -------------------------------------------------------------------- budget
def test_plafond_de_run_sur_le_cout():
    with run_scope("s") as ledger:
        record_usage("M3", Usage(input=10**6), Pricing(input=1.0))
        assert Budget(max_cost_run=0.5).overrun(ledger) is not None
        assert Budget(max_cost_run=5.0).overrun(ledger) is None


def test_plafond_de_session_tient_compte_du_cumul_anterieur():
    """Dix runs à 3 000 tokens ne touchent aucun plafond de run mais coûtent
    autant qu'un run de 30 000 : c'est le plafond de session qui les voit."""
    before = Entry(usage=Usage(input=29_000), cost=0.9)
    with run_scope("s", before) as ledger:
        record_usage("M3", Usage(input=1_000), Pricing(input=1.0))
        assert Budget(max_tokens_run=10_000).overrun(ledger) is None
        assert Budget(max_tokens_session=30_000).overrun(ledger) is not None


def test_politique_de_depassement():
    with run_scope("s") as ledger:
        record_usage("M3", Usage(input=10**6), Pricing(input=1.0))
        # "finish" renvoie le motif : l'appelant sort par la porte commune.
        assert Budget(max_cost_run=0.1, on_exceed="finish").enforce(ledger)
        # "warn" mesure sans appliquer.
        assert Budget(max_cost_run=0.1, on_exceed="warn").enforce(ledger) is None
        with pytest.raises(RuntimeError):
            Budget(max_cost_run=0.1, on_exceed="raise").enforce(ledger)


def test_budget_vide_est_inactif():
    assert Budget().active is False


# ------------------------------------------------------------------ contexte
def test_contexte_hors_fenetre_leve_avant_lappel():
    with pytest.raises(ContextOverflow):
        check_context(
            "s", [{"role": "user", "content": "x" * 900_000}], 8000, 200_000, "HAIKU"
        )


def test_la_marge_de_generation_est_comptee():
    """Un prompt qui tient seul mais pas avec max_tokens doit être refusé :
    la fenêtre borne l'entrée PLUS la sortie."""
    messages = [{"role": "user", "content": "x" * 34_000}]  # ~9 500 tokens
    check_context("", messages, 400, 10_000, "m")
    with pytest.raises(ContextOverflow):
        check_context("", messages, 2_000, 10_000, "m")


def test_sans_fenetre_declaree_aucune_verification():
    assert (
        check_context("", [{"role": "user", "content": "x" * 10**6}], 8000, None, "m")
        > 0
    )


def test_les_images_sont_comptees_au_forfait():
    """Le base64 d'une image pèse des centaines de milliers de caractères
    pour ~1 500 tokens réels : la compter au ratio texte serait absurde."""
    bloc = {"type": "image", "source": {"data": "A" * 500_000}}
    assert estimate_tokens([bloc]) < 2_000


# --------------------------------------------------------------------- store
async def test_store_json_cumule_et_survit_au_redemarrage(tmp_path):
    store = JsonUsageStore(tmp_path)
    await store.add("denis-1", Usage(input=100, output=10, calls=1), 0.01)
    await store.add("denis-1", Usage(input=50, output=5, calls=1), 0.02)

    relu = JsonUsageStore(tmp_path)  # nouveau process
    entry = await relu.load("denis-1")
    assert entry.usage.input == 150
    assert entry.usage.calls == 2
    assert entry.cost == pytest.approx(0.03)


async def test_store_json_ecritures_concurrentes_sur_une_session(tmp_path):
    """Lecture-modification-écriture sous verrou : sans lui, le perdant voit
    sa consommation disparaître du cumul, donc du plafond."""
    store = JsonUsageStore(tmp_path)
    await asyncio.gather(
        *(store.add("s", Usage(input=1, calls=1), 0.001) for _ in range(20))
    )
    entry = await store.load("s")
    assert entry.usage.calls == 20


async def test_store_json_fichier_corrompu_ne_fait_pas_echouer(tmp_path):
    (tmp_path / "s.usage.json").write_text("{cassé", encoding="utf-8")
    assert (await JsonUsageStore(tmp_path).load("s")) == Entry()


async def test_session_inconnue_renvoie_un_cumul_vide(tmp_path):
    assert (await JsonUsageStore(tmp_path).load("jamais-vue")).usage.calls == 0


def test_backend_inconnu_leve():
    with pytest.raises(ValueError):
        build_usage_store(NS(backend="redis", path=None))


async def test_store_ram_ne_partage_pas_de_reference():
    """Entry est mutable : rendre l'objet stocké ferait grandir rétroactivement
    le `session_before` d'un registre au moment où le run écrit son total —
    la consommation du run serait comptée deux fois dans session_total."""
    store = InMemoryUsageStore()
    await store.add("s", Usage(input=100, calls=1), 0.01)
    avant = await store.load("s")
    await store.add("s", Usage(input=100, calls=1), 0.01)
    assert avant.usage.input == 100
    assert (await store.load("s")).usage.input == 200

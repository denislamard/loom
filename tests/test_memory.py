"""Tests de la couche mémoire : pipeline d'assainissement + backends."""

from __future__ import annotations

import asyncio

import pytest

from loom_ia.memory.base import (
    MAX_STORED_TOOL_RESULT,
    build_memory_store,
    collapse_tool_turns,
    sanitize_for_storage,
    strip_media,
    strip_thinking,
    to_jsonable,
)
from loom_ia.memory.in_memory import InMemoryStore
from loom_ia.memory.json_file import JsonFileStore


class FakeSDKBlock:
    """Simule un objet SDK (bloc Anthropic, message OpenAI) : model_dump()."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def model_dump(self) -> dict:
        return self._payload


# --------------------------------------------------------------- to_jsonable
def test_to_jsonable_normalise_les_objets_sdk_recursivement():
    data = {
        "role": "assistant",
        "content": [FakeSDKBlock({"type": "text", "text": "ok"})],
        "meta": (1, 2),
    }
    out = to_jsonable(data)
    assert out["content"] == [{"type": "text", "text": "ok"}]
    assert out["meta"] == [1, 2]  # tuple -> list (JSON pur)


def test_to_jsonable_gere_model_dump_imbrique():
    outer = FakeSDKBlock({"inner": FakeSDKBlock({"x": 1})})
    assert to_jsonable(outer) == {"inner": {"x": 1}}


# --------------------------------------------------------------- strip_media
def test_strip_media_remplace_les_deux_formats_par_un_placeholder():
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "décris"},
                {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB"}},
            ],
        }
    ]
    out = strip_media(msgs)
    types = [b["type"] for b in out[0]["content"]]
    assert types == ["text", "text", "text"]
    assert "image omise" in out[0]["content"][1]["text"]


def test_strip_media_ne_touche_pas_le_contenu_chaine():
    msgs = [{"role": "user", "content": "bonjour"}]
    assert strip_media(msgs) == msgs


# ------------------------------------------------------------ strip_thinking
def test_strip_thinking_retire_thinking_et_balises_fuitees():
    msgs = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "raisonnement"},
                {"type": "redacted_thinking", "data": "x"},
                {"type": "text", "text": "</think>"},
                {"type": "text", "text": ""},
                {"type": "text", "text": "réponse"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
            ],
        }
    ]
    out = strip_thinking(msgs)
    assert out[0]["content"] == [
        {"type": "text", "text": "réponse"},
        {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
    ]


def test_strip_thinking_ne_touche_pas_le_contenu_chaine():
    msgs = [{"role": "assistant", "content": "réponse simple"}]
    assert strip_thinking(msgs) == msgs


# ------------------------------------------------------- sanitize_for_storage
def test_sanitize_ecarte_les_messages_au_contenu_vide():
    """Anti « poison pill » : un message vide re-chargé provoquerait un 400."""
    msgs = [
        {"role": "user", "content": "salut"},
        {"role": "assistant", "content": ""},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "</think>"},
            ],
        },
    ]
    out = sanitize_for_storage(msgs)
    assert out == [{"role": "user", "content": "salut"}]


def test_sanitize_normalise_avant_de_nettoyer():
    """L'ordre du pipeline : to_jsonable AVANT strip_* (blocs SDK bruts)."""
    msgs = [
        {
            "role": "assistant",
            "content": [
                FakeSDKBlock({"type": "thinking", "thinking": "x"}),
                FakeSDKBlock({"type": "text", "text": "réponse"}),
            ],
        }
    ]
    out = sanitize_for_storage(msgs)
    assert out == [{"role": "assistant", "content": "réponse"}]


def test_sanitize_reduit_un_tour_outil_a_du_texte():
    msgs = [
        {"role": "user", "content": "combien font 2x2 ?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "je calcule"},
                {"type": "tool_use", "id": "c1", "name": "multiply", "input": {"a": 2}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "4",
                 "is_error": False}
            ],
        },
        {"role": "assistant", "content": "4"},
    ]
    out = sanitize_for_storage(msgs)
    # Alternance stricte user/assistant, contenus en chaînes pures.
    assert out == [
        {"role": "user", "content": "combien font 2x2 ?"},
        {"role": "assistant", "content": "[outil multiply(a=2) → 4]\n4"},
    ]
    assert "je calcule" not in out[1]["content"]


# -------------------------------------------------------- collapse_tool_turns
def test_collapse_format_anthropic():
    msgs = [
        {"role": "user", "content": "64 fois 64 ?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "je calcule"},
                {"type": "tool_use", "id": "c1", "name": "multiply",
                 "input": {"a": 64, "b": 64}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "4096",
                 "is_error": False}
            ],
        },
    ]
    out = collapse_tool_turns(msgs)
    assert out == [
        {"role": "user", "content": "64 fois 64 ?"},
        {"role": "assistant",
         "content": "je calcule\n[outil multiply(a=64, b=64) → 4096]"},
    ]


def test_collapse_format_openai_produit_le_meme_texte():
    """Le nerf de l'affaire : deux formats d'entrée, une seule forme stockée."""
    msgs = [
        {"role": "user", "content": "64 fois 64 ?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "multiply",
                              "arguments": '{"a": 64, "b": 64}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "4096"},
    ]
    assert collapse_tool_turns(msgs) == [
        {"role": "user", "content": "64 fois 64 ?"},
        {"role": "assistant", "content": "[outil multiply(a=64, b=64) → 4096]"},
    ]


def test_collapse_arguments_openai_illisibles_ne_font_pas_echouer():
    msgs = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1",
                         "function": {"name": "f", "arguments": "{cassé"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    assert collapse_tool_turns(msgs)[0]["content"] == "[outil f() → ok]"


def test_collapse_marque_les_erreurs():
    msgs = [
        {"role": "assistant",
         "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
        {"role": "user",
         "content": [{"type": "tool_result", "tool_use_id": "c1",
                      "content": "boom", "is_error": True}]},
    ]
    assert collapse_tool_turns(msgs)[0]["content"] == "[outil f() → ERREUR : boom]"


def test_collapse_appel_sans_resultat():
    """Tour interrompu par une exception : l'appel est tracé quand même."""
    msgs = [
        {"role": "assistant",
         "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
    ]
    assert "résultat non disponible" in collapse_tool_turns(msgs)[0]["content"]


def test_collapse_tronque_les_gros_resultats():
    enorme = "x" * (MAX_STORED_TOOL_RESULT + 500)
    msgs = [
        {"role": "assistant",
         "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
        {"role": "user",
         "content": [{"type": "tool_result", "tool_use_id": "c1",
                      "content": enorme}]},
    ]
    contenu = collapse_tool_turns(msgs)[0]["content"]
    assert f"[tronqué : {len(enorme)} car.]" in contenu
    assert len(contenu) < MAX_STORED_TOOL_RESULT + 200
    # Désactivable : max_result=None conserve tout.
    assert enorme in collapse_tool_turns(msgs, max_result=None)[0]["content"]


def test_collapse_tronque_les_arguments_verbeux():
    msgs = [
        {"role": "assistant",
         "content": [{"type": "tool_use", "id": "c1", "name": "f",
                      "input": {"doc": "y" * 500}}]},
        {"role": "user",
         "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]},
    ]
    contenu = collapse_tool_turns(msgs)[0]["content"]
    assert "…" in contenu
    assert len(contenu) < 200


def test_collapse_fusionne_les_messages_consecutifs_de_meme_role():
    """Garantit l'alternance stricte, valide pour les deux APIs."""
    msgs = [
        {"role": "user", "content": "vas-y"},
        {"role": "assistant",
         "content": [{"type": "tool_use", "id": "c1", "name": "f", "input": {}}]},
        {"role": "user",
         "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "1"}]},
        {"role": "assistant",
         "content": [{"type": "tool_use", "id": "c2", "name": "g", "input": {}}]},
        {"role": "user",
         "content": [{"type": "tool_result", "tool_use_id": "c2", "content": "2"}]},
        {"role": "assistant", "content": "fini"},
    ]
    out = collapse_tool_turns(msgs)
    assert [m["role"] for m in out] == ["user", "assistant"]
    assert out[1]["content"] == "[outil f() → 1]\n[outil g() → 2]\nfini"


def test_collapse_ignore_les_blocs_inconnus():
    msgs = [{"role": "assistant",
             "content": [{"type": "text", "text": "vrai"},
                         {"type": "bloc_exotique_du_fournisseur", "x": 1}]}]
    assert collapse_tool_turns(msgs) == [{"role": "assistant", "content": "vrai"}]


def test_collapse_conserve_le_texte_simple():
    msgs = [{"role": "user", "content": "bonjour"}]
    assert collapse_tool_turns(msgs) == msgs


def test_sanitize_image_devient_un_placeholder_textuel():
    """Chaîne complète : image -> placeholder -> aplati en texte portable."""
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "regarde"},
        {"type": "image", "source": {"type": "base64", "data": "A" * 999}},
    ]}]
    out = sanitize_for_storage(msgs)
    assert out[0]["content"] == "regarde\n[image omise de l'historique]"


def test_sanitize_produit_toujours_des_chaines():
    """Invariant de portabilité : plus aucun contenu structuré stocké."""
    msgs = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "secret"},
            {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "r"}]},
        {"role": "assistant", "content": "fin"},
    ]
    out = sanitize_for_storage(msgs)
    assert all(isinstance(m["content"], str) for m in out)
    assert all(set(m) == {"role", "content"} for m in out)
    assert "secret" not in str(out)

# ------------------------------------------------------------- InMemoryStore
async def test_in_memory_cycle_complet():
    store = InMemoryStore()
    assert await store.load("s") == []
    await store.append("s", [{"role": "user", "content": "a"}])
    await store.append("s", [{"role": "assistant", "content": "b"}])
    assert [m["content"] for m in await store.load("s")] == ["a", "b"]
    assert await store.sessions() == ["s"]
    await store.clear("s")
    assert await store.load("s") == []
    await store.clear("inconnue")  # no-op, ne lève pas


async def test_in_memory_copie_profonde_au_load():
    store = InMemoryStore()
    await store.append("s", [{"role": "user", "content": [{"type": "text", "text": "x"}]}])
    hist = await store.load("s")
    hist[0]["content"][0]["text"] = "MUTÉ"
    assert (await store.load("s"))[0]["content"][0]["text"] == "x"


async def test_in_memory_appends_concurrents():
    store = InMemoryStore()
    await asyncio.gather(
        *(store.append("s", [{"role": "user", "content": str(i)}]) for i in range(50))
    )
    assert len(await store.load("s")) == 50


# ------------------------------------------------------------- JsonFileStore
async def test_json_store_aller_retour(tmp_path):
    store = JsonFileStore(tmp_path)
    await store.append("s1", [{"role": "user", "content": "héhé é€"}])
    assert (await store.load("s1"))[0]["content"] == "héhé é€"  # unicode intact


async def test_json_store_session_id_hostile_reste_dans_le_dossier(tmp_path):
    store = JsonFileStore(tmp_path)
    sid = "../../etc/passwd"
    await store.append(sid, [{"role": "user", "content": "a"}])
    fichiers = list(tmp_path.iterdir())
    assert len(fichiers) == 1
    assert fichiers[0].parent == tmp_path  # rien n'est sorti du dossier
    assert sid in await store.sessions()  # encodage réversible
    assert (await store.load(sid))[0]["content"] == "a"


async def test_json_store_fichier_corrompu_traite_comme_session_vide(tmp_path):
    store = JsonFileStore(tmp_path)
    await store.append("s", [{"role": "user", "content": "a"}])
    fichier = next(tmp_path.glob("*.json"))
    fichier.write_text("{pas du json", encoding="utf-8")
    assert await store.load("s") == []


async def test_json_store_json_non_liste_traite_comme_vide(tmp_path):
    store = JsonFileStore(tmp_path)
    (tmp_path / "s.json").write_text('{"role": "user"}', encoding="utf-8")
    assert await store.load("s") == []


async def test_json_store_pas_de_fichier_temporaire_residuel(tmp_path):
    store = JsonFileStore(tmp_path)
    await store.append("s", [{"role": "user", "content": "a"}])
    assert not list(tmp_path.glob("*.tmp"))


async def test_json_store_appends_concurrents_meme_session(tmp_path):
    store = JsonFileStore(tmp_path)
    await asyncio.gather(
        *(store.append("s", [{"role": "user", "content": str(i)}]) for i in range(20))
    )
    hist = await store.load("s")
    assert len(hist) == 20
    # Toutes les écritures sont présentes (le verrou sérialise bien).
    assert {m["content"] for m in hist} == {str(i) for i in range(20)}


async def test_json_store_clear_absente_ne_leve_pas(tmp_path):
    store = JsonFileStore(tmp_path)
    await store.clear("inconnue")


# --------------------------------------------------------- build_memory_store
def test_fabrique_memory_et_json(tmp_path):
    from types import SimpleNamespace

    assert isinstance(
        build_memory_store(SimpleNamespace(backend="memory", path=None)),
        InMemoryStore,
    )
    assert isinstance(
        build_memory_store(SimpleNamespace(backend="json", path=str(tmp_path))),
        JsonFileStore,
    )


def test_fabrique_json_sans_path_leve():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="path"):
        build_memory_store(SimpleNamespace(backend="json", path=None))


def test_fabrique_firestore_erreur_explicite():
    from types import SimpleNamespace

    with pytest.raises(NotImplementedError, match="firestore"):
        build_memory_store(SimpleNamespace(backend="firestore", path=None))


def test_fabrique_backend_inconnu_leve():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="inconnu"):
        build_memory_store(SimpleNamespace(backend="sqlite", path=None))


# --------------------------------------------------------------------------- #
# Identifiants d'appel d'outil
# --------------------------------------------------------------------------- #
def test_id_entier_reste_apparie():
    """La spec ne contraint pas le type de l'id : un endpoint compatible peut
    renvoyer un entier. La normalisation en str des DEUX côtés (collecte et
    lecture) doit conserver l'appariement."""
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": 42, "name": "multiply", "input": {"a": 2}}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": 42, "content": "4096"}
            ],
        },
    ]
    out = collapse_tool_turns(messages)
    assert "4096" in out[0]["content"]
    assert "non disponible" not in out[0]["content"]


def test_appel_sans_id_reste_lisible():
    """Tour interrompu ou bloc malformé : la trace doit rester valide plutôt
    que de lever ou de disparaître."""
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "name": "multiply", "input": {"a": 2}}],
        }
    ]
    out = collapse_tool_turns(messages)
    assert "multiply(a=2)" in out[0]["content"]
    assert "(résultat non disponible)" in out[0]["content"]


def test_id_de_type_inattendu_ne_leve_pas():
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": {"oops": 1}, "name": "f", "input": {}}
            ],
        }
    ]
    assert "(résultat non disponible)" in collapse_tool_turns(messages)[0]["content"]


def test_id_openai_entier_reste_apparie():
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": 7, "function": {"name": "search", "arguments": '{"q": "x"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": 7, "content": "trouvé"},
    ]
    out = collapse_tool_turns(messages)
    assert "trouvé" in out[0]["content"]

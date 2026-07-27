"""Tests de llm/base.py : Image, retries de generate(), registre, logs."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from loom_ia.llm.base import (
    Image,
    LLMProvider,
    LLMResponse,
    _truncate_images,
)
from loom_ia.usage import Usage

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 16
JPEG = b"\xff\xd8\xff" + b"x" * 16
GIF = b"GIF89a" + b"x" * 16
WEBP = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP" + b"x" * 8


# --------------------------------------------------------------------- Image
def test_image_type_deduit_des_magic_bytes():
    assert Image.from_bytes(PNG).media_type == "image/png"
    assert Image.from_bytes(JPEG).media_type == "image/jpeg"
    assert Image.from_bytes(GIF).media_type == "image/gif"
    assert Image.from_bytes(WEBP).media_type == "image/webp"


def test_image_donnees_encodees_en_base64():
    img = Image.from_bytes(PNG)
    assert base64.standard_b64decode(img.data) == PNG


def test_image_vide_rejetee():
    with pytest.raises(ValueError, match="vide"):
        Image.from_bytes(b"")


def test_image_format_inconnu_rejete():
    with pytest.raises(ValueError, match="non supporté"):
        Image.from_bytes(b"%PDF-1.4 pas une image")


def test_image_trop_grande_rejetee():
    with pytest.raises(ValueError, match="volumineuse"):
        Image.from_bytes(PNG + b"\x00" * 32, max_bytes=16)


def test_image_extension_mensongere_ignoree(tmp_path):
    """Un .png contenant du JPEG est typé JPEG (signature, pas extension)."""
    chemin = tmp_path / "menteur.png"
    chemin.write_bytes(JPEG)
    assert Image.from_path(chemin).media_type == "image/jpeg"


def test_image_from_path_introuvable(tmp_path):
    with pytest.raises(FileNotFoundError):
        Image.from_path(tmp_path / "absente.png")


def test_image_from_path_taille_verifiee_avant_lecture(tmp_path):
    """Le contrôle stat() coupe court AVANT read_bytes sur un gros fichier."""
    gros = tmp_path / "gros.png"
    gros.write_bytes(b"\x00" * 1024)
    with pytest.raises(ValueError, match="volumineuse"):
        Image.from_path(gros, max_bytes=512)


# ---------------------------------------------------------- _truncate_images
def test_truncate_images_format_anthropic_sans_muter():
    original = {"type": "image", "source": {"data": "A" * 100}}
    out = _truncate_images(original)
    assert out["source"]["data"].startswith("A" * 20 + "…")
    assert "[100 car.]" in out["source"]["data"]
    assert original["source"]["data"] == "A" * 100  # copie, pas mutation


def test_truncate_images_format_openai_data_url():
    msg = {"image_url": {"url": "data:image/png;base64," + "B" * 100}}
    out = _truncate_images(msg)
    assert out["image_url"]["url"].startswith("data:image/png;base64," + "B" * 20)
    assert "[100 car.]" in out["image_url"]["url"]


def test_truncate_images_laisse_le_reste_intact():
    msg = {
        "url": "https://example.com/page",   # pas une data URL
        "data": "court",                      # sous la limite
        "liste": [{"data": "C" * 100}],       # récursif
    }
    out = _truncate_images(msg)
    assert out["url"] == "https://example.com/page"
    assert out["data"] == "court"
    assert "[100 car.]" in out["liste"][0]["data"]


# ---------------------------------------------------- retries de generate()
class RetryError(Exception):
    pass


class ScriptedProvider(LLMProvider):
    provider = ""  # ne s'enregistre pas dans le registre

    def __init__(self, fail_times: int = 0, system: str = "", max_retries: int = 3,
                 max_tokens: int = 1024, params: dict | None = None):
        super().__init__(model="scripted", max_retries=max_retries, system=system,
                         max_tokens=max_tokens, params=params)
        self.fail_times = fail_times
        self.attempts = 0
        self.seen_system: str | None = None
        self.seen_max_tokens: int | None = None
        self.seen_params: dict | None = None

    async def _call(self, system, messages, tools=None, tool_choice=None,
                    *, max_tokens=None, params=None):
        self.attempts += 1
        self.seen_system = system
        self.seen_max_tokens = max_tokens
        self.seen_params = params
        if self.attempts <= self.fail_times:
            raise RetryError("transitoire")
        return LLMResponse(text="ok", usage=Usage(input=1, output=1, calls=1), model="s")

    def _retryable_errors(self):
        return (RetryError,)

    def build_tool_turn(self, response, results):
        return []

    def _backoff_delay(self, attempt: int) -> float:
        return 0.0  # tests instantanés


async def test_generate_reussit_apres_erreurs_transitoires():
    p = ScriptedProvider(fail_times=2, max_retries=3)
    resp = await p.generate("", [])
    assert resp.text == "ok"
    assert p.attempts == 3


async def test_generate_epuise_les_retries_puis_leve():
    p = ScriptedProvider(fail_times=99, max_retries=3)
    with pytest.raises(RetryError):
        await p.generate("", [])
    assert p.attempts == 3


async def test_generate_erreur_non_transitoire_propage_immediatement():
    class P(ScriptedProvider):
        async def _call(self, system, messages, tools=None, tool_choice=None,
                        *, max_tokens=None, params=None):
            self.attempts += 1
            raise KeyError("fatale")  # pas dans _retryable_errors

    p = P()
    with pytest.raises(KeyError):
        await p.generate("", [])
    assert p.attempts == 1


async def test_generate_replie_sur_le_system_de_config():
    p = ScriptedProvider(system="SYSTEM PAR DÉFAUT")
    await p.generate("", [])
    assert p.seen_system == "SYSTEM PAR DÉFAUT"
    await p.generate("OVERRIDE", [])
    assert p.seen_system == "OVERRIDE"


# ------------------------------------------------ surcharges d'appel (roles)
async def test_generate_sans_surcharge_utilise_les_valeurs_du_llm():
    p = ScriptedProvider(max_tokens=1024, params={"temperature": 0.7})
    await p.generate("", [])
    assert p.seen_max_tokens == 1024
    assert p.seen_params == {"temperature": 0.7}


async def test_generate_surcharge_max_tokens_et_params():
    p = ScriptedProvider(max_tokens=1024, params={"temperature": 0.7})
    await p.generate("", [], max_tokens=64, params={"temperature": 0})
    assert p.seen_max_tokens == 64
    assert p.seen_params == {"temperature": 0}
    # Le provider n'est PAS muté : l'appel suivant retrouve ses défauts.
    await p.generate("", [])
    assert p.seen_max_tokens == 1024
    assert p.seen_params == {"temperature": 0.7}


async def test_generate_surcharge_partielle():
    """Surcharger max_tokens seul laisse les params du LLM, et inversement."""
    p = ScriptedProvider(max_tokens=1024, params={"thinking": {"type": "adaptive"}})
    await p.generate("", [], max_tokens=64)
    assert p.seen_max_tokens == 64
    assert p.seen_params == {"thinking": {"type": "adaptive"}}
    await p.generate("", [], params={"temperature": 0})
    assert p.seen_max_tokens == 1024
    assert p.seen_params == {"temperature": 0}


async def test_params_remplaces_en_bloc_pas_cle_par_cle():
    """Choix assumé : pas de fusion profonde (héritages partiels invisibles)."""
    p = ScriptedProvider(params={"thinking": {"type": "adaptive"}, "top_p": 0.9})
    await p.generate("", [], params={"temperature": 0})
    assert p.seen_params == {"temperature": 0}  # thinking et top_p PERDUS


async def test_params_vide_explicite_efface_ceux_du_llm():
    """{} n'est pas None : il surcharge (et vide), None laisse le défaut."""
    p = ScriptedProvider(params={"temperature": 0.7})
    await p.generate("", [], params={})
    assert p.seen_params == {}


def test_merge_call_settings_isole():
    p = ScriptedProvider(max_tokens=100, params={"a": 1})
    assert p._merge_call_settings(None, None) == (100, {"a": 1})
    assert p._merge_call_settings(5, None) == (5, {"a": 1})
    assert p._merge_call_settings(None, {"b": 2}) == (100, {"b": 2})
    assert p._merge_call_settings(0, {}) == (0, {})  # 0 et {} sont des valeurs


def test_backoff_delay_plafonne_et_jitter():
    p = ScriptedProvider()
    delay = LLMProvider._backoff_delay(p, 10)  # 2**10 = 1024, plafonné à 30
    assert delay <= 45.0  # 30 * jitter max 1.5
    assert delay >= 15.0  # 30 * jitter min 0.5


# ------------------------------------------------------------------ registre
class RegisteredFake(LLMProvider):
    provider = "fake_test_provider"

    def __init__(self, model, api_key, base_url, max_tokens=1024,
                 max_retries=3, timeout=60.0, params=None, system=""):
        super().__init__(model=model, base_url=base_url, max_retries=max_retries,
                         system=system, max_tokens=max_tokens, timeout=timeout,
                         params=params)
        # Ce double conserve la clé pour que le test puisse vérifier qu'elle
        # a bien été transmise. Un vrai provider ne le fait pas.
        self.api_key = api_key

    async def _call(self, system, messages, tools=None, tool_choice=None,
                    *, max_tokens=None, params=None):
        raise NotImplementedError

    def _retryable_errors(self):
        return ()

    def build_tool_turn(self, response, results):
        return []


def _config(**kw) -> SimpleNamespace:
    """Faux LLMConfig : from_config ne lit que des attributs.

    Tout champ ajouté à LLMConfig et lu par from_config doit apparaître ici,
    sinon les tests de la fabrique lèvent un AttributeError sans rapport
    avec ce qu'ils vérifient.
    """
    base = dict(
        id="X", provider="fake_test_provider", url="https://u", model="m",
        max_tokens=5, max_retries=2, timeout=90.0, params={"temperature": 0.1},
        system="s", key="la-clé",
        pricing={"input": 1.0, "output": 2.0}, context_window=1000,
        cache_system=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_registre_auto_enregistrement_et_dispatch():
    assert LLMProvider._registry["fake_test_provider"] is RegisteredFake
    p = LLMProvider.from_config(_config())
    assert isinstance(p, RegisteredFake)
    assert p.id == "X"
    assert p.api_key == "la-clé"
    assert p.max_retries == 2  # celui du JSON


def test_from_config_max_retries_explicite_surcharge_le_json():
    p = LLMProvider.from_config(_config(), max_retries=7)
    assert p.max_retries == 7


def test_from_config_provider_inconnu_liste_les_disponibles():
    with pytest.raises(ValueError, match="inconnu") as exc:
        LLMProvider.from_config(_config(provider="nexiste_pas"))
    assert "fake_test_provider" in str(exc.value)


def test_image_block_non_implemente_par_defaut():
    p = ScriptedProvider()
    with pytest.raises(NotImplementedError, match="images"):
        p.image_block(Image(data="AAA", media_type="image/png"))


# --------------------------------------------------------------------------- #
# Contrat de construction (from_config)
# --------------------------------------------------------------------------- #
class _Conforme(LLMProvider):
    provider = "test_conforme"

    def __init__(self, model, api_key="", base_url="", max_retries=3,
                 system="", max_tokens=1024, timeout=60.0, params=None):
        super().__init__(
            model=model, base_url=base_url, max_retries=max_retries,
            system=system, max_tokens=max_tokens, timeout=timeout, params=params,
        )

    async def _call(self, *a, **k): ...
    def _retryable_errors(self): return ()
    def build_tool_turn(self, response, results): return []


class _Fautif(LLMProvider):
    """Provider qui nomme ses paramètres autrement : le contrat n'est pas tenu."""

    provider = "test_fautif"

    def __init__(self, model, token="", url=""):
        super().__init__(model=model)

    async def _call(self, *a, **k): ...
    def _retryable_errors(self): return ()
    def build_tool_turn(self, response, results): return []


def test_from_config_transmet_tout_le_contrat():
    p = LLMProvider.from_config(_config(provider="test_conforme", key="sk-secret"))
    assert isinstance(p, _Conforme)
    assert (p.id, p.model, p.base_url, p.timeout) == ("X", "m", "https://u", 90.0)
    assert (p.max_tokens, p.max_retries) == (5, 2)
    assert p.context_window == 1000
    assert p.pricing.input == 1.0


def test_la_cle_api_nest_pas_stockee_sur_linstance():
    """La clé ne doit vivre que dans le client du fournisseur : stockée en
    attribut, elle réapparaîtrait dans un vars() ou un dump d'objet."""
    p = LLMProvider.from_config(_config(provider="test_conforme", key="sk-secret"))
    assert "sk-secret" not in repr(vars(p))


def test_contrat_non_respecte_donne_une_erreur_qui_nomme_le_provider():
    """Sans la garde, Python dirait seulement « unexpected keyword argument
    'api_key' » en pointant la fabrique, pas le fichier fautif."""
    with pytest.raises(TypeError) as err:
        LLMProvider.from_config(_config(provider="test_fautif"))
    assert "_Fautif" in str(err.value)
    assert "contrat de construction" in str(err.value)


def test_provider_construit_a_la_main_sans_api():
    """Défauts vides : un provider local (modèle chargé en mémoire) reste
    constructible sans clé ni endpoint."""
    p = _Conforme(model="local")
    assert (p.base_url, p.timeout, p.id) == ("", 60.0, "")
    assert p.pricing.known is False
    assert p.context_window is None

"""Tests de la configuration Pydantic (settings.json + .env + validation).

NB : ces tests exigent les vraies dépendances pydantic / pydantic-settings.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from loom_ia.utils.settings import Settings, check_config_files


def ecrire_config(tmp_path: Path, config: dict) -> Path:
    (tmp_path / "settings.json").write_text(
        json.dumps(config, ensure_ascii=False), encoding="utf-8"
    )
    return tmp_path


def config_minimale(**surcharges) -> dict:
    base = {
        "llm": [
            {
                "id": "FOO",
                "provider": "anthropic",
                "url": "https://endpoint.invalid",
                "model": "m",
            }
        ],
        "roles": [{"name": "main", "llm": "FOO"}],
    }
    base.update(surcharges)
    return base


# ------------------------------------------------------- check_config_files
def test_check_config_files_manquant_leve(tmp_path):
    # Chaîne brute échappée : le point est un métacaractère regex, et un
    # `match="settings.json"` non échappé passerait aussi sur "settingsXjson".
    with pytest.raises(FileNotFoundError, match=r"settings\.json"):
        check_config_files(tmp_path)


def test_check_config_files_present_ok(tmp_path):
    ecrire_config(tmp_path, config_minimale())
    assert check_config_files(tmp_path) is True


def test_check_config_files_env_requis(tmp_path):
    ecrire_config(tmp_path, config_minimale())
    with pytest.raises(FileNotFoundError, match=r"\.env"):
        check_config_files(tmp_path, require_env=True)


# ------------------------------------------------------------- clés racine
def test_cle_inconnue_au_niveau_racine_leve(tmp_path):
    """Régression : la racine était en extra='ignore', les typos passaient."""
    ecrire_config(tmp_path, {**config_minimale(), "rolez": []})
    with pytest.raises(ValueError, match="rolez"):
        Settings(path=tmp_path)


def test_cle_inconnue_dans_un_sous_modele_leve(tmp_path):
    config = config_minimale()
    config["llm"][0]["max_tokns"] = 99  # faute de frappe
    ecrire_config(tmp_path, config)
    with pytest.raises(Exception, match="max_tokns"):
        Settings(path=tmp_path)


# ------------------------------------------------------------- clés d'API
def test_cle_api_resolue_par_api_keyname(tmp_path, monkeypatch):
    config = config_minimale()
    config["llm"][0]["api_keyname"] = "MA_VAR_TEST_LOOM"
    ecrire_config(tmp_path, config)
    monkeypatch.setenv("MA_VAR_TEST_LOOM", "sk-secret-123")
    s = Settings(path=tmp_path)
    assert s.llm[0].key == "sk-secret-123"


def test_cle_api_motif_par_defaut_id(tmp_path, monkeypatch):
    ecrire_config(tmp_path, config_minimale())
    monkeypatch.setenv("FOO_API_KEY", "sk-foo")
    s = Settings(path=tmp_path)
    assert s.llm[0].key == "sk-foo"


def test_cle_api_masquee_dans_les_representations(tmp_path, monkeypatch):
    ecrire_config(tmp_path, config_minimale())
    monkeypatch.setenv("FOO_API_KEY", "sk-tres-secret")
    s = Settings(path=tmp_path)
    assert "sk-tres-secret" not in repr(s.llm[0])
    assert "sk-tres-secret" not in str(s.llm[0].api_key)


def test_cle_api_absente_message_nomme_la_variable(tmp_path, monkeypatch):
    ecrire_config(tmp_path, config_minimale())
    monkeypatch.delenv("FOO_API_KEY", raising=False)
    s = Settings(path=tmp_path)
    with pytest.raises(ValueError, match="FOO_API_KEY"):
        # Affectation à `_` : l'accès seul ressemble à une ligne morte
        # (B018), alors que c'est bien lui qui doit lever — `key` est une
        # propriete qui refuse de rendre une cle absente.
        _ = s.llm[0].key


def test_cle_api_chargee_depuis_le_fichier_env(tmp_path, monkeypatch):
    config = config_minimale()
    config["llm"][0]["api_keyname"] = "LOOM_TEST_DOTENV_KEY"
    ecrire_config(tmp_path, config)
    monkeypatch.delenv("LOOM_TEST_DOTENV_KEY", raising=False)
    (tmp_path / ".env").write_text("LOOM_TEST_DOTENV_KEY=sk-dotenv\n", encoding="utf-8")
    s = Settings(path=tmp_path)
    assert s.llm[0].key == "sk-dotenv"


# ------------------------------------------------------------------- rôles
def test_roles_en_double_leve(tmp_path):
    config = config_minimale()
    config["roles"] = [
        {"name": "main", "llm": "FOO"},
        {"name": "x", "llm": "FOO", "description": "d"},
        {"name": "x", "llm": "FOO", "description": "d"},
    ]
    ecrire_config(tmp_path, config)
    with pytest.raises(Exception, match="roles en double"):
        Settings(path=tmp_path)


def test_role_vers_llm_inconnu_leve_en_listant_les_ids(tmp_path):
    config = config_minimale()
    config["roles"].append({"name": "x", "llm": "NEXISTE", "description": "d"})
    ecrire_config(tmp_path, config)
    with pytest.raises(Exception, match="NEXISTE") as exc:
        Settings(path=tmp_path)
    assert "FOO" in str(exc.value)  # le message liste les ids disponibles


def test_role_outil_sans_description_leve(tmp_path):
    config = config_minimale()
    config["roles"].append({"name": "x", "llm": "FOO"})
    ecrire_config(tmp_path, config)
    with pytest.raises(Exception, match="description"):
        Settings(path=tmp_path)


def test_tool_roles_et_has_vision_role(tmp_path):
    config = config_minimale()
    config["roles"] += [
        {"name": "voir", "llm": "FOO", "description": "d", "vision": True},
        {"name": "dire", "llm": "FOO", "description": "d"},
    ]
    ecrire_config(tmp_path, config)
    s = Settings(path=tmp_path)
    assert [r.name for r in s.tool_roles] == ["voir", "dire"]
    assert s.has_vision_role is True
    assert s.main_llm_id == "FOO"


def test_main_llm_id_replie_sur_le_premier_llm(tmp_path):
    ecrire_config(tmp_path, config_minimale(roles=[]))
    assert Settings(path=tmp_path).main_llm_id == "FOO"


def test_input_schema_par_defaut_champ_input(tmp_path):
    config = config_minimale()
    config["roles"].append({"name": "x", "llm": "FOO", "description": "d"})
    ecrire_config(tmp_path, config)
    role = Settings(path=tmp_path).get_role("x")
    assert role.input_schema["required"] == ["input"]


# ------------------------------------------------------------- serveurs MCP
def test_mcp_stdio_sans_command_leve(tmp_path):
    ecrire_config(tmp_path, config_minimale(mcp=[{"name": "m", "transport": "stdio"}]))
    with pytest.raises(Exception, match="command"):
        Settings(path=tmp_path)


def test_mcp_http_sans_url_leve(tmp_path):
    ecrire_config(tmp_path, config_minimale(mcp=[{"name": "m", "transport": "http"}]))
    with pytest.raises(Exception, match="url"):
        Settings(path=tmp_path)


def test_mcp_proprietes_de_transport_narrowent(tmp_path):
    """`command` et `url` sont `str | None` : seul _check_transport sait
    lequel est requis. Les propriétés rendent la garantie exploitable par le
    client MCP — et vérifiable par Pyright."""
    ecrire_config(
        tmp_path,
        config_minimale(
            mcp=[
                {
                    "name": "local",
                    "transport": "stdio",
                    "command": "python",
                    "args": [],
                },
                {"name": "distant", "transport": "http", "url": "https://mcp.example"},
            ]
        ),
    )
    local, distant = Settings(path=tmp_path).mcp
    assert local.stdio_command == "python"
    assert distant.endpoint_url == "https://mcp.example"


def test_mcp_proprietes_levent_si_la_validation_est_contournee():
    """Construction hors validation (model_construct) : mieux vaut une erreur
    qui nomme le serveur et le champ qu'un None qui file jusqu'au SDK MCP."""
    from loom_ia.utils.settings import MCPServerConfig

    nu = MCPServerConfig.model_construct(name="cassé", transport="stdio")
    with pytest.raises(ValueError, match="cassé"):
        _ = nu.stdio_command
    with pytest.raises(ValueError, match="url"):
        _ = nu.endpoint_url


# ----------------------------------------------------------------- chemins
def test_chemins_relatifs_ancres_sur_le_dossier_de_conf(tmp_path):
    ecrire_config(
        tmp_path,
        config_minimale(
            logging={"file": "log/agent.log"},
            memory={"backend": "json", "path": "mem"},
        ),
    )
    s = Settings(path=tmp_path)
    assert Path(s.logging.file) == tmp_path / "log/agent.log"
    assert Path(s.memory.path) == tmp_path / "mem"


def test_chemins_absolus_laisses_intacts(tmp_path):
    ecrire_config(
        tmp_path, config_minimale(logging={"file": "/tmp/ailleurs/agent.log"})
    )
    s = Settings(path=tmp_path)
    assert s.logging.file == "/tmp/ailleurs/agent.log"


def test_logging_file_null_desactive_le_fichier(tmp_path):
    ecrire_config(tmp_path, config_minimale(logging={"file": None}))
    assert Settings(path=tmp_path).logging.file is None


# ---------------------------------------------------- priorité des sources
def test_variable_d_environnement_prime_sur_le_json(tmp_path, monkeypatch):
    ecrire_config(tmp_path, config_minimale(memory={"backend": "json", "path": "mem"}))
    monkeypatch.setenv("MEMORY", '{"backend": "memory"}')
    s = Settings(path=tmp_path)
    assert s.memory.backend == "memory"


# ------------------------------------------- surcharges par role (llm_config)
def test_role_sans_llm_config_ne_surcharge_rien(tmp_path):
    config = config_minimale()
    config["roles"].append({"name": "x", "llm": "FOO", "description": "d"})
    ecrire_config(tmp_path, config)
    role = Settings(path=tmp_path).get_role("x")
    assert role.llm_config is None
    assert role.override_max_tokens is None
    assert role.override_params is None


def test_role_avec_llm_config(tmp_path):
    config = config_minimale()
    config["roles"].append(
        {
            "name": "x",
            "llm": "FOO",
            "description": "d",
            "llm_config": {"max_tokens": 64, "params": {"temperature": 0}},
        }
    )
    ecrire_config(tmp_path, config)
    role = Settings(path=tmp_path).get_role("x")
    assert role.override_max_tokens == 64
    assert role.override_params == {"temperature": 0}


def test_llm_config_partiel(tmp_path):
    config = config_minimale()
    config["roles"].append(
        {
            "name": "x",
            "llm": "FOO",
            "description": "d",
            "llm_config": {"max_tokens": 64},
        }
    )
    ecrire_config(tmp_path, config)
    role = Settings(path=tmp_path).get_role("x")
    assert role.override_max_tokens == 64
    assert role.override_params is None  # les params du LLM s'appliquent


def test_llm_config_sur_le_role_main(tmp_path):
    """L'orchestrateur est un rôle comme un autre."""
    config = config_minimale()
    config["roles"] = [
        {"name": "main", "llm": "FOO", "llm_config": {"params": {"temperature": 0.2}}}
    ]
    ecrire_config(tmp_path, config)
    assert Settings(path=tmp_path).get_role("main").override_params == {
        "temperature": 0.2
    }


def test_llm_config_cle_inconnue_leve(tmp_path):
    """extra=forbid : un champ de connexion glissé ici échoue au démarrage."""
    config = config_minimale()
    config["roles"].append(
        {
            "name": "x",
            "llm": "FOO",
            "description": "d",
            "llm_config": {"model": "autre-modele"},
        }
    )
    ecrire_config(tmp_path, config)
    with pytest.raises(Exception, match="model"):
        Settings(path=tmp_path)


def test_llm_config_faute_de_frappe_leve(tmp_path):
    config = config_minimale()
    config["roles"].append(
        {
            "name": "x",
            "llm": "FOO",
            "description": "d",
            "llm_config": {"max_tokns": 64},
        }
    )
    ecrire_config(tmp_path, config)
    with pytest.raises(Exception, match="max_tokns"):
        Settings(path=tmp_path)


def test_deux_roles_meme_llm_reglages_distincts(tmp_path):
    """Le but du champ : ne plus dupliquer une entrée `llm`."""
    config = config_minimale()
    config["roles"] += [
        {
            "name": "extract",
            "llm": "FOO",
            "description": "d",
            "llm_config": {"max_tokens": 4096, "params": {"temperature": 0}},
        },
        {
            "name": "prose",
            "llm": "FOO",
            "description": "d",
            "llm_config": {"params": {"temperature": 0.7}},
        },
    ]
    ecrire_config(tmp_path, config)
    s = Settings(path=tmp_path)
    assert s.get_role("extract").override_params == {"temperature": 0}
    assert s.get_role("prose").override_params == {"temperature": 0.7}
    assert s.get_role("extract").llm == s.get_role("prose").llm == "FOO"

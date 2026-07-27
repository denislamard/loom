from __future__ import annotations

import json
import os
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field, PrivateAttr, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# Dossier de conf par defaut : celui qui contient ce module.
DEFAULT_CONFIG_DIR = Path(__file__).parent
SETTINGS_FILENAME = "settings.json"
ENV_FILENAME = ".env"

# Nom de variable d'env par defaut, si "api_keyname" est absent du JSON.
DEFAULT_API_KEY_PATTERN = "{id}_API_KEY"

# Nom du role de l'orchestrateur dans la liste "roles".
MAIN_ROLE = "main"

# Transmet le dossier de conf de Settings.__init__ vers
# settings_customise_sources (méthode de classe, qui ne voit pas l'instance).
# ContextVar plutôt qu'attribut de classe : sûr même si deux Settings sont
# construits concurremment. Remplace l'ancienne lecture de
# init_settings.init_kwargs, détail INTERNE de pydantic-settings (fragile
# entre versions).
_CONFIG_DIR: ContextVar[Path] = ContextVar("loom_config_dir", default=DEFAULT_CONFIG_DIR)


class LLMConfig(BaseModel):
    """Configuration d'un modele (une entree de la liste "llm")."""

    id: str
    provider: str
    url: str
    model: str
    max_tokens: int = 1024
    max_iterations: int = 10
    max_retries: int = 3
    # Timeout HTTP par appel, en secondes. Etait code en dur a 60 dans les
    # deux providers, donc inatteignable depuis la config : un role de vision
    # sur une grosse image, ou un modele a thinking long, le depassent.
    timeout: float = 60.0

    # Nom de la variable d'env qui contient la cle (ex: "M3_API_KEY").
    # Si absent, on retombe sur "{id}_API_KEY".
    api_keyname: str | None = None

    # Rempli depuis le .env (voir Settings). SecretStr masque la valeur.
    api_key: SecretStr | None = None

    # Prompt systeme par DEFAUT pour ce modele. Sert de repli : il est
    # surchargable a l'appel (generate(system=...)) ou par un LLMTool.system.
    system: str = ""

    # Parametres bruts passes tels quels a l'API (ex: thinking, temperature,
    # top_p, tool_choice...). Permet d'encoder les specificites par modele
    # dans le JSON plutot que dans le code.
    params: dict = Field(default_factory=dict)

    # Tarifs en $/MILLION de tokens : {"input": 1.0, "output": 5.0}.
    # "cache_write" et "cache_read" sont optionnels ; a defaut ils sont
    # derives (1.25x et 0.10x de l'entree, grille Anthropic).
    # En configuration et jamais en dur : les grilles changent plus vite que
    # les releases, et un endpoint compatible (Together, MiniMax) n'a pas le
    # tarif du modele d'origine. Absent => cout calcule a 0.
    pricing: dict = Field(default_factory=dict)

    # Cache de prompt explicite sur le prefixe stable : prompt systeme +
    # declarations d'outils (bloc C, providers Anthropic). Opt-in : la forme
    # en blocs n'est pas acceptee par tous les endpoints compatibles, et une
    # ecriture de cache coute 1,25x — perdante sur un prefixe court.
    cache_system: bool = False

    # Fenetre de contexte du modele. Renseignee, elle permet de refuser AVANT
    # l'appel un prompt qui n'y tient pas (erreur deterministe : la laisser a
    # l'API coute le transfert complet puis max_retries tentatives vaines).
    # None => aucune verification.
    context_window: int | None = None

    # "forbid" : une cle inconnue dans le JSON (faute de frappe, mauvaise
    # casse...) leve une erreur au chargement au lieu d'etre ignoree.
    model_config = {"extra": "forbid"}

    @property
    def key_env_name(self) -> str:
        """Nom effectif de la variable d'env a lire."""
        return self.api_keyname or DEFAULT_API_KEY_PATTERN.format(id=self.id)

    @property
    def key(self) -> str:
        """Vraie valeur de la cle, pour l'appel API. Leve si absente."""
        if self.api_key is None:
            raise ValueError(
                f"Cle API manquante pour le LLM {self.id!r} (attendu la variable {self.key_env_name} dans le .env)"
            )
        return self.api_key.get_secret_value()


class LoggingConfig(BaseModel):
    """Bloc "logging"."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    # None (null dans le JSON) désactive le sink fichier.
    file: str | None = "log/agent.log"
    json_logs: bool = Field(default=False, alias="json")
    console: bool = False
    # Si vrai, logge l'échange complet (input/output JSON) de chaque appel LLM.
    log_response: bool = False

    model_config = {"populate_by_name": True}


class MCPServerConfig(BaseModel):
    """Definition d'un serveur MCP a connecter.

    - transport "stdio" : lance un process local (command + args + env).
    - transport "http"/"sse" : se connecte a une url.
    """

    name: str
    transport: Literal["stdio", "http", "sse"] = "stdio"

    # stdio
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    # http / sse
    url: str | None = None

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _check_transport(self) -> MCPServerConfig:
        if self.transport == "stdio" and not self.command:
            raise ValueError(f"Serveur MCP {self.name!r} (stdio) : 'command' requis")
        if self.transport in ("http", "sse") and not self.url:
            raise ValueError(f"Serveur MCP {self.name!r} ({self.transport}) : 'url' requise")
        return self

    # `command` et `url` sont optionnels PAR TRANSPORT : seul _check_transport
    # sait lequel est requis. Cette garantie est invisible depuis le code
    # appelant, qui ne voit que `str | None` — d'ou les deux proprietes
    # ci-dessous, qui NARROWENT au bon type et portent l'erreur au bon
    # endroit. Meme motif que LLMConfig.key pour la cle API.
    #
    # Elles ne levent qu'en cas de construction hors validation
    # (model_construct, mutation apres coup) : le chemin normal est deja
    # protege. Mieux vaut alors une erreur qui nomme le serveur et le champ
    # qu'un None qui traverse jusqu'au SDK MCP.
    @property
    def stdio_command(self) -> str:
        """Commande a lancer en transport stdio."""
        if not self.command:
            raise ValueError(f"Serveur MCP {self.name!r} : 'command' requis en transport stdio")
        return self.command

    @property
    def endpoint_url(self) -> str:
        """Endpoint a contacter en transport http ou sse."""
        if not self.url:
            raise ValueError(f"Serveur MCP {self.name!r} : 'url' requise en transport {self.transport}")
        return self.url


class LLMOverrides(BaseModel):
    """Surcharges d'APPEL pour un role (bloc `llm_config` d'un role).

    Permet a plusieurs roles de partager le meme `llm` avec des reglages
    differents : extraction a temperature 0 et classification a 64 tokens
    peuvent viser le meme modele, sans dupliquer une entree `llm`.

    Seuls les parametres d'APPEL sont surchargeables. `provider`, `url`,
    `model`, `api_keyname` et `max_retries` definissent QUEL modele est
    appele et COMMENT s'y connecter : les surcharger reviendrait a declarer
    un autre LLM. `max_iterations` appartient a la boucle agentique, pas au
    modele, et n'est lu que pour le role 'main'.

    Regle de fusion (voir LLMProvider._merge_call_settings) :
    - `max_tokens` remplace la valeur du LLM.
    - `params` remplace EN BLOC, pas cle par cle. Un role qui ecrit
      {"temperature": 0} PERD le `thinking` declare sur le LLM. C'est
      volontaire : la fusion profonde produit des heritages partiels
      invisibles, tres penibles a diagnostiquer. Un role qui veut garder
      `thinking` le reecrit.
    """

    max_tokens: int | None = None
    params: dict | None = None

    model_config = {"extra": "forbid"}


class OutputConfig(BaseModel):
    """Bloc `output` d'un role : contrat verifie sur sa sortie.

    Le schema que le prompt systeme decrit deja en toutes lettres devient ici
    VERIFIABLE. Tant qu'il n'est qu'en prose, il n'est qu'une intention.
    """

    non_empty: bool = True
    # `schema` est un nom reserve par BaseModel : alias pour rester lisible
    # dans le JSON.
    json_schema: dict | None = Field(default=None, alias="schema")
    max_chars: int | None = None
    must_match: str | None = None
    must_not_match: str | None = None
    # Re-tentatives LOCALES au role (0 = pas de reparation).
    repair_attempts: int = 1
    # "error"       : l'echec remonte en ToolResult(is_error=True). L'orchestrateur
    #                 le voit, et le court-circuit `terminal` se desactive tout
    #                 seul — une sortie invalide ne part jamais a l'utilisateur.
    # "passthrough" : on logge et on laisse passer (mesure sans blocage).
    on_failure: Literal["error", "passthrough"] = "error"

    model_config = {"extra": "forbid", "populate_by_name": True}


def _judge_blocks(cfg: "JudgeConfig") -> bool:
    """Ce juge peut-il refuser une sortie ?

    Sous forme de liste, le drapeau vient des criteres, pas du bloc.
    """
    if isinstance(cfg.criteria, str):
        return cfg.blocking
    return any(c.blocking for c in cfg.criteria)


class CriterionConfig(BaseModel):
    """Un critere d'acceptation nomme, avec son seuil et sa consequence.

    `blocking` est PAR CRITERE, et c'est tout l'interet du format en liste :
    « aucun montant invente » doit empecher l'envoi, « ton professionnel » doit
    seulement se mesurer. Un score unique obligerait a choisir entre bloquer
    sur le style et laisser passer un engagement fabrique.
    """

    name: str
    rule: str
    min_score: float = 0.7
    blocking: bool = False

    model_config = {"extra": "forbid"}


class JudgeConfig(BaseModel):
    """Bloc `judge` d'un role : validation semantique par un second modele.

    `criteria` accepte deux formes :

    - une CHAINE : un critere unique et anonyme, qui reprend les `min_score`
      et `blocking` du bloc ;
    - une LISTE de criteres nommes, chacun avec son seuil et sa consequence.
      Les N criteres sont notes en UN SEUL appel.
    """

    llm: str
    criteria: str | list[CriterionConfig]
    # min_score et blocking ne s'appliquent QU'A la forme chaine.
    min_score: float = 0.7
    sample_rate: float = 1.0  # 0.1 => juger 10 % des appels
    # False (defaut) : le juge MESURE sans bloquer. Un juge bloquant double la
    # latence percue et ajoute un point de defaillance non deterministe sur le
    # chemin critique.
    blocking: bool = False
    # Reecritures du role apres un refus. N'a d'effet que si blocking : un juge
    # qui ne bloque pas ne declenche rien, c'est sa definition.
    repair_attempts: int = 1
    # Apres epuisement des reecritures : "error" leve (l'orchestrateur voit un
    # tool_result en erreur, le court-circuit terminal se desactive),
    # "passthrough" journalise et laisse passer.
    on_failure: Literal["error", "passthrough"] = "error"

    model_config = {"extra": "forbid"}


class RoleConfig(BaseModel):
    """Un role dans la liste unique `roles`.

    - Le role "main" designe l'orchestrateur : seuls `name` et `llm` comptent.
    - Les autres roles sont des LLM specialises exposes comme OUTILS a
      l'orchestrateur ; leur `description` lui dit QUAND les appeler, et la
      demande est routee vers le LLM `llm` avec le `system` du role.

    Plusieurs roles peuvent porter le meme `llm` (y compris le role main).
    """

    name: str  # "main" pour l'orchestrateur, sinon nom du tool
    llm: str  # id du LLM qui porte ce role
    description: str = ""  # requis pour les roles-outils (inutile pour "main")
    system: str = ""  # prompt systeme de ce role
    # Si vrai, ce role recoit les images envoyees a l'agent (run(images=...))
    # au moment de son execution. A activer pour un role de vision.
    vision: bool = False
    # Si vrai, la sortie de ce tool est renvoyee telle quelle a l'utilisateur,
    # sans repasser par l'orchestrateur (qui la reformulerait). Utile pour un
    # role dont la sortie EST la reponse finale (reformulation, traduction...).
    terminal: bool = False

    # Schema d'entree (roles-outils). Defaut : un seul champ texte "input".
    input_schema: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {"input": {"type": "string", "description": "Le texte à traiter."}},
            "required": ["input"],
        }
    )

    # Surcharges d'appel propres a ce role (max_tokens, params). None =>
    # les valeurs du LLM s'appliquent telles quelles.
    llm_config: LLMOverrides | None = None

    # Contrat de sortie et juge semantique (bloc A). None => role non
    # contraint : aucun cout, aucun appel supplementaire.
    output: OutputConfig | None = None
    judge: JudgeConfig | None = None

    model_config = {"extra": "forbid"}

    @property
    def override_max_tokens(self) -> int | None:
        """max_tokens surcharge par ce role, ou None (valeur du LLM)."""
        return self.llm_config.max_tokens if self.llm_config else None

    @property
    def override_params(self) -> dict | None:
        """params surcharges par ce role, ou None (valeurs du LLM)."""
        return self.llm_config.params if self.llm_config else None


class MemoryConfig(BaseModel):
    """Bloc `memory` de settings.json.

    - backend "memory"    : volatile, en RAM (défaut).
    - backend "json"      : un fichier JSON par session dans `path`.
    - backend "firestore" : une sous-collection de tours par session.
    """

    backend: Literal["memory", "json", "firestore"] = "memory"
    path: str | None = None  # json
    collection: str = "loom_sessions"  # firestore
    project: str | None = None  # firestore : projet GCP (None => défaut)

    # --- Compaction d'historique (bloc C) -------------------------------
    # Au-dela de ce volume estime, les tours les plus anciens sont resumes
    # par un LLM et REECRITS dans le stockage. None => desactive.
    #
    # Le cout d'un prompt croit lineairement avec l'historique des le 3e
    # tour, bien avant que la fenetre de contexte ne soit menacee : c'est un
    # levier de COUT avant d'etre un levier de capacite.
    compact_over_tokens: int | None = None
    # Tours laisses INTACTS en fin d'historique. Les derniers echanges
    # portent le contexte immediat, celui dont la formulation exacte compte.
    compact_keep_last: int = 6
    # Id du LLM qui resume. None => celui du role principal. Un petit modele
    # suffit et divise le cout de l'operation.
    compact_llm: str | None = None
    compact_max_tokens: int = 1024

    model_config = {"extra": "forbid"}


class UsageStoreConfig(BaseModel):
    """Bloc `usage` : persistance des compteurs de consommation par session.

    Separe de `memory`, bien que les deux soient indexes par session_id : la
    memoire est REJOUEE a chaque tour (elle repart dans le prompt), les
    compteurs ne le sont jamais. Les melanger ferait payer des tokens pour
    transporter des chiffres de facturation, et empecherait de purger une
    conversation sans perdre sa comptabilite.
    """

    backend: Literal["memory", "json"] = "memory"
    path: str | None = None  # json
    # Ligne de rapport en fin de run (tokens, cout, ventilation par role).
    report: bool = True

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _check_path(self) -> UsageStoreConfig:
        if self.backend == "json" and not self.path:
            raise ValueError("usage.backend='json' requiert 'path'")
        return self


class BudgetConfig(BaseModel):
    """Bloc `budget` : plafonds de consommation. Tous optionnels.

    Le plafond de RUN protege d'une boucle qui s'emballe. Le plafond de
    SESSION protege du cumul : dix runs a 3 000 tokens ne declenchent aucun
    plafond de run mais coutent autant qu'un run de 30 000.

    `on_exceed` :
    - "finish" : interdit tout nouvel appel outille et force une reponse
      finale (tool_choice="none") — la MEME porte de sortie que
      max_iterations, plutot qu'un second chemin non teste.
    - "raise"  : interrompt le run (traitement par lots).
    - "warn"   : logge sans appliquer — pour mesurer combien de runs
      toucheraient le plafond avant de le poser pour de bon.
    """

    max_tokens_run: int | None = None
    max_cost_run: float | None = None
    max_calls_run: int | None = None
    max_tokens_session: int | None = None
    max_cost_session: float | None = None
    on_exceed: Literal["finish", "raise", "warn"] = "finish"

    model_config = {"extra": "forbid"}


class ToolsConfig(BaseModel):
    """Bloc `tools` : garde-fous d'execution des outils (bloc B).

    Ces deux reglages traitent le meme risque sous deux angles : un outil
    parle au MONDE EXTERIEUR (serveur MCP, base, API), et le monde exterieur
    ne respecte aucun contrat.
    """

    # Timeout par outil, en secondes. None => aucune limite (comportement
    # historique). Un serveur MCP stdio qui pend fait sinon durer le run
    # INDEFINIMENT : sur Cloud Run, ca devient un timeout d'infrastructure
    # sans aucun diagnostic dans les logs applicatifs.
    timeout: float | None = 30.0

    # Valide les arguments choisis par le LLM contre l'input_schema du tool
    # AVANT de l'executer. Sans cela, `input_schema` n'est que declaratif :
    # il informe le modele, il ne contraint rien — et du texte non valide
    # issu d'un LLM atteint le code metier.
    validate_arguments: bool = True

    model_config = {"extra": "forbid"}


class MetricsConfig(BaseModel):
    """Bloc `metrics` : flux d'evenements JSONL (bloc D).

    Distinct des logs : ceux-ci melangent prose et donnees et changent de
    format au gre des refactos. Un flux d'evenements types se requete et
    survit aux changements de niveau de log.
    """

    enabled: bool = False
    file: str = "log/metrics.jsonl"
    buffer_size: int = 20

    model_config = {"extra": "forbid"}


class Settings(BaseSettings):
    llm: list[LLMConfig] = Field(default_factory=list)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    # Liste UNIQUE des roles. Le role "main" designe l'orchestrateur ; tous
    # les autres deviennent des outils (LLMTool) exposes au main LLM. Chaque
    # role indique le `llm` qui le porte (plusieurs roles peuvent partager un llm).
    roles: list[RoleConfig] = Field(default_factory=list)

    # Serveurs MCP a connecter pour fournir les tools de traitement.
    mcp: list[MCPServerConfig] = Field(default_factory=list)

    # Comptabilite des tokens : ou cumuler par session, et sous quels plafonds.
    usage: UsageStoreConfig = Field(default_factory=UsageStoreConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    # Garde-fous d'execution des outils et flux d'evenements.
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    # Dossier des fichiers de conf. Attribut prive (pas un champ) pour eviter
    # toute collision avec une variable d'env (ex: PATH).
    _config_dir: Path = PrivateAttr(default=DEFAULT_CONFIG_DIR)

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        json_file_encoding="utf-8",
        extra="ignore",
    )

    def __init__(self, path: str | Path | None = None, **kwargs) -> None:
        # Dossier ou chercher settings.json et .env. Surchargable :
        #   Settings(path="config")  ou  Settings(path="/etc/mon_harness")
        config_dir = Path(path).expanduser() if path else DEFAULT_CONFIG_DIR
        # Charge le .env dans os.environ pour la resolution des cles par nom.
        load_dotenv(config_dir / ENV_FILENAME, override=False)
        # Le niveau RACINE de Settings est en extra="ignore" (le .env et les
        # variables d'env passent par le meme pipeline : "forbid" les
        # rejetterait). On verifie donc les cles racine du JSON nous-memes,
        # pour que "rolez" ou "mempry" echouent au demarrage comme les typos
        # des sous-modeles.
        _check_unknown_settings_keys(config_dir / SETTINGS_FILENAME)
        # Le dossier est transmis a settings_customise_sources via ContextVar.
        token = _CONFIG_DIR.set(config_dir)
        try:
            super().__init__(**kwargs)
        finally:
            _CONFIG_DIR.reset(token)
        self._config_dir = config_dir
        self._anchor_relative_paths()

    @property
    def config_dir(self) -> Path:
        """Dossier effectif des fichiers de conf."""
        return self._config_dir

    def _anchor_relative_paths(self) -> None:
        """Ancre les chemins RELATIFS de la conf sur le dossier de conf.

        Sans cela, "log/agent.log" ou "log/memory" seraient résolus contre le
        CWD du process : lancé depuis un autre dossier (cron, systemd, Cloud
        Run...), logs et mémoire atterriraient ailleurs — ou échoueraient sur
        un système de fichiers en lecture seule. Les chemins absolus (et ~)
        sont laissés tels quels.
        """
        if self.logging.file:
            p = Path(self.logging.file).expanduser()
            if not p.is_absolute():
                self.logging.file = str(self._config_dir / p)
        if self.memory.path:
            p = Path(self.memory.path).expanduser()
            if not p.is_absolute():
                self.memory.path = str(self._config_dir / p)
        if self.usage.path:
            p = Path(self.usage.path).expanduser()
            if not p.is_absolute():
                self.usage.path = str(self._config_dir / p)
        if self.metrics.file:
            p = Path(self.metrics.file).expanduser()
            if not p.is_absolute():
                self.metrics.file = str(self._config_dir / p)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        config_dir = _CONFIG_DIR.get()

        json_source = JsonConfigSettingsSource(settings_cls, json_file=config_dir / SETTINGS_FILENAME)
        dotenv_source = DotEnvSettingsSource(
            settings_cls, env_file=config_dir / ENV_FILENAME, env_file_encoding="utf-8"
        )
        # Priorite : args explicites > env > .env > settings.json
        return (init_settings, env_settings, dotenv_source, json_source)

    @model_validator(mode="after")
    def _inject_api_keys(self) -> Settings:
        """Resout la cle de chaque LLM via le nom donne par api_keyname."""
        for cfg in self.llm:
            if cfg.api_key is None:
                raw = os.getenv(cfg.key_env_name)
                if raw:
                    cfg.api_key = SecretStr(raw)
        return self

    @model_validator(mode="after")
    def _check_roles(self) -> Settings:
        """Valide les roles : llm existant, noms uniques, description requise
        pour les roles-outils (tout sauf 'main')."""
        ids = {cfg.id for cfg in self.llm}
        dispo = ", ".join(sorted(ids)) or "aucun"

        names = [r.name for r in self.roles]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"roles en double : {', '.join(dupes)}")

        for role in self.roles:
            if role.llm not in ids:
                raise ValueError(f"role {role.name!r} -> llm {role.llm!r} ne correspond à aucun LLM (ids : {dispo})")
            if role.name != MAIN_ROLE and not role.description:
                raise ValueError(
                    f"role {role.name!r} : 'description' requise (elle indique à l'orchestrateur quand l'appeler)"
                )
            if role.judge and role.judge.llm not in ids:
                raise ValueError(
                    f"role {role.name!r} -> judge.llm {role.judge.llm!r} ne correspond à aucun LLM (ids : {dispo})"
                )
            # Un juge qui note ses propres sorties est complaisant. Le biais
            # est reel mais le montage reste legitime (mesure a moindre
            # cout) : on avertit, on ne bloque pas.
            if role.judge and role.judge.llm == role.llm:
                logger.warning(
                    "role {!r} : le juge utilise le même LLM que le rôle (auto-évaluation, biais probable)",
                    role.name,
                )
            # Un juge BLOQUANT echantillonne laisse passer la majorite des
            # sorties sans les verifier : ce n'est plus une barriere, c'est un
            # sondage qui coute cher et rassure a tort.
            if role.judge and _judge_blocks(role.judge) and role.judge.sample_rate < 1.0:
                logger.warning(
                    "role {!r} : juge bloquant avec sample_rate={} — {:.0%} des sorties partent sans être vérifiées",
                    role.name,
                    role.judge.sample_rate,
                    1 - role.judge.sample_rate,
                )
        return self

    @model_validator(mode="after")
    def _check_criteria(self) -> Settings:
        """Valide les criteres d'acceptation des juges."""
        for role in self.roles:
            if not role.judge or isinstance(role.judge.criteria, str):
                continue
            criteres = role.judge.criteria
            if not criteres:
                raise ValueError(f"role {role.name!r} : judge.criteria ne peut pas être une liste vide")
            noms = [c.name for c in criteres]
            dupes = sorted({n for n in noms if noms.count(n) > 1})
            if dupes:
                raise ValueError(
                    f"role {role.name!r} : critères de juge en double : {', '.join(dupes)} "
                    "(le nom sert de clé pour rattacher chaque verdict)"
                )
            # Au-dela de ~5 criteres un juge dilue son attention et note tout
            # a 0,8. C'est le signe que le role en fait trop : deux roles avec
            # deux juges valent mieux qu'un role avec huit criteres.
            if len(criteres) > 5:
                logger.warning(
                    "role {!r} : {} critères de juge — au-delà de 5, les scores perdent leur pouvoir de discrimination",
                    role.name,
                    len(criteres),
                )
        return self

    @model_validator(mode="after")
    def _check_compaction(self) -> Settings:
        """Valide le bloc de compaction d'historique."""
        mem = self.memory
        if mem.compact_over_tokens is None:
            return self
        if mem.backend == "memory":
            # Compacter un stockage volatil marche, mais le benefice
            # disparait au redemarrage — et l'appel de resume a ete paye.
            logger.warning(
                "compact_over_tokens avec memory.backend='memory' : "
                "l'historique compacté est perdu à chaque redémarrage"
            )
        if mem.compact_llm and mem.compact_llm not in {c.id for c in self.llm}:
            dispo = ", ".join(sorted(c.id for c in self.llm)) or "aucun"
            raise ValueError(f"memory.compact_llm {mem.compact_llm!r} ne correspond à aucun LLM (ids : {dispo})")
        if mem.compact_keep_last < 0:
            raise ValueError("memory.compact_keep_last doit être >= 0")
        return self

    @model_validator(mode="after")
    def _check_budget(self) -> Settings:
        """Avertit d'un plafond de session sans persistance.

        Un `max_cost_session` avec `usage.backend="memory"` est remis a zero
        a chaque redemarrage du process : le plafond existe dans la config,
        pas dans les faits. Ca se signale au demarrage, ca ne se decouvre pas
        a la premiere facture. Avertissement et non erreur : le montage est
        parfaitement valide pour un script ou un test.
        """
        if (self.budget.max_cost_session or self.budget.max_tokens_session) and self.usage.backend == "memory":
            logger.warning(
                "plafond de session configure avec usage.backend='memory' : "
                "le cumul est perdu a chaque redemarrage du process"
            )
        return self

    def get_role(self, name: str) -> RoleConfig | None:
        """Renvoie le role portant ce nom, ou None."""
        for role in self.roles:
            if role.name == name:
                return role
        return None

    @property
    def tool_roles(self) -> list[RoleConfig]:
        """Roles exposes comme outils a l'orchestrateur (tous sauf 'main')."""
        return [r for r in self.roles if r.name != MAIN_ROLE]

    @property
    def has_vision_role(self) -> bool:
        """Vrai si au moins un role-outil traite les images (vision=True)."""
        return any(r.vision for r in self.tool_roles)

    @property
    def main_llm_id(self) -> str:
        """Id de l'orchestrateur : llm du role 'main', sinon 1er LLM de la liste."""
        if not self.llm:
            raise ValueError("Aucun LLM configuré dans settings.json")
        main = self.get_role(MAIN_ROLE)
        return main.llm if main else self.llm[0].id

    def get_llm(self, llm_id: str) -> LLMConfig:
        """Recupere une config LLM par son id."""
        for cfg in self.llm:
            if cfg.id == llm_id:
                return cfg
        raise KeyError(f"Aucune config LLM avec l'id {llm_id!r}")


def _check_unknown_settings_keys(json_path: Path) -> None:
    """Refuse les clés inconnues AU NIVEAU RACINE de settings.json.

    Les sous-modèles (LLMConfig, RoleConfig...) sont déjà en extra="forbid" ;
    cette vérification étend la même garantie à la racine du fichier, que
    pydantic-settings ne peut pas mettre en "forbid" (voir Settings.__init__).
    Fichier absent ou JSON invalide : on laisse pydantic lever sa propre
    erreur, plus précise.
    """
    if not json_path.is_file():
        return
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict):
        return
    unknown = sorted(set(data) - set(Settings.model_fields))
    if unknown:
        valides = ", ".join(sorted(Settings.model_fields))
        raise ValueError(
            f"Clé(s) inconnue(s) au niveau racine de {json_path} : {', '.join(unknown)} (clés valides : {valides})"
        )


def check_config_files(
    path: str | Path | None = None,
    *,
    require_env: bool = False,
) -> bool:
    """Vérifie la présence des fichiers de conf dans le dossier `path`.

    - settings.json est obligatoire.
    - .env est optionnel par défaut (les clés peuvent venir de vraies
      variables d'environnement) ; passer require_env=True pour l'exiger.

    Lève FileNotFoundError en listant les fichiers manquants.
    Retourne True si tout est présent.
    """
    config_dir = Path(path).expanduser() if path else DEFAULT_CONFIG_DIR

    required = [config_dir / SETTINGS_FILENAME]
    if require_env:
        required.append(config_dir / ENV_FILENAME)

    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Fichier(s) de configuration introuvable(s) : " + ", ".join(missing))
    return True

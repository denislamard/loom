from __future__ import annotations

import asyncio
import base64
import json
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from loguru import logger

from loom_ia.observability.metrics import emit_llm
from loom_ia.usage import (
    NO_PRICING,
    Pricing,
    Usage,
    check_context,
    record_usage,
)

if TYPE_CHECKING:
    from loom_ia.utils.settings import LLMConfig


def _json_default(obj: Any) -> Any:
    """Sérialise les objets non-JSON (blocs Anthropic, messages OpenAI...)."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return str(obj)


# Longueur max du base64 des images dans les logs (les 20 premiers caracteres).
_LOG_DATA_MAX = 20


def _truncate_images(obj: Any, limit: int = _LOG_DATA_MAX) -> Any:
    """Copie de `obj` avec le base64 des images tronqué (pour les logs).

    Ne modifie pas l'original : gère `data` (format Anthropic) et l'`url`
    `data:...;base64,...` (format OpenAI).
    """
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if key == "data" and isinstance(value, str) and len(value) > limit:
                out[key] = f"{value[:limit]}…[{len(value)} car.]"
            elif (
                key == "url"
                and isinstance(value, str)
                and value.startswith("data:")
                and "," in value
            ):
                head, b64 = value.split(",", 1)
                out[key] = (
                    f"{head},{b64[:limit]}…[{len(b64)} car.]"
                    if len(b64) > limit
                    else value
                )
            else:
                out[key] = _truncate_images(value, limit)
        return out
    if isinstance(obj, list):
        return [_truncate_images(item, limit) for item in obj]
    return obj


@dataclass
class ToolCall:
    """Un appel d'outil demandé par le LLM."""

    id: str  # identifiant à renvoyer dans le tool_result
    name: str  # nom du tool
    arguments: dict  # arguments choisis par le LLM


@dataclass
class ToolResult:
    """Résultat d'un tool, à renvoyer au LLM."""

    call_id: str  # id du ToolCall correspondant
    content: str  # résultat (texte)
    is_error: bool = False


@dataclass
class Image:
    """Une image à envoyer à un LLM (données base64 + type MIME).

    Formats acceptés par les API : JPEG, PNG, GIF, WebP. Le type est déduit
    de la SIGNATURE binaire (magic bytes), pas de l'extension, et validé.
    """

    data: str  # contenu encodé en base64
    media_type: str  # ex: "image/jpeg", "image/png", "image/webp"

    # Taille max des octets bruts. 5 Mo couvre Anthropic (~5) et reste sous
    # OpenAI (~20). Surchargeable via le parametre des constructeurs.
    MAX_BYTES: ClassVar[int] = 5 * 1024 * 1024

    # Signature binaire -> type MIME. Seuls ces formats sont acceptes.
    _SIGNATURES: ClassVar[tuple] = (
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
    )

    @classmethod
    def _sniff(cls, raw: bytes) -> str | None:
        """Type MIME reel deduit des premiers octets, ou None si non reconnu."""
        for signature, media_type in cls._SIGNATURES:
            if raw.startswith(signature):
                return media_type
        # WebP : "RIFF" .... "WEBP"
        if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            return "image/webp"
        return None

    @classmethod
    def from_bytes(cls, raw: bytes, max_bytes: int | None = None) -> Image:
        """Construit une image depuis des octets bruts, avec validation.

        Leve ValueError si l'image est vide, trop grande, ou d'un format non
        supporte (verifie par signature binaire, pas par extension).
        """
        limit = cls.MAX_BYTES if max_bytes is None else max_bytes
        if not raw:
            raise ValueError("Image vide (0 octet)")
        if len(raw) > limit:
            raise ValueError(
                f"Image trop volumineuse : {len(raw) / 1e6:.1f} Mo "
                f"(max {limit / 1e6:.1f} Mo)"
            )
        media_type = cls._sniff(raw)
        if media_type is None:
            raise ValueError(
                "Format d'image non supporté (formats acceptés : JPEG, PNG, "
                "GIF, WebP). Le contenu ne correspond à aucune signature connue."
            )
        data = base64.standard_b64encode(raw).decode("ascii")
        return cls(data=data, media_type=media_type)

    @classmethod
    def from_path(cls, path: str | Path, max_bytes: int | None = None) -> Image:
        """Charge une image depuis un fichier, avec validation (existence,
        taille, format reel). Le type MIME vient de la signature, pas de
        l'extension."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Image introuvable : {path}")
        limit = cls.MAX_BYTES if max_bytes is None else max_bytes
        # Coupe court avant de lire si le fichier est deja trop gros sur disque.
        size = path.stat().st_size
        if size > limit:
            raise ValueError(
                f"Image trop volumineuse : {size / 1e6:.1f} Mo "
                f"(max {limit / 1e6:.1f} Mo) — {path.name}"
            )
        return cls.from_bytes(path.read_bytes(), max_bytes=limit)


@dataclass
class LLMResponse:
    text: str
    model: str
    # Consommation NORMALISEE de cet appel (cache et raisonnement compris).
    # Source unique de verite : `input_tokens` / `output_tokens` en sont des
    # proprietes derivees, pour que tout ce qui les lisait continue de
    # fonctionner sans dupliquer l'etat.
    usage: Usage = field(default_factory=Usage)
    # Outils que le LLM veut appeler (vide s'il répond directement).
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Raison d'arrêt normalisée : "tool_use" si des outils sont demandés,
    # "max_tokens" si la génération a été TRONQUÉE par le plafond de tokens
    # (l'Agent logge alors un warning), "end" sinon.
    stop_reason: str | None = None
    # Message brut de l'assistant, à ré-injecter tel quel dans l'historique
    # au tour suivant (format propre à chaque provider).
    raw: Any = None

    @property
    def input_tokens(self) -> int:
        """Tokens d'entrée facturés au tarif plein (cache EXCLU).

        Attention si tu compares a l'ancien comportement : cote OpenAI, la
        valeur n'est plus `prompt_tokens` brut mais `prompt_tokens` moins les
        tokens lus en cache — sans quoi elle ne signifiait pas la meme chose
        que cote Anthropic. Le prompt complet est dans `usage.prompt`.
        """
        return self.usage.input

    @property
    def output_tokens(self) -> int:
        return self.usage.output


class LLMProvider(ABC):
    # Marqueur de CLASSE, jamais un attribut d'instance : c'est lui que
    # __init_subclass__ lit pour indexer la sous-classe. Doit matcher
    # config.provider. ClassVar l'exprime — et interdit un self.provider = ...
    # qui ne changerait rien au registre, donc n'aurait aucun effet visible
    # avant un dispatch qui echoue.
    provider: ClassVar[str] = ""

    # Registre {nom_provider: classe}, rempli automatiquement a la declaration.
    #
    # ClassVar n'est PAS ici une formalite de linter : ce dict est
    # deliberement PARTAGE par toute la hierarchie. Une sous-classe qui
    # recevrait sa propre copie casserait le dispatch — from_config, appele
    # sur l'ABC, ne verrait plus les providers enregistres. L'annotation dit
    # que le partage est voulu, la ou un `= {}` nu ressemble a l'erreur
    # classique du defaut mutable.
    _registry: ClassVar[dict[str, type[LLMProvider]]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.provider:
            LLMProvider._registry[cls.provider] = cls

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        max_retries: int = 3,
        system: str = "",
        max_tokens: int = 1024,
        timeout: float = 60.0,
        params: dict | None = None,
    ):
        """Contrat de construction COMMUN a tous les providers.

        `api_key`, `base_url` et `timeout` sont declares ici bien que l'ABC
        ne s'en serve pas : c'est `from_config` qui les passe a `cls(...)`,
        donc toute sous-classe doit les accepter. Tant qu'ils n'etaient
        declares que sur les sous-classes, le contrat etait IMPLICITE — un
        troisieme provider nommant son parametre `token` aurait leve un
        TypeError a l'execution, sans que rien ne l'annonce (et Pyright
        signalait deja l'appel comme invalide).

        Defauts vides : un provider qui n'appelle pas d'API distante (modele
        local charge en memoire) reste constructible sans les fournir.

        `api_key` n'est deliberement PAS stocke en attribut : la cle ne doit
        vivre que dans le client du fournisseur. La conserver ici la ferait
        apparaitre dans un `vars(provider)` ou un dump d'objet — exactement
        ce que `diagnose=False` sur le sink fichier cherche a eviter.
        """
        # Id du LLM (celui de la config JSON). Renseigne par from_config ;
        # vide pour un provider construit directement.
        self.id = ""
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.system = system  # prompt systeme par defaut de ce provider
        # Valeurs par DEFAUT de ce LLM. Un role peut les surcharger a l'appel
        # (generate(max_tokens=..., params=...)) : voir _merge_call_settings.
        self.max_tokens = max_tokens
        self.params = params or {}
        # Active par l'Agent depuis logging.log_response : logge chaque
        # echange (input/output) au format JSON.
        self.log_response = False
        # Tarifs et fenetre de contexte du modele. Defauts NEUTRES (cout 0,
        # aucune verification) : un provider construit a la main — tests,
        # scripts — doit fonctionner sans configuration.
        self.pricing: Pricing = NO_PRICING
        self.context_window: int | None = None
        # Cache de prompt explicite sur le prefixe stable (bloc C). Porte par
        # l'ABC car c'est from_config qui le renseigne ; seuls les providers
        # qui savent quoi en faire l'exploitent.
        self.cache_system = False

    # --- Fabrique : appelable sur l'ABC (dispatch) ou une sous-classe (direct) ---
    @classmethod
    def from_config(
        cls, config: LLMConfig, max_retries: int | None = None
    ) -> LLMProvider:
        if cls is LLMProvider:
            target = LLMProvider._registry.get(config.provider)
            if target is None:
                dispo = ", ".join(sorted(LLMProvider._registry)) or "aucun"
                raise ValueError(
                    f"Provider inconnu : {config.provider!r} (disponibles : {dispo})"
                )
            return target.from_config(config, max_retries)

        # max_retries vient du JSON par defaut ; l'argument explicite le surcharge.
        retries = config.max_retries if max_retries is None else max_retries

        # Sous-classe concrete : construction commune (surchargeable si besoin).
        try:
            provider = cls(
                model=config.model,
                api_key=config.key,  # SecretStr -> valeur reelle
                base_url=config.url,
                max_tokens=config.max_tokens,
                max_retries=retries,
                timeout=config.timeout,
                params=config.params,
                system=config.system,
            )
        except TypeError as exc:
            # Le contrat de LLMProvider.__init__ n'est pas respecte par la
            # sous-classe. Sans cette garde, l'erreur brute de Python
            # ("unexpected keyword argument 'api_key'") ne dit pas OU est le
            # probleme : le seul indice serait la ligne de la fabrique, pas
            # le fichier du provider fautif.
            raise TypeError(
                f"{cls.__name__} ne respecte pas le contrat de construction "
                f"de LLMProvider.__init__ (model, api_key, base_url, "
                f"max_tokens, max_retries, timeout, params, system) : {exc}"
            ) from exc
        provider.id = config.id
        provider.pricing = Pricing.from_config(config.pricing)
        provider.context_window = config.context_window
        provider.cache_system = config.cache_system
        return provider

    def _merge_call_settings(
        self, max_tokens: int | None, params: dict | None
    ) -> tuple[int, dict]:
        """Fusionne les surcharges d'appel (role) avec les valeurs du LLM.

        `max_tokens` remplace. `params` remplace EN BLOC, pas cle par cle :
        une fusion profonde ferait heriter silencieusement d'une sous-cle
        (ex. thinking.type du LLM sous un thinking.budget du role), erreur
        tres difficile a diagnostiquer. None => valeur du LLM.
        """
        return (
            self.max_tokens if max_tokens is None else max_tokens,
            self.params if params is None else params,
        )

    # Methode publique = logique partagee (retry, tracking, etc.)
    async def generate(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
        *,
        max_tokens: int | None = None,
        params: dict | None = None,
        check_window: bool = True,
    ) -> LLMResponse:
        """tool_choice : None/'auto' (defaut), 'any' (forcer un outil),
        'none' (interdire les outils, forcer une reponse textuelle).

        max_tokens / params : surcharges d'APPEL, typiquement issues du
        `llm_config` d'un role. None => valeurs du LLM. La fusion a lieu ICI,
        une seule fois : _call recoit toujours des valeurs effectives.

        check_window : verifie que le prompt tient dans context_window avant
        d'appeler. Desactivable pour un appel qui MESURE deliberement un
        prompt trop long (compaction d'historique).
        """
        # Repli sur le prompt systeme de la config si aucun n'est fourni.
        system = system or self.system
        eff_max_tokens, eff_params = self._merge_call_settings(max_tokens, params)

        # Garde AVANT l'appel : un prompt hors fenetre est une erreur
        # DETERMINISTE. La laisser a l'API coute le transfert complet de la
        # requete (base64 des images compris), puis max_retries tentatives qui
        # echoueront toutes a l'identique.
        if check_window:
            check_context(
                system, messages, eff_max_tokens, self.context_window, self.model
            )

        started = time.perf_counter()
        for attempt in range(self.max_retries):
            try:
                response = await self._call(
                    system,
                    messages,
                    tools,
                    tool_choice,
                    max_tokens=eff_max_tokens,
                    params=eff_params,
                )
            except self._retryable_errors() as exc:
                if attempt == self.max_retries - 1:
                    # Dernier echec : on le mesure avant de propager, sinon
                    # les pannes sont le seul evenement qui n'apparait jamais
                    # dans les metriques — precisement celui qu'on cherche.
                    await emit_llm(
                        self.id or self.model,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        stop_reason="error",
                        attempts=attempt + 1,
                        ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise
                delay = self._backoff_delay(attempt)
                # Un retry silencieux rend un endpoint dégradé invisible : on
                # veut le voir dans les logs, pas juste "l'agent est lent".
                logger.warning(
                    "{} : tentative {}/{} échouée ({}), nouvel essai dans {:.1f}s",
                    self.model,
                    attempt + 1,
                    self.max_retries,
                    type(exc).__name__,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            # Comptabilite APRES le succes et hors de la boucle de retry :
            # un appel qui a leve n'a pas produit de tokens de sortie, et le
            # compter gonflerait le nombre d'appels — donc max_calls_run.
            # record_usage() est un no-op hors d'un run_scope : un provider
            # utilise seul continue de fonctionner.
            cost = record_usage(self.id or self.model, response.usage, self.pricing)
            # Evenement de mesure (bloc D). emit_llm est un no-op hors d'un
            # metrics_scope : meme discipline que record_usage, aucun attribut
            # a injecter dans le provider.
            await emit_llm(
                self.id or self.model,
                usage=response.usage,
                latency_ms=(time.perf_counter() - started) * 1000,
                stop_reason=response.stop_reason or "",
                cost_usd=cost,
                attempts=attempt + 1,
            )
            if self.log_response:
                self._log_exchange(
                    system,
                    messages,
                    tools,
                    tool_choice,
                    response,
                    eff_max_tokens,
                    eff_params,
                )
            return response
        raise RuntimeError("generate: sortie de boucle inattendue")

    def _log_exchange(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None,
        tool_choice: str | None,
        response: LLMResponse,
        max_tokens: int | None = None,
        params: dict | None = None,
    ) -> None:
        """Logge l'échange complet (input/output) d'un appel LLM en JSON.

        max_tokens / params sont les valeurs EFFECTIVES de l'appel (apres
        surcharge par le role) : sans elles, impossible de savoir depuis le
        log quel reglage a reellement ete applique.
        """
        payload = {
            "input": {
                "model": self.model,
                "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
                "params": self.params if params is None else params,
                "system": system,
                "messages": _truncate_images(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            },
            "output": {
                "text": response.text,
                "model": response.model,
                # Detail complet : cache et raisonnement apparaissent ici,
                # la ou deux entiers les rendaient invisibles.
                "usage": response.usage.as_dict(),
                "stop_reason": response.stop_reason,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments}
                    for c in response.tool_calls
                ],
            },
        }
        logger.bind(llm_exchange=True).info(
            json.dumps(payload, ensure_ascii=False, indent=4, default=_json_default)
        )

    @abstractmethod
    async def _call(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
        *,
        max_tokens: int | None = None,
        params: dict | None = None,
    ) -> LLMResponse:
        """Appel API brut. max_tokens/params sont deja fusionnes par
        generate() : les utiliser tels quels, sans repli sur self."""

    @abstractmethod
    def _retryable_errors(self) -> tuple[type[Exception], ...]: ...

    @abstractmethod
    def build_tool_turn(
        self, response: LLMResponse, results: list[ToolResult]
    ) -> list[dict]:
        """Messages à ajouter à l'historique après exécution des tools :
        le tour assistant (avec les tool_use) + les résultats, au format
        propre au provider (Anthropic et OpenAI diffèrent)."""

    def image_block(self, image: Image) -> dict:
        """Construit le bloc image au format du provider (à surcharger).

        Non-implémenté par défaut : tous les modèles ne gèrent pas la vision.
        """
        raise NotImplementedError(
            f"{type(self).__name__} ne gère pas les images (modèle {self.model!r})"
        )

    def _backoff_delay(self, attempt: int) -> float:
        """Backoff exponentiel PLAFONNÉ avec jitter.

        Le jitter évite que des clients synchronisés par un même 429
        retentent tous exactement au même instant (thundering herd) ; le
        plafond borne l'attente quel que soit max_retries.
        """
        return min(2.0**attempt, 30.0) * random.uniform(0.5, 1.5)

    # HOOK OPTIONNEL, volontairement concret et vide — pas un oubli
    # d'@abstractmethod.
    #
    # B027 suppose qu'une methode vide dans une ABC devrait etre abstraite.
    # Ce n'est pas le cas ici : la liberation de ressources est une
    # PARTICULARITE des providers qui en detiennent. Un provider sans client
    # (modele local charge en memoire) ou un double de test n'a rien a fermer.
    # La rendre abstraite les obligerait tous a ecrire une methode vide, ce
    # qui contredit la promesse « ajouter un fournisseur = creer un fichier,
    # rien d'autre a modifier ».
    #
    # Le contrat est donc : l'Agent appelle aclose() sur TOUS les providers ;
    # ceux qui detiennent un client HTTP surchargent, les autres ignorent.
    async def aclose(self) -> None:  # noqa: B027
        """Libere les ressources du provider (client HTTP...). No-op par defaut."""

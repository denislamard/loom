from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from loguru import logger


@dataclass(frozen=True, slots=True)
class Usage:
    """Consommation d'UN appel LLM, normalisée entre fournisseurs.

    Frozen : un Usage est un FAIT mesuré, pas un accumulateur. On additionne
    par `+` (qui produit un nouvel objet), jamais par mutation — sans quoi
    deux run() concurrents partageant une référence corrompraient leurs
    totaux respectifs sans laisser de trace.

    Sémantique des champs — c'est là que se joue la normalisation :

    `input` = tokens d'entrée facturés au TARIF PLEIN, cache exclu.
        Anthropic renvoie déjà cette valeur (usage.input_tokens exclut le
        cache). OpenAI renvoie prompt_tokens qui INCLUT les tokens lus en
        cache : on soustrait. Sans cette correction, les deux fournisseurs
        ne comptent pas la même chose et tout total mélangé est faux.

    `cache_read` / `cache_write` : facturés à des tarifs DIFFÉRENTS de
        l'entrée (typiquement 0,1x en lecture, 1,25x en écriture chez
        Anthropic). Les fondre dans `input` rendrait le cache invisible dans
        le coût — donc impossible à évaluer.

    `reasoning` : tokens de raisonnement. Attention, ils sont DÉJÀ COMPTÉS
        dans `output` (les deux APIs les facturent en sortie). Champ
        purement informatif : ne jamais l'ajouter au total, sous peine de
        double comptage. Il sert à diagnostiquer un thinking qui dévore le
        budget — le mode adaptatif de M3, typiquement.

    `estimated` : l'API n'a pas renvoyé d'usage, les valeurs sont approchées.
        Un chiffre estimé qui se présente comme mesuré est pire qu'une
        absence de chiffre : le drapeau se propage aux agrégats.
    """

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    reasoning: int = 0
    calls: int = 0
    estimated: bool = False

    # ------------------------------------------------------------- agrégats
    @property
    def prompt(self) -> int:
        """Taille réelle du prompt envoyé, cache compris.

        C'est ce chiffre — et non `input` — qu'il faut comparer à la fenêtre
        de contexte : un prompt de 150k tokens dont 140k viennent du cache
        reste un prompt de 150k tokens pour le modèle.
        """
        return self.input + self.cache_read + self.cache_write

    @property
    def total(self) -> int:
        """Total facturable. `reasoning` est exclu : déjà dans `output`."""
        return self.prompt + self.output

    @property
    def cache_hit_rate(self) -> float:
        """Part du prompt servie par le cache. 0.0 si pas de prompt."""
        return self.cache_read / self.prompt if self.prompt else 0.0

    # ------------------------------------------------------------ opérations
    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input=self.input + other.input,
            output=self.output + other.output,
            cache_read=self.cache_read + other.cache_read,
            cache_write=self.cache_write + other.cache_write,
            reasoning=self.reasoning + other.reasoning,
            calls=self.calls + other.calls,
            # Un total contenant une seule estimation EST une estimation.
            estimated=self.estimated or other.estimated,
        )

    __radd__ = __add__  # permet sum(usages, Usage())

    def as_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "reasoning": self.reasoning,
            "calls": self.calls,
            "prompt": self.prompt,
            "total": self.total,
            "estimated": self.estimated,
        }

    def __str__(self) -> str:
        parts = [f"{self.input} in", f"{self.output} out"]
        if self.cache_read or self.cache_write:
            parts.append(f"cache {self.cache_read}r/{self.cache_write}w")
        if self.reasoning:
            parts.append(f"{self.reasoning} raisonnement")
        suffix = " (estimé)" if self.estimated else ""
        return f"{' / '.join(parts)}{suffix}"

    # ----------------------------------------------------------- extraction
    @classmethod
    def from_anthropic(cls, raw: Any) -> Usage:
        """Extrait l'usage d'une réponse Anthropic (ou compatible).

        `getattr` partout et non un accès direct : les endpoints compatibles
        (MiniMax, proxys) implémentent un sous-ensemble du champ `usage`.
        Un compteur manquant doit valoir 0, pas faire tomber l'appel — la
        réponse du modèle, elle, est bonne.
        """
        usage = getattr(raw, "usage", None)
        if usage is None:
            return _missing(getattr(raw, "model", "?"))
        return cls(
            input=_int(usage, "input_tokens"),
            output=_int(usage, "output_tokens"),
            cache_read=_int(usage, "cache_read_input_tokens"),
            cache_write=_int(usage, "cache_creation_input_tokens"),
            calls=1,
        )

    @classmethod
    def from_openai(cls, raw: Any) -> Usage:
        """Extrait l'usage d'une réponse OpenAI (ou compatible).

        Deux corrections indispensables :
        - prompt_tokens INCLUT les tokens lus en cache : on les soustrait
          pour que `input` signifie la même chose que côté Anthropic ;
        - les sous-objets `*_tokens_details` sont absents chez la plupart des
          endpoints compatibles (Together, vLLM, Ollama).
        """
        usage = getattr(raw, "usage", None)
        if usage is None:
            return _missing(getattr(raw, "model", "?"))

        prompt = _int(usage, "prompt_tokens")
        cached = _int(getattr(usage, "prompt_tokens_details", None), "cached_tokens")
        reasoning = _int(
            getattr(usage, "completion_tokens_details", None), "reasoning_tokens"
        )
        return cls(
            # max(0, ...) : un endpoint compatible peut renvoyer un
            # cached_tokens incohérent avec prompt_tokens. Un input négatif
            # produirait un coût négatif, invisible dans une somme.
            input=max(0, prompt - cached),
            output=_int(usage, "completion_tokens"),
            cache_read=cached,
            reasoning=reasoning,
            calls=1,
        )

    def replace(self, **kwargs) -> Usage:
        return replace(self, **kwargs)


ZERO = Usage()


def _int(obj: Any, name: str) -> int:
    """Attribut entier d'un objet SDK, 0 si absent ou nul."""
    value = getattr(obj, name, 0) if obj is not None else 0
    return int(value) if isinstance(value, (int, float)) else 0


_warned_models: set[str] = set()


def _missing(model: str) -> Usage:
    """Usage vide marqué `estimated` quand l'API n'a rien renvoyé.

    Averti UNE FOIS par modèle : sinon un endpoint sans compteur noie les
    logs. Le drapeau `estimated`, lui, reste sur chaque appel et remonte
    jusqu'aux agrégats — c'est lui qui porte l'information, pas le log.
    """
    if model not in _warned_models:
        _warned_models.add(model)
        logger.warning(
            "Le modèle {!r} ne renvoie pas de compteur d'usage : "
            "consommation et coût seront estimés pour ce modèle",
            model,
        )
    return Usage(calls=1, estimated=True)


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #
# Caractères par token. 3,6 pour du français : le vocabulaire BPE des modèles
# est optimisé pour l'anglais (~4), le français paie ses accents et ses
# terminaisons. Valeur calibrée pour SUR-estimer légèrement : une estimation
# basse ferait passer un prompt hors budget, l'inverse ne coûte qu'une marge.
CHARS_PER_TOKEN = 3.6


def estimate_tokens(value: Any) -> int:
    """Estime grossièrement le nombre de tokens d'un message ou d'une liste.

    Sert à DEUX choses seulement : refuser avant l'appel un prompt qui
    dépasse manifestement la fenêtre de contexte, et alimenter le compteur
    quand l'endpoint ne renvoie rien. Ne jamais l'utiliser pour de la
    facturation — l'écart au réel atteint facilement 15 %.

    Les blocs image sont comptés forfaitairement : leur base64 pèse des
    centaines de milliers de caractères pour ~1 500 tokens réels. Les
    compter au ratio texte donnerait un chiffre absurde.
    """
    if isinstance(value, str):
        return int(len(value) / CHARS_PER_TOKEN) + 1
    if isinstance(value, dict):
        if value.get("type") in ("image", "image_url"):
            return IMAGE_TOKENS
        return sum(estimate_tokens(v) for k, v in value.items() if k != "type")
    if isinstance(value, (list, tuple)):
        return sum(estimate_tokens(v) for v in value)
    return 0


# Coût forfaitaire d'une image. ~1 100 tokens pour une image de 1000x1000 chez
# Anthropic (w*h/750) ; 1500 couvre le cas courant sans le sous-estimer.
IMAGE_TOKENS = 1500

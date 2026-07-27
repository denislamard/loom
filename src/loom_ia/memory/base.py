from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # MemoryConfig vit dans utils.settings, avec les autres configs.
    from loom_ia.utils.settings import MemoryConfig


# --------------------------------------------------------------------------- #
# Sérialisation
# --------------------------------------------------------------------------- #
def to_jsonable(obj: Any) -> Any:
    """Convertit récursivement une valeur en structures JSON pures.

    L'historique manipulé par l'Agent est un mélange de dicts simples et
    d'objets SDK (blocs Anthropic, messages OpenAI) réinjectés tels quels via
    `build_tool_turn`. Ces objets exposent tous `model_dump()`. On normalise
    AVANT de stocker : tous les backends manipulent alors la même donnée pure,
    et l'InMemory se comporte comme les backends persistants (pas de référence
    vivante vers un objet SDK qui traîne).
    """
    if hasattr(obj, "model_dump"):
        return to_jsonable(obj.model_dump())
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


_IMAGE_PLACEHOLDER = {"type": "text", "text": "[image omise de l'historique]"}


def strip_media(messages: list[dict]) -> list[dict]:
    """Remplace les blocs image par un court texte.

    On ne veut ni stocker le base64 des images (poids), ni les ré-envoyer à
    chaque tour suivant (coût en tokens). Le placeholder garde un historique
    STRUCTURELLEMENT valide (un bloc `text` reste accepté par les deux APIs).
    Gère le format Anthropic (`type: image`) et OpenAI (`type: image_url`).
    """

    def clean(node: Any) -> Any:
        if isinstance(node, dict):
            if node.get("type") in ("image", "image_url"):
                return dict(_IMAGE_PLACEHOLDER)
            return {k: clean(v) for k, v in node.items()}
        if isinstance(node, list):
            return [clean(v) for v in node]
        return node

    return [clean(m) for m in messages]


_THINKING_TYPES = {"thinking", "redacted_thinking"}
_JUNK_TEXT = {"", "<think>", "</think>"}


def strip_thinking(messages: list[dict]) -> list[dict]:
    """Retire le raisonnement des tours TERMINÉS avant stockage.

    Le raisonnement d'un tour passé n'a pas à être re-stocké ni renvoyé au
    modèle au tour suivant : poids et tokens inutiles. On enlève les blocs
    `thinking` / `redacted_thinking`, et les blocs `text` réduits à une balise
    de pensée (certains modèles, ex. MiniMax-M3 via endpoint Anthropic, font
    fuiter `</think>` en contenu). Les messages dont le `content` est une simple
    chaîne ne sont pas touchés.

    À n'appliquer QU'À la persistance : pendant la boucle, le bloc `thinking`
    du tour courant doit rester (Anthropic l'exige lors de la résolution d'un
    tool_use).
    """

    def keep(block: Any) -> bool:
        if not isinstance(block, dict):
            return True
        if block.get("type") in _THINKING_TYPES:
            return False
        if (
            block.get("type") == "text"
            and str(block.get("text", "")).strip() in _JUNK_TEXT
        ):
            return False
        return True

    out: list[dict] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            m = {**m, "content": [b for b in content if keep(b)]}
        out.append(m)
    return out


# --------------------------------------------------------------------------- #
# Aplatissement des tours d'outils (portabilité inter-providers)
# --------------------------------------------------------------------------- #

# Taille max d'un résultat d'outil CONSERVÉ DANS L'HISTORIQUE. À distinguer de
# MAX_TOOL_OUTPUT (agent.py) : celui-ci borne ce que le LLM voit PENDANT le
# tour ; celui-là borne ce qui est relu à chaque tour suivant, pour toujours.
MAX_STORED_TOOL_RESULT = 2_000


def _short(value: Any, limit: int = 80) -> str:
    """Représentation compacte d'un argument d'outil, pour la trace textuelle."""
    try:
        out = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        out = str(value)
    return out if len(out) <= limit else out[:limit] + "…"


def _result_text(content: Any) -> str:
    """Texte d'un tool_result : chaîne directe, ou blocs `text` concaténés."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return "" if content is None else str(content)


def _call_id(source: Any, key: str) -> str | None:
    """Identifiant d'appel d'outil porté par `source[key]`, normalisé en `str`.

    Les blocs d'historique sont des `dict` non paramétrés : `block.get("id")`
    vaut `Any | None` pour le vérificateur de types, ce qui interdit de s'en
    servir comme clé d'un `dict[str, ...]`. Le passage par cette fonction rend
    l'intention explicite ET vérifiable.

    La normalisation par `str()` n'est pas cosmétique : la spécification ne
    contraint pas le type de l'id, et un endpoint compatible peut renvoyer un
    entier. Normaliser des DEUX côtés — collecte et lecture — garantit
    l'appariement quel que soit le type d'origine. Rejeter les non-`str`
    ferait au contraire perdre le résultat, remplacé par
    « (résultat non disponible) » sans que rien ne l'explique.
    """
    value = source.get(key) if isinstance(source, dict) else None
    if isinstance(value, str):
        return value or None
    # bool est un int : un `is_error` mal placé ne doit pas devenir un id.
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def _result_for(
    source: Any, key: str, results: dict[str, tuple[str, bool]]
) -> tuple[str, bool] | None:
    """Résultat associé à un appel d'outil, ou None s'il n'y en a pas.

    None couvre deux cas volontairement confondus : appel sans id exploitable,
    et appel dont le résultat manque (tour interrompu par une exception en
    pleine boucle). Dans les deux cas la trace stockée porte
    « (résultat non disponible) » — l'historique reste lisible et valide.
    """
    call_id = _call_id(source, key)
    return results.get(call_id) if call_id else None


def _collect_results(messages: list[dict]) -> dict[str, tuple[str, bool]]:
    """Indexe tous les résultats d'outils du lot : call_id -> (texte, erreur).

    Les deux formats coexistent : bloc `tool_result` dans un message user
    (Anthropic) et message `role: "tool"` (OpenAI).
    """
    out: dict[str, tuple[str, bool]] = {}
    for message in messages:
        if message.get("role") == "tool":
            call_id = _call_id(message, "tool_call_id")
            if call_id:
                out[call_id] = (_result_text(message.get("content")), False)
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    call_id = _call_id(block, "tool_use_id")
                    if call_id:
                        out[call_id] = (
                            _result_text(block.get("content")),
                            bool(block.get("is_error")),
                        )
    return out


def _tool_line(
    name: Any,
    args: Any,
    result: tuple[str, bool] | None,
    max_result: int | None,
) -> str:
    """Une ligne de trace : `[outil nom(args) → résultat]`."""
    rendered_args = (
        ", ".join(f"{k}={_short(v)}" for k, v in args.items())
        if isinstance(args, dict)
        else ""
    )
    if result is None:
        # Appel sans résultat : tour interrompu (exception en cours de boucle).
        rendered = "(résultat non disponible)"
    else:
        text, is_error = result
        if max_result and len(text) > max_result:
            text = text[:max_result] + f"…[tronqué : {len(text)} car.]"
        rendered = f"ERREUR : {text}" if is_error else text
    return f"[outil {name}({rendered_args}) → {rendered}]"


def _flatten(
    message: dict,
    results: dict[str, tuple[str, bool]],
    max_result: int | None,
) -> str:
    """Réduit le contenu d'un message à du texte pur.

    Les blocs `tool_result` n'émettent rien : ils sont déjà rattachés à leur
    appel dans le message assistant précédent. Les blocs d'un type non reconnu
    (spécifiques à un fournisseur) sont ignorés — l'historique ne conserve que
    ce qui a un sens pour n'importe quel modèle.
    """
    parts: list[str] = []
    content = message.get("content")

    if isinstance(content, str):
        if content.strip():
            parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                text = str(block.get("text", "")).strip()
                if text:
                    parts.append(text)
            elif kind == "tool_use":  # Anthropic
                parts.append(
                    _tool_line(
                        block.get("name"),
                        block.get("input"),
                        _result_for(block, "id", results),
                        max_result,
                    )
                )

    for call in message.get("tool_calls") or []:  # OpenAI
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):  # OpenAI transmet les arguments en JSON
            try:
                args = json.loads(args)
            except (TypeError, ValueError):
                args = {}
        parts.append(
            _tool_line(
                fn.get("name"), args, _result_for(call, "id", results), max_result
            )
        )

    return "\n".join(parts)


def collapse_tool_turns(
    messages: list[dict],
    max_result: int | None = MAX_STORED_TOOL_RESULT,
) -> list[dict]:
    """Réduit les tours d'outils à du texte : historique PORTABLE.

    Motivation : les formats de tours d'outils sont mutuellement illisibles
    d'un fournisseur à l'autre (`tool_use`/`tool_result` Anthropic vs message
    `role: "tool"` OpenAI). Un historique stocké dans l'un est rejeté par
    l'autre — changer le LLM du rôle 'main' casserait toutes les sessions
    existantes. On stocke donc une TRACE TEXTUELLE de l'appel :

        [outil multiply(a=64, b=64) → 4096]

    Ce que le modèle a besoin de savoir d'un tour PASSÉ (« j'ai appelé cet
    outil, voici ce qu'il a répondu ») tient entièrement dans cette ligne. Le
    format structuré n'est indispensable que PENDANT le tour courant, où l'API
    exige l'appariement tool_use/tool_result — donc en mémoire, dans la boucle,
    jamais en persistance. Même frontière que `strip_thinking`.

    Effets de bord voulus : moins de tokens relus à chaque tour, historique
    lisible à l'œil nu dans la console du backend, et alternance stricte
    user/assistant (les messages consécutifs de même rôle sont fusionnés).

    `max_result` borne la taille d'un résultat conservé ; `None` désactive.
    """
    results = _collect_results(messages)
    out: list[dict] = []
    for message in messages:
        if message.get("role") == "tool":
            continue  # résultat OpenAI : déjà rattaché à son appel
        text = _flatten(message, results, max_result)
        if not text:
            continue
        role = message.get("role")
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    return out


def sanitize_for_storage(messages: list[dict]) -> list[dict]:
    """Prépare des tours pour le stockage, dans le BON ORDRE.

    1. `to_jsonable` : les blocs SDK (raw Anthropic/OpenAI) deviennent des
       dicts purs. Indispensable en PREMIER : les nettoyages ci-dessous ne
       reconnaissent que des dicts (un objet SDK passerait au travers).
    2. `strip_media`   : images -> placeholder (poids/coût).
    3. `strip_thinking`: raisonnement des tours terminés retiré.
    4. `collapse_tool_turns` : tours d'outils -> trace textuelle. EN DERNIER,
       car il consomme des blocs que les étapes précédentes ont nettoyés (une
       image non remplacée, ou un `thinking` non retiré, finirait aplati en
       texte ou silencieusement perdu).

    5. Les messages au contenu VIDE sont écartés (texte "" ou liste vidée par
       les nettoyages) : les APIs rejettent un message sans contenu, et un tel
       message re-chargé rendrait la session définitivement invalide (400 à
       chaque tour suivant — un « poison pill » très dur à diagnostiquer).

    Point d'entrée unique appelé par l'Agent avant `memory.append`.
    """
    out = collapse_tool_turns(strip_thinking(strip_media(to_jsonable(messages))))
    return [m for m in out if m.get("content")]


# --------------------------------------------------------------------------- #
# Contrat
# --------------------------------------------------------------------------- #
@runtime_checkable
class MemoryStore(Protocol):
    """Persistance du fil d'une conversation, indexée par `session_id`.

    Le contrat est volontairement minimal : une unité stockée = un message
    (dict au format du provider). L'Agent charge l'historique en tête de
    `run()` et ajoute les nouveaux tours à la fin. Comme `ToolContext`, c'est
    un Protocol : un backend n'a pas besoin d'hériter, il suffit qu'il expose
    ces méthodes.
    """

    async def load(self, session_id: str) -> list[dict]:
        """Renvoie l'historique de la session (liste vide si inconnue)."""
        ...

    async def append(self, session_id: str, messages: list[dict]) -> None:
        """Ajoute des messages à la fin de l'historique de la session."""
        ...

    async def clear(self, session_id: str) -> None:
        """Supprime tout l'historique de la session (no-op si absente)."""
        ...

    async def sessions(self) -> list[str]:
        """Liste les identifiants de session connus."""
        ...

    async def aclose(self) -> None:
        """Libère les ressources (client réseau...). No-op par défaut."""
        ...


# --------------------------------------------------------------------------- #
# Fabrique
# --------------------------------------------------------------------------- #
def build_memory_store(config: MemoryConfig) -> MemoryStore:
    """Instancie le backend voulu. Imports différés : le SDK Firestore n'est
    requis que si on l'utilise réellement (comme les transports MCP http/sse).
    """
    if config.backend == "memory":
        from loom_ia.memory.in_memory import InMemoryStore

        return InMemoryStore()

    if config.backend == "json":
        if not config.path:
            raise ValueError("memory.backend 'json' : 'path' requis dans settings.json")
        from loom_ia.memory.json_file import JsonFileStore

        return JsonFileStore(config.path)

    if config.backend == "firestore":
        # Accepté par MemoryConfig (Literal) mais pas encore implémenté :
        # mieux vaut une erreur qui dit POURQUOI qu'un "backend inconnu".
        raise NotImplementedError(
            "Backend mémoire 'firestore' : prévu mais pas encore implémenté "
            "(module loom_ia.memory.firestore absent). "
            "Utiliser 'memory' ou 'json' en attendant."
        )

    raise ValueError(f"Backend mémoire inconnu : {config.backend!r}")

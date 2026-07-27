from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from loguru import logger

if TYPE_CHECKING:
    from loom_ia.tools.base import ToolContext
    from loom_ia.utils.settings import OutputConfig


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class ValidationResult:
    """Verdict d'un validateur sur une sortie de role.

    `value` porte la donnee NORMALISEE quand le validateur en produit une
    (le JSON reparse et re-serialise, par exemple) : le contrat peut alors
    renvoyer une sortie canonique plutot que le texte brut du modele.
    """

    ok: bool
    checker: str = ""
    reason: str = ""
    score: float | None = None  # None => validateur binaire
    value: str | None = None


@runtime_checkable
class Validator(Protocol):
    """Ce qu'un validateur doit savoir faire.

    Protocol et non ABC, comme ToolContext et MemoryStore : un validateur de
    test se fabrique en trois lignes, sans heriter de quoi que ce soit.
    """

    name: str

    async def check(self, output: str, ctx: ToolContext | None = None) -> ValidationResult: ...


# --------------------------------------------------------------------------- #
# Extraction JSON
# --------------------------------------------------------------------------- #
_FENCE_OPEN = re.compile(r"^\s*```(?:json|JSON)?\s*")
_FENCE_CLOSE = re.compile(r"\s*```\s*$")


def extract_json(text: str) -> Any:
    """Parse le JSON d'une reponse de LLM, malgre les enrobages courants.

    Trois passes, de la plus stricte a la plus tolerante : parse direct,
    retrait d'un bloc de code, puis extraction du premier objet ou tableau
    equilibre.

    On TOLERE a la lecture ce qu'on interdit dans le prompt. L'inverse —
    refuser une sortie correcte pour trois backticks — coute un tour de
    reparation complet pour rien.

    Leve ValueError si rien d'exploitable.
    """
    candidates = [text]

    stripped = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", text))
    if stripped != text:
        candidates.append(stripped)

    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    raise ValueError("aucun JSON exploitable dans la sortie")


# --------------------------------------------------------------------------- #
# Validateurs
# --------------------------------------------------------------------------- #
class NonEmpty:
    """Sortie non vide.

    Bete, mais c'est le mode d'echec le plus frequent d'un modele a thinking
    adaptatif dont max_tokens est trop bas : tout le budget part dans le
    raisonnement, le texte final est vide.
    """

    name = "non_empty"

    async def check(self, output, ctx=None) -> ValidationResult:
        if output and output.strip():
            return ValidationResult(True, self.name)
        return ValidationResult(False, self.name, "sortie vide")


class JsonSchema:
    """Sortie = JSON conforme a un JSON Schema.

    Le schema est celui que le role decrit deja en toutes lettres dans son
    prompt systeme. Le deplacer dans la config le rend VERIFIABLE au lieu de
    rester une intention.
    """

    name = "json_schema"

    def __init__(self, schema: dict) -> None:
        self.schema = schema
        try:
            from jsonschema import Draft202012Validator
        except ImportError as exc:  # pragma: no cover - dependance optionnelle
            raise RuntimeError("La validation par schema requiert 'jsonschema' (uv add jsonschema).") from exc
        # Le schema LUI-MEME est verifie une fois, a la construction : un
        # schema malforme dans settings.json doit echouer au demarrage de
        # l'agent, pas au 400e appel.
        Draft202012Validator.check_schema(schema)
        self._validator = Draft202012Validator(schema)

    async def check(self, output, ctx=None) -> ValidationResult:
        try:
            payload = extract_json(output)
        except ValueError as exc:
            return ValidationResult(False, self.name, str(exc))

        errors = sorted(self._validator.iter_errors(payload), key=lambda e: e.path)
        if not errors:
            # Sortie canonique : le modele a peut-etre entoure son JSON de
            # backticks. On renvoie la forme propre, pas la sienne.
            return ValidationResult(True, self.name, value=json.dumps(payload, ensure_ascii=False))

        # Message ACTIONNABLE : c'est lui qu'on renvoie au modele pour la
        # reparation. "champ X : type attendu string" corrige ; "schema
        # invalide" ne corrige rien.
        details = "; ".join(
            f"{'.'.join(str(p) for p in err.absolute_path) or '<racine>'} : {err.message}" for err in errors[:5]
        )
        return ValidationResult(False, self.name, f"non conforme au schema — {details}")


class Regex:
    """Sortie qui doit (ou ne doit pas) correspondre a un motif.

    Usage typique : interdire les preambules ("Voici le JSON demande :") ou
    imposer un vocabulaire ferme pour un role de classification.
    """

    name = "regex"

    def __init__(self, pattern: str, must_match: bool = True) -> None:
        self.pattern = re.compile(pattern, re.S)
        self.must_match = must_match

    async def check(self, output, ctx=None) -> ValidationResult:
        found = bool(self.pattern.search(output))
        if found is self.must_match:
            return ValidationResult(True, self.name)
        verbe = "ne correspond pas au" if self.must_match else "correspond au"
        return ValidationResult(False, self.name, f"la sortie {verbe} motif {self.pattern.pattern!r}")


class MaxChars:
    """Plafond de longueur.

    Un role de classification qui rend 400 mots a ignore son prompt, meme si
    le mot juste est dedans.
    """

    name = "max_chars"

    def __init__(self, limit: int) -> None:
        self.limit = limit

    async def check(self, output, ctx=None) -> ValidationResult:
        if len(output) <= self.limit:
            return ValidationResult(True, self.name)
        return ValidationResult(False, self.name, f"{len(output)} caracteres (max {self.limit})")


# --------------------------------------------------------------------------- #
# Contrat de sortie
# --------------------------------------------------------------------------- #
# Produit une sortie. Recoit les messages de reparation a ajouter a la
# conversation (assistant fautif + retour utilisateur) ; vide au premier essai.
Produce = "Callable[[list[dict]], Awaitable[str]]"

# Reparation apres refus du JUGE. Chaque regle non tenue est rappelee AVEC son
# motif : sans la regle, le modele connait son erreur mais pas la contrainte, et
# corrige a l'aveugle.
#
# Seuls les criteres BLOQUANTS non tenus y figurent. Y ajouter les autres
# diluerait la correction : on demande de retirer un delai invente, pas de
# peaufiner le style au meme moment — au risque de casser la correction en
# soignant la forme.
JUDGE_REPAIR = (
    "Ta réponse a été rejetée par un évaluateur sur les points suivants :\n"
    "{details}\n"
    "Corrige ta réponse pour respecter ces critères et renvoie UNIQUEMENT "
    "la version corrigée, sans excuse ni commentaire."
)

_REPAIR = (
    "Ta réponse précédente est invalide : {reason}.\n"
    "Corrige-la et renvoie UNIQUEMENT la réponse corrigée, "
    "sans excuse ni commentaire."
)


@dataclass(slots=True)
class OutputContract:
    """Contrat verifie sur la sortie d'un role, avec reparation.

    La boucle de reparation est LOCALE au role, volontairement : renvoyer une
    sortie invalide a l'orchestrateur lui coute un tour complet (raisonnement
    + re-decision d'outil) pour un probleme de format que le specialiste
    corrige seul en un appel. Ne remonte que ce qui est irrecuperable.
    """

    validators: list[Validator] = field(default_factory=list)
    repair_attempts: int = 1
    on_failure: str = "error"  # "error" | "passthrough"
    canonical: bool = True

    async def run_checks(self, output: str, ctx: ToolContext | None = None) -> tuple[bool, str, str]:
        """Applique TOUS les validateurs, meme apres un premier echec.

        Le retour de reparation liste ainsi tous les problemes d'un coup,
        plutot que d'en faire decouvrir un par tour.
        """
        reasons: list[str] = []
        canonical = output
        for validator in self.validators:
            result = await validator.check(output, ctx)
            if result.ok:
                if self.canonical and result.value is not None:
                    canonical = result.value
            else:
                reasons.append(f"[{result.checker}] {result.reason}")
        return (not reasons, " | ".join(reasons), canonical)

    async def enforce(
        self,
        produce: Any,
        *,
        role: str,
        ctx: ToolContext | None = None,
        metrics: Any = None,
        seed: list[dict] | None = None,
    ) -> str:
        """Produit une sortie, la valide, la fait reparer si besoin.

        `seed` amorce la conversation de reparation. Il sert au juge : quand
        celui-ci refuse une sortie, la reecriture doit repasser par le contrat
        — sinon une correction semantique peut casser la structure (un champ
        requis qui saute) et on aurait echange un defaut contre un autre.

        Leve ValueError si le contrat n'est pas tenu et on_failure="error".
        C'est le point d'ancrage de tout le bloc : Agent._exec_tool transforme
        cette exception en ToolResult(is_error=True), et le court-circuit
        `terminal` est conditionne a `not result.is_error`. Une sortie
        invalide devient donc STRUCTURELLEMENT incapable de partir verbatim a
        l'utilisateur — sans une ligne de plus dans agent.py.
        """
        extra: list[dict] = list(seed or [])
        last_reason = ""
        attempts = self.repair_attempts + 1
        output = ""

        for attempt in range(attempts):
            output = await produce(extra)
            ok, reason, canonical = await self.run_checks(output, ctx)

            if metrics is not None:
                await metrics.validation(role, ok=ok, attempt=attempt + 1, reason=reason)

            if ok:
                if attempt:
                    logger.info(
                        "rôle {!r} : sortie valide après {} réparation(s)",
                        role,
                        attempt,
                    )
                return canonical

            last_reason = reason
            logger.warning(
                "rôle {!r} : sortie invalide (essai {}/{}) — {}",
                role,
                attempt + 1,
                attempts,
                reason,
            )
            if attempt < attempts - 1:
                # On rejoue en CONVERSATION : le modele voit sa propre sortie
                # fautive et le diagnostic. Un simple "recommence" reproduit
                # la meme erreur.
                extra = [
                    {"role": "assistant", "content": output},
                    {"role": "user", "content": _REPAIR.format(reason=reason)},
                ]

        if self.on_failure == "passthrough":
            logger.error(
                "rôle {!r} : contrat non tenu, sortie renvoyée telle quelle — {}",
                role,
                last_reason,
            )
            return output
        raise ValueError(f"Sortie du rôle {role!r} invalide après {attempts} tentative(s) : {last_reason}")


def build_contract(cfg: OutputConfig | None) -> OutputContract | None:
    """Construit le contrat depuis le bloc `output` d'un role.

    None si le role n'en declare pas : cout nul pour les roles non contraints
    (reformulation, prose libre).
    """
    if cfg is None:
        return None

    validators: list[Validator] = []
    if cfg.non_empty:
        validators.append(NonEmpty())
    if cfg.json_schema is not None:
        validators.append(JsonSchema(cfg.json_schema))
    if cfg.max_chars is not None:
        validators.append(MaxChars(cfg.max_chars))
    if cfg.must_match:
        validators.append(Regex(cfg.must_match, must_match=True))
    if cfg.must_not_match:
        validators.append(Regex(cfg.must_not_match, must_match=False))

    if not validators:
        return None
    return OutputContract(
        validators=validators,
        repair_attempts=cfg.repair_attempts,
        on_failure=cfg.on_failure,
    )

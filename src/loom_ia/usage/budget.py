from __future__ import annotations

from dataclasses import dataclass

from loguru import logger

from loom_ia.usage.base import estimate_tokens
from loom_ia.usage.ledger import UsageLedger
from loom_ia.usage.pricing import format_cost


class BudgetExceeded(RuntimeError):
    """Plafond de consommation atteint.

    Hérite de RuntimeError et non d'une exception maison isolée : levée
    depuis un LLMTool, elle est capturée par `Agent._exec_tool` comme
    n'importe quelle erreur d'outil et devient un ToolResult(is_error=True).
    L'orchestrateur voit donc « ce rôle a épuisé son budget » et peut
    répondre avec ce qu'il a — plutôt que de faire tomber tout le run.
    """


class ContextOverflow(BudgetExceeded):
    """Le prompt dépasse la fenêtre de contexte du modèle."""


@dataclass(frozen=True, slots=True)
class Budget:
    """Plafonds de consommation, tous optionnels (None = pas de limite).

    Le plafond de RUN protège d'une boucle agentique qui s'emballe : un
    modèle qui rappelle le même outil en boucle brûle le budget sans qu'un
    max_iterations de 10 s'en aperçoive, si chaque tour coûte 40k tokens de
    contexte accumulé.

    Le plafond de SESSION protège du cumul : dix runs à 3 000 tokens ne
    déclenchent aucun plafond de run mais coûtent autant qu'un run de 30 000.
    C'est le plafond qui compte pour un produit facturé à l'usage.

    `on_exceed` — la politique compte plus que le plafond :

    - "finish" (défaut) : on interdit tout NOUVEL appel outillé et on force
      une réponse finale (tool_choice="none"). L'utilisateur reçoit une
      réponse, dégradée mais réelle. C'est exactement le mécanisme de
      secours déjà en place pour max_iterations : on le réutilise plutôt
      que d'inventer une seconde voie de sortie.
    - "raise" : BudgetExceeded remonte. À réserver aux traitements par lots,
      où interrompre coûte moins cher que produire une réponse partielle.
    - "warn" : on logge et on continue. Pour instrumenter un plafond avant
      de l'appliquer — savoir combien de runs l'auraient touché.
    """

    max_tokens_run: int | None = None
    max_cost_run: float | None = None
    max_calls_run: int | None = None
    max_cost_session: float | None = None
    max_tokens_session: int | None = None
    on_exceed: str = "finish"  # "finish" | "raise" | "warn"

    @property
    def active(self) -> bool:
        return any(
            (
                self.max_tokens_run,
                self.max_cost_run,
                self.max_calls_run,
                self.max_cost_session,
                self.max_tokens_session,
            )
        )

    def overrun(self, ledger: UsageLedger) -> str | None:
        """Motif de dépassement, ou None. Ne lève jamais : c'est l'APPELANT
        qui décide quoi faire, en fonction de sa position dans la boucle."""
        if self.max_tokens_run and ledger.total.total >= self.max_tokens_run:
            return (
                f"plafond de run atteint : {ledger.total.total} tokens "
                f"(max {self.max_tokens_run})"
            )
        if self.max_cost_run and ledger.cost >= self.max_cost_run:
            return (
                f"plafond de run atteint : {format_cost(ledger.cost)} "
                f"(max {format_cost(self.max_cost_run)})"
            )
        if self.max_calls_run and ledger.total.calls >= self.max_calls_run:
            return (
                f"plafond de run atteint : {ledger.total.calls} appels LLM "
                f"(max {self.max_calls_run})"
            )
        if self.max_tokens_session and (
            ledger.session_total.total >= self.max_tokens_session
        ):
            return (
                f"plafond de session atteint : {ledger.session_total.total} "
                f"tokens (max {self.max_tokens_session})"
            )
        if self.max_cost_session and ledger.session_cost >= self.max_cost_session:
            return (
                f"plafond de session atteint : "
                f"{format_cost(ledger.session_cost)} "
                f"(max {format_cost(self.max_cost_session)})"
            )
        return None

    def enforce(self, ledger: UsageLedger) -> str | None:
        """Applique la politique. Renvoie le motif si le run doit se terminer
        (politique "finish"), None s'il peut continuer. Lève si "raise"."""
        reason = self.overrun(ledger)
        if reason is None:
            return None
        if self.on_exceed == "raise":
            raise BudgetExceeded(reason)
        if self.on_exceed == "warn":
            logger.warning("budget dépassé (ignoré) : {}", reason)
            return None
        logger.warning("budget dépassé : {} — réponse finale forcée", reason)
        return reason


# --------------------------------------------------------------------------- #
# Fenêtre de contexte
# --------------------------------------------------------------------------- #
def check_context(
    system: str,
    messages: list[dict],
    max_tokens: int,
    context_window: int | None,
    model: str,
) -> int:
    """Vérifie AVANT l'appel que le prompt tient dans la fenêtre.

    Pourquoi ne pas laisser l'API répondre 400 : l'erreur arrive après le
    transfert de la requête complète — images base64 comprises — et après
    les tentatives de retry, qui échoueront toutes de la même façon puisque
    l'erreur n'est pas transitoire. Trois allers-retours pour un échec
    déterministe qu'un compte de caractères voit venir.

    La marge de `max_tokens` est incluse : la fenêtre borne l'ENTRÉE PLUS la
    SORTIE. Un prompt à 190k dans une fenêtre de 200k avec max_tokens=16k ne
    passe pas, alors que le prompt seul tient largement.

    Renvoie le nombre estimé de tokens d'entrée.
    """
    estimated = estimate_tokens(system) + estimate_tokens(messages)
    if context_window is None:
        return estimated

    needed = estimated + max_tokens
    if needed > context_window:
        raise ContextOverflow(
            f"Prompt trop long pour {model!r} : ~{estimated} tokens estimés "
            f"+ {max_tokens} de génération > fenêtre de {context_window}. "
            "Réduire max_tokens, compacter l'historique, ou repartir sur une "
            "nouvelle session."
        )
    if needed > context_window * 0.8:
        # Avertissement à 80 % : c'est le moment d'agir (compaction, nouvelle
        # session), pas quand le mur est atteint et que le run échoue déjà.
        logger.warning(
            "{} : prompt à {:.0%} de la fenêtre de contexte "
            "(~{} + {} / {}) — envisager une compaction d'historique",
            model,
            needed / context_window,
            estimated,
            max_tokens,
            context_window,
        )
    return estimated


def build_budget(cfg) -> Budget:
    """Construit depuis le bloc `budget` de settings.json."""
    if cfg is None:
        return Budget()
    return Budget(
        max_tokens_run=cfg.max_tokens_run,
        max_cost_run=cfg.max_cost_run,
        max_calls_run=cfg.max_calls_run,
        max_cost_session=cfg.max_cost_session,
        max_tokens_session=cfg.max_tokens_session,
        on_exceed=cfg.on_exceed,
    )

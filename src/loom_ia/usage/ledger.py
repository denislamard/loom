from __future__ import annotations

import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from loom_ia.usage.base import ZERO, Usage
from loom_ia.usage.pricing import NO_PRICING, Pricing, format_cost

# Registre du run courant. ContextVar et non attribut d'Agent : un Agent est
# partagé (serveur web, gather de run()), et un LLMProvider l'est aussi entre
# tous les rôles. Sans variable de contexte, il faudrait faire descendre un
# accumulateur à travers generate(), les tools, les rôles — du plomberie dans
# toutes les signatures. Ici, `record()` retrouve seul le bon registre, et deux
# run() concurrents ne se mélangent jamais.
current_ledger: ContextVar[UsageLedger | None] = ContextVar(
    "loom_usage_ledger", default=None
)
# Rôle courant : un provider est partagé, c'est la seule façon de savoir QUI
# a consommé. Réutilisé par le module de métriques.
current_role: ContextVar[str] = ContextVar("loom_usage_role", default="")


@dataclass(slots=True)
class Entry:
    """Une ligne d'agrégat : usage cumulé + coût cumulé."""

    usage: Usage = ZERO
    cost: float = 0.0

    def add(self, usage: Usage, cost: float) -> None:
        self.usage = self.usage + usage
        self.cost += cost


@dataclass
class UsageLedger:
    """Consommation d'UN run, ventilée par modèle et par rôle.

    Les deux ventilations répondent à deux questions différentes et toutes
    deux nécessaires :
    - par MODÈLE : combien me coûte tel endpoint (arbitrage tarifaire) ;
    - par RÔLE : quelle étape de mon agent est chère (arbitrage de design).

    Un même modèle porté par trois rôles apparaît une fois côté modèle et
    trois fois côté rôle. C'est exactement ce qu'on veut voir quand on se
    demande si `to_json` mérite Haiku ou si un modèle local suffirait.
    """

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str = ""
    started: float = field(default_factory=time.perf_counter)
    total: Usage = ZERO
    cost: float = 0.0
    by_model: dict[str, Entry] = field(default_factory=dict)
    by_role: dict[str, Entry] = field(default_factory=dict)
    # Consommation déjà accumulée par la session AVANT ce run (chargée depuis
    # le store). Nécessaire pour un plafond de session, qui n'a de sens que
    # cumulé sur toute la conversation.
    session_before: Entry = field(default_factory=Entry)

    def record(
        self, model: str, role: str, usage: Usage, pricing: Pricing = NO_PRICING
    ) -> float:
        """Enregistre un appel et renvoie son coût."""
        cost = pricing.cost(usage)
        self.total = self.total + usage
        self.cost += cost
        self.by_model.setdefault(model, Entry()).add(usage, cost)
        self.by_role.setdefault(role or "?", Entry()).add(usage, cost)
        return cost

    # ------------------------------------------------------------- lectures
    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    @property
    def session_total(self) -> Usage:
        """Total de la SESSION, ce run inclus."""
        return self.session_before.usage + self.total

    @property
    def session_cost(self) -> float:
        return self.session_before.cost + self.cost

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "usage": self.total.as_dict(),
            "cost_usd": round(self.cost, 6),
            "session_cost_usd": round(self.session_cost, 6),
            "by_model": {
                k: {"usage": v.usage.as_dict(), "cost_usd": round(v.cost, 6)}
                for k, v in self.by_model.items()
            },
            "by_role": {
                k: {"usage": v.usage.as_dict(), "cost_usd": round(v.cost, 6)}
                for k, v in self.by_role.items()
            },
        }

    def report(self) -> str:
        """Rapport lisible, pour un log de fin de run ou une CLI."""
        lines = [
            f"run {self.run_id} — {self.total} — {format_cost(self.cost)} "
            f"en {self.total.calls} appel(s), {self.elapsed_ms:.0f} ms"
        ]
        if self.total.cache_read:
            lines.append(f"  cache : {self.total.cache_hit_rate:.0%} du prompt")
        for role, entry in sorted(self.by_role.items(), key=lambda kv: -kv[1].cost):
            lines.append(
                f"  {role:<20} {entry.usage.total:>8} tok  "
                f"{format_cost(entry.cost):>10}"
            )
        if self.session_before.usage.calls:
            lines.append(
                f"  session {self.session_id!r} cumulée : "
                f"{self.session_total.total} tok, "
                f"{format_cost(self.session_cost)}"
            )
        if self.total.estimated:
            lines.append("  ⚠ contient des valeurs estimées (endpoint sans usage)")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Point d'entrée unique
# --------------------------------------------------------------------------- #
def record_usage(
    model: str, usage: Usage, pricing: Pricing = NO_PRICING, role: str = ""
) -> float:
    """Enregistre un appel dans le registre du run courant.

    Renvoie le coût, ou 0.0 hors de tout run. AUCUNE exception possible :
    la comptabilité ne doit jamais faire échouer une réponse. Un provider
    utilisé seul, hors Agent, fonctionne sans registre — c'est le cas des
    tests et des scripts.
    """
    ledger = current_ledger.get()
    if ledger is None:
        return pricing.cost(usage)
    return ledger.record(model, role or current_role.get(), usage, pricing)


class run_scope:
    """Ouvre un registre pour la durée d'un run.

        with run_scope(session_id, before) as ledger:
            ...
            logger.info(ledger.report())

    Gestionnaire synchrone alors que tout le harness est async : c'est
    volontaire. Une ContextVar se pose et se retire sans await, et un
    `async with` laisserait croire qu'il y a une I/O — donc un point
    d'annulation — là où il n'y en a pas.
    """

    __slots__ = ("_token", "ledger")

    def __init__(self, session_id: str = "", before: Entry | None = None) -> None:
        self.ledger = UsageLedger(
            session_id=session_id, session_before=before or Entry()
        )
        self._token = None

    def __enter__(self) -> UsageLedger:
        self._token = current_ledger.set(self.ledger)
        return self.ledger

    def __exit__(self, *exc) -> None:
        if self._token is not None:
            current_ledger.reset(self._token)


class role_scope:
    """Étiquette les appels d'un rôle. Posé par LLMTool autour de generate()."""

    __slots__ = ("_token", "name")

    def __init__(self, name: str) -> None:
        self.name = name
        self._token = None

    def __enter__(self) -> None:
        self._token = current_role.set(self.name)

    def __exit__(self, *exc) -> None:
        if self._token is not None:
            current_role.reset(self._token)

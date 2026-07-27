"""Comptabilité des tokens : mesure, tarification, plafonds.

Trois idées, dans cet ordre :
  1. `Usage` normalise ce que les APIs renvoient (elles ne comptent pas la
     même chose) ;
  2. `UsageLedger`, porté par une ContextVar, accumule sans plomberie ;
  3. `Budget` applique des plafonds, avec une politique de dépassement qui
     rend une réponse dégradée plutôt qu'une exception.
"""

from loom_ia.usage.base import ZERO, Usage, estimate_tokens
from loom_ia.usage.budget import (
    Budget,
    BudgetExceeded,
    ContextOverflow,
    build_budget,
    check_context,
)
from loom_ia.usage.ledger import (
    Entry,
    UsageLedger,
    current_ledger,
    current_role,
    record_usage,
    role_scope,
    run_scope,
)
from loom_ia.usage.pricing import NO_PRICING, Pricing, format_cost
from loom_ia.usage.store import (
    InMemoryUsageStore,
    JsonUsageStore,
    UsageStore,
    build_usage_store,
)

__all__ = [
    "NO_PRICING",
    "ZERO",
    "Budget",
    "BudgetExceeded",
    "ContextOverflow",
    "Entry",
    "InMemoryUsageStore",
    "JsonUsageStore",
    "Pricing",
    "Usage",
    "UsageLedger",
    "UsageStore",
    "build_budget",
    "build_usage_store",
    "check_context",
    "current_ledger",
    "current_role",
    "estimate_tokens",
    "format_cost",
    "record_usage",
    "role_scope",
    "run_scope",
]

from __future__ import annotations

from dataclasses import dataclass

from loom_ia.usage.base import Usage

# Multiplicateurs de cache par défaut, alignés sur la grille Anthropic :
# une écriture de cache coûte 1,25x l'entrée, une lecture 0,1x. Ils sont
# DÉRIVÉS et non codés en dur par modèle : quand un fournisseur suit la même
# grille (la plupart), déclarer input/output suffit. Un fournisseur qui s'en
# écarte surcharge explicitement dans settings.json.
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.10


@dataclass(frozen=True, slots=True)
class Pricing:
    """Tarifs d'un modèle, en dollars par MILLION de tokens.

    En configuration et jamais en dur dans le code : les grilles changent
    plus vite que les releases, et un même modèle servi par un endpoint
    compatible (Together, MiniMax, un vLLM interne) n'a pas le tarif de
    l'original. Une table codée en dur serait fausse le jour de sa fusion.

    Absence de tarif = coût 0, pas d'exception. Un modèle local n'a pas de
    prix ; refuser de tourner faute de grille tarifaire serait absurde. Le
    drapeau `known` permet aux rapports de distinguer « gratuit » de
    « non tarifé ».
    """

    input: float = 0.0
    output: float = 0.0
    cache_write: float | None = None  # None => input * 1.25
    cache_read: float | None = None  # None => input * 0.10

    @property
    def known(self) -> bool:
        return bool(self.input or self.output)

    @property
    def _write(self) -> float:
        return (
            self.input * CACHE_WRITE_MULTIPLIER
            if self.cache_write is None
            else self.cache_write
        )

    @property
    def _read(self) -> float:
        return (
            self.input * CACHE_READ_MULTIPLIER
            if self.cache_read is None
            else self.cache_read
        )

    def cost(self, usage: Usage) -> float:
        """Coût d'un usage, en dollars.

        `reasoning` n'apparaît pas : ces tokens sont déjà comptés dans
        `output` par les deux APIs. Les facturer une seconde fois
        doublerait le coût affiché de tout modèle à thinking.
        """
        return (
            usage.input * self.input
            + usage.output * self.output
            + usage.cache_write * self._write
            + usage.cache_read * self._read
        ) / 1_000_000

    @classmethod
    def from_config(cls, raw: dict | None) -> Pricing:
        """Construit depuis le bloc `pricing` d'une entrée `llm`."""
        if not raw:
            return cls()
        return cls(
            input=float(raw.get("input", 0.0)),
            output=float(raw.get("output", 0.0)),
            cache_write=_opt_float(raw.get("cache_write")),
            cache_read=_opt_float(raw.get("cache_read")),
        )


def _opt_float(value) -> float | None:
    return None if value is None else float(value)


NO_PRICING = Pricing()


def format_cost(amount: float) -> str:
    """Formate un coût. Les montants d'un run se comptent en millièmes de
    dollar : `$0.00` sur trois runs sur quatre serait inexploitable."""
    if amount >= 1:
        return f"${amount:.2f}"
    if amount >= 0.001:
        return f"${amount:.4f}"
    return f"${amount:.6f}"

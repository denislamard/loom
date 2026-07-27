from __future__ import annotations

import asyncio
import json
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from loguru import logger

from loom_ia.usage import ZERO, Usage, current_ledger, current_role

if TYPE_CHECKING:
    from loom_ia.utils.settings import MetricsConfig


@dataclass(slots=True)
class Event:
    """Un fait mesure. Une ligne JSONL = un evenement.

    Volontairement PLAT : c'est ce qui permet de le charger tel quel dans
    DuckDB, pandas ou BigQuery sans etape de transformation.
    """

    kind: str  # "llm" | "tool" | "validation" | "run"
    name: str  # id du modele, nom de l'outil, nom du checker
    ts: float = field(default_factory=time.time)
    run_id: str = ""
    session_id: str = ""
    role: str = ""
    ok: bool = True
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    attempts: int = 1
    stop_reason: str = ""
    error: str = ""
    score: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Recorder(Protocol):
    """Destination des evenements.

    Protocol : brancher Prometheus, BigQuery ou un double de test ne demande
    que deux methodes.
    """

    async def emit(self, event: Event) -> None: ...
    async def aclose(self) -> None: ...


class NullRecorder:
    """Aucune mesure. Defaut : l'observabilite est opt-in, cout nul eteinte."""

    async def emit(self, event: Event) -> None:
        return None

    async def aclose(self) -> None:
        return None


class JsonlRecorder:
    """Un fichier JSONL append-only.

    Pourquoi pas les logs applicatifs : ils melangent prose et donnees, et
    changent de format au gre des refactos. Un flux d'evenements types se
    requete directement et survit aux changements de niveau de log.
    """

    def __init__(self, path: str | Path, buffer_size: int = 20) -> None:
        self._path = Path(path).expanduser()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._buffer: list[str] = []
        self._buffer_size = buffer_size
        self._lock = asyncio.Lock()
        logger.info("Métriques dans {}", self._path)

    async def emit(self, event: Event) -> None:
        line = json.dumps(asdict(event), ensure_ascii=False, default=str)
        async with self._lock:
            self._buffer.append(line)
            if len(self._buffer) >= self._buffer_size:
                await self._flush_locked()

    async def _flush_locked(self) -> None:
        if not self._buffer:
            return
        chunk, self._buffer = self._buffer, []
        try:
            # I/O hors boucle d'evenements : la mesure ne bloque jamais un run.
            await asyncio.to_thread(self._append, chunk)
        except OSError as exc:
            # Un disque plein ne doit pas faire tomber l'agent : la mesure est
            # accessoire, la reponse ne l'est pas.
            logger.error("métriques non écrites : {}", exc)

    def _append(self, lines: list[str]) -> None:
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    async def aclose(self) -> None:
        async with self._lock:
            await self._flush_locked()


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #
class Metrics:
    """Facade posee sur un Recorder.

    Remplit run_id / session_id / role depuis les ContextVar du registre de
    consommation, pour que les points d'appel restent a une ligne et que les
    deux systemes racontent forcement la meme histoire.
    """

    def __init__(self, recorder: Recorder | None = None) -> None:
        self._recorder: Recorder = recorder or NullRecorder()

    @property
    def enabled(self) -> bool:
        return not isinstance(self._recorder, NullRecorder)

    async def _emit(self, **kwargs) -> None:
        ledger = current_ledger.get()
        await self._recorder.emit(
            Event(
                run_id=ledger.run_id if ledger else "",
                session_id=ledger.session_id if ledger else "",
                role=current_role.get(),
                **kwargs,
            )
        )

    async def llm(
        self,
        model: str,
        *,
        usage: Usage = ZERO,
        latency_ms: float,
        stop_reason: str = "",
        cost_usd: float = 0.0,
        attempts: int = 1,
        ok: bool = True,
        error: str = "",
    ) -> None:
        await self._emit(
            kind="llm",
            name=model,
            input_tokens=usage.input,
            output_tokens=usage.output,
            cache_read=usage.cache_read,
            cache_write=usage.cache_write,
            total_tokens=usage.total,
            latency_ms=latency_ms,
            stop_reason=stop_reason,
            cost_usd=cost_usd,
            attempts=attempts,
            ok=ok,
            error=error,
        )

    async def tool(
        self,
        name: str,
        *,
        latency_ms: float,
        ok: bool,
        error: str = "",
        size: int = 0,
    ) -> None:
        await self._emit(
            kind="tool",
            name=name,
            latency_ms=latency_ms,
            ok=ok,
            error=error,
            extra={"output_chars": size},
        )

    async def validation(
        self,
        role: str,
        *,
        ok: bool,
        attempt: int,
        reason: str = "",
        score: float | None = None,
        checker: str = "contract",
    ) -> None:
        await self._emit(
            kind="validation",
            name=checker,
            ok=ok,
            attempts=attempt,
            error=reason,
            score=score,
            extra={"validated_role": role},
        )

    async def run(
        self, *, latency_ms: float, iterations: int, ok: bool, error: str = ""
    ) -> None:
        ledger = current_ledger.get()
        usage = ledger.total if ledger else ZERO
        await self._emit(
            kind="run",
            name="agent",
            input_tokens=usage.input,
            output_tokens=usage.output,
            cache_read=usage.cache_read,
            cache_write=usage.cache_write,
            total_tokens=usage.total,
            cost_usd=ledger.cost if ledger else 0.0,
            latency_ms=latency_ms,
            ok=ok,
            error=error,
            extra={
                "iterations": iterations,
                "calls": usage.calls,
                "by_role": {k: v.usage.total for k, v in ledger.by_role.items()}
                if ledger
                else {},
                "by_model": {k: round(v.cost, 6) for k, v in ledger.by_model.items()}
                if ledger
                else {},
            },
        )

    async def aclose(self) -> None:
        await self._recorder.aclose()


# Metriques du contexte courant. Meme mecanique que le registre de
# consommation : les providers et les tools emettent sans qu'un objet Metrics
# traverse toutes les signatures.
current_metrics: ContextVar[Metrics | None] = ContextVar("loom_metrics", default=None)


class metrics_scope:
    """Installe les metriques pour la duree d'un run."""

    __slots__ = ("_token", "metrics")

    def __init__(self, metrics: Metrics) -> None:
        self.metrics = metrics
        self._token = None

    def __enter__(self) -> Metrics:
        self._token = current_metrics.set(self.metrics)
        return self.metrics

    def __exit__(self, *exc) -> None:
        if self._token is not None:
            current_metrics.reset(self._token)


async def emit_llm(model: str, **kwargs) -> None:
    """Emet un evenement d'appel LLM si des metriques sont installees.

    No-op hors d'un run : un provider utilise seul (script, test) fonctionne
    sans configuration.
    """
    metrics = current_metrics.get()
    if metrics is not None:
        await metrics.llm(model, **kwargs)


def build_metrics(cfg: MetricsConfig | None) -> Metrics:
    """Construit la facade depuis le bloc `metrics` de settings.json."""
    if cfg is None or not cfg.enabled:
        return Metrics(NullRecorder())
    return Metrics(JsonlRecorder(cfg.file, buffer_size=cfg.buffer_size))

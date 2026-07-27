# loom_ia/utils/log.py
"""Configuration de loguru pour le package `agent`.

Sans appel à setup_logging, loguru loggue sur stderr en INFO. Pour
customiser (fichier, JSON pour Cloud Logging, niveau), appeler
setup_logging() UNE fois au démarrage. Idempotent ; reset_logging() pour
forcer une reconfiguration (tests).

Tracer une exécution d'agent :
    with logger.contextualize(session_id="run-42"):
        await agent.run(...)
"""

from __future__ import annotations

import logging as stdlib_logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger

if TYPE_CHECKING:
    from loguru import Record

_CONSOLE_FORMAT = (
    "<green>{time:HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<magenta>{extra[session_id]: <25}</magenta> | "
    "<cyan>{extra[source]: <40}</cyan> | "
    "{message}"
)

_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
    "{level: <8} | "
    "{extra[session_id]: <25} | "
    "{extra[source]: <40} | "
    "{message}"
)

LogLevel = Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"]

_DEFAULT_NOISY_LOGGERS: dict[str, str] = {
    "httpx": "WARNING",
    "httpcore": "WARNING",
    "anthropic": "INFO",
    "openai": "WARNING",
    "mcp": "WARNING",
    "urllib3": "WARNING",
    "asyncio": "WARNING",
}

_configured = False
_touched_stdlib_loggers: set[str] = set()


class _InterceptHandler(stdlib_logging.Handler):
    """Forward chaque record stdlib (SDK Anthropic, httpx...) vers loguru."""

    def emit(self, record: stdlib_logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = stdlib_logging.currentframe(), 2
        while frame and frame.f_code.co_filename == stdlib_logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def _patcher(record: Record) -> None:
    record["extra"][
        "source"
    ] = f"{record['name']}:{record['function']}:{record['line']}"
    record["extra"].setdefault("session_id", "-")


def setup_logging(
    level: LogLevel = "INFO",
    *,
    file: Path | str | None = None,
    rotation: str = "10 MB",
    retention: str = "1 week",
    json: bool = False,
    enqueue: bool = True,
    keep_console: bool = True,
    intercept_stdlib: bool = True,
    noisy_loggers: dict[str, str] | None = None,
) -> None:
    """Configure loguru pour le package. Idempotent (no-op si déjà configuré)."""
    global _configured
    if _configured:
        return

    if noisy_loggers is None:
        noisy_loggers = _DEFAULT_NOISY_LOGGERS

    logger.remove()
    logger.configure(patcher=_patcher)

    if keep_console:
        if json:
            logger.add(sys.stderr, level=level, serialize=True, enqueue=enqueue)
        else:
            logger.add(
                sys.stderr,
                level=level,
                format=_CONSOLE_FORMAT,
                colorize=True,
                backtrace=True,
                diagnose=True,
                enqueue=enqueue,
            )

    if file is not None:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(path),
            level=level,
            format=_FILE_FORMAT,
            rotation=rotation,
            retention=retention,
            #compression="zip",
            serialize=json,
            enqueue=enqueue,
            encoding="utf-8",
            backtrace=True,
            diagnose=False,  # jamais de valeurs de variables dans le fichier (secrets)
        )

    if intercept_stdlib:
        stdlib_logging.basicConfig(
            handlers=[_InterceptHandler()],
            level=stdlib_logging.DEBUG,
            force=True,
        )

    level_map = stdlib_logging.getLevelNamesMapping()
    for name, lvl in noisy_loggers.items():
        level_int = level_map.get(lvl.upper(), stdlib_logging.INFO)
        stdlib_logging.getLogger(name).setLevel(level_int)
        _touched_stdlib_loggers.add(name)

    _configured = True
    logger.debug(
        "Logging configuré (level={}, file={}, intercept_stdlib={})",
        level,
        file,
        intercept_stdlib,
    )


def reset_logging() -> None:
    """Réinitialise le flag d'idempotence, supprime les sinks, reset les
    niveaux stdlib touchés. Utile en tests."""
    global _configured
    _configured = False
    logger.remove()
    for name in list(_touched_stdlib_loggers):
        stdlib_logging.getLogger(name).setLevel(stdlib_logging.NOTSET)
    _touched_stdlib_loggers.clear()

"""Serveur MCP minimal exposant l'heure courante.

Lancement autonome (transport stdio) :
    python -m loom_ia.mcp_servers.time_server

A referencer dans settings.json :
    { "name": "time", "transport": "stdio",
      "command": "python", "args": ["-m", "loom_ia.mcp_servers.time_server"] }
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("time", log_level="WARNING")


@mcp.tool()
def get_current_time(timezone: str = "UTC") -> str:
    """Renvoie la date et l'heure actuelles pour un fuseau IANA.

    Args:
        timezone: fuseau au format IANA (ex: 'Europe/Paris', 'UTC',
                  'America/New_York'). Defaut: 'UTC'.
    """
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        return f"Fuseau horaire inconnu : {timezone!r}"
    now = datetime.now(tz)
    return now.strftime("%Y-%m-%d %H:%M:%S %Z (%z)")


if __name__ == "__main__":
    mcp.run()  # transport stdio par defaut

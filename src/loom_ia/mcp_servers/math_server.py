"""Serveur MCP minimal exposant des operations arithmetiques.

Lancement autonome (transport stdio) :
    python -m loom_ia.mcp_servers.math_server

A referencer dans settings.json :
    { "name": "math", "transport": "stdio",
      "command": "python", "args": ["-m", "loom_ia.mcp_servers.math_server"] }
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("math", log_level="WARNING")


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiplie deux nombres et renvoie le produit.

    Args:
        a: premier facteur.
        b: second facteur.
    """
    return a * b


if __name__ == "__main__":
    mcp.run()  # transport stdio par defaut

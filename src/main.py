"""Point d'entrée d'exemple : une demande à l'agent, deux modèles sollicités.

L'orchestrateur (MiniMax-M3, format Anthropic) délègue la reformulation au rôle
`reformulate`, porté par GPT-OSS-120B (format OpenAI, via Together AI), puis
compose la réponse finale. Un seul run met donc en jeu deux modèles, deux
fournisseurs et deux formats d'API — le plus court chemin pour vérifier que la
couche provider et le routage par rôle font leur travail.

    uv run python -m src.main

Le dossier de configuration (settings.json, .env) est lu depuis LOOM_PROJECT,
sinon le répertoire courant : le dépôt est exécutable après un simple clone,
sans éditer ce fichier.

Le run sort en code 1 si un seul modèle a répondu : le harness aurait alors
« marché » sans rien démontrer, ce qu'un simple print ne laisserait pas voir.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from loom_ia import Agent
from loom_ia.utils.settings import Settings

PROJECT = Path(os.environ.get("LOOM_PROJECT", ".")).resolve()

PROMPT = "Reformule ce mot d'accueil pour qu'il soit plus chaleureux : « Bonjour, votre commande est prête. »"

# Nombre de modèles distincts attendus dans le registre du run : l'orchestrateur
# et le rôle délégué. Un seul signifie que l'orchestrateur a répondu lui-même.
MODELES_ATTENDUS = 2


def _vider_log(project: Path) -> None:
    """Vide le log AVANT que l'Agent ne l'ouvre (loguru garde ensuite un handle dessus)."""
    log_file = Settings(path=project).logging.file
    if log_file is None:
        return
    path = Path(log_file)
    if path.exists():
        path.write_text("", encoding="utf-8")


async def demande() -> int:
    """Une demande, puis vérification de la ventilation par modèle."""
    # Pas de session_id : ni historique chargé, ni tour persisté. Le run est
    # donc reproductible à l'identique, ce qu'une mémoire qui grossit d'une
    # exécution à l'autre interdirait.
    async with Agent(PROJECT) as agent:
        reponse = await agent.run(PROMPT)

    print(f"\n{reponse}\n")

    # last_usage survit à la fermeture de l'agent : c'est le registre du
    # dernier run, ventilé par modèle ET par rôle.
    ledger = agent.last_usage
    if ledger is None:
        print("ÉCHEC : aucun registre de consommation pour ce run.", file=sys.stderr)
        return 1

    print(ledger.report())
    modeles = sorted(ledger.by_model)
    print(f"\nModèles sollicités : {', '.join(modeles) or '—'}")

    if len(modeles) < MODELES_ATTENDUS:
        print(
            f"ÉCHEC : {len(modeles)} modèle(s) sollicité(s), {MODELES_ATTENDUS} attendus — pas de délégation.",
            file=sys.stderr,
        )
        return 1

    print("OK : la demande a traversé deux modèles.")
    return 0


def main() -> None:
    _vider_log(PROJECT)
    raise SystemExit(asyncio.run(demande()))


if __name__ == "__main__":
    main()

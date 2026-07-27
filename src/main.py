"""Vitrine de loom-ia : une série de scénarios courts, chacun mettant en
lumière UNE capacité du harness.

    uv run python -m src.main          # menu
    uv run python -m src.main 3        # un scénario précis
    uv run python -m src.main all      # toute la série

Chaque scénario est autonome et commenté : c'est le point d'entrée conseillé
pour découvrir ce que fait l'agent, et pourquoi c'est intéressant.

Les scénarios sans image tournent sans aucun fichier externe. Ceux qui en
demandent une lisent la variable d'environnement correspondante et s'annoncent
« ignoré » si elle est absente — le programme reste exécutable après un simple
`git clone`.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from loom_ia import Agent
from loom_ia.llm.base import Image
from loom_ia.utils.settings import Settings

# Dossier contenant settings.json et .env. Variable d'environnement
# LOOM_PROJECT, sinon le repertoire courant : le depot est clonable et
# exécutable sans editer ce fichier.
PROJECT = Path(os.environ.get("LOOM_PROJECT", ".")).resolve()


# --------------------------------------------------------------------------- #
# Presentation
# --------------------------------------------------------------------------- #
def titre(numero: int, fn: Scenario) -> None:
    print(f"\n{'─' * 72}\n  {numero}. {fn.titre}\n     ↳ {fn.montre}\n{'─' * 72}")


def _image_ou_none(env: str) -> Image | None:
    """Charge une image depuis une variable d'environnement, ou None."""
    chemin = os.environ.get(env)
    if not chemin or not Path(chemin).exists():
        return None
    return Image.from_path(chemin)


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
# Un scénario est une coroutine (Agent) -> None, décorée de son libellé lisible
# et de ce qu'elle met en lumière. Ces deux textes servent à la fois au titre
# affiché pendant l'exécution ET au menu — une seule source, jamais deux.
class Scenario(Protocol):
    titre: str
    montre: str

    def __call__(self, agent: Agent) -> Awaitable[None]: ...


def scenario(libelle: str, montre: str) -> Callable[[Any], Any]:
    """Décore un scénario de son libellé lisible et de ce qu'il met en avant.

    Ces deux textes vivent SUR la fonction : le titre affiché à l'exécution et
    la ligne du menu les lisent au même endroit, jamais recopiés.
    """

    def pose(fn: Any) -> Any:
        fn.titre = libelle
        fn.montre = montre
        return fn

    return pose


@scenario(
    "Plusieurs outils, un seul tour",
    "l'orchestrateur appelle deux outils EN PARALLÈLE, puis compose",
)
async def s1_outils_paralleles(agent: Agent) -> None:
    titre(1, s1_outils_paralleles)
    print(
        await agent.run(
            "Reformule ce mot d'accueil pour qu'il soit plus chaleureux : "
            "« Bonjour, votre commande est prête. » — et dis-moi combien font 47 x 89.",
            session_id="demo-paralleles",
        )
    )


@scenario(
    "Un spécialiste a le dernier mot",
    "le rôle terminal renvoie sa sortie VERBATIM, sans que l'orchestrateur la réécrive",
)
async def s2_role_terminal(agent: Agent) -> None:
    titre(2, s2_role_terminal)
    print(
        await agent.run(
            "Convertis en JSON structuré : Jean Martin, plombier à Lyon, "
            "disponible lundi et mercredi, tarif horaire 45 euros.",
            session_id="demo-terminal",
        )
    )


@scenario(
    "Le bon modèle pour chaque tâche",
    "un modèle rapide/économique classe, pendant qu'un autre orchestre",
)
async def s3_delegation_multi_modeles(agent: Agent) -> None:
    titre(3, s3_delegation_multi_modeles)
    print(
        await agent.run(
            "Classe ce document : « Facture n°2024-118 — Montant : 1 260 € TTC — Échéance : 30 jours. »",
            session_id="demo-classif",
        )
    )


@scenario(
    "Une sortie vérifiée avant de partir",
    "l'e-mail est rédigé, contrôlé par un contrat PUIS par un juge, avant d'être rendu",
)
async def s4_relance_validee(agent: Agent) -> None:
    titre(4, s4_relance_validee)
    print(
        await agent.run(
            "Relance Mme Dupont pour son devis : rénovation salle de bain, "
            "3 200 € TTC, validité 30 jours. Sans réponse depuis 10 jours.",
            session_id="demo-relance",
        )
    )


@scenario(
    "Un garde-fou qui refuse d'inventer",
    "sans image, le rôle vision est masqué : l'agent le dit, il ne fabrique rien",
)
async def s5_garde_fou(agent: Agent) -> None:
    titre(5, s5_garde_fou)
    print(
        await agent.run(
            "Fais l'état des lieux de la cuisine.",
            session_id="demo-sans-image",
        )
    )


@scenario(
    "Une conversation qui a de la mémoire",
    "le second tour s'appuie sur le premier, via l'historique persistant de session",
)
async def s6_memoire(agent: Agent) -> None:
    titre(6, s6_memoire)
    session = "demo-memoire"
    print(
        "① ",
        await agent.run(
            "Je prépare un devis pour un client nommé Bernard, pour une terrasse en bois.",
            session_id=session,
        ),
    )
    print(
        "② ",
        await agent.run(
            "Rappelle-moi le nom du client et la nature des travaux.",
            session_id=session,
        ),
    )


@scenario(
    "Extraction depuis une photo",
    "l'image est déléguée « en aveugle » au rôle vision, jamais vue par l'orchestrateur",
)
async def s7_vision(agent: Agent) -> None:
    titre(7, s7_vision)
    img = _image_ou_none("LOOM_IMAGE_EDL")
    if img is None:
        print("     (ignoré : définissez LOOM_IMAGE_EDL vers une photo de pièce)")
        return
    print(
        await agent.run(
            "Constate l'état de cette pièce pour un état des lieux locatif.",
            images=[img],
            session_id="demo-vision",
        )
    )


SCENARIOS: list[Scenario] = [
    s1_outils_paralleles,
    s2_role_terminal,
    s3_delegation_multi_modeles,
    s4_relance_validee,
    s5_garde_fou,
    s6_memoire,
    s7_vision,
]


# --------------------------------------------------------------------------- #
# Pilotage
# --------------------------------------------------------------------------- #
def _vider_log(project: Path) -> None:
    """Vide le log AVANT que l'Agent ne l'ouvre (loguru garde ensuite un
    handle dessus)."""
    log_file = Settings(path=project).logging.file
    if log_file is None:
        return
    path = Path(log_file)
    if path.exists():
        path.write_text("", encoding="utf-8")


def _menu() -> None:
    print("loom-ia — vitrine\n")
    print("  uv run python -m src.main <n>     un scénario")
    print("  uv run python -m src.main all     toute la série\n")
    for i, fn in enumerate(SCENARIOS, 1):
        print(f"  {i}. {fn.titre}")
    print()


async def _run(indices: list[int]) -> None:
    async with Agent(PROJECT) as agent:
        for i in indices:
            try:
                await SCENARIOS[i](agent)
            except Exception as exc:
                print(f"     (scénario {i + 1} interrompu : {type(exc).__name__}: {exc})")


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else ""

    if arg == "all":
        indices = list(range(len(SCENARIOS)))
    elif arg.isdigit() and 1 <= int(arg) <= len(SCENARIOS):
        indices = [int(arg) - 1]
    else:
        _menu()
        return

    _vider_log(PROJECT)
    asyncio.run(_run(indices))


if __name__ == "__main__":
    main()

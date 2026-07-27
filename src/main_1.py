import asyncio
from pathlib import Path

from loom_ia import Agent
from loom_ia.llm.base import Image
from loom_ia.utils.settings import Settings


def _vider_log(project: str | Path) -> None:
    """Vide le fichier de log AVANT que l'Agent ne l'ouvre (loguru garde
    ensuite un handle dessus)."""
    log_file = Settings(path=project).logging.file
    if log_file is None:
        return
    path = Path(log_file)
    if path.exists():
        path.write_text("", encoding="utf-8")


# Dossier contenant settings.json et .env : variable d'env LOOM_PROJECT,
# sinon le répertoire courant. (Plus de chemin absolu en dur.)
PROJECT = Path("/home/denis/dev/loom_ia")


async def main() -> None:
    async with Agent(PROJECT) as agent:
        img1 = Image.from_path("/home/denis/dev/files/meuble_TV_18072026.jpg")
        img2 = Image.from_path("/home/denis/dev/files/image_001.jpg")
        print(
            await agent.run(
                "Constate l'état des lieux de cette pièce pour un état des lieux complet. Puis dis-moi combien font 128*128",
                # "Je voudrais les données importantes de ce ticket et tu me convertis la sortie en un json structuré",  # noqa: E501
                images=[img2],
                session_id="edl-cuisine",
            )
        )

    """
    "Constate l'état de cette pièce pour un état des lieux.",
    images=[img],
    session_id="edl-cuisine",
    """

    # Variante vision (délégation au rôle describe_image) :
    #
    # from loom_ia import Image
    # async with Agent(PROJECT) as agent:
    #     img = Image.from_path(os.environ["LOOM_IMAGE"])
    #     print(
    #         await agent.run(
    #             "Je voudrais les données importantes de ce ticket",
    #             images=[img],
    #             session_id="ticket",
    #         )
    #     )


if __name__ == "__main__":
    _vider_log(PROJECT)
    asyncio.run(main())

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from loom_ia.tools.base import Tool, ToolContext


class FunctionTool(Tool):
    """Tool de TRAITEMENT : execute du code Python.

    Recherche web, requete base de donnees, calcul, appel d'API... Rien a
    voir avec un LLM. Le resultat de la fonction est renvoye tel quel.
    La fonction peut etre synchrone ou asynchrone ; une fonction SYNCHRONE
    est deportee dans un thread (asyncio.to_thread) : executee inline, elle
    bloquerait toute la boucle asyncio — y compris les autres tools du meme
    tour, censes s'executer en parallele.
    """

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict,
        fn: Callable[..., Awaitable[Any] | Any],
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self._fn = fn

    async def run(self, ctx: ToolContext, **params: Any) -> str:
        # ctx n'est pas utilise ici : un tool de traitement ne route vers
        # aucun LLM. Il est present pour respecter l'interface commune.
        if inspect.iscoroutinefunction(self._fn):
            result = await self._fn(**params)
        else:
            result = await asyncio.to_thread(self._fn, **params)
            if inspect.isawaitable(result):
                # Cas rare : fonction sync qui RENVOIE un awaitable.
                result = await result
        return str(result)

from __future__ import annotations

import json
from typing import Any

from loom_ia.observability.metrics import current_metrics
from loom_ia.tools.base import Tool, ToolContext
from loom_ia.usage import role_scope
from loom_ia.validation.base import OutputContract
from loom_ia.validation.judge import LLMJudge

# Cles d'entree courantes a transformer directement en message utilisateur.
_TEXT_KEYS = ("input", "text", "query", "content", "prompt")


class LLMTool(Tool):
    """Tool SPECIALISE LLM : delegue a un LLM specifique.

    Classification, description d'image, traduction, synthese... Le tool
    route la demande vers le LLM `llm` via ctx.provider_by_id(llm), avec son
    propre system prompt. Le LLM principal l'appelle exactement comme un tool
    de traitement : il ne sait pas qu'un autre LLM est derriere.
    """

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict,
        llm: str,
        system: str = "",
        vision: bool = False,
        terminal: bool = False,
        max_tokens: int | None = None,
        params: dict | None = None,
        contract: OutputContract | None = None,
        judge: LLMJudge | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.llm = llm
        self.system = system
        self.vision = vision  # si vrai, joint les images du tour courant
        self.terminal = terminal  # si vrai, sa sortie est la reponse finale
        # Surcharges d'appel du role (bloc `llm_config`). None => valeurs du
        # LLM. C'est ce qui permet a deux roles de partager un modele avec des
        # reglages differents (extraction a temperature 0 vs prose a 0.7).
        self.max_tokens = max_tokens
        self.params = params
        # Contrat de sortie et juge semantique. None => role non contraint :
        # run() emprunte exactement le chemin d'avant, sans surcout.
        self.contract = contract
        self.judge = judge

    def _to_message(self, params: dict[str, Any]) -> str:
        """Transforme les arguments du tool en contenu de message utilisateur."""
        for key in _TEXT_KEYS:
            if key in params:
                return str(params[key])
        # Sinon, on serialise tout le dict d'arguments.
        return json.dumps(params, ensure_ascii=False)

    async def run(self, ctx: ToolContext, **params: Any) -> str:
        provider = ctx.provider_by_id(self.llm)
        text = self._to_message(params)

        # Role vision appele SANS image dans le tour courant : erreur explicite
        # plutot que d'envoyer du texte seul au modele (qui "decrirait" une
        # image absente avec aplomb). Cas typique : tour 2 d'une session dont
        # le tour 1 contenait une image — les images ne sont PAS conservees
        # dans l'historique, il faut les rejoindre a l'appel run().
        if self.vision and not ctx.images:
            raise ValueError(
                f"Rôle vision {self.name!r} appelé sans image dans ce tour. "
                "Les images ne sont pas conservées dans l'historique de "
                "session : les joindre à nouveau via run(images=[...])."
            )

        # Role vision : on joint les images envoyees a l'agent, au format
        # du LLM cible. Sinon, message texte simple.
        content: str | list[dict]
        if self.vision:
            content = [{"type": "text", "text": text}]
            content += [provider.image_block(img) for img in ctx.images]
        else:
            content = text

        # Etiquette la consommation de cet appel avec le nom du role. Un
        # provider est PARTAGE par plusieurs roles : sans cette etiquette,
        # tous leurs appels tombent dans le meme seau et la ventilation par
        # role est plate — donc inutile pour arbitrer quel role merite quel
        # modele.
        metrics = current_metrics.get()
        with role_scope(self.name):

            async def produce(extra: list[dict]) -> str:
                """Un essai.

                `extra` porte les messages de reparation : on rejoue en
                CONVERSATION, le modele voit sa propre sortie fautive et le
                diagnostic. Repartir de zero avec un simple "recommence"
                reproduit la meme erreur.
                """
                response = await provider.generate(
                    system=self.system,
                    messages=[{"role": "user", "content": content}, *extra],
                    max_tokens=self.max_tokens,
                    params=self.params,
                )
                return response.text

            async def validated(extra: list[dict]) -> str:
                """Un essai COMPLET : production puis contrat.

                C'est ce qui est rejoué après un refus du juge. Passer par
                `produce` seul laisserait une correction sémantique casser le
                schéma — on aurait échangé un défaut contre un autre.
                """
                if self.contract is None:
                    return await produce(extra)
                return await self.contract.enforce(produce, role=self.name, ctx=ctx, metrics=metrics, seed=extra)

            output = await validated([])

            if self.judge is not None and self.judge.should_run():
                output = await self.judge.enforce(
                    validated,
                    output,
                    ctx=ctx,
                    role=self.name,
                    demande=text,
                    metrics=metrics,
                )
        return output

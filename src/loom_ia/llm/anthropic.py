from __future__ import annotations

import anthropic

from loom_ia.llm.base import Image, LLMProvider, LLMResponse, ToolCall, ToolResult
from loom_ia.usage import Usage


class AnthropicProvider(LLMProvider):
    """Provider pour l'API compatible Anthropic (Claude, MiniMax M3, ...).

    Le modele (ex: MiniMax-M3) et l'endpoint (base_url) proviennent du LLMConfig.
    """

    provider = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        max_tokens: int = 1024,
        max_retries: int = 3,
        timeout: float = 60.0,
        params: dict | None = None,
        system: str = "",
    ) -> None:
        # max_tokens / params vivent sur l'ABC : ce sont les valeurs par
        # DEFAUT de ce LLM, surchargeables par role a l'appel. base_url et
        # timeout y montent aussi : ils font partie du contrat commun de
        # construction (voir LLMProvider.__init__), et un seul endroit doit
        # en porter la valeur de reference.
        super().__init__(
            model=model,
            base_url=base_url,
            max_retries=max_retries,
            system=system,
            max_tokens=max_tokens,
            timeout=timeout,
            params=params,
        )
        # api_key n'est passee qu'au client, jamais stockee sur l'instance.
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, base_url=self.base_url, timeout=self.timeout
        )

    async def _call(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
        *,
        max_tokens: int | None = None,
        params: dict | None = None,
    ) -> LLMResponse:
        # Valeurs effectives : deja fusionnees par generate() (surcharges de
        # role > valeurs du LLM). Le repli sur self ne sert qu'a un appel
        # direct de _call, hors generate().
        max_tokens, params = self._merge_call_settings(max_tokens, params)
        # On part des params configures (thinking, temperature...) puis on
        # ecrase avec les champs structurels : ceux-ci gagnent toujours.
        kwargs: dict = {
            **params,
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system:  # certains endpoints refusent un system vide
            # Cache de prompt explicite (bloc C). Le prefixe STABLE d'un appel
            # — prompt systeme puis declarations d'outils — est rejoue
            # integralement a chaque tour de boucle et a chaque tour de
            # session. Sur un role comme `etat_des_lieux`, dont le schema
            # pese ~1 200 tokens, c'est le poste le plus rentable a mettre en
            # cache : lecture facturee 0,10 $/Mtok au lieu de 1,00 chez
            # Anthropic.
            #
            # Opt-in par LLM (`cache_system`), et non par defaut : la forme en
            # LISTE de blocs n'est pas acceptee par tous les endpoints
            # compatibles, et une ecriture de cache est facturee 1,25x — donc
            # perdante sur un prefixe court ou une session d'un seul tour.
            if self.cache_system:
                kwargs["system"] = [
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                kwargs["system"] = system
        # Le spec neutre (name/description/input_schema) EST le format Anthropic.
        if tools:
            if self.cache_system:
                # Le marqueur se pose sur le DERNIER outil : il cache tout ce
                # qui precede dans le prefixe, systeme compris. Un marqueur
                # par outil gaspillerait les points de rupture disponibles.
                tools = [
                    *tools[:-1],
                    {**tools[-1], "cache_control": {"type": "ephemeral"}},
                ]
            kwargs["tools"] = tools
            if tool_choice:  # "auto" | "any" | "none"
                kwargs["tool_choice"] = {"type": tool_choice}

        resp = await self._client.messages.create(**kwargs)

        text = "".join(
            block.text
            for block in resp.content
            if getattr(block, "type", None) == "text"
        )
        tool_calls = [
            ToolCall(id=block.id, name=block.name, arguments=block.input or {})
            for block in resp.content
            if getattr(block, "type", None) == "tool_use"
        ]
        # "max_tokens" est préservé (et non écrasé en "end") : une réponse
        # tronquée doit être signalée, pas rendue silencieusement incomplète.
        if resp.stop_reason == "tool_use":
            stop = "tool_use"
        elif resp.stop_reason == "max_tokens":
            stop = "max_tokens"
        else:
            stop = "end"

        return LLMResponse(
            text=text,
            # Extraction TOLERANTE : les endpoints compatibles (MiniMax,
            # proxys) n'implementent pas toujours le champ `usage`. Un acces
            # direct y jetait une reponse correcte — deja payee — sur un
            # AttributeError.
            usage=Usage.from_anthropic(resp),
            model=resp.model,
            tool_calls=tool_calls,
            stop_reason=stop,
            raw=resp.content,  # à ré-injecter : {"role": "assistant", "content": raw}
        )

    def _retryable_errors(self) -> tuple[type[Exception], ...]:
        return (
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
            anthropic.RateLimitError,
            anthropic.InternalServerError,
        )

    def build_tool_turn(
        self, response: LLMResponse, results: list[ToolResult]
    ) -> list[dict]:
        # Anthropic : 1 message assistant (avec les tool_use) puis 1 message
        # user regroupant TOUS les tool_result.
        return [
            {"role": "assistant", "content": response.raw},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in results
                ],
            },
        ]

    async def aclose(self) -> None:
        """Ferme le client HTTP sous-jacent (a appeler en fin de vie)."""
        await self._client.close()

    def image_block(self, image: Image) -> dict:
        # Format Anthropic : bloc "image" avec source base64.
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image.media_type,
                "data": image.data,
            },
        }

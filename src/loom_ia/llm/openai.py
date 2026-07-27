from __future__ import annotations

import json

import openai

from loom_ia.llm.base import Image, LLMProvider, LLMResponse, ToolCall, ToolResult
from loom_ia.usage import Usage


class OpenAIProvider(LLMProvider):
    """Provider pour l'API OpenAI (Chat Completions) et compatibles.

    Le modele (ex: gpt-4.1) et l'endpoint (base_url) proviennent du LLMConfig.
    Fonctionne aussi avec tout endpoint compatible OpenAI en changeant `url`.
    """

    provider = "openai"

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
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=self.base_url, timeout=self.timeout
        )

    @staticmethod
    def _to_openai_tools(tools: list[dict]) -> list[dict]:
        """Convertit le spec neutre vers le format function-calling d'OpenAI."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t["input_schema"],
                },
            }
            for t in tools
        ]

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

        # OpenAI n'a pas de parametre "system" separe : il se met en tete des
        # messages avec le role "system".
        if system:
            messages = [{"role": "system", "content": system}, *messages]

        # Params configures d'abord, puis champs structurels qui gagnent toujours.
        kwargs: dict = {
            **params,
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = self._to_openai_tools(tools)
            if tool_choice:  # cote OpenAI, "any" s'appelle "required"
                kwargs["tool_choice"] = (
                    "required" if tool_choice == "any" else tool_choice
                )

        resp = await self._client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        text = choice.message.content or ""

        tool_calls = []
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

        # "length" (troncature par max_tokens) est préservé sous le nom
        # normalisé "max_tokens" — même sémantique que côté Anthropic.
        if choice.finish_reason == "tool_calls":
            stop = "tool_use"
        elif choice.finish_reason == "length":
            stop = "max_tokens"
        else:
            stop = "end"

        return LLMResponse(
            text=text,
            # from_openai NORMALISE : `prompt_tokens` inclut les tokens lus
            # en cache alors que l'`input_tokens` d'Anthropic les exclut. On
            # les soustrait ici, sinon les totaux des deux fournisseurs ne
            # sont pas additionnables. Tolerant a un `usage` absent.
            usage=Usage.from_openai(resp),
            model=resp.model,
            tool_calls=tool_calls,
            stop_reason=stop,
            raw=choice.message,  # à ré-injecter tel quel dans l'historique
        )

    def _retryable_errors(self) -> tuple[type[Exception], ...]:
        # Transitoire = reseau, timeout, 429, 5xx. Le reste (400/401/403/404)
        # est une erreur de requete : inutile de reessayer.
        return (
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
            openai.InternalServerError,
        )

    def build_tool_turn(
        self, response: LLMResponse, results: list[ToolResult]
    ) -> list[dict]:
        # OpenAI : le message assistant (avec tool_calls) tel quel, puis UN
        # message role="tool" PAR resultat.
        return [
            response.raw,
            *[
                {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                for r in results
            ],
        ]

    async def aclose(self) -> None:
        """Ferme le client HTTP sous-jacent (a appeler en fin de vie)."""
        await self._client.close()

    def image_block(self, image: Image) -> dict:
        # Format OpenAI : "image_url" avec une data URL base64.
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{image.media_type};base64,{image.data}"},
        }

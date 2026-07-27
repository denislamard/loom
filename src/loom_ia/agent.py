import asyncio
import time
from contextvars import ContextVar
from pathlib import Path

from loguru import logger

from loom_ia.llm.base import Image, LLMProvider, LLMResponse, ToolCall, ToolResult
from loom_ia.memory.base import build_memory_store, sanitize_for_storage
from loom_ia.memory.compaction import compact_session, needs_compaction
from loom_ia.observability.metrics import build_metrics, metrics_scope
from loom_ia.tools.base import Tool
from loom_ia.tools.llm_tool import LLMTool
from loom_ia.tools.mcp_client import MCPClient
from loom_ia.usage import (
    Entry,
    UsageLedger,
    build_budget,
    build_usage_store,
    current_ledger,
    role_scope,
    run_scope,
)
from loom_ia.utils.log import setup_logging
from loom_ia.utils.settings import MAIN_ROLE, Settings, check_config_files
from loom_ia.validation.base import build_contract
from loom_ia.validation.judge import build_judge

# Taille max (en caractères) d'un résultat d'outil renvoyé au LLM. Au-delà, le
# résultat est tronqué avec un marqueur : un outil qui renvoie 2 Mo partirait
# sinon intégralement dans le contexte du tour suivant ET dans la mémoire.
MAX_TOOL_OUTPUT = 50_000


class Agent:
    def __init__(
        self,
        path: str | Path | None = None,
        tools: list[Tool] | None = None,
    ) -> None:
        check_config_files(path)

        self._settings = Settings(path=path)

        setup_logging(
            level=self._settings.logging.level,
            file=self._settings.logging.file,
            keep_console=self._settings.logging.console,
            json=self._settings.logging.json_logs,
        )

        # Un provider par LLM, indexe par id.
        self._providers: dict[str, LLMProvider] = {cfg.id: LLMProvider.from_config(cfg) for cfg in self._settings.llm}
        # Active le log des échanges LLM (input/output JSON) selon la config.
        for provider in self._providers.values():
            provider.log_response = self._settings.logging.log_response

        n = len(self._providers)
        logger.info(
            "{} llm{} found ({})",
            n,
            "s" if n > 1 else "",
            ", ".join(self._providers),
        )
        if n == 0:
            raise ValueError("Aucun LLM configuré dans settings.json")

        # Tools internes : ceux fournis a la main + les roles-outils de la
        # config (tous sauf "main"), auto-construits en LLMTool.
        self._extra_tools: list[Tool] = list(tools or [])
        self._extra_tools.extend(
            LLMTool(
                name=role.name,
                description=role.description,
                input_schema=role.input_schema,
                llm=role.llm,
                system=role.system,
                vision=role.vision,
                terminal=role.terminal,
                max_tokens=role.override_max_tokens,
                params=role.override_params,
                # Contrat de sortie et juge (bloc A). build_* renvoie None
                # quand le role n'en declare pas : chemin d'execution
                # inchange, aucun surcout.
                contract=build_contract(role.output),
                judge=build_judge(role.judge),
            )
            for role in self._settings.tool_roles
        )
        # Client MCP (connecte dans connect()).
        self._mcp = MCPClient(self._settings.mcp)
        self._build_runtime()
        # Registre nom -> Tool, rempli a la connexion.
        self._tools: dict[str, Tool] = {}
        # Vrai apres connect() : run() refuse de tourner sans (sinon l'agent
        # partirait SANS AUCUN outil, silencieusement).
        self._connected = False
        # Images du tour courant, exposées aux tools de vision. ContextVar et
        # non attribut d'instance : deux run() CONCURRENTS sur le même Agent
        # (serveur web, gather) ne se marchent pas dessus — chaque tâche voit
        # ses propres images.
        self._images_var: ContextVar[tuple[Image, ...]] = ContextVar("loom_current_images", default=())

    # ------------------------------------------------------------------ setup
    def _build_runtime(self) -> None:
        """Construit les composants runtime à partir de `self._settings`.

        Extrait de `__init__` pour qu'il existe UN SEUL endroit où la liste
        des attributs d'instance est écrite. Un double de test qui contourne
        le constructeur (`Agent.__new__`) appelle cette méthode et suit
        automatiquement les ajouts — sans quoi chaque nouveau composant casse
        la suite avec un AttributeError sans rapport avec ce qui est testé.

        Toutes les fabriques appelées ici lisent leur configuration par
        attributs : un objet de configuration factice suffit.
        """
        # Persistance du fil de conversation (indexée par session_id).
        self._memory = build_memory_store(self._settings.memory)
        # Comptabilité des tokens : cumul par session + plafonds.
        self._usage_store = build_usage_store(self._settings.usage)
        self._budget = build_budget(self._settings.budget)
        # Flux d'événements mesurés (bloc D).
        self._metrics = build_metrics(self._settings.metrics)
        # Garde-fous d'exécution des outils (bloc B).
        self._tool_timeout = self._settings.tools.timeout
        self._validate_args = self._settings.tools.validate_arguments
        # Validateurs de schéma mémorisés par outil : compiler un JSON Schema
        # à chaque appel serait un coût récurrent pour un schéma figé.
        self._arg_validators: dict = {}
        # Registre du DERNIER run terminé, exposé à l'appelant (tokens, coût,
        # ventilation par modèle et par rôle). None avant le premier run.
        self.last_usage: UsageLedger | None = None

    async def connect(self) -> None:
        """Connecte les serveurs MCP et agrege tous les tools (MCP + internes)."""
        self._tools.clear()  # reconnexion propre si appelé une seconde fois
        await self._mcp.connect()
        for tool in [*self._mcp.tools, *self._extra_tools]:
            if tool.name in self._tools:
                logger.warning("Tool {!r} en double, ignoré", tool.name)
                continue
            self._tools[tool.name] = tool
        logger.info(
            "{} tool(s) disponibles ({})",
            len(self._tools),
            ", ".join(self._tools) or "aucun",
        )
        self._connected = True

    # -------------------------------------------------------------- providers
    @property
    def main(self) -> LLMProvider:
        """Provider orchestrateur : le LLM du rôle 'main'."""
        return self.provider_by_id(self._settings.main_llm_id)

    def provider_by_id(self, llm_id: str) -> LLMProvider:
        """Provider d'un LLM par son id (utilisé par les LLMTool)."""
        return self._providers[llm_id]

    @property
    def images(self) -> list[Image]:
        """Images du tour courant, exposées aux tools de vision (ToolContext)."""
        return list(self._images_var.get())

    # ----------------------------------------------------------------- boucle
    @property
    def _main_system(self) -> str:
        """Prompt système de l'orchestrateur (celui du rôle 'main', sinon vide)."""
        role = self._settings.get_role(MAIN_ROLE)
        return role.system if role else ""

    @property
    def _main_overrides(self) -> tuple[int | None, dict | None]:
        """Surcharges d'appel du rôle 'main' (llm_config), sinon (None, None).

        L'orchestrateur est un rôle comme un autre : il peut régler son
        max_tokens et ses params sans qu'on ait à dupliquer son entrée `llm`.
        """
        role = self._settings.get_role(MAIN_ROLE)
        if role is None:
            return (None, None)
        return (role.override_max_tokens, role.override_params)

    async def run(
        self,
        prompt: str,
        images: list[Image] | None = None,
        system: str = "",
        session_id: str | None = None,
    ) -> str:
        """Boucle agentique : l'orchestrateur enchaîne des appels d'outils
        jusqu'à répondre, dans la limite de max_iterations.

        images : images à joindre au prompt (le LLM 'main' doit gérer la vision).
        session_id : si fourni, l'historique de cette session est chargé en tête
            et les nouveaux tours y sont persistés à la fin (voir MemoryStore).
        """
        if not self._connected:
            raise RuntimeError(
                "Agent.run() appelé avant connect() : utiliser "
                "'async with Agent(...)' ou appeler 'await agent.connect()' "
                "— sinon l'agent tournerait sans aucun outil ni rôle."
            )

        provider = self.main
        max_iterations = self._settings.get_llm(provider.id).max_iterations
        # Rôles vision MASQUÉS quand le tour ne porte aucune image. Sans ce
        # filtre, l'orchestrateur appelle le rôle, récupère « appelé sans
        # image », puis doit refaire un tour pour répondre — mesuré à 2
        # itérations et ~6 s pour dire « envoyez une photo ». C'est le cas de
        # l'artisan qui oublie la pièce jointe : il arrivera en production.
        #
        # Un outil qu'on ne peut pas servir n'a rien à faire dans la liste :
        # l'exposer, c'est inviter le modèle à une erreur qu'on connaît déjà.
        tools = [t.to_spec() for t in self._tools.values() if images or not getattr(t, "vision", False)] or None
        # Prompt système : override d'appel > rôle 'main' > défaut du LLM.
        system = system or self._main_system

        # Images du tour : disponibles pour les tools de vision (ctx.images).
        images_token = self._images_var.set(tuple(images or ()))

        # Historique persisté de la session (vide si pas de session ou inconnue).
        history = await self._memory.load(session_id) if session_id else []
        # Consommation DÉJÀ cumulée par la session : un plafond de session n'a
        # de sens qu'agrégé sur toute la conversation, pas sur le run courant.
        before = await self._usage_store.load(session_id) if session_id else Entry()

        # Si un rôle vision existe, l'orchestrateur ne reçoit PAS l'image : il
        # délègue "en aveugle" au rôle dédié, ce qui évite un double traitement.
        # Sinon, l'image lui est envoyée directement (il doit gérer la vision).
        if images and self._settings.has_vision_role:
            n = len(images)
            content: str | list[dict] = (
                f"{prompt}\n\n[{n} image(s) jointe(s). Utilise l'outil de vision pour les analyser.]"
            )
        else:
            content = self._user_content(provider, prompt, images)

        messages: list[dict] = [*history, {"role": "user", "content": content}]
        logger.debug("run() via {} (session={}) : {!r}", provider.id, session_id, prompt)

        max_tokens, params = self._main_overrides

        answer: str | None = None
        # Tours de boucle REELLEMENT effectues. Distinct du nombre d'appels
        # LLM (extra.calls) : un tour qui declenche trois outils en parallele
        # reste UN tour, mais peut coûter quatre appels.
        iterations = 0
        # Registre de consommation du run. Porté par une ContextVar : les
        # providers (partagés entre rôles) et les tools le retrouvent seuls,
        # sans qu'un accumulateur traverse toutes les signatures — et deux
        # run() concurrents ne mélangent jamais leurs compteurs.
        # role_scope(MAIN_ROLE) englobe la boucle : sans lui, les appels de
        # l'ORCHESTRATEUR ne portent aucune etiquette et tombent dans le seau
        # "?" du registre. Les LLMTool posent leur propre role_scope par
        # dessus ; la ContextVar se retablit sur MAIN_ROLE a leur sortie.
        with (
            run_scope(session_id or "", before) as ledger,
            role_scope(MAIN_ROLE),
            metrics_scope(self._metrics),
        ):
            self.last_usage = ledger
            started = time.perf_counter()
            error = ""
            try:
                # Compaction DANS le run_scope : l'appel de résumé consomme
                # des tokens, il doit être compté et attribué au rôle
                # 'compaction'. C'est aussi ce qui permet de vérifier que
                # l'opération est rentable.
                if session_id and needs_compaction(history, self._settings.memory.compact_over_tokens):
                    history = await self._compact(session_id, history)
                    messages = [*history, {"role": "user", "content": content}]
                answer, iterations = await self._loop(
                    provider,
                    system,
                    messages,
                    tools,
                    max_iterations,
                    max_tokens=max_tokens,
                    params=params,
                )
                return answer
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                await self._metrics.run(
                    latency_ms=(time.perf_counter() - started) * 1000,
                    iterations=iterations,
                    ok=bool(answer),
                    error=error,
                )
                await self._finish_run(ledger, session_id, history, messages, answer)
                self._images_var.reset(images_token)

    async def _compact(self, session_id: str, history: list[dict]) -> list[dict]:
        """Compacte l'historique de la session et le réécrit (bloc C).

        Le LLM de compaction est configurable (`memory.compact_llm`) : un
        petit modèle suffit à résumer et divise le coût de l'opération, alors
        que l'orchestrateur est souvent le modèle le plus cher du montage.
        """
        cfg = self._settings.memory
        provider = self.provider_by_id(cfg.compact_llm) if cfg.compact_llm else self.main
        return await compact_session(
            self._memory,
            session_id,
            history,
            provider=provider,
            keep_last=cfg.compact_keep_last,
            max_tokens=cfg.compact_max_tokens,
        )

    async def _finish_run(
        self,
        ledger: UsageLedger,
        session_id: str | None,
        history: list[dict],
        messages: list[dict],
        answer: str | None,
    ) -> None:
        """Clôture d'un run : rapport, compteurs, persistance de l'historique.

        Appelée depuis le `finally` de run() : même si la boucle lève (erreur
        API non-transitoire, bug...), ni le delta de conversation ni la
        consommation déjà payée ne sont perdus.
        """
        if self._settings.usage.report and ledger.total.calls:
            logger.info("\n{}", ledger.report())

        # Compteurs AVANT l'historique : si le process meurt entre les deux,
        # on a payé et on l'a noté. L'ordre inverse perdrait la trace d'une
        # consommation réelle — et relâcherait silencieusement le plafond.
        if session_id and ledger.total.calls:
            await self._usage_store.add(session_id, ledger.total, ledger.cost)

        # build_tool_turn ajoute assistant + résultats d'un seul bloc, donc les
        # tours partiels persistés restent structurellement valides.
        #
        # L'historique stocké est NEUTRE : sanitize_for_storage aplatit les
        # tours d'outils en trace textuelle (collapse_tool_turns), donc une
        # simple alternance user/assistant de chaînes. Changer le provider du
        # rôle 'main' ne casse pas les sessions existantes. Les formats
        # structurés propres à chaque fournisseur ne vivent que dans
        # `messages`, le temps de la boucle.
        if not session_id:
            return
        new_turns = list(messages[len(history) :])
        # Jamais de réponse VIDE persistée : re-chargé, un message au contenu
        # vide est rejeté par l'API (session « empoisonnée »).
        if answer and answer.strip():
            new_turns.append({"role": "assistant", "content": answer})
        sanitized = sanitize_for_storage(new_turns)
        if sanitized:
            await self._memory.append(session_id, sanitized)

    async def _loop(
        self,
        provider: LLMProvider,
        system: str,
        messages: list[dict],
        tools: list[dict] | None,
        max_iterations: int,
        *,
        max_tokens: int | None = None,
        params: dict | None = None,
    ) -> tuple[str, int]:
        """Cœur agentique : appelle le LLM, exécute les outils, recommence
        jusqu'à une réponse. `messages` est étendu en place (l'appelant y lit
        les nouveaux tours pour la persistance).

        Renvoie (réponse, tours effectués). Le compte de tours remonte parce
        qu'il ne se déduit PAS du nombre d'appels LLM : un tour qui déclenche
        trois LLMTool en parallèle vaut un tour et quatre appels. Les
        confondre dans les métriques ferait croire à une boucle qui s'emballe
        là où l'agent a simplement bien parallélisé."""
        # Motif d'arrêt anticipé (budget). None => la boucle est allée au bout
        # de max_iterations.
        stopped: str | None = None

        for step in range(max_iterations):
            # Plafond de consommation : on sort par la MÊME porte que
            # max_iterations. Inventer une seconde voie de sortie (exception,
            # retour vide) créerait un chemin non testé pour un cas rare —
            # donc un chemin qui casse le jour où il sert.
            if self._budget.active:
                ledger = current_ledger.get()
                if ledger is not None and (stopped := self._budget.enforce(ledger)):
                    break

            response = await provider.generate(system, messages, tools=tools, max_tokens=max_tokens, params=params)
            self._log_step(step, max_iterations, response)

            if response.stop_reason == "max_tokens":
                # Génération TRONQUÉE par le plafond : on rend le texte partiel
                # mais on le signale — cas typique : thinking adaptatif qui
                # consomme tout le budget, texte final vide ou coupé.
                logger.warning(
                    "Réponse tronquée par max_tokens ({} tokens out) — "
                    "augmenter max_tokens du LLM {!r} dans settings.json",
                    response.output_tokens,
                    provider.id,
                )
                return response.text, step + 1

            if response.stop_reason != "tool_use":
                return response.text, step + 1

            results = await self._run_tools(response.tool_calls)

            # Tool terminal : sa sortie EST la réponse finale, renvoyée telle
            # quelle sans repasser par l'orchestrateur (qui la reformulerait).
            # UNIQUEMENT si c'est le seul tool appelé ce tour : si l'orchestrateur
            # a demandé plusieurs tools en parallèle (ex. reformulate + multiply),
            # on doit lui laisser composer une réponse à partir de TOUS les
            # résultats, sinon les autres seraient perdus.
            if len(response.tool_calls) == 1:
                call, result = response.tool_calls[0], results[0]
                tool = self._tools.get(call.name)
                if getattr(tool, "terminal", False) and not result.is_error:
                    logger.info("tool terminal {!r} → réponse renvoyée verbatim", call.name)
                    # Matérialise ce tour dans l'historique, mais avec un
                    # MARQUEUR à la place du résultat : le texte complet part
                    # déjà comme réponse finale (persistée en message
                    # assistant par run()) — le stocker AUSSI en tool_result
                    # le dupliquerait dans l'historique, payé en tokens à
                    # chaque rechargement de la session.
                    marker = ToolResult(
                        result.call_id,
                        "[sortie terminale renvoyée telle quelle à l'utilisateur]",
                    )
                    messages.extend(provider.build_tool_turn(response, [marker]))
                    return result.content, step + 1

            messages.extend(provider.build_tool_turn(response, results))

        # Sortie de secours, COMMUNE aux deux motifs d'épuisement (itérations
        # ou budget) : un dernier appel avec tool_choice="none" force une
        # réponse textuelle. L'agent ne rend jamais None.
        #
        # Cet appel dépasse volontairement le plafond, de la valeur d'une
        # seule génération — bornée par max_tokens, donc connue d'avance.
        # C'est le prix d'une réponse dégradée plutôt que d'une erreur.
        logger.warning(
            "réponse finale forcée : {}",
            stopped or f"max_iterations ({max_iterations}) atteint",
        )
        response = await provider.generate(
            system,
            messages,
            tools=tools,
            tool_choice="none",
            max_tokens=max_tokens,
            params=params,
        )
        return response.text, max_iterations

    @staticmethod
    def _user_content(provider: LLMProvider, prompt: str, images: list[Image] | None) -> str | list[dict]:
        """Contenu du message utilisateur : texte simple, ou blocs [texte, images]
        au format du provider si des images sont jointes."""
        if not images:
            return prompt
        blocks: list[dict] = [{"type": "text", "text": prompt}]
        blocks.extend(provider.image_block(img) for img in images)
        return blocks

    def _log_step(self, step: int, total: int, response: LLMResponse) -> None:
        """Trace une itération de la boucle."""
        logger.info(
            "itération {}/{} — {} ({}) — stop={}",
            step + 1,
            total,
            response.model,
            # str(Usage) fait apparaître cache et raisonnement quand il y en
            # a : deux entiers les rendaient invisibles ligne après ligne.
            response.usage,
            response.stop_reason,
        )

    async def _run_tools(self, calls: list[ToolCall]) -> list[ToolResult]:
        """Exécute en parallèle les tools demandés par le LLM."""
        return list(await asyncio.gather(*(self._exec_tool(c) for c in calls)))

    def _argument_error(self, tool: Tool, arguments: dict) -> str | None:
        """Motif d'invalidité des arguments, ou None (bloc B).

        `input_schema` n'est que DÉCLARATIF côté LLM : il informe le modèle,
        il ne contraint rien. Sans cette vérification, du texte choisi par un
        modèle atteint directement le code métier d'un FunctionTool — requête
        base, appel d'API. La validation transforme ça en un tool_result
        d'erreur que l'orchestrateur peut corriger.

        Le validateur est construit UNE FOIS par outil puis mémorisé :
        compiler un JSON Schema à chaque appel serait un coût récurrent pour
        un schéma qui ne change jamais.
        """
        if not self._validate_args:
            return None
        validator = self._arg_validators.get(tool.name)
        if validator is None:
            try:
                from jsonschema import Draft202012Validator
            except ImportError:
                # Dépendance absente : on n'empêche pas l'agent de tourner,
                # mais on le dit une fois — sinon la garde serait silencieuse
                # et on la croirait active.
                logger.warning(
                    "tools.validate_arguments actif mais 'jsonschema' absent : "
                    "validation des arguments désactivée (uv add jsonschema)"
                )
                self._validate_args = False
                return None
            validator = Draft202012Validator(tool.input_schema or {})
            self._arg_validators[tool.name] = validator

        errors = sorted(validator.iter_errors(arguments), key=lambda e: e.path)
        if not errors:
            return None
        # Message ACTIONNABLE : c'est le LLM qui va le lire pour se corriger.
        return "; ".join(f"{'.'.join(str(x) for x in e.absolute_path) or '<racine>'} : {e.message}" for e in errors[:5])

    async def _exec_tool(self, call: ToolCall) -> ToolResult:
        """Exécute un tool_call et renvoie un ToolResult (erreurs incluses)."""
        tool = self._tools.get(call.name)
        if tool is None:
            logger.error("Tool inconnu demandé : {!r}", call.name)
            return ToolResult(call.id, f"Tool inconnu : {call.name}", is_error=True)

        if motif := self._argument_error(tool, call.arguments):
            logger.warning("Tool {} : arguments invalides — {}", call.name, motif)
            await self._metrics.tool(call.name, latency_ms=0.0, ok=False, error=f"arguments : {motif}")
            return ToolResult(
                call.id,
                f"Arguments invalides pour {call.name} : {motif}",
                is_error=True,
            )

        started = time.perf_counter()
        try:
            logger.debug("→ tool {}({})", call.name, call.arguments)
            # Timeout par outil (bloc B) : un outil parle au monde extérieur,
            # et le monde extérieur ne rend pas toujours la main. Sans borne,
            # un serveur MCP qui pend fait durer le run indéfiniment — sur
            # Cloud Run, un timeout d'infrastructure sans aucun diagnostic.
            #
            # wait_for ANNULE la tâche au dépassement : la coroutine de
            # l'outil reçoit un CancelledError et ses `finally` s'exécutent.
            # Un outil qui détient une ressource la libère donc normalement.
            output = await asyncio.wait_for(tool.run(self, **call.arguments), timeout=self._tool_timeout)
        except TimeoutError:
            latency = (time.perf_counter() - started) * 1000
            logger.error("Tool {} : dépassement du timeout de {} s", call.name, self._tool_timeout)
            await self._metrics.tool(call.name, latency_ms=latency, ok=False, error="timeout")
            return ToolResult(
                call.id,
                f"Erreur : {call.name} n'a pas répondu en {self._tool_timeout} s",
                is_error=True,
            )
        except Exception as exc:
            latency = (time.perf_counter() - started) * 1000
            logger.exception("Tool {} a échoué", call.name)
            await self._metrics.tool(call.name, latency_ms=latency, ok=False, error=str(exc))
            return ToolResult(call.id, f"Erreur : {exc}", is_error=True)

        await self._metrics.tool(
            call.name,
            latency_ms=(time.perf_counter() - started) * 1000,
            ok=True,
            size=len(output),
        )

        # Borne la taille du résultat : contexte ET mémoire sont protégés d'un
        # outil trop bavard (dump SQL, page web entière...).
        total = len(output)
        if total > MAX_TOOL_OUTPUT:
            logger.warning(
                "Tool {} : résultat de {} car. tronqué à {}",
                call.name,
                total,
                MAX_TOOL_OUTPUT,
            )
            output = output[:MAX_TOOL_OUTPUT] + f"…[tronqué : {total} car. au total]"
        return ToolResult(call.id, output)

    # ------------------------------------------------------------------ close
    async def aclose(self) -> None:
        """Ferme les serveurs MCP, la mémoire et tous les providers."""
        self._connected = False
        await self._mcp.aclose()
        await self._memory.aclose()
        await self._usage_store.aclose()
        # Vide le tampon JSONL : les derniers événements d'un run court
        # seraient sinon perdus à la fermeture.
        await self._metrics.aclose()
        for provider in self._providers.values():
            await provider.aclose()
        # Vide la file loguru (enqueue=True) : sans cela, les derniers
        # messages peuvent être perdus si le process sort juste après.
        await logger.complete()

    async def __aenter__(self) -> "Agent":
        await self.connect()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger

from loom_ia.usage import role_scope
from loom_ia.validation.base import JUDGE_REPAIR, ValidationResult, extract_json

if TYPE_CHECKING:
    from loom_ia.tools.base import ToolContext
    from loom_ia.utils.settings import JudgeConfig

# Nom du critere implicite quand `criteria` est une simple chaine. Le juge a
# besoin d'une cle pour rattacher son verdict ; autant qu'elle soit stable.
LONE = "principal"

_JUDGE_SYSTEM = """Tu es un évaluateur. Tu reçois une DEMANDE, une RÉPONSE et \
une liste de CRITÈRES nommés. Tu notes la réponse critère par critère, sans la \
réécrire.

Tu renvoies UNIQUEMENT un objet JSON, sans texte avant ni après :
{"verdicts": [{"critere": "<nom exact>", "score": <nombre entre 0 et 1>, "raison": "<une phrase>"}]}

Règles :
- UN verdict par critère listé, avec le nom EXACT du critère. N'en invente aucun.
- Chaque critère est jugé SÉPARÉMENT : un critère tenu le reste même si un \
autre ne l'est pas.
- Tu juges la RÉPONSE, pas la demande. Tu ne réponds jamais à la demande.
- score >= 0.8 : conforme. 0.5-0.8 : acceptable avec réserve. < 0.5 : non conforme.
- raison : en français, factuelle. Si le critère est TENU, réponds exactement \
« conforme », sans justifier. S'il ne l'est pas, dis en une phrase ce qui pose \
problème et où — c'est ce texte qui servira à corriger la réponse.
- Une réponse correcte mais bavarde n'est pas invalide, sauf critère explicite."""

_JUDGE_TEMPLATE = """DEMANDE :
{demande}

RÉPONSE À ÉVALUER :
{reponse}

CRITÈRES :
{criteres}"""


@dataclass(slots=True, frozen=True)
class Criterion:
    """Une regle d'acceptation, avec son propre seuil et sa propre consequence.

    `blocking` est PAR CRITERE, et c'est tout l'interet : « aucun montant
    invente » doit empecher l'envoi, « ton professionnel » doit seulement se
    mesurer. Un score unique obligerait a choisir entre bloquer sur le style
    et laisser passer un engagement fabrique.
    """

    name: str
    rule: str
    min_score: float = 0.7
    blocking: bool = False


@dataclass(slots=True)
class LLMJudge:
    """Validation SEMANTIQUE d'une sortie par un autre modele.

    Ce que le schema ne peut pas voir : une extraction bien typee dont les
    valeurs sont inventees, une traduction fluide qui a perdu une clause, un
    etat des lieux qui affirme « bon etat » sur un mur flou.

    Les N criteres sont notes en UN SEUL appel. Des juges separes
    multiplieraient le cout par le nombre de regles, alors qu'en noter
    plusieurs sur un meme texte ne demande pas plusieurs lectures.

    Deux modes, et le choix compte :

    - aucun critere bloquant (defaut) : le juge MESURE. Les scores partent
      dans les metriques, la sortie passe quoi qu'il arrive. C'est le mode de
      production — un juge bloquant double la latence percue et ajoute un
      point de defaillance non deterministe sur le chemin critique.
    - au moins un critere bloquant : une sortie sous le seuil est reecrite par
      le specialiste, puis re-jugee.

    sample_rate echantillonne : juger 10 % des appels suffit a faire
    apparaitre une derive dans les metriques, pour 10 % du cout.
    """

    llm: str
    # Toujours une LISTE ici. La forme chaine de settings.json est normalisee
    # par build_judge : la configuration est permissive, l'objet runtime est
    # strict. Un champ `Any` qui change de type apres __init__ ferait perdre
    # toute verification sur `criteria[0].name` dans le reste du code.
    criteria: list[Criterion]
    sample_rate: float = 1.0
    repair_attempts: int = 1
    on_failure: str = "error"  # "error" | "passthrough"
    name: str = "llm_judge"

    @classmethod
    def single(
        cls,
        llm: str,
        rule: str,
        *,
        min_score: float = 0.7,
        blocking: bool = False,
        **kwargs: Any,
    ) -> LLMJudge:
        """Juge a critere unique. Equivalent de la forme chaine en config."""
        return cls(llm=llm, criteria=[Criterion(LONE, rule, min_score, blocking)], **kwargs)

    @property
    def blocks(self) -> bool:
        """Au moins un critere peut refuser une sortie."""
        return any(c.blocking for c in self.criteria)

    def should_run(self) -> bool:
        return self.sample_rate >= 1.0 or random.random() < self.sample_rate

    def _criteria_block(self) -> str:
        return "\n".join(f"- {c.name} : {c.rule}" for c in self.criteria)

    async def evaluate(self, ctx: ToolContext, demande: str, reponse: str) -> list[ValidationResult]:
        """Note une reponse, un verdict par critere.

        N'echoue JAMAIS bruyamment : un juge en panne ne doit pas faire tomber
        une reponse par ailleurs correcte. Verdict neutre (ok=True, score
        None) en cas de probleme — un juge muet ne bloque rien et n'empoisonne
        pas la moyenne des metriques.

        Meme discipline critere par critere : si le modele en oublie un ou rend
        un score illisible, ce critere SEUL devient neutre. Les autres gardent
        leur verdict.
        """
        try:
            provider = ctx.provider_by_id(self.llm)
            prompt = _JUDGE_TEMPLATE.format(demande=demande, reponse=reponse, criteres=self._criteria_block())
            # Le budget de sortie suit le nombre de criteres : un plafond fixe
            # tronquerait le JSON des le troisieme verdict, et un JSON tronque
            # rend TOUS les verdicts illisibles, pas seulement le dernier.
            with role_scope(f"judge:{self.llm}"):
                response = await provider.generate(
                    system=_JUDGE_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=128 + 128 * len(self.criteria),
                    params={"temperature": 0},
                )
            payload = extract_json(response.text)
            recus = {str(v.get("critere", "")): v for v in payload["verdicts"]}
        except Exception as exc:
            logger.warning("juge {!r} indisponible : {}", self.llm, exc)
            return [ValidationResult(True, self.name, reason=f"juge indisponible : {exc}")]

        verdicts: list[ValidationResult] = []
        for critere in self.criteria:
            brut = recus.get(critere.name)
            if brut is None:
                logger.warning("juge : aucun verdict pour le critère {!r}", critere.name)
                verdicts.append(ValidationResult(True, critere.name, reason="non évalué"))
                continue
            try:
                score = float(brut["score"])
            except (KeyError, TypeError, ValueError):
                logger.warning("juge : score illisible pour le critère {!r}", critere.name)
                verdicts.append(ValidationResult(True, critere.name, reason="score illisible"))
                continue

            ok = (not critere.blocking) or score >= critere.min_score
            raison = str(brut.get("raison", ""))
            if score < critere.min_score:
                logger.warning(
                    "juge sur {!r} — critère {!r} : score {:.2f} < {:.2f} — {}",
                    self.llm,
                    critere.name,
                    score,
                    critere.min_score,
                    raison,
                )
            verdicts.append(ValidationResult(ok, critere.name, reason=raison, score=score))
        return verdicts

    def _repair_message(self, refuses: list[ValidationResult]) -> str:
        """Rappelle au specialiste les REGLES non tenues, pas seulement les motifs."""
        regles = {c.name: c.rule for c in self.criteria}
        nommer = len(self.criteria) > 1
        lignes = []
        for verdict in refuses:
            prefixe = f"« {verdict.checker} » : " if nommer else ""
            lignes.append(f"- {prefixe}{regles.get(verdict.checker, '')}\n  MOTIF : {verdict.reason}")
        return JUDGE_REPAIR.format(details="\n".join(lignes))

    async def enforce(
        self,
        produce: Any,
        output: str,
        *,
        ctx: ToolContext,
        role: str,
        demande: str,
        metrics: Any = None,
    ) -> str:
        """Juge une sortie, la fait reecrire si un critere bloquant est refuse.

        Pendant du contrat, avec une difference de forme assumee : le contrat
        produit sa premiere sortie lui-meme, le juge la RECOIT — il ne tourne
        jamais qu'apres que le contrat soit satisfait.

        C'est aussi pourquoi les deux boucles restent separees plutot que de
        faire du juge un Validator de plus : le contrat evalue TOUS ses
        validateurs a chaque essai, donc un simple echec de schema
        declencherait un appel de juge facture pour rien.

        `produce` doit reappliquer le contrat (voir OutputContract.enforce et
        son parametre `seed`) : une correction semantique qui casse le schema
        serait un defaut echange contre un autre.

        Cout maximal a surveiller : les deux boucles se multiplient. Avec
        `repair_attempts` a 1 de chaque cote, une sortie recalcitrante coute
        jusqu'a 4 appels du specialiste et 2 appels du juge.
        """
        attempts = (self.repair_attempts + 1) if self.blocks else 1
        refuses: list[ValidationResult] = []

        for attempt in range(attempts):
            verdicts = await self.evaluate(ctx, demande, output)
            if metrics is not None:
                # Un evenement PAR CRITERE : c'est ce qui repond a « quel
                # critere derive depuis que j'ai change de modele ». Une
                # moyenne agregee ne le dirait pas.
                for verdict in verdicts:
                    await metrics.validation(
                        role,
                        ok=verdict.ok,
                        attempt=attempt + 1,
                        reason=verdict.reason,
                        score=verdict.score,
                        checker=f"judge:{verdict.checker}",
                    )

            # `ok` porte deja la consequence : un critere non bloquant vaut
            # toujours True, seul son score remonte dans les metriques.
            refuses = [v for v in verdicts if not v.ok]
            if not refuses:
                if attempt:
                    logger.info("rôle {!r} : sortie acceptée par le juge après {} réécriture(s)", role, attempt)
                return output

            logger.warning(
                "rôle {!r} : juge refuse (essai {}/{}) — {}",
                role,
                attempt + 1,
                attempts,
                "; ".join(f"{v.checker} {v.score}" for v in refuses),
            )
            if attempt < attempts - 1:
                # Le SPECIALISTE reecrit, pas l'orchestrateur : c'est lui qui
                # porte le prompt systeme du role. Laisser l'orchestrateur
                # corriger perdrait ce travail — exactement ce que le
                # court-circuit `terminal` cherche a eviter.
                output = await produce(
                    [
                        {"role": "assistant", "content": output},
                        {"role": "user", "content": self._repair_message(refuses)},
                    ]
                )

        detail = "; ".join(f"{v.checker} ({v.score}) : {v.reason}" for v in refuses)
        if self.on_failure == "passthrough":
            logger.error("rôle {!r} : juge non satisfait, sortie renvoyée telle quelle — {}", role, detail)
            return output
        raise ValueError(f"Sortie du rôle {role!r} rejetée par le juge après {attempts} évaluation(s) — {detail}")


def build_judge(cfg: JudgeConfig | None) -> LLMJudge | None:
    """Construit le juge depuis le bloc `judge` d'un role.

    Les deux formes de `criteria` sont acceptees : une chaine (un critere
    unique, qui reprend les min_score/blocking du bloc) ou une liste de
    criteres nommes portant chacun les siens.
    """
    if cfg is None:
        return None

    declares = cfg.criteria
    # Le narrowing porte sur `declares`, la variable effectivement parcourue.
    # Restreindre une copie puis iterer `cfg.criteria` ne restreint rien : le
    # type reste `str | list[...]` et l'erreur ne serait rattrapee qu'a
    # l'execution, sur la premiere config en forme chaine.
    criteria = (
        [Criterion(LONE, declares, cfg.min_score, cfg.blocking)]
        if isinstance(declares, str)
        else [Criterion(c.name, c.rule, c.min_score, c.blocking) for c in declares]
    )

    return LLMJudge(
        llm=cfg.llm,
        criteria=criteria,
        sample_rate=cfg.sample_rate,
        repair_attempts=cfg.repair_attempts,
        on_failure=cfg.on_failure,
    )

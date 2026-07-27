from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from loom_ia.usage import estimate_tokens, role_scope

if TYPE_CHECKING:
    from loom_ia.llm.base import LLMProvider
    from loom_ia.memory.base import MemoryStore

# Marqueur du message de resume. Il permet de RECONNAITRE un resume deja
# produit : sans lui, une compaction ulterieure resumerait le resume, et
# l'information se degraderait a chaque passage.
SUMMARY_PREFIX = "[Résumé des échanges précédents]"

_SYSTEM = """Tu résumes un historique de conversation pour qu'un assistant \
puisse poursuivre sans avoir lu les échanges d'origine.

Tu conserves, dans cet ordre de priorité :
1. les décisions prises et les engagements de l'assistant ;
2. les faits durables sur l'utilisateur, son dossier, ses contraintes ;
3. les identifiants, références, montants, dates et noms propres, à la lettre ;
4. les demandes restées sans réponse.

Tu écartes : les formules de politesse, les reformulations, les raisonnements \
intermédiaires, tout ce qui est redit ailleurs.

Tu écris en français, à la troisième personne, en phrases brèves. Pas de \
titre, pas de commentaire sur le résumé lui-même. Si un fait est ambigu, tu \
le rapportes tel quel plutôt que de l'interpréter."""


def needs_compaction(history: list[dict], threshold: int | None) -> bool:
    """L'historique dépasse-t-il le seuil de compaction ?

    Estimation par comptage de caracteres et non par appel a l'API : on ne va
    pas payer un aller-retour reseau pour decider s'il faut economiser des
    tokens. L'erreur de l'estimateur (~15 %) est sans consequence sur un
    seuil, qui est de toute facon arbitraire.
    """
    if not threshold or not history:
        return False
    return estimate_tokens(history) > threshold


async def compact(
    history: list[dict],
    *,
    provider: LLMProvider,
    keep_last: int,
    max_tokens: int = 1024,
) -> list[dict] | None:
    """Remplace le début de l'historique par un résumé.

    Renvoie le nouvel historique, ou None si rien n'a pu être compacté.

    `keep_last` tours restent INTACTS en fin d'historique. Compacter tout
    serait contre-productif : les derniers échanges portent le contexte
    immédiat de la conversation, celui dont la formulation exacte compte.

    Le résumé produit remplace les anciens tours par UN message utilisateur
    préfixé par SUMMARY_PREFIX. Message `user` et non `system` : l'historique
    stocké est neutre (alternance user/assistant de chaînes), et y glisser un
    rôle système casserait cette propriété — donc la portabilité entre
    fournisseurs.
    """
    if len(history) <= keep_last:
        return None

    if keep_last:
        older, recent = history[:-keep_last], history[-keep_last:]
    else:
        older, recent = history, []

    # Un résumé précédent est réinjecté TEL QUEL en tête : le re-résumer
    # dégraderait l'information à chaque compaction, sans limite.
    previous = ""
    to_summarize = older
    if older and str(older[0].get("content", "")).startswith(SUMMARY_PREFIX):
        previous = str(older[0]["content"])
        to_summarize = older[1:]

    if not to_summarize:
        return None

    transcript = "\n".join(
        f"{m.get('role', '?')}: {m.get('content', '')}" for m in to_summarize
    )
    prompt = (
        f"{previous}\n\nÉCHANGES À RÉSUMER :\n{transcript}"
        if previous
        else f"ÉCHANGES À RÉSUMER :\n{transcript}"
    )

    try:
        with role_scope("compaction"):
            response = await provider.generate(
                system=_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                params={"temperature": 0},
                # Le prompt de compaction est par construction le plus long de
                # tous : le mesurer contre la fenetre n'aurait pas de sens ici,
                # c'est justement ce qu'on est en train de corriger.
                check_window=False,
            )
    except Exception as exc:
        # Une compaction ratee ne doit pas faire echouer le run : on continue
        # avec l'historique complet, plus cher mais correct.
        logger.error("compaction impossible, historique conservé : {}", exc)
        return None

    summary = response.text.strip()
    if not summary:
        logger.error("compaction : résumé vide, historique conservé")
        return None

    compacted = [
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary}"},
        *recent,
    ]
    logger.info(
        "historique compacté : {} tours → {} (~{} → ~{} tokens)",
        len(history),
        len(compacted),
        estimate_tokens(history),
        estimate_tokens(compacted),
    )
    return compacted


async def compact_session(
    memory: MemoryStore,
    session_id: str,
    history: list[dict],
    *,
    provider: LLMProvider,
    keep_last: int,
    max_tokens: int = 1024,
) -> list[dict]:
    """Compacte et RÉÉCRIT la session. Renvoie l'historique à utiliser.

    La réécriture est indispensable : sans elle, on repaierait un appel de
    compaction à chaque tour puisque le stockage resterait volumineux.

    `clear` puis `append` plutôt qu'un `replace` atomique — ça évite d'élargir
    le Protocol MemoryStore pour un besoin unique. La fenêtre de risque est un
    run concurrent sur la MÊME session pendant la réécriture ; c'est déjà un
    usage à éviter (l'historique s'entrelacerait de toute façon).
    """
    compacted = await compact(
        history, provider=provider, keep_last=keep_last, max_tokens=max_tokens
    )
    if compacted is None:
        return history
    await memory.clear(session_id)
    await memory.append(session_id, compacted)
    return compacted

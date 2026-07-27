"""Évaluation hors ligne du harness sur un jeu de cas dorés.

    uv run python -m evals.runner --cases evals/cases.jsonl --repeat 3

Le but n'est pas d'atteindre 100 %. C'est d'avoir un CHIFFRE, stable et
reproductible, qui bouge quand on touche un prompt système, un modèle ou un
paramètre — sinon toute modification de prompt est un pari.

Format d'un cas (une ligne JSON par cas) :

    {
      "id": "edl_salon_flou",
      "prompt": "Fais l'état des lieux de cette pièce",
      "images": ["evals/fixtures/salon.jpg"],
      "expect": {
        "schema": {...},                     # JSON Schema sur la réponse
        "contains": ["indeterminables"],
        "not_contains": ["```"],
        "matches": ["16\\s?384"],          # regex, insensible à la casse
        "not_matches": ["\"elements\"\\s*:"],
        "json_equals": {"proprete": "propre"},
        "max_latency_ms": 20000,
        "max_cost_usd": 0.05,
        "judge": "Ne doit affirmer aucun état sur un élément flou."
      }
    }
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from loom_ia.agent import Agent
from loom_ia.llm.base import Image
from loom_ia.usage import format_cost
from loom_ia.validation.base import JsonSchema, extract_json
from loom_ia.validation.judge import LLMJudge


@dataclass(slots=True)
class CaseResult:
    case_id: str
    ok: bool
    failures: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    judge_score: float | None = None
    answer: str = ""
    # IGNORÉ n'est pas ÉCHOUÉ. Une fixture absente est un problème de montage,
    # pas un défaut du prompt : les confondre enverrait déboguer un rôle qui
    # n'a jamais tourné.
    skipped: str = ""


def resolve_image(path: str, base: Path) -> str:
    """Chemin d'une fixture, résolu relativement au fichier de cas.

    Sans cette résolution, `python -m evals.runner` ne marcherait que depuis
    la racine du projet — et le message d'erreur ne le dirait pas.

    Appelée UNIQUEMENT au chargement, hors de toute coroutine : `exists()` est
    un appel système, et le résoudre à chaque exécution d'un cas remettrait de
    l'I/O bloquante dans la boucle d'événements.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(candidate)
    return str(base / candidate)


async def check_case(agent: Agent, case: dict, judge_llm: str | None) -> CaseResult:
    expect = case.get("expect", {})
    # Lecture disque déportée : from_path fait un stat() puis un read_bytes().
    # Ruff ne peut pas le voir (c'est notre code), mais avec --concurrency 4 ça
    # bloque la boucle pendant que d'autres cas attendent leur réponse d'API.
    # Les chemins ont été résolus au chargement : ici, plus que la lecture.
    images = []
    for path in case.get("images", []):
        try:
            images.append(await asyncio.to_thread(Image.from_path, path))
        except (FileNotFoundError, ValueError) as exc:
            return CaseResult(case["id"], False, skipped=str(exc))

    started = time.perf_counter()
    try:
        # session_id absent : chaque cas part d'un état VIERGE. Un jeu d'éval
        # qui partage une session mesure l'historique autant que le prompt.
        answer = await agent.run(case["prompt"], images=images or None)
    except Exception as exc:
        return CaseResult(case["id"], False, [f"exception : {exc}"])
    latency = (time.perf_counter() - started) * 1000
    cost = agent.last_usage.cost if agent.last_usage else 0.0

    failures: list[str] = []

    if (schema := expect.get("schema")) is not None:
        result = await JsonSchema(schema).check(answer)
        if not result.ok:
            failures.append(f"schéma : {result.reason}")

    for needle in expect.get("contains", []):
        if needle not in answer:
            failures.append(f"absent : {needle!r}")

    for needle in expect.get("not_contains", []):
        if needle in answer:
            failures.append(f"présent à tort : {needle!r}")

    # Motifs plutôt que sous-chaînes : un modèle francophone écrit « 16 384 »
    # avec une espace (parfois insécable), dit « photo » quand on attend
    # « image ». Asserter du vocabulaire exact sur de la prose libre teste la
    # formulation, pas le comportement.
    for pattern in expect.get("matches", []):
        if not re.search(pattern, answer, re.I | re.S):
            failures.append(f"motif absent : {pattern!r}")

    for pattern in expect.get("not_matches", []):
        if re.search(pattern, answer, re.I | re.S):
            failures.append(f"motif présent à tort : {pattern!r}")

    if wanted := expect.get("json_equals"):
        try:
            payload = extract_json(answer)
            for key, value in wanted.items():
                if payload.get(key) != value:
                    failures.append(f"{key} = {payload.get(key)!r} (attendu {value!r})")
        except (ValueError, AttributeError) as exc:
            failures.append(f"json_equals : {exc}")

    if (limit := expect.get("max_latency_ms")) and latency > limit:
        failures.append(f"latence {latency:.0f} ms > {limit} ms")

    if (limit := expect.get("max_cost_usd")) and cost > limit:
        failures.append(f"coût {format_cost(cost)} > {format_cost(limit)}")

    score = None
    if (criteria := expect.get("judge")) and judge_llm:
        verdict = await LLMJudge(llm=judge_llm, criteria=criteria, blocking=True, min_score=0.7).evaluate(
            agent, case["prompt"], answer
        )
        score = verdict.score
        if not verdict.ok:
            failures.append(f"juge {score} : {verdict.reason}")

    return CaseResult(case["id"], not failures, failures, latency, cost, score, answer)


def report(results: list[CaseResult]) -> int:
    """Affiche le rapport et renvoie le code de sortie.

    Trois états distincts, jamais confondus : réussi, échoué, ignoré. Un cas
    ignoré (fixture absente) ne compte ni dans la réussite ni dans l'échec —
    il compterait comme un échec qu'on irait déboguer un prompt qui n'a jamais
    tourné, et comme une réussite qu'on croirait couvert ce qui ne l'est pas.
    """
    by_case: dict[str, list[CaseResult]] = {}
    for res in results:
        by_case.setdefault(res.case_id, []).append(res)

    joues = [r for r in results if not r.skipped]
    ignores = [r for r in results if r.skipped]
    passed = sum(r.ok for r in joues)
    latencies = sorted(r.latency_ms for r in joues)
    p95 = latencies[max(0, int(len(latencies) * 0.95) - 1)] if latencies else 0.0
    scores = [r.judge_score for r in joues if r.judge_score is not None]

    print(f"\n{'cas':<34} {'ok':>7} {'p50 ms':>9} {'coût':>10}  détail")
    print("-" * 100)
    for case_id, runs in by_case.items():
        if runs[0].skipped:
            print(f"{case_id:<34} {'ignoré':>7} {'':>9} {'':>10}  {runs[0].skipped[:48]}")
            continue
        ok = sum(r.ok for r in runs)
        med = statistics.median(r.latency_ms for r in runs)
        cost = statistics.mean(r.cost_usd for r in runs)
        # La STABILITÉ compte autant que la réussite : 2/3 signale un rôle non
        # déterministe, à corriger par temperature ou prompt avant tout.
        flag = "" if ok == len(runs) else "  ⚠ instable"
        detail = "" if ok == len(runs) else next((r.failures[0] for r in runs if r.failures), "")
        print(f"{case_id:<34} {ok}/{len(runs):<5} {med:>9.0f} {format_cost(cost):>10}  {detail[:40]}{flag}")

    print("-" * 100)
    if joues:
        taux = 100 * passed / len(joues)
        print(f"réussite   : {passed}/{len(joues)} ({taux:.1f} %)")
        print(f"latence p95: {p95:.0f} ms")
        print(f"coût total : {format_cost(sum(r.cost_usd for r in joues))}")
        if scores:
            print(f"score juge : {statistics.mean(scores):.2f}")
    if ignores:
        manquants = sorted({r.skipped for r in ignores})
        print(f"ignorés    : {len(ignores)} exécution(s) — fixture absente")
        for motif in manquants:
            print(f"             {motif}")
    if not joues:
        print("aucun cas exécuté : vérifier evals/fixtures/")
        return 1
    # Les cas ignorés ne font PAS échouer le lot (même convention que pytest),
    # mais ils sont annoncés assez fort pour qu'on ne les oublie pas.
    return 0 if passed == len(joues) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".")
    parser.add_argument("--cases", default="evals/cases.jsonl")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--judge-llm", default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    return parser.parse_args()


def load_cases(path: str) -> list[dict]:
    """Charge les cas dorés. SYNCHRONE, et appelée avant asyncio.run().

    Lire un fichier local n'a rien d'asynchrone : le faire dans une coroutine
    bloquerait la boucle d'événements (ASYNC230) pour un gain nul. Plutôt que
    d'envelopper l'appel dans asyncio.to_thread, on le sort de la coroutine —
    c'est de la préparation, pas du travail concurrent.

    Une ligne malformée est signalée AVEC son numéro : un JSONL de 200 cas se
    corrige mal sur un « Expecting value: line 1 column 1 ».
    """
    base = Path(path).resolve().parent
    cases: list[dict] = []
    for num, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//"):
            continue
        try:
            case = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{num} — JSON invalide : {exc}") from exc
        if "id" not in case or "prompt" not in case:
            raise SystemExit(f"{path}:{num} — 'id' et 'prompt' sont requis")
        # Résolution des fixtures ici, une fois pour toutes : check_case n'a
        # alors plus aucun accès au système de fichiers hors du to_thread.
        if images := case.get("images"):
            case["images"] = [resolve_image(img, base) for img in images]
        cases.append(case)
    if not cases:
        raise SystemExit(f"{path} : aucun cas exploitable")
    return cases


async def run_all(cases: list[dict], args: argparse.Namespace) -> int:
    semaphore = asyncio.Semaphore(args.concurrency)

    # Un Agent PAR CAS : `last_usage` est un attribut d'instance, le partager
    # entre exécutions concurrentes ferait lire le coût du voisin.
    async def guarded(case: dict) -> CaseResult:
        # Filet de sécurité : une exception hors de check_case (connexion MCP
        # impossible, configuration invalide) devient un résultat, jamais une
        # remontée. Sans lui, gather() abandonne TOUT le lot au premier
        # incident et on perd le rapport des cas déjà passés.
        try:
            async with semaphore, Agent(args.project) as agent:
                return await check_case(agent, case, args.judge_llm)
        except Exception as exc:
            return CaseResult(case["id"], False, [f"{type(exc).__name__}: {exc}"])

    tasks = [guarded(case) for case in cases for _ in range(args.repeat)]
    return report(list(await asyncio.gather(*tasks)))


def main() -> int:
    args = parse_args()
    return asyncio.run(run_all(load_cases(args.cases), args))


if __name__ == "__main__":
    raise SystemExit(main())

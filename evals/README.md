# Évaluation

```bash
uv run python -m evals.runner --cases evals/cases.jsonl --repeat 3
```

## Fixtures

Les chemins d'images d'un cas sont résolus **relativement au fichier de cas**.
`"images": ["fixtures/cuisine.jpg"]` dans `evals/cases.jsonl` désigne donc
`evals/fixtures/cuisine.jpg`, quel que soit le répertoire d'où la commande est
lancée.

`evals/fixtures/` est vide au départ. Les cas qui référencent une image absente
sont **ignorés** — ni réussis, ni échoués. C'est volontaire : les compter comme
des échecs enverrait déboguer un rôle qui n'a jamais tourné.

Pour démarrer sans image, les trois cas textuels suffisent :

```bash
uv run python -m evals.runner --repeat 3
```

## Lire le rapport

`--repeat 3` n'est pas un luxe. Un cas qui passe 2 fois sur 3 (`⚠ instable`)
signale un rôle non déterministe : c'est une information différente d'un échec
franc, et elle se corrige d'abord (température, prompt), pas en changeant de
modèle.

Le seuil utile n'est pas 100 %. C'est un chiffre **stable** qui bouge quand on
touche un prompt système — sans lui, toute modification de prompt est un pari.

Le coût affiché est réel : `--repeat 3` sur 6 cas, c'est 18 runs facturés.

## Codes de sortie

| Code | Situation |
|---|---|
| 0 | Tous les cas exécutés sont passés (des cas peuvent être ignorés) |
| 1 | Au moins un échec, ou aucun cas exécuté |

## Juge sémantique

Le champ `judge` d'un cas n'est évalué que si `--judge-llm` est fourni :

```bash
uv run python -m evals.runner --judge-llm SONNET --repeat 3
```

Un modèle différent de celui qu'il évalue, sans quoi c'est de l'auto-évaluation.

## Assertions disponibles

| Champ | Effet |
|---|---|
| `schema` | JSON Schema appliqué à la réponse |
| `contains` / `not_contains` | sous-chaînes exactes |
| `matches` / `not_matches` | motifs regex, insensibles à la casse |
| `json_equals` | égalité clé à clé après extraction du JSON |
| `max_latency_ms`, `max_cost_usd` | plafonds |
| `judge` | critère sémantique (nécessite `--judge-llm`) |

Préférer `matches` à `contains` sur de la prose libre. Un modèle francophone
écrit « 16 384 » avec une espace, dit « photo » quand on attend « image » :
asserter du vocabulaire exact teste la formulation, pas le comportement.
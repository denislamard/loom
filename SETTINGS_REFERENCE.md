# `settings.json` — référence complète

> Fichier de configuration unique de loom-ia. Il décrit les modèles, les rôles,
> les serveurs MCP, la mémoire, le budget, les métriques et les logs. Avec le
> `.env` (qui ne porte que les clés d'API), c'est le seul fichier à éditer pour
> composer un agent.

## Sommaire

- [Comment lire cette référence](#comment-lire-cette-référence)
- [Structure d'ensemble](#structure-densemble)
- [0. `.env` : les clés d'API](#0-env--les-clés-dapi)
- [1. `llm[]` : les modèles](#1-llm--les-modèles)
- [2. `roles[]` : orchestrateur et agents spécialisés](#2-roles--orchestrateur-et-agents-spécialisés)
- [3. `output` : contrat de sortie](#3-output--contrat-de-sortie-imbriqué-dans-un-rôle)
- [4. `judge` : validation sémantique](#4-judge--validation-sémantique-imbriqué-dans-un-rôle)
- [5. `mcp[]` : serveurs d'outils externes](#5-mcp--serveurs-doutils-externes)
- [6. `memory` : persistance des conversations](#6-memory--persistance-des-conversations)
- [7. `usage` : comptabilité des tokens](#7-usage--comptabilité-des-tokens)
- [8. `budget` : plafonds de consommation](#8-budget--plafonds-de-consommation)
- [9. `tools` : garde-fous d'exécution](#9-tools--garde-fous-dexécution)
- [10. `metrics` : flux d'événements](#10-metrics--flux-dévénements)
- [11. `logging` : journalisation](#11-logging--journalisation)
- [12. Chemins relatifs](#12-chemins-relatifs)
- [13. Règles de validation au démarrage](#13-règles-de-validation-au-démarrage)
- [14. Fichier minimal](#14-fichier-minimal)

## Comment lire cette référence

- Les modèles de configuration sont en **`extra: forbid`** : une clé inconnue
  (faute de frappe comprise) fait échouer le chargement au démarrage, pas en
  production.
- La colonne **Défaut** donne la valeur retenue si la clé est absente. « requis »
  signifie qu'elle doit être présente.
- **Priorité des sources** : arguments explicites > variables d'environnement >
  `.env` > `settings.json`. Une variable d'environnement homonyme prime donc sur
  le fichier.
- Deux clés portent un **alias** JSON différent de leur nom interne : `schema`
  (pour `json_schema`) et `json` (pour les logs). Utilisez le nom indiqué dans
  le JSON.

## Structure d'ensemble

```json
{
  "llm":     [ ... ],   // modèles disponibles                (requis, ≥ 1)
  "roles":   [ ... ],   // orchestrateur + agents spécialisés (requis en pratique)
  "mcp":     [ ... ],   // serveurs d'outils externes         (optionnel)
  "memory":  { ... },   // persistance des conversations
  "usage":   { ... },   // comptabilité des tokens
  "budget":  { ... },   // plafonds de consommation
  "tools":   { ... },   // garde-fous d'exécution des outils
  "metrics": { ... },   // flux d'événements mesurés
  "logging": { ... }    // journalisation
}
```

Tous les blocs sauf `llm` et `roles` ont des valeurs par défaut : un fichier
minimal ne contient que ces deux listes.

Le `settings.json` ne porte **aucun secret** : les clés d'API vivent dans un
`.env` distinct, décrit au chapitre 0.

---

## 0. `.env` — les clés d'API

Le `settings.json` ne contient **jamais** de secret. Chaque modèle y déclare le
*nom* de la variable d'environnement qui porte sa clé (`api_keyname`) ; la valeur
vit dans le `.env`, à côté du `settings.json`, et n'est jamais versionnée.

### Le principe

```json
// settings.json — le NOM de la variable
{ "id": "M3_MAIN", "api_keyname": "M3_API_KEY" }
```

```bash
# .env — la VALEUR, jamais commitée
M3_API_KEY=sk-...
```

Séparation nette : le `settings.json` est versionnable et partageable tel quel,
le `.env` reste local et secret. C'est aussi ce qui permet à plusieurs modèles
de partager une même clé — deux entrées `llm[]` avec le même `api_keyname`
lisent la même variable.

### Comment le nom de variable est déterminé

Pour chaque modèle, la variable lue est :

1. la valeur de `api_keyname` si elle est présente ;
2. sinon, le repli **`{id}_API_KEY`** — un modèle d'id `OPENROUTER` sans
   `api_keyname` lira `OPENROUTER_API_KEY`.

### Correspondance dans la configuration de référence

| Modèle (`id`) | Variable lue (`api_keyname`) |
|---|---|
| `M3_MAIN` | `M3_API_KEY` |
| `HAIKU` | `ANTHROPIC_API_KEY` |
| `SONNET` | `ANTHROPIC_API_KEY` *(partagée avec HAIKU)* |
| `GPT-OSS-120B` | `TOGETHER_API_KEY` |

Le `.env` correspondant :

```bash
# Clés d'API — ne pas versionner
M3_API_KEY=...
ANTHROPIC_API_KEY=sk-ant-...
TOGETHER_API_KEY=...
```

### Chargement et priorité

Au démarrage, le `.env` du dossier de configuration est chargé dans
l'environnement du processus, **sans écraser** une variable déjà définie. La
résolution suit donc la priorité générale :

```
variable d'environnement réelle  >  .env  >  (rien)
```

Dans un conteneur, on injecte donc les clés par variables d'environnement et le `.env`
devient inutile, pratique pour le déploiement, où l'on ne veut pas de fichier de
secret dans l'image. En local, le `.env` suffit.

### Ce qui se passe si une clé manque

La résolution est **paresseuse** : l'absence d'une clé ne bloque pas le
chargement de la configuration, elle est signalée au moment où le modèle
concerné est réellement appelé. Un agent qui n'utilise jamais un modèle donné
démarre donc même si sa clé est absente.

L'erreur nomme précisément la variable attendue :

```
Clé API manquante pour le LLM 'M3_MAIN' (attendu la variable M3_API_KEY dans le .env)
```

Le `.env` lui-même est **optionnel** : `check_config_files()` n'exige que le
`settings.json`. On peut donc tourner entièrement sur des variables
d'environnement réelles, sans aucun fichier `.env`.

### Sécurité

La valeur résolue est stockée en `SecretStr` : elle est masquée dans toute
représentation de la configuration (`repr`, dump, log). Combiné au sink de log
qui n'écrit jamais les variables locales, cela garantit qu'**aucune clé
n'apparaît dans les journaux**, même en niveau `DEBUG`.

Pensez à exclure le `.env` du dépôt :

```gitignore
.env
```

---

## 1. `llm[]` — les modèles

Chaque entrée déclare un modèle et le fournisseur qui le sert. Un même modèle
peut être déclaré plusieurs fois sous des ids différents (par exemple pour deux
jeux de `params`).

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `id` | string | **requis** | Identifiant référencé par les rôles, les juges, la compaction |
| `provider` | string | **requis** | `anthropic` ou `openai`, qui détermine le format d'API |
| `url` | string | **requis** | Endpoint. Permet tout service compatible avec l'un des deux formats |
| `model` | string | **requis** | Nom du modèle côté fournisseur |
| `max_tokens` | int | `1024` | Plafond de génération par appel |
| `max_iterations` | int | `10` | Budget de tours de boucle (n'a d'effet que pour l'orchestrateur) |
| `max_retries` | int | `3` | Tentatives sur erreur transitoire (réseau, 429, 5xx) |
| `timeout` | float | `60.0` | Timeout d'un appel API, en secondes |
| `api_keyname` | string \| null | `null` | Nom de la variable d'environnement portant la clé. Si absent, repli sur `{id}_API_KEY` |
| `system` | string | `""` | Prompt système par défaut du modèle (surchargé par celui du rôle) |
| `params` | object | `{}` | **Passé tel quel à l'API** : `temperature`, `thinking`, `top_p`… |
| `pricing` | object | `{}` | Tarifs en $/million de tokens (voir ci-dessous) |
| `cache_system` | bool | `false` | Cache explicite du préfixe stable (prompt système + outils), providers Anthropic uniquement |
| `context_window` | int \| null | `null` | Fenêtre de contexte. `null` désactive le contrôle avant appel |

**`api_key` n'existe pas dans le JSON.** La clé se déclare par le *nom* de sa
variable d'environnement (`api_keyname`), jamais par sa valeur. Voir le
chapitre 0 pour le `.env` et la résolution des clés.

**`params`** est le point d'extension qui évite de modifier le code pour chaque
nouveauté d'API. Les champs structurels (`model`, `max_tokens`, `messages`)
écrasent toujours son contenu : on ne peut pas casser l'appel par configuration.

**`context_window`** alimente un contrôle qui refuse un prompt trop long *avant*
l'appel. Un chiffre faux produit donc un blocage sur une limite imaginaire : en
cas de doute, `null`.

### Bloc `pricing` (imbriqué dans `llm[]`)

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `input` | float | `0` | Tarif d'entrée, $/million de tokens |
| `output` | float | `0` | Tarif de sortie, $/million de tokens |
| `cache_write` | float | dérivé | Écriture en cache. Par défaut `input × 1.25` (grille Anthropic) |
| `cache_read` | float | dérivé | Lecture en cache. Par défaut `input × 0.10` (grille Anthropic) |

Les multiplicateurs de cache sont des conventions, pas des mesures : si votre
fournisseur applique une autre remise, déclarez `cache_read`/`cache_write`
explicitement. Un modèle sans `pricing` coûte 0 sans erreur — un modèle local
n'a pas de grille, mais un plafond de coût ne se déclenchera alors jamais.

```json
{
  "id": "M3_MAIN",
  "provider": "anthropic",
  "url": "https://api.minimax.io/anthropic",
  "model": "MiniMax-M3",
  "max_tokens": 4096,
  "api_keyname": "M3_API_KEY",
  "params": { "thinking": { "type": "adaptive" }, "temperature": 0.2 },
  "context_window": 512000,
  "pricing": { "input": 0.30, "output": 1.20, "cache_read": 0.06 }
}
```

---

## 2. `roles[]` — orchestrateur et agents spécialisés

Le rôle nommé `main` est l'orchestrateur. **Tous les autres deviennent
automatiquement des outils** exposés à celui-ci.

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `name` | string | **requis** | Nom de l'outil vu par l'orchestrateur. `main` désigne l'orchestrateur |
| `llm` | string | **requis** | Id du modèle qui porte le rôle (doit exister dans `llm[]`) |
| `description` | string | `""` | Dicte **quand** l'orchestrateur appelle l'outil. **Obligatoire hors `main`** |
| `system` | string | `""` | Prompt système propre au rôle |
| `vision` | bool | `false` | Le rôle reçoit les images du tour courant |
| `terminal` | bool | `false` | La sortie du rôle **est** la réponse finale (voir ci-dessous) |
| `input_schema` | object | champ `input` | Schéma d'entrée. Par défaut, un unique champ texte `input` |
| `llm_config` | object \| null | `null` | Surcharges du modèle propres à ce rôle (voir `LLMOverrides`) |
| `output` | object \| null | `null` | Contrat de sortie déterministe (voir §3) |
| `judge` | object \| null | `null` | Validation sémantique par un second modèle (voir §4) |

**`terminal`** court-circuite l'orchestrateur : la sortie part verbatim à
l'utilisateur, à condition que l'outil terminal soit le *seul* appelé du tour et
*sans erreur*. C'est aussi ce qui rend la validation étanche, une sortie
invalide devient une erreur, donc le court-circuit se désactive, donc elle ne
peut pas partir.

**`vision`** : si un rôle le déclare, l'orchestrateur ne reçoit pas l'image et
délègue « en aveugle ». Si le tour ne porte aucune image, les rôles vision sont
masqués de la liste d'outils.

### Bloc `llm_config` (imbriqué dans `roles[]`)

Surcharge, pour ce rôle seulement, deux champs du modèle. Remplacement **en
bloc**, pas fusion clé par clé.

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `max_tokens` | int \| null | `null` | Remplace le `max_tokens` du modèle pour ce rôle |
| `params` | object \| null | `null` | Remplace **entièrement** les `params` du modèle pour ce rôle |

```json
{
  "name": "reformulate",
  "description": "Reformule un texte. Utilise cet outil pour réécrire un passage.",
  "llm": "GPT-OSS-120B",
  "system": "Tu reformules le texte fourni. Renvoie uniquement le texte reformulé.",
  "terminal": true
}
```

---

## 3. `output` — contrat de sortie (imbriqué dans un rôle)

Validateurs déterministes appliqués à la sortie du rôle, avec réparation locale.

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `non_empty` | bool | `true` | Rejette une sortie vide |
| `schema` | object \| null | `null` | JSON Schema que la sortie doit respecter (alias interne : `json_schema`) |
| `max_chars` | int \| null | `null` | Plafond de longueur |
| `must_match` | string \| null | `null` | Motif regex que la sortie **doit** contenir |
| `must_not_match` | string \| null | `null` | Motif regex que la sortie **ne doit pas** contenir |
| `repair_attempts` | int | `1` | Réécritures locales en cas d'échec (`0` = pas de réparation) |
| `on_failure` | `error` \| `passthrough` | `error` | Échec définitif : `error` remonte une erreur (désactive le court-circuit terminal) ; `passthrough` journalise et laisse passer |

La clé s'écrit **`schema`** dans le JSON (le nom interne `json_schema` évite une
collision avec un attribut réservé de Pydantic).

```json
"output": {
  "schema": { "type": "object", "required": ["objet", "corps"] },
  "repair_attempts": 1,
  "on_failure": "error"
}
```

---

## 4. `judge` — validation sémantique (imbriqué dans un rôle)

Un second modèle note la sortie au regard de critères. Le juge n'apparaît jamais
dans la liste d'outils : sa convocation appartient à l'orchestrateur, pas au
modèle jugé.

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `llm` | string | **requis** | Id du modèle qui juge (doit exister dans `llm[]`) |
| `criteria` | string \| array | **requis** | Un critère unique (chaîne) ou une liste de critères nommés (voir ci-dessous) |
| `min_score` | float | `0.7` | Seuil d'acceptation. **N'agit que sur la forme chaîne** |
| `sample_rate` | float | `1.0` | Fraction des appels jugés (`0.1` = 10 %) |
| `blocking` | bool | `false` | **Forme chaîne uniquement.** `false` = mesure sans bloquer ; `true` = refuse sous le seuil |
| `repair_attempts` | int | `1` | Réécritures après refus. N'a d'effet que si un critère bloque |
| `on_failure` | `error` \| `passthrough` | `error` | Après épuisement des réécritures |

**`criteria` a deux formes.**

- **Chaîne** : un critère unique et anonyme, qui reprend les `min_score` et
  `blocking` du bloc.
- **Liste** : des critères nommés, chacun avec son seuil et sa conséquence. Les
  N critères sont notés en **un seul appel**. Dans ce cas, `min_score` et
  `blocking` du bloc sont ignorés (chaque critère porte les siens).

### Bloc `criteria[]` (forme liste)

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `name` | string | **requis** | Nom du critère. Sert de clé pour rattacher son verdict. Doit être unique dans le juge |
| `rule` | string | **requis** | Ce que le critère vérifie, en langage naturel |
| `min_score` | float | `0.7` | Seuil d'acceptation de ce critère |
| `blocking` | bool | `false` | `true` : un score sous le seuil refuse la sortie et déclenche une réécriture |

**`blocking` est par critère**, et c'est l'intérêt du format liste : un montant
inventé doit empêcher l'envoi (`blocking: true`), un ton familier doit seulement
se mesurer (`blocking: false`). Au-delà de 5 critères, un avertissement rappelle
qu'un juge dilue son attention (deux rôles valent mieux qu'un rôle surchargé).

```json
"judge": {
  "llm": "SONNET",
  "criteria": [
    { "name": "engagements", "rule": "Aucun montant ou délai absent du devis.",
      "min_score": 0.8, "blocking": true },
    { "name": "ton", "rule": "Vouvoiement, ton professionnel.",
      "min_score": 0.6, "blocking": false }
  ],
  "sample_rate": 1.0
}
```

---

## 5. `mcp[]` — serveurs d'outils externes

Chaque entrée déclare un serveur MCP. Un serveur injoignable est journalisé et
ignoré : les autres se connectent normalement.

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `name` | string | **requis** | Nom du serveur (préfixe des outils qu'il expose) |
| `transport` | `stdio` \| `http` \| `sse` | `stdio` | Mode de communication |
| `command` | string \| null | `null` | Commande à lancer. **Requis en `stdio`** |
| `args` | array de string | `[]` | Arguments de la commande (stdio) |
| `env` | object | `{}` | Variables d'environnement du sous-processus (stdio) |
| `url` | string \| null | `null` | Endpoint. **Requis en `http` et `sse`** |

En `stdio`, une commande `python` est résolue vers l'interpréteur courant
(`sys.executable`), pour garantir le même environnement virtuel que l'agent.

```json
{ "name": "math", "transport": "stdio", "command": "python",
  "args": ["-m", "loom_ia.mcp_servers.math_server"] }
```

---

## 6. `memory` — persistance des conversations

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `backend` | `memory` \| `json` \| `firestore` | `memory` | RAM (volatile), un fichier JSON par session, ou Firestore |
| `path` | string \| null | `null` | Répertoire des fichiers de session (backend `json`) |
| `collection` | string | `loom_sessions` | Collection Firestore |
| `project` | string \| null | `null` | Projet GCP (Firestore ; `null` = projet par défaut) |
| `compact_over_tokens` | int \| null | `null` | Seuil de compaction de l'historique. `null` = désactivé |
| `compact_keep_last` | int | `6` | Tours laissés intacts en fin d'historique |
| `compact_llm` | string \| null | `null` | Modèle qui résume. `null` = celui de l'orchestrateur |
| `compact_max_tokens` | int | `1024` | Plafond de génération du résumé |

Le backend `firestore` est accepté par la validation mais **non encore
implémenté** : le sélectionner lève une erreur au démarrage.

La **compaction** résume les tours anciens au-delà du seuil et réécrit la
session, c'est un levier de coût avant d'être un levier de capacité, car le
coût d'un prompt croît avec l'historique bien avant de menacer la fenêtre.

```json
"memory": { "backend": "json", "path": "log/memory",
  "compact_over_tokens": 12000, "compact_keep_last": 6, "compact_llm": "HAIKU" }
```

---

## 7. `usage` — comptabilité des tokens

Cumul de consommation par session, distinct de la mémoire conversationnelle.

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `backend` | `memory` \| `json` | `memory` | Cumul en RAM ou persistant sur disque |
| `path` | string \| null | `null` | Répertoire des cumuls (**requis si `backend: "json"`**) |
| `report` | bool | `true` | Affiche un rapport de consommation en fin de run |

---

## 8. `budget` — plafonds de consommation

Tous les plafonds sont facultatifs (`null` = pas de limite).

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `max_tokens_run` | int \| null | `null` | Plafond de tokens sur un run |
| `max_cost_run` | float \| null | `null` | Plafond de coût sur un run, en dollars |
| `max_calls_run` | int \| null | `null` | Plafond d'appels LLM sur un run |
| `max_tokens_session` | int \| null | `null` | Plafond de tokens cumulés sur une session |
| `max_cost_session` | float \| null | `null` | Plafond de coût cumulé sur une session |
| `on_exceed` | `finish` \| `raise` \| `warn` | `finish` | Au dépassement : forcer une réponse finale, lever une exception, ou seulement avertir |

Un plafond de session avec `usage.backend: "memory"` est remis à zéro à chaque
redémarrage, un avertissement le signale au démarrage. `on_exceed: "finish"`
sort par la même porte que `max_iterations` : un dernier appel forcé, jamais une
seconde voie de sortie.

```json
"budget": { "max_cost_run": 0.05, "on_exceed": "warn" }
```

---

## 9. `tools` — garde-fous d'exécution

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `timeout` | float \| null | `30.0` | Timeout par outil, en secondes. `null` = aucune limite |
| `validate_arguments` | bool | `true` | Valide les arguments choisis par le LLM contre l'`input_schema` avant l'appel |

Sans `timeout`, un serveur MCP qui pend fait durer le run indéfiniment. Sans
`validate_arguments`, le schéma n'est que déclaratif : du texte issu du LLM
atteint le code métier sans contrôle.

---

## 10. `metrics` — flux d'événements

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `enabled` | bool | `false` | Active l'écriture des événements |
| `file` | string | `log/metrics.jsonl` | Fichier JSONL de destination |
| `buffer_size` | int | `20` | Nombre d'événements tamponnés avant écriture disque |

Quatre types d'événements (`llm`, `tool`, `validation`, `run`) en JSONL plat,
chargeable dans DuckDB ou pandas. L'observabilité est opt-in : coût nul quand
`enabled` est `false`.

---

## 11. `logging` — journalisation

| Clé | Type | Défaut | Description |
|---|---|---|---|
| `level` | `DEBUG`…`CRITICAL` | `INFO` | Niveau de log |
| `file` | string \| null | `log/agent.log` | Fichier de log. `null` = pas de fichier |
| `json` | bool | `false` | Sérialisation JSON (alias interne : `json_logs`). Utile pour Cloud Logging |
| `console` | bool | `false` | Écho des logs à la console |
| `log_response` | bool | `false` | Journalise chaque échange LLM complet (base64 des images tronqué) |

La clé s'écrit **`json`** dans le JSON. Les secrets ne fuitent jamais : le sink
fichier force l'absence de valeurs de variables locales dans les traces.

Pour une démonstration, mettre `console: false` : les réponses de l'agent ne se
noient plus dans le détail des échanges, que le fichier conserve.

---

## 12. Chemins relatifs

Les chemins de fichiers (`logging.file`, `memory.path`, `usage.path`,
`metrics.file`) sont résolus **relativement au dossier du `settings.json`** s'ils
ne sont pas absolus. Le dépôt reste donc portable : `"log/agent.log"` pointe au
bon endroit quel que soit le répertoire d'exécution.

---

## 13. Règles de validation au démarrage

Le chargement échoue (ou avertit) dans ces cas :

| Situation | Effet |
|---|---|
| Clé inconnue dans un bloc | **erreur** (`extra: forbid`) |
| Aucun LLM déclaré | **erreur** |
| `roles[].llm` inexistant | **erreur** (message listant les ids disponibles) |
| `description` absente hors `main` | **erreur** |
| Noms de rôles en double | **erreur** |
| `judge.llm` inexistant | **erreur** |
| `judge.criteria` liste vide, ou noms en double | **erreur** |
| MCP `stdio` sans `command`, ou `http`/`sse` sans `url` | **erreur** |
| `usage.backend: "json"` sans `path` | **erreur** |
| `memory.compact_llm` inexistant | **erreur** |
| Clé d'API absente | **erreur** (message nommant la variable attendue) |
| Juge notant son propre modèle | avertissement |
| Juge bloquant avec `sample_rate < 1` | avertissement |
| Plus de 5 critères de juge | avertissement |
| Plafond de session avec cumul en RAM | avertissement |

---

## 14. Fichier minimal

```json
{
  "llm": [
    {
      "id": "MAIN",
      "provider": "anthropic",
      "url": "https://api.anthropic.com",
      "model": "claude-haiku-4-5-20251001",
      "api_keyname": "ANTHROPIC_API_KEY"
    }
  ],
  "roles": [
    { "name": "main", "llm": "MAIN" }
  ]
}
```

Tout le reste prend ses valeurs par défaut : mémoire en RAM, aucun plafond,
métriques désactivées, logs en `INFO` dans `log/agent.log`.

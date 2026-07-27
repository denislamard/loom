# loom-ia — documentation technique

> Harness d'orchestration d'agents IA en Python. Un LLM principal reçoit une
> demande, décide seul quels outils appeler, fonctions Python, serveurs MCP ou
> **d'autres LLM spécialisés**, les exécute en parallèle, et boucle jusqu'à
> répondre. Ajouter un modèle, un agent spécialisé ou un outil se fait en
> éditant un fichier de configuration, sans écrire de code.

---

## 1. En dix lignes

Un agent conversationnel outillé, multi-modèles et multimodal, dont toute la
composition tient dans un `settings.json`. L'idée directrice est unique et se
décline partout : **tout est un outil**. L'orchestrateur ne voit qu'une seule
forme (un nom, une description, un schéma JSON), derrière laquelle cohabitent
du code Python, des serveurs distants et d'autres modèles de langage. Il ne sait
jamais lequel des trois il appelle.

Au-dessus de ce noyau, quatre garanties de production, ajoutées sans alourdir la
boucle : la consommation de tokens est comptée et plafonnée, la sortie des rôles
est validée puis réparée, l'exécution des outils est bornée dans le temps, et
chaque étape émet un événement mesurable.

- **~5 900 lignes** de source, **271 tests**, **8 dépendances directes**
- Python ≥ 3.14, `async` de bout en bout, typage strict
- 3 classes de base à comprendre : `LLMProvider`, `Tool`, `MemoryStore`

---

## 2. Le modèle mental

```
                       ┌─────────────────────────────┐
   run(prompt) ───────▶│           Agent             │
                       │   orchestre la boucle       │
                       └──┬──────────┬──────────┬─────┘
              generate()  │          │ gather() │  load / append
            ┌─────────────┘          │          └──────────────┐
            ▼                        ▼                          ▼
     ┌────────────┐          ┌──────────────┐          ┌──────────────┐
     │ LLMProvider│          │  Registre    │          │  MemoryStore │
     │ (main)     │          │  d'outils    │          │  (session)   │
     └────────────┘          └──────┬───────┘          └──────────────┘
                                    │
                 ┌──────────────────┼──────────────────┐
                 ▼                  ▼                   ▼
         ┌──────────────┐  ┌──────────────┐   ┌──────────────┐
         │ FunctionTool │  │   MCPTool    │   │   LLMTool    │
         │ code Python  │  │ serveur MCP  │   │ autre LLM    │
         └──────────────┘  └──────────────┘   └──────┬───────┘
                                                     │
                                          contrat + juge éventuels
```

Le point à retenir : `LLMTool` fait d'un **rôle** un **outil**. C'est ce qui
rend le système multi-agents sans framework multi-agents. Un agent spécialisé
(classification, vision, rédaction) se déclare exactement comme un outil de
calcul, par quelques lignes de JSON.

---

## 3. Le cycle d'un appel

`agent.run(prompt, images, session_id)` déroule toujours la même séquence.

1. **Chargement.** L'historique de la session est lu depuis le `MemoryStore`.
2. **Boucle.** À chaque tour, l'orchestrateur reçoit le prompt système, les
   messages et la liste des outils. Il répond soit par du texte,
   soit par une ou plusieurs demandes d'outils.
3. **Exécution parallèle.** Les outils d'un même tour partent ensemble via
   `asyncio.gather`. Chacun est borné par un timeout et ses arguments sont
   validés contre son schéma avant l'appel.
4. **Réinjection.** Les résultats sont ajoutés à l'historique, et la boucle
   reprend, jusqu'à une réponse, un rôle terminal, ou l'épuisement du budget.
5. **Persistance.** Seul le delta produit pendant le run est écrit, après
   assainissement.

Trois sorties possibles, jamais une quatrième :

- **réponse naturelle** : le modèle a fini de raisonner et répond ;
- **court-circuit terminal** : un rôle marqué `terminal` a produit la réponse,
  renvoyée telle quelle (voir §5.2) ;
- **sortie forcée** : le budget d'itérations ou de coût est épuisé alors que le
  modèle réclame encore un outil : un dernier appel avec `tool_choice="none"`
  force une réponse textuelle.

L'agent ne rend jamais `None`, et un outil qui lève n'interrompt pas la boucle :
l'exception devient un résultat d'erreur que le modèle peut lire et corriger.

---

## 4. Les trois natures d'outil

L'orchestrateur manipule une forme unique :

```json
{ "name": "...", "description": "...", "input_schema": { ... } }
```

Derrière elle, trois implémentations sans rapport les unes avec les autres.

| Outil | Ce qui s'exécute réellement |
|---|---|
| `FunctionTool` | une fonction Python (synchrone ou asynchrone) : requête SQL, appel d'API, calcul |
| `MCPTool` | un appel distant à un serveur MCP, découvert au démarrage (stdio, HTTP, SSE) |
| `LLMTool` | **un autre LLM**, avec son propre modèle, son prompt système et, éventuellement, un contrat de sortie et un juge |

La `description` est ce qui dicte **quand** l'orchestrateur appelle l'outil :
c'est le seul levier de routage, et il vit dans la configuration.

---

## 5. Les rôles

Une liste `roles` dans `settings.json`. Le rôle nommé `main` est
l'orchestrateur ; **tous les autres deviennent automatiquement des outils**
exposés à celui-ci.

```json
{
  "name": "reformulate",
  "description": "Reformule un texte pour l'améliorer. Utilise cet outil pour réécrire un passage.",
  "llm": "GPT-OSS-120B",
  "system": "Tu reformules le texte fourni. Renvoie uniquement le texte reformulé.",
  "terminal": true
}
```

| Champ | Rôle |
|---|---|
| `name` | nom de l'outil vu par l'orchestrateur |
| `description` | dicte **quand** l'appeler — obligatoire hors `main` |
| `llm` | id du modèle qui porte le rôle |
| `system` | prompt système propre au rôle |
| `input_schema` | schéma d'entrée ; par défaut un champ texte `input` |
| `vision` | le rôle reçoit les images du tour courant |
| `terminal` | la sortie du rôle **est** la réponse finale |
| `output` | contrat de sortie (voir §7) |
| `judge` | validation sémantique (voir §7) |
| `llm_config` | surcharges du modèle propres à ce rôle |

### 5.1 Délégation vision « en aveugle »

Si un rôle déclare `vision: true`, l'orchestrateur **ne reçoit pas l'image**. Il
reçoit à sa place une mention l'invitant à déléguer. L'image n'est donc ni
envoyée ni analysée deux fois. Et si le tour ne porte aucune image, les rôles
vision sont **masqués** de la liste d'outils : l'orchestrateur ne peut pas
appeler un outil qu'il serait incapable de servir, ce qui évite un aller-retour
d'erreur.

### 5.2 Rôle terminal

Problème résolu : un spécialiste produit une sortie soignée (un JSON, une
traduction), l'orchestrateur la reçoit comme résultat… et la réécrit à sa sauce.
Le travail est perdu.

`terminal: true` renvoie la sortie **verbatim** à l'utilisateur, sans repasser
par l'orchestrateur. La subtilité tient dans la garde : le court-circuit ne
s'applique que si l'outil terminal est le **seul** appelé du tour, et **sans
erreur**. S'il a été demandé en parallèle d'un autre outil, l'orchestrateur
garde la main pour composer une réponse à partir de tous les résultats.

Cette garde est aussi ce qui rend la validation étanche (§7) : une sortie
invalide devient un résultat d'erreur, donc le court-circuit se désactive, donc
elle ne peut pas partir telle quelle.

---

## 6. La couche modèles

### 6.1 Un registre qui se remplit tout seul

```python
class LLMProvider(ABC):
    provider: ClassVar[str] = ""
    _registry: ClassVar[dict[str, type[LLMProvider]]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.provider:
            LLMProvider._registry[cls.provider] = cls
```

Toute sous-classe qui déclare un attribut `provider` s'inscrit au registre à
l'import. `LLMProvider.from_config()` dispatche ensuite sur la bonne classe.
**Ajouter un fournisseur = créer un fichier** : il n'y a aucune table centrale à
modifier.

### 6.2 Ce que le provider absorbe

La méthode publique `generate()` porte toute la logique partagée, repli du
prompt système, retry à *backoff* exponentiel, contrôle de fenêtre de contexte,
comptabilisation des tokens, émission de métrique. Les sous-classes n'ont que
quatre points à implémenter : l'appel API brut, les erreurs justifiant un retry,
la construction de l'historique d'outils, et le format d'image.

Le reste du code n'a jamais à connaître les divergences entre APIs. Le provider
les encapsule intégralement :

| | Anthropic | OpenAI |
|---|---|---|
| Prompt système | paramètre dédié | message `role: "system"` |
| Forçage d'outil | `"any"` | `"required"` |
| Arguments reçus | dict natif | **chaîne JSON à parser** |
| Résultats d'outils | 1 message groupant tout | 1 message par résultat |
| Cache de tokens | exclu de `input_tokens` | inclus dans `prompt_tokens` |

Cette dernière ligne est celle qui, non traitée, rendrait deux fournisseurs
incomparables. Le composant `usage` la normalise (§8).

### 6.3 Images

Le type d'une image est déduit de ses *magic bytes*, jamais de son extension :
un `.png` contenant du JPEG est correctement typé, un fichier arbitraire renommé
est rejeté avant d'atteindre l'API. La taille est contrôlée par `stat()` **avant**
la lecture, un fichier trop gros n'est jamais chargé en mémoire pour être
aussitôt refusé.

---

## 7. Fiabilité de la sortie

Deux niveaux, volontairement séparés : l'un déterministe et gratuit, l'autre
sémantique et payant.

### 7.1 Le contrat (`output`)

Un ensemble de validateurs déterministes appliqués à la sortie d'un rôle : JSON
Schema, longueur, motifs. En cas d'échec, le rôle **rejoue localement** — le
spécialiste voit sa propre sortie fautive et le diagnostic, et se corrige en un
appel.

```json
"output": {
  "schema": { "type": "object", "required": ["objet", "corps"] },
  "repair_attempts": 1,
  "on_failure": "error"
}
```

La réparation est locale par choix économique : renvoyer une sortie invalide à
l'orchestrateur lui coûterait un tour complet, raisonnement, re-décision
d'outil, pour un problème de format qu'un spécialiste corrige seul.

`on_failure: "error"` fait remonter un échec définitif comme un résultat
d'erreur. Combiné à la garde du rôle terminal (§5.2), cela signifie qu'**une
sortie invalide ne peut jamais partir verbatim** — sans une ligne de plus dans
la boucle.

### 7.2 Le juge (`judge`)

Ce que le schéma ne peut pas voir : une extraction bien typée dont les valeurs
sont inventées, une relance qui promet un délai absent du devis. Un second
modèle note la sortie au regard de critères.

```json
"judge": {
  "llm": "SONNET",
  "criteria": [
    { "name": "engagements", "rule": "Aucun montant ou délai absent du devis.",
      "min_score": 0.8, "blocking": true },
    { "name": "ton", "rule": "Vouvoiement, ton professionnel.",
      "min_score": 0.6, "blocking": false }
  ],
  "sample_rate": 1.0,
  "repair_attempts": 1
}
```

Trois propriétés structurent son usage.

- **`blocking` est par critère.** Un montant inventé doit empêcher l'envoi ; un
  ton familier doit seulement se mesurer. Un score unique obligerait à choisir
  entre les deux.
- **N critères, un seul appel.** Des juges séparés multiplieraient le coût par
  le nombre de règles ; noter plusieurs critères sur un même texte ne demande
  qu'une lecture.
- **Par défaut, le juge mesure sans bloquer.** Un juge bloquant double la
  latence perçue et ajoute un point de défaillance non déterministe sur le
  chemin critique : à réserver aux rôles dont la sortie part sans relecture
  humaine.

Quand un critère bloquant refuse, le **spécialiste** réécrit — celui qui porte
le prompt système du rôle, avec le rappel de la règle et du motif, puis la
sortie repasse par le contrat avant d'être re-jugée. Le juge n'échoue jamais
bruyamment : un modèle en panne rend un verdict neutre plutôt que de faire
tomber une réponse correcte.

Un juge n'est **pas** un rôle : il n'apparaît jamais dans la liste d'outils. Sa
convocation appartient à l'orchestrateur déterministe, pas au modèle, qui
l'oublierait précisément là où il est le plus sûr de lui.

---

## 8. Coût et budget

Le composant `usage` compte les tokens de chaque appel et applique les tarifs
déclarés dans la configuration.

```
coût = (input × p_in + output × p_out
        + cache_write × p_cw + cache_read × p_cr) / 1e6
```

Points structurants :

- **Le coût est calculé par appel**, avec les tarifs du modèle qui a fait cet
  appel. On ne peut pas le recalculer depuis les totaux, puisque plusieurs
  modèles cohabitent dans un même run.
- **Les tarifs vivent dans `settings.json`**, en dollars par million de tokens.
  Une grille qui change se corrige en une ligne, sans release.
- **La consommation est ventilée par rôle ET par modèle.** C'est ce qui répond à
  « quelle étape coûte cher » et « ce rôle mérite-t-il encore ce modèle ».
- **Le budget sort par la même porte que `max_iterations`**, un dernier appel
  forcé. Jamais de seconde voie de sortie.

Un modèle sans tarif déclaré coûte 0 sans erreur : un modèle local n'a pas de
grille. La contrepartie est qu'un oubli de tarif ne plante pas, il se lit comme
un coût nul.

---

## 9. Mémoire et persistance

`MemoryStore` est un `Protocol` de cinq méthodes asynchrones. Deux backends sont
opérationnels : RAM et fichier JSON par session (écriture atomique, verrou par
session). Un backend Firestore est déclaré dans la configuration mais pas encore
implémenté.

### 9.1 L'assainissement

Avant écriture, trois transformations dans un ordre qui compte :

```python
strip_thinking(strip_media(to_jsonable(messages)))
```

`to_jsonable` d'abord, car l'historique mêle des dicts et des objets SDK bruts —
sans normalisation, les deux nettoyages suivants ne reconnaîtraient rien.
`strip_media` remplace les images par un placeholder textuel : ni mégaoctets de
base64 stockés, ni image réexpédiée à chaque tour. `strip_thinking` retire le
raisonnement d'un tour terminé.

Contrainte critique : ce nettoyage ne s'applique **qu'à la persistance**. Pendant
la boucle, le bloc de raisonnement du tour courant doit rester intact, l'API
Anthropic l'exige lors de la résolution d'un appel d'outil.

### 9.2 Compaction

Au-delà d'un seuil de tokens, les tours les plus anciens sont résumés par un LLM
dédié et réécrits dans le stockage. Le coût d'un prompt croît linéairement avec
l'historique dès le troisième tour, bien avant que la fenêtre de contexte ne
soit menacée : c'est un levier de **coût** avant d'être un levier de capacité.
Les derniers tours restent intacts, et un résumé n'est jamais re-résumé.

---

## 10. Observabilité

Chaque étape émet un événement — `llm`, `tool`, `validation`, `run` — en JSONL
plat, chargeable tel quel dans DuckDB ou pandas.

Ce flux est distinct des logs applicatifs, par nature : ceux-ci mêlent prose et
données et changent de format au gré des refactos. Un flux d'événements typés se
requête directement et survit aux changements de niveau de log. L'événement
`run` porte la ventilation par rôle et par modèle ; les événements `validation`
portent un verdict par critère, ce qui permet de suivre quel critère dérive dans
le temps.

Les échanges LLM complets sont journalisés à part, avec le base64 des images
tronqué : un log de session multimodale reste lisible et exploitable pour du
débogage de prompt. Les secrets ne fuitent jamais dans les logs (le sink fichier
force `diagnose=False`).

---

## 11. Configuration

Deux fichiers : `settings.json` (rôles, modèles, serveurs MCP, mémoire, budget,
métriques, logs) et `.env` (uniquement les clés d'API).

**Validation stricte.** Les modèles de configuration sont en `extra: forbid` :
une faute de frappe dans le JSON échoue au démarrage, pas en production. Des
validateurs métier complètent, transport MCP cohérent, rôles uniques, `llm`
référencé existant, critères de juge sans doublon.

**Priorité des sources.** Arguments explicites > variables d'environnement >
`.env` > `settings.json`. Le déploiement conteneurisé prime naturellement sur le
fichier versionné.

**Clés d'API.** Chaque modèle déclare le **nom** de sa variable
d'environnement, jamais sa valeur. La clé est résolue en `SecretStr`, masquée
dans toute représentation, et absente en cas d'erreur nomme précisément la
variable attendue.

**Point d'extension `params`.** Passé tel quel à l'API, il absorbe les
nouveautés (`temperature`, `thinking`, `top_p`) sans qu'aucune ligne de Python
ne les connaisse. Les champs structurels écrasent toujours `params` : impossible
de casser l'appel par configuration.

---

## 12. La configuration de référence

**Quatre modèles**, deux formats d'API, quatre fournisseurs :

| Id | Modèle | Fenêtre | Cache explicite |
|---|---|---|---|
| `M3_MAIN` | MiniMax-M3 | 512 K | non (cache auto de l'endpoint) |
| `HAIKU` | claude-haiku-4-5 | 200 K | activé |
| `SONNET` | claude-sonnet-4-6 | 200 K | non |
| `GPT-OSS-120B` | openai/gpt-oss-120b | 128 K | non |

**Sept rôles**, dont six exposés comme outils :

| Rôle | Modèle | Particularités |
|---|---|---|
| `main` | M3_MAIN | orchestrateur |
| `classify_document` | M3_MAIN | classification en `enum` |
| `describe_image` | HAIKU | vision |
| `to_json` | HAIKU | terminal, contrat |
| `etat_des_lieux` | HAIKU | vision, terminal, contrat + juge |
| `reformulate` | GPT-OSS-120B | terminal |
| `rediger_relance` | HAIKU | terminal, contrat + juge bloquant |

Deux serveurs MCP de démonstration en stdio : `time` et `math`.

---

## 13. Prise en main

### Installation

```bash
uv sync
```

### Agent minimal

```python
import asyncio
from loom_ia import Agent

async def main() -> None:
    async with Agent("/chemin/du/projet") as agent:
        print(await agent.run(
            "Reformule ce texte : … et dis-moi combien font 64 × 64",
            session_id="session-1",
        ))

asyncio.run(main())
```

### Ajouter un agent spécialisé — sans code

```json
{
  "name": "translate_en",
  "description": "Traduit un texte en anglais. Utilise cet outil pour toute demande de traduction vers l'anglais.",
  "llm": "HAIKU",
  "system": "Traduis en anglais. Renvoie uniquement la traduction.",
  "terminal": true
}
```

### Ajouter un outil Python

```python
from loom_ia.tools.function_tool import FunctionTool

search = FunctionTool(
    name="search_clients",
    description="Recherche un client par nom dans la base.",
    input_schema={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    fn=ma_requete_async,
)

async with Agent(PROJECT, tools=[search]) as agent:
    ...
```

### Ajouter un fournisseur LLM

Créer une classe héritant de `LLMProvider`, déclarer `provider = "mon_service"`,
implémenter l'appel brut, les erreurs à réessayer, la construction de
l'historique d'outils (et le format d'image si vision). L'enregistrement est
automatique.

### Découvrir par l'exemple

`src/main.py` est une vitrine de sept scénarios, chacun mettant en lumière une
capacité :

```bash
uv run python -m src.main        # le menu
uv run python -m src.main 4      # un scénario
uv run python -m src.main all    # la série complète
```

---

## 14. Tester et évaluer

**271 tests**, aucun réseau requis — les `Protocol` rendent chaque contrat
doublable en quelques lignes.

```bash
uv run pytest -q
```

En complément des tests unitaires, `evals/runner.py` rejoue un jeu de cas dorés
en JSONL et vérifie schéma, sous-chaînes, motifs, égalité JSON, latence, coût et
juge sémantique. Il distingue trois états (réussi, échoué, ignoré) et signale
l'instabilité d'un rôle non déterministe via `--repeat`.

```bash
uv run python -m evals.runner --cases evals/cases.jsonl --repeat 3
```

---

## 15. Ce qu'il faut retenir

- **Une forme d'outil unique** cache trois natures : code, serveur distant, LLM.
  C'est le pivot de toute l'architecture.
- **La configuration décide de tout** : modèles, rôles, contrats, juges, budget,
  métriques. Un agent spécialisé s'ajoute en zéro ligne de code.
- **La sortie des rôles est étanche** : contrat déterministe puis juge
  sémantique, avec réparation locale, et une garde qui empêche une sortie
  invalide de partir.
- **Rien n'est deviné en production** : les tokens sont comptés, l'exécution est
  bornée, chaque étape est mesurée. Les décisions d'optimisation se prennent sur
  des chiffres, pas sur des intuitions.

# loom-ia

Un harness pour construire des agents IA en Python. Vous envoyez une demande, un
modèle principal décide seul quels outils appeler, les lance en parallèle, et
boucle jusqu'à produire sa réponse.

L'idée tient en trois mots. **Tout est un outil.** Le modèle qui orchestre ne
voit jamais qu'une seule forme, un nom, une description et un schéma JSON.
Derrière cette forme il peut y avoir du code Python, un serveur MCP distant ou
un autre modèle spécialisé. Il ne fait pas la différence. C'est ce qui permet de
monter un système multi agents en éditant un fichier de configuration, sans
écrire de code.

## En trente secondes

```python
import asyncio
from loom_ia import Agent

async def main() -> None:
    async with Agent("/chemin/du/projet") as agent:
        print(await agent.run(
            "Reformule ce mot d'accueil pour qu'il soit plus chaleureux, "
            "et dis-moi combien font 47*89.",
            session_id="demo",
        ))

asyncio.run(main())
```

Ce seul appel déclenche deux choses en même temps. Un rôle de reformulation
porté par un modèle rapide, et un outil de multiplication servi par un serveur
MCP. L'orchestrateur récupère les deux résultats et compose la réponse finale.
Vous n'avez écrit aucune ligne d'orchestration.

## L'architecture en un schéma

```mermaid
flowchart TD
    USER["run(prompt, images, session_id)"]
    AGENT["Agent<br/>boucle agentique<br/>arguments validés et timeout par outil"]
    MAIN["LLMProvider du rôle main<br/>retry, fenêtre de contexte, usage normalisé"]

    USER --> AGENT
    AGENT <-->|generate| MAIN
    AGENT -->|asyncio.gather| TOOLS

    subgraph TOOLS["Registre d'outils, une forme unique vue par l'orchestrateur"]
        direction LR
        FT["FunctionTool<br/>code Python"]
        MT["MCPTool<br/>serveur MCP"]
        LT["LLMTool<br/>rôle spécialisé"]
    end

    MT --> SRV["Serveurs MCP<br/>stdio, http, sse"]
    LT --> PROV["LLMProvider du rôle<br/>son propre prompt système"]
    LT --> VALID

    subgraph VALID["Fiabilité de la sortie d'un rôle"]
        direction LR
        CTR["Contrat<br/>schéma, longueur, motifs<br/>réparation locale"]
        JUGE["Juge<br/>critères notés de 0 à 1<br/>bloquant ou simple mesure"]
        CTR --> JUGE
    end

    AGENT --> MEM["MemoryStore<br/>historique assaini, compaction"]
    AGENT --> USG["UsageLedger et Budget<br/>coût par modèle et par rôle"]
    AGENT --> MET["Metrics<br/>événements JSONL"]

    CFG["settings.json et .env"] -.->|tout est construit au démarrage| AGENT
```

Le point à retenir est la boîte du milieu. Les trois natures d'outil sortent du
même moule, donc l'orchestrateur ne sait jamais laquelle il appelle. C'est
`LLMTool` qui transforme un rôle en outil, et c'est ce qui rend le système multi
agents sans framework multi agents.

Le reste vit en périphérie de la boucle. Mémoire, comptabilité et métriques ne
ralentissent pas le chemin critique, et le contrat comme le juge ne se
déclenchent que sur les rôles qui les déclarent.

## Le cycle d'un run

1. `run()` charge l'historique de la session et la consommation déjà cumulée.
2. Le modèle principal reçoit le prompt et la liste des outils disponibles.
3. S'il demande des outils, ils partent tous ensemble dans un `asyncio.gather`,
   chacun avec ses arguments validés et son propre timeout.
4. Les résultats retournent dans l'historique, et la boucle repart.
5. Dès que le modèle répond sans demander d'outil, la boucle s'arrête.
6. La consommation est enregistrée, les nouveaux tours sont persistés, les
   événements de mesure sont écrits.

Deux filets protègent cette boucle. `max_iterations` borne le nombre de tours,
et le budget peut couper avant. Dans les deux cas la sortie se fait par la même
porte, un dernier appel qui interdit les outils et force une réponse textuelle.
L'agent ne rend jamais `None`.

## Les composants

### `Agent`

Le chef d'orchestre, dans `src/loom_ia/agent.py`. Il construit les providers,
connecte les serveurs MCP, agrège le registre d'outils, puis fait tourner la
boucle. Il porte aussi les garde fous d'exécution. Arguments validés contre le
schéma de l'outil avant l'appel, timeout par outil, résultat tronqué au delà de
50 000 caractères pour qu'un outil bavard ne remplisse pas le contexte ni la
mémoire.

Une subtilité utile en production. Quand le tour ne porte aucune image, les
rôles de vision sont masqués de la liste d'outils. Sans ce filtre, l'agent
appelle le rôle, récupère « appelé sans image », puis refait un tour pour dire
« envoyez une photo ». Deux itérations et six secondes pour rien.

### `LLMProvider`

La couche modèles, dans `src/loom_ia/llm/`. Une classe de base abstraite et deux
implémentations, `AnthropicProvider` et `OpenAIProvider`. Comme la plupart des
fournisseurs exposent l'un de ces deux formats, changer d'endpoint revient
souvent à changer une URL dans le JSON. MiniMax, Together, vLLM et Ollama
passent par là.

Le registre se remplit tout seul. Une sous classe qui déclare
`provider = "mon_format"` est automatiquement connue de la fabrique, via
`__init_subclass__`. Ajouter un fournisseur, c'est créer un fichier.

La classe de base absorbe ce qui est commun. Le retry avec backoff exponentiel
plafonné et jitter, la fusion des surcharges d'appel d'un rôle avec les valeurs
du modèle, la normalisation de la consommation entre fournisseurs, la
vérification que le prompt tient dans la fenêtre de contexte avant l'appel, et
l'émission d'un événement de mesure. Chaque provider n'écrit que ce qui lui est
propre, l'appel API et le format des tours d'outils.

### Les trois natures d'outil

Toutes exposent la même interface `Tool`, donc le modèle principal les traite à
l'identique.

| Classe | Ce qu'il y a derrière | Cas d'usage |
|---|---|---|
| `FunctionTool` | une fonction Python, sync ou async | requête base, calcul, appel d'API maison |
| `MCPTool` | un serveur MCP, en stdio, http ou sse | outils partagés, écosystème existant |
| `LLMTool` | un autre modèle avec son propre prompt système | classification, vision, traduction, rédaction |

Une fonction synchrone est déportée dans un thread, sinon elle bloquerait la
boucle asyncio et les autres outils du même tour perdraient leur parallélisme.

### Les rôles

Un rôle est une entrée de la liste `roles` dans `settings.json`. Le rôle `main`
désigne l'orchestrateur. Tous les autres deviennent des `LLMTool` exposés à
l'orchestrateur, et leur `description` lui dit quand les appeler.

```json
{
  "name": "translate_en",
  "description": "Traduit un texte en anglais. Utilise cet outil pour toute demande de traduction vers l'anglais.",
  "llm": "HAIKU",
  "system": "Traduis en anglais. Renvoie uniquement la traduction.",
  "terminal": true
}
```

Trois options changent beaucoup de choses.

**`vision`** fait recevoir au rôle les images jointes à `run()`. Si un rôle de
vision existe, l'orchestrateur ne reçoit pas l'image lui même, il délègue en
aveugle. Cela évite de payer deux fois l'analyse.

**`terminal`** renvoie la sortie du rôle telle quelle à l'utilisateur, sans
repasser par l'orchestrateur qui la reformulerait. Le court circuit ne
s'applique que si c'est le seul outil appelé ce tour là, sinon les autres
résultats seraient perdus.

**`llm_config`** surcharge `max_tokens` et `params` pour ce rôle seulement. Deux
rôles peuvent donc partager le même modèle avec des réglages différents, une
extraction à température 0 et de la prose à 0.7.

### Fiabilité de la sortie

Deux niveaux, volontairement séparés, dans `src/loom_ia/validation/`.

Le **contrat** (`output`) est déterministe et gratuit. JSON Schema, longueur
maximale, motifs autorisés ou interdits. En cas d'écart, le rôle rejoue en
conversation avec sa propre sortie fautive et le diagnostic, ce qui corrige
bien mieux qu'un simple « recommence ». La réparation est locale au rôle,
puisque remonter une erreur de format à l'orchestrateur lui coûterait un tour
complet.

Le **juge** (`judge`) est sémantique et payant. Un second modèle note la sortie
critère par critère, en un seul appel. Il voit ce qu'un schéma ne peut pas voir,
une extraction bien typée dont les valeurs sont inventées, un état des lieux qui
affirme « bon état » sur un mur flou. Chaque critère porte son propre seuil et
son propre drapeau `blocking`, ce qui permet de bloquer sur un montant inventé
tout en se contentant de mesurer le ton. Par défaut le juge mesure sans bloquer,
et `sample_rate` permet de n'en juger qu'une fraction.

Quand une sortie reste invalide, l'exception devient un résultat d'outil en
erreur. Le court circuit `terminal` étant conditionné à l'absence d'erreur, une
sortie invalide est structurellement incapable de partir verbatim à
l'utilisateur.

### Coût et budget

Dans `src/loom_ia/usage/`. Chaque appel est mesuré et normalisé, parce que les
fournisseurs ne comptent pas la même chose. Anthropic exclut le cache de
`input_tokens` là où OpenAI l'inclut dans `prompt_tokens`, donc la valeur est
corrigée avant d'entrer dans les totaux.

Le registre du run est porté par une `ContextVar`, ce qui évite de faire
descendre un accumulateur dans toutes les signatures, et garantit que deux
`run()` concurrents ne mélangent jamais leurs compteurs. Il ventile par modèle
et par rôle, deux questions différentes. Combien me coûte cet endpoint, et
quelle étape de mon agent est chère.

Les tarifs vivent dans la configuration et jamais en dur, parce que les grilles
changent plus vite que les releases et qu'un endpoint compatible n'a pas le prix
du modèle d'origine.

Les plafonds sont optionnels et cumulables, par run et par session. La politique
compte plus que le plafond. `finish` force une réponse dégradée mais réelle,
`raise` interrompt le run, `warn` mesure sans appliquer.

### Mémoire

Dans `src/loom_ia/memory/`. Deux backends livrés, volatile en RAM ou un fichier
JSON par session avec écriture atomique. Le contrat est un `Protocol` minimal,
donc brancher Firestore ou Redis ne demande aucun héritage.

Le point important est l'assainissement avant stockage. Les images deviennent un
court texte, le raisonnement des tours terminés est retiré, et les tours d'outils
sont aplatis en trace textuelle.

```
[outil multiply(a=64, b=64) → 4096]
```

L'historique stocké redevient donc une simple alternance de messages `user` et
`assistant`. Changer le modèle du rôle `main` ne casse aucune session existante,
alors qu'un historique au format Anthropic serait rejeté par OpenAI et
inversement.

Au delà d'un seuil, la compaction résume les tours les plus anciens et réécrit
la session. Le modèle qui résume est configurable, un petit modèle suffit et
divise le coût de l'opération. Les derniers tours restent intacts, puisqu'ils
portent le contexte immédiat.

### Observabilité

Dans `src/loom_ia/observability/`. Un flux d'événements JSONL, distinct des
logs. Une ligne par fait mesuré, à plat, chargeable telle quelle dans DuckDB ou
pandas. Quatre familles d'événements, `llm`, `tool`, `validation` et `run`, avec
`run_id`, `session_id`, rôle, latence, tokens, coût et motif d'arrêt.

Les logs applicatifs restent gérés par loguru, avec rotation, interception des
loggers du SDK et un mode JSON pour Cloud Logging.

### Configuration

Tout passe par un `settings.json` validé par pydantic, plus un `.env` qui ne
contient que les clés d'API. Les clés inconnues sont refusées au démarrage, y
compris à la racine du fichier, donc une faute de frappe échoue tout de suite au
lieu d'être ignorée en silence.

Plusieurs validations arrivent aussi au démarrage sous forme d'avertissements.
Un juge qui utilise le même modèle que le rôle qu'il évalue, un juge bloquant
échantillonné qui laisse passer la majorité des sorties, un plafond de session
sans persistance qui repart à zéro à chaque déploiement.

## Démarrer

```bash
uv sync
uv run python -m src.main
```

Le dossier de configuration est lu depuis `LOOM_PROJECT`, sinon le répertoire
courant. Le script d'exemple envoie une demande, affiche le rapport de
consommation, et sort en code 1 si un seul modèle a répondu. Autrement dit il
échoue quand la délégation n'a pas eu lieu, ce qu'un simple `print` ne montrerait
pas.

Un `settings.json` minimal ne contient que deux listes.

```json
{
  "llm":   [ { "id": "MAIN", "provider": "anthropic",
              "url": "https://api.anthropic.com",
              "model": "claude-haiku-4-5-20251001",
              "api_keyname": "ANTHROPIC_API_KEY" } ],
  "roles": [ { "name": "main", "llm": "MAIN" } ]
}
```

Le `settings.json` du dépôt va beaucoup plus loin et sert de référence. Quatre
modèles chez trois fournisseurs, sept rôles dont deux de vision, deux serveurs
MCP, mémoire et compteurs sur disque, contrats, juge et métriques activées.

## Ajouter quelque chose

| Vous voulez | Vous faites |
|---|---|
| un agent spécialisé | une entrée dans `roles`, zéro ligne de code |
| un modèle | une entrée dans `llm` |
| un outil MCP | une entrée dans `mcp` |
| un outil Python | une instance de `FunctionTool` passée à `Agent(tools=[...])` |
| un fournisseur LLM | un fichier qui hérite de `LLMProvider` |

## Tester et évaluer

```bash
uv run pytest                              # 271 tests, aucun accès réseau
uv run python -m evals.runner --repeat 3   # évaluation sur cas dorés
```

Les tests tournent tous hors ligne, sur des doubles de providers. L'évaluation
fait tourner de vrais appels sur un jeu de cas dorés, avec assertions de schéma,
de motif, de latence et de coût, plus un juge sémantique optionnel. Le but n'est
pas d'atteindre 100 %, mais d'avoir un chiffre stable qui bouge quand vous
touchez un prompt système. `--repeat 3` sert à repérer les rôles non
déterministes, un cas qui passe deux fois sur trois est marqué instable.

## Le dépôt

```
src/loom_ia/
  agent.py             la boucle agentique et les garde fous d'exécution
  llm/                 la couche modèles, base abstraite et deux providers
  tools/               les trois natures d'outil et le client MCP
  memory/              persistance de session, assainissement, compaction
  usage/               mesure, tarification, registre, plafonds
  validation/          contrat structurel et juge sémantique
  observability/       flux d'événements JSONL
  utils/               configuration pydantic et logging
  mcp_servers/         deux petits serveurs MCP d'exemple
evals/                 runner d'évaluation et cas dorés
tests/                 271 tests, sans réseau
settings.json          la configuration de référence
```

## En bref

| | |
|---|---|
| Langage | Python 3.12 minimum, développé sur 3.14, `async` de bout en bout |
| Lignes de source | environ 5 800, plus 4 200 de tests |
| Dépendances directes | 8 |
| Classes de base à comprendre | 3, `LLMProvider`, `Tool`, `MemoryStore` |
| Natures d'outil | 3, Python, MCP, modèle spécialisé |
| Formats d'API | 2, donc tout endpoint compatible |
| Code pour ajouter un agent spécialisé | 0 ligne |

## Documentation

**[Documentation technique](DOC_TECHNIQUE.md)** détaille le fonctionnement
interne, la boucle, les rôles, la couche modèles, la validation, le coût, la
mémoire et l'observabilité.

**[Référence `settings.json`](SETTINGS_REFERENCE.md)** liste toutes les clés de
configuration bloc par bloc, avec types, valeurs par défaut et règles de
validation, ainsi que le chapitre sur le `.env`.

## L'auteur

Je m'appelle **Denis Lamard**, développeur freelance spécialisé dans les
systèmes agentiques, sous le nom App-Novative. Vingt ans de développement, dont
trois consacrés à concevoir et mettre en production des agents IA et des
traitements automatisés par LLM.

loom-ia n'est pas un projet de laboratoire. C'est le socle que j'utilise dans
les projets que mes clients me confient, et il évolue au fil des missions. La
plupart des choix décrits plus haut, le budget qui coupe avant la facture,
l'historique rendu portable entre fournisseurs, le juge qui mesure au lieu de
bloquer, viennent de problèmes rencontrés en production et pas d'une intention
de design.

C'est aussi ma façon de travailler. Un agent qui marche une fois, c'est une
démo. Le vôtre devra fonctionner mille fois.

[![Site](https://img.shields.io/badge/site-denislamard.github.io-0b7285?style=flat-square&logo=githubpages&logoColor=white)](https://denislamard.github.io/)
[![GitHub](https://img.shields.io/badge/github-denislamard-24292f?style=flat-square&logo=github&logoColor=white)](https://github.com/denislamard)
[![Contact](https://img.shields.io/badge/contact-lamard.denis%40gmail.com-c92a2a?style=flat-square&logo=gmail&logoColor=white)](mailto:lamard.denis@gmail.com)
[![Disponibilité](https://img.shields.io/badge/disponible-septembre%202026-2b8a3e?style=flat-square)](https://denislamard.github.io/)

Le détail de ce que je fais est sur mon site, le code sur GitHub. Si vous avez un
agent à mettre en production, écrivez-moi. Remote ou Île-de-France.

## Licence

**GNU Affero General Public License v3.0**, © 2026 App-Novative.

L'AGPL est une licence copyleft fort. Quiconque utilise ce logiciel, **y compris
à travers un service réseau**, doit rendre disponible le code source complet de
sa version, modifications comprises. C'est ce qui la distingue de la GPL et ce
qui empêche un tiers d'exploiter une version dérivée sans la republier.

Le texte complet est dans [LICENSE](LICENSE), et [LICENSING.md](LICENSING.md)
explique la mise en place. Pour un usage propriétaire sans obligation de
publication, une licence commerciale distincte peut être négociée auprès
d'App-Novative.

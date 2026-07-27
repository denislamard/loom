# loom-ia

> Harness d'orchestration d'agents IA en Python. Un modèle principal reçoit une
> demande, décide seul quels outils appeler — fonctions Python, serveurs MCP ou
> **d'autres modèles spécialisés**, les exécute en parallèle, et boucle
> jusqu'à répondre. Tout se compose dans un fichier de configuration, sans
> écrire de code.

---

## L'idée en une phrase

Un agent conversationnel outillé, multi-modèles et multimodal, dont le principe
tient en trois mots : **tout est un outil**. L'orchestrateur ne voit qu'une
seule forme — un nom, une description, un schéma. Derrière elle, indifféremment,
du code Python, un serveur distant ou un autre modèle de langage. Ajouter un
agent spécialisé, c'est écrire quelques lignes de JSON.

## Ce qu'il fait

- **Orchestre plusieurs modèles.** Un modèle puissant pilote, des modèles
  rapides et bon marché exécutent les sous-tâches. Chacun est choisi par rôle.
- **Exécute les outils en parallèle**, avec un timeout par outil et une
  validation des arguments avant l'appel.
- **Vérifie ce qu'il produit.** La sortie d'un rôle peut être contrôlée par un
  contrat (schéma, longueur, motifs) puis par un juge sémantique, avec
  réparation automatique en cas d'écart.
- **Compte et plafonne les coûts.** Chaque appel est mesuré, ventilé par rôle et
  par modèle, et peut être soumis à un budget.
- **Se souvient.** L'historique est persistant par session, compacté au-delà
  d'un seuil pour maîtriser le coût.
- **Se mesure.** Chaque étape émet un événement JSONL exploitable pour décider
  sur des chiffres plutôt que sur des intuitions.

## À quoi ça ressemble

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

Cet appel déclenche à lui seul un rôle de reformulation **et** un outil de
calcul, en parallèle, puis une synthèse par l'orchestrateur — sans une ligne de
code applicative pour l'orchestration.

## Ajouter un agent spécialisé, sans code

```json
{
  "name": "translate_en",
  "description": "Traduit un texte en anglais. Utilise cet outil pour toute demande de traduction vers l'anglais.",
  "llm": "HAIKU",
  "system": "Traduis en anglais. Renvoie uniquement la traduction.",
  "terminal": true
}
```

La `description` suffit à l'orchestrateur pour savoir quand l'appeler.

## Démarrer

```bash
uv sync
uv run python -m src.main        # une vitrine de 7 scénarios commentés
uv run python -m src.main 4      # un scénario précis
```

Il faut un `settings.json` (les modèles, les rôles, les outils) et un `.env`
(uniquement les clés d'API). Un fichier minimal ne contient que deux listes :

```json
{
  "llm":   [ { "id": "MAIN", "provider": "anthropic",
              "url": "https://api.anthropic.com",
              "model": "claude-haiku-4-5-20251001",
              "api_keyname": "ANTHROPIC_API_KEY" } ],
  "roles": [ { "name": "main", "llm": "MAIN" } ]
}
```

## En bref

| | |
|---|---|
| Langage | Python ≥ 3.14, `async` de bout en bout, typage strict |
| Dépendances directes | 8 |
| Classes de base à comprendre | 3 (`LLMProvider`, `Tool`, `MemoryStore`) |
| Types d'outils | 3 (Python, MCP, LLM spécialisé) |
| Fournisseurs LLM | 2 formats d'API (tout endpoint compatible) |
| Tests | 271, sans réseau |
| Code pour ajouter un agent spécialisé | 0 ligne |

## Documentation

- **[Documentation technique](DOC_TECHNIQUE.md)**. Comment le harness
  fonctionne : la boucle agentique, les trois natures d'outil, les rôles, la
  couche modèles, la validation, le coût, la mémoire, l'observabilité.
- **[Référence `settings.json`](SETTINGS_REFERENCE.md)**. Toutes les clés de
  configuration, bloc par bloc, avec types, valeurs par défaut et règles de
  validation. Inclut le chapitre sur le `.env` et les clés d'API.

## Licence

**GNU Affero General Public License v3.0** © 2026 App-Novative.

L'AGPL est une licence copyleft fort : quiconque utilise ce logiciel, **y
compris à travers un service réseau (SaaS)**, doit rendre disponible le code
source complet de sa version, modifications comprises. C'est ce qui la
distingue de la GPL et ce qui empêche un tiers d'exploiter une version
dérivée sans la republier.

Voir le fichier [LICENSE](LICENSE) pour le texte complet. Pour un usage
propriétaire sans obligation de publication, une licence commerciale distincte
peut être négociée auprès d'App-Novative.

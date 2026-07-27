# Mise en place de la licence AGPL-3.0

Trois gestes, dans cet ordre.

## 1. Le fichier LICENSE (obligatoire)

Le `LICENSE` livré n'est qu'un **marqueur** : il porte la notice d'application,
pas le texte de la licence. Remplace-le par le texte officiel intégral :

```bash
curl -o LICENSE https://www.gnu.org/licenses/agpl-3.0.txt
```

Le texte de l'AGPL ne doit **jamais** être modifié — toute altération lui fait
perdre sa valeur. La personnalisation (nom du logiciel, année, titulaire) se
fait uniquement dans la notice en tête de fichier et dans le README, pas dans le
corps de la licence.

## 2. L'en-tête dans chaque fichier source (recommandé par la FSF)

La Free Software Foundation recommande une notice en tête de chaque `.py`. Le
texte est dans `AGPL_HEADER.txt`. Pose-le en commentaire au début de chaque
fichier, par exemple :

```bash
# À adapter : ajoute le préfixe "# " devant chaque ligne de AGPL_HEADER.txt
# et insère le bloc en tête de chaque source, sous le shebang éventuel.
```

Ce n'est pas strictement obligatoire — le `LICENSE` à la racine suffit
juridiquement — mais c'est ce qui protège un fichier isolé, extrait du dépôt.

## 3. Déclarer la licence dans pyproject.toml

```toml
[project]
license = "AGPL-3.0-or-later"     # ou "AGPL-3.0-only" pour figer la version
```

L'identifiant SPDX `AGPL-3.0-or-later` autorise tes utilisateurs à suivre les
versions futures de la licence ; `AGPL-3.0-only` les fige sur la v3. Le premier
est le choix courant.

## Points de vigilance

- **Compatibilité des dépendances.** Tes dépendances actuelles (`anthropic`,
  `openai`, `mcp`, `pydantic`, `loguru`, `jsonschema`, `python-dotenv`) sont en
  licences permissives (MIT/Apache/BSD), toutes compatibles AGPL. Vérifie ce
  point avant d'ajouter une dépendance sous licence copyleft incompatible.
- **Double licence.** L'AGPL n'empêche pas de vendre une licence commerciale en
  parallèle : tu détiens le copyright, tu peux concéder d'autres termes à qui le
  souhaite. C'est le modèle « open-core » — communauté en AGPL, clients
  professionnels sous licence commerciale.
- **Contributions externes.** Si tu acceptes un jour des contributions, un
  accord de contribution (CLA) te permet de garder la faculté de relicencier.
  Sans lui, chaque contributeur conserve son copyright et tu perds la double
  licence.

Ceci n'est pas un conseil juridique. Pour un actif central, une relecture par un
avocat en propriété intellectuelle reste recommandée.

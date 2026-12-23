# Analyse des réponses ouvertes d'enquêtes en français

Cet outil lit les réponses ouvertes d'une enquête (export Kobo, CSV ou Excel), attribue à chacune un thème et un sentiment, puis produit une synthèse avec verbatims.

*NLP pipeline for open-ended survey responses in French: topic coding, sentiment analysis, privacy masking, and an honest look at what happens when a model leaves its training domain.*

![Réponses par thème et par sentiment](resultats/themes_sentiment.png)

## Le problème

Les questions ouvertes sont souvent les plus riches d'une enquête, et les moins exploitées : les coder à la main prend des jours. Un codage automatique fait gagner du temps, à condition de savoir où il se trompe.

## Méthode

- **Sentiment** : modèle TF-IDF et régression logistique, appris sur 160 000 avis réels en français (Allociné).
- **Thème** : lexique métier de six thèmes (eau, santé, école, routes, revenus, gouvernance), comparé à un modèle appris.
- **Zone d'incertitude** : quand le modèle hésite, la réponse est marquée « incertain » et renvoyée à une relecture humaine.
- **Protection des données** : les numéros de téléphone et les courriels sont masqués.

## Résultats

| Sentiment | Exactitude |
|---|---:|
| Sur 20 000 avis de films jamais vus | **94,6 %** |
| Sur 120 réponses d'enquête, sans adaptation | **72,5 %** |
| Sur ces mêmes réponses, hors cas incertains (74 % des réponses) | **84,3 %** |

**Ce qu'il faut retenir :** un modèle excellent sur son domaine perd 22 points sur un autre. Il penche aussi vers le négatif sur les réponses d'enquête : les 120 réponses comptent autant de positives que de négatives, mais il en classe 57 négatives, 32 positives et 31 incertaines. Le score affiché par un modèle ne vaut que pour des textes comparables à ceux de son apprentissage.

| Thème, sur 120 réponses | Exactitude |
|---|---:|
| Lexique métier | **81,7 %** |
| Modèle appris (validation croisée) | **60,8 %** |

Avec si peu d'exemples, un lexique construit par un connaisseur du domaine fait mieux qu'un modèle appris.

## Utilisation

```bash
pip install -r requirements.txt

# 1. Récupérer les avis Allociné et entraîner le modèle (environ 2 minutes)
git clone --depth 1 https://github.com/TheophileBlard/french-sentiment-analysis-with-bert
tar xjf french-sentiment-analysis-with-bert/allocine_dataset/data.tar.bz2
python src/sentiment.py data

# 2. Analyser un fichier
python src/rapport.py donnees/reponses_demo.csv --colonne reponse

python src/evaluer.py      # recalcule les scores sur les 120 réponses
python -m pytest           # tests
```

## Limites

- Les 120 réponses de démonstration sont **fictives**, écrites et codées pour ce projet. Les scores sur de vraies réponses de terrain seront sans doute plus bas.
- Le lexique et ces réponses ont été écrits pour le même projet, ce qui avantage le lexique.
- Une réponse ne reçoit qu'un seul thème, même si elle en aborde plusieurs.
- Les noms de personnes ne sont pas masqués automatiquement.

## Données

[Allociné](https://github.com/TheophileBlard/french-sentiment-analysis-with-bert), Théophile Blard, 2020, licence MIT. Les avis ne sont pas recopiés dans ce dépôt.

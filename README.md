# Extraction de triplets RDF depuis du texte français

Pipeline Python qui transforme un texte en langage naturel (français en priorité) en **graphe de connaissances RDF** (Turtle + visualisation SVG), à partir de spaCy, de règles symboliques et de vecteurs de mots.

Le graphe produit utilise le vocabulaire [Schema.org](https://schema.org/) (`schema:Person`, `schema:Place`, `schema:Organization`, `schema:name`, `schema:jobTitle`, `schema:worksFor`…) et un espace de noms local `ex:` (`http://projetextract.org/`) pour les ressources et les prédicats extraits.

## Sommaire

- [Principe](#principe)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Fonctionnement détaillé](#fonctionnement-détaillé)
- [Évaluation](#évaluation)
- [Exemple de sortie](#exemple-de-sortie)
- [Limites connues](#limites-connues)

## Principe

```
Texte brut
   │  nettoyage (main.py)
   ▼
Annotation spaCy + EntityRuler + lemmes CamemBERT   (Transform_Text_Bruit.py)
   │
   ▼
Extraction : entités, rôles, localisations, SVO     (Rdf.py)
   │
   ▼
Construction du graphe RDF + garde-fous de typage   (main.py)
   │
   ├──► graph_ameliore.ttl          (sérialisation Turtle)
   └──► graph_rdf_ameliore.svg      (visualisation Graphviz, vis.py)
```

## Structure du projet

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée. Nettoie le texte, lance l'annotation et l'extraction, construit le graphe RDF, le sérialise et le visualise. |
| `Transform_Text_Bruit.py` | Choix automatique du modèle spaCy selon la langue (`langdetect`), ajout d'un `EntityRuler` (gazetteer `patterns.jsonl`), lemmes contextuels via `fr_dep_news_trf` (CamemBERT) stockés dans l'extension `token._.ctx_lemma`. |
| `Rdf.py` | Classe `ExtracteurTripletsRDF_ML` : entités typées, normalisation des noms de personnes, co-occurrences personne/lieu, rôles et nationalités (patterns + similarité cosinus), relations Sujet-Verbe-Objet. |
| `pattern.py` | Génère `patterns.jsonl` depuis Wikidata (villes, musées, instituts de recherche français) pour enrichir le NER. |
| `vis.py` | Visualisation du graphe RDF avec Graphviz (SVG, PDF ou PNG). |
| `eval_rdf.py` | Évaluation du graphe prédit contre un graphe de référence (`ground_truth.ttl`) : couverture, accuracy des types, matrice de confusion, précision/rappel/F1 par classe. |
| `patterns.jsonl` | Gazetteer (généré par `pattern.py`) au format spaCy `EntityRuler`. |
| `ground_truth.ttl` | Graphe de référence (gold) pour l'évaluation. |
| `graph.ttl`, `graph_ameliore.ttl` | Graphes produits (version initiale / version améliorée). |
| `graph_rdf`, `graph_rdf_ameliore.svg` | Visualisations générées. |
| `requirements.txt` | Dépendances Python. |

## Installation

### 1. Dépendances Python

```bash
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Modèles spaCy

```bash
python -m spacy download fr_core_news_lg     # NER + vecteurs (français)
python -m spacy download en_core_web_lg      # anglais (optionnel)
python -m spacy download fr_dep_news_trf     # lemmes contextuels CamemBERT (optionnel)
```

> Si `fr_dep_news_trf` n'est pas installé, le pipeline continue : `ctx_lemma` reste à `None` et les lemmes spaCy classiques sont utilisés.

### 3. Graphviz (binaire système)

Le paquet Python `graphviz` nécessite l'exécutable Graphviz :

```bash
sudo apt install graphviz        # Debian/Ubuntu
brew install graphviz            # macOS
choco install graphviz           # Windows
```

## Utilisation

### 1. (Optionnel) Générer le gazetteer Wikidata

Avant de lancer `pattern.py`, remplace l'adresse de contact dans le `User-Agent` par la tienne (exigé par la politique d'usage de Wikidata).

```bash
python pattern.py
```

Cela écrase `patterns.jsonl` avec :
- des villes françaises (`LOC`),
- des musées français (`LOC`),
- des instituts de recherche français (`ORG`).

### 2. Lancer l'extraction

```bash
python main.py
```

Le texte à analyser est défini dans le bloc `if __name__ == "__main__":` de `main.py` (variable `texte`). Modifie-la pour traiter ton propre texte. Le script produit :

- `graph_ameliore.ttl` : le graphe RDF au format Turtle,
- `graph_rdf_ameliore.svg` : sa visualisation.

### 3. Évaluer

```bash
python eval_rdf.py
```

Par défaut, le script compare `ground_truth.ttl` à `graph_final.ttl`. Renomme ton graphe de sortie en `graph_final.ttl`, ou modifie la variable `pred_path` en bas de `eval_rdf.py`.

## Fonctionnement détaillé

### Annotation (`Transform_Text_Bruit.py`)

1. Détection de la langue (`langdetect`) puis choix du modèle (`fr_core_news_lg` ou `en_core_web_lg`, repli sur le français si la confiance est inférieure à 0,7).
2. Ajout d'un `EntityRuler` avant le NER, avec `overwrite_ents=True`, alimenté par `patterns.jsonl`.
3. Pour le français, un second passage avec `fr_dep_news_trf` donne des lemmes plus fiables, alignés sur le document principal par offsets de caractères.

### Extraction (`Rdf.py`)

- **Entités typées** : regroupées par label (`PER`, `LOC`, `GPE`, `ORG`…).
- **Normalisation des personnes** : « Hugo » est rattaché à « Victor Hugo » quand un nom est inclus dans un autre.
- **Localisations** : une personne et un lieu présents dans la même phrase sont associés.
- **Rôles et nationalités** : expressions régulières + similarité cosinus entre le vecteur du token et un vecteur moyen de professions / nationalités de référence (seuils 0,45 et 0,50). Détection de motifs « travaille chez », « rejoint l'équipe ».
- **Relations SVO** : sujets/objets via les dépendances syntaxiques, résolution simple des pronoms (`il`, `elle`) vers la dernière personne mentionnée, filtrage des verbes trop génériques (`être`, `avoir`, `faire`…) et des valeurs/codes.

### Construction du graphe (`main.py`)

Plusieurs garde-fous limitent les erreurs de typage :

- **Personnes** : un score de confiance (`score_confiance_personne`) décide entre `schema:Person` (score ≥ 2) et `schema:Thing`. Il pénalise les acronymes, les mots isolés, les chaînes contenant des chiffres, et favorise les formes « Prénom Nom » et les titres (Dr, Pr…).
- **Lieux** : si la chaîne ressemble à une valeur ou un code (chiffres, unités, très courte), la ressource est typée `schema:Thing` au lieu de `schema:Place`.
- **Organisations** : typées `schema:Organization` si le nom comporte au moins deux mots ou ressemble à un acronyme (3 à 6 majuscules), sinon `schema:Thing`.
- **Prédicats** : le lemme du verbe devient un prédicat `ex:<verbe>` avec un `rdfs:label`. Quelques normalisations : « vit » + lieu → `vivre`, « présente » → `présenter`. Un verbe « travailler » vers une organisation ajoute aussi `schema:worksFor`.
- **Identifiants** : les noms sont nettoyés (accents, apostrophes, espaces → `_`) pour former des URI valides `ex:Victor_Hugo`.

## Évaluation

`eval_rdf.py` compare les ressources `ex:` communes entre le graphe de référence et le graphe prédit :

- **Couverture** : entités du gold retrouvées (rappel), entités prédites présentes dans le gold (précision), listes des entités manquantes et en trop.
- **Accuracy des types** : sur les entités communes, avec une priorité de typage du plus spécifique au plus général (`Drug`, `MedicalCondition`, `Hospital`… puis `Person`, `Organization`, `Country`, `Place`, `Thing`).
- **Matrice de confusion** et **précision / rappel / F1 par classe**, avec moyenne macro.

Un avertissement s'affiche si moins de 50 % des entités du gold sont comparées, car l'accuracy n'est alors pas représentative.

## Exemple de sortie

Pour une phrase comme « Karim Benali vit à Bordeaux », le graphe contient notamment :

```turtle
@prefix ex: <http://projetextract.org/> .
@prefix schema: <http://schema.org/> .

ex:Karim_Benali a schema:Person ;
    schema:name "Karim Benali" ;
    ex:associeA ex:Bordeaux ;
    ex:vivre ex:Bordeaux .

ex:Bordeaux a schema:Place ;
    schema:name "Bordeaux" .
```

## Limites connues

- Le texte analysé est codé en dur dans `main.py` (pas de CLI ni de lecture de fichier).
- Les prédicats `ex:` sont des lemmes de verbes bruts, sans alignement sur une ontologie.
- La résolution de pronoms est heuristique (dernière personne dans les 140 caractères précédents).
- Les listes de professions/nationalités des expressions régulières de `Rdf.py` sont restreintes.
- `eval_rdf.py` attend `graph_final.ttl` alors que `main.py` écrit `graph_ameliore.ttl`.
- `spacy-lefff` figure dans `requirements.txt` mais n'est pas utilisé dans le code actuel ; `numpy` est requis par `Rdf.py` et arrive via `scikit-learn`.
- Les listes de types de `eval_rdf.py` sont étendues au domaine médical, alors que l'exemple fourni est littéraire.

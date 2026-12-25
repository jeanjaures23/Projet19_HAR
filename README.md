# Projet 19 — Reconnaissance des activités humaines (PAMAP2)

**Rééchantillonnage, synchronisation et filtrage de signaux multicapteurs.**

Ce projet étudie comment trois prétraitements (rééchantillonnage, synchronisation et filtrage) influencent la précision et le coût de la reconnaissance d'activités physiques. Les données viennent de capteurs portés sur le corps (dataset [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)).

Auteurs : PARE Ikey et YAMEOGO Jean Jaurès. Université Internationale de Rabat (UIR), 2026–2027.

## Installation

Il faut Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
```

Téléchargez ensuite le dataset PAMAP2 depuis l'UCI Machine Learning Repository et décompressez-le dans `data/`. Le dossier `data/PAMAP2_Dataset/Protocol/` doit contenir les fichiers `subject101.dat` à `subject109.dat`.

## Utilisation

### Entraîner le modèle

```bash
python main.py
```

Ce script exécute tout le pipeline :

1. chargement des sujets d'entraînement ;
2. prétraitement ;
3. extraction des caractéristiques ;
4. recherche d'hyperparamètres pour cinq modèles, en validation croisée groupée par sujet ;
5. entraînement du meilleur modèle ;
6. sauvegarde dans `models/best_model.pkl`. Le tableau de la recherche est enregistré dans `results/model_selection.csv`.

Pour limiter la recherche à certains modèles :

```bash
python main.py --models random_forest svm
```

### Tester le modèle sur des données jamais vues

```bash
python test.py                      # sujets de test définis dans la configuration (108)
python test.py --file subject108.dat
```

`test.py` fonctionne indépendamment de l'entraînement. Il recharge le modèle sauvegardé, applique exactement le même prétraitement, prédit l'activité de chaque fenêtre de 5,12 s et affiche l'accuracy et le F1 macro.

### Configuration

Tous les réglages se trouvent dans `configs/config.yaml` : chemins, sujets d'entraînement et de test, paramètres du pipeline, modèles et espaces de recherche des hyperparamètres.

## Reproduire l'étude

Chaque script se lance depuis la racine du projet :

| Commande | Rôle | Sortie |
|---|---|---|
| `python -m experiments.explore_data` | Statistiques du dataset, spectres | `results/01_dataset_stats.json`, figures `01_*` |
| `python -m experiments.run_experiments` | 63 configurations de prétraitement en LOSO (≈ 1 h 45 sur 8 cœurs) | `results/experiments.csv` |
| `python -m experiments.illustrations` | Figures sur le repliement, les filtres et la synchronisation | figures `03_*` |
| `python -m experiments.noise_floor` | Variabilité due à la graine aléatoire | `results/05_noise_floor.json` |
| `python -m experiments.feature_importance` | Importance des caractéristiques | `results/06_importance.json` |
| `python -m experiments.model_comparison` | Comparaison des 5 modèles en validation croisée imbriquée | `results/model_comparison*.csv` |
| `python -m experiments.analyze_results` | Figures de résultats, tableaux, tests de Wilcoxon | `results/summary.*`, figures `04_*` |

## Organisation du code

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée de l'entraînement |
| `test.py` | Test et inférence avec le modèle sauvegardé |
| `configs/config.yaml` | Chemins, pipeline, modèles et hyperparamètres |
| `src/data.py` | Lecture des fichiers PAMAP2, description des canaux, cache |
| `src/preprocessing.py` | Synchronisation, filtrage, rééchantillonnage, fenêtrage |
| `src/features.py` | Représentation : 550 caractéristiques temporelles et fréquentielles par fenêtre |
| `src/pipeline.py` | Enchaînement chargement → prétraitement → caractéristiques |
| `src/model.py` | Définition des modèles (régression logistique, k-NN, arbre, SVM, Random Forest) |
| `src/train.py` | Recherche d'hyperparamètres et entraînement |
| `src/evaluate.py` | Métriques, validation Leave-One-Subject-Out, test de Wilcoxon |
| `src/utils.py` | Configuration, chemins, sauvegarde du modèle |
| `experiments/` | Scripts de l'étude comparative |

## Méthode en bref

- **Données** : 8 sujets, 12 activités, 3 centrales inertielles à 100 Hz et la fréquence cardiaque. Le sujet 109 est exclu car il n'a que 1,4 min de données et une seule activité.
- **Pipeline** : grille régulière à 100 Hz et interpolation des valeurs manquantes, puis ré-alignement des capteurs par intercorrélation, filtrage zéro-phase et rééchantillonnage avec filtre anti-repliement. Le signal est enfin découpé en fenêtres de 5,12 s avec 50 % de recouvrement, résumées par 550 caractéristiques (406 sans magnétomètre, pour le modèle final à 25 Hz).
- **Évaluation** : Leave-One-Subject-Out, c'est-à-dire un test toujours fait sur une personne inconnue. Les métriques sont l'accuracy et le F1 macro. La graine aléatoire fait varier le F1 de σ = 0,001, et les écarts sont vérifiés par un test de Wilcoxon apparié.

## Résultats principaux

- **Référence** (100 Hz, sans filtre) : accuracy 93,2 %, F1 macro 0,934 en Leave-One-Subject-Out.
- **Rééchantillonnage** : avec un filtre anti-repliement, le passage à 5 Hz ne coûte rien (F1 0,932), alors qu'il faut 20 fois moins de données. Sans ce filtre, le F1 tombe à 0,922.
- **Synchronisation** : supprimer les fenêtres incomplètes fait chuter le F1 à 0,813. Un décalage jusqu'à 2 s entre capteurs n'a pas d'effet mesurable.
- **Filtrage** : aucun gain significatif. Un passe-bas trop fort (2 Hz) dégrade le résultat (F1 0,926).
- **Modèles** (validation croisée imbriquée, 25 Hz sans magnétomètre) :

| Modèle | F1 moyen ± σ |
|---|---|
| Random Forest | 0,923 ± 0,035 |
| SVM | 0,918 ± 0,041 |
| Régression logistique | 0,913 ± 0,039 |
| k-NN | 0,900 ± 0,042 |
| Arbre de décision | 0,736 ± 0,115 |

- **Modèle final** : `main.py` sélectionne un SVM (C = 10, γ = scale). Sur le sujet 108, jamais vu, il obtient une accuracy de 89,0 % et un F1 de 0,865.

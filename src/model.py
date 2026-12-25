"""Définition des modèles de classification comparés."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Modèles sensibles à l'échelle des caractéristiques : ils reçoivent une standardisation,
# apprise uniquement sur les données d'entraînement de chaque pli (dans le Pipeline).
_SCALED = {"logistic_regression", "knn", "svm"}


def build_model(name: str, params: dict | None = None, seed: int = 0) -> Pipeline:
    """Crée un modèle scikit-learn prêt à être entraîné.

    Args:
        name: ``logistic_regression``, ``knn``, ``decision_tree``, ``svm`` ou ``random_forest``.
        params: hyperparamètres du classifieur (sans préfixe).
        seed: graine des modèles aléatoires.

    Returns:
        Un ``Pipeline`` dont l'étape finale s'appelle ``clf``.
    """
    params = dict(params or {})
    if name == "logistic_regression":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", **params)
    elif name == "knn":
        clf = KNeighborsClassifier(**params)
    elif name == "decision_tree":
        clf = DecisionTreeClassifier(class_weight="balanced", random_state=seed, **params)
    elif name == "svm":
        clf = SVC(kernel="rbf", class_weight="balanced", **params)
    elif name == "random_forest":
        clf = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **params)
    else:
        raise ValueError(f"modèle inconnu : {name}")
    steps = [("scale", StandardScaler())] if name in _SCALED else []
    return Pipeline(steps + [("clf", clf)])


def param_grid(space: dict) -> dict:
    """Préfixe l'espace de recherche du YAML pour l'étape ``clf`` du Pipeline."""
    return {f"clf__{k}": list(v) for k, v in space.items()}


# Random Forest utilisé pour les 63 configurations de prétraitement de l'étude :
# hyperparamètres fixés pour que seul le prétraitement varie d'une configuration à l'autre.
STUDY_MODEL = ("random_forest", {"n_estimators": 100, "min_samples_leaf": 2})

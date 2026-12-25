"""Entraînement : recherche d'hyperparamètres et ajustement du modèle final."""
from __future__ import annotations

import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from .model import build_model, param_grid


def search_hyperparameters(X, y, groups, spaces: dict, cv_folds=3, scoring="f1_macro",
                           n_jobs=-1, seed=0):
    """Grille de recherche pour chaque modèle, en validation croisée groupée par sujet.

    ``GroupKFold`` garantit qu'un même sujet n'est jamais à la fois en apprentissage et en
    validation : le score mesure bien la généralisation à une nouvelle personne.

    Args:
        X, y, groups: caractéristiques, étiquettes et sujet de chaque fenêtre.
        spaces: ``{nom_du_modèle: {hyperparamètre: [valeurs]}}``.

    Returns:
        ``(résumé, meilleur)`` : un DataFrame (une ligne par modèle) et un dictionnaire
        ``{"name", "params", "cv_score"}`` décrivant le meilleur modèle.
    """
    rows = []
    for name, space in spaces.items():
        t0 = time.perf_counter()
        search = GridSearchCV(build_model(name, seed=seed), param_grid(space), scoring=scoring,
                              cv=GroupKFold(n_splits=cv_folds), n_jobs=n_jobs, refit=False)
        search.fit(X, y, groups=groups)
        best = search.best_params_
        rows.append({
            "model": name,
            "cv_score": search.best_score_,
            "best_params": {k.removeprefix("clf__"): v for k, v in best.items()},
            "n_candidates": len(search.cv_results_["params"]),
            "search_time_s": time.perf_counter() - t0,
        })
    summary = pd.DataFrame(rows).sort_values("cv_score", ascending=False, ignore_index=True)
    top = summary.iloc[0]
    return summary, {"name": top["model"], "params": top["best_params"], "cv_score": top["cv_score"]}


def fit_model(name: str, params: dict, X, y, seed=0):
    """Entraîne le modèle ``name`` avec ``params`` sur ``(X, y)`` et le renvoie."""
    model = build_model(name, params, seed)
    model.fit(X, y)
    return model

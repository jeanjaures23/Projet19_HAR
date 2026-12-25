"""Comparaison des modèles en validation croisée imbriquée.

Boucle externe : Leave-One-Subject-Out sur les 8 sujets (score non biaisé).
Boucle interne : grille d'hyperparamètres en GroupKFold sur les 7 sujets d'entraînement
de chaque pli. Le sujet de test ne sert donc jamais au choix des hyperparamètres.

Sorties : results/model_comparison.csv (une ligne par modèle et par pli) et
results/model_comparison_summary.csv.

Usage : python -m experiments.model_comparison [modèle ...]
"""
from __future__ import annotations

import sys
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.pipeline import build_dataset, stack_subjects
from src.preprocessing import PreprocessingConfig
from src.train import fit_model, search_hyperparameters
from src.utils import load_config, project_path


def main(selected):
    cfg = load_config()
    prep = PreprocessingConfig.from_dict(cfg["preprocessing"])
    subjects = cfg["data"]["subjects"]
    search = cfg["search"]
    spaces = {m: s for m, s in search["models"].items() if not selected or m in selected}
    results = build_dataset(subjects, prep, project_path(cfg, "data_dir"), project_path(cfg, "cache_dir"))
    X, y, groups = stack_subjects(results, subjects)

    rows = []
    for test_sid in subjects:
        train = groups != test_sid
        for name, space in spaces.items():
            t0 = time.perf_counter()
            _, best = search_hyperparameters(X[train], y[train], groups[train], {name: space},
                                             search["cv_folds"], search["scoring"], search["n_jobs"],
                                             search["seed"])
            model = fit_model(name, best["params"], X[train], y[train], search["seed"])
            pred = model.predict(X[~train])
            rows.append({"model": name, "test_subject": test_sid, "inner_cv_f1": best["cv_score"],
                         "f1_macro": f1_score(y[~train], pred, average="macro"),
                         "acc": accuracy_score(y[~train], pred), "params": best["params"],
                         "time_s": time.perf_counter() - t0})
            print(f"sujet {test_sid} {name:20s} F1={rows[-1]['f1_macro']:.3f} {best['params']}", flush=True)

    out_dir = project_path(cfg, "results_dir")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "model_comparison.csv", index=False)
    summary = df.groupby("model").agg(f1_mean=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
                                      acc_mean=("acc", "mean"), time_s=("time_s", "sum"))
    summary["most_chosen_params"] = df.groupby("model")["params"].agg(
        lambda p: pd.Series([str(x) for x in p]).mode().iloc[0])
    summary = summary.sort_values("f1_mean", ascending=False)
    summary.to_csv(out_dir / "model_comparison_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main(sys.argv[1:])

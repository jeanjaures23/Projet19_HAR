"""Point d'entrée de l'entraînement.

Charge les sujets d'entraînement, applique le pipeline de prétraitement, compare les
modèles par recherche d'hyperparamètres (validation croisée groupée par sujet), entraîne
le meilleur sur tous les sujets d'entraînement et le sauvegarde.

Usage :
    python main.py [--config configs/config.yaml] [--models random_forest svm ...]
"""
from __future__ import annotations

import argparse
import json

from src.pipeline import build_dataset, stack_subjects
from src.preprocessing import PreprocessingConfig
from src.train import fit_model, search_hyperparameters
from src.utils import load_config, project_path, save_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="fichier de configuration YAML")
    parser.add_argument("--models", nargs="*", default=None,
                        help="restreindre la recherche à certains modèles")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    prep = PreprocessingConfig.from_dict(cfg["preprocessing"])
    subjects = cfg["data"]["train_subjects"]
    search = cfg["search"]
    spaces = {m: s for m, s in search["models"].items() if not args.models or m in args.models}

    print(f"Prétraitement de {len(subjects)} sujets ({prep.fs} Hz, fenêtres de {prep.win_s} s)…")
    results = build_dataset(subjects, prep, project_path(cfg, "data_dir"), project_path(cfg, "cache_dir"))
    X, y, groups = stack_subjects(results, subjects)
    feature_names = results[0][2]
    print(f"{len(y)} fenêtres, {X.shape[1]} caractéristiques")

    print(f"Recherche d'hyperparamètres ({search['cv_folds']} plis groupés par sujet)…")
    summary, best = search_hyperparameters(X, y, groups, spaces, search["cv_folds"],
                                           search["scoring"], search["n_jobs"], search["seed"])
    print(summary[["model", "cv_score", "best_params"]].to_string(index=False))
    results_dir = project_path(cfg, "results_dir")
    results_dir.mkdir(exist_ok=True)
    summary.to_csv(results_dir / "model_selection.csv", index=False)

    print(f"Modèle retenu : {best['name']} {best['params']} (F1 CV = {best['cv_score']:.3f})")
    model = fit_model(best["name"], best["params"], X, y, search["seed"])
    bundle = {
        "model": model,
        "model_name": best["name"],
        "params": best["params"],
        "cv_score": best["cv_score"],
        "preprocessing": cfg["preprocessing"],
        "feature_names": feature_names,
        "train_subjects": subjects,
    }
    path = project_path(cfg, "model_path")
    save_model(bundle, path)
    print(f"Modèle sauvegardé : {path}")
    print(json.dumps({"model": best["name"], "params": best["params"]}, default=str))


if __name__ == "__main__":
    main()

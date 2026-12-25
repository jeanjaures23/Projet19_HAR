"""Test / inférence indépendante du modèle entraîné par ``main.py``.

Recharge ``models/best_model.pkl`` et prédit les activités de sujets jamais vus pendant
l'entraînement (par défaut ``data.test_subjects`` de la configuration), ou d'un
enregistrement quelconque au format PAMAP2.

Usage :
    python test.py                                   # sujets de test de la configuration
    python test.py --subjects 108
    python test.py --file chemin/vers/subject108.dat
"""
from __future__ import annotations

import argparse
from collections import Counter

from src.data import ACTIVITIES
from src.evaluate import compute_metrics
from src.pipeline import prepare_file, prepare_subject
from src.preprocessing import PreprocessingConfig
from src.utils import load_config, load_model, project_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="fichier de configuration YAML")
    parser.add_argument("--subjects", nargs="*", type=int, default=None, help="sujets à tester")
    parser.add_argument("--file", default=None, help="fichier .dat à classer")
    return parser.parse_args()


def report(name, model, F, labels):
    """Affiche le score et un exemple de prédictions pour un enregistrement."""
    pred = model.predict(F)
    print(f"\n=== {name} : {len(pred)} fenêtres ===")
    if labels.size:  # étiquettes connues : on peut mesurer la précision
        m = compute_metrics(labels, pred)
        print(f"accuracy = {m['acc']:.3f}   F1 macro = {m['f1_macro']:.3f}")
    print("Activités prédites :", ", ".join(f"{ACTIVITIES[a]} ({n})" for a, n in Counter(pred).most_common()))
    print("Exemple (5 premières fenêtres) :")
    for t, p in list(zip(labels, pred))[:5]:
        print(f"  vrai = {ACTIVITIES.get(int(t), t):18s} prédit = {ACTIVITIES[int(p)]}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    bundle = load_model(project_path(cfg, "model_path"))
    model = bundle["model"]
    # Le prétraitement est celui enregistré avec le modèle, pas celui de la configuration :
    # les caractéristiques doivent être calculées exactement comme à l'entraînement.
    prep = PreprocessingConfig.from_dict(bundle["preprocessing"])
    print(f"Modèle : {bundle['model_name']} {bundle['params']}, entraîné sur {bundle['train_subjects']}")

    if args.file:
        F, labels, *_ = prepare_file(args.file, prep)
        report(args.file, model, F, labels)
        return
    subjects = args.subjects or cfg["data"]["test_subjects"]
    for sid in subjects:
        if sid in bundle["train_subjects"]:
            print(f"Attention : le sujet {sid} a servi à l'entraînement.")
        F, labels, *_ = prepare_subject(sid, prep, project_path(cfg, "data_dir"), project_path(cfg, "cache_dir"))
        report(f"sujet {sid}", model, F, labels)


if __name__ == "__main__":
    main()

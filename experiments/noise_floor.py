"""Plancher de bruit : variabilité du F1 due uniquement à la graine du Random Forest.

Toute différence entre deux configurations plus petite que ce plancher n'est pas
interprétable. Sortie : results/05_noise_floor.json.

Usage : python -m experiments.noise_floor
"""
from __future__ import annotations

import json

import numpy as np

from src.evaluate import loso_evaluate
from src.model import STUDY_MODEL, build_model
from src.preprocessing import PreprocessingConfig

from .common import RESULTS_DIR, SUBJECTS, prepare_all

N_SEEDS = 5


def main():
    res = prepare_all(PreprocessingConfig())
    features, labels = [r[0] for r in res], [r[1] for r in res]
    name, params = STUDY_MODEL
    runs = []
    for seed in range(N_SEEDS):
        ev = loso_evaluate(features, labels, SUBJECTS, lambda: build_model(name, params, seed))
        runs.append({"seed": seed, "acc": ev["acc"], "f1_macro": ev["f1_macro"]})
        print(runs[-1], flush=True)
    f1 = [r["f1_macro"] for r in runs]
    summary = {"runs": runs, "f1_mean": float(np.mean(f1)), "f1_std": float(np.std(f1, ddof=1)),
               "f1_range": float(np.ptp(f1))}
    with open(RESULTS_DIR / "05_noise_floor.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(summary)


if __name__ == "__main__":
    main()

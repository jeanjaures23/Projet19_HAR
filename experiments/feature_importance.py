"""Importance des caractéristiques du Random Forest (référence, 8 sujets).

Mesure la part de la décision qui repose sur les corrélations entre capteurs (seules
caractéristiques sensibles à la synchronisation), sur chaque capteur et sur les bandes de
fréquence. Sortie : results/06_importance.json.

Usage : python -m experiments.feature_importance
"""
from __future__ import annotations

import json

import numpy as np

from src.model import build_model
from src.preprocessing import PreprocessingConfig

from .common import RESULTS_DIR, prepare_all


def importance_share(names, importances, predicate):
    """Somme des importances des caractéristiques dont le nom vérifie ``predicate``."""
    return float(sum(v for n, v in zip(names, importances) if predicate(n)))


def main():
    res = prepare_all(PreprocessingConfig())
    X = np.concatenate([r[0] for r in res])
    y = np.concatenate([r[1] for r in res])
    names = res[0][2]
    # 300 arbres : importances plus stables que les 100 arbres de l'étude.
    model = build_model("random_forest", {"n_estimators": 300, "min_samples_leaf": 2}).fit(X, y)
    imp = model.named_steps["clf"].feature_importances_
    share = lambda pred: importance_share(names, imp, pred)  # noqa: E731
    out = {
        "cross_sensor_corr": share(lambda n: n.startswith("corr_")),
        "hand": share(lambda n: n.startswith("hand")),
        "chest": share(lambda n: n.startswith("chest")),
        "ankle": share(lambda n: n.startswith("ankle")),
        "hr": share(lambda n: n.startswith("hr_")),
        "acc": share(lambda n: "_acc_" in n),
        "gyro": share(lambda n: "_gyro_" in n),
        "mag": share(lambda n: "_mag_" in n and "_acc_mag" not in n and "_gyro_mag" not in n),
        "freq_features": share(lambda n: any(k in n for k in ["dom_freq", "spec_", "band_", "energy"])),
        "high_bands_6_20Hz": share(lambda n: "band_6_10" in n or "band_10_20" in n),
        "top20": [(n, float(v)) for n, v in sorted(zip(names, imp), key=lambda t: -t[1])[:20]],
    }
    with open(RESULTS_DIR / "06_importance.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

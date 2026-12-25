"""Expériences comparatives : 63 configurations de prétraitement, évaluées en LOSO.

Le modèle (Random Forest, hyperparamètres fixes) ne change pas d'une configuration à
l'autre : seule l'étape de prétraitement étudiée varie. Les résultats sont ajoutés à
``results/experiments.csv`` ; les configurations déjà présentes sont sautées, ce qui
permet de reprendre un calcul interrompu.

Usage : python -m experiments.run_experiments [groupe ...]
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from src.evaluate import loso_evaluate
from src.model import STUDY_MODEL, build_model
from src.preprocessing import PreprocessingConfig as Prep

from .common import RESULTS_DIR, SUBJECTS, prepare_all

CSV = RESULTS_DIR / "experiments.csv"
SAVE_CONFUSION = {"baseline", "fs10_naive", "fs10_poly", "fs5_poly"}


def configurations():
    """Liste des expériences : ``(nom, groupe, configuration de prétraitement)``."""
    C = [("baseline", "baseline", Prep())]
    for fs in [50, 25, 20, 10, 5]:                                  # A. rééchantillonnage
        for m in ["poly", "naive"]:
            C.append((f"fs{fs}_{m}", "A_resampling", Prep(fs=fs, resample_method=m)))
    for fc in [20, 10, 5, 2]:                                       # B. filtrage
        C.append((f"butter_lp{fc}", "B_filtering", Prep(filt="butter_lp", cutoff=fc)))
    for k in [5, 11]:
        C.append((f"median{k}", "B_filtering", Prep(filt="median", cutoff=k)))
        C.append((f"movavg{k}", "B_filtering", Prep(filt="moving_avg", cutoff=k)))
    C.append(("gravity_split", "B_filtering", Prep(gravity_split=True)))
    C.append(("butter10_gravity", "B_filtering", Prep(filt="butter_lp", cutoff=10, gravity_split=True)))
    for snr in [20, 10, 5]:                                         # B'. robustesse au bruit
        C.append((f"noise{snr}_none", "B_noise", Prep(noise_snr_db=snr)))
        C.append((f"noise{snr}_butter10", "B_noise", Prep(noise_snr_db=snr, filt="butter_lp", cutoff=10)))
        C.append((f"noise{snr}_median5", "B_noise", Prep(noise_snr_db=snr, filt="median", cutoff=5)))
    C.append(("fill_drop", "C_gaps", Prep(fill="drop")))            # C. synchronisation
    C.append(("fill_ffill", "C_gaps", Prep(fill="ffill")))
    C.append(("no_hr", "C_gaps", Prep(use_hr=False)))
    C.append(("resync_raw", "C_desync", Prep(resync=True)))
    for ms in [50, 100, 250, 500, 1000, 2000]:
        C.append((f"desync{ms}", "C_desync", Prep(desync_ms=ms)))
        C.append((f"desync{ms}_resync", "C_desync", Prep(desync_ms=ms, resync=True)))
    for ms in [250, 1000]:
        C.append((f"jitter{ms}", "C_desync", Prep(desync_ms=ms, jitter=True)))
        C.append((f"jitter{ms}_resync", "C_desync", Prep(desync_ms=ms, jitter=True, resync=True)))
    for fs in [50, 25, 20, 10]:                                     # D. combinaisons
        C.append((f"combo_butter10_gravity_fs{fs}", "D_combined",
                  Prep(fs=fs, filt="butter_lp", cutoff=min(10, fs * 0.4), gravity_split=True)))
        C.append((f"combo_nomag_fs{fs}", "D_combined", Prep(fs=fs, use_mag=False)))
    C.append(("win1.28", "E_shortwin", Prep(win_s=1.28)))           # E. fenêtres courtes
    for ms in [500, 2000]:
        C.append((f"win1.28_desync{ms}", "E_shortwin", Prep(win_s=1.28, desync_ms=ms)))
        C.append((f"win1.28_desync{ms}_resync", "E_shortwin", Prep(win_s=1.28, desync_ms=ms, resync=True)))
    return C


def resync_error_ms(infos):
    """Erreur du ré-alignement : retard estimé − (décalage injecté + décalage déjà présent)."""
    errors = []
    for info in infos.values():
        if "est_lag" in info:
            for imu in ["hand", "ankle"]:
                expected = info["true_lag"][imu] + info["inherent_lag"][imu]
                errors.append(abs(info["est_lag"][imu] - expected) * 10)  # 1 échantillon = 10 ms
    return (float(np.mean(errors)), float(np.max(errors))) if errors else (np.nan, np.nan)


def evaluate(name, group, cfg):
    """Évalue une configuration en LOSO et renvoie une ligne de résultats."""
    t_start = time.perf_counter()
    res = prepare_all(cfg)
    t_pre = time.perf_counter() - t_start
    features, labels = [r[0] for r in res], [r[1] for r in res]
    timing = pd.DataFrame([r[3] for r in res]).sum().to_dict()
    infos = {sid: r[4] for sid, r in zip(SUBJECTS, res)}

    model_name, params = STUDY_MODEL
    ev = loso_evaluate(features, labels, SUBJECTS, lambda: build_model(model_name, params))
    f1_folds = np.array(list(ev["f1_subject"].values()))
    acc_folds = np.array(list(ev["acc_subject"].values()))
    row = {"name": name, "group": group, **asdict(cfg),
           "acc": ev["acc"], "f1_macro": ev["f1_macro"],
           "acc_fold_mean": acc_folds.mean(), "acc_fold_std": acc_folds.std(),
           "f1_fold_mean": f1_folds.mean(), "f1_fold_std": f1_folds.std(),
           "n_windows": ev["n_windows"], "n_features": features[0].shape[1],
           "samples_per_window": int(round(cfg.win_s * cfg.fs)),
           "raw_values_total": int(timing["n_samples"]),
           "t_sync_s": timing["sync"], "t_filter_s": timing["filter"],
           "t_resample_s": timing["resample"], "t_features_s": timing["features"],
           "t_preprocess_wall_s": t_pre, "t_fit_s": ev["t_fit_s"],
           "t_infer_ms_per_window": ev["t_infer_ms_per_window"],
           "t_total_s": time.perf_counter() - t_start}
    row.update({f"f1_s{sid}": v for sid, v in ev["f1_subject"].items()})
    row.update({f"f1_cls_{a}": v for a, v in ev["f1_per_class"].items()})
    row["resync_err_ms_mean"], row["resync_err_ms_max"] = (
        resync_error_ms(infos) if cfg.desync_ms else (np.nan, np.nan))
    if name in SAVE_CONFUSION:
        np.save(RESULTS_DIR / f"cm_{name}.npy", ev["confusion"])
    with open(RESULTS_DIR / "sync_infos.jsonl", "a") as fh:
        fh.write(json.dumps({"name": name, "infos": {str(k): v for k, v in infos.items()}}) + "\n")
    return row


def main(groups):
    done = set(pd.read_csv(CSV)["name"]) if CSV.exists() else set()
    for name, group, cfg in configurations():
        if (groups and group not in groups and name != "baseline") or name in done:
            continue
        row = evaluate(name, group, cfg)
        pd.DataFrame([row]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
        print(f"[{group}] {name:32s} acc={row['acc']:.4f} F1={row['f1_macro']:.4f} "
              f"(±{row['f1_fold_std']:.3f}) caract.={row['n_features']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

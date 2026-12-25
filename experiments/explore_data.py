"""Exploration du dataset : durées, données manquantes, horodatage, spectre."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from src import data, preprocessing as pp

from .common import FIGURES_DIR, RESULTS_DIR, SUBJECTS, load_subject

OUT = str(RESULTS_DIR)
FIG = str(FIGURES_DIR)

stats = {"subjects": {}}
dur = {a: 0.0 for a in data.ACTIVITIES}
psd_acc = {a: [] for a in data.ACTIVITIES}
for sid in SUBJECTS + [109]:
    t, y, X = load_subject(sid)
    dt = np.diff(t)
    hr_valid = ~np.isnan(X[:, 0])
    imu_nan = {imu: float(np.isnan(X[:, data.imu_slice(imu)][:, 0]).mean()) for imu in data.IMUS}
    # longueur max des trous par IMU (en échantillons)
    gaps = {}
    for imu in data.IMUS:
        m = np.isnan(X[:, data.imu_slice(imu)][:, 0]).astype(int)
        runs = np.diff(np.r_[0, m, 0])
        s, e = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
        gaps[imu] = int((e - s).max()) if len(s) else 0
    stats["subjects"][sid] = {
        "n_rows": int(len(t)), "duration_min": float((t[-1] - t[0]) / 60),
        "dt_median_s": float(np.median(dt)), "dt_max_s": float(dt.max()),
        "n_timestamp_gaps": int((dt > 0.015).sum()),
        "hr_rate_hz": float(hr_valid.sum() / (t[-1] - t[0])),
        "imu_nan_ratio": imu_nan, "imu_max_gap_samples": gaps,
        "transient_ratio": float((y == 0).mean()),
        "activities": sorted(int(a) for a in np.unique(y) if a in data.ACTIVITIES),
    }
    if sid == 109:
        continue
    for a in data.ACTIVITIES:
        dur[a] += float((y == a).sum() / data.FS_NATIVE / 60)
    # PSD de l'accélération de la cheville (magnitude) par activité
    yr, Xr = pp.regularize_time(t, y, X)
    Xr = pp.fill_missing(Xr, "linear")
    mag = np.linalg.norm(Xr[:, data.imu_slice("ankle")][:, :3], axis=1)
    for a in data.ACTIVITIES:
        seg = mag[yr == a]
        if len(seg) > 2048:
            f, p = signal.welch(seg - seg.mean(), fs=100, nperseg=1024)
            psd_acc[a].append(p)

stats["activity_minutes"] = {data.ACTIVITIES[a]: round(v, 1) for a, v in dur.items()}

# Proportion d'énergie au-dessus de différentes fréquences (justifie fs & filtres)
energy_above = {}
for a, ps in psd_acc.items():
    if not ps: continue
    p = np.mean(ps, 0)
    energy_above[data.ACTIVITIES[a]] = {f"> {fc} Hz": float(p[f > fc].sum() / p.sum())
                                     for fc in [2.5, 5, 10, 12.5, 25]}
stats["ankle_acc_energy_above"] = energy_above
with open(os.path.join(OUT, "01_dataset_stats.json"), "w") as fh:
    json.dump(stats, fh, indent=2)

# Figure : PSD moyenne par activité
fig, ax = plt.subplots(figsize=(9, 5))
for a, ps in psd_acc.items():
    if ps:
        ax.semilogy(f, np.mean(ps, 0), label=data.ACTIVITIES[a], lw=1.2)
for fc, txt in [(5, "Nyquist 10 Hz"), (12.5, "Nyquist 25 Hz"), (25, "Nyquist 50 Hz")]:
    ax.axvline(fc, color="k", ls="--", lw=0.7); ax.text(fc + 0.3, ax.get_ylim()[1] * 0.3, txt, fontsize=8)
ax.set_xlabel("Fréquence (Hz)"); ax.set_ylabel("DSP |acc| cheville")
ax.set_title("Densité spectrale de puissance par activité (cheville)")
ax.legend(fontsize=7, ncol=2); ax.set_xlim(0, 50)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_psd_par_activite.png"), dpi=130)

# Figure : exemple de signaux bruts (marche) avec trous
t, y, X = load_subject(101)
i0 = np.flatnonzero(y == 4)[3000]
sl = slice(i0, i0 + 500)
fig, axs = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
for k, imu in enumerate(data.IMUS):
    acc = X[sl, data.imu_slice(imu)][:, :3]
    axs[k].plot(t[sl], acc); axs[k].set_ylabel(f"acc {imu}\n(m/s²)")
axs[3].plot(t[sl], X[sl, 0], "o", ms=3); axs[3].set_ylabel("HR (bpm)\n~9 Hz")
axs[3].set_xlabel("temps (s)"); fig.suptitle("Sujet 101 — marche : 3 IMU à 100 Hz + fréquence cardiaque")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_signaux_bruts.png"), dpi=130)
print(json.dumps({k: v for k, v in stats.items() if k != "subjects"}, indent=1))
for sid, s in stats["subjects"].items():
    print(sid, s["n_rows"], round(s["duration_min"], 1), "gaps", s["n_timestamp_gaps"], "dtmax", s["dt_max_s"],
          "HR", round(s["hr_rate_hz"], 2), "nan", {k: round(v, 4) for k, v in s["imu_nan_ratio"].items()},
          "maxgap", s["imu_max_gap_samples"])

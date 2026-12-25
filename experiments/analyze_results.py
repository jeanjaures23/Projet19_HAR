"""Analyse des résultats : figures + tableaux récapitulatifs."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import data

from .common import FIGURES_DIR, RESULTS_DIR, SUBJECTS

OUT = str(RESULTS_DIR)
FIG = str(FIGURES_DIR)
df = pd.read_csv(os.path.join(OUT, "experiments.csv")).drop_duplicates("name", keep="last")
df["cost_s"] = df["t_features_s"] + df["t_fit_s"]
base = df[df.name == "baseline"].iloc[0]
B_F1 = base.f1_macro
import json
from scipy.stats import wilcoxon
nf_path = os.path.join(OUT, "05_noise_floor.json")
NF = json.load(open(nf_path))["f1_std"] if os.path.exists(nf_path) else 0.0
SUBJ_COLS = [f"f1_s{s}" for s in SUBJECTS]
def pval(r):
    d = r[SUBJ_COLS].to_numpy(float) - base[SUBJ_COLS].to_numpy(float)
    if np.allclose(d, 0):
        return 1.0
    return wilcoxon(d).pvalue
df["p_wilcoxon"] = [pval(r) for _, r in df.iterrows()]
def band(ax, horizontal=True):
    if NF:
        ax.axhspan(B_F1 - 2 * NF, B_F1 + 2 * NF, color="0.85", alpha=0.6, zorder=0,
                   label="baseline ± 2σ (graine RF)")
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})


def get(name):
    return df[df.name == name].iloc[0]


# --- A. Rééchantillonnage ---------------------------------------------------------------
fss = [100, 50, 25, 20, 10, 5]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for m, mk in [("poly", "o-"), ("naive", "s--")]:
    rows = [base if fs == 100 else get(f"fs{fs}_{m}") for fs in fss]
    lab = "avec anti-repliement (resample_poly)" if m == "poly" else "naïf (1 échantillon sur k)"
    axs[0].errorbar(fss, [r.f1_macro for r in rows], yerr=[r.f1_fold_std / np.sqrt(8) for r in rows],
                    fmt=mk, capsize=3, label=lab)
axs[0].set_xscale("log"); axs[0].set_xticks(fss); axs[0].set_xticklabels(fss)
axs[0].set_xlabel("fréquence d'échantillonnage (Hz)"); axs[0].set_ylabel("F1 macro (LOSO)")
band(axs[0])
axs[0].set_title("Performance vs fréquence"); axs[0].legend(fontsize=8)
rows = [base if fs == 100 else get(f"fs{fs}_poly") for fs in fss]
axs[1].plot(fss, [r.t_features_s for r in rows], "o-", label="extraction caractéristiques (s)")
axs[1].plot(fss, [r.raw_values_total / 1e6 for r in rows], "s-", label="volume de données (M valeurs)")
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xticks(fss); axs[1].set_xticklabels(fss)
axs[1].set_xlabel("fréquence d'échantillonnage (Hz)"); axs[1].set_title("Coût vs fréquence")
axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_A_resampling.png"))

# --- B. Filtrage -----------------------------------------------------------------------
g = df[df.group.isin(["baseline", "B_filtering"])].sort_values("f1_macro")
fig, ax = plt.subplots(figsize=(9, 4.5))
cols = ["tab:gray" if n == "baseline" else "tab:blue" for n in g.name]
ax.barh(g.name, g.f1_macro, xerr=g.f1_fold_std / np.sqrt(8), color=cols, capsize=2)
ax.axvline(B_F1, color="k", ls="--", lw=0.8)
ax.set_xlim(g.f1_macro.min() - 0.03, min(1, g.f1_macro.max() + 0.02))
ax.set_xlabel("F1 macro (LOSO)"); ax.set_title("Effet du filtrage (100 Hz)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_B_filtering.png"))

# Bruit
fig, ax = plt.subplots(figsize=(8, 4))
snrs = [20, 10, 5]; w = 0.25
for i, (f, lab) in enumerate([("none", "sans filtre"), ("butter10", "Butterworth 10 Hz"), ("median5", "médian 5")]):
    v = [get(f"noise{s}_{f}").f1_macro for s in snrs]
    ax.bar(np.arange(3) + (i - 1) * w, v, w, label=lab)
ax.axhline(B_F1, color="k", ls="--", lw=0.8, label="sans bruit ajouté")
ax.set_xticks(range(3)); ax.set_xticklabels([f"SNR {s} dB" for s in snrs])
ax.set_ylim(0.90, 0.945); ax.set_ylabel("F1 macro"); ax.set_title("Robustesse au bruit ajouté et rôle du filtrage")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_B_noise.png"))

# --- C. Synchronisation ------------------------------------------------------------------
ms = [0, 50, 100, 250, 500, 1000, 2000]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
a = [B_F1] + [get(f"desync{m}").f1_macro for m in ms[1:]]
b = [get("resync_raw").f1_macro] + [get(f"desync{m}_resync").f1_macro for m in ms[1:]]
axs[0].plot(ms, a, "o-", label="décalage non corrigé")
axs[0].plot(ms, b, "s-", label="après ré-alignement (intercorrélation)")
axs[0].set_xscale("symlog", linthresh=50); axs[0].set_xticks(ms); axs[0].set_xticklabels(ms)
axs[0].set_xlabel("décalage injecté main/cheville (ms)"); axs[0].set_ylabel("F1 macro")
band(axs[0])
axs[0].set_title("Effet de la désynchronisation (fenêtres 5.12 s)"); axs[0].legend(fontsize=8)
err = [get(f"desync{m}_resync").get("resync_err_ms_mean", np.nan) for m in ms[1:]]
axs[1].bar([str(m) for m in ms[1:]], err)
axs[1].set_xlabel("décalage injecté (ms)"); axs[1].set_ylabel("erreur moyenne d'estimation (ms)")
axs[1].set_title("Précision du ré-alignement")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_C_desync.png"))

# --- E. Fenêtres courtes ------------------------------------------------------------
if "win1.28" in set(df.name):
    fig, ax = plt.subplots(figsize=(7, 4))
    labs, vals = [], []
    for n, l in [("baseline", "5.12 s\nsynchro"), ("desync500", "5.12 s\n±500 ms"),
                 ("desync2000", "5.12 s\n±2000 ms"), ("win1.28", "1.28 s\nsynchro"),
                 ("win1.28_desync500", "1.28 s\n±500 ms"), ("win1.28_desync500_resync", "1.28 s\n±500 ms\n+ré-align."),
                 ("win1.28_desync2000", "1.28 s\n±2000 ms"), ("win1.28_desync2000_resync", "1.28 s\n±2000 ms\n+ré-align.")]:
        if n in set(df.name):
            labs.append(l); vals.append(get(n).f1_macro)
    ax.bar(range(len(vals)), vals, color=["tab:blue"] * 3 + ["tab:orange"] * (len(vals) - 3))
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylim(min(vals) - 0.02, max(vals) + 0.01); ax.set_ylabel("F1 macro")
    ax.set_title("Désynchronisation selon la longueur de fenêtre")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_E_shortwin.png"))

# --- Compromis précision / coût ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5))
colors = {"baseline": "k", "A_resampling": "tab:blue", "B_filtering": "tab:orange",
          "B_noise": "tab:red", "C_gaps": "tab:green", "C_desync": "tab:purple", "D_combined": "tab:brown"}
dfp = df[(df.name != "fill_drop") & (df.group != "E_shortwin")]
for gname, gg in dfp.groupby("group"):
    ax.scatter(gg.cost_s, gg.f1_macro, label=gname, color=colors.get(gname, "gray"), s=30)
for n in ["baseline", "fs5_naive", "fs10_naive", "fs10_poly", "fs25_poly", "combo_nomag_fs10",
          "combo_nomag_fs25", "combo_nomag_fs50", "gravity_split", "butter_lp2"]:
    if n in set(df.name):
        r = get(n); ax.annotate(n, (r.cost_s, r.f1_macro), fontsize=7, xytext=(3, 3),
                                textcoords="offset points")
band(ax)
ax.text(0.99, 0.01, "(hors cadre : fill_drop F1 = %.3f ; fenêtres 1.28 s F1 ≈ 0.89)" % get("fill_drop").f1_macro,
        transform=ax.transAxes, ha="right", fontsize=7)
ax.set_xlabel("coût calcul : extraction + entraînement LOSO (s)"); ax.set_ylabel("F1 macro")
ax.set_title("Compromis performance / efficacité"); ax.legend(fontsize=7, loc="lower right",
                                                              bbox_to_anchor=(1, 0.05))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_pareto.png"))

# --- Matrices de confusion -----------------------------------------------------------------
labels = [data.ACTIVITIES[a] for a in sorted(data.ACTIVITIES)]
for name in ["baseline", "fs10_naive"]:
    p = os.path.join(OUT, f"cm_{name}.npy")
    if not os.path.exists(p):
        continue
    cm = np.load(p); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if cmn[i, j] > 0.6 else "k")
    ax.set_xticks(range(12)); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(12)); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("prédit"); ax.set_ylabel("réel"); ax.set_title(f"Matrice de confusion — {name}")
    ax.grid(False); fig.colorbar(im, fraction=0.04)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"04_cm_{name}.png"))

# --- Tableau récapitulatif -----------------------------------------------------------------
cols = ["group", "name", "acc", "f1_macro", "f1_fold_std", "n_features", "samples_per_window",
        "raw_values_total", "t_features_s", "t_fit_s", "t_infer_ms_per_window", "resync_err_ms_mean", "p_wilcoxon"]
cols = [c for c in cols if c in df]
tab = df[cols].copy()
tab["dF1_vs_baseline"] = tab.f1_macro - B_F1
tab.to_csv(os.path.join(OUT, "summary.csv"), index=False)
with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
    for gname, gg in tab.groupby("group", sort=False):
        fh.write(f"\n### {gname}\n\n")
        g2 = gg.drop(columns="group")
        fh.write("| " + " | ".join(g2.columns) + " |\n|" + "---|" * len(g2.columns) + "\n")
        for _, r in g2.iterrows():
            fh.write("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |\n")
        fh.write("\n")
pcls = df[["name"] + [c for c in df if c.startswith("f1_cls_")]].set_index("name")
pcls.columns = [c.replace("f1_cls_", "") for c in pcls.columns]
pcls.loc[["baseline", "fs10_poly", "fs10_naive", "fs5_poly", "butter_lp2", "desync1000"]].T.round(3)\
    .to_csv(os.path.join(OUT, "per_class_f1.csv"))
print("noise floor std", NF)
print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

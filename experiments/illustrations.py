"""Figures illustratives des 3 traitements (sur un extrait de signal)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from src import data, preprocessing as pp

from .common import FIGURES_DIR, load_subject

FIG = str(FIGURES_DIR)

t, y, X = load_subject(102)
y, X = pp.regularize_time(t, y, X)
X = pp.fill_missing(X, "linear")
ankle_x = data.CHANNELS.index("ankle_acc_x")

# --- 1. Repliement spectral : course, cheville, 100 Hz -> 10 Hz -------------------
i0 = np.flatnonzero(y == 5)[2000]
seg = X[i0:i0 + 300]
yy = y[i0:i0 + 300]
_, nai = pp.resample(yy, seg, 100, 10, "naive")
_, pol = pp.resample(yy, seg, 100, 10, "poly")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
tt = np.arange(300) / 100
axs[0].plot(tt, seg[:, ankle_x], color="0.6", lw=1, label="100 Hz (original)")
axs[0].plot(np.arange(len(nai)) / 10, nai[:, ankle_x], "o-", ms=3, label="10 Hz naïf (1 sur 10)")
axs[0].plot(np.arange(len(pol)) / 10, pol[:, ankle_x], "s-", ms=3, label="10 Hz + anti-repliement")
axs[0].set_xlabel("temps (s)"); axs[0].set_ylabel("acc cheville x (m/s²)")
axs[0].set_title("Course : sous-échantillonnage à 10 Hz"); axs[0].legend(fontsize=8)
long = X[np.flatnonzero(y == 5)[:6000]]
ly = np.full(len(long), 5)
for lab, sig_, fs in [("100 Hz", long, 100),
                      ("10 Hz naïf", pp.resample(ly, long, 100, 10, "naive")[1], 10),
                      ("10 Hz anti-repliement", pp.resample(ly, long, 100, 10, "poly")[1], 10)]:
    f, p = signal.welch(sig_[:, ankle_x] - sig_[:, ankle_x].mean(), fs=fs, nperseg=min(512, len(sig_) // 4))
    axs[1].semilogy(f, p, label=lab)
axs[1].set_xlim(0, 15); axs[1].set_xlabel("fréquence (Hz)"); axs[1].set_ylabel("DSP")
axs[1].set_title("Spectre : l'énergie > 5 Hz se replie dans [0, 5] Hz sans filtre")
axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_aliasing.png"), dpi=130)

# --- 2. Filtrage : marche, main ------------------------------------------------------
hand_x = data.CHANNELS.index("hand_acc_x")
i0 = np.flatnonzero(y == 4)[5000]
seg = X[i0 - 2000:i0 + 2300]
fig, ax = plt.subplots(figsize=(11, 4))
sl = slice(2000, 2300); tt = np.arange(300) / 100
ax.plot(tt, seg[sl, hand_x], color="0.7", lw=1.5, label="brut")
for kind, c, lab in [("butter_lp", 10, "Butterworth passe-bas 10 Hz"),
                     ("butter_lp", 2, "Butterworth passe-bas 2 Hz"),
                     ("median", 11, "médian 11 échantillons")]:
    ax.plot(tt, pp.apply_filter(seg, 100, kind, c)[sl, hand_x], lw=1.2, label=lab)
g = pp.gravity_body_split(seg, 100)
ax.plot(tt, g[sl, -9], "k--", lw=1.2, label="gravité (passe-bas 0.3 Hz)")
ax.set_xlabel("temps (s)"); ax.set_ylabel("acc main x (m/s²)")
ax.set_title("Marche — effet des filtres"); ax.legend(fontsize=8, ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_filtres.png"), dpi=130)

# --- 3. Synchronisation : décalage + intercorrélation --------------------------------
Xd = pp.shift_imu(X, "ankle", 50)  # cheville en retard de 500 ms
ref = pp.acc_activity_envelope(Xd, "chest", 100)
sig_ = pp.acc_activity_envelope(Xd, "ankle", 100)
n = len(ref)
corr = signal.correlate(sig_, ref, mode="full", method="fft") / n
lags = signal.correlation_lags(n, n, mode="full")
m = np.abs(lags) <= 200
est = lags[m][np.argmax(corr[m])]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
# extrait de marche (les impacts des pas sont visibles sur les 3 capteurs)
k = np.flatnonzero(y == 4)[4000]
sl = slice(k, k + 300)
tt = np.arange(sl.stop - sl.start) / 100
axs[0].plot(tt, pp.acc_activity_envelope(X, "chest", 100)[sl], label="poitrine (réf.)")
axs[0].plot(tt, sig_[sl], label="cheville décalée de +500 ms")
axs[0].plot(tt, pp.acc_activity_envelope(X, "ankle", 100)[sl], ":", label="cheville vraie")
axs[0].set_xlabel("temps (s)"); axs[0].set_ylabel("enveloppe |acc| normalisée")
axs[0].set_title("Enveloppes d'impacts pendant la marche"); axs[0].legend(fontsize=8)
axs[1].plot(lags[m] * 10, corr[m]); axs[1].axvline(est * 10, color="r", ls="--",
                                                   label=f"retard estimé = {est * 10} ms")
inh = pp.estimate_lag(pp.acc_activity_envelope(X, "chest", 100), pp.acc_activity_envelope(X, "ankle", 100), 300)
axs[1].axvline(500, color="k", ls=":", label="retard injecté = 500 ms")
axs[1].axvline(500 + inh * 10, color="g", ls="-.", label=f"attendu = 500 + résiduel ({inh * 10} ms)")
axs[1].set_xlabel("décalage (ms)"); axs[1].set_ylabel("intercorrélation")
axs[1].set_title("Ré-alignement par intercorrélation"); axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_synchronisation.png"), dpi=130)
print("estimated lag", est * 10, "ms")

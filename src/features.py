"""Représentation des fenêtres : extraction de caractéristiques."""
from __future__ import annotations

import numpy as np

from .data import IMUS


def extract_features(W, fs, ch_names):
    """Résume chaque fenêtre par des caractéristiques temporelles et fréquentielles.

    Pour chaque canal et pour les normes |acc| et |gyro| de chaque IMU (insensibles à
    l'orientation du capteur) : statistiques temporelles, caractéristiques FFT et énergie
    par bandes. S'y ajoutent 6 corrélations entre IMU, seules caractéristiques sensibles
    à la synchronisation.

    Args:
        W: fenêtres ``[n, échantillons, canaux]``.
        fs: fréquence d'échantillonnage des fenêtres (Hz).
        ch_names: noms des canaux de ``W``.

    Returns:
        ``(F, noms)`` : matrice ``[n, n_caractéristiques]`` et noms des colonnes.
    """
    n, w, c = W.shape
    feats, names = [], []

    # magnitudes |acc| et |gyro| par IMU (invariantes à l'orientation)
    mags, mag_names = [], []
    for imu in IMUS:
        for s in ["acc", "gyro"]:
            ix = [ch_names.index(f"{imu}_{s}_{a}") for a in "xyz"]
            mags.append(np.linalg.norm(W[:, :, ix], axis=2))
            mag_names.append(f"{imu}_{s}_mag")
    M = np.stack(mags, axis=2)
    A = np.concatenate([W, M], axis=2)
    an = list(ch_names) + mag_names

    def add(v, suffix):
        feats.append(v)
        names.extend([f"{x}_{suffix}" for x in an])

    add(A.mean(1), "mean")
    add(A.std(1), "std")
    add(A.min(1), "min")
    add(A.max(1), "max")
    q25, q50, q75 = np.percentile(A, [25, 50, 75], axis=1)
    add(q50, "median")
    add(q75 - q25, "iqr")
    d = np.diff(A, axis=1)
    add(np.abs(d).mean(1), "mad_diff")  # « jerk » moyen

    # Domaine fréquentiel (on retire la moyenne)
    Ac = A - A.mean(1, keepdims=True)
    F = np.abs(np.fft.rfft(Ac, axis=1)) ** 2
    freqs = np.fft.rfftfreq(w, d=1.0 / fs)
    P = F / (F.sum(1, keepdims=True) + 1e-12)
    add(freqs[np.argmax(F[:, 1:], axis=1) + 1], "dom_freq")
    add((P * freqs[None, :, None]).sum(1), "spec_centroid")
    add(-(P * np.log2(P + 1e-12)).sum(1) / np.log2(P.shape[1]), "spec_entropy")
    add(np.log1p(F.sum(1) / w), "energy")
    # énergie relative par bandes ; une bande au-delà de Nyquist vaut 0
    for lo, hi in [(0, 1), (1, 3), (3, 6), (6, 10), (10, 20)]:
        m = (freqs >= lo) & (freqs < hi)
        if m.sum() == 0:
            v = np.zeros((n, A.shape[2]), np.float32)
        else:
            v = (P[:, m, :]).sum(1)
        add(v, f"band_{lo}_{hi}")

    # corrélations inter-capteurs (sensibles à la synchronisation)
    X = np.concatenate(feats, axis=1)
    cross, cnames = [], []
    for s in ["acc", "gyro"]:
        for i, a in enumerate(IMUS):
            for b in IMUS[i + 1:]:
                u = M[:, :, mag_names.index(f"{a}_{s}_mag")]
                v = M[:, :, mag_names.index(f"{b}_{s}_mag")]
                u = u - u.mean(1, keepdims=True)
                v = v - v.mean(1, keepdims=True)
                r = (u * v).sum(1) / (np.sqrt((u ** 2).sum(1) * (v ** 2).sum(1)) + 1e-9)
                cross.append(r)
                cnames.append(f"corr_{a}_{b}_{s}")
    X = np.concatenate([X, np.stack(cross, 1)], axis=1)
    names += cnames
    return np.nan_to_num(X.astype(np.float32)), names

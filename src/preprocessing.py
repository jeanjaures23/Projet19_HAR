"""Prétraitement des signaux : synchronisation, filtrage, rééchantillonnage, fenêtrage.

Ordre d'application (voir :func:`preprocess_recording`) :

1. grille temporelle régulière à 100 Hz et comblement des valeurs manquantes ;
2. (expériences) décalage simulé entre IMU, puis ré-alignement par intercorrélation ;
3. filtrage à la fréquence native, en zéro-phase pour ne pas retarder les signaux ;
4. rééchantillonnage vers la fréquence cible ;
5. découpage en fenêtres de durée fixe, en secondes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, fields
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter, uniform_filter1d

from .data import ACTIVITIES, CHANNELS, FS_NATIVE, IMUS, imu_slice


@dataclass
class PreprocessingConfig:
    """Paramètres du pipeline de prétraitement (section ``preprocessing`` du YAML)."""

    fill: str = "linear"            # linear | ffill | drop
    filt: str = "none"              # none | butter_lp | median | moving_avg
    cutoff: float | None = None
    gravity_split: bool = False
    fs: int = 100
    resample_method: str = "poly"   # poly | naive | decimate_iir
    win_s: float = 5.12
    overlap: float = 0.5
    desync_ms: float = 0.0          # décalage simulé : main en retard, cheville en avance
    jitter: bool = False            # décalage aléatoire par sujet au lieu d'un décalage fixe
    resync: bool = False
    noise_snr_db: float | None = None
    use_mag: bool = True
    use_hr: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessingConfig":
        """Construit la configuration en ignorant les clés inconnues."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------------------
# Synchronisation : grille commune, valeurs manquantes, décalages entre capteurs
# --------------------------------------------------------------------------------------
def regularize_time(t, y, X, fs=FS_NATIVE):
    """Place les échantillons sur une grille régulière à ``fs`` Hz.

    Les instants absents deviennent des NaN, comblés ensuite par :func:`fill_missing`.
    """
    idx = np.round((t - t[0]) * fs).astype(np.int64)
    n = idx[-1] + 1
    Xg = np.full((n, X.shape[1]), np.nan, dtype=np.float32)
    yg = np.zeros(n, dtype=np.int16)
    Xg[idx] = X
    yg[idx] = y
    if n != len(idx):  # étiquette d'un instant absent : celle de l'échantillon précédent
        filled = np.zeros(n, bool)
        filled[idx] = True
        last = np.maximum.accumulate(np.where(filled, np.arange(n), 0))
        yg = yg[last]
    return yg, Xg


def fill_missing(X, method="linear"):
    """Comble les NaN canal par canal.

    - ``linear`` : interpolation linéaire (ramène aussi la HR de ≈ 9 Hz à 100 Hz) ;
    - ``ffill`` : maintien de la dernière valeur, comme un système temps réel ;
    - ``drop`` : ne comble que la HR ; les fenêtres incomplètes sont exclues ensuite
      (sinon il ne resterait qu'environ 9 % des lignes, la HR n'étant mesurée qu'à 9 Hz).
    """
    df = pd.DataFrame(X)
    if method == "linear":
        df = df.interpolate(method="linear", limit_direction="both", axis=0)
    elif method == "ffill":
        df = df.ffill().bfill()
    elif method == "drop":
        df[0] = df[0].ffill().bfill()
    else:
        raise ValueError(f"méthode de comblement inconnue : {method}")
    return df.to_numpy(dtype=np.float32)


def shift_imu(X, imu, shift_samples):
    """Décale le flux d'un IMU de ``shift_samples`` échantillons (positif = en retard).

    Sert à simuler une désynchronisation ; les bords sont complétés par répétition.
    """
    if shift_samples == 0:
        return X
    X = X.copy()
    s = imu_slice(imu)
    block = X[:, s]
    if shift_samples > 0:
        block = np.concatenate([np.repeat(block[:1], shift_samples, 0), block[:-shift_samples]])
    else:
        k = -shift_samples
        block = np.concatenate([block[k:], np.repeat(block[-1:], k, 0)])
    X[:, s] = block
    return X


def acc_activity_envelope(X, imu, fs):
    """Enveloppe des impacts d'un IMU, utilisée pour l'intercorrélation.

    |a| filtrée passe-bande 1–15 Hz (pas, chocs), énergie lissée sur 0,1 s, logarithme,
    puis tendance lente (2 s) retirée. Les impacts se propagent dans tout le corps : ce
    signal est commun aux trois IMU et donne un pic d'intercorrélation net. Une première
    version (énergie lissée sur 0,5 s, sans retrait de tendance) donnait un pic trop large.
    """
    acc = X[:, imu_slice(imu)][:, :3]
    mag = np.linalg.norm(acc, axis=1)
    sos = signal.butter(2, [1, min(15, fs * 0.45)], btype="band", fs=fs, output="sos")
    env = signal.sosfiltfilt(sos, mag) ** 2
    env = uniform_filter1d(env, size=max(1, int(0.1 * fs)))
    env = np.log1p(env)
    env = env - uniform_filter1d(env, size=int(2 * fs))
    return (env - env.mean()) / (env.std() + 1e-9)


def estimate_lag(ref, sig, max_lag):
    """Retard (en échantillons) de ``sig`` par rapport à ``ref``, par intercorrélation FFT,
    cherché dans ``[-max_lag, max_lag]``."""
    n = len(ref)
    corr = signal.correlate(sig, ref, mode="full", method="fft")
    lags = signal.correlation_lags(n, n, mode="full")
    m = np.abs(lags) <= max_lag
    return int(lags[m][np.argmax(corr[m])])


def resync(X, fs, max_lag_s=2.0):
    """Ré-aligne la main et la cheville sur la poitrine (référence).

    Returns:
        ``(X_aligné, {imu: retard estimé en échantillons})``.
    """
    ref = acc_activity_envelope(X, "chest", fs)
    estimated = {}
    for imu in ["hand", "ankle"]:
        lag = estimate_lag(ref, acc_activity_envelope(X, imu, fs), int(max_lag_s * fs))
        estimated[imu] = lag
        X = shift_imu(X, imu, -lag)
    return X, estimated


# --------------------------------------------------------------------------------------
# Filtrage
# --------------------------------------------------------------------------------------
def apply_filter(X, fs, kind="none", cutoff=None, order=4):
    """Filtre les canaux IMU (la HR n'est pas filtrée).

    Le Butterworth est appliqué aller-retour (zéro-phase) : un filtre causal retarderait
    les signaux et créerait lui-même une désynchronisation.
    """
    if kind == "none":
        return X
    X = X.copy()
    imu = X[:, 1:]
    if kind == "butter_lp":
        sos = signal.butter(order, cutoff, btype="low", fs=fs, output="sos")
        imu = signal.sosfiltfilt(sos, imu, axis=0)
    elif kind == "median":
        imu = median_filter(imu, size=(int(cutoff), 1), mode="nearest")
    elif kind == "moving_avg":
        imu = uniform_filter1d(imu, size=int(cutoff), axis=0, mode="nearest")
    else:
        raise ValueError(f"filtre inconnu : {kind}")
    X[:, 1:] = imu.astype(np.float32)
    return X


def gravity_body_split(X, fs, cutoff=0.3):
    """Sépare chaque accélération en gravité (passe-bas 0,3 Hz) et mouvement du corps.

    L'accélération brute est remplacée par celle du corps ; les 9 canaux de gravité sont
    ajoutés à la fin de la matrice.
    """
    sos = signal.butter(3, cutoff, btype="low", fs=fs, output="sos")
    X = X.copy()
    gravity = []
    for imu in IMUS:
        i0 = imu_slice(imu).start
        acc = X[:, i0:i0 + 3]
        grav = signal.sosfiltfilt(sos, acc, axis=0).astype(np.float32)
        X[:, i0:i0 + 3] = acc - grav
        gravity.append(grav)
    return np.concatenate([X] + gravity, axis=1)


def add_noise(X, snr_db, rng):
    """Ajoute un bruit blanc gaussien aux IMU pour un rapport signal/bruit donné (en dB)."""
    X = X.copy()
    imu = X[:, 1:]
    power = np.nanvar(imu, axis=0)
    sigma = np.sqrt(power / (10 ** (snr_db / 10)))
    X[:, 1:] = imu + rng.standard_normal(imu.shape).astype(np.float32) * sigma
    return X


# --------------------------------------------------------------------------------------
# Rééchantillonnage
# --------------------------------------------------------------------------------------
def resample(y, X, fs_in, fs_out, method="poly"):
    """Change la fréquence d'échantillonnage.

    - ``poly`` : filtre FIR anti-repliement puis décimation polyphase (``resample_poly``) ;
    - ``naive`` : un échantillon sur k, sans filtre (repliement spectral possible) ;
    - ``decimate_iir`` : ``scipy.signal.decimate`` (Chebyshev I, zéro-phase).

    Les étiquettes sont prises à l'échantillon d'origine le plus proche.
    """
    if fs_out == fs_in:
        return y, X
    ratio = Fraction(fs_out, fs_in).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    n_out = int(np.ceil(len(X) * up / down))
    if method == "naive":
        Xr = X[np.floor(np.arange(n_out) * down / up).astype(int)]
    elif method == "poly":
        Xr = signal.resample_poly(X, up, down, axis=0)[:n_out]
    elif method == "decimate_iir":
        if up != 1:
            raise ValueError("decimate_iir exige un facteur de décimation entier")
        Xr = signal.decimate(X, down, axis=0, zero_phase=True)[:n_out]
    else:
        raise ValueError(f"méthode de rééchantillonnage inconnue : {method}")
    idx = np.minimum(np.round(np.arange(n_out) * down / up).astype(int), len(y) - 1)
    return y[idx], Xr.astype(np.float32)


# --------------------------------------------------------------------------------------
# Fenêtrage
# --------------------------------------------------------------------------------------
def make_windows(y, X, fs, win_s=5.12, overlap=0.5, valid=None):
    """Découpe le signal en fenêtres glissantes de ``win_s`` secondes.

    Seules les fenêtres entièrement contenues dans une même activité du protocole (et,
    si ``valid`` est donné, sans échantillon invalide) sont conservées.

    Returns:
        ``(W, labels)`` avec ``W`` de forme ``[n_fenêtres, échantillons, canaux]``.
    """
    w = max(4, int(round(win_s * fs)))
    step = max(1, int(round(w * (1 - overlap))))
    keep = np.isin(y, list(ACTIVITIES))
    if valid is not None:
        keep &= valid
    bounds = np.flatnonzero(np.diff(np.r_[-1, y * keep, -1]) != 0)
    starts, labels = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if not keep[a] or b - a < w:
            continue
        for s in range(a, b - w + 1, step):
            starts.append(s)
            labels.append(y[a])
    if not starts:
        return np.empty((0, w, X.shape[1]), np.float32), np.empty(0, int)
    starts = np.asarray(starts)
    W = X[starts[:, None] + np.arange(w)[None, :]]
    return W.astype(np.float32), np.asarray(labels)


def _drop_channels(W, channels, predicate):
    keep = [i for i, c in enumerate(channels) if not predicate(c)]
    return W[:, :, keep], [channels[i] for i in keep]


def preprocess_recording(t, y, X, cfg: PreprocessingConfig, rng=None):
    """Applique tout le prétraitement à un enregistrement brut.

    Args:
        t, y, X: sortie de :func:`src.data.read_recording`.
        cfg: paramètres du pipeline.
        rng: générateur aléatoire (bruit ajouté, décalage aléatoire).

    Returns:
        ``(W, labels, channels, timing, info)`` : fenêtres, étiquettes, noms des canaux,
        durées de chaque étape (s) et informations de synchronisation (retards).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    timing, info = {}, {}

    t0 = time.perf_counter()
    y, X = regularize_time(t, y, X)
    valid = ~np.isnan(X[:, 1:]).any(1) if cfg.fill == "drop" else None
    X = fill_missing(X, cfg.fill)
    if cfg.fill == "drop":
        X = np.nan_to_num(X)  # les fenêtres invalides sont exclues grâce à `valid`
    if cfg.resync:
        # Décalage déjà présent dans les données brutes : c'est la référence de l'erreur.
        ref = acc_activity_envelope(X, "chest", FS_NATIVE)
        info["inherent_lag"] = {imu: estimate_lag(ref, acc_activity_envelope(X, imu, FS_NATIVE), 300)
                                for imu in ["hand", "ankle"]}
    if cfg.desync_ms:
        k = int(round(cfg.desync_ms / 1000 * FS_NATIVE))
        kh, ka = rng.integers(-k, k + 1, size=2) if cfg.jitter else (k, -k)
        X = shift_imu(X, "hand", int(kh))
        X = shift_imu(X, "ankle", int(ka))
        info["true_lag"] = {"hand": int(kh), "ankle": int(ka)}
    if cfg.resync:
        X, info["est_lag"] = resync(X, FS_NATIVE)
    timing["sync"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if cfg.noise_snr_db is not None:
        X = add_noise(X, cfg.noise_snr_db, rng)
    X = apply_filter(X, FS_NATIVE, cfg.filt, cfg.cutoff)
    channels = list(CHANNELS)
    if cfg.gravity_split:
        X = gravity_body_split(X, FS_NATIVE)
        channels += [f"{imu}_grav_{a}" for imu in IMUS for a in "xyz"]
    timing["filter"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if valid is not None:
        _, v = resample(y, valid.astype(np.float32)[:, None], FS_NATIVE, cfg.fs, "naive")
        valid = v[:, 0] > 0.5
    y, X = resample(y, X, FS_NATIVE, cfg.fs, cfg.resample_method)
    timing["resample"] = time.perf_counter() - t0
    timing["n_samples"] = int(X.shape[0] * X.shape[1])

    W, labels = make_windows(y, X, cfg.fs, cfg.win_s, cfg.overlap, valid)
    if not cfg.use_mag:
        W, channels = _drop_channels(W, channels, lambda c: "_mag_" in c)
    if not cfg.use_hr:
        W, channels = _drop_channels(W, channels, lambda c: c == "hr")
    return W, labels, channels, timing, info

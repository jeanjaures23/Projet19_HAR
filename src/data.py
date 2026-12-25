"""Chargement des données PAMAP2 et description des canaux."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FS_NATIVE = 100  # Hz, fréquence des centrales inertielles (IMU)

# Les 12 activités du protocole (les autres n'existent que dans le dossier "Optional").
ACTIVITIES = {
    1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running",
    6: "cycling", 7: "nordic walking", 12: "ascending stairs",
    13: "descending stairs", 16: "vacuum cleaning", 17: "ironing", 24: "rope jumping",
}

IMUS = ["hand", "chest", "ankle"]

# Colonnes d'un fichier .dat (54 au total) : 0 horodatage, 1 activité, 2 fréquence cardiaque,
# puis 17 colonnes par IMU : température, acc ±16 g (3), acc ±6 g (3), gyroscope (3),
# magnétomètre (3), orientation (4, invalide d'après la documentation).
_IMU_FIRST_COLUMN = {"hand": 3, "chest": 20, "ankle": 37}


def channel_names() -> list[str]:
    """Noms des 28 canaux conservés : HR, puis acc / gyro / mag (x, y, z) pour chaque IMU."""
    names = ["hr"]
    for imu in IMUS:
        for sensor in ["acc", "gyro", "mag"]:
            names += [f"{imu}_{sensor}_{axis}" for axis in "xyz"]
    return names


CHANNELS = channel_names()


def imu_slice(imu: str) -> slice:
    """Colonnes (dans la matrice des canaux) des 9 signaux d'un IMU."""
    start = 1 + IMUS.index(imu) * 9
    return slice(start, start + 9)


def _selected_columns() -> list[int]:
    cols = [2]
    for imu in IMUS:
        first = _IMU_FIRST_COLUMN[imu]
        cols += [first + 1, first + 2, first + 3]     # acc ±16 g (le ±6 g sature à la course)
        cols += [first + 7, first + 8, first + 9]     # gyroscope
        cols += [first + 10, first + 11, first + 12]  # magnétomètre
    return cols


def read_recording(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lit un fichier .dat de PAMAP2.

    Returns:
        ``(t, y, X)`` : horodatages en secondes ``[n]``, identifiants d'activité ``[n]``,
        canaux ``[n, 28]`` en float32 (les valeurs manquantes restent des NaN).
    """
    df = pd.read_csv(path, sep=" ", header=None, engine="c", dtype=np.float64)
    t = df[0].to_numpy()
    y = df[1].to_numpy().astype(np.int16)
    X = df[_selected_columns()].to_numpy().astype(np.float32)
    return t, y, X


def load_subject(subject_id: int, data_dir: str | Path, cache_dir: str | Path):
    """Charge un sujet en passant par un cache binaire (.npz), 20 fois plus rapide à relire.

    Returns:
        ``(t, y, X)`` comme :func:`read_recording`.
    """
    cache = Path(cache_dir) / f"subject{subject_id}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["t"], d["y"], d["X"]
    t, y, X = read_recording(Path(data_dir) / f"subject{subject_id}.dat")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, t=t, y=y, X=X)
    return t, y, X

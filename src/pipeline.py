"""Assemble chargement, prétraitement et caractéristiques pour produire les jeux de données."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from .data import load_subject, read_recording
from .features import extract_features
from .preprocessing import PreprocessingConfig, preprocess_recording


def featurize(t, y, X, cfg: PreprocessingConfig, rng=None):
    """Prétraite un enregistrement brut et le transforme en caractéristiques.

    Returns:
        ``(F, labels, feature_names, timing, info)``.
    """
    W, labels, channels, timing, info = preprocess_recording(t, y, X, cfg, rng)
    t0 = time.perf_counter()
    F, names = extract_features(W, cfg.fs, channels)
    timing["features"] = time.perf_counter() - t0
    return F, labels, names, timing, info


def prepare_subject(subject_id: int, cfg: PreprocessingConfig, data_dir, cache_dir):
    """Caractéristiques d'un sujet du dataset.

    La graine dépend du sujet : bruit ajouté et décalages aléatoires sont reproductibles.
    """
    t, y, X = load_subject(subject_id, data_dir, cache_dir)
    return featurize(t, y, X, cfg, np.random.default_rng(subject_id))


def prepare_file(path: str | Path, cfg: PreprocessingConfig):
    """Caractéristiques d'un enregistrement quelconque au format PAMAP2 (fichier .dat)."""
    t, y, X = read_recording(path)
    return featurize(t, y, X, cfg)


def build_dataset(subjects, cfg: PreprocessingConfig, data_dir, cache_dir, n_jobs=4):
    """Prépare plusieurs sujets en parallèle.

    Returns:
        Liste de ``(F, labels, feature_names, timing, info)``, dans l'ordre de ``subjects``.
    """
    return Parallel(n_jobs=n_jobs)(
        delayed(prepare_subject)(sid, cfg, data_dir, cache_dir) for sid in subjects)


def stack_subjects(results, subjects):
    """Concatène les sujets en ``(X, y, groups)``, ``groups`` donnant le sujet de chaque fenêtre."""
    X = np.concatenate([r[0] for r in results])
    y = np.concatenate([r[1] for r in results])
    groups = np.concatenate([np.full(len(r[1]), sid) for r, sid in zip(results, subjects)])
    return X, y, groups

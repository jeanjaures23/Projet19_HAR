"""Évaluation : métriques et validation Leave-One-Subject-Out (LOSO)."""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .data import ACTIVITIES

LABELS = sorted(ACTIVITIES)


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, F1 macro (même poids pour chaque activité) et F1 par activité."""
    per_class = f1_score(y_true, y_pred, average=None, labels=LABELS, zero_division=0)
    return {
        "acc": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "f1_per_class": {ACTIVITIES[a]: float(v) for a, v in zip(LABELS, per_class)},
    }


def loso_evaluate(features, labels, subjects, make_model):
    """Validation Leave-One-Subject-Out.

    À chaque pli, le modèle est entraîné sur tous les sujets sauf un, puis testé sur ce
    sujet, qu'il n'a jamais vu.

    Args:
        features, labels: une matrice de caractéristiques et un vecteur d'étiquettes par sujet.
        subjects: identifiants des sujets, dans le même ordre.
        make_model: fonction sans argument qui renvoie un modèle neuf (non entraîné).

    Returns:
        Dictionnaire : métriques globales, F1 et accuracy par sujet, matrice de confusion,
        temps d'entraînement et d'inférence.
    """
    y_true, y_pred, f1_subject, acc_subject = [], [], {}, {}
    t_fit = t_infer = 0.0
    for k, sid in enumerate(subjects):
        X_train = np.concatenate([F for j, F in enumerate(features) if j != k])
        y_train = np.concatenate([y for j, y in enumerate(labels) if j != k])
        model = make_model()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        t_fit += time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(features[k])
        t_infer += time.perf_counter() - t0
        y_true.append(labels[k])
        y_pred.append(pred)
        acc_subject[sid] = accuracy_score(labels[k], pred)
        f1_subject[sid] = f1_score(labels[k], pred, average="macro")
    yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
    out = compute_metrics(yt, yp)
    out.update({
        "f1_subject": f1_subject,
        "acc_subject": acc_subject,
        "confusion": confusion_matrix(yt, yp, labels=LABELS),
        "n_windows": len(yt),
        "t_fit_s": t_fit,
        "t_infer_ms_per_window": 1000 * t_infer / len(yt),
    })
    return out


def paired_wilcoxon(scores_a, scores_b) -> float:
    """p-valeur du test de Wilcoxon apparié entre deux séries de scores par sujet.

    Renvoie 1.0 si les deux séries sont identiques (test non défini).
    """
    diff = np.asarray(scores_a) - np.asarray(scores_b)
    if np.allclose(diff, 0):
        return 1.0
    return float(wilcoxon(scores_a, scores_b).pvalue)

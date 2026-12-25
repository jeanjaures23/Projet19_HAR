"""Éléments partagés par les scripts d'expériences : configuration, chemins, sujets."""
from __future__ import annotations

from src import data
from src.pipeline import build_dataset, prepare_subject as _prepare_subject
from src.utils import PROJECT_ROOT, load_config, project_path

CONFIG = load_config()
SUBJECTS = CONFIG["data"]["subjects"]
DATA_DIR = project_path(CONFIG, "data_dir")
CACHE_DIR = project_path(CONFIG, "cache_dir")
RESULTS_DIR = project_path(CONFIG, "results_dir")
FIGURES_DIR = project_path(CONFIG, "figures_dir")
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


def load_subject(subject_id: int):
    """Enregistrement brut ``(t, y, X)`` d'un sujet."""
    return data.load_subject(subject_id, DATA_DIR, CACHE_DIR)


def prepare_subject(subject_id: int, cfg):
    """Caractéristiques d'un sujet pour une configuration de prétraitement."""
    return _prepare_subject(subject_id, cfg, DATA_DIR, CACHE_DIR)


def prepare_all(cfg, n_jobs=4):
    """Caractéristiques des 8 sujets de l'étude."""
    return build_dataset(SUBJECTS, cfg, DATA_DIR, CACHE_DIR, n_jobs)


__all__ = ["PROJECT_ROOT", "SUBJECTS", "RESULTS_DIR", "FIGURES_DIR", "load_subject",
           "prepare_subject", "prepare_all"]

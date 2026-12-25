"""Fonctions utilitaires : configuration, chemins, sauvegarde des modèles."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Lit le fichier de configuration YAML.

    Args:
        path: chemin du fichier ; par défaut ``configs/config.yaml``.

    Returns:
        Le dictionnaire de configuration.
    """
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def project_path(cfg: dict, key: str) -> Path:
    """Chemin absolu d'une entrée de la section ``paths`` de la configuration."""
    return PROJECT_ROOT / cfg["paths"][key]


def save_model(bundle: dict, path: str | os.PathLike) -> None:
    """Sauvegarde le modèle et ses métadonnées (pipeline, noms des caractéristiques)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model(path: str | os.PathLike) -> dict:
    """Recharge un modèle sauvegardé par :func:`save_model`."""
    return joblib.load(path)

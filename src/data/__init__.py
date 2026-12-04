"""Submódulo de ingesta, limpieza, deduplicación y partición anti-fuga de datos."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from src.core.config import resolve_project_path


def load_or_prepare_image_splits(
    splits_csv: Path,
    prepare_fn: Callable[[], pd.DataFrame],
    logger_obj: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    Carga el manifiesto de splits si existe y todas sus imágenes existen en disco.
    Si falta el CSV o alguna ruta referenciada no está disponible (por ejemplo, imágenes
    sintéticas en `artifacts/cache/` ignoradas por Git tras un `git clone`), ejecuta
    `prepare_fn()` automáticamente para reconstruir los splits y cachés requeridas.
    """
    if splits_csv.exists():
        df = pd.read_csv(splits_csv)
        if len(df) > 0 and "image_path" in df.columns:
            missing_count = sum(
                1 for p in df["image_path"].tolist() if not resolve_project_path(str(p)).exists()
            )
            if missing_count == 0:
                return df
            if logger_obj is not None:
                logger_obj.warning(
                    f"Faltan {missing_count} imágenes referenciadas en {splits_csv.name} "
                    "(ej. cachés sintéticas no versionadas); regenerando splits..."
                )
    return prepare_fn()

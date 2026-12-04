"""Pruebas automatizadas del módulo de Visión Computacional (YOLO + RGB + Termografía IR)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.config import RGB_CLASSES, SPLITS_DIR, THERMAL_CLASSES, resolve_project_path
from src.data import load_or_prepare_image_splits
from src.vision.inference import (
    VisionInputError,
    clasificar_panel,
    clasificar_termografia,
)


def test_rgb_splits_have_zero_cluster_leakage() -> None:
    df = pd.read_csv(SPLITS_DIR / "rgb_splits.csv")
    real_df = df[~df["is_synthetic"]]
    assert (real_df.groupby("cluster_id")["split"].nunique() == 1).all()
    assert set(df["label"].unique()) == set(RGB_CLASSES)


def test_clasificar_panel_valid_and_non_evaluable() -> None:
    df = pd.read_csv(SPLITS_DIR / "rgb_splits.csv")
    clean_sample = resolve_project_path(
        df[(df["split"] == "test") & (df["label"] == "panel limpio")].iloc[0]["image_path"]
    )
    non_eval_sample = resolve_project_path(
        df[(df["split"] == "test") & (df["label"] == "vista no evaluable")].iloc[0]["image_path"]
    )

    res_clean = clasificar_panel(clean_sample, run_yolo=True)
    assert res_clean["label"] in RGB_CLASSES
    assert 0.0 <= res_clean["confidence"] <= 1.0
    assert len(res_clean["detected_panels_crops"]) >= 1

    res_non_eval = clasificar_panel(non_eval_sample, run_yolo=False)
    assert res_non_eval["label"] in RGB_CLASSES
    # Si la etiqueta es vista no evaluable o confianza < 0.60, es_evaluable debe ser False.
    if res_non_eval["label"] == "vista no evaluable":
        assert res_non_eval["es_evaluable"] is False


def test_clasificar_termografia_ir() -> None:
    df = pd.read_csv(SPLITS_DIR / "thermal_splits.csv")
    ir_sample = resolve_project_path(df[df["split"] == "test"].iloc[0]["image_path"])
    res = clasificar_termografia(ir_sample)
    assert res["label"] in THERMAL_CLASSES
    assert 0.0 <= res["confidence"] <= 1.0


def test_vision_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(VisionInputError):
        clasificar_panel(tmp_path / "archivo_inexistente_solarguard.jpg")


def test_load_or_prepare_image_splits_regenerates_missing_cache(tmp_path) -> None:
    existing_img = tmp_path / "ok.jpg"
    existing_img.write_bytes(b"fake")
    missing_img = tmp_path / "missing_synth.jpg"

    csv_path = tmp_path / "rgb_splits.csv"
    pd.DataFrame([{"image_path": str(existing_img), "label": "panel limpio"}]).to_csv(
        csv_path, index=False
    )

    called = {"count": 0}

    def fake_prepare() -> pd.DataFrame:
        called["count"] += 1
        return pd.DataFrame([{"image_path": str(existing_img), "label": "panel limpio"}])

    df_ok = load_or_prepare_image_splits(csv_path, fake_prepare)
    assert len(df_ok) == 1
    assert called["count"] == 0

    pd.DataFrame(
        [
            {"image_path": str(existing_img), "label": "panel limpio"},
            {"image_path": str(missing_img), "label": "vista no evaluable"},
        ]
    ).to_csv(csv_path, index=False)

    df_regen = load_or_prepare_image_splits(csv_path, fake_prepare)
    assert len(df_regen) == 1
    assert called["count"] == 1

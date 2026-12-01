"""
Servidor FastAPI + SQLite para el Simulador Operativo SolarGuard AI (distribución única).

Conecta directamente la webapp React-TS (`webapp/`) con:
- Modelos entrenados reales: Regresor Tabular ML (`predecir_generacion`), YOLO + RGB (`clasificar_panel`),
  Termografía IR (`clasificar_termografia`), y RAG FAISS (`consultar_manual_solar`).
- Agente LangGraph con interrupción Human-in-the-Loop (`build_solarguard_graph`).
- Asistente conversacional con fallback Gemini (`generate_assistant_response`).
- Persistencia SQLite en `artifacts/solarguard_plant.db`.
"""

from __future__ import annotations

import math
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agents.graph import build_solarguard_graph
from src.agents.llm import generate_assistant_response, get_candidate_models
from src.agents.tools import run_simular_orden_revision
from src.api.db import (
    DEFAULT_PLANT_DB_PATH,
    PlantDatabase,
    load_test_photo_catalog,
    pick_test_photo_for_label,
)
from src.api.weather import format_sim_hour, get_weather_snapshot
from src.core.config import (
    CACHE_DIR,
    DATASETS_DIR,
    ENERGY_DISCREPANCY_THRESHOLD_PCT,
    MODELS_DIR,
    SAMPLES_DIR,
    VECTOR_STORE_DIR,
    resolve_project_path,
)
from src.core.logging_config import get_logger
from src.ml.predict_tabular import predecir_generacion
from src.rag.retriever import consultar_manual_solar
from src.vision.inference import VisionInputError, _validate_image_file

logger = get_logger(__name__)

FAULT_TYPE_TO_RGB_LABEL: Dict[str, str] = {
    "suciedad": "suciedad visible",
    "grieta": "grieta visible",
    "no_evaluable": "vista no evaluable",
}

ALLOWED_FAULT_TYPES = set(FAULT_TYPE_TO_RGB_LABEL.keys())


# ==============================================================================
# Esquemas Pydantic de entrada
# ==============================================================================


class ArrayUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    location: Optional[str] = Field(default=None, min_length=2, max_length=120)
    rows: Optional[int] = Field(default=None, ge=1, le=6)
    cols: Optional[int] = Field(default=None, ge=1, le=8)


class PanelCreateRequest(BaseModel):
    code: str = Field(..., min_length=2, max_length=32)
    grid_row: int = Field(..., ge=0, le=5)
    grid_col: int = Field(..., ge=0, le=7)
    capacity_kwh: float = Field(default=1191.07, gt=50.0, le=5000.0)
    rgb_image_path: Optional[str] = None
    rgb_photo_label: Optional[str] = None
    thermal_image_path: Optional[str] = None


class PanelUpdateRequest(BaseModel):
    code: Optional[str] = Field(default=None, min_length=2, max_length=32)
    grid_row: Optional[int] = Field(default=None, ge=0, le=5)
    grid_col: Optional[int] = Field(default=None, ge=0, le=7)
    capacity_kwh: Optional[float] = Field(default=None, gt=50.0, le=5000.0)
    rgb_image_path: Optional[str] = None
    rgb_photo_label: Optional[str] = None
    thermal_image_path: Optional[str] = None
    clear_thermal: Optional[bool] = False


class SimulationTickRequest(BaseModel):
    step_hours: float = Field(default=0.5, ge=0.0, le=6.0)


class SimulationConfigRequest(BaseModel):
    sim_hour: Optional[float] = Field(default=None, ge=5.0, le=19.5)
    cloud_factor: Optional[float] = Field(default=None, ge=0.15, le=1.0)
    weather_mode: Optional[str] = Field(default=None)
    fault_panel_id: Optional[str] = None
    fault_type: Optional[str] = None
    fault_severity_pct: Optional[float] = Field(default=None, ge=15.0, le=65.0)
    fault_active: Optional[bool] = None
    auto_swap_photo: bool = True


class InspectPanelRequest(BaseModel):
    user_query: Optional[str] = Field(default="")
    force_visual_inspection: bool = True


class HitlDecisionRequest(BaseModel):
    approved: bool
    reviewer_note: str = Field(default="", max_length=500)


class ChatRequest(BaseModel):
    panel_id: Optional[str] = None
    query: str = Field(..., min_length=1, max_length=1200)


# ==============================================================================
# Helpers de rutas seguras y serialización
# ==============================================================================


def _is_allowed_media_path(candidate: Path) -> bool:
    """Verifica estrictamente que la ruta resuelta esté dentro de `datasets/`, `data/samples/` o `artifacts/cache/`."""
    try:
        resolved = candidate.resolve()
    except OSError:
        return False
    allowed_roots = (DATASETS_DIR.resolve(), SAMPLES_DIR.resolve(), CACHE_DIR.resolve())
    return any(resolved.is_relative_to(root) for root in allowed_roots)


def _to_media_url(path_str: Optional[str]) -> Optional[str]:
    if not path_str:
        return None
    return f"/api/media?path={quote(str(path_str), safe='')}"


def _serialize_panel(panel: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(panel)
    out["rgb_image_url"] = _to_media_url(panel.get("rgb_image_path"))
    out["thermal_image_url"] = _to_media_url(panel.get("thermal_image_path"))
    return out


def _serialize_inspection(insp: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(insp)
    rgb_cls = out.get("rgb_classification")
    if isinstance(rgb_cls, dict):
        rgb_copy = dict(rgb_cls)
        crops = rgb_copy.get("detected_panels_crops") or []
        rgb_copy["crop_urls"] = [_to_media_url(c) for c in crops if c]
        out["rgb_classification"] = rgb_copy
    return out


def _recompute_plant_telemetry(
    db: PlantDatabase,
    record_tick: bool = True,
) -> Dict[str, Any]:
    """
    Evalúa la planta completa usando el regresor tabular real `predecir_generacion()`
    para cada módulo de la distribución única, aplicando la falla única si está activa.
    """
    cfg = db.get_array_config()
    weather = get_weather_snapshot(
        sim_hour=float(cfg["sim_hour"]),
        cloud_factor=float(cfg["cloud_factor"]),
        weather_mode=str(cfg["weather_mode"]),
    )
    panels = db.list_panels()

    expected_total = 0.0
    observed_total = 0.0
    anomaly_count = 0

    for idx, panel in enumerate(panels):
        cond = {
            "irradiancia": weather["irradiance"],
            "temperatura_ambiente": weather["ambient_temp"],
            "temperatura_modulo": weather["module_temp"],
            "capacidad_referencia": float(panel["capacity_kwh"]),
        }
        pred_base = predecir_generacion(
            fecha=weather["iso_timestamp"],
            condiciones=cond,
            energia_observada=None,
            panel_id=panel["code"],
        )
        expected_kwh = max(0.0, float(pred_base["expected_energy_kwh"]))

        # Variación determinista mínima por módulo (±1.2%) para telemetría realista sin falsos positivos.
        micro_drift = 1.0 + 0.012 * math.sin((idx + 1) * 1.7 + float(cfg["sim_hour"]) * 0.6)
        is_fault_target = bool(cfg["fault_active"]) and (panel["id"] == cfg.get("fault_panel_id"))
        if is_fault_target:
            factor = max(0.25, 1.0 - float(cfg["fault_severity_pct"]) / 100.0)
            observed_kwh = round(expected_kwh * factor, 2)
        else:
            observed_kwh = round(max(0.0, expected_kwh * micro_drift), 2)

        if expected_kwh > 1.0:
            discrepancy_pct = round(max(0.0, ((expected_kwh - observed_kwh) / expected_kwh) * 100.0), 2)
        else:
            discrepancy_pct = 0.0

        is_anomaly = discrepancy_pct >= ENERGY_DISCREPANCY_THRESHOLD_PCT
        if is_anomaly:
            anomaly_count += 1

        db.update_panel(
            panel["id"],
            {
                "expected_kwh": round(expected_kwh, 2),
                "observed_kwh": observed_kwh,
                "discrepancy_pct": discrepancy_pct,
                "is_anomaly": is_anomaly,
            },
        )
        expected_total += expected_kwh
        observed_total += observed_kwh

    if record_tick:
        db.record_telemetry_tick(
            {
                "sim_label": weather["sim_label"],
                "sim_hour": weather["sim_hour"],
                "irradiance": weather["irradiance"],
                "ambient_temp": weather["ambient_temp"],
                "module_temp": weather["module_temp"],
                "weather_source": weather["weather_source"],
                "expected_total_kwh": round(expected_total, 2),
                "observed_total_kwh": round(observed_total, 2),
                "anomaly_count": anomaly_count,
                "fault_active": bool(cfg["fault_active"]),
            }
        )

    return weather


def _ensure_initial_telemetry(db: PlantDatabase) -> Dict[str, Any]:
    """Si la tabla `telemetry_ticks` está vacía, genera 5 puntos históricos previos al reloj actual."""
    ticks = db.list_telemetry_ticks(limit=1)
    if ticks:
        return _recompute_plant_telemetry(db, record_tick=False)

    cfg = db.get_array_config()
    target_hour = float(cfg["sim_hour"])
    start_hour = max(6.5, target_hour - 2.0)
    step = 0.5
    cur = start_hour
    while cur < target_hour - 1e-6:
        db.update_array_config({"sim_hour": round(cur, 2)})
        _recompute_plant_telemetry(db, record_tick=True)
        cur += step
    db.update_array_config({"sim_hour": round(target_hour, 2)})
    return _recompute_plant_telemetry(db, record_tick=True)


def _sync_fault_panel_photo(
    db: PlantDatabase,
    prev_cfg: Dict[str, Any],
    new_cfg: Dict[str, Any],
    auto_swap_photo: bool,
) -> None:
    """Intercambia la foto RGB del panel en falla por una real del split `test` y restaura al desactivar."""
    if not auto_swap_photo:
        return

    prev_panel_id = prev_cfg.get("fault_panel_id")
    new_panel_id = new_cfg.get("fault_panel_id")
    prev_active = bool(prev_cfg.get("fault_active"))
    new_active = bool(new_cfg.get("fault_active"))

    # Restaurar panel previo si la falla se desactivó o cambió de panel.
    if prev_active and prev_panel_id and (not new_active or prev_panel_id != new_panel_id):
        prev_panel = db.get_panel(prev_panel_id)
        if prev_panel:
            base_path = prev_panel.get("base_rgb_image_path")
            if not base_path:
                clean = pick_test_photo_for_label("panel limpio", "rgb")
                base_path = clean["path"] if clean else None
            db.update_panel(
                prev_panel_id,
                {
                    "rgb_image_path": base_path,
                    "rgb_photo_label": Path(base_path).name if base_path else None,
                    "visual_status": "panel limpio",
                },
            )

    # Asignar foto real del split `test` correspondiente al tipo de falla activa.
    if new_active and new_panel_id:
        target = db.get_panel(new_panel_id)
        if target:
            rgb_label = FAULT_TYPE_TO_RGB_LABEL.get(str(new_cfg.get("fault_type")), "suciedad visible")
            photo = pick_test_photo_for_label(rgb_label, "rgb")
            if photo:
                updates: Dict[str, Any] = {
                    "rgb_image_path": photo["path"],
                    "rgb_photo_label": f"{photo['name']} ({rgb_label})",
                }
                if not target.get("base_rgb_image_path") and target.get("rgb_image_path"):
                    updates["base_rgb_image_path"] = target["rgb_image_path"]
                db.update_panel(new_panel_id, updates)


def _build_plant_snapshot(db: PlantDatabase, weather: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = db.get_array_config()
    if weather is None:
        weather = get_weather_snapshot(
            sim_hour=float(cfg["sim_hour"]),
            cloud_factor=float(cfg["cloud_factor"]),
            weather_mode=str(cfg["weather_mode"]),
        )
    panels = [_serialize_panel(p) for p in db.list_panels()]
    ticks = db.list_telemetry_ticks(limit=24)
    inspections = [_serialize_inspection(i) for i in db.list_inspections(limit=30)]
    pending_hitl = sum(1 for i in inspections if i["hitl_status"] == "PENDIENTE_APROBACION")

    return {
        "array_config": cfg,
        "weather": weather,
        "panels": panels,
        "telemetry_ticks": ticks,
        "inspections": inspections,
        "summary": {
            "total_panels": len(panels),
            "expected_total_kwh": round(sum(p["expected_kwh"] for p in panels), 2),
            "observed_total_kwh": round(sum(p["observed_kwh"] for p in panels), 2),
            "anomaly_count": sum(1 for p in panels if p["is_anomaly"]),
            "pending_hitl_count": pending_hitl,
        },
    }


# ==============================================================================
# Fábrica de aplicación FastAPI
# ==============================================================================


def create_app(db_path: Path = DEFAULT_PLANT_DB_PATH) -> FastAPI:
    app = FastAPI(
        title="SolarGuard AI · Operational Plant Simulator API",
        version="1.0.0",
        description="Backend FastAPI + SQLite para el simulador operativo de distribución única.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    db = PlantDatabase(db_path=db_path)
    graph = build_solarguard_graph()
    app.state.db = db
    app.state.graph = graph

    # ------------------------------------------------------------------
    # Salud e información del sistema
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def get_health() -> Dict[str, Any]:
        provider, candidates = get_candidate_models()
        return {
            "status": "ok",
            "mode": "Simulación operativa",
            "sqlite_path": str(db.db_path),
            "models": {
                "tabular": (MODELS_DIR / "tabular_best_model.joblib").exists(),
                "rgb": (MODELS_DIR / "rgb_classifier.pt").exists(),
                "yolo": (MODELS_DIR / "yolo_panel_detector.pt").exists(),
                "thermal": (MODELS_DIR / "thermal_classifier.pt").exists(),
                "faiss": (VECTOR_STORE_DIR / "solarguard.faiss").exists(),
            },
            "llm": {
                "provider": provider,
                "candidates": candidates,
            },
        }

    # ------------------------------------------------------------------
    # Media segura (datasets/ y artifacts/cache/)
    # ------------------------------------------------------------------
    @app.get("/api/media")
    def get_media(path: str = Query(..., min_length=1)) -> FileResponse:
        target = resolve_project_path(path)
        if not _is_allowed_media_path(target):
            raise HTTPException(
                status_code=403,
                detail="Ruta no permitida. Solo se sirven imágenes dentro de datasets/ o artifacts/cache/.",
            )
        resolved = target.resolve()
        if not resolved.exists() or not resolved.is_file():
            raise HTTPException(status_code=404, detail="Archivo multimedia no encontrado.")
        return FileResponse(str(resolved))

    # ------------------------------------------------------------------
    # Catálogo real del split `test`
    # ------------------------------------------------------------------
    @app.get("/api/test-catalog")
    def get_test_catalog() -> Dict[str, Any]:
        raw = load_test_photo_catalog(max_per_label=4)
        return {
            "rgb": [{**item, "url": _to_media_url(item["path"])} for item in raw["rgb"]],
            "thermal": [{**item, "url": _to_media_url(item["path"])} for item in raw["thermal"]],
        }

    # ------------------------------------------------------------------
    # Snapshot completo de la planta (distribución única)
    # ------------------------------------------------------------------
    @app.get("/api/plant")
    def get_plant() -> Dict[str, Any]:
        weather = _ensure_initial_telemetry(db)
        return _build_plant_snapshot(db, weather=weather)

    @app.patch("/api/array")
    def patch_array(body: ArrayUpdateRequest) -> Dict[str, Any]:
        updates = body.model_dump(exclude_none=True)
        db.update_array_config(updates)
        weather = _recompute_plant_telemetry(db, record_tick=False)
        return _build_plant_snapshot(db, weather=weather)

    # ------------------------------------------------------------------
    # CRUD de paneles en la distribución única
    # ------------------------------------------------------------------
    @app.post("/api/panels")
    def post_panel(body: PanelCreateRequest) -> Dict[str, Any]:
        cfg = db.get_array_config()
        if body.grid_row >= int(cfg["rows"]) or body.grid_col >= int(cfg["cols"]):
            raise HTTPException(
                status_code=400,
                detail=f"Posición ({body.grid_row}, {body.grid_col}) fuera de la geometría {cfg['rows']}×{cfg['cols']}.",
            )
        for existing in db.list_panels():
            if existing["grid_row"] == body.grid_row and existing["grid_col"] == body.grid_col:
                raise HTTPException(
                    status_code=409,
                    detail=f"La celda ({body.grid_row + 1}, {body.grid_col + 1}) ya está ocupada por {existing['code']}.",
                )
            if existing["code"].upper() == body.code.strip().upper():
                raise HTTPException(
                    status_code=409,
                    detail=f"Ya existe un módulo con el código {body.code.strip().upper()}.",
                )

        if body.rgb_image_path and not _is_allowed_media_path(Path(body.rgb_image_path)):
            raise HTTPException(status_code=403, detail="Ruta de imagen RGB fuera de directorios autorizados.")
        if body.thermal_image_path and not _is_allowed_media_path(Path(body.thermal_image_path)):
            raise HTTPException(status_code=403, detail="Ruta de imagen IR fuera de directorios autorizados.")

        panel = db.create_panel(
            code=body.code,
            grid_row=body.grid_row,
            grid_col=body.grid_col,
            capacity_kwh=body.capacity_kwh,
            rgb_image_path=body.rgb_image_path,
            rgb_photo_label=body.rgb_photo_label,
            thermal_image_path=body.thermal_image_path,
        )
        weather = _recompute_plant_telemetry(db, record_tick=False)
        return {
            "panel": _serialize_panel(db.get_panel(panel["id"]) or panel),
            "plant": _build_plant_snapshot(db, weather=weather),
        }

    @app.patch("/api/panels/{panel_id}")
    def patch_panel(panel_id: str, body: PanelUpdateRequest) -> Dict[str, Any]:
        existing = db.get_panel(panel_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Panel no encontrado.")

        updates: Dict[str, Any] = {}
        if body.code is not None:
            updates["code"] = body.code.strip().upper()
        if body.grid_row is not None:
            updates["grid_row"] = body.grid_row
        if body.grid_col is not None:
            updates["grid_col"] = body.grid_col
        if body.capacity_kwh is not None:
            updates["capacity_kwh"] = body.capacity_kwh
        if body.rgb_image_path is not None:
            if body.rgb_image_path and not _is_allowed_media_path(Path(body.rgb_image_path)):
                raise HTTPException(status_code=403, detail="Ruta de imagen RGB fuera de directorios autorizados.")
            updates["rgb_image_path"] = body.rgb_image_path
            updates["base_rgb_image_path"] = body.rgb_image_path
        if body.rgb_photo_label is not None:
            updates["rgb_photo_label"] = body.rgb_photo_label
        if body.clear_thermal:
            updates["thermal_image_path"] = None
        elif body.thermal_image_path is not None:
            if body.thermal_image_path and not _is_allowed_media_path(Path(body.thermal_image_path)):
                raise HTTPException(status_code=403, detail="Ruta de imagen IR fuera de directorios autorizados.")
            updates["thermal_image_path"] = body.thermal_image_path

        updated = db.update_panel(panel_id, updates)
        weather = _recompute_plant_telemetry(db, record_tick=False)
        return {
            "panel": _serialize_panel(updated or existing),
            "plant": _build_plant_snapshot(db, weather=weather),
        }

    @app.delete("/api/panels/{panel_id}")
    def delete_panel(panel_id: str) -> Dict[str, Any]:
        deleted = db.delete_panel(panel_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Panel no encontrado.")
        weather = _recompute_plant_telemetry(db, record_tick=False)
        return {"deleted": True, "plant": _build_plant_snapshot(db, weather=weather)}

    @app.post("/api/panels/{panel_id}/photo")
    async def upload_panel_photo(
        panel_id: str,
        kind: str = Form("rgb"),
        file: UploadFile = File(...),
    ) -> Dict[str, Any]:
        panel = db.get_panel(panel_id)
        if not panel:
            raise HTTPException(status_code=404, detail="Panel no encontrado.")
        if kind not in ("rgb", "thermal"):
            raise HTTPException(status_code=400, detail="El parámetro `kind` debe ser 'rgb' o 'thermal'.")

        suffix = Path(file.filename or "upload.jpg").suffix.lower() or ".jpg"
        if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raise HTTPException(status_code=400, detail=f"Extensión de imagen no soportada: {suffix}")

        upload_dir = CACHE_DIR / "webapp_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{panel_id}_{kind}_{uuid.uuid4().hex[:8]}{suffix}"

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="El archivo subido está vacío.")
        dest.write_bytes(content)

        try:
            _validate_image_file(str(dest))
        except VisionInputError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Imagen inválida o corrupta: {exc}") from exc

        updates: Dict[str, Any] = {}
        if kind == "rgb":
            updates["rgb_image_path"] = str(dest.resolve())
            updates["base_rgb_image_path"] = str(dest.resolve())
            updates["rgb_photo_label"] = file.filename or dest.name
        else:
            updates["thermal_image_path"] = str(dest.resolve())

        updated = db.update_panel(panel_id, updates)
        return {
            "panel": _serialize_panel(updated or panel),
            "plant": _build_plant_snapshot(db),
        }

    # ------------------------------------------------------------------
    # Simulación ambiental + inyector controlado de 1 falla a la vez
    # ------------------------------------------------------------------
    @app.post("/api/simulation/tick")
    def post_simulation_tick(body: SimulationTickRequest) -> Dict[str, Any]:
        cfg = db.get_array_config()
        next_hour = float(cfg["sim_hour"]) + float(body.step_hours)
        if next_hour > 18.5:
            next_hour = 7.0
        db.update_array_config({"sim_hour": round(next_hour, 2)})
        weather = _recompute_plant_telemetry(db, record_tick=True)
        return _build_plant_snapshot(db, weather=weather)

    @app.post("/api/simulation/config")
    def post_simulation_config(body: SimulationConfigRequest) -> Dict[str, Any]:
        prev_cfg = db.get_array_config()
        updates: Dict[str, Any] = {}

        if body.sim_hour is not None:
            updates["sim_hour"] = round(float(body.sim_hour), 2)
        if body.cloud_factor is not None:
            updates["cloud_factor"] = round(float(body.cloud_factor), 2)
        if body.weather_mode is not None:
            if body.weather_mode not in ("local", "open-meteo"):
                raise HTTPException(status_code=400, detail="weather_mode debe ser 'local' o 'open-meteo'.")
            updates["weather_mode"] = body.weather_mode
        if body.fault_panel_id is not None:
            if body.fault_panel_id and not db.get_panel(body.fault_panel_id):
                raise HTTPException(status_code=404, detail="Panel objetivo de falla no encontrado.")
            updates["fault_panel_id"] = body.fault_panel_id
        if body.fault_type is not None:
            if body.fault_type not in ALLOWED_FAULT_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Tipo de falla inválido. Permitidos: {sorted(ALLOWED_FAULT_TYPES)}",
                )
            updates["fault_type"] = body.fault_type
        if body.fault_severity_pct is not None:
            updates["fault_severity_pct"] = round(float(body.fault_severity_pct), 1)
        if body.fault_active is not None:
            updates["fault_active"] = bool(body.fault_active)
            target_hour = updates.get("sim_hour", prev_cfg["sim_hour"])
            updates["fault_onset_label"] = format_sim_hour(float(target_hour)) if body.fault_active else None

        new_cfg = db.update_array_config(updates)
        _sync_fault_panel_photo(db, prev_cfg, new_cfg, auto_swap_photo=body.auto_swap_photo)
        weather = _recompute_plant_telemetry(db, record_tick=True)
        return _build_plant_snapshot(db, weather=weather)

    @app.post("/api/simulation/reset")
    def post_simulation_reset() -> Dict[str, Any]:
        prev_cfg = db.get_array_config()
        new_cfg = db.update_array_config(
            {
                "sim_hour": 11.0,
                "cloud_factor": 0.92,
                "weather_mode": "local",
                "fault_active": False,
                "fault_onset_label": None,
            }
        )
        _sync_fault_panel_photo(db, prev_cfg, new_cfg, auto_swap_photo=True)
        db.clear_telemetry_ticks()
        weather = _ensure_initial_telemetry(db)
        return _build_plant_snapshot(db, weather=weather)

    # ------------------------------------------------------------------
    # Inspección Multimodal Real (LangGraph) + HITL
    # ------------------------------------------------------------------
    @app.post("/api/panels/{panel_id}/inspect")
    def post_inspect_panel(panel_id: str, body: InspectPanelRequest) -> Dict[str, Any]:
        panel = db.get_panel(panel_id)
        if not panel:
            raise HTTPException(status_code=404, detail="Panel no encontrado.")

        cfg = db.get_array_config()
        weather = get_weather_snapshot(
            sim_hour=float(cfg["sim_hour"]),
            cloud_factor=float(cfg["cloud_factor"]),
            weather_mode=str(cfg["weather_mode"]),
        )
        thread_id = f"sg-web-{uuid.uuid4().hex[:10]}"
        initial_state: Dict[str, Any] = {
            "panel_id": panel["code"],
            "telemetry": {
                "fecha": weather["iso_timestamp"],
                "irradiancia": weather["irradiance"],
                "temperatura_ambiente": weather["ambient_temp"],
                "temperatura_modulo": weather["module_temp"],
                "capacidad_referencia": float(panel["capacity_kwh"]),
                "energia_observada": float(panel["observed_kwh"]),
            },
            "rgb_image_path": panel.get("rgb_image_path"),
            "thermal_image_path": panel.get("thermal_image_path"),
            "user_query": (body.user_query or "").strip(),
            "force_visual_inspection": bool(body.force_visual_inspection),
            "trace_log": [],
            "errors": [],
            "guardrail_warnings": [],
        }

        t0 = time.perf_counter()
        config = {"configurable": {"thread_id": thread_id}}
        final_state = graph.invoke(initial_state, config=config)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        snap = graph.get_state(config)
        paused_hitl = bool(snap.next and "validar_tecnico" in snap.next)

        report = final_state.get("structured_report") or {}
        rgb_cls = final_state.get("rgb_classification")
        ir_cls = final_state.get("thermal_classification")
        hitl_status = "PENDIENTE_APROBACION" if paused_hitl else str(report.get("estado_orden", "NO_REQUERIDA"))

        if isinstance(rgb_cls, dict) and rgb_cls.get("label"):
            db.update_panel(
                panel_id,
                {
                    "visual_status": str(rgb_cls["label"]),
                    "confidence": float(rgb_cls.get("confidence", 0.0)),
                },
            )

        saved = db.save_inspection(
            {
                "panel_id": panel["id"],
                "panel_code": panel["code"],
                "thread_id": thread_id,
                "latency_ms": latency_ms,
                "rgb_label": rgb_cls.get("label") if isinstance(rgb_cls, dict) else None,
                "rgb_confidence": rgb_cls.get("confidence") if isinstance(rgb_cls, dict) else None,
                "thermal_label": ir_cls.get("label") if isinstance(ir_cls, dict) else None,
                "report": report,
                "trace_log": final_state.get("trace_log", []),
                "retrieved_docs": final_state.get("retrieved_docs", []),
                "rgb_classification": rgb_cls,
                "thermal_classification": ir_cls,
                "hitl_status": hitl_status,
                "reviewer_note": "",
                "order_id": None,
            }
        )
        return {
            "inspection": _serialize_inspection(saved),
            "plant": _build_plant_snapshot(db, weather=weather),
        }

    @app.post("/api/inspections/{thread_id}/hitl")
    def post_inspection_hitl(thread_id: str, body: HitlDecisionRequest) -> Dict[str, Any]:
        existing = db.get_inspection_by_thread(thread_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Inspección no encontrada.")
        if existing["hitl_status"] != "PENDIENTE_APROBACION":
            raise HTTPException(
                status_code=409,
                detail=f"Esta inspección ya fue resuelta con estado '{existing['hitl_status']}'.",
            )

        config = {"configurable": {"thread_id": thread_id}}
        snap = graph.get_state(config)
        note = body.reviewer_note.strip() or (
            "Aprobado por operador en consola web" if body.approved else "Rechazado por operador en consola web"
        )

        if snap.next and "validar_tecnico" in snap.next:
            graph.update_state(
                config,
                {
                    "human_approved": bool(body.approved),
                    "human_reviewer_note": note,
                },
            )
            resumed = graph.invoke(None, config=config)
            report = resumed.get("structured_report") or existing["report"]
            trace_log = resumed.get("trace_log") or existing["trace_log"]
            order_rec = resumed.get("order_record")
            order_id = order_rec.get("order_id") if isinstance(order_rec, dict) else None
            hitl_status = "EMITIDA" if (body.approved and order_id) else "RECHAZADA_POR_TECNICO"
        else:
            # Fallback resiliente si el proceso backend se reinició y el checkpointer en memoria se limpió.
            report = dict(existing["report"])
            trace_log = list(existing["trace_log"])
            order_id = None
            if body.approved:
                rgb_cls = existing.get("rgb_classification") or {}
                ir_cls = existing.get("thermal_classification")
                prioridad = "ALTA" if (
                    rgb_cls.get("label") == "grieta visible"
                    or (ir_cls and ir_cls.get("label") != "Normal térmico")
                ) else "MEDIA"
                order = run_simular_orden_revision(
                    panel=existing["panel_code"],
                    diagnostico=f"Visual={report.get('condicion_visual')}",
                    pasos_revision=report.get("pasos_revision", []),
                    citas=report.get("citas", []),
                    prioridad=prioridad,
                    approved_by_human=True,
                    reviewer_note=note,
                    has_thermal_evidence=(ir_cls is not None),
                )
                order_id = order["order_id"]
                report["estado_orden"] = f"EMITIDA ({order_id})"
                trace_log.append(f"[validar_tecnico] [HITL] Técnico APROBÓ la propuesta. Nota='{note}'")
                trace_log.append(f"[simular_orden_revision] Orden simulada emitida: {order_id}")
                hitl_status = "EMITIDA"
            else:
                report["estado_orden"] = "RECHAZADA_POR_TECNICO"
                trace_log.append(f"[validar_tecnico] [HITL] Técnico RECHAZÓ la orden. Nota='{note}'")
                hitl_status = "RECHAZADA_POR_TECNICO"

        updated = db.update_inspection_hitl(
            thread_id=thread_id,
            report=report,
            trace_log=trace_log,
            hitl_status=hitl_status,
            reviewer_note=note,
            order_id=order_id,
        )
        return {
            "inspection": _serialize_inspection(updated or existing),
            "plant": _build_plant_snapshot(db),
        }

    # ------------------------------------------------------------------
    # Asistente contextual rápido por panel (RAG + Gemini fallback)
    # ------------------------------------------------------------------
    @app.get("/api/chat")
    def get_chat(panel_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        return {"messages": db.list_chat_messages(panel_id=panel_id)}

    @app.post("/api/chat")
    def post_chat(body: ChatRequest) -> Dict[str, Any]:
        panel_id = body.panel_id or None
        history = db.list_chat_messages(panel_id=panel_id)

        case_state: Optional[Dict[str, Any]] = None
        if panel_id:
            panel = db.get_panel(panel_id)
            latest_insp = db.get_latest_inspection_for_panel(panel_id)
            if latest_insp:
                case_state = {
                    "panel_id": latest_insp["panel_code"],
                    "structured_report": latest_insp["report"],
                    "rgb_image_path": panel.get("rgb_image_path") if panel else None,
                    "thermal_image_path": panel.get("thermal_image_path") if panel else None,
                    "telemetry": {
                        "energia_observada": panel.get("observed_kwh") if panel else None,
                    },
                    "uncertainty_flag": bool(latest_insp["report"].get("incertidumbre_activa")),
                }

        rag_res = consultar_manual_solar(body.query.strip(), top_k=3)
        gen = generate_assistant_response(
            query=body.query.strip(),
            rag_res=rag_res,
            case_state=case_state,
            chat_history=history,
        )

        user_msg = db.append_chat_message(panel_id=panel_id, role="user", content=body.query.strip())
        asst_msg = db.append_chat_message(
            panel_id=panel_id,
            role="assistant",
            content=gen["answer"],
            model_used=gen["model_used"],
            citations=rag_res.get("citations", []),
            breakdown=gen["breakdown"],
            quick_followups=gen["quick_followups"],
        )
        return {
            "user_message": user_msg,
            "assistant_message": asst_msg,
            "messages": db.list_chat_messages(panel_id=panel_id),
        }

    @app.delete("/api/chat")
    def delete_chat(panel_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
        db.clear_chat_messages(panel_id=panel_id)
        return {"cleared": True, "messages": []}

    return app


app = create_app()

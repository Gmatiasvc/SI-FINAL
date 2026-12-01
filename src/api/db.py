"""
Capa de persistencia SQLite para el Simulador Operativo de Planta FV (distribución única).

Tablas:
- `array_config`: fila única (`id = 1`) con geometría, reloj solar, nubosidad y falla única.
- `panels`: módulos registrados en la distribución única con sus fotos y telemetría vigente.
- `telemetry_ticks`: historial cronológico de la simulación operativa.
- `inspections`: auditoría de ejecuciones LangGraph, citas RAG y decisiones HITL.
- `chat_messages`: historial persistente del asistente contextual por panel.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.core.config import ARTIFACTS_DIR, SPLITS_DIR, resolve_project_path
from src.core.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_PLANT_DB_PATH: Path = ARTIFACTS_DIR / "solarguard_plant.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_test_photo_catalog(max_per_label: int = 4) -> Dict[str, List[Dict[str, str]]]:
    """Carga un catálogo curado de fotografías reales del split `test` (RGB e IR)."""
    catalog: Dict[str, List[Dict[str, str]]] = {"rgb": [], "thermal": []}

    rgb_csv = SPLITS_DIR / "rgb_splits.csv"
    if rgb_csv.exists():
        df_rgb = pd.read_csv(rgb_csv)
        test_rgb = df_rgb[df_rgb["split"] == "test"]
        for label in ["panel limpio", "suciedad visible", "grieta visible", "vista no evaluable"]:
            sub = test_rgb[test_rgb["label"] == label].head(max_per_label)
            for idx, (_, row) in enumerate(sub.iterrows(), start=1):
                p = resolve_project_path(str(row["image_path"]))
                if p.exists():
                    catalog["rgb"].append(
                        {
                            "id": f"rgb-{label.replace(' ', '-')}-{idx}",
                            "label": label,
                            "name": p.name,
                            "path": str(p.resolve()),
                        }
                    )

    ir_csv = SPLITS_DIR / "thermal_splits.csv"
    if ir_csv.exists():
        df_ir = pd.read_csv(ir_csv)
        test_ir = df_ir[df_ir["split"] == "test"]
        for label in ["Normal térmico", "Hotspot / Celda crítica", "Fallo de diodo / Bypass"]:
            sub = test_ir[test_ir["label"] == label].head(max_per_label)
            for idx, (_, row) in enumerate(sub.iterrows(), start=1):
                p = resolve_project_path(str(row["image_path"]))
                if p.exists():
                    catalog["thermal"].append(
                        {
                            "id": f"ir-{idx}-{p.stem}",
                            "label": label,
                            "name": p.name,
                            "path": str(p.resolve()),
                        }
                    )
    return catalog


def pick_test_photo_for_label(label: str, kind: str = "rgb") -> Optional[Dict[str, str]]:
    """Devuelve la primera fotografía real del split `test` para una etiqueta dada."""
    cat = load_test_photo_catalog(max_per_label=3)
    for item in cat.get(kind, []):
        if item["label"] == label:
            return item
    return None


class PlantDatabase:
    """Repositorio SQLite síncrono seguro para la webapp de distribución única."""

    def __init__(self, db_path: Path = DEFAULT_PLANT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_default_distribution()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS array_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    name TEXT NOT NULL,
                    location TEXT NOT NULL,
                    rows INTEGER NOT NULL,
                    cols INTEGER NOT NULL,
                    sim_hour REAL NOT NULL,
                    cloud_factor REAL NOT NULL,
                    weather_mode TEXT NOT NULL,
                    fault_panel_id TEXT,
                    fault_type TEXT NOT NULL,
                    fault_severity_pct REAL NOT NULL,
                    fault_active INTEGER NOT NULL,
                    fault_onset_label TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS panels (
                    id TEXT PRIMARY KEY,
                    code TEXT NOT NULL UNIQUE,
                    grid_row INTEGER NOT NULL,
                    grid_col INTEGER NOT NULL,
                    capacity_kwh REAL NOT NULL,
                    rgb_image_path TEXT,
                    rgb_photo_label TEXT,
                    base_rgb_image_path TEXT,
                    thermal_image_path TEXT,
                    expected_kwh REAL NOT NULL DEFAULT 0.0,
                    observed_kwh REAL NOT NULL DEFAULT 0.0,
                    discrepancy_pct REAL NOT NULL DEFAULT 0.0,
                    is_anomaly INTEGER NOT NULL DEFAULT 0,
                    visual_status TEXT NOT NULL DEFAULT 'panel limpio',
                    confidence REAL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS telemetry_ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sim_label TEXT NOT NULL,
                    sim_hour REAL NOT NULL,
                    irradiance REAL NOT NULL,
                    ambient_temp REAL NOT NULL,
                    module_temp REAL NOT NULL,
                    weather_source TEXT NOT NULL,
                    expected_total_kwh REAL NOT NULL,
                    observed_total_kwh REAL NOT NULL,
                    anomaly_count INTEGER NOT NULL,
                    fault_active INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY,
                    panel_id TEXT NOT NULL,
                    panel_code TEXT NOT NULL,
                    thread_id TEXT NOT NULL UNIQUE,
                    latency_ms REAL NOT NULL,
                    rgb_label TEXT,
                    rgb_confidence REAL,
                    thermal_label TEXT,
                    report_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    retrieved_docs_json TEXT NOT NULL,
                    rgb_classification_json TEXT,
                    thermal_classification_json TEXT,
                    hitl_status TEXT NOT NULL,
                    reviewer_note TEXT DEFAULT '',
                    order_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    panel_id TEXT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_used TEXT,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    breakdown_json TEXT,
                    quick_followups_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                """
            )

    def _seed_default_distribution(self) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM array_config WHERE id = 1").fetchone()
            if row is not None:
                return

            now = _utc_now()
            clean_photo = pick_test_photo_for_label("panel limpio", "rgb")
            clean_path = clean_photo["path"] if clean_photo else None
            clean_name = clean_photo["name"] if clean_photo else None

            conn.execute(
                """
                INSERT INTO array_config (
                    id, name, location, rows, cols, sim_hour, cloud_factor, weather_mode,
                    fault_panel_id, fault_type, fault_severity_pct, fault_active,
                    fault_onset_label, updated_at
                ) VALUES (1, ?, ?, 2, 4, 11.0, 0.92, 'local', 'panel-3', 'suciedad', 36.0, 0, NULL, ?)
                """,
                ("Arreglo Piloto Norte · String A", "Trujillo · Simulación Operativa", now),
            )

            idx = 1
            for r in range(2):
                for c in range(4):
                    conn.execute(
                        """
                        INSERT INTO panels (
                            id, code, grid_row, grid_col, capacity_kwh,
                            rgb_image_path, rgb_photo_label, base_rgb_image_path,
                            thermal_image_path, visual_status, updated_at
                        ) VALUES (?, ?, ?, ?, 1191.07, ?, ?, ?, NULL, 'panel limpio', ?)
                        """,
                        (
                            f"panel-{idx}",
                            f"STR-A-P0{idx}",
                            r,
                            c,
                            clean_path,
                            clean_name,
                            clean_path,
                            now,
                        ),
                    )
                    idx += 1

    # ------------------------------------------------------------------
    # Array Config (Distribución única)
    # ------------------------------------------------------------------
    def get_array_config(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM array_config WHERE id = 1").fetchone()
            assert row is not None
            d = dict(row)
            d["fault_active"] = bool(d["fault_active"])
            return d

    def update_array_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {
            "name",
            "location",
            "rows",
            "cols",
            "sim_hour",
            "cloud_factor",
            "weather_mode",
            "fault_panel_id",
            "fault_type",
            "fault_severity_pct",
            "fault_active",
            "fault_onset_label",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return self.get_array_config()
        if "fault_active" in filtered:
            filtered["fault_active"] = 1 if filtered["fault_active"] else 0
        filtered["updated_at"] = _utc_now()
        set_clause = ", ".join(f"{k} = ?" for k in filtered.keys())
        values = list(filtered.values())
        with self._connect() as conn:
            conn.execute(f"UPDATE array_config SET {set_clause} WHERE id = 1", values)
        return self.get_array_config()

    # ------------------------------------------------------------------
    # Panels CRUD
    # ------------------------------------------------------------------
    def list_panels(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM panels ORDER BY grid_row ASC, grid_col ASC, code ASC"
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["is_anomaly"] = bool(d["is_anomaly"])
                out.append(d)
            return out

    def get_panel(self, panel_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM panels WHERE id = ?", (panel_id,)).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["is_anomaly"] = bool(d["is_anomaly"])
            return d

    def create_panel(
        self,
        code: str,
        grid_row: int,
        grid_col: int,
        capacity_kwh: float,
        rgb_image_path: Optional[str] = None,
        rgb_photo_label: Optional[str] = None,
        thermal_image_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        panel_id = f"panel-{uuid.uuid4().hex[:8]}"
        now = _utc_now()
        if rgb_image_path is None:
            clean = pick_test_photo_for_label("panel limpio", "rgb")
            if clean:
                rgb_image_path = clean["path"]
                rgb_photo_label = clean["name"]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO panels (
                    id, code, grid_row, grid_col, capacity_kwh,
                    rgb_image_path, rgb_photo_label, base_rgb_image_path,
                    thermal_image_path, visual_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'panel limpio', ?)
                """,
                (
                    panel_id,
                    code.strip().upper(),
                    int(grid_row),
                    int(grid_col),
                    float(capacity_kwh),
                    rgb_image_path,
                    rgb_photo_label,
                    rgb_image_path,
                    thermal_image_path,
                    now,
                ),
            )
        created = self.get_panel(panel_id)
        assert created is not None
        return created

    def update_panel(self, panel_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        allowed = {
            "code",
            "grid_row",
            "grid_col",
            "capacity_kwh",
            "rgb_image_path",
            "rgb_photo_label",
            "base_rgb_image_path",
            "thermal_image_path",
            "expected_kwh",
            "observed_kwh",
            "discrepancy_pct",
            "is_anomaly",
            "visual_status",
            "confidence",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return self.get_panel(panel_id)
        if "is_anomaly" in filtered:
            filtered["is_anomaly"] = 1 if filtered["is_anomaly"] else 0
        filtered["updated_at"] = _utc_now()
        set_clause = ", ".join(f"{k} = ?" for k in filtered.keys())
        values = list(filtered.values()) + [panel_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE panels SET {set_clause} WHERE id = ?", values)
        return self.get_panel(panel_id)

    def delete_panel(self, panel_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM panels WHERE id = ?", (panel_id,))
            cfg = self.get_array_config()
            if cfg.get("fault_panel_id") == panel_id:
                conn.execute(
                    "UPDATE array_config SET fault_panel_id = NULL, fault_active = 0, fault_onset_label = NULL WHERE id = 1"
                )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Telemetry ticks
    # ------------------------------------------------------------------
    def record_telemetry_tick(self, tick: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_ticks (
                    sim_label, sim_hour, irradiance, ambient_temp, module_temp,
                    weather_source, expected_total_kwh, observed_total_kwh,
                    anomaly_count, fault_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tick["sim_label"],
                    float(tick["sim_hour"]),
                    float(tick["irradiance"]),
                    float(tick["ambient_temp"]),
                    float(tick["module_temp"]),
                    tick["weather_source"],
                    float(tick["expected_total_kwh"]),
                    float(tick["observed_total_kwh"]),
                    int(tick["anomaly_count"]),
                    1 if tick.get("fault_active") else 0,
                    _utc_now(),
                ),
            )

    def list_telemetry_ticks(self, limit: int = 24) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telemetry_ticks ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for r in reversed(rows):
                d = dict(r)
                d["fault_active"] = bool(d["fault_active"])
                out.append(d)
            return out

    def clear_telemetry_ticks(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM telemetry_ticks")

    # ------------------------------------------------------------------
    # Inspections & HITL Orders
    # ------------------------------------------------------------------
    def save_inspection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        insp_id = payload.get("id") or f"insp-{uuid.uuid4().hex[:8]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inspections (
                    id, panel_id, panel_code, thread_id, latency_ms,
                    rgb_label, rgb_confidence, thermal_label,
                    report_json, trace_json, retrieved_docs_json,
                    rgb_classification_json, thermal_classification_json,
                    hitl_status, reviewer_note, order_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    insp_id,
                    payload["panel_id"],
                    payload["panel_code"],
                    payload["thread_id"],
                    float(payload["latency_ms"]),
                    payload.get("rgb_label"),
                    payload.get("rgb_confidence"),
                    payload.get("thermal_label"),
                    json.dumps(payload["report"], ensure_ascii=False),
                    json.dumps(payload.get("trace_log", []), ensure_ascii=False),
                    json.dumps(payload.get("retrieved_docs", []), ensure_ascii=False),
                    json.dumps(payload.get("rgb_classification"), ensure_ascii=False),
                    json.dumps(payload.get("thermal_classification"), ensure_ascii=False),
                    payload["hitl_status"],
                    payload.get("reviewer_note", ""),
                    payload.get("order_id"),
                    now,
                    now,
                ),
            )
        rec = self.get_inspection_by_thread(payload["thread_id"])
        assert rec is not None
        return rec

    def update_inspection_hitl(
        self,
        thread_id: str,
        report: Dict[str, Any],
        trace_log: List[str],
        hitl_status: str,
        reviewer_note: str,
        order_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE inspections
                SET report_json = ?, trace_json = ?, hitl_status = ?,
                    reviewer_note = ?, order_id = ?, updated_at = ?
                WHERE thread_id = ?
                """,
                (
                    json.dumps(report, ensure_ascii=False),
                    json.dumps(trace_log, ensure_ascii=False),
                    hitl_status,
                    reviewer_note,
                    order_id,
                    _utc_now(),
                    thread_id,
                ),
            )
        return self.get_inspection_by_thread(thread_id)

    def _hydrate_inspection(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        return {
            "id": d["id"],
            "panel_id": d["panel_id"],
            "panel_code": d["panel_code"],
            "thread_id": d["thread_id"],
            "latency_ms": d["latency_ms"],
            "rgb_label": d["rgb_label"],
            "rgb_confidence": d["rgb_confidence"],
            "thermal_label": d["thermal_label"],
            "report": json.loads(d["report_json"]),
            "trace_log": json.loads(d["trace_json"]),
            "retrieved_docs": json.loads(d["retrieved_docs_json"]),
            "rgb_classification": json.loads(d["rgb_classification_json"])
            if d["rgb_classification_json"]
            else None,
            "thermal_classification": json.loads(d["thermal_classification_json"])
            if d["thermal_classification_json"]
            else None,
            "hitl_status": d["hitl_status"],
            "reviewer_note": d["reviewer_note"],
            "order_id": d["order_id"],
            "created_at": d["created_at"],
            "updated_at": d["updated_at"],
        }

    def get_inspection_by_thread(self, thread_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE thread_id = ?", (thread_id,)
            ).fetchone()
            return self._hydrate_inspection(row) if row else None

    def get_latest_inspection_for_panel(self, panel_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE panel_id = ? ORDER BY created_at DESC LIMIT 1",
                (panel_id,),
            ).fetchone()
            return self._hydrate_inspection(row) if row else None

    def list_inspections(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [self._hydrate_inspection(r) for r in rows]

    # ------------------------------------------------------------------
    # Contextual Chat History
    # ------------------------------------------------------------------
    def list_chat_messages(self, panel_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if panel_id:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE panel_id = ? ORDER BY id ASC",
                    (panel_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chat_messages WHERE panel_id IS NULL ORDER BY id ASC"
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                out.append(
                    {
                        "id": d["id"],
                        "panel_id": d["panel_id"],
                        "role": d["role"],
                        "content": d["content"],
                        "model_used": d["model_used"],
                        "citations": json.loads(d["citations_json"] or "[]"),
                        "breakdown": json.loads(d["breakdown_json"])
                        if d["breakdown_json"]
                        else None,
                        "quick_followups": json.loads(d["quick_followups_json"] or "[]"),
                        "created_at": d["created_at"],
                    }
                )
            return out

    def append_chat_message(
        self,
        panel_id: Optional[str],
        role: str,
        content: str,
        model_used: Optional[str] = None,
        citations: Optional[List[str]] = None,
        breakdown: Optional[Dict[str, Any]] = None,
        quick_followups: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    panel_id, role, content, model_used,
                    citations_json, breakdown_json, quick_followups_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    panel_id,
                    role,
                    content,
                    model_used,
                    json.dumps(citations or [], ensure_ascii=False),
                    json.dumps(breakdown, ensure_ascii=False) if breakdown else None,
                    json.dumps(quick_followups or [], ensure_ascii=False),
                    now,
                ),
            )
            msg_id = cur.lastrowid
        return {
            "id": msg_id,
            "panel_id": panel_id,
            "role": role,
            "content": content,
            "model_used": model_used,
            "citations": citations or [],
            "breakdown": breakdown,
            "quick_followups": quick_followups or [],
            "created_at": now,
        }

    def clear_chat_messages(self, panel_id: Optional[str] = None) -> None:
        with self._connect() as conn:
            if panel_id:
                conn.execute("DELETE FROM chat_messages WHERE panel_id = ?", (panel_id,))
            else:
                conn.execute("DELETE FROM chat_messages WHERE panel_id IS NULL")

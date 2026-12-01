"""
Pruebas de integración de la API FastAPI + SQLite (`src/api/server.py`).

Verifica:
- Salud del sistema y catálogo de fotos reales del split `test`.
- Snapshot de distribución única (geometría editable, CRUD de paneles, subida de foto RGB).
- Protección contra path traversal en `/api/media`.
- Simulación ambiental con `predecir_generacion()` real e inyección controlada de 1 falla.
- Inspección multimodal LangGraph + flujo Human-in-the-Loop (aprobación) aislado en `tmp_path`.
- Asistente contextual rápido por panel (RAG + historial persistente + limpieza).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api.server import create_app


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Crea un TestClient aislado con SQLite y archivo de órdenes temporales en `tmp_path`."""
    monkeypatch.setenv("SOLARGUARD_LLM_PROVIDER", "offline")

    tmp_orders = tmp_path / "test_revision_orders.json"
    from src.agents import graph as graph_module
    from src.agents import tools as tools_module

    orig_simular = tools_module.run_simular_orden_revision

    def _isolated_simular(*args, **kwargs):
        kwargs["orders_path"] = tmp_orders
        return orig_simular(*args, **kwargs)

    monkeypatch.setattr(tools_module, "ORDERS_FILE", tmp_orders)
    monkeypatch.setattr(graph_module, "run_simular_orden_revision", _isolated_simular)

    app = create_app(db_path=tmp_path / "test_plant.db")
    return TestClient(app)


def test_health_and_test_catalog(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] == "Simulación operativa"
    assert data["models"]["tabular"] is True
    assert data["models"]["faiss"] is True

    cat_resp = api_client.get("/api/test-catalog")
    assert cat_resp.status_code == 200
    cat = cat_resp.json()
    assert len(cat["rgb"]) > 0
    assert len(cat["thermal"]) > 0


def test_media_path_traversal_blocked(api_client: TestClient) -> None:
    resp = api_client.get("/api/media", params={"path": "/etc/passwd"})
    assert resp.status_code == 403

    resp2 = api_client.get("/api/media", params={"path": "../../.env"})
    assert resp2.status_code == 403


def test_single_distribution_crud_and_upload(api_client: TestClient) -> None:
    plant = api_client.get("/api/plant").json()
    assert plant["array_config"]["rows"] == 2
    assert plant["array_config"]["cols"] == 4
    assert len(plant["panels"]) == 8
    assert len(plant["telemetry_ticks"]) >= 5

    # Expandir geometría única a 3x4 y registrar un panel nuevo en (2, 0)
    patch_res = api_client.patch("/api/array", json={"rows": 3, "cols": 4, "name": "Arreglo Test"})
    assert patch_res.status_code == 200
    assert patch_res.json()["array_config"]["rows"] == 3

    create_res = api_client.post(
        "/api/panels",
        json={"code": "STR-A-P09", "grid_row": 2, "grid_col": 0, "capacity_kwh": 1200.0},
    )
    assert create_res.status_code == 200
    new_panel = create_res.json()["panel"]
    assert new_panel["code"] == "STR-A-P09"

    # Subir foto RGB válida en memoria
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(35, 90, 150)).save(buf, format="JPEG")
    buf.seek(0)
    up_res = api_client.post(
        f"/api/panels/{new_panel['id']}/photo",
        data={"kind": "rgb"},
        files={"file": ("captura_campo.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert up_res.status_code == 200
    assert up_res.json()["panel"]["rgb_photo_label"] == "captura_campo.jpg"

    # Eliminar el panel creado
    del_res = api_client.delete(f"/api/panels/{new_panel['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_simulation_tick_and_single_fault_injection(api_client: TestClient) -> None:
    initial = api_client.get("/api/plant").json()
    target_panel = initial["panels"][2]["id"]

    # Activar falla única de suciedad con 38% de severidad
    cfg_res = api_client.post(
        "/api/simulation/config",
        json={
            "sim_hour": 12.0,
            "cloud_factor": 0.95,
            "fault_panel_id": target_panel,
            "fault_type": "suciedad",
            "fault_severity_pct": 38.0,
            "fault_active": True,
        },
    )
    assert cfg_res.status_code == 200
    snap = cfg_res.json()
    assert snap["array_config"]["fault_active"] is True
    assert snap["summary"]["anomaly_count"] == 1

    faulted = next(p for p in snap["panels"] if p["id"] == target_panel)
    assert faulted["is_anomaly"] is True
    assert faulted["discrepancy_pct"] >= 35.0

    # Avanzar 30 min
    tick_res = api_client.post("/api/simulation/tick", json={"step_hours": 0.5})
    assert tick_res.status_code == 200
    assert tick_res.json()["array_config"]["sim_hour"] == 12.5

    # Reset restaura estado nominal
    reset_res = api_client.post("/api/simulation/reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["array_config"]["fault_active"] is False
    assert reset_res.json()["summary"]["anomaly_count"] == 0


def test_real_langgraph_inspect_and_hitl_approval(api_client: TestClient) -> None:
    plant = api_client.get("/api/plant").json()
    target_panel = plant["panels"][2]["id"]

    # Inyectar falla de suciedad para que exista anomalía + foto de suciedad real del split test
    api_client.post(
        "/api/simulation/config",
        json={
            "sim_hour": 12.0,
            "fault_panel_id": target_panel,
            "fault_type": "suciedad",
            "fault_severity_pct": 38.0,
            "fault_active": True,
        },
    )

    insp_res = api_client.post(
        f"/api/panels/{target_panel}/inspect",
        json={"user_query": "Revisar pérdida de generación en módulo", "force_visual_inspection": True},
    )
    assert insp_res.status_code == 200
    insp = insp_res.json()["inspection"]
    assert insp["panel_id"] == target_panel
    assert len(insp["trace_log"]) >= 4

    # Si pausó en HITL, probar aprobación humana
    if insp["hitl_status"] == "PENDIENTE_APROBACION":
        hitl_res = api_client.post(
            f"/api/inspections/{insp['thread_id']}/hitl",
            json={"approved": True, "reviewer_note": "Verificado en prueba automatizada"},
        )
        assert hitl_res.status_code == 200
        resolved = hitl_res.json()["inspection"]
        assert resolved["hitl_status"] == "EMITIDA"
        assert resolved["order_id"] is not None


def test_contextual_chat_persistence_and_clear(api_client: TestClient) -> None:
    plant = api_client.get("/api/plant").json()
    panel_id = plant["panels"][0]["id"]

    chat_res = api_client.post(
        "/api/chat",
        json={
            "panel_id": panel_id,
            "query": "¿Cómo limpiar un panel con suciedad visible de forma segura?",
        },
    )
    assert chat_res.status_code == 200
    payload = chat_res.json()
    assert len(payload["messages"]) == 2
    assert payload["assistant_message"]["role"] == "assistant"
    assert len(payload["assistant_message"]["citations"]) >= 1

    # Verificar persistencia en GET /api/chat
    get_res = api_client.get("/api/chat", params={"panel_id": panel_id})
    assert get_res.status_code == 200
    assert len(get_res.json()["messages"]) == 2

    # Limpiar historial
    del_res = api_client.delete("/api/chat", params={"panel_id": panel_id})
    assert del_res.status_code == 200
    assert del_res.json()["messages"] == []

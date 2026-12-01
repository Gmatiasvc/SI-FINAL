import type {
  FaultInjectionConfig,
  HitlOrderStatus,
  InspectionExecution,
  SolarArray,
  SolarPanel,
  WeatherSnapshot,
} from "../types/solarguard";

const API_BASE = "/api";

export interface BackendStatus {
  connected: boolean;
  sqliteReady: boolean;
  mode: "fastapi-sqlite" | "scaffold-preview";
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export const solarGuardApi = {
  async checkHealth(): Promise<BackendStatus> {
    try {
      const data = await requestJson<{ sqlite_ready?: boolean }>(`${API_BASE}/health`);
      return {
        connected: true,
        sqliteReady: Boolean(data.sqlite_ready),
        mode: "fastapi-sqlite",
      };
    } catch {
      return {
        connected: false,
        sqliteReady: false,
        mode: "scaffold-preview",
      };
    }
  },

  async createPanel(
    arrayInfo: SolarArray,
    panel: SolarPanel,
  ): Promise<{ persistedInSqlite: boolean }> {
    try {
      await requestJson(`${API_BASE}/panels`, {
        method: "POST",
        body: JSON.stringify({ array_id: arrayInfo.id, panel }),
      });
      return { persistedInSqlite: true };
    } catch {
      return { persistedInSqlite: false };
    }
  },

  async uploadPanelPhoto(
    panelId: string,
    file: File,
    kind: "rgb" | "thermal",
  ): Promise<{ url: string; persistedInSqlite: boolean }> {
    const localUrl = URL.createObjectURL(file);
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("kind", kind);
      const res = await fetch(`${API_BASE}/panels/${panelId}/photo`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error("Upload endpoint unavailable");
      const data = (await res.json()) as { photo_url?: string };
      return { url: data.photo_url ?? localUrl, persistedInSqlite: true };
    } catch {
      return { url: localUrl, persistedInSqlite: false };
    }
  },

  async runLangGraphInspection(
    panel: SolarPanel,
    weather: WeatherSnapshot,
    fault: FaultInjectionConfig,
  ): Promise<InspectionExecution> {
    try {
      return await requestJson<InspectionExecution>(`${API_BASE}/panels/${panel.id}/inspect`, {
        method: "POST",
        body: JSON.stringify({ panel, weather, fault }),
      });
    } catch {
      // Respuesta de vista previa del scaffold cuando aún no se conecta el backend FastAPI.
      const isFaultTarget = fault.active && fault.targetPanelId === panel.id;
      const inferredLabel = isFaultTarget
        ? fault.faultType === "grieta"
          ? "grieta visible"
          : "suciedad visible"
        : panel.visualStatus === "normal"
          ? "panel limpio"
          : panel.visualStatus;

      const needsHitl = panel.isAnomaly || isFaultTarget;
      const estadoOrden: HitlOrderStatus = needsHitl ? "PENDIENTE_APROBACION" : "NO_REQUERIDA";

      return {
        threadId: `preview-${panel.code.toLowerCase()}-${Date.now().toString(36)}`,
        panelId: panel.id,
        latencyMs: 184,
        report: {
          panel: panel.code,
          energia_esperada: `${panel.expectedKwh.toFixed(1)} kWh/h (±18.4 kWh/h)`,
          desviacion: `-${panel.discrepancyPct.toFixed(1)}%`,
          condicion_visual: `${inferredLabel} (confianza 0.94)`,
          condicion_termica: panel.thermalPhotoUrl ? "Hotspot / Celda crítica (0.88)" : null,
          pasos_revision: needsHitl
            ? inferredLabel === "grieta visible"
              ? [
                  "Acordonar el módulo y prohibir limpieza húmeda hasta medir aislamiento (Megger).",
                  "Inspeccionar lámina posterior (backsheet) y planificar reemplazo del panel.",
                ]
              : [
                  "Verificar lecturas Voc/Isc en caja combinadora sin abrir circuitos bajo carga.",
                  "Programar limpieza con agua desmineralizada (< 50 ppm TDS) en baja irradiancia.",
                ]
            : ["Operación dentro de línea base (< 15%). Mantener monitoreo horario."],
          citas: needsHitl
            ? [
                inferredLabel === "grieta visible"
                  ? "Guia_Inspeccion_Visual_Paneles_RGB.pdf (p. 3)"
                  : "Guia_Inspeccion_Visual_Paneles_RGB.pdf (p. 2)",
                "Manual_Mantenimiento_Inversor_FV_2026.pdf (p. 2)",
              ]
            : ["Manual_Mantenimiento_Inversor_FV_2026.pdf (p. 1)"],
          incertidumbre_activa: false,
          requiere_aprobacion_humana: needsHitl,
          estado_orden: estadoOrden,
          respaldo_documental: true,
          advertencias_seguridad: [
            "Vista previa del scaffold: conecta FastAPI (/api/panels/:id/inspect) para inferencia PyTorch/LangGraph real.",
          ],
        },
        traceLog: [
          "[validar_entradas] Telemetría e imagen RGB validadas",
          `[predecir_energia] esperada=${panel.expectedKwh.toFixed(1)} kWh/h, observada=${panel.observedKwh.toFixed(1)}, deficit=${panel.discrepancyPct.toFixed(1)}%`,
          needsHitl
            ? `[detectar_y_clasificar_rgb] label='${inferredLabel}', conf=0.940`
            : "[redactar_reporte_normal] Discrepancia < 15%, visión omitida",
          ...(needsHitl
            ? [
                "[consultar_rag] 2 fragmentos recuperados con cita exacta",
                "[generar_propuesta_revision] Pausado en interrupt_before=['validar_tecnico']",
              ]
            : []),
        ],
      };
    }
  },

  async submitHitlDecision(
    threadId: string,
    approved: boolean,
    note: string,
  ): Promise<{ status: HitlOrderStatus; orderId?: string }> {
    try {
      return await requestJson<{ status: HitlOrderStatus; orderId?: string }>(
        `${API_BASE}/inspections/${threadId}/hitl`,
        {
          method: "POST",
          body: JSON.stringify({ approved, note }),
        },
      );
    } catch {
      return {
        status: approved ? "APROBADA_POR_TECNICO" : "RECHAZADA_POR_TECNICO",
        orderId: approved ? `ORD-SIM-${Date.now().toString().slice(-5)}` : undefined,
      };
    }
  },
};

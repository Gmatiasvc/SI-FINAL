import {
  Bot,
  Camera,
  CheckCircle2,
  Cpu,
  ImagePlus,
  Pencil,
  ShieldAlert,
  Trash2,
  XCircle,
} from "lucide-react";
import { useRef, useState } from "react";
import type {
  InspectionRecord,
  PanelRecord,
  TestCatalogResponse,
} from "../types/solarguard";

interface InspectorDrawerProps {
  panel: PanelRecord | null;
  latestInspection: InspectionRecord | null;
  catalog: TestCatalogResponse;
  inspecting: boolean;
  hitlBusy: boolean;
  onEditPanel: (panel: PanelRecord) => void;
  onDeletePanel: (panelId: string) => Promise<void>;
  onUploadPhoto: (panelId: string, file: File, kind: "rgb" | "thermal") => Promise<PanelRecord>;
  onAssignCatalogPhoto: (
    panelId: string,
    path: string,
    label: string,
    kind: "rgb" | "thermal",
  ) => Promise<void>;
  onClearThermal: (panelId: string) => Promise<void>;
  onInspect: (panelId: string, userQuery: string) => Promise<InspectionRecord | null>;
  onHitlDecision: (
    threadId: string,
    approved: boolean,
    note: string,
  ) => Promise<InspectionRecord | null>;
  onOpenAssistant: (panelId: string) => void;
}

export function InspectorDrawer({
  panel,
  latestInspection,
  catalog,
  inspecting,
  hitlBusy,
  onEditPanel,
  onDeletePanel,
  onUploadPhoto,
  onAssignCatalogPhoto,
  onClearThermal,
  onInspect,
  onHitlDecision,
  onOpenAssistant,
}: InspectorDrawerProps) {
  const [queryDraft, setQueryDraft] = useState("");
  const [reviewerNote, setReviewerNote] = useState("");
  const [pickerMode, setPickerMode] = useState<"none" | "rgb" | "thermal">("none");
  const [confirmDelete, setConfirmDelete] = useState(false);

  const rgbInputRef = useRef<HTMLInputElement | null>(null);
  const irInputRef = useRef<HTMLInputElement | null>(null);

  if (!panel) {
    return (
      <aside className="card inspector-card" aria-label="Inspector de panel">
        <h2 className="card-title-sm">Inspector de Módulo</h2>
        <p className="empty-copy">
          Selecciona un módulo en la matriz de la distribución única o registra uno nuevo para
          inspeccionarlo con LangGraph.
        </p>
      </aside>
    );
  }

  const isPendingHitl = latestInspection?.hitl_status === "PENDIENTE_APROBACION";
  const cropUrls = latestInspection?.rgb_classification?.crop_urls ?? [];

  const handleFileChange = async (
    e: React.ChangeEvent<HTMLInputElement>,
    kind: "rgb" | "thermal",
  ) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    await onUploadPhoto(panel.id, file, kind);
  };

  return (
    <aside className="card inspector-card" aria-label={`Inspector del panel ${panel.code}`}>
      <div className="inspector-head">
        <div>
          <div className="inspector-code-row">
            <h2 className="mono inspector-code">{panel.code}</h2>
            <span
              className={`status-tag ${
                panel.is_anomaly ? "status-tag--alert" : "status-tag--nominal"
              }`}
            >
              {panel.is_anomaly ? `DÉFICIT -${panel.discrepancy_pct.toFixed(1)}%` : "NOMINAL"}
            </span>
          </div>
          <p className="card-subtitle">
            Posición F{panel.grid_row + 1}·C{panel.grid_col + 1} · Capacidad{" "}
            <span className="mono">{panel.capacity_kwh.toFixed(0)} kWh</span>
          </p>
        </div>

        <div className="icon-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onEditPanel(panel)}
            title="Editar metadatos del panel"
          >
            <Pencil size={13} aria-hidden="true" />
            <span>Editar</span>
          </button>

          {confirmDelete ? (
            <button
              type="button"
              className="btn btn-danger btn-sm"
              onClick={async () => {
                setConfirmDelete(false);
                await onDeletePanel(panel.id);
              }}
            >
              Confirmar
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setConfirmDelete(true)}
              title="Eliminar panel de la distribución"
              aria-label={`Eliminar panel ${panel.code}`}
            >
              <Trash2 size={13} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      {/* KPI Strip */}
      <div className="inspector-kpis">
        <div className="kpi-mini">
          <span className="kpi-k">Esperada ML</span>
          <strong className="mono kpi-v">{panel.expected_kwh.toFixed(1)} kWh/h</strong>
        </div>
        <div className="kpi-mini">
          <span className="kpi-k">Observada</span>
          <strong className={`mono kpi-v ${panel.is_anomaly ? "text-alert" : "text-nominal"}`}>
            {panel.observed_kwh.toFixed(1)} kWh/h
          </strong>
        </div>
        <div className="kpi-mini">
          <span className="kpi-k">Estado visual</span>
          <strong className="kpi-v">{panel.visual_status}</strong>
        </div>
      </div>

      {/* Photo evidence */}
      <div className="photo-section">
        <div className="photo-frame">
          {panel.rgb_image_url ? (
            <img
              src={panel.rgb_image_url}
              alt={`Fotografía RGB del módulo ${panel.code}`}
              className="photo-img"
            />
          ) : (
            <div className="photo-empty">Sin fotografía RGB asignada</div>
          )}
          <div className="photo-caption">
            <span>RGB: {panel.rgb_photo_label ?? "Sin etiqueta"}</span>
            {panel.confidence !== null && (
              <span className="mono">conf {(panel.confidence * 100).toFixed(0)}%</span>
            )}
          </div>
        </div>

        {(panel.thermal_image_url || cropUrls.length > 0) && (
          <div className="photo-thumbs">
            {cropUrls[0] && (
              <div className="thumb-box">
                <img src={cropUrls[0]} alt="Recorte YOLO del panel" />
                <span>Recorte YOLO</span>
              </div>
            )}
            {panel.thermal_image_url && (
              <div className="thumb-box">
                <img src={panel.thermal_image_url} alt="Termografía IR del módulo" />
                <div className="thumb-bar">
                  <span>Termografía IR</span>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => void onClearThermal(panel.id)}
                  >
                    Quitar
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        <div className="photo-actions">
          <input
            ref={rgbInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp,image/bmp"
            className="sr-only"
            onChange={(e) => void handleFileChange(e, "rgb")}
          />
          <input
            ref={irInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp,image/bmp"
            className="sr-only"
            onChange={(e) => void handleFileChange(e, "thermal")}
          />

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => rgbInputRef.current?.click()}
          >
            <ImagePlus size={13} aria-hidden="true" />
            <span>Subir RGB</span>
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setPickerMode((m) => (m === "rgb" ? "none" : "rgb"))}
          >
            <Camera size={13} aria-hidden="true" />
            <span>Catálogo test (RGB)</span>
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setPickerMode((m) => (m === "thermal" ? "none" : "thermal"))}
          >
            <span>IR opcional</span>
          </button>
        </div>

        {pickerMode !== "none" && (
          <div className="catalog-picker">
            <div className="catalog-head">
              <strong>
                Seleccionar foto real del split <code>test</code> (
                {pickerMode === "rgb" ? "RGB" : "Termografía IR"})
              </strong>
              <div className="catalog-head-actions">
                {pickerMode === "thermal" && (
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => irInputRef.current?.click()}
                  >
                    Subir IR propia
                  </button>
                )}
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => setPickerMode("none")}
                >
                  Cerrar
                </button>
              </div>
            </div>
            <div className="catalog-grid">
              {(pickerMode === "rgb" ? catalog.rgb : catalog.thermal).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="catalog-item"
                  onClick={async () => {
                    await onAssignCatalogPhoto(panel.id, item.path, item.name, pickerMode);
                    setPickerMode("none");
                  }}
                >
                  <img src={item.url} alt={item.label} loading="lazy" />
                  <span>{item.label}</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* LangGraph Inspection Trigger */}
      <div className="inspect-trigger-box">
        <label className="control-label" htmlFor="inspect-query">
          Nota o consulta opcional para el agente LangGraph
        </label>
        <input
          id="inspect-query"
          type="text"
          placeholder="Ej. Evaluar protocolo de limpieza o riesgo eléctrico..."
          value={queryDraft}
          onChange={(e) => setQueryDraft(e.target.value)}
        />
        <div className="inspect-btn-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={inspecting}
            onClick={() => void onInspect(panel.id, queryDraft)}
          >
            <Cpu size={15} aria-hidden="true" />
            <span>
              {inspecting ? "Ejecutando MoE LangGraph..." : "Ejecutar inspección LangGraph"}
            </span>
          </button>

          <button
            type="button"
            className="btn"
            onClick={() => onOpenAssistant(panel.id)}
            title="Abrir el Asistente RAG con el contexto de este módulo"
          >
            <Bot size={15} aria-hidden="true" />
            <span>Consultar</span>
          </button>
        </div>
      </div>

      {/* Latest Inspection Report + HITL Gate */}
      {latestInspection && (
        <div className="report-box">
          <div className="report-head">
            <strong>Último diagnóstico ({Math.round(latestInspection.latency_ms)} ms)</strong>
            <span
              className={`status-tag ${
                isPendingHitl
                  ? "status-tag--amber"
                  : latestInspection.hitl_status === "EMITIDA"
                    ? "status-tag--nominal"
                    : "status-tag--neutral"
              }`}
            >
              {latestInspection.report.estado_orden}
            </span>
          </div>

          <ul className="report-steps">
            {latestInspection.report.pasos_revision.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ul>

          {latestInspection.report.citas.length > 0 && (
            <div className="citations-row" aria-label="Citas documentales RAG">
              {latestInspection.report.citas.map((cita) => (
                <span key={cita} className="cita-chip">
                  {cita}
                </span>
              ))}
            </div>
          )}

          {latestInspection.report.advertencias_seguridad.length > 0 && (
            <div className="safety-alert" role="note">
              <ShieldAlert size={14} aria-hidden="true" />
              <span>{latestInspection.report.advertencias_seguridad.join(" · ")}</span>
            </div>
          )}

          {isPendingHitl && (
            <div className="hitl-gate">
              <div className="hitl-gate-title">
                Validación Humana Obligatoria (Human-in-the-Loop)
              </div>
              <p className="hitl-gate-copy">
                El agente pausó antes de emitir la orden simulada. No se ejecuta ninguna
                desconexión eléctrica automatizada.
              </p>
              <input
                type="text"
                placeholder="Nota del técnico revisor (ej. Programado con EPP dieléctrico)..."
                value={reviewerNote}
                onChange={(e) => setReviewerNote(e.target.value)}
              />
              <div className="hitl-actions">
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={hitlBusy}
                  onClick={async () => {
                    await onHitlDecision(latestInspection.thread_id, true, reviewerNote);
                    setReviewerNote("");
                  }}
                >
                  <CheckCircle2 size={14} aria-hidden="true" />
                  <span>Aprobar y emitir orden</span>
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={hitlBusy}
                  onClick={async () => {
                    await onHitlDecision(latestInspection.thread_id, false, reviewerNote);
                    setReviewerNote("");
                  }}
                >
                  <XCircle size={14} aria-hidden="true" />
                  <span>Rechazar</span>
                </button>
              </div>
            </div>
          )}

          <details className="trace-details">
            <summary>
              Ver trazas LangGraph ({latestInspection.trace_log.length} nodos) y evidencia RAG
            </summary>
            <ol className="trace-list mono">
              {latestInspection.trace_log.map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ol>
          </details>
        </div>
      )}
    </aside>
  );
}

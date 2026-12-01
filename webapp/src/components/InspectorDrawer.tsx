import { useState, type ChangeEvent } from "react";
import { BookOpen, Check, Cpu, ShieldAlert, Upload, X } from "lucide-react";
import type { InspectionExecution, SolarPanel } from "../types/solarguard";

interface InspectorDrawerProps {
  panel: SolarPanel | null;
  inspection: InspectionExecution | null;
  isInspecting: boolean;
  onUploadPhoto: (panelId: string, file: File, kind: "rgb" | "thermal") => void;
  onRunInspection: (panel: SolarPanel) => void;
  onHitlDecision: (threadId: string, approved: boolean, note: string) => void;
}

export function InspectorDrawer({
  panel,
  inspection,
  isInspecting,
  onUploadPhoto,
  onRunInspection,
  onHitlDecision,
}: InspectorDrawerProps) {
  const [reviewerNote, setReviewerNote] = useState("Confirmado desde consola de planta.");

  if (!panel) {
    return (
      <aside className="panel-surface inspector-empty">
        <p className="muted-copy">Selecciona un panel del arreglo para inspeccionarlo.</p>
      </aside>
    );
  }

  const handleFile = (kind: "rgb" | "thermal") => (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadPhoto(panel.id, file, kind);
    }
  };

  const report = inspection?.panelId === panel.id ? inspection.report : null;

  return (
    <aside className="panel-surface inspector-panel" aria-label="Inspector del panel seleccionado">
      <div className="section-head">
        <div>
          <h2>{panel.code}</h2>
          <p className="muted-copy">
            Capacidad <span className="mono-num">{panel.capacityKwh} kWh/h</span> · Fila{" "}
            {panel.row + 1}, Col {panel.col + 1}
          </p>
        </div>
        <button
          type="button"
          className="btn btn-primary"
          disabled={isInspecting}
          onClick={() => onRunInspection(panel)}
        >
          <Cpu size={15} />
          {isInspecting ? "Evaluando..." : "Ejecutar LangGraph"}
        </button>
      </div>

      <div className="upload-grid">
        <label className="upload-slot">
          <Upload size={15} />
          <span>{panel.rgbPhotoName ? `RGB: ${panel.rgbPhotoName}` : "Subir foto RGB"}</span>
          <input type="file" accept="image/png,image/jpeg,image/webp" onChange={handleFile("rgb")} />
        </label>

        <label className="upload-slot">
          <Upload size={15} />
          <span>{panel.thermalPhotoUrl ? "IR cargada" : "Subir IR (opcional)"}</span>
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={handleFile("thermal")}
          />
        </label>
      </div>

      {panel.rgbPhotoUrl && (
        <div className="photo-preview">
          <img src={panel.rgbPhotoUrl} alt={`Captura RGB de ${panel.code}`} />
        </div>
      )}

      {report ? (
        <div className="report-block">
          <div className="report-kpis">
            <div>
              <span className="metric-key">Diagnóstico visual</span>
              <strong>{report.condicion_visual}</strong>
            </div>
            <div>
              <span className="metric-key">Estado HITL</span>
              <strong className="mono-id">{report.estado_orden}</strong>
            </div>
          </div>

          <div className="report-section">
            <h3>Pasos sugeridos</h3>
            <ul>
              {report.pasos_revision.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ul>
          </div>

          {report.citas.length > 0 && (
            <div className="citation-row">
              {report.citas.map((cita) => (
                <span key={cita} className="citation-chip">
                  <BookOpen size={12} />
                  {cita}
                </span>
              ))}
            </div>
          )}

          {report.advertencias_seguridad.length > 0 && (
            <div className="guardrail-note">
              <ShieldAlert size={14} />
              <span>{report.advertencias_seguridad[0]}</span>
            </div>
          )}

          {report.estado_orden === "PENDIENTE_APROBACION" && inspection && (
            <div className="hitl-box">
              <h3>Validación técnica (Human-in-the-Loop)</h3>
              <input
                type="text"
                className="text-input"
                value={reviewerNote}
                onChange={(e) => setReviewerNote(e.target.value)}
                placeholder="Nota del técnico revisor"
              />
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => onHitlDecision(inspection.threadId, true, reviewerNote)}
                >
                  <Check size={15} />
                  Aprobar orden
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => onHitlDecision(inspection.threadId, false, reviewerNote)}
                >
                  <X size={15} />
                  Rechazar
                </button>
              </div>
            </div>
          )}

          <details className="trace-details">
            <summary>Trazas LangGraph ({inspection?.latencyMs} ms)</summary>
            <ul className="trace-list">
              {inspection?.traceLog.map((tr, idx) => (
                <li key={idx} className="mono-trace">
                  {tr}
                </li>
              ))}
            </ul>
          </details>
        </div>
      ) : (
        <div className="empty-report">
          <p className="muted-copy">
            Ejecuta <strong>LangGraph</strong> o inyecta la falla demostrativa para revisar
            predicción ML, clasificación visual, citas RAG y orden HITL.
          </p>
        </div>
      )}
    </aside>
  );
}

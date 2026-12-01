import { CheckCircle2, Download, XCircle } from "lucide-react";
import { useState } from "react";
import type { InspectionRecord } from "../types/solarguard";

interface OrdersLogViewProps {
  inspections: InspectionRecord[];
  hitlBusyThread: string | null;
  onHitlDecision: (
    threadId: string,
    approved: boolean,
    note: string,
  ) => Promise<InspectionRecord | null>;
}

type FilterStatus = "todas" | "pendiente" | "emitida" | "rechazada" | "otras";

function downloadTextFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function buildMarkdownReport(insp: InspectionRecord): string {
  const lines = [
    `# Reporte de Inspección SolarGuard AI — ${insp.panel_code}`,
    "",
    `- **Thread ID:** \`${insp.thread_id}\``,
    `- **Estado HITL / Orden:** ${insp.report.estado_orden}`,
    `- **Orden ID:** ${insp.order_id ?? "N/A"}`,
    `- **Latencia MoE:** ${Math.round(insp.latency_ms)} ms`,
    `- **Energía esperada:** ${insp.report.energia_esperada}`,
    `- **Desviación:** ${insp.report.desviacion}`,
    `- **Condición visual RGB:** ${insp.report.condicion_visual}`,
    `- **Condición térmica IR:** ${insp.report.condicion_termica ?? "No evaluada"}`,
    `- **Nota de revisor:** ${insp.reviewer_note || "Sin nota"}`,
    "",
    "## Pasos de revisión recomendados",
    ...insp.report.pasos_revision.map((s, i) => `${i + 1}. ${s}`),
    "",
    "## Citas documentales verificables (RAG)",
    ...(insp.report.citas.length > 0
      ? insp.report.citas.map((c) => `- ${c}`)
      : ["- Sin respaldo documental"]),
    "",
    "## Trazas de ejecución LangGraph",
    ...insp.trace_log.map((t) => `- ${t}`),
  ];
  return lines.join("\n");
}

export function OrdersLogView({
  inspections,
  hitlBusyThread,
  onHitlDecision,
}: OrdersLogViewProps) {
  const [filter, setFilter] = useState<FilterStatus>("todas");
  const [noteByThread, setNoteByThread] = useState<Record<string, string>>({});

  const filtered = inspections.filter((insp) => {
    if (filter === "todas") return true;
    if (filter === "pendiente") return insp.hitl_status === "PENDIENTE_APROBACION";
    if (filter === "emitida") return insp.hitl_status === "EMITIDA";
    if (filter === "rechazada") return insp.hitl_status === "RECHAZADA_POR_TECNICO";
    return !["PENDIENTE_APROBACION", "EMITIDA", "RECHAZADA_POR_TECNICO"].includes(
      insp.hitl_status,
    );
  });

  return (
    <section className="card" aria-labelledby="orders-log-heading">
      <div className="card-header">
        <div>
          <h1 id="orders-log-heading" className="card-title">
            Bitácora de Inspecciones y Órdenes HITL
          </h1>
          <p className="card-subtitle">
            Historial persistido en SQLite con trazabilidad LangGraph, citas RAG y exportación
            técnica (.md / .json). Ninguna orden ejecuta desconexión eléctrica automatizada.
          </p>
        </div>

        <div className="filter-pills" role="group" aria-label="Filtrar inspecciones">
          {(
            [
              ["todas", "Todas"],
              ["pendiente", "Pendiente HITL"],
              ["emitida", "Emitidas"],
              ["rechazada", "Rechazadas"],
              ["otras", "Normal / Incertidumbre"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={`filter-pill ${filter === key ? "filter-pill--active" : ""}`}
              onClick={() => setFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <p className="empty-copy">
          No hay registros para este filtro. Selecciona un módulo en &ldquo;Arreglo Único&rdquo; y
          ejecuta una inspección LangGraph.
        </p>
      ) : (
        <div className="orders-list">
          {filtered.map((insp) => {
            const isPending = insp.hitl_status === "PENDIENTE_APROBACION";
            const busy = hitlBusyThread === insp.thread_id;

            return (
              <article key={insp.id} className="order-row-card">
                <div className="order-row-top">
                  <div className="order-row-id">
                    <span className="mono order-panel-code">{insp.panel_code}</span>
                    <span
                      className={`status-tag ${
                        isPending
                          ? "status-tag--amber"
                          : insp.hitl_status === "EMITIDA"
                            ? "status-tag--nominal"
                            : "status-tag--neutral"
                      }`}
                    >
                      {insp.report.estado_orden}
                    </span>
                    <span className="mono text-muted order-meta">
                      {new Date(insp.created_at).toLocaleString("es-PE")} ·{" "}
                      {Math.round(insp.latency_ms)} ms
                    </span>
                  </div>

                  <div className="order-export-actions">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        downloadTextFile(
                          `${insp.panel_code}_${insp.thread_id}.md`,
                          buildMarkdownReport(insp),
                          "text/markdown;charset=utf-8",
                        )
                      }
                    >
                      <Download size={13} aria-hidden="true" />
                      <span>.MD</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        downloadTextFile(
                          `${insp.panel_code}_${insp.thread_id}.json`,
                          JSON.stringify(insp, null, 2),
                          "application/json;charset=utf-8",
                        )
                      }
                    >
                      <Download size={13} aria-hidden="true" />
                      <span>.JSON</span>
                    </button>
                  </div>
                </div>

                <div className="order-summary-grid">
                  <div>
                    <span className="kpi-k">Esperada ML</span>
                    <div className="mono">{insp.report.energia_esperada}</div>
                  </div>
                  <div>
                    <span className="kpi-k">Desviación</span>
                    <div className="mono">{insp.report.desviacion}</div>
                  </div>
                  <div>
                    <span className="kpi-k">Visión RGB</span>
                    <div>{insp.report.condicion_visual}</div>
                  </div>
                  <div>
                    <span className="kpi-k">Termografía IR</span>
                    <div>{insp.report.condicion_termica ?? "No evaluada"}</div>
                  </div>
                </div>

                {insp.report.citas.length > 0 && (
                  <div className="citations-row">
                    {insp.report.citas.map((c) => (
                      <span key={c} className="cita-chip">
                        {c}
                      </span>
                    ))}
                  </div>
                )}

                {isPending && (
                  <div className="hitl-inline-bar">
                    <input
                      type="text"
                      placeholder="Nota de validación humana..."
                      value={noteByThread[insp.thread_id] ?? ""}
                      onChange={(e) =>
                        setNoteByThread((prev) => ({
                          ...prev,
                          [insp.thread_id]: e.target.value,
                        }))
                      }
                    />
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={busy}
                      onClick={() =>
                        void onHitlDecision(
                          insp.thread_id,
                          true,
                          noteByThread[insp.thread_id] ?? "",
                        )
                      }
                    >
                      <CheckCircle2 size={14} aria-hidden="true" />
                      <span>Aprobar</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={busy}
                      onClick={() =>
                        void onHitlDecision(
                          insp.thread_id,
                          false,
                          noteByThread[insp.thread_id] ?? "",
                        )
                      }
                    >
                      <XCircle size={14} aria-hidden="true" />
                      <span>Rechazar</span>
                    </button>
                  </div>
                )}

                {insp.reviewer_note && !isPending && (
                  <p className="reviewer-note-line">
                    <strong>Nota del revisor:</strong> {insp.reviewer_note}
                  </p>
                )}

                <details className="trace-details">
                  <summary>Pasos ({insp.report.pasos_revision.length}) y trazas LangGraph</summary>
                  <ul className="report-steps">
                    {insp.report.pasos_revision.map((s, idx) => (
                      <li key={idx}>{s}</li>
                    ))}
                  </ul>
                  <ol className="trace-list mono">
                    {insp.trace_log.map((t, idx) => (
                      <li key={idx}>{t}</li>
                    ))}
                  </ol>
                </details>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}

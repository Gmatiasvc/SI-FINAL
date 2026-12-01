import { Send, Trash2 } from "lucide-react";
import { useState } from "react";
import type { ChatMessage, HealthResponse, PanelRecord } from "../types/solarguard";

interface PanelAssistantProps {
  panels: PanelRecord[];
  scopePanelId: string | null;
  onChangeScopePanelId: (panelId: string | null) => void;
  messages: ChatMessage[];
  loading: boolean;
  health: HealthResponse | null;
  onSend: (query: string) => Promise<void>;
  onClear: () => Promise<void>;
}

const STARTER_PROMPTS = [
  "¿Cómo limpiar un panel con suciedad visible sin dañar el vidrio?",
  "¿Se puede aplicar limpieza húmeda si hay grieta visible?",
  "¿Qué criterios Delta-T confirman un hotspot térmico crítico?",
  "¿Qué EPP y protocolo LOTO exige la normativa antes de intervenir?",
];

export function PanelAssistant({
  panels,
  scopePanelId,
  onChangeScopePanelId,
  messages,
  loading,
  health,
  onSend,
  onClear,
}: PanelAssistantProps) {
  const [draft, setDraft] = useState("");

  const activePanel = panels.find((p) => p.id === scopePanelId) ?? null;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed || loading) return;
    setDraft("");
    await onSend(trimmed);
  };

  return (
    <section className="card assistant-card" aria-labelledby="assistant-heading">
      <div className="card-header">
        <div>
          <h1 id="assistant-heading" className="card-title">
            Asistente Técnico Contextual (RAG + LLM)
          </h1>
          <p className="card-subtitle">
            Respuestas breves con respaldo verificable en FAISS{" "}
            {health?.llm ? `· Proveedor: ${health.llm.provider}` : ""}
            {activePanel ? ` · Contexto activo: ${activePanel.code}` : " · Contexto: Planta general"}
          </p>
        </div>

        <div className="assistant-toolbar">
          <label className="scope-select-wrap">
            <span className="control-label">Panel en contexto</span>
            <select
              value={scopePanelId ?? ""}
              onChange={(e) => onChangeScopePanelId(e.target.value || null)}
            >
              <option value="">Planta general (sin panel específico)</option>
              {panels.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.code} — {p.is_anomaly ? `Anomalía -${p.discrepancy_pct.toFixed(1)}%` : "Nominal"}
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void onClear()}
            disabled={messages.length === 0 || loading}
          >
            <Trash2 size={13} aria-hidden="true" />
            <span>Limpiar historial</span>
          </button>
        </div>
      </div>

      <div className="chat-thread" role="log" aria-live="polite">
        {messages.length === 0 ? (
          <div className="chat-empty">
            <p>
              Haz una consulta operativa sobre mantenimiento, seguridad eléctrica, limpieza o
              diagnóstico del módulo seleccionado.
            </p>
            <div className="starter-grid">
              {STARTER_PROMPTS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="starter-chip"
                  disabled={loading}
                  onClick={() => void onSend(q)}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((m) => (
            <article
              key={m.id}
              className={`chat-bubble ${
                m.role === "user" ? "chat-bubble--user" : "chat-bubble--assistant"
              }`}
            >
              <div className="chat-bubble-head">
                <strong>{m.role === "user" ? "Operador" : "SolarGuard AI"}</strong>
                {m.model_used && <span className="mono chat-model-tag">{m.model_used}</span>}
              </div>

              <div className="chat-bubble-body">{m.content}</div>

              {m.citations.length > 0 && (
                <div className="citations-row">
                  {m.citations.map((c) => (
                    <span key={c} className="cita-chip">
                      {c}
                    </span>
                  ))}
                </div>
              )}

              {m.breakdown && (
                <details className="trace-details">
                  <summary>Ver desglose técnico (ML · Visión · RAG)</summary>
                  <div className="breakdown-grid">
                    {m.breakdown.ml_items.length > 0 && (
                      <div>
                        <strong>ML Tabular</strong>
                        <ul>
                          {m.breakdown.ml_items.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {m.breakdown.vision_items.length > 0 && (
                      <div>
                        <strong>Visión / HITL</strong>
                        <ul>
                          {m.breakdown.vision_items.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    <div>
                      <strong>RAG ({m.breakdown.rag_docs.length} fragmentos)</strong>
                      <p className="text-muted">{m.breakdown.rag_status}</p>
                    </div>
                  </div>
                </details>
              )}

              {m.role === "assistant" && m.quick_followups.length > 0 && (
                <div className="followup-row">
                  {m.quick_followups.map((f) => (
                    <button
                      key={f.label}
                      type="button"
                      className="followup-btn"
                      disabled={loading}
                      onClick={() => void onSend(f.prompt)}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
              )}
            </article>
          ))
        )}
      </div>

      <form className="chat-composer" onSubmit={submit}>
        <label htmlFor="chat-input" className="sr-only">
          Escribe tu consulta técnica
        </label>
        <input
          id="chat-input"
          type="text"
          placeholder="Pregunta sobre protocolos de limpieza, seguridad LOTO, grietas o termografía..."
          value={draft}
          disabled={loading}
          onChange={(e) => setDraft(e.target.value)}
        />
        <button type="submit" className="btn btn-primary" disabled={loading || !draft.trim()}>
          <Send size={14} aria-hidden="true" />
          <span>{loading ? "Consultando..." : "Enviar"}</span>
        </button>
      </form>
    </section>
  );
}

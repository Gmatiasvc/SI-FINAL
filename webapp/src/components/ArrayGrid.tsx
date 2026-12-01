import { Camera, Plus, Settings2 } from "lucide-react";
import { useState } from "react";
import type { ArrayConfig, PanelRecord } from "../types/solarguard";

interface ArrayGridProps {
  config: ArrayConfig;
  panels: PanelRecord[];
  selectedPanelId: string | null;
  onSelectPanel: (panelId: string) => void;
  onOpenCreateAt: (row: number, col: number) => void;
  onUpdateArray: (payload: {
    name?: string;
    location?: string;
    rows?: number;
    cols?: number;
  }) => Promise<void>;
}

export function ArrayGrid({
  config,
  panels,
  selectedPanelId,
  onSelectPanel,
  onOpenCreateAt,
  onUpdateArray,
}: ArrayGridProps) {
  const [editingMeta, setEditingMeta] = useState(false);
  const [nameDraft, setNameDraft] = useState(config.name);
  const [locationDraft, setLocationDraft] = useState(config.location);
  const [rowsDraft, setRowsDraft] = useState(config.rows);
  const [colsDraft, setColsDraft] = useState(config.cols);

  const panelBySlot = new Map<string, PanelRecord>();
  for (const p of panels) {
    panelBySlot.set(`${p.grid_row}-${p.grid_col}`, p);
  }

  const findFirstEmptySlot = (): { row: number; col: number } | null => {
    for (let r = 0; r < config.rows; r += 1) {
      for (let c = 0; c < config.cols; c += 1) {
        if (!panelBySlot.has(`${r}-${c}`)) return { row: r, col: c };
      }
    }
    return null;
  };

  const firstEmpty = findFirstEmptySlot();

  const openEditor = () => {
    setNameDraft(config.name);
    setLocationDraft(config.location);
    setRowsDraft(config.rows);
    setColsDraft(config.cols);
    setEditingMeta(true);
  };

  const saveMeta = async (e: React.FormEvent) => {
    e.preventDefault();
    await onUpdateArray({
      name: nameDraft.trim() || config.name,
      location: locationDraft.trim() || config.location,
      rows: rowsDraft,
      cols: colsDraft,
    });
    setEditingMeta(false);
  };

  const slots: Array<{ row: number; col: number; panel?: PanelRecord }> = [];
  for (let r = 0; r < config.rows; r += 1) {
    for (let c = 0; c < config.cols; c += 1) {
      slots.push({ row: r, col: c, panel: panelBySlot.get(`${r}-${c}`) });
    }
  }

  return (
    <section className="card" aria-labelledby="array-heading">
      <div className="card-header">
        <div>
          <h1 id="array-heading" className="card-title">
            {config.name}
          </h1>
          <p className="card-subtitle">
            {config.location} · Matriz única {config.rows}×{config.cols} ({panels.length}/
            {config.rows * config.cols} módulos registrados)
          </p>
        </div>

        <div className="card-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => (editingMeta ? setEditingMeta(false) : openEditor())}
          >
            <Settings2 size={14} aria-hidden="true" />
            <span>Geometría</span>
          </button>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={!firstEmpty}
            onClick={() => firstEmpty && onOpenCreateAt(firstEmpty.row, firstEmpty.col)}
            title={
              firstEmpty
                ? "Registrar nuevo panel en la primera celda libre"
                : "Amplía filas o columnas en Geometría para añadir más módulos"
            }
          >
            <Plus size={14} aria-hidden="true" />
            <span>Registrar panel</span>
          </button>
        </div>
      </div>

      {editingMeta && (
        <form className="inline-editor" onSubmit={saveMeta}>
          <label className="field-inline">
            <span>Nombre del arreglo</span>
            <input
              type="text"
              value={nameDraft}
              onChange={(e) => setNameDraft(e.target.value)}
              required
              minLength={2}
            />
          </label>
          <label className="field-inline">
            <span>Ubicación / etiqueta</span>
            <input
              type="text"
              value={locationDraft}
              onChange={(e) => setLocationDraft(e.target.value)}
              required
              minLength={2}
            />
          </label>
          <label className="field-inline field-inline--narrow">
            <span>Filas (1–6)</span>
            <input
              type="number"
              min={1}
              max={6}
              value={rowsDraft}
              onChange={(e) => setRowsDraft(Number(e.target.value))}
            />
          </label>
          <label className="field-inline field-inline--narrow">
            <span>Columnas (1–8)</span>
            <input
              type="number"
              min={1}
              max={8}
              value={colsDraft}
              onChange={(e) => setColsDraft(Number(e.target.value))}
            />
          </label>
          <div className="inline-editor-actions">
            <button type="submit" className="btn btn-primary btn-sm">
              Guardar distribución
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setEditingMeta(false)}
            >
              Cancelar
            </button>
          </div>
        </form>
      )}

      <div
        className="array-matrix"
        style={{
          gridTemplateColumns: `repeat(${Math.min(config.cols, 4)}, minmax(0, 1fr))`,
        }}
        role="grid"
        aria-label="Matriz de módulos fotovoltaicos de la distribución única"
      >
        {slots.map(({ row, col, panel }) => {
          if (!panel) {
            return (
              <button
                key={`empty-${row}-${col}`}
                type="button"
                className="panel-cell panel-cell--empty"
                onClick={() => onOpenCreateAt(row, col)}
              >
                <span className="mono cell-pos">
                  F{row + 1}·C{col + 1}
                </span>
                <span className="cell-empty-cta">+ Registrar aquí</span>
              </button>
            );
          }

          const isSelected = panel.id === selectedPanelId;
          const isFault = panel.is_anomaly;

          return (
            <button
              key={panel.id}
              type="button"
              className={`panel-cell ${isFault ? "panel-cell--alert" : ""} ${
                isSelected ? "panel-cell--selected" : ""
              }`}
              onClick={() => onSelectPanel(panel.id)}
              aria-pressed={isSelected}
            >
              <div className="cell-top">
                <span className="mono cell-code">{panel.code}</span>
                {panel.rgb_image_url && (
                  <span className="cell-photo-dot" title="Fotografía RGB registrada">
                    <Camera size={12} aria-hidden="true" />
                  </span>
                )}
              </div>

              <div className="cell-metrics">
                <span className={`mono cell-kwh ${isFault ? "text-alert" : "text-nominal"}`}>
                  {panel.observed_kwh.toFixed(0)} kWh/h
                </span>
                <span className={`mono cell-delta ${isFault ? "text-alert" : "text-muted"}`}>
                  {isFault ? `-${panel.discrepancy_pct.toFixed(1)}%` : "OK"}
                </span>
              </div>

              <div className="cell-foot">
                <span className="cell-visual-label">{panel.visual_status}</span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}

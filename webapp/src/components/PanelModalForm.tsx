import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { ArrayConfig, PanelRecord, TestCatalogResponse } from "../types/solarguard";

interface PanelModalFormProps {
  open: boolean;
  mode: "create" | "edit";
  arrayConfig: ArrayConfig;
  initialRow: number;
  initialCol: number;
  editingPanel: PanelRecord | null;
  catalog: TestCatalogResponse;
  onClose: () => void;
  onSubmitCreate: (payload: {
    code: string;
    grid_row: number;
    grid_col: number;
    capacity_kwh: number;
    rgb_image_path?: string | null;
    rgb_photo_label?: string | null;
    thermal_image_path?: string | null;
  }) => Promise<PanelRecord>;
  onSubmitEdit: (
    panelId: string,
    payload: {
      code?: string;
      grid_row?: number;
      grid_col?: number;
      capacity_kwh?: number;
      rgb_image_path?: string | null;
      rgb_photo_label?: string | null;
      thermal_image_path?: string | null;
    },
  ) => Promise<PanelRecord>;
}

export function PanelModalForm({
  open,
  mode,
  arrayConfig,
  initialRow,
  initialCol,
  editingPanel,
  catalog,
  onClose,
  onSubmitCreate,
  onSubmitEdit,
}: PanelModalFormProps) {
  const [code, setCode] = useState("");
  const [gridRow, setGridRow] = useState(initialRow);
  const [gridCol, setGridCol] = useState(initialCol);
  const [capacity, setCapacity] = useState(1191.07);
  const [rgbPath, setRgbPath] = useState<string>("");
  const [thermalPath, setThermalPath] = useState<string>("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setFormError(null);
    if (mode === "edit" && editingPanel) {
      setCode(editingPanel.code);
      setGridRow(editingPanel.grid_row);
      setGridCol(editingPanel.grid_col);
      setCapacity(editingPanel.capacity_kwh);
      setRgbPath(editingPanel.rgb_image_path ?? "");
      setThermalPath(editingPanel.thermal_image_path ?? "");
    } else {
      const slotNum = initialRow * arrayConfig.cols + initialCol + 1;
      setCode(`STR-A-P${String(slotNum).padStart(2, "0")}`);
      setGridRow(initialRow);
      setGridCol(initialCol);
      setCapacity(1191.07);
      setRgbPath(catalog.rgb[0]?.path ?? "");
      setThermalPath("");
    }
  }, [open, mode, editingPanel, initialRow, initialCol, arrayConfig.cols, catalog.rgb]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setFormError(null);
    try {
      const selectedRgb = catalog.rgb.find((c) => c.path === rgbPath);
      if (mode === "create") {
        await onSubmitCreate({
          code: code.trim().toUpperCase(),
          grid_row: gridRow,
          grid_col: gridCol,
          capacity_kwh: capacity,
          rgb_image_path: rgbPath || null,
          rgb_photo_label: selectedRgb?.name ?? null,
          thermal_image_path: thermalPath || null,
        });
      } else if (editingPanel) {
        await onSubmitEdit(editingPanel.id, {
          code: code.trim().toUpperCase(),
          grid_row: gridRow,
          grid_col: gridCol,
          capacity_kwh: capacity,
          rgb_image_path: rgbPath || undefined,
          rgb_photo_label: selectedRgb?.name ?? undefined,
          thermal_image_path: thermalPath || undefined,
        });
      }
      onClose();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "No se pudo guardar el panel.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="panel-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card">
        <div className="modal-head">
          <h2 id="panel-modal-title" className="card-title-sm">
            {mode === "create" ? "Registrar panel en distribución única" : `Editar ${editingPanel?.code}`}
          </h2>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Cerrar">
            <X size={14} aria-hidden="true" />
          </button>
        </div>

        <form className="modal-form" onSubmit={handleSubmit}>
          {formError && <div className="error-inline">{formError}</div>}

          <label className="control-row">
            <span className="control-label">Código del módulo</span>
            <input
              type="text"
              required
              minLength={2}
              maxLength={32}
              value={code}
              onChange={(e) => setCode(e.target.value)}
            />
          </label>

          <div className="modal-two-col">
            <label className="control-row">
              <span className="control-label">Fila (1–{arrayConfig.rows})</span>
              <input
                type="number"
                min={1}
                max={arrayConfig.rows}
                value={gridRow + 1}
                onChange={(e) => setGridRow(Math.max(0, Number(e.target.value) - 1))}
              />
            </label>
            <label className="control-row">
              <span className="control-label">Columna (1–{arrayConfig.cols})</span>
              <input
                type="number"
                min={1}
                max={arrayConfig.cols}
                value={gridCol + 1}
                onChange={(e) => setGridCol(Math.max(0, Number(e.target.value) - 1))}
              />
            </label>
          </div>

          <label className="control-row">
            <span className="control-label">Capacidad de referencia (kWh/h)</span>
            <input
              type="number"
              min={100}
              max={5000}
              step={0.01}
              value={capacity}
              onChange={(e) => setCapacity(Number(e.target.value))}
            />
          </label>

          <label className="control-row">
            <span className="control-label">Fotografía RGB inicial (split test)</span>
            <select value={rgbPath} onChange={(e) => setRgbPath(e.target.value)}>
              <option value="">Predeterminada (panel limpio)</option>
              {catalog.rgb.map((item) => (
                <option key={item.id} value={item.path}>
                  [{item.label}] {item.name}
                </option>
              ))}
            </select>
          </label>

          <label className="control-row">
            <span className="control-label">Termografía IR opcional (split test)</span>
            <select value={thermalPath} onChange={(e) => setThermalPath(e.target.value)}>
              <option value="">Sin captura térmica IR</option>
              {catalog.thermal.map((item) => (
                <option key={item.id} value={item.path}>
                  [{item.label}] {item.name}
                </option>
              ))}
            </select>
          </label>

          <div className="modal-actions">
            <button type="button" className="btn" onClick={onClose}>
              Cancelar
            </button>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "Guardando..." : mode === "create" ? "Registrar en SQLite" : "Guardar cambios"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

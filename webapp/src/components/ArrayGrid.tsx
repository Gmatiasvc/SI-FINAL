import { AlertTriangle, Camera, CheckCircle2, Plus } from "lucide-react";
import type { SolarPanel } from "../types/solarguard";

interface ArrayGridProps {
  panels: SolarPanel[];
  selectedPanelId: string | null;
  faultTargetId: string | null;
  faultActive: boolean;
  onSelectPanel: (panelId: string) => void;
  onOpenRegisterModal: () => void;
}

export function ArrayGrid({
  panels,
  selectedPanelId,
  faultTargetId,
  faultActive,
  onSelectPanel,
  onOpenRegisterModal,
}: ArrayGridProps) {
  return (
    <section className="panel-surface" aria-label="Matriz de paneles del arreglo fotovoltaico">
      <div className="section-head">
        <div>
          <h2>Mapa del arreglo fotovoltaico</h2>
          <p className="muted-copy">
            Selecciona un módulo para gestionar su fotografía o ejecutar inspección LangGraph.
          </p>
        </div>
        <button type="button" className="btn btn-primary" onClick={onOpenRegisterModal}>
          <Plus size={16} />
          Registrar panel
        </button>
      </div>

      <div className="array-grid">
        {panels.map((panel) => {
          const isSelected = panel.id === selectedPanelId;
          const isFaulted = faultActive && panel.id === faultTargetId;
          const statusClass = panel.isAnomaly || isFaulted ? "tile-alert" : "tile-ok";

          return (
            <button
              key={panel.id}
              type="button"
              className={`panel-tile ${statusClass} ${isSelected ? "tile-selected" : ""}`}
              onClick={() => onSelectPanel(panel.id)}
            >
              <div className="tile-top">
                <span className="mono-id">{panel.code}</span>
                {panel.isAnomaly || isFaulted ? (
                  <span className="status-pill status-danger">
                    <AlertTriangle size={12} />-{panel.discrepancyPct.toFixed(1)}%
                  </span>
                ) : (
                  <span className="status-pill status-ok">
                    <CheckCircle2 size={12} />
                    Normal
                  </span>
                )}
              </div>

              <div className="tile-metrics">
                <div>
                  <span className="metric-key">Esperada</span>
                  <strong className="mono-num">{panel.expectedKwh.toFixed(0)} kWh/h</strong>
                </div>
                <div>
                  <span className="metric-key">Observada</span>
                  <strong className="mono-num">{panel.observedKwh.toFixed(0)} kWh/h</strong>
                </div>
              </div>

              <div className="tile-footer">
                <span className="photo-tag">
                  <Camera size={12} />
                  {panel.rgbPhotoName ? panel.rgbPhotoName : "Sin foto RGB"}
                </span>
                <span className="coord-tag">
                  F{panel.row + 1}·C{panel.col + 1}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}

import { AlertTriangle, CloudSun, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import type {
  ArrayConfig,
  FaultType,
  PanelRecord,
  WeatherMode,
  WeatherSnapshot,
} from "../types/solarguard";

interface SimulationControlsProps {
  config: ArrayConfig;
  weather: WeatherSnapshot;
  panels: PanelRecord[];
  busy: boolean;
  onApplyConfig: (payload: {
    sim_hour?: number;
    cloud_factor?: number;
    weather_mode?: WeatherMode;
    fault_panel_id?: string | null;
    fault_type?: FaultType;
    fault_severity_pct?: number;
    fault_active?: boolean;
    auto_swap_photo?: boolean;
  }) => Promise<void>;
}

const FAULT_LABELS: Record<FaultType, string> = {
  suciedad: "Suciedad visible",
  grieta: "Grieta visible",
  no_evaluable: "Vista no evaluable",
};

export function SimulationControls({
  config,
  weather,
  panels,
  busy,
  onApplyConfig,
}: SimulationControlsProps) {
  const [targetPanelId, setTargetPanelId] = useState<string>(
    config.fault_panel_id ?? panels[0]?.id ?? "",
  );
  const [faultType, setFaultType] = useState<FaultType>(config.fault_type);
  const [severity, setSeverity] = useState<number>(config.fault_severity_pct);

  useEffect(() => {
    setTargetPanelId(config.fault_panel_id ?? panels[0]?.id ?? "");
    setFaultType(config.fault_type);
    setSeverity(config.fault_severity_pct);
  }, [config.fault_panel_id, config.fault_type, config.fault_severity_pct, panels]);

  return (
    <section className="card" aria-labelledby="sim-controls-heading">
      <div className="card-header">
        <div>
          <h2 id="sim-controls-heading" className="card-title-sm">
            Entorno Solar e Inyector de Falla Única
          </h2>
          <p className="card-subtitle">
            Fuente activa: <strong>{weather.weather_source}</strong> · T. amb{" "}
            <span className="mono">{weather.ambient_temp.toFixed(1)}°C</span> · Máximo 1 falla
            simultánea para demostración.
          </p>
        </div>
      </div>

      <div className="sim-grid">
        <div className="sim-block">
          <div className="sim-block-head">
            <CloudSun size={15} aria-hidden="true" />
            <span>Condiciones ambientales</span>
          </div>

          <div className="control-row">
            <label className="control-label" htmlFor="weather-mode-select">
              Modo climático
            </label>
            <select
              id="weather-mode-select"
              value={config.weather_mode}
              disabled={busy}
              onChange={(e) =>
                void onApplyConfig({ weather_mode: e.target.value as WeatherMode })
              }
            >
              <option value="local">Simulación local (offline feria)</option>
              <option value="open-meteo">Open-Meteo Trujillo (en vivo + fallback)</option>
            </select>
          </div>

          <div className="control-row">
            <label className="control-label" htmlFor="cloud-slider">
              Claridad del cielo{" "}
              <span className="mono">{Math.round(config.cloud_factor * 100)}%</span>
            </label>
            <input
              id="cloud-slider"
              type="range"
              min={15}
              max={100}
              step={5}
              value={Math.round(config.cloud_factor * 100)}
              disabled={busy}
              onChange={(e) =>
                void onApplyConfig({ cloud_factor: Number(e.target.value) / 100 })
              }
            />
          </div>

          <div className="control-row">
            <label className="control-label" htmlFor="hour-slider">
              Hora solar <span className="mono">{weather.sim_label}</span>
            </label>
            <input
              id="hour-slider"
              type="range"
              min={6}
              max={18.5}
              step={0.5}
              value={config.sim_hour}
              disabled={busy}
              onChange={(e) => void onApplyConfig({ sim_hour: Number(e.target.value) })}
            />
          </div>
        </div>

        <div className={`sim-block ${config.fault_active ? "sim-block--alert" : ""}`}>
          <div className="sim-block-head">
            {config.fault_active ? (
              <AlertTriangle size={15} aria-hidden="true" className="text-alert" />
            ) : (
              <ShieldCheck size={15} aria-hidden="true" className="text-nominal" />
            )}
            <span>Inyector controlado (1 panel a la vez)</span>
          </div>

          <div className="fault-fields">
            <label className="control-row">
              <span className="control-label">Panel objetivo</span>
              <select
                value={targetPanelId}
                disabled={busy || panels.length === 0}
                onChange={(e) => setTargetPanelId(e.target.value)}
              >
                {panels.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.code} (F{p.grid_row + 1}·C{p.grid_col + 1})
                  </option>
                ))}
              </select>
            </label>

            <label className="control-row">
              <span className="control-label">Tipo de anomalía</span>
              <select
                value={faultType}
                disabled={busy}
                onChange={(e) => setFaultType(e.target.value as FaultType)}
              >
                {(Object.keys(FAULT_LABELS) as FaultType[]).map((ft) => (
                  <option key={ft} value={ft}>
                    {FAULT_LABELS[ft]}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="control-row">
            <label className="control-label" htmlFor="severity-slider">
              Caída de generación simulada <span className="mono">-{severity.toFixed(0)}%</span>
            </label>
            <input
              id="severity-slider"
              type="range"
              min={18}
              max={60}
              step={2}
              value={severity}
              disabled={busy}
              onChange={(e) => setSeverity(Number(e.target.value))}
            />
          </div>

          <div className="fault-actions">
            {config.fault_active ? (
              <>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={busy}
                  onClick={() =>
                    void onApplyConfig({
                      fault_panel_id: targetPanelId,
                      fault_type: faultType,
                      fault_severity_pct: severity,
                      fault_active: true,
                    })
                  }
                >
                  Actualizar falla
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={busy}
                  onClick={() => void onApplyConfig({ fault_active: false })}
                >
                  Restaurar estado nominal
                </button>
              </>
            ) : (
              <button
                type="button"
                className="btn btn-danger btn-sm"
                disabled={busy || !targetPanelId}
                onClick={() =>
                  void onApplyConfig({
                    fault_panel_id: targetPanelId,
                    fault_type: faultType,
                    fault_severity_pct: severity,
                    fault_active: true,
                  })
                }
              >
                Inyectar falla en panel seleccionado
              </button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

import { CloudSun, Pause, Play, RotateCcw, SkipForward, Zap } from "lucide-react";
import type { FaultInjectionConfig, FaultType, SolarPanel, WeatherSnapshot } from "../types/solarguard";

interface SimulationControlsProps {
  weather: WeatherSnapshot;
  isPlaying: boolean;
  panels: SolarPanel[];
  faultConfig: FaultInjectionConfig;
  onTogglePlay: () => void;
  onStep: () => void;
  onCloudChange: (val: number) => void;
  onFaultChange: (
    active: boolean,
    targetPanelId?: string,
    faultType?: FaultType,
    severityPct?: number,
  ) => void;
}

export function SimulationControls({
  weather,
  isPlaying,
  panels,
  faultConfig,
  onTogglePlay,
  onStep,
  onCloudChange,
  onFaultChange,
}: SimulationControlsProps) {
  return (
    <section className="control-strip panel-surface" aria-label="Controles de simulación ambiental">
      <div className="control-group">
        <div className="weather-readout">
          <CloudSun size={18} className="icon-accent" />
          <div>
            <span className="metric-key">Hora solar simulada</span>
            <strong className="mono-num">{weather.simLabel}</strong>
          </div>
          <div>
            <span className="metric-key">Irradiancia</span>
            <strong className="mono-num">{weather.irradiance.toFixed(2)}</strong>
          </div>
          <div>
            <span className="metric-key">T. amb / mód</span>
            <strong className="mono-num">
              {weather.ambientTempC}° / {weather.moduleTempC}°C
            </strong>
          </div>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-primary"
            onClick={onTogglePlay}
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
            {isPlaying ? "Pausar" : "Simular tiempo"}
          </button>
          <button type="button" className="btn btn-secondary" onClick={onStep}>
            <SkipForward size={15} />
            +30 min
          </button>
        </div>
      </div>

      <div className="control-divider" />

      <div className="control-group">
        <label className="field-inline">
          <span className="metric-key">Claridad cielo</span>
          <input
            type="range"
            min={0.25}
            max={1.0}
            step={0.05}
            value={weather.cloudFactor}
            onChange={(e) => onCloudChange(Number(e.target.value))}
          />
          <span className="mono-num">{Math.round(weather.cloudFactor * 100)}%</span>
        </label>
      </div>

      <div className="control-divider" />

      <div className="control-group fault-box">
        <label className="field-inline">
          <span className="metric-key">Falla demo (1 panel)</span>
          <select
            value={faultConfig.targetPanelId ?? ""}
            onChange={(e) => onFaultChange(faultConfig.active, e.target.value)}
          >
            {panels.map((p) => (
              <option key={p.id} value={p.id}>
                {p.code}
              </option>
            ))}
          </select>
        </label>

        <select
          aria-label="Tipo de falla demostrativa"
          value={faultConfig.faultType === "none" ? "suciedad" : faultConfig.faultType}
          onChange={(e) =>
            onFaultChange(faultConfig.active, undefined, e.target.value as FaultType)
          }
        >
          <option value="suciedad">Suciedad progresiva (-36%)</option>
          <option value="grieta">Grieta en vidrio (-44%)</option>
        </select>

        {!faultConfig.active ? (
          <button
            type="button"
            className="btn btn-warning"
            onClick={() =>
              onFaultChange(
                true,
                faultConfig.targetPanelId ?? panels[0]?.id,
                faultConfig.faultType === "none" ? "suciedad" : faultConfig.faultType,
                faultConfig.faultType === "grieta" ? 44 : 36,
              )
            }
          >
            <Zap size={15} />
            Inyectar falla
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => onFaultChange(false)}
          >
            <RotateCcw size={15} />
            Restaurar panel
          </button>
        )}
      </div>
    </section>
  );
}

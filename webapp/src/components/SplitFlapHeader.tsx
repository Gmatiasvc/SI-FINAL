import type { PlantSnapshot } from "../types/solarguard";

interface SplitFlapHeaderProps {
  plant: PlantSnapshot | null;
}

export function SplitFlapHeader({ plant }: SplitFlapHeaderProps) {
  const weather = plant?.weather;
  const cfg = plant?.array_config;
  const summary = plant?.summary;

  const faultPanel =
    cfg?.fault_active && cfg.fault_panel_id
      ? plant?.panels.find((p) => p.id === cfg.fault_panel_id)
      : null;

  const pendingHitl = summary?.pending_hitl_count ?? 0;

  return (
    <header className="flap-bar" role="banner">
      <div className="flap-brand">
        <span className="flap-logo">SOLARGUARD AI</span>
        <span className="flap-sub">
          {cfg ? `${cfg.name} · ${cfg.rows}×${cfg.cols}` : "Consola de Planta FV"}
        </span>
      </div>

      <div className="flaps" aria-label="Telemetría en vivo del tablero de estación">
        <div className="flap" title="Reloj solar de la simulación operativa">
          <span className="flap-k">HORA</span>
          <span className="flap-v">{weather ? weather.sim_label : "--:--"}</span>
        </div>

        <div className="flap" title="Irradiancia normalizada (referencia 1.0 = 1000 W/m²)">
          <span className="flap-k">IRRAD</span>
          <span className="flap-v">
            {weather ? weather.irradiance.toFixed(2) : "0.00"}
          </span>
        </div>

        <div className="flap" title="Temperatura estimada del módulo fotovoltaico">
          <span className="flap-k">MOD</span>
          <span className="flap-v">
            {weather ? `${weather.module_temp.toFixed(1)}°C` : "--.-°C"}
          </span>
        </div>

        {faultPanel ? (
          <div className="flap flap--red" role="status" aria-live="polite">
            <span className="flap-k">FALLA</span>
            <span className="flap-v">
              {faultPanel.code} -{faultPanel.discrepancy_pct.toFixed(1)}%
            </span>
          </div>
        ) : (
          <div className="flap flap--green" role="status">
            <span className="flap-k">ARREGLO</span>
            <span className="flap-v">NOMINAL</span>
          </div>
        )}

        <div
          className={`flap ${pendingHitl > 0 ? "flap--amber" : ""}`}
          role="status"
          aria-live="polite"
        >
          <span className="flap-k">HITL</span>
          <span className="flap-v">
            {pendingHitl > 0 ? `${pendingHitl} PENDIENTE` : "SIN PENDIENTES"}
          </span>
        </div>
      </div>
    </header>
  );
}

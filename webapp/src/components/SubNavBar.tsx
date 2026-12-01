import { useState } from "react";
import { Pause, Play, RotateCcw, SkipForward, UserRound } from "lucide-react";
import type { PlantSnapshot, WorkspaceTab } from "../types/solarguard";

interface SubNavBarProps {
  plant: PlantSnapshot | null;
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  isPlaying: boolean;
  simBusy: boolean;
  onTogglePlay: () => void;
  onStep30: () => void;
  onReset: () => void;
}

export function SubNavBar({
  plant,
  activeTab,
  onTabChange,
  isPlaying,
  simBusy,
  onTogglePlay,
  onStep30,
  onReset,
}: SubNavBarProps) {
  const [accountsOpen, setAccountsOpen] = useState(false);

  const cfg = plant?.array_config;
  const pendingHitl = plant?.summary.pending_hitl_count ?? 0;

  return (
    <nav className="subnav" aria-label="Navegación principal y controles de reloj solar">
      <div className="subnav-left">
        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "arreglo"}
            className={`tab-btn ${activeTab === "arreglo" ? "tab-btn--active" : ""}`}
            onClick={() => onTabChange("arreglo")}
          >
            Arreglo Único
            {cfg && <span className="tab-meta">({cfg.rows}×{cfg.cols})</span>}
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "bitacora"}
            className={`tab-btn ${activeTab === "bitacora" ? "tab-btn--active" : ""}`}
            onClick={() => onTabChange("bitacora")}
          >
            Bitácora HITL
            {pendingHitl > 0 && <span className="tab-badge">{pendingHitl}</span>}
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "asistente"}
            className={`tab-btn ${activeTab === "asistente" ? "tab-btn--active" : ""}`}
            onClick={() => onTabChange("asistente")}
          >
            Asistente RAG
          </button>
        </div>

        <div className="accounts-wrap">
          <button
            type="button"
            className="accounts-pill"
            aria-expanded={accountsOpen}
            onClick={() => setAccountsOpen((prev) => !prev)}
          >
            <UserRound size={13} aria-hidden="true" />
            <span>Cuentas · Próximamente</span>
          </button>
          {accountsOpen && (
            <div className="accounts-popover" role="dialog" aria-label="Información de cuentas">
              <p className="accounts-popover-title">Acceso sin cuentas en modo piloto</p>
              <p className="accounts-popover-copy">
                Esta consola gestiona 1 distribución fotovoltaica local en SQLite sin inicio de
                sesión. La gestión multi-operador con roles quedará disponible en una futura
                iteración.
              </p>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setAccountsOpen(false)}
              >
                Entendido
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="subnav-right">
        <span className="sim-pill" title="Telemetría ambiental generada para demostración">
          Simulación operativa
        </span>

        <div className="clock-controls">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={onTogglePlay}
            aria-pressed={isPlaying}
          >
            {isPlaying ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
            <span>{isPlaying ? "Pausar" : "Iniciar"}</span>
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={onStep30}
            disabled={simBusy}
            title="Avanzar el reloj solar 30 minutos y recalcular con el modelo tabular"
          >
            <SkipForward size={14} aria-hidden="true" />
            <span>+30 min</span>
          </button>

          <button
            type="button"
            className="btn btn-sm"
            onClick={onReset}
            disabled={simBusy}
            title="Reiniciar simulación a las 11:00 en estado nominal"
          >
            <RotateCcw size={14} aria-hidden="true" />
            <span>Reiniciar</span>
          </button>
        </div>
      </div>
    </nav>
  );
}

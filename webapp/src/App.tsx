import { useEffect, useMemo, useState } from "react";
import { Database, SunMedium } from "lucide-react";
import { ArrayGrid } from "./components/ArrayGrid";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { PanelModalForm } from "./components/PanelModalForm";
import { SimulationControls } from "./components/SimulationControls";
import { TelemetryChart } from "./components/TelemetryChart";
import { usePlantSimulator } from "./hooks/usePlantSimulator";
import { solarGuardApi, type BackendStatus } from "./services/api";
import type { InspectionExecution, SolarPanel } from "./types/solarguard";

export function App() {
  const {
    arrayInfo,
    weather,
    panels,
    history,
    isPlaying,
    faultConfig,
    setIsPlaying,
    stepHour,
    updateCloudFactor,
    toggleFault,
    registerPanel,
    attachPanelPhoto,
  } = usePlantSimulator();

  const [selectedPanelId, setSelectedPanelId] = useState<string | null>(panels[0]?.id ?? null);
  const [modalOpen, setModalOpen] = useState(false);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>({
    connected: false,
    sqliteReady: false,
    mode: "scaffold-preview",
  });
  const [inspection, setInspection] = useState<InspectionExecution | null>(null);
  const [isInspecting, setIsInspecting] = useState(false);

  useEffect(() => {
    void solarGuardApi.checkHealth().then(setBackendStatus);
  }, []);

  const selectedPanel = useMemo(
    () => panels.find((p) => p.id === selectedPanelId) ?? panels[0] ?? null,
    [panels, selectedPanelId],
  );

  const anomalyCount = panels.filter((p) => p.isAnomaly).length;

  const handleRegisterPanel = async (
    code: string,
    capacityKwh: number,
    rgbPhotoUrl: string | null,
    rgbPhotoName: string | null,
  ) => {
    registerPanel(code, capacityKwh, rgbPhotoUrl, rgbPhotoName);
    await solarGuardApi.createPanel(arrayInfo, {
      id: `panel-${Date.now()}`,
      arrayId: arrayInfo.id,
      code,
      row: 0,
      col: 0,
      capacityKwh,
      rgbPhotoUrl,
      rgbPhotoName,
      thermalPhotoUrl: null,
      expectedKwh: 0,
      observedKwh: 0,
      discrepancyPct: 0,
      isAnomaly: false,
      visualStatus: "normal",
      confidence: null,
    });
  };

  const handleUploadPhoto = async (panelId: string, file: File, kind: "rgb" | "thermal") => {
    const res = await solarGuardApi.uploadPanelPhoto(panelId, file, kind);
    attachPanelPhoto(panelId, res.url, file.name, kind);
  };

  const handleRunInspection = async (panel: SolarPanel) => {
    setIsInspecting(true);
    try {
      const result = await solarGuardApi.runLangGraphInspection(panel, weather, faultConfig);
      setInspection(result);
    } finally {
      setIsInspecting(false);
    }
  };

  const handleHitlDecision = async (threadId: string, approved: boolean, note: string) => {
    const decision = await solarGuardApi.submitHitlDecision(threadId, approved, note);
    setInspection((prev) =>
      prev && prev.threadId === threadId
        ? {
            ...prev,
            orderId: decision.orderId,
            report: {
              ...prev.report,
              estado_orden: decision.status,
              requiere_aprobacion_humana: false,
            },
            traceLog: [
              ...prev.traceLog,
              `[validar_tecnico] ${approved ? "APROBADA" : "RECHAZADA"} (${note})`,
              ...(decision.orderId
                ? [`[simular_orden_revision] Orden emitida: ${decision.orderId}`]
                : []),
            ],
          }
        : prev,
    );
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-wrap">
          <div className="brand-mark" aria-hidden="true">
            <SunMedium size={20} />
          </div>
          <div>
            <h1>SolarGuard AI · Simulador de Planta FV</h1>
            <p className="muted-copy">
              {arrayInfo.name} · {panels.length} paneles · {anomalyCount} alerta(s) activa(s)
            </p>
          </div>
        </div>

        <div className="topbar-badges">
          <span className="pill-neutral">Simulación operativa</span>
          <span
            className={`pill-db ${backendStatus.connected ? "pill-db-live" : "pill-db-preview"}`}
          >
            <Database size={13} />
            {backendStatus.connected ? "FastAPI + SQLite" : "Scaffold Preview"}
          </span>
        </div>
      </header>

      <main className="workspace">
        <SimulationControls
          weather={weather}
          isPlaying={isPlaying}
          panels={panels}
          faultConfig={faultConfig}
          onTogglePlay={() => setIsPlaying((prev) => !prev)}
          onStep={() => stepHour(0.5)}
          onCloudChange={updateCloudFactor}
          onFaultChange={toggleFault}
        />

        <div className="main-columns">
          <div className="primary-column">
            <ArrayGrid
              panels={panels}
              selectedPanelId={selectedPanel?.id ?? null}
              faultTargetId={faultConfig.targetPanelId}
              faultActive={faultConfig.active}
              onSelectPanel={setSelectedPanelId}
              onOpenRegisterModal={() => setModalOpen(true)}
            />
            <TelemetryChart points={history} />
          </div>

          <InspectorDrawer
            panel={selectedPanel}
            inspection={inspection}
            isInspecting={isInspecting}
            onUploadPhoto={handleUploadPhoto}
            onRunInspection={handleRunInspection}
            onHitlDecision={handleHitlDecision}
          />
        </div>
      </main>

      <PanelModalForm
        open={modalOpen}
        nextIndex={panels.length + 1}
        onClose={() => setModalOpen(false)}
        onRegister={handleRegisterPanel}
      />
    </div>
  );
}

export default App;

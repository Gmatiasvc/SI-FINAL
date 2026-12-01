import { AlertCircle, RefreshCw } from "lucide-react";
import { useState } from "react";
import { ArrayGrid } from "./components/ArrayGrid";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { OrdersLogView } from "./components/OrdersLogView";
import { PanelAssistant } from "./components/PanelAssistant";
import { PanelModalForm } from "./components/PanelModalForm";
import { SimulationControls } from "./components/SimulationControls";
import { SplitFlapHeader } from "./components/SplitFlapHeader";
import { SubNavBar } from "./components/SubNavBar";
import { TelemetryChart } from "./components/TelemetryChart";
import { usePlantWorkspace } from "./hooks/usePlantWorkspace";
import type { PanelRecord } from "./types/solarguard";

export default function App() {
  const ws = usePlantWorkspace();

  const [modalState, setModalState] = useState<{
    open: boolean;
    mode: "create" | "edit";
    row: number;
    col: number;
    panel: PanelRecord | null;
  }>({
    open: false,
    mode: "create",
    row: 0,
    col: 0,
    panel: null,
  });

  const openCreateModal = (row: number, col: number) => {
    setModalState({ open: true, mode: "create", row, col, panel: null });
  };

  const openEditModal = (panel: PanelRecord) => {
    setModalState({
      open: true,
      mode: "edit",
      row: panel.grid_row,
      col: panel.grid_col,
      panel,
    });
  };

  return (
    <div className="app-shell">
      <SplitFlapHeader plant={ws.plant} />

      <SubNavBar
        plant={ws.plant}
        activeTab={ws.activeTab}
        onTabChange={ws.setActiveTab}
        isPlaying={ws.isPlaying}
        simBusy={ws.simBusy}
        onTogglePlay={ws.togglePlay}
        onStep30={() => void ws.stepSimulation(0.5)}
        onReset={() => void ws.handleResetSimulation()}
      />

      {ws.errorBanner && (
        <div className="banner banner--error" role="alert">
          <div className="banner-copy">
            <AlertCircle size={16} aria-hidden="true" />
            <span>
              {ws.errorBanner} — Verifica que FastAPI esté activo en{" "}
              <code className="mono">http://127.0.0.1:8000</code>.
            </span>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => void ws.refreshAll()}>
            <RefreshCw size={13} aria-hidden="true" />
            <span>Reintentar</span>
          </button>
        </div>
      )}

      {ws.toast && (
        <div className="toast-bar" role="status" aria-live="polite">
          {ws.toast}
        </div>
      )}

      <main className="workspace-main">
        {ws.loading && !ws.plant ? (
          <section className="card loading-card">
            <p className="mono">Cargando distribución única y modelos entrenados...</p>
          </section>
        ) : !ws.plant ? (
          <section className="card loading-card">
            <h1 className="card-title">Backend FastAPI no disponible</h1>
            <p className="card-subtitle">
              Ejecuta <code className="mono">.venv/bin/uvicorn src.api.server:app --port 8000</code>{" "}
              y vuelve a intentar.
            </p>
            <button type="button" className="btn btn-primary" onClick={() => void ws.refreshAll()}>
              Conectar de nuevo
            </button>
          </section>
        ) : ws.activeTab === "arreglo" ? (
          <div className="workspace-two-col">
            <div className="workspace-primary">
              <ArrayGrid
                config={ws.plant.array_config}
                panels={ws.plant.panels}
                selectedPanelId={ws.selectedPanel?.id ?? null}
                onSelectPanel={ws.setSelectedPanelId}
                onOpenCreateAt={openCreateModal}
                onUpdateArray={ws.handleUpdateArray}
              />

              <TelemetryChart
                ticks={ws.plant.telemetry_ticks}
                faultOnsetLabel={ws.plant.array_config.fault_onset_label}
              />

              <SimulationControls
                config={ws.plant.array_config}
                weather={ws.plant.weather}
                panels={ws.plant.panels}
                busy={ws.simBusy}
                onApplyConfig={ws.applySimConfig}
              />
            </div>

            <div className="workspace-secondary">
              <InspectorDrawer
                panel={ws.selectedPanel}
                latestInspection={ws.latestInspectionForSelected}
                catalog={ws.catalog}
                inspecting={
                  ws.selectedPanel !== null && ws.inspectingPanelId === ws.selectedPanel.id
                }
                hitlBusy={
                  ws.latestInspectionForSelected !== null &&
                  ws.hitlBusyThread === ws.latestInspectionForSelected.thread_id
                }
                onEditPanel={openEditModal}
                onDeletePanel={ws.handleDeletePanel}
                onUploadPhoto={ws.handleUploadPhoto}
                onAssignCatalogPhoto={async (panelId, path, label, kind) => {
                  if (kind === "rgb") {
                    await ws.handleUpdatePanel(panelId, {
                      rgb_image_path: path,
                      rgb_photo_label: label,
                    });
                  } else {
                    await ws.handleUpdatePanel(panelId, {
                      thermal_image_path: path,
                    });
                  }
                }}
                onClearThermal={async (panelId) => {
                  await ws.handleUpdatePanel(panelId, { clear_thermal: true });
                }}
                onInspect={ws.handleInspectPanel}
                onHitlDecision={ws.handleHitlDecision}
                onOpenAssistant={ws.openAssistantForPanel}
              />
            </div>
          </div>
        ) : ws.activeTab === "bitacora" ? (
          <OrdersLogView
            inspections={ws.plant.inspections}
            hitlBusyThread={ws.hitlBusyThread}
            onHitlDecision={ws.handleHitlDecision}
          />
        ) : (
          <PanelAssistant
            panels={ws.plant.panels}
            scopePanelId={ws.chatScopePanelId}
            onChangeScopePanelId={ws.setChatScopePanelId}
            messages={ws.chatMessages}
            loading={ws.chatLoading}
            health={ws.health}
            onSend={(q) => ws.handleSendChat(q)}
            onClear={ws.handleClearChat}
          />
        )}
      </main>

      {ws.plant && (
        <PanelModalForm
          open={modalState.open}
          mode={modalState.mode}
          arrayConfig={ws.plant.array_config}
          initialRow={modalState.row}
          initialCol={modalState.col}
          editingPanel={modalState.panel}
          catalog={ws.catalog}
          onClose={() => setModalState((prev) => ({ ...prev, open: false }))}
          onSubmitCreate={ws.handleCreatePanel}
          onSubmitEdit={ws.handleUpdatePanel}
        />
      )}
    </div>
  );
}

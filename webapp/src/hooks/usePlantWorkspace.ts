import { useCallback, useEffect, useRef, useState } from "react";
import {
  clearChatMessages,
  createPanel,
  deletePanel,
  fetchChatMessages,
  fetchHealth,
  fetchPlant,
  fetchTestCatalog,
  inspectPanel,
  resetSimulation,
  sendChatMessage,
  submitHitlDecision,
  tickSimulation,
  updateArrayConfig,
  updatePanel,
  updateSimulationConfig,
  uploadPanelPhoto,
} from "../services/api";
import type {
  ChatMessage,
  FaultType,
  HealthResponse,
  InspectionRecord,
  PanelRecord,
  PlantSnapshot,
  TestCatalogResponse,
  WeatherMode,
  WorkspaceTab,
} from "../types/solarguard";

export function usePlantWorkspace() {
  const [plant, setPlant] = useState<PlantSnapshot | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [catalog, setCatalog] = useState<TestCatalogResponse>({ rgb: [], thermal: [] });

  const [loading, setLoading] = useState(true);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>("arreglo");
  const [selectedPanelId, setSelectedPanelId] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [simBusy, setSimBusy] = useState(false);
  const [inspectingPanelId, setInspectingPanelId] = useState<string | null>(null);
  const [hitlBusyThread, setHitlBusyThread] = useState<string | null>(null);

  // Assistant state (scoped to panelId or null for plant-wide)
  const [chatScopePanelId, setChatScopePanelId] = useState<string | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatLoading, setChatLoading] = useState(false);

  const tickInFlightRef = useRef(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 3500);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    setErrorBanner(null);
    try {
      const [plantData, healthData, catalogData] = await Promise.all([
        fetchPlant(),
        fetchHealth(),
        fetchTestCatalog(),
      ]);
      setPlant(plantData);
      setHealth(healthData);
      setCatalog(catalogData);
      setSelectedPanelId((prev) => {
        if (prev && plantData.panels.some((p) => p.id === prev)) return prev;
        const anomalous = plantData.panels.find((p) => p.is_anomaly);
        return anomalous?.id ?? plantData.panels[0]?.id ?? null;
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "No se pudo conectar con la API FastAPI.";
      setErrorBanner(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  // Load chat history whenever chatScopePanelId changes or user switches to Asistente tab
  const loadChat = useCallback(async (panelId: string | null) => {
    try {
      const res = await fetchChatMessages(panelId);
      setChatMessages(res.messages);
    } catch {
      // keep existing messages if backend temporarily unavailable
    }
  }, []);

  useEffect(() => {
    if (activeTab === "asistente") {
      void loadChat(chatScopePanelId);
    }
  }, [activeTab, chatScopePanelId, loadChat]);

  const stepSimulation = useCallback(async (stepHours = 0.5) => {
    if (tickInFlightRef.current) return;
    tickInFlightRef.current = true;
    setSimBusy(true);
    try {
      const next = await tickSimulation(stepHours);
      setPlant(next);
      setErrorBanner(null);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Error avanzando la simulación.");
      setIsPlaying(false);
    } finally {
      setSimBusy(false);
      tickInFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      void stepSimulation(0.5);
    }, 3500);
    return () => window.clearInterval(id);
  }, [isPlaying, stepSimulation]);

  const applySimConfig = useCallback(
    async (payload: {
      sim_hour?: number;
      cloud_factor?: number;
      weather_mode?: WeatherMode;
      fault_panel_id?: string | null;
      fault_type?: FaultType;
      fault_severity_pct?: number;
      fault_active?: boolean;
      auto_swap_photo?: boolean;
    }) => {
      setSimBusy(true);
      try {
        const next = await updateSimulationConfig(payload);
        setPlant(next);
        setErrorBanner(null);
        if (payload.fault_active === true && payload.fault_panel_id) {
          setSelectedPanelId(payload.fault_panel_id);
          showToast("Falla única inyectada en el arreglo.");
        } else if (payload.fault_active === false) {
          showToast("Falla desactivada. Arreglo restaurado a operación nominal.");
        }
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Error actualizando configuración.");
      } finally {
        setSimBusy(false);
      }
    },
    [showToast],
  );

  const handleResetSimulation = useCallback(async () => {
    setIsPlaying(false);
    setSimBusy(true);
    try {
      const next = await resetSimulation();
      setPlant(next);
      setErrorBanner(null);
      showToast("Simulación reiniciada a 11:00 nominal.");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Error reiniciando simulación.");
    } finally {
      setSimBusy(false);
    }
  }, [showToast]);

  const handleUpdateArray = useCallback(
    async (payload: { name?: string; location?: string; rows?: number; cols?: number }) => {
      try {
        const next = await updateArrayConfig(payload);
        setPlant(next);
        setErrorBanner(null);
        showToast("Distribución única actualizada.");
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Error actualizando distribución.");
      }
    },
    [showToast],
  );

  const handleCreatePanel = useCallback(
    async (payload: {
      code: string;
      grid_row: number;
      grid_col: number;
      capacity_kwh: number;
      rgb_image_path?: string | null;
      rgb_photo_label?: string | null;
      thermal_image_path?: string | null;
    }) => {
      const res = await createPanel(payload);
      setPlant(res.plant);
      setSelectedPanelId(res.panel.id);
      setErrorBanner(null);
      showToast(`Panel ${res.panel.code} registrado en SQLite.`);
      return res.panel;
    },
    [showToast],
  );

  const handleUpdatePanel = useCallback(
    async (
      panelId: string,
      payload: {
        code?: string;
        grid_row?: number;
        grid_col?: number;
        capacity_kwh?: number;
        rgb_image_path?: string | null;
        rgb_photo_label?: string | null;
        thermal_image_path?: string | null;
        clear_thermal?: boolean;
      },
    ) => {
      const res = await updatePanel(panelId, payload);
      setPlant(res.plant);
      setErrorBanner(null);
      showToast(`Panel ${res.panel.code} actualizado.`);
      return res.panel;
    },
    [showToast],
  );

  const handleDeletePanel = useCallback(
    async (panelId: string) => {
      const res = await deletePanel(panelId);
      setPlant(res.plant);
      setSelectedPanelId((prev) =>
        prev === panelId ? (res.plant.panels[0]?.id ?? null) : prev,
      );
      setErrorBanner(null);
      showToast("Panel eliminado de la distribución.");
    },
    [showToast],
  );

  const handleUploadPhoto = useCallback(
    async (panelId: string, file: File, kind: "rgb" | "thermal") => {
      const res = await uploadPanelPhoto(panelId, file, kind);
      setPlant(res.plant);
      setErrorBanner(null);
      showToast(`Foto ${kind.toUpperCase()} cargada para ${res.panel.code}.`);
      return res.panel;
    },
    [showToast],
  );

  const handleInspectPanel = useCallback(
    async (panelId: string, userQuery = ""): Promise<InspectionRecord | null> => {
      setInspectingPanelId(panelId);
      setErrorBanner(null);
      try {
        const res = await inspectPanel(panelId, userQuery, true);
        setPlant(res.plant);
        showToast(`Inspección LangGraph completada (${Math.round(res.inspection.latency_ms)} ms).`);
        return res.inspection;
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Error ejecutando inspección LangGraph.");
        return null;
      } finally {
        setInspectingPanelId(null);
      }
    },
    [showToast],
  );

  const handleHitlDecision = useCallback(
    async (threadId: string, approved: boolean, reviewerNote: string) => {
      setHitlBusyThread(threadId);
      setErrorBanner(null);
      try {
        const res = await submitHitlDecision(threadId, approved, reviewerNote);
        setPlant(res.plant);
        showToast(
          approved
            ? `Orden ${res.inspection.order_id ?? ""} aprobada y registrada.`
            : "Propuesta rechazada por el técnico.",
        );
        return res.inspection;
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Error registrando decisión HITL.");
        return null;
      } finally {
        setHitlBusyThread(null);
      }
    },
    [showToast],
  );

  const handleSendChat = useCallback(
    async (query: string, overridePanelId?: string | null) => {
      const targetPanel = overridePanelId !== undefined ? overridePanelId : chatScopePanelId;
      setChatLoading(true);
      setErrorBanner(null);
      try {
        const res = await sendChatMessage(query, targetPanel);
        setChatMessages(res.messages);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Error consultando el asistente RAG.");
      } finally {
        setChatLoading(false);
      }
    },
    [chatScopePanelId],
  );

  const handleClearChat = useCallback(async () => {
    try {
      await clearChatMessages(chatScopePanelId);
      setChatMessages([]);
      showToast("Historial de chat limpiado.");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Error limpiando historial.");
    }
  }, [chatScopePanelId, showToast]);

  const openAssistantForPanel = useCallback((panelId: string | null) => {
    setChatScopePanelId(panelId);
    setActiveTab("asistente");
  }, []);

  const selectedPanel: PanelRecord | null =
    plant?.panels.find((p) => p.id === selectedPanelId) ?? plant?.panels[0] ?? null;

  const latestInspectionForSelected: InspectionRecord | null =
    selectedPanel && plant
      ? (plant.inspections.find((i) => i.panel_id === selectedPanel.id) ?? null)
      : null;

  return {
    plant,
    health,
    catalog,
    loading,
    errorBanner,
    setErrorBanner,
    toast,
    activeTab,
    setActiveTab,
    selectedPanel,
    selectedPanelId,
    setSelectedPanelId,
    latestInspectionForSelected,
    isPlaying,
    togglePlay: () => setIsPlaying((p) => !p),
    simBusy,
    inspectingPanelId,
    hitlBusyThread,
    chatScopePanelId,
    setChatScopePanelId,
    chatMessages,
    chatLoading,
    refreshAll,
    stepSimulation,
    applySimConfig,
    handleResetSimulation,
    handleUpdateArray,
    handleCreatePanel,
    handleUpdatePanel,
    handleDeletePanel,
    handleUploadPhoto,
    handleInspectPanel,
    handleHitlDecision,
    handleSendChat,
    handleClearChat,
    openAssistantForPanel,
  };
}

import type {
  ChatMessage,
  FaultType,
  HealthResponse,
  InspectionRecord,
  PanelRecord,
  PlantSnapshot,
  TestCatalogResponse,
  WeatherMode,
} from "../types/solarguard";

const API_BASE = "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchPlant(): Promise<PlantSnapshot> {
  return requestJson<PlantSnapshot>("/api/plant");
}

export function fetchTestCatalog(): Promise<TestCatalogResponse> {
  return requestJson<TestCatalogResponse>("/api/test-catalog");
}

export function updateArrayConfig(payload: {
  name?: string;
  location?: string;
  rows?: number;
  cols?: number;
}): Promise<PlantSnapshot> {
  return requestJson<PlantSnapshot>("/api/array", {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function createPanel(payload: {
  code: string;
  grid_row: number;
  grid_col: number;
  capacity_kwh: number;
  rgb_image_path?: string | null;
  rgb_photo_label?: string | null;
  thermal_image_path?: string | null;
}): Promise<{ panel: PanelRecord; plant: PlantSnapshot }> {
  return requestJson("/api/panels", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updatePanel(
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
): Promise<{ panel: PanelRecord; plant: PlantSnapshot }> {
  return requestJson(`/api/panels/${encodeURIComponent(panelId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deletePanel(
  panelId: string,
): Promise<{ deleted: boolean; plant: PlantSnapshot }> {
  return requestJson(`/api/panels/${encodeURIComponent(panelId)}`, {
    method: "DELETE",
  });
}

export async function uploadPanelPhoto(
  panelId: string,
  file: File,
  kind: "rgb" | "thermal" = "rgb",
): Promise<{ panel: PanelRecord; plant: PlantSnapshot }> {
  const form = new FormData();
  form.append("kind", kind);
  form.append("file", file);

  const res = await fetch(`${API_BASE}/api/panels/${encodeURIComponent(panelId)}/photo`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const payload = (await res.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as { panel: PanelRecord; plant: PlantSnapshot };
}

export function tickSimulation(stepHours = 0.5): Promise<PlantSnapshot> {
  return requestJson<PlantSnapshot>("/api/simulation/tick", {
    method: "POST",
    body: JSON.stringify({ step_hours: stepHours }),
  });
}

export function updateSimulationConfig(payload: {
  sim_hour?: number;
  cloud_factor?: number;
  weather_mode?: WeatherMode;
  fault_panel_id?: string | null;
  fault_type?: FaultType;
  fault_severity_pct?: number;
  fault_active?: boolean;
  auto_swap_photo?: boolean;
}): Promise<PlantSnapshot> {
  return requestJson<PlantSnapshot>("/api/simulation/config", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function resetSimulation(): Promise<PlantSnapshot> {
  return requestJson<PlantSnapshot>("/api/simulation/reset", {
    method: "POST",
  });
}

export function inspectPanel(
  panelId: string,
  userQuery = "",
  forceVisualInspection = true,
): Promise<{ inspection: InspectionRecord; plant: PlantSnapshot }> {
  return requestJson(`/api/panels/${encodeURIComponent(panelId)}/inspect`, {
    method: "POST",
    body: JSON.stringify({
      user_query: userQuery,
      force_visual_inspection: forceVisualInspection,
    }),
  });
}

export function submitHitlDecision(
  threadId: string,
  approved: boolean,
  reviewerNote: string,
): Promise<{ inspection: InspectionRecord; plant: PlantSnapshot }> {
  return requestJson(`/api/inspections/${encodeURIComponent(threadId)}/hitl`, {
    method: "POST",
    body: JSON.stringify({
      approved,
      reviewer_note: reviewerNote,
    }),
  });
}

export function fetchChatMessages(panelId?: string | null): Promise<{ messages: ChatMessage[] }> {
  const qs = panelId ? `?panel_id=${encodeURIComponent(panelId)}` : "";
  return requestJson(`/api/chat${qs}`);
}

export function sendChatMessage(
  query: string,
  panelId?: string | null,
): Promise<{
  user_message: ChatMessage;
  assistant_message: ChatMessage;
  messages: ChatMessage[];
}> {
  return requestJson("/api/chat", {
    method: "POST",
    body: JSON.stringify({
      panel_id: panelId ?? null,
      query,
    }),
  });
}

export function clearChatMessages(
  panelId?: string | null,
): Promise<{ cleared: boolean; messages: ChatMessage[] }> {
  const qs = panelId ? `?panel_id=${encodeURIComponent(panelId)}` : "";
  return requestJson(`/api/chat${qs}`, {
    method: "DELETE",
  });
}

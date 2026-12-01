export type FaultType = "suciedad" | "grieta" | "no_evaluable";
export type WeatherMode = "local" | "open-meteo";
export type WorkspaceTab = "arreglo" | "bitacora" | "asistente";

export interface ArrayConfig {
  id: number;
  name: string;
  location: string;
  rows: number;
  cols: number;
  sim_hour: number;
  cloud_factor: number;
  weather_mode: WeatherMode;
  fault_panel_id: string | null;
  fault_type: FaultType;
  fault_severity_pct: number;
  fault_active: boolean;
  fault_onset_label: string | null;
  updated_at: string;
}

export interface WeatherSnapshot {
  sim_hour: number;
  sim_label: string;
  irradiance: number;
  ambient_temp: number;
  module_temp: number;
  cloud_factor: number;
  weather_source: string;
  iso_timestamp: string;
}

export interface PanelRecord {
  id: string;
  code: string;
  grid_row: number;
  grid_col: number;
  capacity_kwh: number;
  rgb_image_path: string | null;
  rgb_image_url: string | null;
  rgb_photo_label: string | null;
  base_rgb_image_path: string | null;
  thermal_image_path: string | null;
  thermal_image_url: string | null;
  expected_kwh: number;
  observed_kwh: number;
  discrepancy_pct: number;
  is_anomaly: boolean;
  visual_status: string;
  confidence: number | null;
  updated_at: string;
}

export interface TelemetryTick {
  id: number;
  sim_label: string;
  sim_hour: number;
  irradiance: number;
  ambient_temp: number;
  module_temp: number;
  weather_source: string;
  expected_total_kwh: number;
  observed_total_kwh: number;
  anomaly_count: number;
  fault_active: boolean;
  created_at: string;
}

export interface RetrievedDoc {
  source: string;
  page: number | string;
  score: number;
  content: string;
}

export interface StructuredReport {
  panel: string;
  energia_esperada: string;
  desviacion: string;
  condicion_visual: string;
  condicion_termica?: string | null;
  pasos_revision: string[];
  citas: string[];
  incertidumbre_activa: boolean;
  requiere_aprobacion_humana: boolean;
  estado_orden: string;
  respaldo_documental: boolean;
  advertencias_seguridad: string[];
}

export interface RgbClassification {
  label: string;
  raw_label?: string;
  confidence: number;
  all_probs?: Record<string, number>;
  es_evaluable: boolean;
  detected_panels_crops?: string[];
  crop_urls?: string[];
}

export interface ThermalClassification {
  label: string;
  confidence: number;
  all_probs?: Record<string, number>;
}

export interface InspectionRecord {
  id: string;
  panel_id: string;
  panel_code: string;
  thread_id: string;
  latency_ms: number;
  rgb_label: string | null;
  rgb_confidence: number | null;
  thermal_label: string | null;
  report: StructuredReport;
  trace_log: string[];
  retrieved_docs: RetrievedDoc[];
  rgb_classification: RgbClassification | null;
  thermal_classification: ThermalClassification | null;
  hitl_status: string;
  reviewer_note: string;
  order_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface PlantSummary {
  total_panels: number;
  expected_total_kwh: number;
  observed_total_kwh: number;
  anomaly_count: number;
  pending_hitl_count: number;
}

export interface PlantSnapshot {
  array_config: ArrayConfig;
  weather: WeatherSnapshot;
  panels: PanelRecord[];
  telemetry_ticks: TelemetryTick[];
  inspections: InspectionRecord[];
  summary: PlantSummary;
}

export interface HealthResponse {
  status: string;
  mode: string;
  sqlite_path: string;
  models: {
    tabular: boolean;
    rgb: boolean;
    yolo: boolean;
    thermal: boolean;
    faiss: boolean;
  };
  llm: {
    provider: string;
    candidates: string[];
  };
}

export interface CatalogPhotoItem {
  id: string;
  label: string;
  name: string;
  path: string;
  url: string;
}

export interface TestCatalogResponse {
  rgb: CatalogPhotoItem[];
  thermal: CatalogPhotoItem[];
}

export interface QuickFollowup {
  label: string;
  prompt: string;
}

export interface ChatBreakdown {
  ml_items: string[];
  vision_items: string[];
  rag_docs: RetrievedDoc[];
  rag_status: string;
  missing_questions: string[];
}

export interface ChatMessage {
  id: number;
  panel_id: string | null;
  role: "user" | "assistant";
  content: string;
  model_used: string | null;
  citations: string[];
  breakdown: ChatBreakdown | null;
  quick_followups: QuickFollowup[];
  created_at: string;
}

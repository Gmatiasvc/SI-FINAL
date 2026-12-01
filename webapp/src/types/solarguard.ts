export type PanelVisualStatus =
  | "normal"
  | "suciedad visible"
  | "grieta visible"
  | "vista no evaluable";

export type HitlOrderStatus =
  | "SIN_ORDEN"
  | "PENDIENTE_APROBACION"
  | "APROBADA_POR_TECNICO"
  | "RECHAZADA_POR_TECNICO"
  | "DETENIDA_POR_INCERTIDUMBRE"
  | "NO_REQUERIDA";

export type FaultType = "none" | "suciedad" | "grieta";

export interface SolarArray {
  id: string;
  name: string;
  rows: number;
  cols: number;
  location: string;
}

export interface SolarPanel {
  id: string;
  arrayId: string;
  code: string;
  row: number;
  col: number;
  capacityKwh: number;
  rgbPhotoUrl: string | null;
  rgbPhotoName: string | null;
  thermalPhotoUrl: string | null;
  expectedKwh: number;
  observedKwh: number;
  discrepancyPct: number;
  isAnomaly: boolean;
  visualStatus: PanelVisualStatus;
  confidence: number | null;
}

export interface WeatherSnapshot {
  simHour: number;
  simLabel: string;
  irradiance: number; // Normalizada 0.0 - 1.1
  ambientTempC: number;
  moduleTempC: number;
  cloudFactor: number; // 0.0 - 1.0
  source: "Simulación local" | "API meteorológica";
}

export interface TelemetryPoint {
  label: string;
  irradiance: number;
  expectedTotalKwh: number;
  observedTotalKwh: number;
}

export interface FaultInjectionConfig {
  targetPanelId: string | null;
  faultType: FaultType;
  severityPct: number; // 15 - 50%
  active: boolean;
}

export interface StructuredInspectionReport {
  panel: string;
  energia_esperada: string;
  desviacion: string;
  condicion_visual: string;
  condicion_termica: string | null;
  pasos_revision: string[];
  citas: string[];
  incertidumbre_activa: boolean;
  requiere_aprobacion_humana: boolean;
  estado_orden: HitlOrderStatus;
  respaldo_documental: boolean;
  advertencias_seguridad: string[];
}

export interface InspectionExecution {
  threadId: string;
  panelId: string;
  latencyMs: number;
  report: StructuredInspectionReport;
  traceLog: string[];
  orderId?: string;
}

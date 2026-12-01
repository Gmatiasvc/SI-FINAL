import { useCallback, useEffect, useState } from "react";
import type {
  FaultInjectionConfig,
  FaultType,
  SolarArray,
  SolarPanel,
  TelemetryPoint,
  WeatherSnapshot,
} from "../types/solarguard";

const INITIAL_ARRAY: SolarArray = {
  id: "array-trujillo-01",
  name: "Arreglo Piloto Norte · String A",
  rows: 2,
  cols: 4,
  location: "Trujillo · Demo Operativa",
};

function computeSolarWeather(simHour: number, cloudFactor: number): WeatherSnapshot {
  // Curva solar gaussiana centrada a las 12:30 para demostración diurna realista.
  const daylight = Math.max(0, Math.exp(-Math.pow((simHour - 12.5) / 3.4, 2)));
  const irradiance = Number((daylight * cloudFactor * 0.96).toFixed(3));
  const ambientTempC = Number((19 + daylight * 10.5).toFixed(1));
  const moduleTempC = Number((ambientTempC + irradiance * 24).toFixed(1));
  const hh = Math.floor(simHour).toString().padStart(2, "0");
  const mm = Math.round((simHour % 1) * 60)
    .toString()
    .padStart(2, "0");

  return {
    simHour,
    simLabel: `${hh}:${mm}`,
    irradiance,
    ambientTempC,
    moduleTempC,
    cloudFactor,
    source: "Simulación local",
  };
}

function buildInitialPanels(weather: WeatherSnapshot): SolarPanel[] {
  const panels: SolarPanel[] = [];
  let idx = 1;
  for (let r = 0; r < INITIAL_ARRAY.rows; r += 1) {
    for (let c = 0; c < INITIAL_ARRAY.cols; c += 1) {
      const cap = 540;
      const expected = Number((cap * weather.irradiance * 0.92).toFixed(1));
      const jitter = 0.97 + ((r * 4 + c) % 3) * 0.01;
      const observed = Number((expected * jitter).toFixed(1));
      const disc = expected > 15 ? Number((((expected - observed) / expected) * 100).toFixed(1)) : 0;

      panels.push({
        id: `panel-${idx}`,
        arrayId: INITIAL_ARRAY.id,
        code: `STR-A-P0${idx}`,
        row: r,
        col: c,
        capacityKwh: cap,
        rgbPhotoUrl: null,
        rgbPhotoName: null,
        thermalPhotoUrl: null,
        expectedKwh: expected,
        observedKwh: observed,
        discrepancyPct: Math.max(0, disc),
        isAnomaly: false,
        visualStatus: "normal",
        confidence: null,
      });
      idx += 1;
    }
  }
  return panels;
}

export function usePlantSimulator() {
  const [arrayInfo, setArrayInfo] = useState<SolarArray>(INITIAL_ARRAY);
  const [simHour, setSimHour] = useState<number>(11.0);
  const [cloudFactor, setCloudFactor] = useState<number>(0.92);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [weather, setWeather] = useState<WeatherSnapshot>(() => computeSolarWeather(11.0, 0.92));
  const [panels, setPanels] = useState<SolarPanel[]>(() =>
    buildInitialPanels(computeSolarWeather(11.0, 0.92)),
  );
  const [faultConfig, setFaultConfig] = useState<FaultInjectionConfig>({
    targetPanelId: "panel-3",
    faultType: "suciedad",
    severityPct: 36,
    active: false,
  });
  const [history, setHistory] = useState<TelemetryPoint[]>(() => {
    const w = computeSolarWeather(11.0, 0.92);
    const p = buildInitialPanels(w);
    return [
      {
        label: w.simLabel,
        irradiance: w.irradiance,
        expectedTotalKwh: Number(p.reduce((acc, x) => acc + x.expectedKwh, 0).toFixed(1)),
        observedTotalKwh: Number(p.reduce((acc, x) => acc + x.observedKwh, 0).toFixed(1)),
      },
    ];
  });

  const evaluatePanels = useCallback(
    (nextWeather: WeatherSnapshot, nextFault: FaultInjectionConfig) => {
      setPanels((prev) => {
        const updated = prev.map((panel) => {
          const tempLoss = Math.max(0.82, 1 - Math.max(0, nextWeather.moduleTempC - 25) * 0.0035);
          const expected = Number(
            (panel.capacityKwh * nextWeather.irradiance * tempLoss).toFixed(1),
          );
          const isTarget = nextFault.active && nextFault.targetPanelId === panel.id;
          const dropFactor = isTarget ? 1 - nextFault.severityPct / 100 : 0.975;
          const observed = Number((expected * dropFactor).toFixed(1));
          const disc =
            expected >= 20
              ? Number(Math.max(0, ((expected - observed) / expected) * 100).toFixed(1))
              : 0;
          const isAnomaly = disc >= 15;

          return {
            ...panel,
            expectedKwh: expected,
            observedKwh: observed,
            discrepancyPct: disc,
            isAnomaly,
            visualStatus: isTarget
              ? nextFault.faultType === "grieta"
                ? ("grieta visible" as const)
                : ("suciedad visible" as const)
              : panel.visualStatus === "normal" || !isAnomaly
                ? ("normal" as const)
                : panel.visualStatus,
          };
        });

        setHistory((hist) => [
          ...hist.slice(-17),
          {
            label: nextWeather.simLabel,
            irradiance: nextWeather.irradiance,
            expectedTotalKwh: Number(updated.reduce((acc, x) => acc + x.expectedKwh, 0).toFixed(1)),
            observedTotalKwh: Number(updated.reduce((acc, x) => acc + x.observedKwh, 0).toFixed(1)),
          },
        ]);

        return updated;
      });
    },
    [],
  );

  const stepHour = useCallback(
    (deltaHours = 0.5) => {
      setSimHour((prevHour) => {
        const nextHour = prevHour + deltaHours > 18.5 ? 6.5 : prevHour + deltaHours;
        const nextWeather = computeSolarWeather(nextHour, cloudFactor);
        setWeather(nextWeather);
        evaluatePanels(nextWeather, faultConfig);
        return nextHour;
      });
    },
    [cloudFactor, evaluatePanels, faultConfig],
  );

  useEffect(() => {
    if (!isPlaying) return undefined;
    const timer = window.setInterval(() => {
      stepHour(0.5);
    }, 1800);
    return () => window.clearInterval(timer);
  }, [isPlaying, stepHour]);

  const updateCloudFactor = (nextCloud: number) => {
    setCloudFactor(nextCloud);
    const nextWeather = computeSolarWeather(simHour, nextCloud);
    setWeather(nextWeather);
    evaluatePanels(nextWeather, faultConfig);
  };

  const toggleFault = (active: boolean, targetPanelId?: string, faultType?: FaultType, severityPct?: number) => {
    const nextFault: FaultInjectionConfig = {
      targetPanelId: targetPanelId ?? faultConfig.targetPanelId,
      faultType: faultType ?? faultConfig.faultType,
      severityPct: severityPct ?? faultConfig.severityPct,
      active,
    };
    setFaultConfig(nextFault);
    evaluatePanels(weather, nextFault);
  };

  const registerPanel = (code: string, capacityKwh: number, rgbPhotoUrl: string | null, rgbPhotoName: string | null) => {
    setPanels((prev) => {
      const nextIndex = prev.length;
      const cols = Math.max(arrayInfo.cols, 4);
      const row = Math.floor(nextIndex / cols);
      const col = nextIndex % cols;
      if (row + 1 > arrayInfo.rows) {
        setArrayInfo((arr) => ({ ...arr, rows: row + 1 }));
      }
      const expected = Number((capacityKwh * weather.irradiance * 0.92).toFixed(1));
      const observed = Number((expected * 0.98).toFixed(1));
      const newPanel: SolarPanel = {
        id: `panel-${Date.now().toString(36)}`,
        arrayId: arrayInfo.id,
        code,
        row,
        col,
        capacityKwh,
        rgbPhotoUrl,
        rgbPhotoName,
        thermalPhotoUrl: null,
        expectedKwh: expected,
        observedKwh: observed,
        discrepancyPct: expected >= 20 ? 2.0 : 0,
        isAnomaly: false,
        visualStatus: "normal",
        confidence: null,
      };
      return [...prev, newPanel];
    });
  };

  const attachPanelPhoto = (panelId: string, url: string, fileName: string, kind: "rgb" | "thermal") => {
    setPanels((prev) =>
      prev.map((p) =>
        p.id === panelId
          ? kind === "rgb"
            ? { ...p, rgbPhotoUrl: url, rgbPhotoName: fileName }
            : { ...p, thermalPhotoUrl: url }
          : p,
      ),
    );
  };

  return {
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
  };
}

import type { TelemetryTick } from "../types/solarguard";

interface TelemetryChartProps {
  ticks: TelemetryTick[];
  faultOnsetLabel: string | null;
}

export function TelemetryChart({ ticks, faultOnsetLabel }: TelemetryChartProps) {
  const width = 680;
  const height = 165;
  const padL = 48;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const data = ticks.length > 0 ? ticks : [];
  const maxVal = Math.max(
    100,
    ...data.map((t) => Math.max(t.expected_total_kwh, t.observed_total_kwh)),
  );
  const yCeiling = Math.ceil(maxVal / 100) * 100;

  const xAt = (idx: number) => {
    if (data.length <= 1) return padL + innerW / 2;
    return padL + (idx / (data.length - 1)) * innerW;
  };
  const yAt = (val: number) => padT + innerH - (Math.max(0, val) / yCeiling) * innerH;

  const expectedPoints = data.map((t, i) => `${xAt(i)},${yAt(t.expected_total_kwh)}`).join(" ");
  const observedPoints = data.map((t, i) => `${xAt(i)},${yAt(t.observed_total_kwh)}`).join(" ");

  const firstFaultIdx = data.findIndex((t) => t.fault_active);
  let lastFaultIdx = -1;
  for (let i = data.length - 1; i >= 0; i -= 1) {
    if (data[i].fault_active) {
      lastFaultIdx = i;
      break;
    }
  }

  const latest = data[data.length - 1];
  const hasFaultNow = Boolean(latest?.fault_active);

  return (
    <section className="card" aria-labelledby="chart-heading">
      <div className="card-header">
        <div>
          <h2 id="chart-heading" className="card-title-sm">
            Generación Esperada (ML) vs. Observada del Arreglo
          </h2>
          <p className="card-subtitle">
            Serie acumulada en SQLite ({data.length} lecturas)
            {faultOnsetLabel ? ` · Falla inyectada desde ${faultOnsetLabel}` : ""}
          </p>
        </div>

        <div className="chart-legend" aria-label="Leyenda de series">
          <span className="legend-item">
            <span className="legend-swatch legend-swatch--expected" />
            Esperada ML
          </span>
          <span className="legend-item">
            <span
              className={`legend-swatch ${
                hasFaultNow ? "legend-swatch--alert" : "legend-swatch--nominal"
              }`}
            />
            Observada
          </span>
        </div>
      </div>

      {data.length === 0 ? (
        <p className="empty-copy">Sin ticks registrados todavía.</p>
      ) : (
        <div className="chart-wrap">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="telemetry-svg"
            role="img"
            aria-label="Gráfico de líneas de generación esperada frente a generación observada"
          >
            {/* Horizontal grid lines */}
            {[0, 0.5, 1].map((frac) => {
              const y = padT + innerH * (1 - frac);
              const val = Math.round(yCeiling * frac);
              return (
                <g key={frac}>
                  <line
                    x1={padL}
                    x2={width - padR}
                    y1={y}
                    y2={y}
                    stroke="#E2E8F0"
                    strokeWidth="1"
                  />
                  <text
                    x={padL - 8}
                    y={y + 4}
                    textAnchor="end"
                    fontSize="10"
                    fill="#526071"
                    className="mono"
                  >
                    {val}
                  </text>
                </g>
              );
            })}

            {/* Shaded fault band */}
            {firstFaultIdx >= 0 && lastFaultIdx >= firstFaultIdx && (
              <rect
                x={Math.max(padL, xAt(firstFaultIdx) - 10)}
                y={padT}
                width={Math.max(18, xAt(lastFaultIdx) - xAt(firstFaultIdx) + 20)}
                height={innerH}
                fill="rgba(220, 38, 38, 0.10)"
                stroke="rgba(220, 38, 38, 0.35)"
                strokeDasharray="3 3"
              />
            )}

            {/* Expected ML polyline */}
            <polyline
              fill="none"
              stroke="#1B1E23"
              strokeWidth="2.2"
              points={expectedPoints}
            />

            {/* Observed polyline */}
            <polyline
              fill="none"
              stroke={hasFaultNow ? "#DC2626" : "#15803D"}
              strokeWidth="2.2"
              strokeDasharray={hasFaultNow ? "0" : "0"}
              points={observedPoints}
            />

            {/* Data dots & X labels */}
            {data.map((t, i) => {
              const showLabel =
                data.length <= 8 || i === 0 || i === data.length - 1 || i % Math.ceil(data.length / 6) === 0;
              return (
                <g key={t.id}>
                  <circle
                    cx={xAt(i)}
                    cy={yAt(t.observed_total_kwh)}
                    r={t.fault_active ? 3.5 : 2.5}
                    fill={t.fault_active ? "#DC2626" : "#15803D"}
                  />
                  {showLabel && (
                    <text
                      x={xAt(i)}
                      y={height - 6}
                      textAnchor="middle"
                      fontSize="10"
                      fill="#526071"
                      className="mono"
                    >
                      {t.sim_label}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      )}
    </section>
  );
}

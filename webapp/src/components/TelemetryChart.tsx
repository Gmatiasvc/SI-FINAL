import type { TelemetryPoint } from "../types/solarguard";

interface TelemetryChartProps {
  points: TelemetryPoint[];
}

export function TelemetryChart({ points }: TelemetryChartProps) {
  const width = 640;
  const height = 190;
  const padX = 44;
  const padY = 20;

  const maxVal = Math.max(
    100,
    ...points.flatMap((p) => [p.expectedTotalKwh, p.observedTotalKwh]),
  );

  const toX = (idx: number) =>
    points.length <= 1
      ? padX
      : padX + (idx / (points.length - 1)) * (width - padX * 2);
  const toY = (val: number) =>
    height - padY - (val / maxVal) * (height - padY * 2);

  const expectedLine = points.map((p, i) => `${toX(i)},${toY(p.expectedTotalKwh)}`).join(" ");
  const observedLine = points.map((p, i) => `${toX(i)},${toY(p.observedTotalKwh)}`).join(" ");

  return (
    <section className="panel-surface" aria-label="Serie temporal simulada de generación">
      <div className="section-head">
        <div>
          <h2>Generación acumulada del arreglo (simulación)</h2>
          <p className="muted-copy">
            Comparación en tiempo real entre energía esperada ML y observada del arreglo.
          </p>
        </div>
        <div className="chart-legend">
          <span className="legend-item">
            <span className="dot dot-expected" /> Esperada (ML)
          </span>
          <span className="legend-item">
            <span className="dot dot-observed" /> Observada
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="telemetry-svg"
        role="img"
        aria-label="Gráfica lineal de generación esperada versus observada"
      >
        <line x1={padX} y1={padY} x2={padX} y2={height - padY} className="axis-line" />
        <line
          x1={padX}
          y1={height - padY}
          x2={width - padX}
          y2={height - padY}
          className="axis-line"
        />
        <text x={8} y={padY + 6} className="axis-text">
          {Math.round(maxVal)}
        </text>
        <text x={14} y={height - padY} className="axis-text">
          0
        </text>

        {points.length > 1 && (
          <>
            <polyline fill="none" className="line-expected" points={expectedLine} />
            <polyline fill="none" className="line-observed" points={observedLine} />
          </>
        )}

        {points.map((pt, idx) => (
          <g key={`${pt.label}-${idx}`}>
            <circle cx={toX(idx)} cy={toY(pt.expectedTotalKwh)} r={3} className="pt-expected" />
            <circle cx={toX(idx)} cy={toY(pt.observedTotalKwh)} r={3} className="pt-observed" />
            {(idx === 0 || idx === points.length - 1 || idx % 3 === 0) && (
              <text x={toX(idx)} y={height - 4} textAnchor="middle" className="axis-text">
                {pt.label}
              </text>
            )}
          </g>
        ))}
      </svg>
    </section>
  );
}

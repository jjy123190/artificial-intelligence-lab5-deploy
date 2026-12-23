import { useState } from "react";
export interface ChartLine {
  id: string;
  name: string;
  color: string;
  points: { x: number; y: number | null }[];
}
export default function EvaluationChart({
  title,
  lines,
  xLabel,
  metric,
  xMax = 100,
  xTicks,
  headingLevel = 2,
}: {
  title: string;
  headingLevel?: 2 | 3;
  lines: ChartLine[];
  xLabel: string;
  metric: "EM" | "F1";
  xMax?: number;
  xTicks?: { value: number; label: string }[];
}) {
  const Heading = headingLevel === 2 ? "h2" : "h3";
  const [cursor, setCursor] = useState<number | null>(null);
  const width = 860,
    height = 330,
    left = 57,
    right = 24,
    top = 22,
    bottom = 53;
  const plotWidth = width - left - right,
    plotHeight = height - top - bottom;
  const yMax = metric === "EM" ? 100 : 1;
  const sx = (x: number) => left + (x / xMax) * plotWidth;
  const sy = (y: number) => top + (1 - y / yMax) * plotHeight;
  const cx = cursor ?? xMax;
  const ticks =
    xTicks ??
    Array.from({ length: 6 }, (_, i) => ({
      value: (i * xMax) / 5,
      label: String(Math.round((i * xMax) / 5)),
    }));
  const reading = lines.map((line) => {
    const point = line.points.reduce<
      { x: number; y: number | null } | undefined
    >(
      (best, p) =>
        !best || Math.abs(p.x - cx) < Math.abs(best.x - cx) ? p : best,
      undefined,
    );
    return { ...line, point };
  });
  return (
    <figure className="l5-chart" aria-label={title}>
      <figcaption>
        <Heading>{title}</Heading>
        <span>{metric === "EM" ? "EM（%）" : "Token F1"}</span>
      </figcaption>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${title}。${xLabel}，纵轴${metric}。精确值见图下方。`}
        onPointerMove={(e) => {
          const bounds = e.currentTarget.getBoundingClientRect();
          setCursor(
            Math.max(
              0,
              Math.min(
                xMax,
                ((((e.clientX - bounds.left) / bounds.width) * width - left) /
                  plotWidth) *
                  xMax,
              ),
            ),
          );
        }}
        onPointerLeave={() => setCursor(null)}
      >
        <title>{title}</title>
        {Array.from({ length: 6 }, (_, i) => (i * yMax) / 5).map((y) => (
          <g key={y}>
            <line
              x1={left}
              x2={width - right}
              y1={sy(y)}
              y2={sy(y)}
              stroke="currentColor"
              className="l5-gridline"
            />
            <text x={left - 10} y={sy(y) + 4} textAnchor="end">
              {metric === "EM" ? y.toFixed(0) : y.toFixed(1)}
            </text>
          </g>
        ))}
        {ticks.map((t) => (
          <text
            key={t.value}
            x={sx(t.value)}
            y={height - bottom + 24}
            textAnchor="middle"
          >
            {t.label}
          </text>
        ))}
        <text x={left + plotWidth / 2} y={height - 7} textAnchor="middle">
          {xLabel}
        </text>
        {lines.map((line) => {
          const valid = line.points.filter(
            (p): p is { x: number; y: number } => p.y !== null,
          );
          return (
            <g key={line.id}>
              <path
                d={valid
                  .map(
                    (p, i) =>
                      `${i ? "L" : "M"}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`,
                  )
                  .join(" ")}
                fill="none"
                stroke={line.color}
                strokeWidth={2.2}
                strokeLinejoin="round"
              />
              {valid.length <= 5 &&
                valid.map((p, i) => (
                  <circle
                    key={i}
                    cx={sx(p.x)}
                    cy={sy(p.y)}
                    r={4}
                    fill={line.color}
                  />
                ))}
            </g>
          );
        })}
        {lines.length > 0 && (
          <line
            x1={sx(cx)}
            x2={sx(cx)}
            y1={top}
            y2={height - bottom}
            stroke="currentColor"
            opacity=".25"
            strokeDasharray="4 4"
          />
        )}
        {reading.map(
          (r) =>
            r.point?.y != null && (
              <circle
                key={r.id}
                cx={sx(r.point.x)}
                cy={sy(r.point.y)}
                r={4}
                fill={r.color}
                stroke="white"
                strokeWidth={1.5}
              />
            ),
        )}
      </svg>
      <div className="l5-chart-legend">
        {reading.map((r) => (
          <div key={r.id}>
            <i style={{ background: r.color }} />
            <span>{r.name}</span>
            <strong>
              {r.point?.y == null
                ? "—"
                : r.point.y.toFixed(metric === "EM" ? 2 : 4)}
              {metric === "EM" ? "%" : ""}
            </strong>
          </div>
        ))}
      </div>
      <label className="l5-chart-scrub">
        <span>
          读数位置：{cx.toFixed(xMax <= 2 ? 1 : 0)}
          {xMax === 100 ? "%" : ""}
        </span>
        <input
          type="range"
          min="0"
          max={xMax}
          step={xMax / 200}
          value={cx}
          aria-label={`${title}读数位置`}
          onChange={(e) => setCursor(Number(e.target.value))}
        />
      </label>
      {lines.length === 0 && <p className="l5-empty">勾选一种方法查看曲线。</p>}
    </figure>
  );
}

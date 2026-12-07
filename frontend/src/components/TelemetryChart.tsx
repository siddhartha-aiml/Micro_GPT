import React, { useMemo, useState } from 'react';

export interface ChartPoint {
  step: number;
  value: number;
}

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  points: ChartPoint[];
  dashed?: boolean;
  markersOnly?: boolean;
  showDots?: boolean;
  yAxis?: 'left' | 'right';
  formatValue?: (v: number) => string;
}

interface TelemetryChartProps {
  title: string;
  subtitle?: string;
  badge?: string;
  series: ChartSeries[];
  allowLogToggle?: boolean;
  defaultLog?: boolean;
  leftAxisLabel?: string;
  rightAxisLabel?: string;
  height?: number;
}

function defaultFormat(v: number): string {
  if (!Number.isFinite(v)) return '—';
  const abs = Math.abs(v);
  if (abs === 0) return '0';
  if (abs < 0.001) return v.toExponential(2);
  if (abs < 10) return v.toFixed(3);
  if (abs < 1000) return v.toFixed(1);
  if (abs < 1e6) return `${(v / 1e3).toFixed(1)}k`;
  return `${(v / 1e6).toFixed(2)}M`;
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({
  title,
  subtitle,
  badge,
  series,
  allowLogToggle = false,
  defaultLog = false,
  leftAxisLabel,
  rightAxisLabel,
  height = 220,
}) => {
  const [logScale, setLogScale] = useState<boolean>(defaultLog);
  const [hoverStep, setHoverStep] = useState<number | null>(null);

  const hasRightAxis = series.some((s) => s.yAxis === 'right' && s.points.length > 0);
  const width = 560;
  const padTop = 18;
  const padBottom = 30;
  const padLeft = 56;
  const padRight = hasRightAxis ? 56 : 18;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const { allSteps, minX, maxX, leftMin, leftMax, rightMin, rightMax } = useMemo(() => {
    const stepSet = new Set<number>();
    const leftVals: number[] = [];
    const rightVals: number[] = [];

    for (const s of series) {
      for (const p of s.points) {
        if (!Number.isFinite(p.value) || !Number.isFinite(p.step)) continue;
        stepSet.add(p.step);
        if (s.yAxis === 'right') {
          rightVals.push(p.value);
        } else {
          if (!logScale || p.value > 0) leftVals.push(p.value);
        }
      }
    }

    const sortedSteps = Array.from(stepSet).sort((a, b) => a - b);
    const xMin = sortedSteps.length ? sortedSteps[0] : 0;
    const xMax = sortedSteps.length ? sortedSteps[sortedSteps.length - 1] : 1;

    const calcRange = (vals: number[], useLog: boolean): [number, number] => {
      if (vals.length === 0) return useLog ? [0.1, 10] : [0, 1];
      let lo = Math.min(...vals);
      let hi = Math.max(...vals);
      if (useLog) {
        lo = Math.max(lo, 1e-8);
        hi = Math.max(hi, lo * 1.2);
        const logLo = Math.log10(lo);
        const logHi = Math.log10(hi);
        const span = Math.max(logHi - logLo, 0.2);
        return [Math.pow(10, logLo - span * 0.08), Math.pow(10, logHi + span * 0.08)];
      }
      if (hi === lo) {
        const delta = Math.abs(hi) * 0.1 || 1;
        return [lo - delta, hi + delta];
      }
      const span = hi - lo;
      return [lo - span * 0.08, hi + span * 0.08];
    };

    const [lMin, lMax] = calcRange(leftVals, logScale);
    const [rMin, rMax] = calcRange(rightVals, false);

    return {
      allSteps: sortedSteps,
      minX: xMin,
      maxX: xMax === xMin ? xMin + 1 : xMax,
      leftMin: lMin,
      leftMax: lMax,
      rightMin: rMin,
      rightMax: rMax,
    };
  }, [series, logScale]);

  const mapX = (step: number): number => {
    const t = (step - minX) / (maxX - minX || 1);
    return padLeft + t * plotW;
  };

  const mapY = (val: number, axis: 'left' | 'right' = 'left'): number => {
    if (axis === 'right') {
      const t = (val - rightMin) / (rightMax - rightMin || 1);
      return padTop + (1 - t) * plotH;
    }
    if (logScale) {
      const safeVal = Math.max(val, 1e-8);
      const t =
        (Math.log10(safeVal) - Math.log10(leftMin)) /
        (Math.log10(leftMax) - Math.log10(leftMin) || 1);
      return padTop + (1 - t) * plotH;
    }
    const t = (val - leftMin) / (leftMax - leftMin || 1);
    return padTop + (1 - t) * plotH;
  };

  const yTicks = useMemo(() => {
    const count = 4;
    const ticks: { y: number; leftLabel: string; rightLabel?: string }[] = [];
    for (let i = 0; i <= count; i++) {
      const frac = i / count;
      const y = padTop + (1 - frac) * plotH;
      const lVal = logScale
        ? Math.pow(10, Math.log10(leftMin) + frac * (Math.log10(leftMax) - Math.log10(leftMin)))
        : leftMin + frac * (leftMax - leftMin);
      const rVal = rightMin + frac * (rightMax - rightMin);
      ticks.push({
        y,
        leftLabel: defaultFormat(lVal),
        rightLabel: hasRightAxis ? defaultFormat(rVal) : undefined,
      });
    }
    return ticks;
  }, [leftMin, leftMax, rightMin, rightMax, logScale, plotH, hasRightAxis]);

  const xTicks = useMemo(() => {
    if (allSteps.length === 0) return [];
    const count = Math.min(5, allSteps.length);
    if (count === 1) return [{ x: mapX(allSteps[0]), label: String(allSteps[0]) }];
    const ticks: { x: number; label: string }[] = [];
    for (let i = 0; i < count; i++) {
      const step = Math.round(minX + (i / (count - 1)) * (maxX - minX));
      ticks.push({ x: mapX(step), label: String(step) });
    }
    return ticks;
  }, [allSteps, minX, maxX]);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (allSteps.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const clamped = Math.max(padLeft, Math.min(padLeft + plotW, relX));
    const targetStep = minX + ((clamped - padLeft) / plotW) * (maxX - minX);

    let nearest = allSteps[0];
    let bestDist = Math.abs(nearest - targetStep);
    for (let i = 1; i < allSteps.length; i++) {
      const dist = Math.abs(allSteps[i] - targetStep);
      if (dist < bestDist) {
        bestDist = dist;
        nearest = allSteps[i];
      }
    }
    setHoverStep(nearest);
  };

  const hoverValues = useMemo(() => {
    if (hoverStep === null) return [];
    return series
      .map((s) => {
        const pt = s.points.find((p) => p.step === hoverStep);
        if (!pt) return null;
        return {
          id: s.id,
          label: s.label,
          color: s.color,
          formatted: s.formatValue ? s.formatValue(pt.value) : defaultFormat(pt.value),
        };
      })
      .filter(Boolean) as { id: string; label: string; color: string; formatted: string }[];
  }, [hoverStep, series]);

  const hasData = allSteps.length > 0;

  return (
    <div className="panel-card chart-card">
      <div className="chart-header">
        <div className="chart-title-group">
          <h3 className="chart-title">{title}</h3>
          {subtitle && <span className="chart-subtitle">{subtitle}</span>}
        </div>
        <div className="chart-controls">
          {badge && <span className="chart-badge">{badge}</span>}
          {allowLogToggle && (
            <div className="scale-toggle" role="group" aria-label="Y-axis scale">
              <button
                type="button"
                className={!logScale ? 'active' : ''}
                onClick={() => setLogScale(false)}
              >
                Lin
              </button>
              <button
                type="button"
                className={logScale ? 'active' : ''}
                onClick={() => setLogScale(true)}
              >
                Log
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Legend */}
      <div className="chart-legend">
        {series.map((s) => {
          const latest = s.points.length ? s.points[s.points.length - 1] : null;
          const formatted = latest
            ? s.formatValue
              ? s.formatValue(latest.value)
              : defaultFormat(latest.value)
            : '—';
          return (
            <span key={s.id} className="legend-item">
              <span
                className={`legend-swatch ${s.markersOnly ? 'dot' : ''} ${s.dashed ? 'dashed' : ''}`}
                style={{ backgroundColor: s.color, borderColor: s.color }}
              />
              <span className="legend-label">{s.label}</span>
              <code className="legend-val">{formatted}</code>
            </span>
          );
        })}
      </div>

      {/* SVG Plot */}
      <div className="chart-svg-wrap">
        {!hasData ? (
          <div className="chart-empty">Awaiting live telemetry steps…</div>
        ) : (
          <>
            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="chart-svg"
              onMouseMove={handleMouseMove}
              onMouseLeave={() => setHoverStep(null)}
            >
              {/* Horizontal Grid + Y Ticks */}
              {yTicks.map((t, idx) => (
                <g key={idx}>
                  <line
                    x1={padLeft}
                    x2={width - padRight}
                    y1={t.y}
                    y2={t.y}
                    className="chart-grid-line"
                  />
                  <text x={padLeft - 8} y={t.y + 3.5} textAnchor="end" className="chart-axis-text">
                    {t.leftLabel}
                  </text>
                  {t.rightLabel && (
                    <text
                      x={width - padRight + 8}
                      y={t.y + 3.5}
                      textAnchor="start"
                      className="chart-axis-text right"
                    >
                      {t.rightLabel}
                    </text>
                  )}
                </g>
              ))}

              {/* X Ticks */}
              {xTicks.map((t, idx) => (
                <g key={idx}>
                  <line
                    x1={t.x}
                    x2={t.x}
                    y1={padTop}
                    y2={height - padBottom}
                    className="chart-grid-line vertical"
                  />
                  <text
                    x={t.x}
                    y={height - 10}
                    textAnchor="middle"
                    className="chart-axis-text"
                  >
                    {t.label}
                  </text>
                </g>
              ))}

              {/* Axis labels */}
              {leftAxisLabel && (
                <text x={padLeft} y={11} className="chart-axis-caption">
                  {leftAxisLabel}
                </text>
              )}
              {rightAxisLabel && hasRightAxis && (
                <text x={width - padRight} y={11} textAnchor="end" className="chart-axis-caption">
                  {rightAxisLabel}
                </text>
              )}

              {/* Series paths & markers */}
              {series.map((s) => {
                const validPts = s.points.filter(
                  (p) =>
                    Number.isFinite(p.value) &&
                    Number.isFinite(p.step) &&
                    (!logScale || s.yAxis === 'right' || p.value > 0),
                );
                if (validPts.length === 0) return null;

                const pathD =
                  !s.markersOnly && validPts.length > 1
                    ? validPts
                        .map(
                          (p, i) =>
                            `${i === 0 ? 'M' : 'L'} ${mapX(p.step).toFixed(1)} ${mapY(p.value, s.yAxis).toFixed(1)}`,
                        )
                        .join(' ')
                    : null;

                const showCircles = s.markersOnly || s.showDots || validPts.length <= 16;

                return (
                  <g key={s.id}>
                    {pathD && (
                      <path
                        d={pathD}
                        fill="none"
                        stroke={s.color}
                        strokeWidth={s.dashed ? 1.6 : 2}
                        strokeDasharray={s.dashed ? '5 4' : undefined}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    )}
                    {showCircles &&
                      validPts.map((p, i) => (
                        <circle
                          key={i}
                          cx={mapX(p.step)}
                          cy={mapY(p.value, s.yAxis)}
                          r={s.markersOnly ? 4.2 : 2.6}
                          fill={s.color}
                          stroke="#0d0d14"
                          strokeWidth={1.2}
                        />
                      ))}
                  </g>
                );
              })}

              {/* Hover Crosshair */}
              {hoverStep !== null && (
                <line
                  x1={mapX(hoverStep)}
                  x2={mapX(hoverStep)}
                  y1={padTop}
                  y2={height - padBottom}
                  className="chart-crosshair"
                />
              )}
            </svg>

            {/* Hover Tooltip */}
            {hoverStep !== null && hoverValues.length > 0 && (
              <div className="chart-tooltip">
                <div className="tooltip-step">Step {hoverStep.toLocaleString()}</div>
                {hoverValues.map((hv) => (
                  <div key={hv.id} className="tooltip-row">
                    <span className="tooltip-dot" style={{ backgroundColor: hv.color }} />
                    <span>{hv.label}</span>
                    <code>{hv.formatted}</code>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};

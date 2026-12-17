"use client";

import { useRef, useState } from "react";
import { LABEL_TEXT, LABEL_VAR, LABELS, pct, stateColor } from "@/lib/format";
import type { Probabilities, State } from "@/lib/types";

export interface TimelinePoint {
  x: number;              // seconds (unix time or seconds since start)
  probs: Probabilities;   // plotted probabilities (smoothed in the DSS views)
  state: State;           // confirmed DSS state for the strip below the plot
}

const W = 800;
const H = 250;
const M = { top: 10, right: 12, bottom: 44, left: 38 };
const STRIP_H = 10;

/**
 * Class-probability lines over time with the DSS confirmed state as a strip
 * underneath. Hover shows a crosshair and the exact values.
 */
export default function Timeline({ points, threshold, formatX, emptyText }: {
  points: TimelinePoint[];
  threshold?: number;
  formatX: (x: number) => string;
  emptyText: string;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);

  if (points.length < 2) {
    return <p className="skeleton">{emptyText}</p>;
  }

  const x0 = points[0].x;
  const x1 = points[points.length - 1].x;
  const pw = W - M.left - M.right;
  const ph = H - M.top - M.bottom - STRIP_H - 6;
  const sx = (x: number) => M.left + ((x - x0) / Math.max(x1 - x0, 1e-9)) * pw;
  const sy = (p: number) => M.top + (1 - p) * ph;
  const stripY = M.top + ph + 6;

  const path = (l: (typeof LABELS)[number]) =>
    points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.probs[l]).toFixed(1)}`).join("");

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = ref.current?.getBoundingClientRect();
    if (!r) return;
    const x = ((e.clientX - r.left) / r.width) * W;
    let best = 0;
    for (let i = 1; i < points.length; i++) {
      if (Math.abs(sx(points[i].x) - x) < Math.abs(sx(points[best].x) - x)) best = i;
    }
    setHover(best);
  };

  const ticks = 5;
  const xTicks = Array.from({ length: ticks }, (_, i) => x0 + ((x1 - x0) * i) / (ticks - 1));
  const hp = hover !== null ? points[hover] : null;
  const tipLeftPct = hp ? (sx(hp.x) / W) * 100 : 0;

  return (
    <div className="chart">
      <div className="legend" style={{ marginBottom: 8 }}>
        {LABELS.map((l) => (
          <span key={l}><i className="swatch" style={{ ["--c" as string]: LABEL_VAR[l] }} />P({LABEL_TEXT[l]})</span>
        ))}
        {threshold !== undefined && <span><i className="swatch" style={{ ["--c" as string]: "var(--text-muted)" }} />
          confidence threshold</span>}
        <span><i className="swatch block" style={{ ["--c" as string]: "var(--text-muted)" }} />strip = confirmed DSS state</span>
      </div>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Class probabilities over time"
           onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line className="gridline" x1={M.left} x2={W - M.right} y1={sy(v)} y2={sy(v)} />
            <text x={M.left - 6} y={sy(v) + 4} textAnchor="end">{v * 100}%</text>
          </g>
        ))}
        {threshold !== undefined && (
          <line x1={M.left} x2={W - M.right} y1={sy(threshold)} y2={sy(threshold)}
                stroke="var(--text-muted)" strokeDasharray="5 4" strokeWidth={1.5} />
        )}
        {LABELS.map((l) => (
          <path key={l} d={path(l)} fill="none" stroke={LABEL_VAR[l]} strokeWidth={2}
                strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {points.map((p, i) => {
          const next = points[i + 1];
          const xa = sx(p.x);
          const xb = next ? sx(next.x) : xa + 2;
          return <rect key={i} x={xa} y={stripY} width={Math.max(xb - xa, 1)} height={STRIP_H}
                       fill={stateColor(p.state)} opacity={p.state === "uncertain" || p.state === "unknown" ? 0.35 : 1} />;
        })}
        <line className="baseline" x1={M.left} x2={W - M.right} y1={stripY + STRIP_H + 2} y2={stripY + STRIP_H + 2} />
        {xTicks.map((t, i) => (
          <text key={i} x={sx(t)} y={H - 12} textAnchor={i === 0 ? "start" : i === ticks - 1 ? "end" : "middle"}>
            {formatX(t)}
          </text>
        ))}
        {hp && (
          <g>
            <line className="crosshair" x1={sx(hp.x)} x2={sx(hp.x)} y1={M.top} y2={stripY + STRIP_H} />
            {LABELS.map((l) => (
              <circle key={l} cx={sx(hp.x)} cy={sy(hp.probs[l])} r={4.5} fill={LABEL_VAR[l]}
                      stroke="var(--surface-1)" strokeWidth={2} />
            ))}
          </g>
        )}
        <rect x={M.left} y={M.top} width={pw} height={stripY + STRIP_H - M.top} fill="transparent" />
      </svg>
      {hp && (
        <div className="tooltip" style={{ left: `${tipLeftPct}%`, top: 34,
             transform: tipLeftPct > 60 ? "translateX(calc(-100% - 12px))" : "translateX(12px)" }}>
          <div style={{ fontWeight: 600, marginBottom: 4 }}>{formatX(hp.x)}</div>
          {LABELS.map((l) => (
            <div className="tooltip-row" key={l}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <i className="dot" style={{ ["--dot" as string]: LABEL_VAR[l] }} />{LABEL_TEXT[l]}
              </span>
              <span>{pct(hp.probs[l], 1)}</span>
            </div>
          ))}
          <div className="tooltip-row" style={{ marginTop: 4, borderTop: "1px solid var(--grid)", paddingTop: 4 }}>
            <span>DSS state</span><span>{LABEL_TEXT[hp.state]}</span>
          </div>
        </div>
      )}
    </div>
  );
}

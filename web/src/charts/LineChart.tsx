/**
 * Line chart as SVG (D-15): one y-axis, thin lines, a legend, recessive
 * grid, and a crosshair with a tooltip showing every series at the hovered
 * step. Series colours are the palette's categorical slots (CSS variables,
 * light and dark).
 */
import { useId, useMemo, useRef, useState } from 'react';
import type { Point } from '../metrics';

export type Slot = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

export interface Series {
  name: string;
  points: Point[];
  /** Categorical colour slot, in the palette's fixed order (1 = blue, 2 = orange, 3 = aqua, …). */
  slot: Slot;
  /** line (2 px), faint (thin and light, e.g. raw values under a smoothed line), dots (markers joined by a line). */
  style?: 'line' | 'faint' | 'dots';
  /** Hide from the legend and tooltip (e.g. the faint raw line). */
  quiet?: boolean;
}

interface Props {
  title: string;
  series: Series[];
  xMax: number;
  yFormat?: (v: number) => string;
  /** Tick labels on the x-axis (default: the number). */
  xFormat?: (v: number) => string;
  /** How the tooltip names an x value (default: "step 1,000"). */
  xLabel?: (v: number) => string;
  /** Values in the tooltip (default: yFormat), e.g. with more digits than the ticks. */
  yTooltip?: (v: number) => string;
  /**
   * Fit the y-axis to points with x ≥ yFrom only; earlier points run off the
   * chart (clipped). Lets late differences show when early losses are far higher.
   */
  yFrom?: number;
  /** Horizontal reference lines, e.g. a baseline or the clipping threshold. */
  references?: { y: number; label: string }[];
  logY?: boolean;
  height?: number;
}

/** About five round tick values covering [lo, hi]. */
function ticks(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo || 1;
  const raw = span / n;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5, 10].find((f) => f * pow >= raw) as number) * pow;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step)
    out.push(Number(v.toPrecision(12)));
  return out;
}

/** Index of the point with x closest to `x` (points sorted by x). */
function nearest(points: Point[], x: number): number {
  let lo = 0;
  let hi = points.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if ((points[mid] as Point).x < x) lo = mid;
    else hi = mid;
  }
  if (points.length === 0) return -1;
  return Math.abs((points[lo] as Point).x - x) <= Math.abs((points[hi] as Point).x - x) ? lo : hi;
}

export function LineChart({
  title,
  series,
  xMax,
  yFormat = (v) => v.toPrecision(3),
  xFormat = (v) => v.toLocaleString('en'),
  xLabel = (v) => `step ${v.toLocaleString('en')}`,
  yTooltip = yFormat,
  yFrom = Number.NEGATIVE_INFINITY,
  references = [],
  logY = false,
  height = 210,
}: Props) {
  const W = 640;
  const H = height;
  const m = { left: 52, right: 14, top: 10, bottom: 26 };
  const svg = useRef<SVGSVGElement>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const clipId = useId();
  const f = (v: number) => (logY ? Math.log10(v) : v);

  const [y0, y1] = useMemo(() => {
    const f = (v: number) => (logY ? Math.log10(v) : v);
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (const s of series)
      for (const p of s.points)
        if (p.x >= yFrom && Number.isFinite(f(p.y))) {
          lo = Math.min(lo, f(p.y));
          hi = Math.max(hi, f(p.y));
        }
    for (const r of references) {
      lo = Math.min(lo, f(r.y));
      hi = Math.max(hi, f(r.y));
    }
    if (!Number.isFinite(lo)) return [0, 1];
    const pad = (hi - lo) * 0.06 || Math.abs(hi) * 0.1 || 1;
    return [lo - pad, hi + pad];
  }, [series, references, logY, yFrom]);
  const x = (v: number) => m.left + (v / (xMax || 1)) * (W - m.left - m.right);
  const y = (v: number) => m.top + (1 - (f(v) - y0) / (y1 - y0)) * (H - m.top - m.bottom);
  const path = (pts: Point[]) =>
    pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join('');
  const yTicks = logY ? ticks(y0, y1, 4).map((t) => 10 ** t) : ticks(y0, y1);
  const xTicks = ticks(0, xMax, 6).filter((t) => t <= xMax);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = svg.current?.getBoundingClientRect();
    if (!rect) return;
    const px = ((e.clientX - rect.left) / rect.width) * W;
    if (px < m.left || px > W - m.right) {
      setHoverX(null);
      return;
    }
    setHoverX(((px - m.left) / (W - m.left - m.right)) * xMax);
  };
  const shown = series.filter((s) => !s.quiet);
  const hits =
    hoverX === null
      ? []
      : shown
          .map((s) => ({ s, i: nearest(s.points, hoverX) }))
          .filter(({ i }) => i >= 0)
          .map(({ s, i }) => ({ s, p: s.points[i] as Point }));
  const hoverStep = hits.length
    ? hits.reduce((a, b) =>
        Math.abs(b.p.x - (hoverX as number)) < Math.abs(a.p.x - (hoverX as number)) ? b : a,
      ).p.x
    : null;

  return (
    <figure className="line-chart">
      <figcaption>
        <strong>{title}</strong>
        {shown.length > 1 && (
          <span className="legend-items">
            {shown.map((s) => (
              <span key={s.name} className="legend-item">
                <span className={`swatch slot-${s.slot}`} /> {s.name}
              </span>
            ))}
          </span>
        )}
      </figcaption>
      <div className="chart-wrap">
        <svg
          ref={svg}
          viewBox={`0 0 ${W} ${H}`}
          width="100%"
          role="img"
          aria-label={title}
          className="chart"
          onMouseMove={onMove}
          onMouseLeave={() => setHoverX(null)}
        >
          {yTicks.map((t) => (
            <g key={t}>
              <line className="grid" x1={m.left} x2={W - m.right} y1={y(t)} y2={y(t)} />
              <text className="tick" x={m.left - 6} y={y(t) + 4} textAnchor="end">
                {yFormat(t)}
              </text>
            </g>
          ))}
          {xTicks.map((t) => (
            <text key={t} className="tick" x={x(t)} y={H - 8} textAnchor="middle">
              {xFormat(t)}
            </text>
          ))}
          <line className="axis" x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} />
          {references.map((r) => (
            <g key={r.label}>
              <line className="reference" x1={m.left} x2={W - m.right} y1={y(r.y)} y2={y(r.y)} />
              <text className="tick" x={W - m.right - 4} y={y(r.y) - 4} textAnchor="end">
                {r.label}
              </text>
            </g>
          ))}
          <clipPath id={clipId}>
            <rect
              x={m.left}
              y={m.top - 5}
              width={W - m.left - m.right + 5}
              height={H - m.top - m.bottom + 5}
            />
          </clipPath>
          {series.map((s) => (
            <g
              key={s.name}
              className={`series slot-${s.slot} ${s.style ?? 'line'}`}
              clipPath={`url(#${clipId})`}
            >
              <path d={path(s.points)} />
              {s.style === 'dots' &&
                s.points.map((p) => <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r={3.5} />)}
            </g>
          ))}
          {hoverStep !== null && (
            <g className="crosshair">
              <line x1={x(hoverStep)} x2={x(hoverStep)} y1={m.top} y2={H - m.bottom} />
              {hits.map(({ s, p }) => (
                <circle key={s.name} className={`slot-${s.slot}`} cx={x(p.x)} cy={y(p.y)} r={4.5} />
              ))}
            </g>
          )}
          <rect
            x={m.left}
            y={m.top}
            width={W - m.left - m.right}
            height={H - m.top - m.bottom}
            className="hit"
          />
        </svg>
        {hoverStep !== null && hits.length > 0 && (
          <div
            className={`chart-tooltip${x(hoverStep) > W * 0.6 ? ' left' : ''}`}
            style={{ left: `${(x(hoverStep) / W) * 100}%` }}
          >
            {hits.map(({ s, p }) => (
              <div key={s.name}>
                <span className={`swatch slot-${s.slot}`} /> {s.name}:{' '}
                <strong>{yTooltip(p.y)}</strong> <span className="muted">{xLabel(p.x)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}

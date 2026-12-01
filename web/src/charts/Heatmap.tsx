/**
 * A heatmap on a canvas (D-15): rows are tokens, columns are features (or key
 * tokens for attention patterns). Each cell is one pixel in an offscreen
 * image that is scaled up without smoothing, so wide matrices (4,000 logits)
 * stay cheap. Hover shows the exact cell.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { css, RAMPS, useDark } from './colors';

export interface HeatmapProps {
  values: ArrayLike<number>;
  rows: number;
  cols: number;
  rowLabels: string[];
  /** Label of a column in the hover readout (e.g. "neuron 41" or a key token). */
  colLabel: (col: number) => string;
  /** sequential: 0 … max (probabilities); diverging: −m … +m around 0 (activations). */
  scale: 'sequential' | 'diverging';
  /** Fixed range for sequential scales, e.g. [0, 1] for probabilities. */
  range?: [number, number];
  /** Height of a row in CSS pixels. */
  rowHeight?: number;
  maxWidth?: number;
  ariaLabel: string;
}

const LABEL_WIDTH = 110;

export function Heatmap(props: HeatmapProps) {
  const {
    values,
    rows,
    cols,
    rowLabels,
    colLabel,
    scale,
    rowHeight = 16,
    maxWidth = 860,
    ariaLabel,
  } = props;
  const dark = useDark();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);

  const [lo, hi] = useMemo(() => {
    if (props.range) return props.range;
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < values.length; i++) {
      min = Math.min(min, values[i] as number);
      max = Math.max(max, values[i] as number);
    }
    if (scale === 'diverging') {
      const m = Math.max(Math.abs(min), Math.abs(max)) || 1;
      return [-m, m];
    }
    return [Math.min(0, min), max || 1];
  }, [values, scale, props.range]);

  const cellWidth = Math.max(1, Math.min(24, Math.floor((maxWidth - LABEL_WIDTH) / cols)));
  const width = Math.min(maxWidth - LABEL_WIDTH, cols * cellWidth);
  const height = rows * rowHeight;

  useEffect(() => {
    const target = canvas.current;
    if (!target) return;
    const color = RAMPS[dark ? 'dark' : 'light'][scale];
    const image = new ImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = values[r * cols + c] as number;
        const [R, G, B] = color((v - lo) / (hi - lo));
        const o = (r * cols + c) * 4;
        image.data[o] = R;
        image.data[o + 1] = G;
        image.data[o + 2] = B;
        image.data[o + 3] = 255;
      }
    }
    const pixels = document.createElement('canvas');
    pixels.width = cols;
    pixels.height = rows;
    pixels.getContext('2d')?.putImageData(image, 0, 0);
    const ratio = window.devicePixelRatio || 1;
    target.width = Math.round(width * ratio);
    target.height = Math.round(height * ratio);
    const ctx = target.getContext('2d');
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(pixels, 0, 0, target.width, target.height);
  }, [values, rows, cols, lo, hi, scale, dark, width, height]);

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.floor(((e.clientX - rect.left) / rect.width) * cols);
    const row = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
    setHover(row >= 0 && row < rows && col >= 0 && col < cols ? { row, col } : null);
  };

  const ramp = RAMPS[dark ? 'dark' : 'light'][scale];
  const gradient = `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map((t) => css(ramp(t))).join(', ')})`;
  const fmt = (v: number) => (Math.abs(v) >= 100 || v === 0 ? v.toFixed(0) : v.toPrecision(3));

  return (
    <div className="heatmap">
      <div className="heatmap-body">
        <div className="heatmap-labels" style={{ width: LABEL_WIDTH }}>
          {rowLabels.map((label, r) => (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: rows are positions; labels repeat
              key={r}
              className={hover?.row === r ? 'heatmap-label active' : 'heatmap-label'}
              style={{ height: rowHeight, lineHeight: `${rowHeight}px` }}
              title={label}
            >
              {label}
            </div>
          ))}
        </div>
        <canvas
          ref={canvas}
          style={{ width, height }}
          role="img"
          aria-label={ariaLabel}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
        />
      </div>
      <div className="heatmap-foot" style={{ marginLeft: LABEL_WIDTH }}>
        <div className="legend">
          <span>{fmt(lo)}</span>
          <span className="legend-bar" style={{ background: gradient }} />
          <span>{fmt(hi)}</span>
        </div>
        <span className="readout" aria-live="polite">
          {hover
            ? `${rowLabels[hover.row]} (pos ${hover.row}) · ${colLabel(hover.col)} · ${(values[hover.row * cols + hover.col] as number).toFixed(4)}`
            : `${rows} × ${cols} · hover a cell`}
        </span>
      </div>
    </div>
  );
}

/**
 * A heatmap on a canvas (D-15): rows are tokens, columns are features (or key
 * tokens for attention patterns). Each cell is one pixel in an offscreen
 * image that is scaled up without smoothing, so wide matrices (4,000 logits)
 * stay cheap. Hover shows the exact cell.
 *
 * Masked cells (e.g. the future in a causal attention pattern) are left
 * transparent: they are not "zero", they cannot exist.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { css, RAMPS, useDark } from './colors';

type Mask = (row: number, col: number) => boolean;

export interface HeatmapProps {
  values: ArrayLike<number>;
  rows: number;
  cols: number;
  rowLabels: string[];
  /** Label of a column in the hover readout (e.g. "neuron 41" or a key token). */
  colLabel: (col: number) => string;
  /** Column labels drawn above the map when the cells are wide enough. */
  colLabels?: string[];
  /** sequential: 0 … max (probabilities); diverging: −m … +m around 0 (activations). */
  scale: 'sequential' | 'diverging';
  /** Fixed range for sequential scales, e.g. [0, 1] for probabilities. */
  range?: [number, number];
  /** Cells that don't exist (drawn empty). */
  mask?: Mask;
  /** Height of a row in CSS pixels. */
  rowHeight?: number;
  /** Width of a column; default: fit into maxWidth (at most 24 px). */
  cellWidth?: number;
  maxWidth?: number;
  labelWidth?: number;
  /** Whether rows are token positions (shown as "(pos n)" in the readout). Default true. */
  rowsArePositions?: boolean;
  onCellClick?: (row: number, col: number) => void;
  ariaLabel: string;
}

/** Paint values into a cols × rows pixel canvas (masked cells transparent). */
function pixels(
  values: ArrayLike<number>,
  rows: number,
  cols: number,
  color: (t: number) => [number, number, number],
  lo: number,
  hi: number,
  mask?: Mask,
): HTMLCanvasElement {
  const image = new ImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (mask?.(r, c)) continue; // alpha stays 0
      const [R, G, B] = color(((values[r * cols + c] as number) - lo) / (hi - lo || 1));
      const o = (r * cols + c) * 4;
      image.data[o] = R;
      image.data[o + 1] = G;
      image.data[o + 2] = B;
      image.data[o + 3] = 255;
    }
  }
  const canvas = document.createElement('canvas');
  canvas.width = cols;
  canvas.height = rows;
  canvas.getContext('2d')?.putImageData(image, 0, 0);
  return canvas;
}

function draw(target: HTMLCanvasElement, source: HTMLCanvasElement, width: number, height: number) {
  const ratio = window.devicePixelRatio || 1;
  target.width = Math.round(width * ratio);
  target.height = Math.round(height * ratio);
  const ctx = target.getContext('2d');
  if (!ctx) return;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(source, 0, 0, target.width, target.height);
}

export function Heatmap(props: HeatmapProps) {
  const {
    values,
    rows,
    cols,
    rowLabels,
    colLabel,
    colLabels,
    scale,
    mask,
    rowHeight = 16,
    maxWidth = 860,
    labelWidth = 110,
    rowsArePositions = true,
    onCellClick,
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

  const cellWidth =
    props.cellWidth ?? Math.max(1, Math.min(24, Math.floor((maxWidth - labelWidth) / cols)));
  const width = Math.min(maxWidth - labelWidth, cols * cellWidth);
  const height = rows * rowHeight;
  const showColLabels = colLabels && width / cols >= 12;

  useEffect(() => {
    if (!canvas.current) return;
    const color = RAMPS[dark ? 'dark' : 'light'][scale];
    draw(canvas.current, pixels(values, rows, cols, color, lo, hi, mask), width, height);
  }, [values, rows, cols, lo, hi, scale, dark, width, height, mask]);

  const cellAt = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.floor(((e.clientX - rect.left) / rect.width) * cols);
    const row = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
    return row >= 0 && row < rows && col >= 0 && col < cols ? { row, col } : null;
  };

  const ramp = RAMPS[dark ? 'dark' : 'light'][scale];
  const gradient = `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map((t) => css(ramp(t))).join(', ')})`;
  const fmt = (v: number) => (Math.abs(v) >= 100 || v === 0 ? v.toFixed(0) : v.toPrecision(3));
  const readout = (() => {
    if (!hover) return `${rows} × ${cols} · hover a cell`;
    const where = `${rowLabels[hover.row]}${rowsArePositions ? ` (pos ${hover.row})` : ''} · ${colLabel(hover.col)}`;
    if (mask?.(hover.row, hover.col)) return `${where} · masked (a token can't see later tokens)`;
    return `${where} · ${(values[hover.row * cols + hover.col] as number).toFixed(4)}`;
  })();

  return (
    <div className="heatmap">
      {showColLabels && (
        <div className="heatmap-collabels" style={{ marginLeft: labelWidth, width }}>
          {colLabels.map((label, c) => (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: columns are positions; labels repeat
              key={c}
              className={hover?.col === c ? 'heatmap-collabel active' : 'heatmap-collabel'}
              style={{ width: width / cols }}
              title={label}
            >
              <span>{label}</span>
            </div>
          ))}
        </div>
      )}
      <div className="heatmap-body">
        <div className="heatmap-labels" style={{ width: labelWidth }}>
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
          className={mask ? 'masked' : undefined}
          style={{ width, height, cursor: onCellClick ? 'pointer' : 'crosshair' }}
          role="img"
          aria-label={ariaLabel}
          onMouseMove={(e) => setHover(cellAt(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const cell = cellAt(e);
            if (cell && onCellClick) onCellClick(cell.row, cell.col);
          }}
        />
      </div>
      <div className="heatmap-foot" style={{ marginLeft: labelWidth }}>
        <div className="legend">
          <span>{fmt(lo)}</span>
          <span className="legend-bar" style={{ background: gradient }} />
          <span>{fmt(hi)}</span>
        </div>
        <span className="readout" aria-live="polite">
          {readout}
        </span>
      </div>
    </div>
  );
}

const UNIT: [number, number] = [0, 1];

/** A small heatmap without labels, e.g. one head in a grid of all heads. */
export function Thumb({
  values,
  rows,
  cols,
  size,
  mask,
  range = UNIT,
}: {
  values: ArrayLike<number>;
  rows: number;
  cols: number;
  size: number;
  mask?: Mask;
  range?: [number, number];
}) {
  const dark = useDark();
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!canvas.current) return;
    const color = RAMPS[dark ? 'dark' : 'light'].sequential;
    draw(canvas.current, pixels(values, rows, cols, color, range[0], range[1], mask), size, size);
  }, [values, rows, cols, size, mask, range, dark]);
  // Drawn at `size` pixels, displayed at the width of its grid cell (square).
  return <canvas ref={canvas} className="thumb" />;
}

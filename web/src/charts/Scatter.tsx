/**
 * Thousands of labelled points on a canvas (D-15): the token embeddings in
 * 2-D. Points matching the search are drawn larger in the second series
 * colour; hovering shows the nearest token.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { useDark } from './colors';

const COLORS = {
  light: { point: 'rgba(37, 125, 224, 0.35)', match: '#f47230', ring: '#ffffff', ink: '#191919' },
  dark: { point: 'rgba(51, 140, 237, 0.45)', match: '#e76624', ring: '#191919', ink: '#efefef' },
};

export function Scatter({
  x,
  y,
  labels,
  highlight,
  ariaLabel,
}: {
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  labels: string[];
  /** Indices to emphasize (e.g. search matches). */
  highlight: Set<number>;
  ariaLabel: string;
}) {
  const W = 640;
  const H = 420;
  const pad = 12;
  const dark = useDark();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number | null>(null);

  const bounds = useMemo(() => {
    let [x0, x1, y0, y1] = [
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
    ];
    for (let i = 0; i < x.length; i++) {
      x0 = Math.min(x0, x[i] as number);
      x1 = Math.max(x1, x[i] as number);
      y0 = Math.min(y0, y[i] as number);
      y1 = Math.max(y1, y[i] as number);
    }
    return { x0, x1, y0, y1 };
  }, [x, y]);
  const px = (v: number) => pad + ((v - bounds.x0) / (bounds.x1 - bounds.x0 || 1)) * (W - 2 * pad);
  const py = (v: number) =>
    H - pad - ((v - bounds.y0) / (bounds.y1 - bounds.y0 || 1)) * (H - 2 * pad);

  useEffect(() => {
    const c = canvas.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    const ratio = window.devicePixelRatio || 1;
    c.width = W * ratio;
    c.height = H * ratio;
    ctx.scale(ratio, ratio);
    const colors = COLORS[dark ? 'dark' : 'light'];
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = colors.point;
    for (let i = 0; i < x.length; i++) {
      if (highlight.has(i)) continue;
      ctx.beginPath();
      ctx.arc(px(x[i] as number), py(y[i] as number), 2, 0, 2 * Math.PI);
      ctx.fill();
    }
    // Highlighted points on top, with a surface ring so overlapping marks stay distinct.
    for (const i of highlight) {
      ctx.beginPath();
      ctx.arc(px(x[i] as number), py(y[i] as number), 4.5, 0, 2 * Math.PI);
      ctx.fillStyle = colors.match;
      ctx.strokeStyle = colors.ring;
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
    }
    if (highlight.size > 0 && highlight.size <= 12) {
      ctx.fillStyle = colors.ink;
      ctx.font = '12px system-ui, sans-serif';
      for (const i of highlight)
        ctx.fillText(JSON.stringify(labels[i]), px(x[i] as number) + 7, py(y[i] as number) + 4);
    }
  });

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * W;
    const my = ((e.clientY - rect.top) / rect.height) * H;
    let best = -1;
    let bestD = 64; // within 8 px
    for (let i = 0; i < x.length; i++) {
      const d = (px(x[i] as number) - mx) ** 2 + (py(y[i] as number) - my) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    setHover(best >= 0 ? best : null);
  };

  return (
    <div>
      <canvas
        ref={canvas}
        className="scatter"
        style={{ width: '100%', maxWidth: W, aspectRatio: `${W} / ${H}` }}
        role="img"
        aria-label={ariaLabel}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      />
      <div className="readout" aria-live="polite">
        {hover !== null
          ? `token ${hover}: ${JSON.stringify(labels[hover])}`
          : 'hover a point to see its token'}
      </div>
    </div>
  );
}

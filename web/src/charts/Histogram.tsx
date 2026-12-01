/** A histogram as SVG bars (D-15): equal-width bins between min and max. */
export function Histogram({
  counts,
  min,
  max,
  label,
  log = false,
}: {
  counts: number[];
  min: number;
  max: number;
  label: string;
  /** Logarithmic heights (log10(1 + count)), so rare values in a long tail stay visible. */
  log?: boolean;
}) {
  const W = 520;
  const H = 160;
  const m = { left: 44, right: 8, top: 8, bottom: 24 };
  const h = (c: number) => (log ? Math.log10(1 + c) : c);
  const peak = Math.max(...counts.map(h), 1e-9);
  const bw = (W - m.left - m.right) / counts.length;
  const y = (c: number) => m.top + (H - m.top - m.bottom) * (1 - h(c) / peak);
  const fmt = (v: number) => (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1) : v.toFixed(3));
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={label}>
      <line className="axis" x1={m.left} x2={W - m.right} y1={H - m.bottom} y2={H - m.bottom} />
      {counts.map((c, i) => (
        <rect
          // biome-ignore lint/suspicious/noArrayIndexKey: bins are positional
          key={i}
          className="bar"
          x={m.left + i * bw + 1}
          y={y(c)}
          width={Math.max(1, bw - 2)}
          height={H - m.bottom - y(c)}
          rx={1.5}
        >
          <title>
            {fmt(min + ((max - min) * i) / counts.length)} …{' '}
            {fmt(min + ((max - min) * (i + 1)) / counts.length)}: {c} values
          </title>
        </rect>
      ))}
      <text className="tick" x={m.left} y={H - 6} textAnchor="start">
        {fmt(min)}
      </text>
      <text className="tick" x={W - m.right} y={H - 6} textAnchor="end">
        {fmt(max)}
      </text>
      <text className="tick" x={m.left - 6} y={m.top + 10} textAnchor="end">
        {Math.max(...counts)}
      </text>
      {log && (
        <text className="tick" x={W - m.right} y={m.top + 10} textAnchor="end">
          log scale
        </text>
      )}
      <text className="tick" x={m.left - 6} y={H - m.bottom} textAnchor="end">
        0
      </text>
    </svg>
  );
}

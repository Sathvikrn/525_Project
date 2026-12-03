// Shared building blocks for visuals: responsive sizing, animation clocks and animated SVG charts.
// Charts animate between states (bars grow/shrink, lines morph) instead of being redrawn, by keeping
// every mark keyed and letting framer-motion tween its geometry.
import { motion } from "framer-motion";
import { ReactNode, useEffect, useRef, useState } from "react";
import { PauseIcon, PlayIcon, ResetIcon, StepIcon } from "../components/Icons";

export const PALETTE = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)", "var(--c7)", "var(--c8)"];
export const SPRING = { type: "spring" as const, stiffness: 140, damping: 20, mass: 0.8 };

export function useWidth<T extends HTMLElement>(): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(Math.max(260, el.clientWidth)));
    ro.observe(el);
    setW(Math.max(260, el.clientWidth));
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

/** Calls `fn` every `ms` while `running`. */
export function useInterval(fn: () => void, ms: number, running = true) {
  const saved = useRef(fn);
  saved.current = fn;
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => saved.current(), ms);
    return () => window.clearInterval(id);
  }, [ms, running]);
}

/** Pause when the element is off-screen so pages with many animations stay light. */
export function useInView<T extends Element>(ref: React.RefObject<T>): boolean {
  const [v, setV] = useState(true);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setV(e.isIntersecting), { threshold: 0.05 });
    io.observe(el);
    return () => io.disconnect();
  }, [ref]);
  return v;
}

export function PlayControls({ playing, setPlaying, onStep, onReset, children }: {
  playing: boolean; setPlaying: (b: boolean) => void; onStep?: () => void; onReset?: () => void; children?: ReactNode;
}) {
  return (
    <div className="viz-controls" data-tour="controls" style={{ alignItems: "center" }}>
      <button className="icon-btn" onClick={() => setPlaying(!playing)} aria-label={playing ? "Pause" : "Play"}>
        {playing ? <PauseIcon size={16} /> : <PlayIcon size={16} />}
      </button>
      {onStep && <button className="icon-btn" onClick={onStep} aria-label="Step" title="One step"><StepIcon size={16} /></button>}
      {onReset && <button className="icon-btn" onClick={onReset} aria-label="Reset" title="Reset"><ResetIcon size={16} /></button>}
      {children}
    </div>
  );
}

export function Seg<T extends string | number>({ value, options, onChange }: {
  value: T; options: { value: T; label: string }[]; onChange: (v: T) => void;
}) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button key={String(o.value)} className={o.value === value ? "on" : ""} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Slider({ label, value, min, max, step, onChange, fmt }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; fmt?: (v: number) => string;
}) {
  return (
    <label className="field grow">
      <span>{label}: <b style={{ color: "var(--text)" }}>{fmt ? fmt(value) : value}</b></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return <div className="legend">{items.map((i) => <span key={i.label}><i style={{ background: i.color }} />{i.label}</span>)}</div>;
}

export function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
}

// ---------------------------------------------------------------- animated grouped bar chart
export type BarSeries = { key: string; label: string; color: string; values: (number | null)[]; errors?: (number | null)[]; colors?: string[] };

export function BarChart({ categories, series, height = 300, yMax, fmt = (v) => v.toFixed(2), yLabel, highlight }: {
  categories: string[]; series: BarSeries[]; height?: number; yMax?: number; fmt?: (v: number) => string; yLabel?: string;
  highlight?: number | null;
}) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const m = { l: 48, r: 12, t: 22, b: 46 };
  const iw = w - m.l - m.r, ih = height - m.t - m.b;
  const all = series.flatMap((s) => s.values.map((v, i) => (v ?? 0) + (s.errors?.[i] ?? 0)));
  const top = yMax ?? niceMax(Math.max(0, ...all) * 1.05);
  const y = (v: number) => ih - (Math.max(0, v) / top) * ih;
  const band = iw / Math.max(1, categories.length);
  const gw = band * 0.72;
  const bw = gw / Math.max(1, series.length);
  const ticks = [0, .25, .5, .75, 1].map((f) => f * top);
  return (
    <div ref={ref} style={{ width: "100%" }}>
      <svg width={w} height={height} role="img">
        <g transform={`translate(${m.l},${m.t})`}>
          {ticks.map((t) => (
            <g key={t} className="axis">
              <line className="gridline" x1={0} x2={iw} y1={y(t)} y2={y(t)} />
              <text x={-8} y={y(t) + 4} textAnchor="end">{fmt(t)}</text>
            </g>
          ))}
          {yLabel && <text x={-m.l + 12} y={-8} fontSize={11} fill="var(--text-3)">{yLabel}</text>}
          {categories.map((c, ci) => (
            <g key={c} transform={`translate(${ci * band + (band - gw) / 2},0)`}>
              {highlight === ci && <rect x={-(band - gw) / 2 + 2} y={-6} width={band - 4} height={ih + 6} rx={8} fill="var(--accent-soft)" />}
              {series.map((s, si) => {
                const v = s.values[ci];
                const e = s.errors?.[ci];
                const x = si * bw + bw * 0.08;
                const ww = bw * 0.84;
                return (
                  <g key={s.key}>
                    <motion.rect x={x} width={ww} rx={Math.min(6, ww / 3)} fill={s.colors?.[ci] ?? s.color}
                      initial={{ y: ih, height: 0 }} animate={{ y: v == null ? ih : y(v), height: v == null ? 0 : ih - y(v) }}
                      transition={SPRING} />
                    {v != null && e ? (
                      <motion.line x1={x + ww / 2} x2={x + ww / 2} stroke="var(--text-2)" strokeWidth={1.2}
                        initial={false} animate={{ y1: y(v + e), y2: y(Math.max(0, v - e)) }} transition={SPRING} />
                    ) : null}
                    {v != null && series.length <= 3 && ww > 26 && (
                      <motion.text x={x + ww / 2} textAnchor="middle" fontSize={11} fontWeight={700} fill="var(--text-2)"
                        initial={false} animate={{ y: y(v + (e ?? 0)) - 6 }} transition={SPRING}>{fmt(v)}</motion.text>
                    )}
                  </g>
                );
              })}
              <text x={gw / 2} y={ih + 18} textAnchor="middle" fontSize={11.5} fill="var(--text-2)" fontWeight={600}>
                {c.length > 18 && band < 120 ? c.slice(0, 16) + "…" : c}
              </text>
            </g>
          ))}
          <line x1={0} x2={iw} y1={ih} y2={ih} stroke="var(--border)" />
        </g>
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- animated line chart
export type LineSeries = { key: string; label: string; color: string; y: number[]; x?: number[]; dashed?: boolean; width?: number };

export function LineChart({ series, height = 260, yMin, yMax, xLabel, yLabel, markers, xMax, fmtY = (v) => v.toFixed(2), area = false, hline }: {
  series: LineSeries[]; height?: number; yMin?: number; yMax?: number; xLabel?: string; yLabel?: string;
  markers?: { x: number; color: string }[]; xMax?: number; fmtY?: (v: number) => string; area?: boolean;
  hline?: { y: number; label: string; color?: string };
}) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const m = { l: 46, r: 14, t: yLabel || hline ? 28 : 16, b: xLabel ? 38 : 24 };
  const iw = w - m.l - m.r, ih = height - m.t - m.b;
  const allY = series.flatMap((s) => s.y).filter((v) => Number.isFinite(v));
  const lo = yMin ?? Math.min(0, ...allY);
  const hi = yMax ?? niceMax(Math.max(...allY, hline?.y ?? -Infinity, lo + 1e-6));
  const n = xMax ?? Math.max(1, ...series.map((s) => (s.x ? Math.max(...s.x) : s.y.length - 1)));
  const sx = (x: number) => (x / n) * iw;
  const sy = (v: number) => ih - ((v - lo) / (hi - lo || 1)) * ih;
  const path = (s: LineSeries) => s.y.map((v, i) => `${i ? "L" : "M"}${sx(s.x ? s.x[i] : i).toFixed(1)},${sy(v).toFixed(1)}`).join("");
  const ticks = [0, .5, 1].map((f) => lo + f * (hi - lo));
  return (
    <div ref={ref} style={{ width: "100%" }}>
      <svg width={w} height={height}>
        <g transform={`translate(${m.l},${m.t})`}>
          {ticks.map((t) => (
            <g key={t} className="axis">
              <line className="gridline" x1={0} x2={iw} y1={sy(t)} y2={sy(t)} />
              <text x={-8} y={sy(t) + 4} textAnchor="end">{fmtY(t)}</text>
            </g>
          ))}
          {hline && (
            <g>
              <line x1={0} x2={iw} y1={sy(hline.y)} y2={sy(hline.y)} stroke={hline.color ?? "var(--bad)"} strokeDasharray="5 4" strokeWidth={1.5} />
              <text x={iw - 4} y={sy(hline.y) - 5} textAnchor="end" fontSize={11} fill={hline.color ?? "var(--bad)"} fontWeight={700}>{hline.label}</text>
            </g>
          )}
          {series.map((s) => (
            <g key={s.key}>
              {area && s.y.length > 1 && (
                <motion.path initial={false} animate={{ d: `${path(s)}L${sx(s.x ? s.x[s.x.length - 1] : s.y.length - 1)},${ih}L${sx(s.x ? s.x[0] : 0)},${ih}Z` }}
                  transition={{ duration: .5 }} fill={s.color} opacity={0.12} />
              )}
              {s.y.length > 0 && (
                <motion.path initial={false} animate={{ d: path(s) }} transition={{ duration: .55, ease: [.22, .9, .3, 1] }}
                  fill="none" stroke={s.color} strokeWidth={s.width ?? 2.2} strokeDasharray={s.dashed ? "6 5" : undefined} strokeLinejoin="round" />
              )}
            </g>
          ))}
          {markers?.map((mk, i) => <line key={i} x1={sx(mk.x)} x2={sx(mk.x)} y1={0} y2={ih} stroke={mk.color} strokeWidth={1} opacity={.6} />)}
          <line x1={0} x2={iw} y1={ih} y2={ih} stroke="var(--border)" />
          {xLabel && <text x={iw / 2} y={ih + 30} textAnchor="middle" fontSize={11} fill="var(--text-3)">{xLabel}</text>}
          {yLabel && <text x={-m.l + 10} y={-16} fontSize={11} fill="var(--text-3)">{yLabel}</text>}
        </g>
      </svg>
    </div>
  );
}

export function Loading({ what = "data" }: { what?: string }) {
  return <div className="empty">Loading {what}…</div>;
}
export function ErrorNote({ error }: { error: string }) {
  return <div className="empty">Could not load: {error}</div>;
}

// Seeded random numbers so simulations are reproducible.
export function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return ((s >>> 0) % 1_000_000) / 1_000_000; };
}
export function gauss(r: () => number) {
  const u = Math.max(1e-9, r()), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

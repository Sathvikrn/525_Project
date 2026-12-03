// Beginner · 1D CNN: a small kernel (filter) slides across the sensor signal; at every position it multiplies
// and adds, producing one value of the output feature map.
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { PlayControls, Seg, SPRING, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const N = 36;
const KERNELS: Record<string, { w: number[]; label: string; note: string }> = {
  smooth: { w: [.2, .2, .2, .2, .2], label: "Smoothing", note: "averages neighbours: removes jitter" },
  edge: { w: [-1, -.5, 0, .5, 1], label: "Change detector", note: "responds where the signal rises or falls" },
  peak: { w: [-.5, -.5, 2, -.5, -.5], label: "Spike finder", note: "lights up on sharp peaks" },
};

export default function CnnKernel({ tourTarget }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [kname, setK] = useState("edge");
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(true);
  const k = KERNELS[kname].w;
  const K = k.length;
  const x = useMemo(() => Array.from({ length: N }, (_, t) =>
    .6 * Math.sin(t / 3.2) + (t > 18 && t < 26 ? .9 : 0) + (t === 9 ? 1.1 : 0) + .12 * Math.sin(t * 2.7)), []);
  const y = useMemo(() => Array.from({ length: N - K + 1 }, (_, p) => k.reduce((s, wi, j) => s + wi * x[p + j], 0)), [k, x, K]);
  const steps = N - K + 1;
  useInterval(() => setPos((p) => (p + 1) % steps), 380, playing && inView && !tourTarget);

  const pad = 30, cell = (w - 2 * pad) / N;
  const sy = (v: number, mid: number, sc: number) => mid - v * sc;
  const topMid = 80, botMid = 270;
  const sum = k.reduce((s, wi, j) => s + wi * x[pos + j], 0);
  return (
    <div ref={ref}>
      <PlayControls playing={playing} setPlaying={setPlaying} onStep={() => setPos((p) => (p + 1) % steps)} onReset={() => setPos(0)}>
        <Seg value={kname} onChange={(v) => { setK(v); setPos(0); }} options={Object.entries(KERNELS).map(([v, o]) => ({ value: v, label: o.label }))} />
      </PlayControls>
      <svg width={w} height={350}>
        <text x={pad} y={18} fontSize={12} fontWeight={700} fill="var(--text-2)">input signal x (one sensor channel)</text>
        <g data-tour="signal">
          <line x1={pad} x2={w - pad} y1={topMid} y2={topMid} stroke="var(--border)" />
          {x.map((v, t) => {
            const inWin = t >= pos && t < pos + K;
            return (
              <g key={t}>
                <line x1={pad + (t + .5) * cell} x2={pad + (t + .5) * cell} y1={topMid} y2={sy(v, topMid, 34)} stroke={inWin ? "var(--accent)" : "var(--text-3)"} strokeWidth={2} />
                <circle cx={pad + (t + .5) * cell} cy={sy(v, topMid, 34)} r={inWin ? 4.5 : 3} fill={inWin ? "var(--accent)" : "var(--text-3)"} />
              </g>
            );
          })}
        </g>
        <motion.g data-tour="kernel" initial={false} animate={{ x: pos * cell }} transition={SPRING}>
          <rect x={pad} y={topMid - 52} width={K * cell} height={104} rx={8} fill="var(--accent)" fillOpacity={.08} stroke="var(--accent)" strokeWidth={2} />
          {k.map((wi, j) => (
            <g key={j}>
              <rect x={pad + j * cell + 2} y={topMid + 64} width={cell - 4} height={26} rx={5} fill={wi >= 0 ? "var(--c3)" : "var(--c2)"} fillOpacity={.2 + .6 * Math.min(1, Math.abs(wi))} />
              <text x={pad + (j + .5) * cell} y={topMid + 81} textAnchor="middle" fontSize={Math.min(11, cell / 2.6)} fontWeight={700} fill="var(--text)">{wi}</text>
            </g>
          ))}
          <text x={pad + K * cell / 2} y={topMid + 106} textAnchor="middle" fontSize={11} fill="var(--accent)" fontWeight={700}>kernel w</text>
          <line x1={pad + K * cell / 2} x2={pad + K * cell / 2} y1={topMid + 112} y2={botMid - 52} stroke="var(--accent)" strokeDasharray="4 4" />
        </motion.g>
        <text x={w / 2} y={botMid - 58} textAnchor="middle" fontSize={12} fill="var(--text-2)" data-tour="sum">
          Σ wⱼ · x[t+j] = <tspan fontWeight={800} fill="var(--accent)">{sum.toFixed(2)}</tspan>
        </text>
        <text x={pad} y={botMid - 30} fontSize={12} fontWeight={700} fill="var(--text-2)">output feature map y</text>
        <g data-tour="output">
          <line x1={pad} x2={w - pad} y1={botMid} y2={botMid} stroke="var(--border)" />
          {y.map((v, p) => {
            const cx = pad + (p + K / 2) * cell;
            const shown = p <= pos;
            return (
              <motion.g key={`${kname}-${p}`} initial={false} animate={{ opacity: shown ? 1 : 0.08 }}>
                <line x1={cx} x2={cx} y1={botMid} y2={sy(v, botMid, 22)} stroke={p === pos ? "var(--accent)" : "var(--c6)"} strokeWidth={2.4} />
                <circle cx={cx} cy={sy(v, botMid, 22)} r={p === pos ? 5 : 3.2} fill={p === pos ? "var(--accent)" : "var(--c6)"} />
              </motion.g>
            );
          })}
        </g>
      </svg>
      <div className="viz-note">{KERNELS[kname].label}: {KERNELS[kname].note}. A trained CNN learns dozens of kernels like these by itself.</div>
    </div>
  );
}

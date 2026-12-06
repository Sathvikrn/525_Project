// Intermediate · Gradient descent: w ← w − η·∂L/∂w on a bumpy 1-D loss curve. Too small a learning rate
// crawls, too large overshoots and bounces.
import { motion } from "framer-motion";
import { useState } from "react";
import { PlayControls, Slider, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const L = (w: number) => 0.12 * (w - 1) ** 2 + 0.6 * Math.sin(1.6 * w) + 1.2;
const dL = (w: number) => 0.24 * (w - 1) + 0.96 * Math.cos(1.6 * w);
const W0 = -4.2;

export default function GradientDescent({ tourTarget }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [lr, setLr] = useState(0.6);
  const [trail, setTrail] = useState<number[]>([W0]);
  const [playing, setPlaying] = useState(false);
  const cur = trail[trail.length - 1];
  const step = () => setTrail((t) => {
    const nw = Math.max(-6, Math.min(6, t[t.length - 1] - lr * dL(t[t.length - 1])));
    return t.length > 60 ? [...t.slice(1), nw] : [...t, nw];
  });
  useInterval(step, 450, playing && inView && !tourTarget);
  const H = 260, pad = 30;
  const sx = (v: number) => pad + ((v + 6) / 12) * (w - 2 * pad);
  const sy = (v: number) => H - pad - (v / 5) * (H - 2 * pad);
  const curve = Array.from({ length: 200 }, (_, i) => -6 + (12 * i) / 199);
  return (
    <div ref={ref}>
      <PlayControls playing={playing} setPlaying={setPlaying} onStep={step} onReset={() => { setTrail([W0]); setPlaying(false); }}>
        <div style={{ flex: 1, minWidth: 200 }} data-tour="lr"><Slider label="learning rate η" value={lr} min={0.05} max={3.5} step={0.05} onChange={setLr} /></div>
      </PlayControls>
      <svg width={w} height={H}>
        <g data-tour="curve">
          <path d={curve.map((v, i) => `${i ? "L" : "M"}${sx(v)},${sy(L(v))}`).join("")} fill="none" stroke="var(--text-3)" strokeWidth={2} />
          <text x={pad} y={16} fontSize={11} fill="var(--text-3)">loss L(w)</text>
          <text x={w - pad} y={H - 8} textAnchor="end" fontSize={11} fill="var(--text-3)">weight w →</text>
        </g>
        <g data-tour="trail">
          {trail.slice(0, -1).map((v, i) => (
            <line key={i} x1={sx(v)} y1={sy(L(v))} x2={sx(trail[i + 1])} y2={sy(L(trail[i + 1]))} stroke="var(--accent)" strokeOpacity={.25 + .6 * (i / trail.length)} strokeWidth={1.5} />
          ))}
        </g>
        <g data-tour="ball">
          <motion.line initial={false} animate={{ x1: sx(cur - 0.8), y1: sy(L(cur) - 0.8 * dL(cur)), x2: sx(cur + 0.8), y2: sy(L(cur) + 0.8 * dL(cur)) }} stroke="var(--c2)" strokeWidth={2} strokeDasharray="4 3" />
          <motion.circle r={9} fill="var(--accent)" initial={false} animate={{ cx: sx(cur), cy: sy(L(cur)) }} transition={{ type: "spring", stiffness: 120, damping: 14 }} />
        </g>
      </svg>
      <div className="viz-stats">
        <div className="viz-stat"><span className="v">{trail.length - 1}</span><span className="l">steps</span></div>
        <div className="viz-stat"><span className="v">{L(cur).toFixed(3)}</span><span className="l">current loss</span></div>
        <div className="viz-stat"><span className="v">{dL(cur).toFixed(2)}</span><span className="l">slope ∂L/∂w (orange)</span></div>
      </div>
    </div>
  );
}

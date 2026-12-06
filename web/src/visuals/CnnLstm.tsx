// Beginner · CNN-LSTM: convolutions turn each moment of the signal into a feature vector; an LSTM reads the
// features one time step at a time, carrying a memory (cell state) forward, and its final state is classified.
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { PALETTE, PlayControls, SPRING, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const T = 8;           // LSTM steps shown
const F = 5;           // features per step

export default function CnnLstm({ tourTarget }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(true);
  useInterval(() => setT((v) => (v + 1) % (T + 3)), 700, playing && inView && !tourTarget);
  const step = Math.min(t, T);

  const sig = useMemo(() => Array.from({ length: 80 }, (_, i) => Math.sin(i / 4) * .7 + Math.sin(i / 1.6) * .25 + (i > 40 && i < 56 ? .5 : 0)), []);
  const feats = useMemo(() => Array.from({ length: T }, (_, s) => Array.from({ length: F }, (_, f) => .5 + .5 * Math.sin(s * 1.3 + f * 2.1 + (s > 4 ? 1.5 : 0)))), []);
  const memory = useMemo(() => {
    let c = 0;
    return feats.map((fv, s) => { c = .75 * c + .35 * (fv[0] - .4) + (s === 5 ? .5 : 0); return c; });
  }, [feats]);

  const H = 330, pad = 16;
  const sigY = 46, convY = 120, cellY = 210, cellH = 50;
  const colW = (w - 2 * pad - 110) / T;
  const cx = (s: number) => pad + (s + .5) * colW;
  const probs = [.08, .06, .1, .04, .05, .52, .15].map((p, i) => (step >= T ? p : 1 / 7 + (p - 1 / 7) * (step / T)) + (i === 0 ? 0 : 0));
  const outX = w - pad - 96;
  return (
    <div ref={ref}>
      <PlayControls playing={playing} setPlaying={setPlaying} onStep={() => setT((v) => (v + 1) % (T + 3))} onReset={() => setT(0)}>
        <span className="viz-note">time step {step} / {T}</span>
      </PlayControls>
      <svg width={w} height={H}>
        <g data-tour="input">
          <text x={pad} y={14} fontSize={12} fontWeight={700} fill="var(--text-2)">sensor signal</text>
          <path d={sig.map((v, i) => `${i ? "L" : "M"}${pad + (i / 79) * T * colW},${sigY - v * 18}`).join("")} fill="none" stroke="var(--c6)" strokeWidth={1.8} />
          <motion.rect y={sigY - 26} height={52} width={colW} rx={6} fill="var(--accent)" fillOpacity={.1} stroke="var(--accent)" initial={false}
            animate={{ x: pad + Math.min(step, T - 1) * colW }} transition={SPRING} />
        </g>
        <g data-tour="conv">
          <text x={pad} y={convY - 26} fontSize={12} fontWeight={700} fill="var(--text-2)">CNN features (one column per time step)</text>
          {feats.map((fv, s) => fv.map((v, f) => (
            <motion.rect key={`${s}-${f}`} x={cx(s) - 9} y={convY - 18 + f * 11} width={18} height={9} rx={2} fill={PALETTE[f]}
              initial={false} animate={{ fillOpacity: s < step || (s === step && t < T) ? .2 + .8 * v : .06 }} transition={{ duration: .4 }} />
          )))}
        </g>
        <g data-tour="memory">
          <line x1={pad} x2={cx(T - 1) + 30} y1={cellY - 14} y2={cellY - 14} stroke="var(--c4)" strokeWidth={3} strokeOpacity={.35} />
          <text x={pad} y={cellY - 22} fontSize={11} fontWeight={700} fill="var(--c4)">cell state (memory) →</text>
          {memory.map((m, s) => s < step && (
            <motion.circle key={s} cx={cx(s) + colW / 2} cy={cellY - 14} initial={{ r: 0 }} animate={{ r: 4 + Math.abs(m) * 6 }} fill="var(--c4)" fillOpacity={.85} />
          ))}
        </g>
        <g data-tour="cells">
          {Array.from({ length: T }, (_, s) => {
            const active = s === step && t < T;
            return (
              <g key={s}>
                <line x1={cx(s)} x2={cx(s)} y1={convY + 40} y2={cellY} stroke="var(--border)" />
                <motion.rect x={cx(s) - colW * .36} y={cellY} width={colW * .72} height={cellH} rx={10} initial={false}
                  animate={{ fill: active ? "var(--accent)" : s < step ? "var(--accent-soft)" : "var(--bg-sunk)" }} stroke="var(--accent)" strokeOpacity={.5} />
                <text x={cx(s)} y={cellY + 30} textAnchor="middle" fontSize={11} fontWeight={800} fill={active ? "#fff" : "var(--text-2)"}>LSTM</text>
                {s < T - 1 && <line x1={cx(s) + colW * .36} x2={cx(s + 1) - colW * .36} y1={cellY + cellH / 2} y2={cellY + cellH / 2} stroke="var(--accent)" strokeOpacity={.5} markerEnd="url(#arr)" />}
                <text x={cx(s)} y={cellY + cellH + 16} textAnchor="middle" fontSize={10} fill="var(--text-3)">t={s + 1}</text>
              </g>
            );
          })}
          <defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="var(--accent)" /></marker></defs>
        </g>
        <g data-tour="output">
          <text x={outX} y={cellY - 64} fontSize={12} fontWeight={700} fill="var(--text-2)">prediction</text>
          {["Walk", "Jog", "Stairs", "Sit", "Stand", "Kick", "Dribble"].map((a, i) => (
            <g key={a}>
              <text x={outX} y={cellY - 44 + i * 17} fontSize={10} fill="var(--text-3)">{a}</text>
              <motion.rect x={outX + 44} y={cellY - 53 + i * 17} height={11} rx={3} fill={i === 5 ? "var(--accent)" : "var(--text-3)"}
                fillOpacity={i === 5 ? 1 : .4} initial={false} animate={{ width: probs[i] * 90 }} transition={SPRING} />
            </g>
          ))}
          <text x={outX} y={cellY + 82} fontSize={10.5} fill="var(--text-3)">{step >= T ? "final memory → classified" : "waiting for the whole window…"}</text>
        </g>
      </svg>
    </div>
  );
}

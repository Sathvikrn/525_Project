// Beginner · Machine learning overview: a sensor window flows through a small network and becomes activity
// probabilities. Press "Train" and watch the loss fall while the predictions sharpen on the correct activity.
import { motion } from "framer-motion";
import { useMemo, useRef, useState } from "react";
import { PALETTE, PlayControls, SPRING, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const ACTS = ["Walking", "Jogging", "Stairs", "Sitting", "Standing", "Kicking", "Dribbling"];
const EXAMPLES = [
  { act: 0, freq: 2, amp: .55 }, { act: 1, freq: 3.4, amp: .95 }, { act: 3, freq: .3, amp: .08 }, { act: 6, freq: 2.6, amp: .7 },
];
const LAYERS = [6, 5, 5, 7];
const MAX_EPOCH = 30;

function signal(ex: typeof EXAMPLES[number], ch: number, t: number, phase: number) {
  const x = t / 60;
  return ex.amp * Math.sin(2 * Math.PI * ex.freq * x + phase + ch * 1.3) * (0.8 + .2 * Math.sin(5 * x + ch))
    + (ex.act === 6 ? .25 * Math.sin(17 * x + ch) * ex.amp : 0);
}

export default function MlPipeline({ tourTarget }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [phase, setPhase] = useState(0);
  const [exIdx, setExIdx] = useState(0);
  const [epoch, setEpoch] = useState(0);
  const [training, setTraining] = useState(false);
  const tick = useRef(0);

  useInterval(() => {
    setPhase((p) => p + 0.25);
    tick.current++;
    if (tick.current % 40 === 0) setExIdx((i) => (i + 1) % EXAMPLES.length);
    if (training && tick.current % 4 === 0) setEpoch((e) => { if (e >= MAX_EPOCH) { setTraining(false); return e; } return e + 1; });
  }, 60, inView && !tourTarget);

  const ex = EXAMPLES[exIdx];
  const skill = epoch / MAX_EPOCH;
  const probs = useMemo(() => {
    const logits = ACTS.map((_, i) => (i === ex.act ? 4.2 * skill : 0) + Math.sin(i * 2.3 + exIdx) * (1 - skill) * .9);
    const e = logits.map(Math.exp);
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }, [ex, skill, exIdx]);
  const loss = useMemo(() => Array.from({ length: epoch + 1 }, (_, e) => 1.95 * Math.exp(-e / 8) + .12 + .04 * Math.sin(e * 1.7)), [epoch]);

  const H = 300;
  const colIn = w * 0.2, colNet0 = w * 0.3, colNet1 = w * 0.66, colOut = w * 0.72;
  const netX = (l: number) => colNet0 + (l / (LAYERS.length - 1)) * (colNet1 - colNet0);
  const netY = (l: number, i: number) => 40 + ((i + .5) / LAYERS[l]) * (H - 80);
  const weights = useMemo(() => {
    const out: { x1: number; y1: number; x2: number; y2: number; wgt: number; k: string }[] = [];
    for (let l = 0; l < LAYERS.length - 1; l++)
      for (let i = 0; i < LAYERS[l]; i++)
        for (let j = 0; j < LAYERS[l + 1]; j++) {
          const base = Math.sin(l * 31 + i * 7 + j * 13);
          out.push({ x1: netX(l), y1: netY(l, i), x2: netX(l + 1), y2: netY(l + 1, j), wgt: base, k: `${l}-${i}-${j}` });
        }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [w]);
  const pred = probs.indexOf(Math.max(...probs));

  return (
    <div ref={ref}>
      <PlayControls playing={training} setPlaying={(b) => { if (b && epoch >= MAX_EPOCH) setEpoch(0); setTraining(b); }}
        onReset={() => { setEpoch(0); setTraining(false); }}>
        <span className="viz-note">{training ? "Training…" : epoch === 0 ? "Press play to train the model" : epoch >= MAX_EPOCH ? "Trained!" : "Paused"}</span>
        <span style={{ flex: 1 }} />
        <span className="badge">epoch {epoch} / {MAX_EPOCH}</span>
      </PlayControls>
      <svg width={w} height={H}>
        {/* input window */}
        <g data-tour="input">
          <rect x={4} y={30} width={colIn - 8} height={H - 60} rx={12} fill="var(--bg-sunk)" stroke="var(--border)" />
          <text x={colIn / 2} y={22} textAnchor="middle" fontSize={12} fontWeight={700} fill="var(--text-2)">5-s sensor window</text>
          {[0, 1, 2].map((ch) => {
            const cy = 70 + ch * ((H - 120) / 2.6);
            const d = Array.from({ length: 61 }, (_, t) => `${t ? "L" : "M"}${(12 + (t / 60) * (colIn - 24)).toFixed(1)},${(cy - signal(ex, ch, t, phase) * 26).toFixed(1)}`).join("");
            return <path key={ch} d={d} fill="none" stroke={PALETTE[ch]} strokeWidth={1.8} />;
          })}
          <text x={colIn / 2} y={H - 12} textAnchor="middle" fontSize={11} fill="var(--text-3)">true activity: {ACTS[ex.act]}</text>
        </g>
        {/* network */}
        <g data-tour="network">
          {weights.map((e) => {
            const settle = Math.tanh(e.wgt * (0.4 + 2.6 * skill));
            return <line key={e.k} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} stroke={settle > 0 ? "var(--c1)" : "var(--c2)"}
              strokeOpacity={0.08 + 0.45 * Math.abs(settle)} strokeWidth={0.6 + 1.4 * Math.abs(settle)} />;
          })}
          {LAYERS.map((n, l) => Array.from({ length: n }, (_, i) => {
            const act = .5 + .5 * Math.sin(phase * (1 + l * .3) + i * 1.7);
            return <circle key={`${l}-${i}`} cx={netX(l)} cy={netY(l, i)} r={8} fill="var(--bg-elev)" stroke="var(--accent)"
              strokeWidth={1.5} fillOpacity={1} style={{ filter: `drop-shadow(0 0 ${act * 5}px var(--accent))` }} />;
          }))}
          {/* pulses travelling through the layers */}
          {[0, 1, 2].map((k) => {
            const p = ((phase * 0.12 + k / 3) % 1);
            const l = Math.min(LAYERS.length - 2, Math.floor(p * (LAYERS.length - 1)));
            const f = p * (LAYERS.length - 1) - l;
            const i = (k * 2 + l) % LAYERS[l], j = (k + l * 3) % LAYERS[l + 1];
            return <circle key={k} r={4} fill="var(--accent-2)" cx={netX(l) + f * (netX(l + 1) - netX(l))} cy={netY(l, i) + f * (netY(l + 1, j) - netY(l, i))} />;
          })}
          <text x={(colNet0 + colNet1) / 2} y={22} textAnchor="middle" fontSize={12} fontWeight={700} fill="var(--text-2)">neural network (weights)</text>
        </g>
        {/* output probabilities */}
        <g data-tour="output">
          <text x={colOut + (w - colOut) / 2} y={22} textAnchor="middle" fontSize={12} fontWeight={700} fill="var(--text-2)">prediction</text>
          {ACTS.map((a, i) => {
            const y = netY(3, i);
            const bw = (w - colOut - 80) * probs[i];
            return (
              <g key={a}>
                <text x={colOut} y={y + 4} fontSize={11} fill={i === ex.act ? "var(--text)" : "var(--text-3)"} fontWeight={i === ex.act ? 700 : 500}>{a}</text>
                <motion.rect x={colOut + 64} y={y - 7} height={14} rx={4} fill={i === pred ? "var(--accent)" : "var(--text-3)"}
                  fillOpacity={i === pred ? 1 : .35} initial={false} animate={{ width: Math.max(2, bw) }} transition={SPRING} />
              </g>
            );
          })}
        </g>
      </svg>
      <div data-tour="loss" style={{ display: "flex", alignItems: "center", gap: 16, flexWrap: "wrap" }}>
        <div className="viz-stat"><span className="v">{loss[loss.length - 1].toFixed(2)}</span><span className="l">loss (error)</span></div>
        <svg width={Math.min(320, w - 140)} height={60} style={{ flex: "none" }}>
          <path d={loss.map((v, i) => `${i ? "L" : "M"}${(i / MAX_EPOCH) * (Math.min(320, w - 140) - 4) + 2},${56 - (v / 2.1) * 52}`).join("")}
            fill="none" stroke="var(--bad)" strokeWidth={2} />
        </svg>
        <span className="viz-note">Training nudges every weight to make this number smaller.</span>
      </div>
    </div>
  );
}

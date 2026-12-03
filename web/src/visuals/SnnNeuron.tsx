// Beginner · SNN: the same input spike train drives a biological neuron and an artificial leaky
// integrate-and-fire (LIF) neuron. Both build up charge, leak it away, and fire when a threshold is crossed:
// their membrane potentials look alike.
import { AnimatePresence, motion } from "framer-motion";
import { useRef, useState } from "react";
import { PlayControls, Slider, rng, useInView, useInterval, useWidth } from "./kit";
import { VisualProps } from "./types";

const HIST = 140;
const N_IN = 4;

type Sim = {
  t: number; uLif: number; vBio: number; apPhase: number; refr: number;
  lif: number[]; bio: number[]; inSpk: number[][]; outLif: number[]; outBio: number[];
  flying: { id: number; ch: number; born: number }[]; axon: { id: number; born: number; kind: "bio" | "lif" }[];
};
const init = (): Sim => ({ t: 0, uLif: 0, vBio: 0, apPhase: -1, refr: 0, lif: [], bio: [], inSpk: [], outLif: [], outBio: [], flying: [], axon: [] });
const AP_SHAPE = [1.0, 1.75, 1.2, .3, -.35, -.25, -.12]; // stylised action potential (normalised units)

export default function SnnNeuron({ tourTarget }: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const [playing, setPlaying] = useState(true);
  const [rate, setRate] = useState(0.22);
  const [, force] = useState(0);
  const sim = useRef<Sim>(init());
  const r = useRef(rng(11));
  const nextId = useRef(0);
  const beta = 0.9, wIn = 0.32, DELAY = 6;

  const step = () => {
    const s = sim.current;
    s.t++;
    const spikes = Array.from({ length: N_IN }, () => (r.current() < rate ? 1 : 0));
    spikes.forEach((v, ch) => v && s.flying.push({ id: nextId.current++, ch, born: s.t }));
    // spikes reach the soma after DELAY steps (travel time along the dendrite)
    const arriving = s.flying.filter((f) => s.t - f.born === DELAY).length;
    s.flying = s.flying.filter((f) => s.t - f.born <= DELAY);
    // LIF: U[t] = beta U[t-1] + w * input ; spike & subtract threshold
    s.uLif = beta * s.uLif + wIn * arriving;
    let fired = 0;
    if (s.uLif > 1) { fired = 1; s.uLif -= 1; s.axon.push({ id: nextId.current++, born: s.t, kind: "lif" }); }
    // biological: smooth leaky charging + stereotyped action potential and refractory dip
    let firedBio = 0;
    if (s.apPhase >= 0) {
      s.vBio = AP_SHAPE[s.apPhase]; s.apPhase++;
      if (s.apPhase >= AP_SHAPE.length) { s.apPhase = -1; s.vBio = -.1; }
    } else {
      s.vBio = s.vBio + (-(s.vBio) * (1 - beta)) + wIn * arriving * 0.95;
      if (s.vBio > 1) { s.apPhase = 0; firedBio = 1; s.axon.push({ id: nextId.current++, born: s.t, kind: "bio" }); }
    }
    s.axon = s.axon.filter((a) => s.t - a.born < 10);
    s.lif.push(Math.min(1.3, s.uLif + fired * 0.6)); s.bio.push(s.vBio);
    s.inSpk.push(spikes); s.outLif.push(fired); s.outBio.push(firedBio);
    for (const k of ["lif", "bio", "inSpk", "outLif", "outBio"] as const) if (s[k].length > HIST) (s[k] as unknown[]).shift();
    force((n) => n + 1);
  };
  useInterval(step, 70, playing && inView && !tourTarget);

  const s = sim.current;
  const half = w / 2;
  const H1 = 190;
  // geometry: biological neuron (left) and LIF unit (right)
  const bioSoma = { x: half * 0.55, y: 95 }, lifSoma = { x: half + half * 0.5, y: 95 };
  const dendStart = (cx: number, ch: number) => ({ x: cx - half * 0.42, y: 30 + ch * 45 });
  const lerp = (a: { x: number; y: number }, b: { x: number; y: number }, f: number) => ({ x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f });

  const plotW = w - 20, plotH = 150, top = H1 + 30;
  const px = (i: number) => 10 + (i / (HIST - 1)) * plotW;
  const py = (v: number) => top + plotH - ((v + .5) / 2.4) * plotH;
  const path = (arr: number[]) => arr.map((v, i) => `${i ? "L" : "M"}${px(i + HIST - arr.length).toFixed(1)},${py(v).toFixed(1)}`).join("");

  return (
    <div ref={ref}>
      <PlayControls playing={playing} setPlaying={setPlaying} onReset={() => { sim.current = init(); force((n) => n + 1); }}>
        <div style={{ minWidth: 200, flex: 1 }}><Slider label="Input spike rate" value={rate} min={0.02} max={0.5} step={0.01} onChange={setRate} fmt={(v) => `${Math.round(v * 100)}%`} /></div>
      </PlayControls>
      <svg width={w} height={top + plotH + 30}>
        {/* ---------------- biological neuron */}
        <g data-tour="bio">
          <text x={10} y={14} fontSize={12} fontWeight={700} fill="var(--text-2)">Biological neuron</text>
          {Array.from({ length: N_IN }, (_, ch) => {
            const a = dendStart(bioSoma.x, ch);
            const mid = { x: (a.x + bioSoma.x) / 2, y: a.y + (bioSoma.y - a.y) * .25 };
            return <path key={ch} d={`M${a.x},${a.y} Q${mid.x},${mid.y} ${bioSoma.x},${bioSoma.y}`} stroke="var(--c5)" strokeOpacity={.5} strokeWidth={3} fill="none" />;
          })}
          <path d={`M${bioSoma.x},${bioSoma.y} C${bioSoma.x + 60},${bioSoma.y + 10} ${half - 60},${bioSoma.y - 10} ${half - 18},${bioSoma.y}`} stroke="var(--c5)" strokeOpacity={.5} strokeWidth={4} fill="none" />
          {[0.35, 0.6, 0.85].map((f) => <ellipse key={f} cx={bioSoma.x + (half - 18 - bioSoma.x) * f} cy={bioSoma.y} rx={9} ry={5} fill="var(--c5)" fillOpacity={.25} />)}
          <motion.circle cx={bioSoma.x} cy={bioSoma.y} r={24} fill="var(--c5)" initial={false}
            animate={{ fillOpacity: .18 + Math.max(0, Math.min(1, s.vBio)) * .55, r: s.apPhase >= 0 && s.apPhase < 3 ? 29 : 24 }} transition={{ duration: .1 }} />
          <circle cx={bioSoma.x} cy={bioSoma.y} r={24} fill="none" stroke="var(--c5)" strokeWidth={2} />
          <text x={bioSoma.x} y={bioSoma.y + 44} textAnchor="middle" fontSize={10} fill="var(--text-3)">soma (cell body)</text>
        </g>
        {/* ---------------- LIF neuron */}
        <g data-tour="lif">
          <text x={half + 10} y={14} fontSize={12} fontWeight={700} fill="var(--text-2)">Artificial LIF neuron</text>
          {Array.from({ length: N_IN }, (_, ch) => {
            const a = dendStart(lifSoma.x, ch);
            return <line key={ch} x1={a.x} y1={a.y} x2={lifSoma.x} y2={lifSoma.y} stroke="var(--c1)" strokeOpacity={.45} strokeWidth={2} />;
          })}
          <line x1={lifSoma.x} y1={lifSoma.y} x2={w - 14} y2={lifSoma.y} stroke="var(--c1)" strokeOpacity={.45} strokeWidth={2} />
          <motion.circle cx={lifSoma.x} cy={lifSoma.y} r={22} fill="var(--c1)" initial={false}
            animate={{ fillOpacity: .15 + Math.max(0, Math.min(1, s.uLif)) * .6 }} transition={{ duration: .1 }} />
          <circle cx={lifSoma.x} cy={lifSoma.y} r={22} fill="none" stroke="var(--c1)" strokeWidth={2} />
          <text x={lifSoma.x} y={lifSoma.y + 4} textAnchor="middle" fontSize={11} fontWeight={800} fill="var(--text)">U</text>
          <text x={lifSoma.x} y={lifSoma.y + 42} textAnchor="middle" fontSize={10} fill="var(--text-3)">membrane U[t]</text>
        </g>
        {/* ---------------- spikes in flight (same spikes to both neurons) */}
        <g data-tour="spikes">
          {s.flying.map((f) => {
            const fr = (s.t - f.born) / DELAY;
            const pb = lerp(dendStart(bioSoma.x, f.ch), bioSoma, fr);
            const pl = lerp(dendStart(lifSoma.x, f.ch), lifSoma, fr);
            return (
              <g key={f.id}>
                <circle cx={pb.x} cy={pb.y} r={4} fill="var(--c4)" />
                <circle cx={pl.x} cy={pl.y} r={4} fill="var(--c4)" />
              </g>
            );
          })}
          {Array.from({ length: N_IN }, (_, ch) => {
            const a = dendStart(lifSoma.x, ch);
            return <text key={ch} x={a.x - 6} y={a.y + 4} textAnchor="end" fontSize={10} fill="var(--text-3)">in {ch + 1}</text>;
          })}
        </g>
        <AnimatePresence>
          {s.axon.map((a) => {
            const fr = (s.t - a.born) / 9;
            const p = a.kind === "bio" ? lerp(bioSoma, { x: half - 18, y: bioSoma.y }, fr) : lerp(lifSoma, { x: w - 14, y: lifSoma.y }, fr);
            return <motion.circle key={a.id} cx={p.x} cy={p.y} r={6} fill={a.kind === "bio" ? "var(--c5)" : "var(--c1)"} exit={{ opacity: 0 }}
              style={{ filter: `drop-shadow(0 0 6px ${a.kind === "bio" ? "var(--c5)" : "var(--c1)"})` }} />;
          })}
        </AnimatePresence>
        {/* ---------------- potentials */}
        <g data-tour="potential">
          <text x={10} y={top - 10} fontSize={12} fontWeight={700} fill="var(--text-2)">Membrane potential over time</text>
          <rect x={10} y={top} width={plotW} height={plotH} rx={8} fill="var(--bg-sunk)" />
          {s.inSpk.map((sp, i) => sp.some(Boolean) ? <line key={i} x1={px(i + HIST - s.inSpk.length)} x2={px(i + HIST - s.inSpk.length)} y1={top + plotH - 8} y2={top + plotH} stroke="var(--c4)" strokeWidth={2} /> : null)}
          <path d={path(s.bio)} fill="none" stroke="var(--c5)" strokeWidth={2.2} />
          <path d={path(s.lif)} fill="none" stroke="var(--c1)" strokeWidth={2.2} />
        </g>
        <g data-tour="threshold">
          <line x1={10} x2={10 + plotW} y1={py(1)} y2={py(1)} stroke="var(--bad)" strokeDasharray="6 5" strokeWidth={1.5} />
          <text x={plotW + 4} y={py(1) - 5} textAnchor="end" fontSize={11} fontWeight={700} fill="var(--bad)">firing threshold</text>
        </g>
        <g transform={`translate(14, ${top + plotH + 18})`}>
          <rect width={12} height={4} y={-4} fill="var(--c5)" /><text x={18} fontSize={11} fill="var(--text-2)">biological (action potential)</text>
          <rect x={200} width={12} height={4} y={-4} fill="var(--c1)" /><text x={218} fontSize={11} fill="var(--text-2)">LIF neuron U[t]</text>
          <rect x={340} width={4} height={10} y={-9} fill="var(--c4)" /><text x={350} fontSize={11} fill="var(--text-2)">input spikes</text>
        </g>
      </svg>
    </div>
  );
}

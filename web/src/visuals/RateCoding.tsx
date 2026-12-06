// Intermediate · Rate coding (the SNN plug-in's encoder): each normalised sample becomes a firing
// probability, then a Bernoulli coin flip decides whether a spike happens. Signed coding uses a "+" and a "−"
// neuron per channel so a zeroed (missing) sensor means silence.
import { useMemo, useState } from "react";
import { LineChart, Seg, Slider, rng, useWidth } from "./kit";
import { VisualProps } from "./types";

const T = 100;

export default function RateCoding(_: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [clip, setClip] = useState(3);
  const [signed, setSigned] = useState(true);
  const [seed, setSeed] = useState(1);
  const [missing, setMissing] = useState(false);
  const x = useMemo(() => Array.from({ length: T }, (_, t) => missing ? 0 : 1.8 * Math.sin(t / 6) + .9 * Math.sin(t / 2.1) + (t > 60 && t < 72 ? 1.5 : 0)), [missing]);
  const enc = useMemo(() => {
    const r = rng(seed * 7 + 1);
    if (signed) {
      const pp = x.map((v) => Math.min(Math.max(v, 0), clip) / clip);
      const pn = x.map((v) => Math.min(Math.max(-v, 0), clip) / clip);
      return { probs: [pp, pn], spikes: [pp.map((p) => (r() < p ? 1 : 0)), pn.map((p) => (r() < p ? 1 : 0))], labels: ["“+” neuron", "“−” neuron"] };
    }
    const p = x.map((v) => (Math.min(Math.max(v, -clip), clip) + clip) / (2 * clip));
    return { probs: [p], spikes: [p.map((q) => (r() < q ? 1 : 0))], labels: ["neuron"] };
  }, [x, clip, signed, seed]);
  const colors = ["var(--c3)", "var(--c2)"];
  return (
    <div ref={ref}>
      <div className="viz-controls" data-tour="controls">
        <Seg value={signed ? "s" : "u"} onChange={(v) => setSigned(v === "s")} options={[{ value: "s", label: "Signed (+/−) · our default" }, { value: "u", label: "Unsigned" }]} />
        <div style={{ minWidth: 180, flex: 1 }}><Slider label="clip c" value={clip} min={0.5} max={5} step={0.1} onChange={setClip} /></div>
        <button className="btn sm" onClick={() => setSeed((s) => s + 1)}>Re-draw spikes</button>
        <button className={`btn sm ${missing ? "primary" : ""}`} onClick={() => setMissing((m) => !m)}>{missing ? "Sensor missing (zeroed)" : "Simulate missing sensor"}</button>
      </div>
      <div data-tour="signal">
        <LineChart height={150} yLabel="normalised x" series={[{ key: "x", label: "x", color: "var(--c6)", y: x }]}
          yMin={-4} yMax={4} fmtY={(v) => v.toFixed(0)} hline={{ y: clip, label: `+c`, color: "var(--text-3)" }} />
      </div>
      <div data-tour="probability">
        <LineChart height={130} yMin={0} yMax={1} yLabel="firing probability p" series={enc.probs.map((p, i) => ({ key: `p${i}`, label: enc.labels[i], color: colors[i], y: p }))} />
      </div>
      <div data-tour="spikes">
        {enc.spikes.map((s, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 6 }}>
            <span style={{ width: 92, fontSize: 11, fontWeight: 700, color: colors[i], flex: "none" }}>{enc.labels[i]}</span>
            <svg width={w - 100} height={24}>
              <rect width={w - 100} height={24} rx={5} fill="var(--bg-sunk)" />
              {s.map((v, t) => v ? <rect key={t} x={(t / T) * (w - 104) + 2} y={3} width={Math.max(2, (w - 104) / T - 1)} height={18} rx={1} fill={colors[i]} /> : null)}
            </svg>
          </div>
        ))}
      </div>
      <p className="viz-note" style={{ marginTop: 10 }}>
        {signed ? (missing ? "Missing sensor → p = 0 on both neurons → complete silence. The network can tell “no data” apart from “average data”." : "Large positive values fire the “+” neuron often; large negative values fire the “−” neuron.")
          : (missing ? "Unsigned coding maps 0 to p = 0.5: a missing sensor looks like a busy, average signal." : "Every value maps into [0, 1]; zero sits at p = 0.5.")}
      </p>
    </div>
  );
}

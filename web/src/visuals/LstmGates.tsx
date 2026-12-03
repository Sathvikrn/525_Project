// Intermediate · LSTM gates: c_t = f·c_{t−1} + i·ĉ_t and h_t = o·tanh(c_t). An "event" arrives at t = 3; the
// forget gate decides how long it is remembered.
import { useMemo, useState } from "react";
import { LineChart, Slider } from "./kit";
import { VisualProps } from "./types";

const T = 30;

export default function LstmGates(_: VisualProps) {
  const [f, setF] = useState(0.9);
  const [ig, setI] = useState(0.8);
  const [o, setO] = useState(1);
  const sim = useMemo(() => {
    const x = Array.from({ length: T }, (_, t) => (t === 3 ? 1 : t === 18 ? -.6 : 0));
    let c = 0;
    const cs: number[] = [], hs: number[] = [];
    for (let t = 0; t < T; t++) { c = f * c + ig * Math.tanh(1.6 * x[t]); cs.push(c); hs.push(o * Math.tanh(c)); }
    return { x, cs, hs };
  }, [f, ig, o]);
  const half = Math.log(0.5) / Math.log(Math.max(1e-6, f));
  return (
    <div>
      <div className="viz-controls" data-tour="gates">
        <Slider label="forget gate f" value={f} min={0} max={1} step={0.01} onChange={setF} />
        <Slider label="input gate i" value={ig} min={0} max={1} step={0.01} onChange={setI} />
        <Slider label="output gate o" value={o} min={0} max={1} step={0.01} onChange={setO} />
      </div>
      <div data-tour="chart">
        <LineChart height={240} yMin={-1} yMax={1.2} xLabel="time step t" series={[
          { key: "x", label: "input event x_t", color: "var(--c4)", y: sim.x, dashed: true },
          { key: "c", label: "cell state c_t", color: "var(--c1)", y: sim.cs, width: 2.8 },
          { key: "h", label: "hidden state h_t", color: "var(--c3)", y: sim.hs },
        ]} />
      </div>
      <div className="legend" style={{ marginBottom: 10 }}>
        <span><i style={{ background: "var(--c4)" }} />input event</span><span><i style={{ background: "var(--c1)" }} />cell state (memory)</span><span><i style={{ background: "var(--c3)" }} />hidden state (output)</span>
      </div>
      <div className="viz-stats" data-tour="halflife">
        <div className="viz-stat"><span className="v">{f >= 0.999 ? "∞" : f <= 0 ? "0" : half.toFixed(1)}</span><span className="l">steps until memory halves</span></div>
      </div>
      <p className="viz-note">In a real LSTM f, i and o are not sliders: they are computed at every step by small learned layers σ(W·[h, x] + b).</p>
    </div>
  );
}

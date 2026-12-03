// Intermediate · LIF neuron playground: change β (leak), θ (threshold), w (input weight) and the input spike
// rate, and watch U[t] = β·U[t−1] + w·S_in[t] − S_out[t−1]·θ respond. Same update rule as the SNN plug-in.
import { useMemo, useState } from "react";
import { LineChart, Seg, Slider, rng, useWidth } from "./kit";
import { VisualProps } from "./types";

const T = 100;

export default function LifSim(_: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [beta, setBeta] = useState(0.95);
  const [thr, setThr] = useState(1.0);
  const [wIn, setW] = useState(0.35);
  const [rate, setRate] = useState(0.3);
  const [reset, setReset] = useState<"subtract" | "zero">("subtract");
  const [seed, setSeed] = useState(3);

  const sim = useMemo(() => {
    const r = rng(seed);
    const input = Array.from({ length: T }, () => (r() < rate ? 1 : 0));
    const u: number[] = [], out: number[] = [];
    let U = 0, S = 0;
    for (let t = 0; t < T; t++) {
      U = beta * U + wIn * input[t] - (reset === "subtract" ? S * thr : 0);
      if (reset === "zero" && S) U = wIn * input[t];
      S = U > thr ? 1 : 0;
      u.push(U); out.push(S);
    }
    return { input, u, out };
  }, [beta, thr, wIn, rate, reset, seed]);
  const nOut = sim.out.reduce((a, b) => a + b, 0);
  const raster = (arr: number[], color: string, label: string) => (
    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <span style={{ width: 92, fontSize: 11, fontWeight: 700, color: "var(--text-3)", flex: "none" }}>{label}</span>
      <svg width={w - 100} height={22}>
        <rect width={w - 100} height={22} rx={5} fill="var(--bg-sunk)" />
        {arr.map((s, t) => s ? <rect key={t} x={(t / T) * (w - 104) + 2} y={3} width={Math.max(2, (w - 104) / T - 1)} height={16} rx={1} fill={color} /> : null)}
      </svg>
    </div>
  );
  return (
    <div ref={ref}>
      <div className="viz-controls" data-tour="sliders">
        <Slider label="β (leak / decay)" value={beta} min={0.5} max={0.995} step={0.005} onChange={setBeta} />
        <Slider label="θ (threshold)" value={thr} min={0.3} max={2.5} step={0.05} onChange={setThr} />
        <Slider label="w (input weight)" value={wIn} min={0} max={1.2} step={0.01} onChange={setW} />
        <Slider label="input spike rate" value={rate} min={0} max={1} step={0.01} onChange={setRate} fmt={(v) => `${Math.round(v * 100)}%`} />
      </div>
      <div className="viz-controls">
        <span className="viz-note">Reset after a spike:</span>
        <Seg value={reset} onChange={setReset} options={[{ value: "subtract", label: "subtract θ (our SNN)" }, { value: "zero", label: "reset to zero" }]} />
        <button className="btn sm" onClick={() => setSeed((s) => s + 1)}>New random input</button>
      </div>
      <div data-tour="input">{raster(sim.input, "var(--c4)", "input spikes")}</div>
      <div data-tour="membrane">
        <LineChart height={220} yMin={Math.min(0, ...sim.u)} yMax={Math.max(thr * 1.25, ...sim.u)} xLabel="time step t" yLabel="U[t]"
          series={[{ key: "u", label: "U", color: "var(--c1)", y: sim.u }]} hline={{ y: thr, label: "θ threshold" }}
          markers={sim.out.map((s, t) => (s ? { x: t, color: "var(--c5)" } : null)).filter(Boolean) as { x: number; color: string }[]} />
      </div>
      <div data-tour="output">{raster(sim.out, "var(--c5)", "output spikes")}</div>
      <div className="viz-stats" style={{ marginTop: 12 }}>
        <div className="viz-stat"><span className="v">{nOut}</span><span className="l">output spikes</span></div>
        <div className="viz-stat"><span className="v">{(nOut / T * 100).toFixed(0)}%</span><span className="l">firing rate</span></div>
        <div className="viz-stat"><span className="v">{(1 / (1 - beta)).toFixed(1)}</span><span className="l">memory ≈ 1/(1−β) steps</span></div>
      </div>
    </div>
  );
}

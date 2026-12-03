// Intermediate · FedAvg and FedProx: the global model is the data-weighted average of the client models,
// w = Σ (n_k / n)·w_k. FedProx's μ pulls each client toward the global model during local training.
import { useMemo, useState } from "react";
import { BarChart, PALETTE, Slider } from "./kit";
import { VisualProps } from "./types";

const PARAMS = ["w₁", "w₂", "w₃", "w₄", "w₅"];
const CLIENT_W = [
  [0.9, -0.4, 0.6, 0.2, -0.8], [0.3, 0.5, -0.2, 0.9, 0.1], [-0.6, 0.2, 0.8, -0.3, 0.4], [0.7, -0.9, 0.1, 0.5, 0.6],
];
const GLOBAL_PREV = [0.2, -0.1, 0.3, 0.3, 0.0];

export default function FedAvgCalc(_: VisualProps) {
  const [n, setN] = useState([400, 150, 250, 200]);
  const [mu, setMu] = useState(0);
  const total = n.reduce((a, b) => a + b, 0);
  // FedProx (closed form for a quadratic local objective): w_k' = (w_k + μ w_prev) / (1 + μ)
  const local = useMemo(() => CLIENT_W.map((wk) => wk.map((v, j) => (v + mu * GLOBAL_PREV[j]) / (1 + mu))), [mu]);
  const global = PARAMS.map((_, j) => local.reduce((s, wk, k) => s + (n[k] / total) * wk[j], 0));
  const shift = (arr: number[]) => arr.map((v) => v + 1); // bars need positive values: show w + 1
  return (
    <div>
      <div className="viz-controls" data-tour="samples">
        {n.map((v, k) => (
          <Slider key={k} label={`client ${k + 1} samples nₖ`} value={v} min={10} max={800} step={10}
            onChange={(x) => setN(n.map((y, i) => (i === k ? x : y)))} />
        ))}
      </div>
      <div className="viz-controls" data-tour="mu">
        <div style={{ flex: 1, minWidth: 220 }}><Slider label="FedProx μ (0 = plain FedAvg)" value={mu} min={0} max={3} step={0.05} onChange={setMu} /></div>
        <span className="viz-note">weights: {n.map((v, k) => `${(v / total * 100).toFixed(0)}%`).join(" · ")}</span>
      </div>
      <div data-tour="bars">
        <BarChart height={300} categories={PARAMS} yMax={2} fmt={(v) => (v - 1).toFixed(1)} yLabel="parameter value"
          series={[
            ...local.map((wk, k) => ({ key: `c${k}`, label: `client ${k + 1}`, color: PALETTE[k + 1], values: shift(wk) })),
            { key: "g", label: "global (weighted average)", color: "var(--text)", values: shift(global) },
          ]} />
      </div>
      <div className="legend">
        {n.map((_, k) => <span key={k}><i style={{ background: PALETTE[k + 1] }} />client {k + 1}</span>)}
        <span><i style={{ background: "var(--text)" }} />global model</span>
      </div>
      <p className="viz-note" style={{ marginTop: 8 }}>Clients with more data pull the global bar toward their own. Raising μ shrinks client disagreement (bars move toward last round's global model).</p>
    </div>
  );
}

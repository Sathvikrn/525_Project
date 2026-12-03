// Intermediate · From logits to probabilities to loss: softmax p_i = e^{z_i} / Σ e^{z_j}, and cross-entropy
// L = −log p_true. Drag the logits and watch every probability and the loss respond.
import { useState } from "react";
import { BarChart, Seg, Slider } from "./kit";
import { VisualProps } from "./types";

const CLASSES = ["Walking", "Jogging", "Sitting", "Standing"];

export default function SoftmaxCe(_: VisualProps) {
  const [z, setZ] = useState([2.0, 0.5, -1.0, 0.2]);
  const [truth, setTruth] = useState(0);
  const e = z.map(Math.exp);
  const s = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / s);
  const loss = -Math.log(p[truth]);
  return (
    <div>
      <div className="viz-controls" data-tour="logits">
        {z.map((v, i) => <Slider key={i} label={`logit z (${CLASSES[i]})`} value={v} min={-4} max={4} step={0.1} onChange={(x) => setZ(z.map((y, j) => (j === i ? x : y)))} />)}
      </div>
      <div className="viz-controls">
        <span className="viz-note">True activity:</span>
        <Seg value={truth} onChange={setTruth} options={CLASSES.map((c, i) => ({ value: i, label: c }))} />
      </div>
      <div className="viz-row">
        <div data-tour="probs">
          <BarChart height={240} categories={CLASSES} yMax={1} fmt={(v) => v.toFixed(2)} highlight={truth}
            series={[{ key: "p", label: "softmax probability", color: "var(--accent)", values: p }]} />
        </div>
        <div data-tour="loss" style={{ display: "flex", flexDirection: "column", justifyContent: "center", gap: 10 }}>
          <div className="viz-stat"><span className="v" style={{ color: loss > 1.5 ? "var(--bad)" : loss < .3 ? "var(--good)" : "var(--text)" }}>{loss.toFixed(3)}</span><span className="l">cross-entropy loss = −log p(true)</span></div>
          <div className="viz-stat"><span className="v">{(p[truth] * 100).toFixed(1)}%</span><span className="l">probability given to the true activity</span></div>
          <p className="viz-note">Loss is near 0 only when the model is confident <i>and</i> right. Being confidently wrong is punished heavily (−log of a tiny number is large).</p>
        </div>
      </div>
    </div>
  );
}

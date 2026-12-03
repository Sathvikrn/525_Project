// Intermediate · The 1D convolution formula with real numbers: y[t] = b + Σ_j w[j]·x[t+j]. Edit the kernel
// weights and step through the positions to see each multiply-and-add.
import { motion } from "framer-motion";
import { useState } from "react";
import { SPRING, useWidth } from "./kit";
import { VisualProps } from "./types";

const X = [0.2, 0.9, 1.4, 0.7, -0.3, -1.1, -0.6, 0.4, 1.2, 0.8];

export default function ConvCalc(_: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [k, setK] = useState([-1, 0, 1]);
  const [b, setB] = useState(0);
  const [t, setT] = useState(0);
  const K = k.length, steps = X.length - K + 1;
  const y = Array.from({ length: steps }, (_, p) => b + k.reduce((s, wj, j) => s + wj * X[p + j], 0));
  const cell = Math.min(64, (w - 20) / X.length);
  const box = (v: number, hl: boolean, color = "var(--accent)") => ({
    width: cell - 6, height: 40, borderRadius: 8, display: "grid", placeItems: "center", fontSize: 13, fontWeight: 700,
    fontFamily: "var(--mono)", background: hl ? color : "var(--bg-sunk)", color: hl ? "#fff" : "var(--text)",
    border: "1px solid var(--border)", transition: "background .3s, color .3s", flex: "none" as const,
  });
  return (
    <div ref={ref}>
      <div className="viz-controls" data-tour="kernel">
        {k.map((wj, j) => (
          <label key={j} className="field" style={{ width: 90 }}>w[{j}]
            <input type="number" step={0.5} value={wj} onChange={(e) => setK(k.map((v, i) => (i === j ? Number(e.target.value) : v)))} />
          </label>
        ))}
        <label className="field" style={{ width: 90 }}>bias b<input type="number" step={0.5} value={b} onChange={(e) => setB(Number(e.target.value))} /></label>
        <div className="seg">
          {[["[-1,0,1]", [-1, 0, 1]], ["[⅓,⅓,⅓]", [.33, .33, .33]], ["[-1,2,-1]", [-1, 2, -1]]].map(([l, v]) => (
            <button key={l as string} onClick={() => setK(v as number[])}>{l as string}</button>
          ))}
        </div>
      </div>
      <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-3)", margin: "6px 0" }}>input x</div>
      <div data-tour="input" style={{ display: "flex", gap: 6, position: "relative" }}>
        {X.map((v, i) => <div key={i} style={box(v, i >= t && i < t + K)}>{v.toFixed(1)}</div>)}
      </div>
      <div style={{ position: "relative", height: 34 }}>
        <motion.div initial={false} animate={{ x: t * cell }} transition={SPRING}
          style={{ position: "absolute", top: 4, display: "flex", gap: 6 }}>
          {k.map((wj, j) => <div key={j} style={{ ...box(wj, true, "var(--c2)"), height: 26, fontSize: 12 }}>×{wj}</div>)}
        </motion.div>
      </div>
      <div data-tour="sum" className="cmd" style={{ margin: "10px 0", fontSize: ".9rem" }}>
        y[{t}] = {b !== 0 ? `${b} + ` : ""}{k.map((wj, j) => `(${wj})·(${X[t + j].toFixed(1)})`).join(" + ")} = <b style={{ color: "var(--accent)" }}>{y[t].toFixed(2)}</b>
      </div>
      <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-3)", margin: "6px 0" }}>output y (feature map)</div>
      <div data-tour="output" style={{ display: "flex", gap: 6, paddingLeft: (cell * (K - 1)) / 2 }}>
        {y.map((v, i) => <div key={i} style={{ ...box(v, i === t, "var(--c6)"), opacity: i <= t ? 1 : .3 }}>{v.toFixed(1)}</div>)}
      </div>
      <div className="viz-controls" style={{ marginTop: 14 }}>
        <button className="btn sm" disabled={t === 0} onClick={() => setT(t - 1)}>← previous position</button>
        <button className="btn sm primary" disabled={t >= steps - 1} onClick={() => setT(t + 1)}>next position →</button>
        <span className="viz-note">{X.length} inputs, kernel {K} → {steps} outputs (no padding)</span>
      </div>
    </div>
  );
}

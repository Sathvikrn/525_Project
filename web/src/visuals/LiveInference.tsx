// Comparison · Run the real trained checkpoints on a window the models never saw. Every selected model
// predicts at once; turn sensors off and watch the probability bars rise and fall.
import { useEffect, useMemo, useRef, useState } from "react";
import { api, STATIC } from "../api";
import { modelColor, modelName, standardRuns, useCatalog } from "./data";
import { BarChart, ErrorNote, Loading, Seg } from "./kit";
import PayloadView from "./PayloadView";
import { VisualProps } from "./types";
import { SensorToggles, useWindowIndex, WindowPicker, WindowSel, windowId } from "./WindowPicker";

type Infer = { probs: number[]; pred: number; true: number; activities: string[]; payload: Record<string, never> | null };

// The hosted site keeps the (large) inside views for one window per person and activity; see scripts/export_static.py.
const SAVED = { i: 3, seed: 42 };

export default function LiveInference({ showInternals = true }: VisualProps) {
  const cat = useCatalog();
  const idx = useWindowIndex();
  const [method, setMethod] = useState("centralized");
  const methods = useMemo(() => ["centralized", "fedavg", "fedprox"].filter((m) => Object.keys(standardRuns(cat.runs, m)).length), [cat.runs]);
  const runsBy = useMemo(() => standardRuns(cat.runs, method), [cat.runs, method]);
  const modelIds = Object.keys(runsBy);
  const seeds = useMemo(() => [...new Set(Object.values(runsBy).flat().map((r) => r.seed))].sort(), [runsBy]);
  const [seed, setSeed] = useState(42);
  const [chosen, setChosen] = useState<string[] | null>(null);
  const [inspect, setInspect] = useState<string | null>(null);
  const [sel, setSel] = useState<WindowSel | null>(null);
  const [available, setAvailable] = useState<string[]>(["watch_acc", "watch_gyro"]);
  const [res, setRes] = useState<Record<string, Infer>>({});
  const [err, setErr] = useState<string | null>(null);
  const reqId = useRef(0);
  const active = (chosen ?? modelIds).filter((m) => runsBy[m]);
  const wid = windowId(idx.data, sel);
  const insp = inspect ?? active[active.length - 1] ?? null;

  useEffect(() => {
    if (wid == null || !active.length) return;
    const my = ++reqId.current;
    setErr(null);
    Promise.all(active.map(async (m) => {
      const run = runsBy[m].find((r) => r.seed === seed) ?? runsBy[m][0];
      const out = await api<Infer>("/api/infer", { run_id: run.run_id, idx: wid, available, payload: showInternals !== false && m === insp });
      return [m, out] as const;
    })).then((pairs) => { if (my === reqId.current) setRes(Object.fromEntries(pairs)); }, (e) => setErr(String(e.message ?? e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wid, available.join(","), active.join(","), seed, insp, method]);

  if (cat.error) return <ErrorNote error={cat.error} />;
  if (cat.loading) return <Loading what="models" />;
  if (!modelIds.length) return <div className="empty">No trained models found in artifacts/runs.</div>;
  const acts = cat.constants?.activities ?? [];
  const first = Object.values(res)[0];
  return (
    <div>
      <div className="viz-controls" data-tour="picker"><WindowPicker sel={sel} setSel={setSel} /></div>
      <div className="viz-controls">
        <div data-tour="models" className="seg">
          {modelIds.map((m) => {
            const on = active.includes(m);
            return <button key={m} className={on ? "on" : ""} onClick={() => setChosen(on ? active.filter((x) => x !== m) : [...active, m])}>
              <span style={{ color: modelColor(cat.byId, m) }}>●</span> {modelName(cat.byId, m)}</button>;
          })}
        </div>
        {methods.length > 1 && (
          <div data-tour="method" title="How the model was trained"><Seg value={method} onChange={setMethod}
            options={methods.map((m) => ({ value: m, label: m === "centralized" ? "Centralized" : m === "fedavg" ? "FedAvg" : "FedProx" }))} /></div>
        )}
        {seeds.length > 1 && <label className="field">Seed<select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>{seeds.map((s) => <option key={s}>{s}</option>)}</select></label>}
        <SensorToggles constants={cat.constants} available={available} setAvailable={setAvailable} />
      </div>
      {err && <ErrorNote error={err} />}
      {available.length === 0 && <div className="callout warning" style={{ marginBottom: 12 }}><span className="ico">⚠️</span><div>All sensors off: every input is zero, so the models are guessing from nothing.</div></div>}
      <div data-tour="bars">
        <BarChart height={300} categories={acts} yMax={1} fmt={(v) => `${Math.round(v * 100)}%`} highlight={first?.true ?? null}
          series={active.filter((m) => res[m]).map((m) => ({ key: m, label: modelName(cat.byId, m), color: modelColor(cat.byId, m), values: res[m].probs }))} />
      </div>
      <div className="viz-stats" data-tour="verdict">
        {first && <div className="viz-stat"><span className="v">{acts[first.true]}</span><span className="l">true activity (highlighted)</span></div>}
        {active.filter((m) => res[m]).map((m) => (
          <div className="viz-stat" key={m}>
            <span className="v" style={{ color: res[m].pred === res[m].true ? "var(--good)" : "var(--bad)" }}>{res[m].pred === res[m].true ? "✓" : "✗"} {acts[res[m].pred]}</span>
            <span className="l" style={{ color: modelColor(cat.byId, m) }}>{modelName(cat.byId, m)}</span>
          </div>
        ))}
      </div>
      {STATIC && showInternals !== false && insp && res[insp] && !res[insp].payload && (
        <div className="viz-note" style={{ marginTop: 10 }}>
          <b>Look inside the model</b> is saved for window {SAVED.i + 1} of every person and activity (centralized, seed {SAVED.seed}).{" "}
          <button className="link-btn" onClick={() => { setMethod("centralized"); setSeed(SAVED.seed); if (sel) setSel({ ...sel, i: SAVED.i }); }}>Show that window</button>
        </div>
      )}
      {showInternals !== false && insp && res[insp]?.payload && (
        <details data-tour="internals" style={{ marginTop: 10 }}>
          <summary style={{ cursor: "pointer", fontWeight: 700 }}>Look inside the model</summary>
          <div style={{ margin: "10px 0" }}>
            <Seg value={insp} onChange={setInspect} options={active.map((m) => ({ value: m, label: modelName(cat.byId, m) }))} />
          </div>
          <PayloadView payload={res[insp].payload as never} />
        </details>
      )}
    </div>
  );
}

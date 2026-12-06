// Comparison / What-if · Missing-sensor robustness from the real robustness.json results: each model's test
// score when the accelerometer or gyroscope is switched off at test time. Toggle the sensors to move between
// scenarios; the highlighted group follows your choice.
import { useMemo, useState } from "react";
import { modelColor, modelName, useCatalog, useResults } from "./data";
import { BarChart, ErrorNote, Loading, Seg } from "./kit";
import { VisualProps } from "./types";

const SCEN_FOR: Record<string, string> = { "watch_acc,watch_gyro": "full", watch_gyro: "watch_acc_missing", watch_acc: "watch_gyro_missing" };

export default function RobustnessChart({ toggles = false }: VisualProps) {
  const cat = useCatalog();
  const res = useResults();
  const [metric, setMetric] = useState<"macro_f1" | "retention">("macro_f1");
  const [available, setAvailable] = useState<string[]>(["watch_acc", "watch_gyro"]);
  const rows = useMemo(() => (res.data?.rows ?? []).filter((r) => r.variant === "standard" && r.method === "centralized" && r.missingness === "full"), [res.data]);
  if (res.error) return <ErrorNote error={res.error} />;
  if (res.loading || cat.loading) return <Loading what="robustness results" />;
  const clients = Math.max(0, ...rows.map((r) => r.clients));
  const view = rows.filter((r) => r.clients === clients);
  const scen = cat.constants?.scenarios ?? [];
  const models = [...new Set(view.map((r) => r.model))];
  if (!models.length) return <div className="empty">No robustness results yet (run evaluate_robustness.py).</div>;
  const key = [...available].sort().join(",");
  const chosen = SCEN_FOR[key];
  const hi = chosen ? scen.findIndex((s) => s.id === chosen) : null;
  const shortLabel = (l: string) => l.replace(" (accelerometer + gyroscope)", "").replace("Accelerometer missing (gyro only)", "No accelerometer").replace("Gyroscope missing (accel only)", "No gyroscope");
  return (
    <div>
      <div className="viz-controls">
        <div data-tour="metric"><Seg value={metric} onChange={setMetric} options={[{ value: "macro_f1", label: "Macro-F1" }, { value: "retention", label: "Retention (% of full score)" }]} /></div>
        {Boolean(toggles) && cat.constants && (
          <div className="seg" data-tour="sensors">
            {Object.entries(cat.constants.modalities).map(([id, m]) => {
              const on = available.includes(id);
              return <button key={id} className={on ? "on" : ""} onClick={() => setAvailable(on ? available.filter((x) => x !== id) : [...available, id])}>{on ? "●" : "○"} {m.label}</button>;
            })}
          </div>
        )}
      </div>
      {Boolean(toggles) && !chosen && <div className="callout warning" style={{ marginBottom: 10 }}><span className="ico">⚠️</span><div>With no sensors at all there is nothing to classify: chance level is 1/7 ≈ 14%.</div></div>}
      <div data-tour="bars">
        <BarChart height={300} categories={scen.map((s) => shortLabel(s.label))} yMax={metric === "retention" ? 1.1 : 1} highlight={Boolean(toggles) ? hi : null}
          fmt={(v) => `${Math.round(v * 100)}%`}
          series={models.map((m) => ({
            key: m, label: modelName(cat.byId, m), color: modelColor(cat.byId, m),
            values: scen.map((s) => view.find((r) => r.model === m && r.scenario === s.id)?.[metric] ?? null),
            errors: metric === "macro_f1" ? scen.map((s) => view.find((r) => r.model === m && r.scenario === s.id)?.macro_f1_std ?? null) : undefined,
          }))} />
      </div>
      <div className="legend" data-tour="legend">{models.map((m) => <span key={m}><i style={{ background: modelColor(cat.byId, m) }} />{modelName(cat.byId, m)}</span>)}
        <span className="viz-note">test subjects · centralized · mean ± std over seeds</span></div>
    </div>
  );
}

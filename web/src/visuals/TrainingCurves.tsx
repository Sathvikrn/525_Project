// Comparison · How each model learned: loss and validation Macro-F1 per epoch (or per round for FL runs).
import { useEffect, useMemo, useState } from "react";
import { cachedGet } from "../api";
import { modelColor, modelName, standardRuns, useCatalog } from "./data";
import { ErrorNote, LineChart, Loading, Seg } from "./kit";
import { VisualProps } from "./types";

type Hist = { columns: string[]; rows: Record<string, number>[] };
const METRICS = [{ value: "val_macro_f1", label: "Validation Macro-F1" }, { value: "train_loss", label: "Training loss" }, { value: "val_loss", label: "Validation loss" }];

export default function TrainingCurves(_: VisualProps) {
  const cat = useCatalog();
  const runsBy = useMemo(() => standardRuns(cat.runs), [cat.runs]);
  const seeds = useMemo(() => [...new Set(Object.values(runsBy).flat().map((r) => r.seed))].sort(), [runsBy]);
  const [seed, setSeed] = useState(42);
  const [metric, setMetric] = useState("val_macro_f1");
  const [hist, setHist] = useState<Record<string, Hist>>({});
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    const pairs = Object.entries(runsBy).map(([m, rs]) => [m, (rs.find((r) => r.seed === seed) ?? rs[0]).run_id] as const);
    Promise.all(pairs.map(([m, id]) => cachedGet<Hist>(`/api/runs/${id}/history`).then((h) => [m, h] as const)))
      .then((p) => setHist(Object.fromEntries(p)), (e) => setErr(String(e.message ?? e)));
  }, [runsBy, seed]);
  if (cat.error || err) return <ErrorNote error={(cat.error || err)!} />;
  if (cat.loading) return <Loading />;
  const series = Object.entries(hist).filter(([, h]) => h.columns.includes(metric)).map(([m, h]) => {
    const xKey = h.columns.includes("epoch") ? "epoch" : "round";
    return { key: m, label: modelName(cat.byId, m), color: modelColor(cat.byId, m), x: h.rows.map((r) => r[xKey]), y: h.rows.map((r) => r[metric]) };
  });
  return (
    <div>
      <div className="viz-controls">
        <div data-tour="metric"><Seg value={metric} onChange={setMetric} options={METRICS} /></div>
        {seeds.length > 1 && <label className="field">Seed<select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>{seeds.map((s) => <option key={s}>{s}</option>)}</select></label>}
      </div>
      <div data-tour="chart">
        <LineChart height={280} series={series} xLabel="epoch" yMin={0} yMax={metric === "val_macro_f1" ? 1 : undefined} />
      </div>
      <div className="legend">{series.map((s) => <span key={s.key}><i style={{ background: s.color }} />{s.label} ({s.x.length} epochs)</span>)}</div>
    </div>
  );
}

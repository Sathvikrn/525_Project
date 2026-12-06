// Comparison · Head-to-head on the unseen test subjects. Switch the metric and the bars rise or fall to
// their new values. Accuracy/F1 are mean ± std over seeds; size and speed come from each run's profile.
import { useMemo, useState } from "react";
import { fmtNum, modelColor, modelName, useCatalog, useResults } from "./data";
import { BarChart, ErrorNote, Loading, Seg } from "./kit";
import { VisualProps } from "./types";

type Metric = "macro_f1" | "accuracy" | "n_parameters" | "train_seconds" | "latency";
const METRICS: { value: Metric; label: string; higher: boolean }[] = [
  { value: "macro_f1", label: "Macro-F1", higher: true }, { value: "accuracy", label: "Accuracy", higher: true },
  { value: "n_parameters", label: "Parameters", higher: false }, { value: "train_seconds", label: "Training time", higher: false },
  { value: "latency", label: "Latency (1 window)", higher: false },
];

export default function ModelCompare({ defaultMetric = "macro_f1" }: VisualProps) {
  const cat = useCatalog();
  const res = useResults();
  const [metric, setMetric] = useState<Metric>(defaultMetric as Metric);
  const rows = useMemo(() => (res.data?.rows ?? []).filter((r) => r.variant === "standard" && r.scenario === "full"), [res.data]);
  const methods = [...new Set(rows.map((r) => r.method))];
  const [method, setMethod] = useState<string | null>(null);
  const m = method ?? (methods.includes("centralized") ? "centralized" : methods[0]);
  const sel = rows.filter((r) => r.method === m);
  const clients = Math.max(0, ...sel.map((r) => r.clients));
  const view = sel.filter((r) => r.clients === clients && r.missingness === "full");

  const latency = useMemo(() => {
    const out: Record<string, number[]> = {};
    for (const r of cat.runs ?? []) if (r.variant === "standard" && r.method === m && r.profile?.latency_ms_batch1_median)
      (out[r.model] ??= []).push(r.profile.latency_ms_batch1_median);
    return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length]));
  }, [cat.runs, m]);

  if (res.error || cat.error) return <ErrorNote error={(res.error || cat.error)!} />;
  if (res.loading || cat.loading) return <Loading what="results" />;
  if (!view.length) return <div className="empty">No evaluated runs yet.</div>;

  const value = (r: typeof view[number]) => metric === "latency" ? latency[r.model] ?? null : (r[metric] as number | null);
  const isPct = metric === "macro_f1" || metric === "accuracy";
  const fmt = (v: number) => isPct ? `${(v * 100).toFixed(0)}%` : metric === "train_seconds" ? `${(v / 60).toFixed(1)}m` : metric === "latency" ? `${v.toFixed(1)}ms` : fmtNum(v);
  const info = METRICS.find((x) => x.value === metric)!;
  return (
    <div>
      <div className="viz-controls">
        <div data-tour="metric"><Seg value={metric} onChange={setMetric} options={METRICS.map(({ value, label }) => ({ value, label }))} /></div>
        {methods.length > 1 && <Seg value={m} onChange={setMethod} options={methods.map((x) => ({ value: x, label: x }))} />}
      </div>
      <div data-tour="bars">
        <BarChart height={300} categories={view.map((r) => modelName(cat.byId, r.model))} yMax={isPct ? 1 : undefined} fmt={fmt}
          series={[{
            key: "v", label: info.label, color: "var(--accent)", colors: view.map((r) => modelColor(cat.byId, r.model)),
            values: view.map(value), errors: isPct ? view.map((r) => (metric === "macro_f1" ? r.macro_f1_std : r.accuracy_std)) : undefined,
          }]} />
      </div>
      <div className="viz-note" data-tour="fine">
        {info.higher ? "Higher is better." : "Lower is better."} {m} training · {clients} training subjects · all sensors at test time ·
        seeds per model: {view.map((r) => `${modelName(cat.byId, r.model)} (${r.seeds})`).join(", ")}
      </div>
    </div>
  );
}

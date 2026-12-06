// Comparison · Does keeping data on the wrist cost accuracy? REAL results only: every model trained centralized,
// with FedAvg and with FedProx (35 clients = the 35 training people, same split, same test people), mean ± std
// over seeds. Below: how the federated global model improved round by round, against the centralized best.
import { useMemo, useState } from "react";
import { RunInfo, useApi } from "../api";
import { modelName, useCatalog, useResults } from "./data";
import { BarChart, ErrorNote, LineChart, Loading, Seg } from "./kit";
import { VisualProps } from "./types";

const METHOD = [
  { id: "centralized", label: "Centralized (all data in one place)", color: "var(--text-3)" },
  { id: "fedavg", label: "FedAvg", color: "var(--accent)" },
  { id: "fedprox", label: "FedProx (μ = 0.01)", color: "var(--accent-2)" },
];
type Hist = { columns: string[]; rows: Record<string, number>[] };

function RoundCurves({ runs, model }: { runs: RunInfo[]; model: string }) {
  const pick = (m: string) => runs.find((r) => r.model === model && r.method === m && r.seed === 42) ?? runs.find((r) => r.model === model && r.method === m);
  const a = pick("fedavg"), p = pick("fedprox");
  const ha = useApi<Hist>(a ? `/api/runs/${a.run_id}/history` : null);
  const hp = useApi<Hist>(p ? `/api/runs/${p.run_id}/history` : null);
  const c = pick("centralized");
  const hc = useApi<Hist>(c ? `/api/runs/${c.run_id}/history` : null);
  const centralF1 = hc.data ? Math.max(...hc.data.rows.map((r) => r.val_macro_f1)) : null;
  const series = [
    ha.data && { key: "a", label: "FedAvg", color: "var(--accent)", x: ha.data.rows.map((r) => r.round), y: ha.data.rows.map((r) => r.val_macro_f1) },
    hp.data && { key: "p", label: "FedProx", color: "var(--accent-2)", dashed: true, x: hp.data.rows.map((r) => r.round), y: hp.data.rows.map((r) => r.val_macro_f1) },
  ].filter(Boolean) as { key: string; label: string; color: string; x: number[]; y: number[]; dashed?: boolean }[];
  if (!a && !p) return <div className="viz-note">No federated runs for this model yet.</div>;
  if (!series.length) return <Loading what="training history" />;
  const rows = ha.data?.rows ?? hp.data?.rows ?? [];
  const mb = rows[0]?.comm_bytes ? rows[0].comm_bytes / 1e6 : null;
  // Median round time × rounds: a plain sum would count hours the laptop spent asleep mid-run.
  const rs = rows.map((r) => r.round_seconds ?? 0).filter((s) => s > 0).sort((x, y) => x - y);
  const secs = rs.length ? rs[Math.floor(rs.length / 2)] * rows.length : 0;
  return (
    <>
      <LineChart height={165} yMin={0} yMax={1} xLabel="round" yLabel="validation Macro-F1" fmtY={(v) => `${Math.round(v * 100)}%`} series={series}
        hline={centralF1 != null ? { y: centralF1, label: `centralized best ${(centralF1 * 100).toFixed(0)}%`, color: "var(--text-3)" } : undefined} />
      <div className="viz-stats">
        <div className="viz-stat"><span className="v">{rows.length}</span><span className="l">rounds × 2 local epochs</span></div>
        {mb != null && <div className="viz-stat"><span className="v">{mb.toFixed(1)} MB</span><span className="l">weights moved per round (35 clients, down + up)</span></div>}
        <div className="viz-stat"><span className="v">{(secs / 60).toFixed(1)} min</span><span className="l">FedAvg training time on a laptop CPU</span></div>
      </div>
    </>
  );
}

export default function FlResults({ tourTarget: _t }: VisualProps) {
  const cat = useCatalog();
  const res = useResults();
  const [scenario, setScenario] = useState("full");
  const [model, setModel] = useState<string | null>(null);
  const rows = useMemo(() => (res.data?.rows ?? []).filter((r) => r.variant === "standard" && r.missingness === "full" && r.clients === 35), [res.data]);
  const models = useMemo(() => {
    const fl = new Set(rows.filter((r) => r.method !== "centralized").map((r) => r.model));
    return ["cnn_lstm", "tcn", "cnn1d", "snn"].filter((m) => rows.some((r) => r.model === m)).sort((a, b) => Number(fl.has(b)) - Number(fl.has(a)));
  }, [rows]);
  if (res.error || cat.error) return <ErrorNote error={(res.error || cat.error)!} />;
  if (res.loading || cat.loading) return <Loading what="results" />;
  const get = (m: string, method: string) => rows.find((r) => r.model === m && r.method === method && r.scenario === scenario);
  const scenarios = cat.constants?.scenarios ?? [];
  const cur = model ?? models.find((m) => get(m, "fedavg")) ?? models[0];
  const fedRuns = (cat.runs ?? []).filter((r) => r.variant === "standard" && r.missingness === "full" && r.clients === 35);
  const missingFl = models.filter((m) => !get(m, "fedavg"));

  return (
    <div>
      <div className="viz-controls" data-tour="scenario">
        <Seg value={scenario} onChange={setScenario} options={scenarios.map((s) => ({ value: s.id, label: s.id === "full" ? "All sensors" : s.label.split(" (")[0] }))} />
      </div>
      <div data-tour="bars">
        <BarChart height={215} yMax={1} fmt={(v) => `${(v * 100).toFixed(0)}%`} yLabel="test Macro-F1"
          categories={models.map((m) => modelName(cat.byId, m))}
          series={METHOD.map((me) => ({
            key: me.id, label: me.label, color: me.color,
            values: models.map((m) => get(m, me.id)?.macro_f1 ?? null), errors: models.map((m) => get(m, me.id)?.macro_f1_std ?? null),
          }))} />
      </div>
      <div className="viz-legend">{METHOD.map((m) => <span key={m.id}><i style={{ background: m.color }} />{m.label}</span>)}</div>
      {missingFl.length > 0 && <div className="viz-note">Federated runs still training for: {missingFl.map((m) => modelName(cat.byId, m)).join(", ")}.</div>}
      <div className="viz-controls" style={{ marginTop: 12 }} data-tour="curves">
        <span className="viz-note" style={{ margin: 0 }}>Round by round:</span>
        <Seg value={cur} onChange={setModel} options={models.map((m) => ({ value: m, label: modelName(cat.byId, m) }))} />
      </div>
      <RoundCurves runs={fedRuns} model={cur} />
    </div>
  );
}

// Comparison · Which activities each model confuses (test subjects). Rows are the truth, columns the
// prediction; cells fade smoothly when you switch models.
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { useApi } from "../api";
import { modelName, standardRuns, useCatalog } from "./data";
import { ErrorNote, Loading, Seg, useWidth } from "./kit";
import { VisualProps } from "./types";

type Metrics = { test: { confusion_matrix: number[][]; per_class: { activity: string; f1: number }[]; macro_f1: number } };

export default function ConfusionMatrix(_: VisualProps) {
  const cat = useCatalog();
  const [ref, w] = useWidth<HTMLDivElement>();
  const runsBy = useMemo(() => standardRuns(cat.runs), [cat.runs]);
  const models = Object.keys(runsBy);
  const [model, setModel] = useState<string | null>(null);
  const mid = model ?? models[0] ?? null;
  const run = mid ? (runsBy[mid].find((r) => r.seed === 42) ?? runsBy[mid][0]) : null;
  const met = useApi<Metrics>(run ? `/api/runs/${run.run_id}/metrics` : null);
  const acts = cat.constants?.activities ?? [];
  if (cat.error) return <ErrorNote error={cat.error} />;
  if (!mid) return cat.loading ? <Loading /> : <div className="empty">No trained runs.</div>;
  const cm = met.data?.test.confusion_matrix;
  const norm = cm?.map((row) => { const s = row.reduce((a, b) => a + b, 0) || 1; return row.map((v) => v / s); });
  const n = acts.length || 7;
  const label = 86;
  const cell = Math.min(54, (w - label - 10) / n);
  return (
    <div ref={ref}>
      <div className="viz-controls" data-tour="model">
        <Seg value={mid} onChange={setModel} options={models.map((m) => ({ value: m, label: modelName(cat.byId, m) }))} />
        {met.data && <span className="badge">test Macro-F1 {(met.data.test.macro_f1 * 100).toFixed(1)}% · seed {run?.seed}</span>}
      </div>
      {!norm ? <Loading what="confusion matrix" /> : (
        <svg width={label + cell * n + 10} height={label + cell * n + 10} data-tour="matrix">
          {acts.map((a, j) => (
            <text key={`c${a}`} transform={`translate(${label + j * cell + cell / 2},${label - 6}) rotate(-40)`} fontSize={10.5} fill="var(--text-2)">{a.split(" ")[0]}</text>
          ))}
          {acts.map((a, i) => <text key={`r${a}`} x={label - 6} y={label + i * cell + cell / 2 + 4} textAnchor="end" fontSize={10.5} fill="var(--text-2)">{a.split(" ")[0]}</text>)}
          {norm.map((row, i) => row.map((v, j) => (
            <g key={`${i}-${j}`}>
              <rect x={label + j * cell} y={label + i * cell} width={cell - 2} height={cell - 2} rx={5} fill="var(--bg-sunk)" />
              <motion.rect x={label + j * cell} y={label + i * cell} width={cell - 2} height={cell - 2} rx={5} fill={i === j ? "var(--good)" : "var(--bad)"}
                initial={false} animate={{ fillOpacity: Math.min(1, v * (i === j ? 1 : 2.2)) }} transition={{ duration: .6 }} />
              {cell > 30 && <text x={label + j * cell + cell / 2 - 1} y={label + i * cell + cell / 2 + 4} textAnchor="middle" fontSize={10.5} fontWeight={700}
                fill={v > .45 ? "#fff" : "var(--text-2)"}>{v >= 0.005 ? Math.round(v * 100) : ""}</text>}
            </g>
          )))}
        </svg>
      )}
      <div className="viz-note" data-tour="read">Rows: true activity · columns: predicted · numbers are % of each row. Green diagonal = correct; red = confusions.</div>
    </div>
  );
}

// Comparison · What the model "sees": each dot is one test window's learned representation (the vector fed to
// the classifier), projected to 2-D. Switching projection or colouring animates every dot to its new place.
import { motion } from "framer-motion";
import { useMemo, useState } from "react";
import { useApi } from "../api";
import { modelName, useCatalog } from "./data";
import { ErrorNote, Legend, Loading, PALETTE, Seg, useWidth } from "./kit";
import { VisualProps } from "./types";

type Emb = { columns: string[]; rows: Record<string, string | number | boolean>[] };

export default function EmbeddingMap(_: VisualProps) {
  const cat = useCatalog();
  const [ref, w] = useWidth<HTMLDivElement>();
  const candidates = (cat.runs ?? []).filter((r) => r.has_embeddings);
  const [runId, setRunId] = useState<string | null>(null);
  const rid = runId ?? candidates[0]?.run_id ?? null;
  const emb = useApi<Emb>(rid ? `/api/runs/${rid}/embeddings?max_points=900` : null);
  const [proj, setProj] = useState<"pca" | "umap">("pca");
  const [color, setColor] = useState<"activity" | "scenario_label" | "correct">("activity");
  const has = (c: string) => emb.data?.columns.includes(c);
  const pts = emb.data?.rows ?? [];
  const cats = useMemo(() => [...new Set(pts.map((p) => String(p[color])))].sort(), [pts, color]);
  const p = has(`${proj}_1`) ? proj : "pca";
  const xs = pts.map((d) => Number(d[`${p}_1`])), ys = pts.map((d) => Number(d[`${p}_2`]));
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const H = 440, pad = 16;
  const sx = (v: number) => pad + ((v - x0) / (x1 - x0 || 1)) * (w - 2 * pad);
  const sy = (v: number) => H - pad - ((v - y0) / (y1 - y0 || 1)) * (H - 2 * pad);
  const col = (d: Record<string, unknown>) => color === "correct" ? (d.correct ? "var(--good)" : "var(--bad)") : PALETTE[cats.indexOf(String(d[color])) % PALETTE.length];

  if (cat.error) return <ErrorNote error={cat.error} />;
  if (!cat.loading && !candidates.length) return <div className="empty">No embeddings computed yet. Run <code>python scripts/compute_embeddings.py --run-id &lt;run&gt;</code></div>;
  return (
    <div ref={ref}>
      <div className="viz-controls">
        {candidates.length > 1 && <label className="field">Model run<select value={rid ?? ""} onChange={(e) => setRunId(e.target.value)}>
          {candidates.map((r) => <option key={r.run_id} value={r.run_id}>{modelName(cat.byId, r.model)} · seed {r.seed}</option>)}</select></label>}
        <div data-tour="projection"><Seg value={p} onChange={(v) => setProj(v)} options={[{ value: "pca", label: "PCA" }, ...(has("umap_1") ? [{ value: "umap" as const, label: "UMAP" }] : [])]} /></div>
        <div data-tour="color"><Seg value={color} onChange={setColor} options={[{ value: "activity", label: "Colour: activity" }, { value: "scenario_label", label: "sensor condition" }, { value: "correct", label: "correct?" }]} /></div>
      </div>
      {emb.error && <ErrorNote error={emb.error} />}
      {!emb.data ? <Loading what="embeddings" /> : (
        <svg width={w} height={H} data-tour="points" style={{ background: "var(--bg-sunk)", borderRadius: 12 }}>
          {pts.map((d, i) => (
            <motion.circle key={i} r={3.6} initial={false} animate={{ cx: sx(xs[i]), cy: sy(ys[i]), fill: col(d) }}
              transition={{ type: "spring", stiffness: 60, damping: 16, delay: (i % 60) * .004 }} fillOpacity={.75} stroke="var(--bg-elev)" strokeWidth={.6} />
          ))}
        </svg>
      )}
      <div style={{ marginTop: 8 }}>
        <Legend items={color === "correct" ? [{ label: "correct", color: "var(--good)" }, { label: "wrong", color: "var(--bad)" }] : cats.map((c, i) => ({ label: c, color: PALETTE[i % PALETTE.length] }))} />
      </div>
    </div>
  );
}

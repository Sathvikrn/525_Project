// Advanced · Map of the code base. Every box is a real file; click it to read the live source. The highlighted
// path shows where YOU plug in (a model plug-in folder) and what stays shared.
import { motion } from "framer-motion";
import { useState } from "react";
import CodeViewer from "../components/CodeViewer";
import { CodeRef } from "../api";
import { useWidth } from "./kit";
import { VisualProps } from "./types";

type Node = { id: string; label: string; sub: string; col: number; row: number; refs: CodeRef[]; mine?: boolean };
const NODES: Node[] = [
  { id: "raw", label: "Raw data", sub: "download + checksum", col: 0, row: 0, refs: [{ label: "download_siddha", path: "src/data/raw.py", symbol: "download_siddha" }] },
  { id: "win", label: "Windowing", sub: "5-s windows [100×6]", col: 0, row: 1, refs: [{ label: "align_and_window", path: "src/data/preprocess.py", symbol: "align_and_window" }] },
  { id: "split", label: "Subject split + clients", sub: "35 / 8 / 8 subjects", col: 0, row: 2, refs: [{ label: "make_split", path: "src/data/split.py", symbol: "make_split" }, { label: "select_clients", path: "src/data/split.py", symbol: "select_clients" }] },
  { id: "norm", label: "Normalisation + missing sensors", sub: "z-score, zero a sensor", col: 0, row: 3, refs: [{ label: "normalize", path: "src/data/normalization.py", symbol: "normalize" }, { label: "channel_mask", path: "src/data/missing.py", symbol: "channel_mask" }] },
  { id: "contract", label: "Model contract", sub: "[B,100,6] → [B,7]", col: 1, row: 0, refs: [{ label: "HARModelPlugin", path: "src/models/base.py", symbol: "HARModelPlugin" }] },
  { id: "plugin", label: "YOUR model plug-in", sub: "plugins/<id>/plugin.py + lesson.yaml", col: 1, row: 1, mine: true, refs: [{ label: "template plugin.py", path: "src/models/plugins/_template/plugin.py" }, { label: "template lesson.yaml", path: "src/models/plugins/_template/lesson.yaml" }, { label: "SNN example", path: "src/models/plugins/snn/plugin.py", symbol: "SNN" }] },
  { id: "registry", label: "Registry", sub: "auto-discovery + self-check", col: 1, row: 2, refs: [{ label: "discover", path: "src/models/registry.py", symbol: "discover" }, { label: "self_check", path: "src/models/registry.py", symbol: "self_check" }] },
  { id: "train", label: "Centralized trainer", sub: "epochs + early stopping", col: 2, row: 0, refs: [{ label: "fit_centralized", path: "src/training/trainer.py", symbol: "fit_centralized" }, { label: "train_one_epoch", path: "src/training/trainer.py", symbol: "train_one_epoch" }] },
  { id: "fl", label: "Federated engine", sub: "FedAvg / FedProx", col: 2, row: 1, refs: [{ label: "run_federated", path: "src/federated/engine.py", symbol: "run_federated" }, { label: "fedavg_aggregate", path: "src/federated/aggregation.py", symbol: "fedavg_aggregate" }, { label: "proximal_term", path: "src/federated/aggregation.py", symbol: "proximal_term" }] },
  { id: "pipe", label: "Run pipeline", sub: "train → evaluate → artifacts", col: 2, row: 2, refs: [{ label: "execute_run", path: "src/experiments/pipeline.py", symbol: "execute_run" }, { label: "evaluate_run", path: "src/experiments/pipeline.py", symbol: "evaluate_run" }] },
  { id: "metrics", label: "Metrics", sub: "Macro-F1, per subject", col: 2, row: 3, refs: [{ label: "compute_metrics", path: "src/evaluation/metrics.py", symbol: "compute_metrics" }] },
  { id: "site", label: "This website", sub: "FastAPI + React", col: 3, row: 1, refs: [{ label: "API", path: "server/main.py" }, { label: "lesson loader", path: "server/content.py", symbol: "load_content" }, { label: "visual registry", path: "web/src/visuals/registry.ts" }] },
  { id: "cli", label: "Training CLIs", sub: "train_centralized / federated", col: 3, row: 2, refs: [{ label: "CLI flags", path: "src/experiments/cli.py", symbol: "build_parser" }, { label: "launch", path: "src/experiments/launch.py", symbol: "main" }] },
];
const EDGES: [string, string][] = [["raw", "win"], ["win", "split"], ["split", "norm"], ["contract", "plugin"], ["plugin", "registry"], ["norm", "train"], ["norm", "fl"],
  ["registry", "train"], ["registry", "fl"], ["train", "pipe"], ["fl", "pipe"], ["pipe", "metrics"], ["pipe", "site"], ["cli", "pipe"]];

export default function CodeMap(_: VisualProps) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [open, setOpen] = useState<Node | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const narrow = w < 640;
  const cols = narrow ? 2 : 4;
  const bw = Math.min(200, (w - 20) / cols - 16), bh = 58;
  const pos = (n: Node) => {
    const c = narrow ? n.col % 2 : n.col, r = narrow ? n.row + (n.col >= 2 ? 4 : 0) : n.row;
    return { x: 10 + c * ((w - 20) / cols) + 8, y: 10 + r * (bh + 30) };
  };
  const rows = narrow ? 8 : 4;
  const H = 20 + rows * (bh + 30);
  const linked = (id: string) => hover && (hover === id || EDGES.some(([a, b]) => (a === hover && b === id) || (b === hover && a === id)));
  return (
    <div ref={ref}>
      <svg width={w} height={H} data-tour="map">
        {EDGES.map(([a, b]) => {
          const A = pos(NODES.find((n) => n.id === a)!), B = pos(NODES.find((n) => n.id === b)!);
          const on = hover === a || hover === b;
          const x1 = A.x + bw / 2, y1 = A.y + bh / 2, x2 = B.x + bw / 2, y2 = B.y + bh / 2;
          return <path key={a + b} d={`M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`} fill="none"
            stroke={on ? "var(--accent)" : "var(--border)"} strokeWidth={on ? 2.4 : 1.5} style={{ transition: "stroke .2s" }} />;
        })}
        {NODES.map((n) => {
          const p = pos(n);
          return (
            <motion.g key={n.id} data-tour={n.mine ? "plugin" : n.id === "site" ? "site" : undefined} style={{ cursor: "pointer" }}
              whileHover={{ scale: 1.03 }} onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover(null)} onClick={() => setOpen(n)}>
              <rect x={p.x} y={p.y} width={bw} height={bh} rx={12} fill={n.mine ? "var(--accent)" : "var(--bg-elev)"}
                stroke={linked(n.id) ? "var(--accent)" : "var(--border)"} strokeWidth={1.5} />
              <text x={p.x + 12} y={p.y + 24} fontSize={12.5} fontWeight={750} fill={n.mine ? "#fff" : "var(--text)"}>{n.label}</text>
              <text x={p.x + 12} y={p.y + 42} fontSize={10.5} fill={n.mine ? "rgba(255,255,255,.85)" : "var(--text-3)"}>{n.sub.length > bw / 6.2 ? n.sub.slice(0, Math.floor(bw / 6.2)) + "…" : n.sub}</text>
            </motion.g>
          );
        })}
      </svg>
      <div className="viz-note">Click any box to read its live source code. Highlighted: the only place you need to change to add a model.</div>
      {open && <CodeViewer refs={open.refs} title={open.label} onClose={() => setOpen(null)} />}
    </div>
  );
}

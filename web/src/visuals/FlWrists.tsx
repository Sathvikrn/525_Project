// Beginner · Federated learning in OUR project: each training person is one client with a watch. Every round the
// global model goes down to the wrists, each person's watch trains on their own movements, only weights come back,
// and the server averages them. The score curve is a REAL FedAvg run's validation Macro-F1, round by round.
import { motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import { RunInfo, useApi } from "../api";
import StickFigure from "../components/StickFigure";
import { modelName, useCatalog } from "./data";
import { LineChart, PlayControls, useInterval } from "./kit";
import { VisualProps } from "./types";

const PEOPLE = [
  { id: 3, act: "Walking" }, { id: 7, act: "Jogging" }, { id: 11, act: "Sitting" }, { id: 18, act: "Dribbling (Basketball)" },
  { id: 22, act: "Stairs" }, { id: 29, act: "Kicking (Soccer)" }, { id: 34, act: "Standing" },
];
const PHASES = [
  { t: "Server sends the global model to every watch", c: "var(--accent)" },
  { t: "Each watch trains on its owner's movements, privately", c: "var(--accent-2)" },
  { t: "Watches send back only their updated weights", c: "var(--warn)" },
  { t: "Server averages them (bigger datasets count more)", c: "var(--accent)" },
];
type Hist = { columns: string[]; rows: Record<string, number>[] };

export default function FlWrists({ tourTarget }: VisualProps) {
  const cat = useCatalog();
  const run: RunInfo | undefined = useMemo(() => {
    const fl = (cat.runs ?? []).filter((r) => r.method === "fedavg" && r.variant === "standard" && r.missingness === "full");
    return ["cnn_lstm", "cnn1d", "tcn", "snn"].map((m) => fl.find((r) => r.model === m && r.seed === 42)).find(Boolean);
  }, [cat.runs]);
  const hist = useApi<Hist>(run ? `/api/runs/${run.run_id}/history` : null);
  const rows = hist.data?.rows ?? [];
  const [playing, setPlaying] = useState(true);
  const [tick, setTick] = useState(0); // 4 phases per round
  const total = Math.max(rows.length, 1) * 4;
  useInterval(() => setTick((t) => (t + 1) % (total + 4)), 900, playing);
  useEffect(() => { setTick(0); }, [rows.length]);
  const round = Math.min(Math.floor(tick / 4) + 1, Math.max(rows.length, 1));
  const phase = tick % 4;
  const seen = rows.slice(0, round);
  const f1 = seen.length ? seen[seen.length - 1].val_macro_f1 : null;
  const mb = rows[0]?.comm_bytes ? rows[0].comm_bytes / 1e6 : null;
  const hl = (t: string) => (tourTarget === t ? "tour-hl" : "");

  return (
    <div className="flw">
      <div className="flw-stage">
        <div className={`flw-server ${hl("server")}`} data-tour="server">
          <motion.div className="flw-server-box" animate={{ scale: phase === 3 ? [1, 1.08, 1] : 1 }} transition={{ duration: .6 }}>
            🖥️ Server <span>global model · round {round}</span>
          </motion.div>
          <div className="flw-formula">{phase === 3 ? "w = Σ (nₖ / n) · wₖ" : "never sees any recording"}</div>
        </div>
        <div className={`flw-people ${hl("clients")}`} data-tour="clients">
          {PEOPLE.map((p, i) => (
            <div key={p.id} className="flw-person">
              <div className="flw-lane" data-tour={i === 0 ? "updates" : undefined}>
                {phase === 0 && <motion.span className="flw-pkt down" initial={{ top: 0, opacity: 0 }} animate={{ top: "85%", opacity: [0, 1, 1, 0] }} transition={{ duration: .85, delay: i * .03 }}>w</motion.span>}
                {phase === 2 && <motion.span className="flw-pkt up" initial={{ top: "85%", opacity: 0 }} animate={{ top: 0, opacity: [0, 1, 1, 0] }} transition={{ duration: .85, delay: i * .03 }}>Δw</motion.span>}
              </div>
              <StickFigure activity={p.act} size={62} running={phase === 1 || !playing} phase={i * .37}
                watch={{ acc: true, gyro: true }} color={phase === 1 ? "var(--accent-2)" : "var(--text)"} />
              <div className={`flw-lock ${hl("data")}`} data-tour={i === 0 ? "data" : undefined}>🔒 data stays</div>
              <div className="flw-name">Person {p.id}</div>
            </div>
          ))}
          <div className="flw-more">+ 28 more people</div>
        </div>
      </div>
      <div className="flw-phase" style={{ borderColor: PHASES[phase].c }}>
        <b style={{ color: PHASES[phase].c }}>{phase + 1}/4</b> {PHASES[phase].t}
      </div>
      <div className="flw-bottom">
        <div className={`flw-curve ${hl("round")}`} data-tour="round">
          {rows.length > 0 ? (
            <LineChart height={170} yMin={0} yMax={1} xMax={rows.length} xLabel="round" fmtY={(v) => `${Math.round(v * 100)}%`}
              series={[{ key: "f1", label: "validation Macro-F1", color: "var(--accent)", x: seen.map((r) => r.round), y: seen.map((r) => r.val_macro_f1) }]} />
          ) : <div className="viz-note">{cat.loading ? "Loading the real run…" : "No federated run found yet (train one with train_federated.py)."}</div>}
        </div>
        <div className="flw-stats">
          <div><span>{f1 != null ? `${(f1 * 100).toFixed(1)}%` : "–"}</span>score on unseen people</div>
          <div><span>35</span>people trained it</div>
          <div><span>0 bytes</span>of sensor data shared</div>
          {mb != null && <div><span>{mb.toFixed(1)} MB</span>of weights moved per round</div>}
          <PlayControls playing={playing} setPlaying={setPlaying} onReset={() => setTick(0)} />
          {run && <div className="viz-note">Real run: {modelName(cat.byId, run.model)}, FedAvg, seed {run.seed}</div>}
        </div>
      </div>
    </div>
  );
}

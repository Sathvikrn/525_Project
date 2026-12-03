// What-if · Missing clients / bad clients. Runs the transparent FL simulator (flsim.ts) round by round next to
// a "nothing went wrong" baseline. If real FL runs following the naming convention exist in artifacts/runs
// (variant dropout<pct> / badclients<k>), a "Real results" tab appears automatically.
import { useEffect, useMemo, useRef, useState } from "react";
import { useApi } from "../api";
import { BarChart, LineChart, PlayControls, Seg, Slider, useInView, useInterval, useWidth } from "./kit";
import { CENTERS, K, makeData, NC, predictProba, ROUNDS, simulate, SimConfig } from "./flsim";
import { VisualProps } from "./types";

const CLASS_COL = ["var(--c1)", "var(--c2)", "var(--c3)"];
const CLASS_NAME = ["class A", "class B", "class C"];
type RealRun = { run_id: string; model: string; method: string; variant: string; level: string; history: Record<string, number>[] };

function cssVar(n: string) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim() || "#888"; }

function DecisionMap({ model, data, size }: { model: number[][]; data: ReturnType<typeof makeData>; size: number }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = size * dpr; c.height = size * dpr;
    const ctx = c.getContext("2d")!;
    ctx.scale(dpr, dpr);
    const cols = [cssVar("--c1"), cssVar("--c2"), cssVar("--c3")];
    const R = 4, G = 46, cell = size / G;
    const toW = (px: number) => -R + (px / size) * 2 * R;
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
      const p = predictProba(model, toW((i + .5) * cell), -toW((j + .5) * cell));
      const k = p.indexOf(Math.max(...p));
      ctx.globalAlpha = .12 + .3 * (p[k] - 1 / NC) * 1.5;
      ctx.fillStyle = cols[k]; ctx.fillRect(i * cell, j * cell, cell + .5, cell + .5);
    }
    ctx.globalAlpha = .9;
    for (const p of data.test) {
      ctx.fillStyle = cols[p.c];
      ctx.beginPath(); ctx.arc(((p.x + R) / (2 * R)) * size, ((R - p.y) / (2 * R)) * size, 2.4, 0, 7); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }, [model, data, size]);
  return <canvas ref={cv} style={{ width: size, height: size, borderRadius: 12, display: "block", background: "var(--bg-sunk)" }} />;
}

export default function FlWhatIf({ scenario = "dropout", tourTarget }: VisualProps) {
  const isBad = scenario === "bad";
  const [ref, w] = useWidth<HTMLDivElement>();
  const inView = useInView(ref);
  const data = useMemo(() => makeData(5), []);
  const [cfg, setCfg] = useState<SimConfig>({ dropout: isBad ? 0 : .5, persistent: false, bad: isBad ? 2 : 0, attack: "scale", aggregator: "mean", seed: 3 });
  const [round, setRound] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [tab, setTab] = useState<"sim" | "real">("sim");
  const sim = useMemo(() => simulate(cfg, data), [cfg, data]);
  const base = useMemo(() => simulate({ ...cfg, dropout: 0, bad: 0, aggregator: "mean" }, data), [cfg.seed, data]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setRound(0); setPlaying(true); }, [cfg]);
  useInterval(() => setRound((r) => { if (r >= ROUNDS) { setPlaying(false); return r; } return r + 1; }), 380, playing && inView && !tourTarget && tab === "sim");

  const real = useApi<Record<string, RealRun[]>>("/api/fl-whatif");
  const realRuns = real.data?.[isBad ? "bad_clients" : "client_dropout"] ?? [];
  const set = (p: Partial<SimConfig>) => setCfg((c) => ({ ...c, ...p }));
  const mapSize = Math.min(300, w < 700 ? w - 4 : w * .4);
  const status = sim.status[round];

  return (
    <div ref={ref}>
      <div className="viz-controls">
        <Seg value={tab} onChange={setTab} options={[{ value: "sim", label: "🧪 Simulation" }, { value: "real", label: `Real results (${realRuns.length})` }]} />
        <span className={`badge ${tab === "sim" ? "sim" : "real"}`}>{tab === "sim" ? "simulated toy problem" : "trained on SIDDHA"}</span>
      </div>
      {tab === "real" ? (
        realRuns.length ? (
          <div>
            <LineChart height={280} yMin={0} yMax={1} xLabel="round" yLabel="validation Macro-F1"
              series={realRuns.map((r, i) => ({ key: r.run_id, label: `${r.model} ${r.variant}`, color: `var(--c${(i % 8) + 1})`,
                x: r.history.map((h) => h.round), y: r.history.map((h) => h.val_macro_f1) }))} />
            <div className="legend">{realRuns.map((r, i) => <span key={r.run_id}><i style={{ background: `var(--c${(i % 8) + 1})` }} />{r.model} · {r.method} · {r.variant}</span>)}</div>
          </div>
        ) : (
          <div className="callout info"><span className="ico">💡</span><div>
            No real {isBad ? "bad-client" : "client-dropout"} runs yet. Train federated runs with the variant tag
            <code>{isBad ? "badclients<k>" : "dropout<percent>"}</code> (see CONTENT_GUIDE.md); they appear here automatically.
          </div></div>
        )
      ) : (
        <>
          <PlayControls playing={playing} setPlaying={(b) => { if (b && round >= ROUNDS) setRound(0); setPlaying(b); }} onReset={() => setRound(0)}
            onStep={() => setRound((r) => Math.min(ROUNDS, r + 1))}>
            <span className="badge">round {round} / {ROUNDS}</span>
            <button className="btn sm ghost" onClick={() => set({ seed: cfg.seed + 1 })}>re-roll</button>
          </PlayControls>
          <div className="viz-controls" data-tour="settings">
            {!isBad ? (
              <>
                <div style={{ flex: 1, minWidth: 200 }}><Slider label="chance a client misses a round" value={cfg.dropout} min={0} max={.9} step={.05} onChange={(v) => set({ dropout: v })} fmt={(v) => `${Math.round(v * 100)}%`} /></div>
                <Seg value={cfg.persistent ? "p" : "r"} onChange={(v) => set({ persistent: v === "p" })}
                  options={[{ value: "r", label: "random clients drop" }, { value: "p", label: "the same (class C) clients drop" }]} />
              </>
            ) : (
              <>
                <div style={{ flex: 1, minWidth: 180 }}><Slider label="malicious clients" value={cfg.bad} min={0} max={4} step={1} onChange={(v) => set({ bad: v })} fmt={(v) => `${v} of ${K}`} /></div>
                <Seg value={cfg.attack} onChange={(v) => set({ attack: v })} options={[{ value: "scale", label: "send reversed, ×4 updates" }, { value: "flip", label: "train on wrong labels" }]} />
                <div data-tour="aggregator"><Seg value={cfg.aggregator} onChange={(v) => set({ aggregator: v })} options={[{ value: "mean", label: "FedAvg (mean)" }, { value: "median", label: "robust median" }]} /></div>
              </>
            )}
          </div>
          <div data-tour="clients" style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 14 }}>
            {status.map((s, k) => (
              <div key={k} title={`client ${k + 1}: ${s}, mostly ${CLASS_NAME[k % NC]}`} style={{
                width: 46, padding: "6px 0", borderRadius: 10, textAlign: "center", fontSize: 11, fontWeight: 700,
                border: `2px solid ${s === "malicious" ? "var(--bad)" : s === "offline" ? "var(--border)" : "var(--good)"}`,
                opacity: s === "offline" ? .35 : 1, background: "var(--bg-elev)", transition: "opacity .3s, border-color .3s",
              }}>
                <div style={{ fontSize: 15 }}>{s === "malicious" ? "😈" : s === "offline" ? "💤" : "⌚"}</div>
                <span style={{ color: CLASS_COL[k % NC] }}>●</span> {k + 1}
              </div>
            ))}
          </div>
          <div style={{ display: "flex", gap: 18, flexWrap: "wrap" }}>
            <div data-tour="map">
              <DecisionMap model={sim.models[round]} data={data} size={mapSize} />
              <div className="viz-note" style={{ marginTop: 4 }}>shaded = what the global model predicts; dots = test points</div>
            </div>
            <div style={{ flex: 1, minWidth: 260 }}>
              <div data-tour="curve">
                <LineChart height={190} yMin={0} yMax={1} xMax={ROUNDS} xLabel="round" yLabel="test accuracy" series={[
                  { key: "base", label: "baseline", color: "var(--text-3)", y: base.acc.slice(0, round + 1), dashed: true },
                  { key: "sim", label: "this scenario", color: isBad ? "var(--bad)" : "var(--accent)", y: sim.acc.slice(0, round + 1), width: 2.8 },
                ]} />
                <div className="legend"><span><i style={{ background: "var(--text-3)" }} />no problems (baseline)</span><span><i style={{ background: isBad ? "var(--bad)" : "var(--accent)" }} />this scenario · {(sim.acc[round] * 100).toFixed(0)}%</span></div>
              </div>
              <div data-tour="perclass" style={{ marginTop: 6 }}>
                <BarChart height={150} categories={CLASS_NAME} yMax={1} fmt={(v) => `${Math.round(v * 100)}%`}
                  series={[{ key: "pc", label: "per-class accuracy", color: "var(--accent)", colors: CLASS_COL, values: sim.perClass[round] }]} />
              </div>
            </div>
          </div>
          <p className="viz-note" style={{ marginTop: 6 }}>Toy setup: {K} clients, each holding mostly one of 3 classes (non-IID), centres {CENTERS.map((c) => `(${c.join(", ")})`).join(" ")}; softmax regression, 3 local epochs per round.</p>
        </>
      )}
    </div>
  );
}

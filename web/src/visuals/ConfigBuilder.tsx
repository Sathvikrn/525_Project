// Advanced · Build your own experiment. Choose a model, change its hyper-parameters and the training setup,
// and get the exact command to run on your machine (plus the predicted run id). Nothing trains in the browser.
import { useEffect, useMemo, useState } from "react";
import { api, ModelInfo, STATIC } from "../api";
import { fmtNum, useCatalog } from "./data";
import { CopyIcon } from "../components/Icons";
import { ErrorNote, Loading, Seg } from "./kit";
import { VisualProps } from "./types";

type Defaults = { training: Record<string, number | string | boolean>; federated: Record<string, number> };
type CmdOut = { command: string; run_id: string; variant: string; evaluate: string; changed_hparams: Record<string, unknown>; already_trained: boolean };

function HpField({ name, value, def, onChange }: { name: string; value: unknown; def: unknown; onChange: (v: unknown) => void }) {
  const changed = JSON.stringify(value) !== JSON.stringify(def);
  const label = <span>{name}{changed && <span style={{ color: "var(--accent)" }}> • changed</span>}</span>;
  if (typeof def === "boolean") return (
    <label className="field">{label}<select value={String(value)} onChange={(e) => onChange(e.target.value === "true")}><option>true</option><option>false</option></select></label>
  );
  if (typeof def === "number") return (
    <label className="field">{label}<input type="number" step="any" value={String(value)} onChange={(e) => onChange(e.target.value === "" ? def : Number(e.target.value))} /></label>
  );
  if (Array.isArray(def)) return (
    <label className="field">{label}<input type="text" value={(value as unknown[]).join(", ")}
      onChange={(e) => { const arr = e.target.value.split(",").map((s) => s.trim()).filter(Boolean).map(Number); if (arr.every(Number.isFinite)) onChange(arr); }} /></label>
  );
  return <label className="field">{label}<input type="text" value={String(value)} onChange={(e) => onChange(e.target.value)} /></label>;
}

export default function ConfigBuilder(_: VisualProps) {
  const cat = useCatalog();
  const installed = (cat.models ?? []).filter((m) => m.status === "ok");
  const [model, setModel] = useState<string | null>(null);
  const mi: ModelInfo | undefined = installed.find((m) => m.id === (model ?? installed[0]?.id));
  const [hp, setHp] = useState<Record<string, unknown>>({});
  const [defs, setDefs] = useState<Defaults | null>(null);
  const [method, setMethod] = useState("centralized");
  const [clients, setClients] = useState(35);
  const [miss, setMiss] = useState("full");
  const [seed, setSeed] = useState(42);
  const [t, setT] = useState<Record<string, number | string>>({});
  const [out, setOut] = useState<CmdOut | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);

  useEffect(() => {
    if (!mi) return;
    setHp({ ...mi.hparams });
    api<Defaults>(`/api/training-defaults/${mi.id}`).then((d) => {
      setDefs(d);
      setT({ lr: d.training.lr as number, batch_size: d.training.batch_size as number, optimizer: d.training.optimizer as string, weight_decay: d.training.weight_decay as number,
        modality_dropout: d.training.modality_dropout as number,
        epochs: d.training.max_epochs as number, patience: d.training.patience as number, rounds: d.federated.rounds, local_epochs: d.federated.local_epochs, mu: d.federated.mu, client_fraction: d.federated.client_fraction });
    });
  }, [mi?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const body = useMemo(() => mi && defs ? {
    model: mi.id, method, clients, missingness: miss, seed, hparams: hp,
    lr: t.lr, batch_size: t.batch_size, optimizer: t.optimizer, weight_decay: t.weight_decay, modality_dropout: t.modality_dropout,
    ...(method === "centralized" ? { epochs: t.epochs, patience: t.patience } : { rounds: t.rounds, local_epochs: t.local_epochs, client_fraction: t.client_fraction, ...(method === "fedprox" ? { mu: t.mu } : {}) }),
  } : null, [mi, defs, method, clients, miss, seed, hp, t]);

  useEffect(() => {
    if (!body) return;
    const id = window.setTimeout(() => api<CmdOut>("/api/command", body).then((o) => { setOut(o); setErr(null); }, (e) => setErr(String(e.message ?? e))), 250);
    return () => window.clearTimeout(id);
  }, [body]);

  if (cat.error) return <ErrorNote error={cat.error} />;
  if (cat.loading || !mi) return <Loading what="models" />;
  const prior = (cat.runs ?? []).filter((r) => r.model === mi.id && r.method === method && r.profile?.train_seconds);
  const avgSec = prior.length ? prior.reduce((a, r) => a + (r.profile!.train_seconds ?? 0), 0) / prior.length : null;
  const num = (k: string, label: string, step = "any") => (
    <label className="field" key={k}>{label}<input type="number" step={step} value={String(t[k] ?? "")} onChange={(e) => setT({ ...t, [k]: Number(e.target.value) })} /></label>
  );
  const copy = (s: string, key: string) => { navigator.clipboard?.writeText(s); setCopied(key); setTimeout(() => setCopied(null), 1200); };
  const grid = { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(130px, 1fr))", gap: 12, marginBottom: 18 } as const;
  return (
    <div className="cb-grid">
      <div>
      <h4 style={{ margin: "0 0 8px" }}>1 · Model</h4>
      <div className="viz-controls" data-tour="model">
        <Seg value={mi.id} onChange={(v) => setModel(v)} options={installed.map((m) => ({ value: m.id, label: m.name }))} />
        <span className="viz-note">{mi.description} · {fmtNum(mi.n_parameters)} parameters</span>
      </div>
      <h4 style={{ margin: "0 0 8px" }}>2 · Hyper-parameters <span className="viz-note">(from the plug-in's DEFAULT_HPARAMS)</span></h4>
      <div style={grid} data-tour="hparams">
        {Object.entries(mi.hparams).map(([k, def]) => <HpField key={k} name={k} value={hp[k] ?? def} def={def} onChange={(v) => setHp({ ...hp, [k]: v })} />)}
      </div>
      <h4 style={{ margin: "0 0 8px" }}>3 · Training setup</h4>
      <div className="viz-controls" data-tour="setup">
        <Seg value={method} onChange={setMethod} options={[{ value: "centralized", label: "Centralized" }, { value: "fedavg", label: "FedAvg" }, { value: "fedprox", label: "FedProx" }]} />
        <label className="field">Clients / subjects<select value={clients} onChange={(e) => setClients(Number(e.target.value))}>{(cat.constants?.client_counts ?? [35]).map((c) => <option key={c}>{c}</option>)}</select></label>
        <label className="field">Client sensors<select value={miss} onChange={(e) => setMiss(e.target.value)}><option value="full">full (all sensors)</option><option value="mixed">mixed (some lack a sensor)</option></select></label>
        <label className="field">Seed<input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 90 }} /></label>
      </div>
      <div style={grid}>
        {num("lr", "learning rate")}{num("batch_size", "batch size", "1")}
        <label className="field">optimizer<select value={String(t.optimizer ?? "adam")} onChange={(e) => setT({ ...t, optimizer: e.target.value })}><option>adam</option><option>adamw</option><option>sgd</option></select></label>
        {num("weight_decay", "weight decay")}
        {num("modality_dropout", "modality dropout (0 = off)")}
        {method === "centralized" ? <>{num("epochs", "max epochs", "1")}{num("patience", "early-stop patience", "1")}</>
          : <>{num("rounds", "FL rounds", "1")}{num("local_epochs", "local epochs", "1")}{num("client_fraction", "client fraction")}{method === "fedprox" && num("mu", "FedProx μ")}</>}
      </div>
      </div>
      <div>
      <h4 style={{ margin: "0 0 8px" }}>4 · Run it on your machine</h4>
      {err && <ErrorNote error={err} />}
      {out && (
        <div data-tour="command">
          <div className="cmd" style={{ paddingRight: 96 }}>{out.command}
            <button className="btn sm" style={{ position: "absolute", top: 8, right: 8 }} onClick={() => copy(out.command, "c")}><CopyIcon size={13} /> {copied === "c" ? "Copied" : "Copy"}</button>
          </div>
          <div className="viz-stats" style={{ marginTop: 12 }}>
            <div className="viz-stat"><span className="v" style={{ fontSize: "1rem", fontFamily: "var(--mono)" }}>{out.run_id}</span><span className="l">run id (results folder in artifacts/runs/)</span></div>
          </div>
          {out.already_trained && <div className="callout tip" style={{ marginBottom: 10 }}><span className="ico">✅</span><div>Already trained: it's in the Comparison pages, and the CLI skips it unless you add <code>--overwrite</code>.</div></div>}
          {out.variant !== "standard" && <div className="callout info" style={{ marginBottom: 10 }}><span className="ico">💡</span><div>Because you changed settings, the run gets its own variant tag <code>{out.variant}</code>, so it never overwrites the fair baseline. Non-standard variants are kept out of the fair architecture comparison.</div></div>}
          <div className="callout warning"><span className="ico">⏱️</span><div>
            {avgSec ? <>Previous {mi.name} {method === "centralized" ? "centralized" : method === "fedavg" ? "FedAvg" : "FedProx"} runs took about <b>{(avgSec / 60).toFixed(0)} min</b> each on a laptop CPU. </> : "Training takes a while. "}
            Robustness results are computed when it finishes (or run <code>{out.evaluate}</code>); {STATIC ? <>open your own copy of the site (<code>python run_site.py</code>)</> : "refresh this site"} to see your run in the Comparison pages.
          </div></div>
        </div>
      )}
      </div>
    </div>
  );
}

// The hosted version of the site has no Python server. It answers the same /api requests from files that
// scripts/export_static.py saved ahead of time with the trained checkpoints (layout: see that script).
// Used only by `npm run build:static`; `python run_site.py` still talks to server/data_api.py.
import type { Defaults } from "./command";
import { buildCommand, CommandBody } from "./command";
import type { ModelInfo, RunInfo } from "./api";

type Manifest = {
  windows: Record<string, number[]>; runs: Record<string, string[]>; sensors: string[]; norm: { mean: number[]; std: number[] };
  internals: { runs: string[]; windows: number[]; position: number; method: string; seed: number };
};
type WindowIndex = { subjects: { subject: number; activities: Record<string, number[]> }[] };
type InferBody = { run_id: string; idx: number; available: string[]; payload?: boolean };

const BASE = `${import.meta.env.BASE_URL}data/`;
const T = 100, C = 6, K = 7; // time steps, channels, activities

const kept = new Map<string, Promise<unknown>>();
function load<R>(file: string, read: (r: Response) => Promise<R>): Promise<R> {
  let p = kept.get(file) as Promise<R> | undefined;
  if (!p) {
    p = fetch(BASE + file).then((r) => {
      // Some hosts answer a missing file with the home page instead of a 404.
      if (!r.ok || (r.headers.get("content-type") ?? "").includes("text/html")) throw new Error(`Saved data not found: ${file}`);
      return read(r);
    });
    p.catch(() => kept.delete(file));
    kept.set(file, p);
  }
  return p;
}
const json = <R,>(file: string) => load<R>(file, (r) => r.json());
// Files are little-endian, like every device that runs a current browser.
const floats = (file: string) => load(file, (r) => r.arrayBuffer().then((b) => new Float32Array(b)));

async function locate(idx: number) {
  const m = await json<Manifest>("manifest.json");
  for (const [subject, ids] of Object.entries(m.windows)) {
    const at = ids.indexOf(idx);
    if (at >= 0) return { m, subject, at, n: ids.length };
  }
  throw new Error("window index out of range");
}

async function truth(idx: number) {
  const [w, c] = await Promise.all([json<WindowIndex>("windows.json"), json<{ activities: string[]; channels: string[] }>("constants.json")]);
  for (const s of w.subjects) for (const [a, ids] of Object.entries(s.activities)) {
    if (ids.includes(idx)) return { activity: a, activity_idx: c.activities.indexOf(a), activities: c.activities, channels: c.channels };
  }
  throw new Error("window index out of range");
}

async function signalWindow(idx: number) {
  const [{ m, subject, at }, t] = await Promise.all([locate(idx), truth(idx)]);
  const x = await floats(`signals/${subject}.f32`);
  const raw: number[][] = [], normalized: number[][] = [];
  for (let c = 0; c < C; c++) {
    const mean = Math.fround(m.norm.mean[c]), std = Math.fround(m.norm.std[c]);
    const row = Array.from({ length: T }, (_, i) => x[(at * T + i) * C + c]);
    raw.push(row);
    normalized.push(row.map((v) => Math.fround(Math.fround(v - mean) / std))); // same float32 steps as normalize()
  }
  return { idx, subject: Number(subject), activity: t.activity, activity_idx: t.activity_idx, raw, normalized, channels: t.channels };
}

type Packed = { z8?: { rows: number; cols: number; scale: number; b64: string }; bits?: { rows: number; cols: number; b64: string }; [k: string]: unknown };
function unpack({ z8, bits, ...item }: Packed) {
  const bytes = (b64: string) => Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
  const grid = (rows: number, cols: number, at: (i: number) => number) =>
    Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => at(r * cols + c)));
  if (z8) { const b = new Int8Array(bytes(z8.b64).buffer); item.z = grid(z8.rows, z8.cols, (i) => (b[i] / 127) * z8.scale); }
  if (bits) { const b = bytes(bits.b64); item.spikes = grid(bits.rows, bits.cols, (i) => (b[i >> 3] >> (7 - (i & 7))) & 1); }
  return item;
}

async function infer({ run_id, idx, available, payload }: InferBody) {
  const [{ m, subject, at, n }, t] = await Promise.all([locate(idx), truth(idx)]);
  const key = [...available].sort().join("+") || "none";
  const s = m.sensors.indexOf(key);
  const method = Object.keys(m.runs).find((k) => m.runs[k].includes(run_id));
  if (!method || s < 0) throw new Error(`run '${run_id}' not found`);
  const p = await floats(`preds/${subject}_${method}.f32`);
  const start = ((m.runs[method].indexOf(run_id) * m.sensors.length + s) * n + at) * K;
  const probs = Array.from(p.subarray(start, start + K));
  let inside: Record<string, unknown> | null = null;
  if (payload && m.internals.runs.includes(run_id) && m.internals.windows.includes(idx)) {
    const d = await json<Record<string, Packed>>(`internals/${run_id}/${idx}_${key}.json`);
    inside = Object.fromEntries(Object.entries(d).map(([k, v]) => [k, unpack(v)]));
  }
  return { probs, pred: probs.indexOf(Math.max(...probs)), true: t.activity_idx, activities: t.activities, payload: inside };
}

async function command(body: CommandBody) {
  const [models, runs, defaults] = await Promise.all([
    json<ModelInfo[]>("models.json"), json<RunInfo[]>("runs.json"), json<Defaults>(`training-defaults/${body.model}.json`)]);
  return buildCommand(body, models.find((m) => m.id === body.model)?.hparams ?? {}, defaults, runs.map((r) => r.run_id));
}

/** Must match source_key() in scripts/export_static.py. */
export function sourceKey(path: string, symbol: string | null) {
  return (symbol ? `${path}--${symbol}` : path).replace(/[^A-Za-z0-9._-]/g, "_") + ".json";
}

export async function staticApi(url: string, body?: unknown): Promise<unknown> {
  const u = new URL(url, "http://site");
  const path = u.pathname.replace(/^\/api\//, "");
  if (path === "infer") return infer(body as InferBody);
  if (path === "command") return command(body as CommandBody);
  if (path === "source") return json(`source/${sourceKey(u.searchParams.get("path") ?? "", u.searchParams.get("symbol"))}`);
  const w = path.match(/^windows\/(\d+)$/);
  if (w) return signalWindow(Number(w[1]));
  return json(`${path}.json`);
}

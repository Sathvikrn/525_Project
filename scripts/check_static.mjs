// Checks that the hosted version (saved files) gives the same answers as the real server.
//   python run_site.py --port 8011 --no-browser          (in another terminal)
//   node scripts/check_static.mjs http://127.0.0.1:8011 [number of random predictions]
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const server = process.argv[2] ?? "http://127.0.0.1:8000";
const N = Number(process.argv[3] ?? 1500);
const esbuild = createRequire(path.join(root, "web", "package.json"))("esbuild");
const built = await esbuild.build({ stdin: { contents: 'export * from "./staticApi"; export * from "./command";', resolveDir: path.join(root, "web/src"), loader: "ts" },
  bundle: true, write: false, format: "esm", define: { "import.meta.env.BASE_URL": '"/"', "import.meta.env.MODE": '"static"' } });
const { staticApi } = await import("data:text/javascript;base64," + Buffer.from(built.outputFiles[0].text).toString("base64"));

const realFetch = globalThis.fetch;
globalThis.fetch = async (u) => {
  try { return new Response(await readFile(path.join(root, "site_static", u)), { headers: { "content-type": "application/octet-stream" } }); }
  catch { return new Response("", { status: 404 }); }
};
async function live(url, body) {
  const r = await realFetch(server + url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const j = await r.json();
  if (!r.ok) throw new Error(JSON.stringify(j.detail));
  return j;
}
let seed = 7;
const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
const pick = (a) => a[Math.floor(rnd() * a.length)];
let bad = 0;
const fail = (what, a, b) => { if (bad++ < 12) console.log("MISMATCH", what, "\n  saved ", JSON.stringify(a)?.slice(0, 400), "\n  server", JSON.stringify(b)?.slice(0, 400)); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// 1. JSON endpoints
const runs = await live("/api/runs"), windows = await live("/api/windows"), models = await live("/api/models");
const urls = ["site", "journey", "constants", "models", "runs", "results", "windows", "fl-whatif"].map((n) => `/api/${n}`);
for (const s of (await live("/api/journey")).sections) for (const p of s.pages) urls.push(`/api/pages/${p.id}`);
for (const m of models) urls.push(`/api/training-defaults/${m.id}`);
for (const r of runs) { urls.push(`/api/runs/${r.run_id}/history`, `/api/runs/${r.run_id}/metrics`); if (r.has_embeddings) urls.push(`/api/runs/${r.run_id}/embeddings?max_points=900`); }
for (const u of urls) { const [a, b] = [await staticApi(u), await live(u)]; if (!same(a, b)) fail(u, a, b); }
console.log(`${urls.length} data files compared`);

// 2. Signals and predictions: random window x run x sensors
const ids = windows.subjects.flatMap((s) => Object.values(s.activities).flat());
let worst = 0, top = 0;
for (let i = 0; i < 150; i++) { const u = `/api/windows/${pick(ids)}`; const [a, b] = [await staticApi(u), await live(u)]; if (!same(a, b)) fail(u, a, b); }
console.log("150 random recordings compared");
const SENSORS = [[], ["watch_acc"], ["watch_gyro"], ["watch_acc", "watch_gyro"]];
const perModel = {};
for (let i = 0; i < N; i++) {
  const r = runs[i % runs.length], body = { run_id: r.run_id, idx: pick(ids), available: pick(SENSORS) };
  const [a, b] = [await staticApi("/api/infer", body), await live("/api/infer", body)];
  const d = Math.max(...a.probs.map((p, k) => Math.abs(p - b.probs[k])));
  worst = Math.max(worst, d); perModel[r.model] = Math.max(perModel[r.model] ?? 0, d);
  if (a.pred !== b.pred) top++;
  if (d > 1e-4 || a.pred !== b.pred || a.true !== b.true) fail(JSON.stringify(body), a.probs, b.probs);
}
console.log(`${N} random predictions compared: ${top} different answers, largest probability difference ${worst.toExponential(1)}`, perModel);

// 3. Look inside the model
const man = JSON.parse(await readFile(path.join(root, "site_static/data/manifest.json"), "utf8"));
let panels = 0;
for (let i = 0; i < 60; i++) {
  const body = { run_id: man.internals.runs[i % man.internals.runs.length], idx: pick(man.internals.windows), available: pick(SENSORS), payload: true };
  const [a, b] = [await staticApi("/api/infer", body), await live("/api/infer", body)];
  if (!a.payload || !same(Object.keys(a.payload), Object.keys(b.payload))) { fail("panels", Object.keys(a.payload ?? {}), Object.keys(b.payload)); continue; }
  for (const [k, v] of Object.entries(b.payload)) for (const f of ["z", "y", "spikes", "values"]) if (v[f]) {
    const x = a.payload[k][f].flat(), y = v[f].flat(), m = Math.max(...y.map(Math.abs)) || 1;
    panels++;
    if (x.length !== y.length || Math.max(...x.map((p, j) => Math.abs(p - y[j]))) > (f === "spikes" ? 0 : m * 0.0045)) fail(`${k}.${f}`, x.slice(0, 5), y.slice(0, 5));
  }
}
console.log(`${panels} inside-the-model panels compared`);

// 4. Command builder: random settings
let cmds = 0;
for (let i = 0; i < 600; i++) {
  const m = pick(models), d = await live(`/api/training-defaults/${m.id}`), method = pick(["centralized", "fedavg", "fedprox"]), t = d.training, f = d.federated;
  const may = (v, alts) => (rnd() < 0.25 ? pick(alts) : v);
  const hp = { ...m.hparams };
  for (const [k, v] of Object.entries(hp)) if (rnd() < 0.2) hp[k] = typeof v === "boolean" ? !v : typeof v === "number" ? pick([v * 2, 0.95, 1, 1e-5, 1.5, 64, 0.1 + 0.2]) : Array.isArray(v) ? [...v, 32] : `${v} x`;
  const body = { model: m.id, method, clients: pick([35, 10, 20]), missingness: pick(["full", "mixed"]), seed: pick([42, 43, 7]), hparams: hp,
    lr: may(t.lr, [1e-5, 3e-4, 1, 0.01, 0.00025, 1e-7]), batch_size: may(t.batch_size, [32, 128]), optimizer: may(t.optimizer, ["sgd", "adamw"]),
    weight_decay: may(t.weight_decay, [0, 1e-4, 0.00001, 2]), modality_dropout: may(t.modality_dropout, [0.3, 0, 0.125, 1, 1 / 3, 1e-5]),
    ...(method === "centralized" ? { epochs: may(t.max_epochs, [5, 80]), patience: may(t.patience, [3]) }
      : { rounds: may(f.rounds, [10]), local_epochs: may(f.local_epochs, [1]), client_fraction: may(f.client_fraction, [0.5, 1]), ...(method === "fedprox" ? { mu: may(f.mu, [0.1, 1, 0]) } : {}) }) };
  const [a, b] = [await staticApi("/api/command", body), await live("/api/command", body)];
  cmds++;
  if (!same(a, b)) fail("command " + JSON.stringify(body), a, b);
}
console.log(`${cmds} random training commands compared`);
console.log(bad ? `FAILED: ${bad} mismatches` : "OK: the hosted version matches the server");
process.exit(bad ? 1 : 0);

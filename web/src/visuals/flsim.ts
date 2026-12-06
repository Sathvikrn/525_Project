// A tiny, fully transparent federated-learning simulator used by the What-if pages (clearly labelled as a
// simulation). 10 clients hold non-IID 2-D data from 3 classes; the model is softmax regression; the server
// runs FedAvg (data-weighted mean) or a robust coordinate-wise median.
import { gauss, rng } from "./kit";

export const NC = 3;          // classes
export const K = 10;          // clients
export const ROUNDS = 30;
export const CENTERS = [[-1.6, -1.0], [1.6, -1.0], [0, 1.7]];

export type Pt = { x: number; y: number; c: number };
export type Model = number[][];      // [NC][3]  (w_x, w_y, bias)
export type Status = "online" | "offline" | "malicious";
export type SimConfig = {
  dropout: number;                    // probability a client misses a round
  persistent: boolean;                // the SAME clients are always missing (those holding class 2)
  bad: number;                        // number of malicious clients
  attack: "flip" | "scale";
  aggregator: "mean" | "median";
  seed: number;
};
export type SimResult = { models: Model[]; acc: number[]; perClass: number[][]; status: Status[][] };

function sample(r: () => number, c: number): Pt {
  return { x: CENTERS[c][0] + .85 * gauss(r), y: CENTERS[c][1] + .85 * gauss(r), c };
}

export function makeData(seed = 5) {
  const r = rng(seed);
  // client k is dominated by class k % 3 (75 %), sizes vary
  const clients: Pt[][] = Array.from({ length: K }, (_, k) => {
    const n = 40 + Math.floor(r() * 50);
    return Array.from({ length: n }, () => sample(r, r() < .75 ? k % NC : Math.floor(r() * NC)));
  });
  const test: Pt[] = Array.from({ length: 240 }, (_, i) => sample(r, i % NC));
  return { clients, test };
}

export function predictProba(W: Model, x: number, y: number): number[] {
  const z = W.map((w) => w[0] * x + w[1] * y + w[2]);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
const argmax = (a: number[]) => a.indexOf(Math.max(...a));

function localTrain(W: Model, data: Pt[], flip: boolean, epochs = 3, lr = .35): Model {
  const w = W.map((r) => [...r]);
  for (let e = 0; e < epochs; e++) {
    const g = w.map(() => [0, 0, 0]);
    for (const p of data) {
      const label = flip ? (p.c + 1) % NC : p.c;
      const pr = predictProba(w, p.x, p.y);
      for (let c = 0; c < NC; c++) {
        const d = pr[c] - (c === label ? 1 : 0);
        g[c][0] += d * p.x; g[c][1] += d * p.y; g[c][2] += d;
      }
    }
    for (let c = 0; c < NC; c++) for (let j = 0; j < 3; j++) w[c][j] -= (lr * g[c][j]) / data.length;
  }
  return w;
}

function median(a: number[]) { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }

export function evaluate(W: Model, test: Pt[]) {
  const correct = Array(NC).fill(0), total = Array(NC).fill(0);
  for (const p of test) { total[p.c]++; if (argmax(predictProba(W, p.x, p.y)) === p.c) correct[p.c]++; }
  return { acc: correct.reduce((a, b) => a + b, 0) / test.length, perClass: correct.map((c, i) => c / total[i]) };
}

export function simulate(cfg: SimConfig, data = makeData()): SimResult {
  const r = rng(cfg.seed);
  let W: Model = Array.from({ length: NC }, () => [0, 0, 0]);
  const malicious = new Set(Array.from({ length: cfg.bad }, (_, i) => (i * 3 + 1) % K));
  const out: SimResult = { models: [W], acc: [], perClass: [], status: [] };
  const ev0 = evaluate(W, data.test);
  out.acc.push(ev0.acc); out.perClass.push(ev0.perClass); out.status.push(Array(K).fill("online"));
  for (let t = 0; t < ROUNDS; t++) {
    const status: Status[] = Array.from({ length: K }, (_, k) => {
      if (malicious.has(k)) return "malicious";
      const off = cfg.persistent ? (k % NC === 2 && cfg.dropout > 0 && r() < Math.min(1, cfg.dropout * 1.6)) : r() < cfg.dropout;
      return off ? "offline" : "online";
    });
    const updates: { w: Model; n: number }[] = [];
    status.forEach((s, k) => {
      if (s === "offline") return;
      let w = localTrain(W, data.clients[k], s === "malicious" && cfg.attack === "flip");
      if (s === "malicious" && cfg.attack === "scale") w = W.map((row, c) => row.map((v, j) => v - 4 * (w[c][j] - v)));
      updates.push({ w, n: data.clients[k].length });
    });
    if (updates.length) {
      const total = updates.reduce((a, u) => a + u.n, 0);
      W = W.map((row, c) => row.map((_, j) => cfg.aggregator === "median"
        ? median(updates.map((u) => u.w[c][j]))
        : updates.reduce((a, u) => a + (u.n / total) * u.w[c][j], 0)));
    }
    const ev = evaluate(W, data.test);
    out.models.push(W); out.acc.push(ev.acc); out.perClass.push(ev.perClass); out.status.push(status);
  }
  return out;
}

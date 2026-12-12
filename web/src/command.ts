// Builds the training command in the browser for the hosted site. It mirrors command() in server/data_api.py
// (scripts/check_static.mjs compares the two), including how Python writes numbers, because the run id contains
// a hash of the changed settings.
export type Defaults = { training: Record<string, number | string | boolean>; federated: Record<string, number> };
export type CommandBody = {
  model: string; method: string; clients: number; missingness: string; seed: number; hparams: Record<string, unknown>;
  lr?: number; batch_size?: number; optimizer?: string; weight_decay?: number; modality_dropout?: number;
  epochs?: number; patience?: number; rounds?: number; local_epochs?: number; client_fraction?: number; mu?: number;
};

/** A number the way Python prints it. `float` = the field is a decimal in Python, so 1 prints as 1.0. */
export function pyNumber(v: number, float: boolean): string {
  if (Number.isInteger(v) && !float) return String(v);
  if (v === 0) return Object.is(v, -0) ? "-0.0" : "0.0";
  const [mant, e] = v.toExponential().split("e");
  const exp = Number(e);
  if (exp < -4 || exp >= 16) return `${mant}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
  if (Number.isInteger(v)) return `${v}.0`;
  const digits = mant.replace(/[-.]/g, "");
  const sign = v < 0 ? "-" : "";
  return exp < 0 ? `${sign}0.${"0".repeat(-exp - 1)}${digits}` : `${sign}${digits.slice(0, exp + 1)}.${digits.slice(exp + 1)}`;
}

/** Python's f"{v:g}". */
function pyG(v: number): string {
  if (v === 0) return "0";
  const [mant, e] = v.toExponential(5).split("e");
  const exp = Number(e);
  const trim = (s: string) => (s.includes(".") ? s.replace(/\.?0+$/, "") : s);
  if (exp < -4 || exp >= 6) return `${trim(mant)}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
  return trim(v.toFixed(5 - exp));
}

/** json.dumps(v, sort_keys=True). */
function pyJson(v: unknown, float = false): string {
  if (typeof v === "number") return pyNumber(v, float);
  if (typeof v === "string") return JSON.stringify(v).replace(/[\u007f-￿]/g, (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
  if (Array.isArray(v)) return `[${v.map((x) => pyJson(x)).join(", ")}]`;
  return v == null ? "null" : String(v);
}

function pyStr(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(pyStr).join(",")}]`;
  return typeof v === "number" ? pyNumber(v, false) : String(v);
}

const quote = (s: string) => (s === "" ? "''" : /[^\w@%+=:,./-]/.test(s) ? `'${s.replace(/'/g, `'"'"'`)}'` : s);

async function tag(entries: [string, string][]): Promise<string> {
  const text = `{${[...entries].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([k, v]) => `${JSON.stringify(k)}: ${v}`).join(", ")}}`;
  const hash = await crypto.subtle.digest("SHA-1", new TextEncoder().encode(text));
  return [...new Uint8Array(hash)].map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 6);
}

const FLOATS = new Set(["--lr", "--weight-decay", "--modality-dropout", "--client-fraction", "--mu"]);

export async function buildCommand(b: CommandBody, hparams: Record<string, unknown>, d: Defaults, trained: string[]) {
  const same = (x: unknown, y: unknown) => JSON.stringify(x) === JSON.stringify(y);
  const changed = Object.entries(b.hparams).filter(([k, v]) => !same(hparams[k], v));
  const central = b.method === "centralized";
  const flags: [string, number | string | undefined][] = [["--lr", b.lr], ["--batch-size", b.batch_size], ["--optimizer", b.optimizer],
    ["--weight-decay", b.weight_decay], ["--modality-dropout", b.modality_dropout],
    ...(central ? [["--epochs", b.epochs], ["--patience", b.patience]] as [string, number | undefined][]
      : [["--rounds", b.rounds], ["--local-epochs", b.local_epochs], ["--client-fraction", b.client_fraction]] as [string, number | undefined][])];
  if (b.method === "fedprox") flags.push(["--mu", b.mu ?? 0.01]);
  for (const [f, v] of [["--clients", b.clients], ["--seed", b.seed], ...flags] as [string, unknown][]) {
    if (typeof v === "number" && !FLOATS.has(f) && !Number.isInteger(v)) throw new Error(`${f} must be a whole number`);
  }
  const { training: t, federated: f } = d;
  const defaults: Record<string, unknown> = {
    "--lr": t.lr, "--batch-size": t.batch_size, "--optimizer": t.optimizer, "--weight-decay": t.weight_decay,
    "--modality-dropout": t.modality_dropout, "--epochs": t.max_epochs, "--patience": t.patience, "--rounds": f.rounds,
    "--local-epochs": f.local_epochs, "--client-fraction": f.client_fraction, "--mu": f.mu };
  const used = flags.filter(([k, v]) => v !== undefined && v !== "" && (k === "--mu" || v !== defaults[k])) as [string, number | string][];
  const parts = ["python", central ? "train_centralized.py" : "train_federated.py", "--model", b.model,
    ...(central ? [] : ["--method", b.method]), "--clients", String(b.clients), "--client-missingness", b.missingness, "--seed", String(b.seed)];
  for (const [k, v] of used) parts.push(k, typeof v === "number" ? pyNumber(v, FLOATS.has(k)) : v);

  // Changed settings get their own variant tag, so the run never overwrites the fair baseline.
  let variant = b.modality_dropout ? `moddrop${pyG(b.modality_dropout)}` : "standard";
  const overrides = used.filter(([k]) => k !== "--modality-dropout" && !(k === "--mu" && (b.mu === undefined || b.mu === defaults["--mu"])));
  const hpTag = changed.length ? `hp${await tag(changed.map(([k, v]) => [k, pyJson(v)]))}` : "";
  if (overrides.length) {
    variant = `custom${await tag(overrides.map(([k, v]) => [k, pyJson(v, FLOATS.has(k))]))}${hpTag && `-${hpTag}`}`;
    parts.push("--variant", variant);
  } else if (hpTag) variant = variant === "standard" ? hpTag : `${variant}-${hpTag}`;
  if (changed.length) parts.push("--hp", ...changed.map(([k, v]) => `${k}=${pyStr(v)}`));
  const base = `${b.model}__${b.method}__clients_${b.clients}__${b.missingness}__seed_${b.seed}`;
  const run_id = variant === "standard" ? base : `${base}__${variant}`;
  return { command: parts.map(quote).join(" "), run_id, variant, evaluate: `python evaluate_robustness.py --run-id ${run_id}`,
    changed_hparams: Object.fromEntries(changed), already_trained: trained.includes(run_id) };
}

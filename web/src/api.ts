/// <reference types="vite/client" />
// Typed client for the FastAPI backend (server/main.py, server/data_api.py).
import { useEffect, useState } from "react";
import { staticApi } from "./staticApi";

/** True in the hosted build (`npm run build:static`), which reads saved files instead of calling the server. */
export const STATIC = import.meta.env.MODE === "static";

export type CodeRef = { label?: string; path: string; symbol?: string };
export type TourStep = { target?: string; title?: string; text: string };
export type VisualSpec = {
  name: string; title?: string; caption?: string; props?: Record<string, unknown>;
  tour?: TourStep[]; code?: CodeRef[]; wide?: boolean;
};
export type Variable = { symbol: string; id?: string; meaning: string; kind?: string; range?: string; notes?: string };
export type Block =
  | { type: "text"; md: string }
  | { type: "callout"; md: string; tone?: string; title?: string }
  | { type: "pros_cons"; pros?: string[]; cons?: string[] }
  | ({ type: "visual" } & VisualSpec)
  | { type: "formula"; title?: string; tex: string; md?: string; variables?: Variable[]; code?: CodeRef[]; visual?: VisualSpec };

export type PageSummary = { id: string; section: string; group: string; title: string; order: number; model: string | null };
export type Page = PageSummary & {
  layout?: "topic" | "blocks"; subtitle?: string; source: string;
  pros?: string[]; cons?: string[]; description?: string; visual?: VisualSpec; details?: string; visual_description?: string;
  blocks?: Block[];
};
export type Journey = { sections: { id: string; label: string; pages: PageSummary[] }[]; errors: { source: string; page: string | null; error: string }[] };
export type Site = { title: string; creators: string[]; course?: string; description: string; repo_url?: string; download?: { repo: string; branch: string }; sections: { id: string; label: string }[] };
export type ModelInfo = {
  id: string; name: string; status: string; error: string; color: string; description: string; author: string;
  n_parameters: number | null; hparams: Record<string, unknown>; training: Record<string, unknown>; extras: Record<string, boolean>;
};
export type RunInfo = {
  run_id: string; model: string; method: string; clients: number; missingness: string; seed: number; variant: string;
  has_robustness: boolean; has_embeddings: boolean; profile: Record<string, number> | null;
};
export type ResultRow = {
  model: string; method: string; clients: number; missingness: string; variant: string; scenario: string; scenario_label: string;
  n_seeds: number; seeds: string; accuracy: number; accuracy_std: number; macro_f1: number; macro_f1_std: number;
  retention: number; f1_drop: number; n_parameters: number | null; train_seconds: number | null;
};
export type Constants = {
  channels: string[]; modalities: Record<string, { label: string; channels: number[] }>; activities: string[];
  client_counts: number[]; sampling_hz: number; window_len: number; scenarios: { id: string; label: string }[]; methods: string[];
};
export type CodeNote = { start: number; end: number; text: string };
export type Explain = { summary: string; key: string[]; notes: CodeNote[]; curated: boolean };
export type SourceResult = {
  path: string; symbol: string | null; language: string; start_line: number; end_line: number; code: string; url: string | null;
  explain?: Explain;
};

export async function api<T>(path: string, body?: unknown): Promise<T> {
  if (STATIC) return staticApi(path, body) as Promise<T>;
  const r = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

// Tiny GET cache so many visuals on one page share requests.
const cache = new Map<string, Promise<unknown>>();
export function cachedGet<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    const p = api<T>(path);
    p.catch(() => cache.delete(path));
    cache.set(path, p);
  }
  return cache.get(path) as Promise<T>;
}

export type Loadable<T> = { data: T | null; error: string | null; loading: boolean };
export function useApi<T>(path: string | null, deps: unknown[] = []): Loadable<T> {
  const [s, setS] = useState<Loadable<T>>({ data: null, error: null, loading: !!path });
  useEffect(() => {
    if (!path) { setS({ data: null, error: null, loading: false }); return; }
    let alive = true;
    setS((p) => ({ ...p, loading: true, error: null }));
    cachedGet<T>(path).then(
      (d) => alive && setS({ data: d, error: null, loading: false }),
      (e) => alive && setS({ data: null, error: String(e.message ?? e), loading: false }),
    );
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, ...deps]);
  return s;
}

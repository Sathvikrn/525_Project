// Helpers shared by the data-backed visuals (trained runs, results, windows).
import { useMemo } from "react";
import { Constants, ModelInfo, ResultRow, RunInfo, useApi } from "../api";

export function useCatalog() {
  const models = useApi<ModelInfo[]>("/api/models");
  const runs = useApi<RunInfo[]>("/api/runs");
  const constants = useApi<Constants>("/api/constants");
  const byId = useMemo(() => Object.fromEntries((models.data ?? []).map((m) => [m.id, m])), [models.data]);
  return {
    models: models.data, runs: runs.data, constants: constants.data, byId,
    loading: models.loading || runs.loading || constants.loading,
    error: models.error || runs.error || constants.error,
  };
}

export const modelName = (byId: Record<string, ModelInfo>, id: string) => byId[id]?.name ?? id;
export const modelColor = (byId: Record<string, ModelInfo>, id: string) => byId[id]?.color ?? "var(--c7)";

/** Standard (fair-baseline) runs, grouped by model. */
export function standardRuns(runs: RunInfo[] | null, method = "centralized"): Record<string, RunInfo[]> {
  const out: Record<string, RunInfo[]> = {};
  for (const r of runs ?? []) {
    if (r.variant !== "standard" || r.method !== method) continue;
    (out[r.model] ??= []).push(r);
  }
  for (const k of Object.keys(out)) out[k].sort((a, b) => b.clients - a.clients || a.seed - b.seed);
  return out;
}

export function useResults() {
  return useApi<{ rows: ResultRow[]; split_hash: string | null }>("/api/results");
}

export type WindowIndex = { subjects: { subject: number; split: string; activities: Record<string, number[]> }[] };
export type WindowData = { idx: number; subject: number; activity: string; activity_idx: number; raw: number[][]; normalized: number[][]; channels: string[] };

export function fmtPct(v: number | null | undefined) { return v == null ? "–" : `${(v * 100).toFixed(1)}%`; }
export function fmtNum(v: number | null | undefined) {
  if (v == null) return "–";
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(0)}k`;
  return v.toFixed(v < 10 ? 2 : 0);
}

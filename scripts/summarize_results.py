"""Aggregate all completed runs into results tables (seed mean ± std).

    python scripts/summarize_results.py
Writes artifacts/results/results_by_run.csv, results_by_config.csv and results_summary.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import ARTIFACTS_DIR, RUNS_DIR
from src.data.missing import SCENARIOS
from src.evaluation.results import aggregate_seeds, collect_results, fmt_pm

OUT = ARTIFACTS_DIR / "results"


def main() -> int:
    df = collect_results(RUNS_DIR, "test")
    if df.empty:
        print("no completed runs")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "results_by_run.csv", index=False)
    agg = aggregate_seeds(df)
    agg.to_csv(OUT / "results_by_config.csv", index=False)

    lines = ["# Test-set results (8 unseen subjects), mean ± std over seeds", ""]
    for variant, gv in agg.groupby("variant"):
        lines += [f"## Variant: {variant}", ""]
        full = gv[gv.scenario == "full"]
        lines += ["### All sensors at test time", "",
                  "| model | method | clients | FL sensor setup | seeds | accuracy | Macro-F1 |", "|---|---|---|---|---|---|---|"]
        for r in full.sort_values(["model", "method", "missingness", "clients"]).itertuples():
            lines.append(f"| {r.model} | {r.method} | {r.clients} | {r.missingness} | {r.seeds} | "
                         f"{fmt_pm(r.accuracy, r.accuracy_std, r.n_seeds)} | {fmt_pm(r.macro_f1, r.macro_f1_std, r.n_seeds)} |")
        lines += ["", "### Macro-F1 by inference-time sensor scenario", "",
                  "| model | method | clients | setup | " + " | ".join(SCENARIOS) + " |",
                  "|---" * (4 + len(SCENARIOS)) + "|"]
        for (m, meth, cl, mi), g in gv.groupby(["model", "method", "clients", "missingness"]):
            g = g.set_index("scenario")
            lines.append(f"| {m} | {meth} | {cl} | {mi} | " + " | ".join(
                f"{g.loc[s, 'macro_f1']:.3f}" if s in g.index else "-" for s in SCENARIOS) + " |")
        lines.append("")
    (OUT / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{df.run_id.nunique()} runs -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

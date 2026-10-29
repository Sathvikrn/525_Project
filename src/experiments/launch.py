"""Entry point used by train_centralized.py and train_federated.py."""
from __future__ import annotations

import hashlib
import json
import sys

from src.experiments.cli import build_parser, resolve_configs
from src.experiments.pipeline import execute_run, variant_name
from src.experiments.runs import RunSpec, resolve_run
from src.utils import configure_threads


def main(federated: bool, argv: list[str] | None = None) -> int:
    args = build_parser(federated).parse_args(argv)
    tcfg, fl, hp, general = resolve_configs(args, federated)
    configure_threads(general["threads"])
    variant = args.variant or variant_name(tcfg)
    if hp and not args.variant:
        # non-default architecture hyper-parameters must never collide with the default run id
        tag = "hp" + hashlib.sha1(json.dumps(hp, sort_keys=True).encode()).hexdigest()[:6]
        variant = tag if variant == "standard" else f"{variant}-{tag}"
    spec = RunSpec(model=args.model, method=args.method if federated else "centralized", clients=args.clients,
                   missingness=args.client_missingness, seed=general["seed"], variant=variant)
    if resolve_run(spec, args.runs_dir) and not args.overwrite:
        print(f"[skip] {spec.run_id} already exists (use --overwrite to retrain)")
        return 0
    out = execute_run(spec, tcfg, fl, hp, runs_dir=args.runs_dir, device=general["device"])
    print(f"[done] artifacts in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(federated="--method" in sys.argv))

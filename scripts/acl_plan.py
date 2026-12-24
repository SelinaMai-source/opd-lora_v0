"""ACL follow-up matrix. Only the replay-only treatment inherits the chosen weight."""
from __future__ import annotations

from pathlib import Path
from scripts import run_v4
from scripts.v4_plan import SEEDS, STREAMS, ORDER_SEED

EXTRA_SEEDS = (2024, 2025)
OURS = "sddr_replay"
BASELINES = ("sft", "r_opsd", "sdft", "kpig", "forever", "sers", "clora", "slora")
CORE = ("r_ce", "u_ce", "sddr_ce", "sddr_vanilla", OURS)
TRANSFER = ("r_ce", "sddr_ce", "forever", OURS)
DIAGNOSTICS = ("r_opsd", "sddr_vanilla", OURS)
CALIBRATION = {"calib050": .5, "calib100": 1.0}
WEIGHTS = (.2, *CALIBRATION.values())
DESIGN = {
    **{group: ((OURS,), SEEDS) for group in CALIBRATION},
    "baselines": (BASELINES, SEEDS),
    "extra_seeds": (CORE, EXTRA_SEEDS),
    "qwen": (TRANSFER, SEEDS),
    "shuffled": (TRANSFER, SEEDS),
    "diagnostics": (DIAGNOSTICS, (456,)),
}
GROUPS = tuple(DESIGN)
FOLLOWUP = tuple(group for group in GROUPS if group not in CALIBRATION)


def planned_runs(group):
    methods, seeds = DESIGN[group]
    for seed in seeds:
        for method in methods:
            for stream in STREAMS:
                weight = run_v4.options(method)[1]
                if method == OURS:
                    weight = CALIBRATION.get(group, "reviewed_lambda")
                yield dict(group=group, run_id=f"v4_{group}_{method}_{stream}_seed{seed}",
                           method_id=method, stream=stream, seed=seed, lambda_opsd=weight,
                           backbone="qwen" if group == "qwen" else "llama",
                           order_seed=ORDER_SEED if group == "shuffled" else None,
                           diagnostics=group == "diagnostics")


def configs(group, streams, selected_lambda=None):
    if group in FOLLOWUP and selected_lambda not in WEIGHTS:
        raise ValueError("The remaining groups require one reviewed lambda")
    for row in planned_runs(group):
        name, stream = row["method_id"], row["stream"]
        cfg = run_v4.config(name, stream, row["seed"], Path(streams[stream]["path"]).name,
                            group=group, profile="strict")
        weight = row["lambda_opsd"]
        if weight == "reviewed_lambda":
            weight = selected_lambda
        cfg["ce_opsd"]["lambda_opsd"] = weight
        proto = cfg["v31"]
        proto.update(lambda_opsd=weight, acl_main=True)
        for key in ("run_id", "backbone", "order_seed", "diagnostics"):
            if proto[key] != row[key]:
                raise ValueError(f"Generated {key} differs from the registered matrix")
        yield cfg

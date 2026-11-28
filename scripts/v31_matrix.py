"""Freeze the PGDR–OPSD v3.1 experiment matrix before training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from scripts.v3c_matrix import STREAMS, build_config, run_name

ROOT = Path(__file__).resolve().parents[1]
MAIN_SEEDS = (456, 789, 42)
EXTRA_SEEDS = (2024, 2025)
EVAL_PROTOCOL = "citb_multiref_strict_greedy_adaptive64_v3c"
CURRENT_PROTOCOL = "v3c_matched_current"
FIXED_PROTOCOL = "v31_fixed56"


def matrix():
    conditions = [
        (1, "no_replay", "ce", "matched_current", 0.0, 0.0),
        (1, "no_replay", "ce_opsd", "matched_current", 0.0, 0.2),
        (1, "dual_replay", "related_only_ce_opsd", "related_only", 0.2, 0.2),
        (1, "dual_replay", "degraded_only_ce_opsd", "degraded_only", 0.2, 0.2),
        (1, "sdft_reference", "ema_adapter_forward_kl", "sdft", 0.0, 0.0),
        (1, "inscl_reference", "local_tags_matched_memory", "inscl", 0.2, 0.0),
        (2, "replay_perturbation", "replace25_ce_opsd", "perturb", 0.2, 0.2),
        (2, "replay_perturbation", "replace50_ce_opsd", "perturb", 0.2, 0.2),
        (2, "replay_rate", "no_replay_rho00_fixed56_ce_opsd", "fixed_none", 0.0, 0.2),
    ]
    for selector in ("pgdr", "random"):
        for rho in (0.1, 0.2, 0.4):
            condition = f"{selector}_rho{int(100*rho)}_fixed56_ce_opsd"
            conditions.append((2, "replay_rate", condition, f"fixed_{selector}", rho, 0.2))
            if rho == 0.2:
                conditions.append((2, "paired_seed_extension", condition, f"fixed_{selector}", rho, 0.2))
    for stage, group, condition, policy, rho, weight in conditions:
        seeds = EXTRA_SEEDS if group == "paired_seed_extension" else MAIN_SEEDS
        for stream in STREAMS:
            for seed in seeds:
                method_id = condition if group in ("replay_rate", "paired_seed_extension") else f"{group}_{condition}"
                run_id = f"v31_{method_id}_{stream}_seed{seed}"
                entry = {
                    "run_id": run_id, "stage": stage, "experiment_group": f"v3.1_{group}",
                    "condition": condition, "method_id": method_id, "stream": stream,
                    "seed": seed, "monitor_seed": 456, "target_rho": rho,
                    "training_protocol_id": FIXED_PROTOCOL if policy.startswith("fixed_") else CURRENT_PROTOCOL,
                    "evaluation_protocol_id": EVAL_PROTOCOL, "status": "planned",
                }
                cfg = build_config(run_name("P", "opsd", stream, seed))
                cfg["v31"] = {**entry, "policy": policy, "perturbation": (
                    0.25 if condition.startswith("replace25") else 0.5 if condition.startswith("replace50") else 0.0
                )}
                cfg["experiment_name"] = method_id
                cfg["output"]["run_name"] = run_id
                cfg["paths"]["results_dir"] = "${OPD_RUN_ROOT}"
                cfg["paths"]["processed_stream_dir"] = "${OPD_DATA_ROOT}/" + stream
                cfg["model"]["hf_model_name_or_path"] = "${OPD_MODEL_ROOT}"
                cfg["model"].update({"max_seq_len": 2048, "gen_max_new_tokens": 64})
                cfg["opsd"]["rollout_max_new_tokens"] = 64
                cfg["ce_opsd"]["lambda_opsd"] = weight
                yield entry, cfg


def main():
    manifest = []
    for entry, cfg in matrix():
        relative = f"configs/v3_1/{entry['run_id']}.yaml"
        content = yaml.safe_dump(cfg, sort_keys=False)
        (ROOT / relative).write_text(content)
        manifest.append({**entry, "config": relative, "config_sha256": hashlib.sha256(content.encode()).hexdigest()})
    assert len({entry["run_id"] for entry in manifest}) == 98
    assert sum(entry["stage"] == 1 for entry in manifest) == 36
    (ROOT / "experiments/v3_1/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

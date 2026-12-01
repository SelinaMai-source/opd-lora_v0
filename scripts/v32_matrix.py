"""Generate the v3.2 preregistered matched controls from measured v3.1 configurations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from scripts.v31_matrix import MAIN_SEEDS, EXTRA_SEEDS, ROOT, CURRENT_PROTOCOL, EVAL_PROTOCOL, FIXED_PROTOCOL

DEST = ROOT / "experiments/v3_2"
STREAMS = ("instrdialog", "instrdialogpp")
FIXED_U = "compat_uniform_rho20_fixed56_ce_opsd"
MATCHED_P = "dual_replay_full_matched_current_ce_opsd"
MATCHED_R = "random_matched_current_ce_opsd"


def generate():
    original = json.loads((ROOT / "experiments/v3_1/manifest.json").read_text())
    source_by_id = {r["run_id"]: r for r in original}
    cases = (
        (FIXED_U, "fixed56_compat_uniform", "fixed_compat_uniform", 1, MAIN_SEEDS + EXTRA_SEEDS, FIXED_PROTOCOL),
        (MATCHED_P, "matched_current_controls", "perturb", 2, MAIN_SEEDS, CURRENT_PROTOCOL),
        (MATCHED_R, "matched_current_controls", "matched_random", 2, MAIN_SEEDS, CURRENT_PROTOCOL),
    )
    rows = []
    for method, section, policy, stage, seeds, protocol in cases:
        for seed in seeds:
            for stream in STREAMS:
                template = "pgdr_rho20_fixed56_ce_opsd" if protocol == FIXED_PROTOCOL else "replay_perturbation_replace25_ce_opsd"
                source = source_by_id[f"v31_{template}_{stream}_seed{seed}"]
                cfg = yaml.safe_load((ROOT / source["config"]).read_text())
                identity = f"v32_{method}_{stream}_seed{seed}"
                path = f"configs/v3_2/{section}/{identity}.yaml"
                row = {
                    **source, "run_id": identity, "stage": stage, "experiment_group": f"v3.2_{section}",
                    "condition": method, "method_id": method, "version": "v3.2", "status": "planned",
                    "paired_source_run_id": source["run_id"], "config": path,
                    "training_protocol_id": protocol, "evaluation_protocol_id": EVAL_PROTOCOL,
                }
                cfg["v31"].update({key: row[key] for key in (
                    "run_id", "version", "method_id", "stage", "experiment_group", "condition",
                    "training_protocol_id", "evaluation_protocol_id")}, policy=policy, perturbation=0.0)
                cfg["output"]["run_name"] = identity
                cfg["experiment_name"] = method
                content = yaml.safe_dump(cfg, sort_keys=False)
                filename = ROOT / path
                filename.parent.mkdir(parents=True, exist_ok=True)
                filename.write_text(content)
                row["config_sha256"] = hashlib.sha256(content.encode()).hexdigest()
                rows.append(row)
    DEST.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("manifest", rows),
        ("run_queue", {"primary_order": [FIXED_U, MATCHED_P, MATCHED_R], "registered": [r["run_id"] for r in rows]}),
        ("protocol_registry", {FIXED_PROTOCOL: "Fixed56 with the legacy 45-presentation startup and deterministic stage RNG",
                               CURRENT_PROTOCOL: "45 fit presentations plus the original realized history allowance",
                               EVAL_PROTOCOL: "Unchanged multireference greedy evaluation and ROUGE/BLEU fallback"}),
    ):
        (DEST / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    print(f"Registered {len(generate())} full matched-control runs")

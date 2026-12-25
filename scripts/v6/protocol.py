"""Locked v6 grid derived from the published v5 Order B configurations."""
from copy import deepcopy
import csv
import io
import json
from pathlib import Path


from scripts.artifacts import sha256
from scripts.reproduce import ROOT, catalog, data_file, load, MODELS
from scripts.v4_review import digest

BASE = "a252beeabc566dc3ce16a1a54ee25ec110f88d5e"
CITB = "bf50533b5bced4c388691ecc75e26773da96b3fd"
LOCK = ROOT / "configs/v6"
SEEDS = (456, 42, 789)
METHODS = {"C": "sddr_ce", "D": "sddr_replay_only", "S": "sddr_source_once",
           "M": "sddr_rrd", "Mplus": "sddr_stab_rrd"}


def specifications():
    reference = catalog()
    for seed in SEEDS:
        for code, name in METHODS.items():
            parent = "sddr_ce" if code == "C" else "sddr_replay"
            src = f"v4_shuffled_{parent}_instrdialogpp_seed{seed}"
            cfg, ref = reference[src]
            cfg = deepcopy(cfg)
            run = f"v6_{code}_{seed}"
            cfg.update(controlled_v6=True, v6_method="M+" if code == "Mplus" else code,
                       experiment_name=name)
            cfg["v31"].update(run_id=run, condition=name, experiment_group="phase1",
                              training_protocol_id="controlled_v6")
            cfg["train"]["grad_clip_norm"] = None  # no clipping in the CE+OPSD path
            cfg["output"].update(run_name=run, save_final_adapter=True)
            if code == "Mplus":
                cfg["replay"].update(sddr_tau=.2, sddr_task_cap=3)
            yield dict(run_id=run, seed=seed, code=code, method=name, source=src,
                       tau=cfg["replay"]["sddr_tau"], cap=3 if code == "Mplus" else None,
                       weight=cfg["ce_opsd"]["lambda_opsd"], config_sha256=digest(cfg)), cfg, ref


def registration(write=False):
    items = list(specifications())
    matrix = io.StringIO()
    writer = csv.DictWriter(matrix, fieldnames=list(items[0][0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(row for row, _, _ in items)
    lock = dict(base=BASE, protocol="controlled_v6", citb=CITB, order_seed=2027,
                stream="instrdialogpp", backbone="Meta-Llama-3.1-8B-Instruct",
                monitor_seed=456, fit=45, monitor=5, memory=10, tasks=38,
                presentations=2117, replay=407, updates=1059, eval="diagonal_final",
                data_sha256=items[0][2]["data_sha256"], model_sha256=items[0][2]["model_sha256"],
                lambda_opsd=.2, beta=.5, epsilon=.25, max_tokens=64,
                treatment_temperature=.5, max_encoded_exclusive=1024,
                gate="strict", first_observation="initialize peak separately in each state",
                rng="controlled_v6", methods=list(METHODS), seeds=list(SEEDS),
                matrix_digest=digest([row for row, _, _ in items]),
                stopping_rule="Stop after these 15 runs. Human review required.")
    for path, text in [(LOCK/"phase1_matrix.csv", matrix.getvalue()),
                       (LOCK/"protocol_lock.json", json.dumps(lock, indent=2)+"\n")]:
        if write and not path.exists():
            path.write_text(text)
        if path.read_text() != text:
            raise ValueError(f"Registration drift: {path.name}")
    return items


def prepare(item, assets, work, attempt, revision):
    row, template, ref = item
    cfg = deepcopy(template)
    source = data_file(assets, cfg)
    manifest = load(source.parent.parent/"manifest.json")
    spec = manifest["streams"]["instrdialogpp"]
    counts = [t["eval_count"] for t in spec["tasks"]]
    if (CITB not in manifest["source"] or manifest["order_seed"] != 2027
            or len(counts) != 38 or sum(counts) != 1890
            or spec["sha256"] != ref["data_sha256"] or sha256(source) != ref["data_sha256"]):
        raise ValueError("Wrong Order B assets")
    cfg["model"]["hf_model_name_or_path"] = str(assets/"models"/MODELS["llama"])
    cfg["paths"].update(results_dir=str(attempt), processed_stream_dir=str(source.parent))
    cfg["v31"].update(execution_identity=digest([row, ref, revision]), model_identity=ref["model_sha256"],
                      compact_ce=False)
    cfg["output"]["v31_checkpoint"] = str(work/"checkpoint.pt")
    return cfg, counts


if __name__ == "__main__":
    print("Locked", len(registration(write=True)), "Phase 1 cells.")

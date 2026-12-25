"""Predeclare twelve core cells and the only conditional extension."""
import csv
import io
import json
from copy import deepcopy

from scripts.reproduce import ROOT, catalog
from scripts.v4_review import digest
from scripts.v6.protocol import CITB, SEEDS, prepare

BASE = "15d69cb3b178a5d1a51f5643704ff5b52fceb308"
LOCK = ROOT / "configs/v7"
CORE = [("Cplus", s) for s in SEEDS] + [(m, s) for s in SEEDS for m in ("Local", "CE-Swap", "Joint")]
OPTIONAL = [("Random-Swap", s) for s in SEEDS]


def specifications():
    originals = catalog()
    for code, seed in CORE + OPTIONAL:
        parent = "sddr_ce" if code == "Cplus" else "sddr_replay"
        src = f"v4_shuffled_{parent}_instrdialogpp_seed{seed}"
        cfg, ref = originals[src]
        cfg = deepcopy(cfg)
        rid = f"v7_{code}_{seed}"
        method = "C+" if code == "Cplus" else code
        cfg.update(controlled_v7=True, v7_method=method, experiment_name=code)
        cfg["v31"].update(run_id=rid, condition=method, experiment_group="jrd_phase1",
                          training_protocol_id="controlled_v7")
        cfg["train"]["grad_clip_norm"] = None
        cfg["output"].update(run_name=rid, save_final_adapter=True)
        cfg["opsd"].update(gate_scope="open_replay", rollout_temperature=.5)
        cfg["replay"].update(sddr_tau=.2, sddr_task_cap=3)
        yield dict(run_id=rid, code=code, method=method, seed=seed,
                   source=src, lambda_opsd=cfg["ce_opsd"]["lambda_opsd"],
                   conditional=code=="Random-Swap", config_sha256=digest(cfg)), cfg, ref


def registration(write=False):
    items = list(specifications())
    files = {}
    for name, rows in [("phase1", items[:12]), ("conditional", items[12:])]:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(items[0][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row, _, _ in rows)
        files[name+"_matrix.csv"] = buf.getvalue()
    lock = dict(base=BASE, protocol="controlled_v7", citb=CITB, order_seed=2027,
                stream="instrdialogpp", backbone="Meta-Llama-3.1-8B-Instruct", seeds=SEEDS,
                monitor_seed=456, fit=45, monitor=5, memory=10, tasks=38, replay_per_stage=11,
                presentations=2117, replay=407, updates=1059, final_predictions=1890,
                eval="diagonal_final", data_sha256=items[0][2]["data_sha256"],
                model_sha256=items[0][2]["model_sha256"], tau=.2, epsilon=.25, cap=3,
                lambda_opsd=.2, beta=.5, max_tokens=64, max_rollouts=73, temperature=.5,
                max_encoded_exclusive=1024, gate="strict + fixed CE gold prefix fallback",
                trigger_margin=1e-12, matrix_digest=digest([row for row, _, _ in items]),
                criteria="docs/v7/preregistration.md", conditional="core GREEN only",
                final_state="manual_review")
    files["protocol_lock.json"] = json.dumps(lock, indent=2)+"\n"
    for name, text in files.items():
        path = LOCK/name
        if write and not path.exists():
            path.write_text(text)
        if path.read_text() != text:
            raise ValueError(f"Registration drift: {name}")
    return items


if __name__ == "__main__":
    registration(write=True)

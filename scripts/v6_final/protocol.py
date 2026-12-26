"""Immutable controlled_v6 extensions, B/C/D inputs and inference schedule."""
import argparse
from copy import deepcopy
import csv
import io
import json
from pathlib import Path

from scripts.artifacts import sha256
from scripts.reproduce import ROOT, MODELS, load, catalog
from scripts.v4_order import prepare_order
from scripts.v4_review import digest
from scripts.v6.protocol import CITB, SEEDS, specifications as original

BASE = "15d69cb3b178a5d1a51f5643704ff5b52fceb308"
TRAIN6 = "7c0229d0381f64eb88ba5cae0d4c78c5ec2b7212"
LOCK = ROOT/"configs/v6_final"
ORDERS = dict(B=2027, C=2028, D=2029)
STREAM = "instrdialogpp"
BATCHES = [(1, "B", ["C+"]), (2, "CD", ["C", "C+", "U3"]), (3, "CD", ["D", "D+"]),
           (4, "B", ["Temp-only", "Cap-only"]), (5, "B", ["C", "C+"]), (6, "B", ["U3", "D+"])]
CORE = ("C", "C+", "U3", "D", "D+")
MODES = ("E0", "E1", "E2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def directory(assets, order):
    return Path(assets)/"benchmark"/("v4_order_"+order.lower())


def check_stream(canonical, reordered):
    segments = canonical["stream"]
    require(len(segments) == len(reordered["stream"]) == 38, "task count")
    seen, fit, test = set(), set(), set()
    for j, task in enumerate(reordered["stream"]):
        k = task["original_segment_id"]
        require(k in range(38) and k not in seen and task == dict(segments[k], segment_id=j,
                original_segment_id=k), "order changed a task or split")
        seen.add(k)
        require(len(task["train"]) == 50, "training budget")
        for name, bag in (("train", fit), ("eval", test)):
            for r in task[name]:
                key = (r["instruction"].strip(), r["input"].strip())
                require(key not in bag, "duplicate row in "+name)
                bag.add(key)
    require(not fit.intersection(test) and len(test) == 1890, "split leakage or evaluation size")


def build_orders(assets):
    base = assets/"benchmark/v4"
    canonical = load(base/"manifest.json")
    require(CITB in canonical["source"], "CITB revision")
    file = canonical["streams"][STREAM]["path"]
    original_data = load(base/file)
    used = {tuple(range(38))}
    orders = {}
    for order, seed in ORDERS.items():
        dest = directory(assets, order)
        spec = prepare_order(base, dest, seed)["streams"][STREAM]
        check_stream(original_data, load(dest/file))
        ids = tuple(spec["original_segment_ids"])
        require(ids not in used, "identical task orders")
        used.add(ids)
        orders[order] = dict(seed=seed, file=file, sha256=spec["sha256"],
                             order_sha256=spec["order_sha256"], manifest_sha256=sha256(dest/"manifest.json"),
                             tasks=[dict(task=t["task"], n_eval=t["eval_count"],
                                         original_segment_id=t["original_segment_id"]) for t in spec["tasks"]])
    return dict(citb=CITB, stream=STREAM, canonical_sha256=sha256(base/file),
                orders=orders, split_overlap=0, fit_pool=1900, final_predictions=1890)


def specifications(manifest):
    v6 = {(r["code"], r["seed"]): (c, ref) for r, c, ref in original()}
    old = catalog()
    for batch, orders, methods in BATCHES:
        backbone = "qwen" if batch == 5 else "llama"
        for order in orders:
            spec = manifest["orders"][order]
            for code in methods:
                parent = "D" if code in ("D", "D+") else "C"
                cap = 3 if code in ("C+", "D+", "Cap-only", "U3") else None
                tau = .2 if code in ("C+", "D+", "Temp-only", "U3") else .1
                for seed in SEEDS:
                    cfg, ref = deepcopy(v6[parent, seed])
                    if backbone == "qwen":
                        q, ref = deepcopy(old[f"v4_qwen_sddr_ce_instrdialogpp_seed{seed}"])
                        cfg["model"] = q["model"]
                    if order == "B" and backbone == "llama":
                        require(spec["sha256"] == ref["data_sha256"], "changed v6 Order B")
                    ref["data_sha256"] = spec["sha256"]
                    rid = f'v6f_{backbone}_{order}_{code.replace("+", "plus")}_{seed}'
                    cfg.update(v6_final=True, v6_method=code, experiment_name=rid)
                    cfg["v31"].update(run_id=rid, condition=code, experiment_group="v6_final",
                                      order_seed=ORDERS[order], backbone=backbone)
                    cfg["replay"]["sddr_tau"] = tau
                    if cap:
                        cfg["replay"]["sddr_task_cap"] = cap
                    cfg["output"]["run_name"] = rid
                    yield dict(run_id=rid, batch=batch, order=order, order_seed=ORDERS[order],
                               backbone=backbone, method=code, code=code, seed=seed, tau=tau, cap=cap,
                               weight=cfg["ce_opsd"]["lambda_opsd"], source=f"v6_{parent}_{seed}",
                               data_sha256=spec["sha256"], model_sha256=ref["model_sha256"],
                               config_sha256=digest(cfg)), cfg, ref


def eval_cells(items):
    index = {(r["backbone"], r["order"], r["code"], r["seed"]): r["run_id"] for r, _, _ in items}
    for order in ORDERS:
        for code in CORE:
            for seed in SEEDS:
                key = ("llama", order, code, seed)
                if order == "B" and code in ("C","D"):
                    index[key] = f"v6_{code}_{seed}"
                require(key in index, "incomplete symmetric matrix")
    return [dict(run_id=index[b, o, m, s], backbone=b, order=o, method=m, seed=s, mode=mode)
            for b, orders, codes in (("llama", "BCD", CORE), ("qwen", "B", ("C","C+")))
            for o in orders for m in codes for s in SEEDS for mode in MODES]


def csv_text(records):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue()


def locked(path, content, write=False):
    if not isinstance(content, str):
        content = json.dumps(content, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if write and not path.exists():
        path.write_text(content, encoding="utf-8")
    require(path.read_text() == content, "Registration drift in "+path.name)


def registration(write=False, assets=None):
    if write:
        locked(LOCK/"order_manifest.json", build_orders(assets), True)
    manifest = load(LOCK/"order_manifest.json")
    items = list(specifications(manifest))
    rows = [r for r, _, _ in items]
    cells = eval_cells(items)
    require(len(set(r["run_id"] for r in rows)) == 51 and len(cells) == 153, "incomplete matrix")
    for path, records in (("experiment_matrix", rows), ("evaluation_matrix", cells)):
        locked(LOCK/(path+".csv"), csv_text(records), write)
    locked(LOCK/"registered_configs.json", {r["run_id"]: cfg for r, cfg, _ in items}, write)
    locked(LOCK/"protocol_lock.json", dict(
        base=BASE, reused_revision=TRAIN6, training_protocol_id="controlled_v6", citb=CITB,
        training_cells=51, inference_cells=153, reuse=15, order_manifest_sha256=sha256(LOCK/"order_manifest.json"),
        matrix_digest=digest(rows), eval_digest=digest(cells), model_manifest=sha256(ROOT/"configs/model_files.json"),
        order_seeds=ORDERS, seeds=list(SEEDS), monitor_seed=456, fit=45, monitor=5, memory=10,
        tasks=38, updates=1059, presentations=2117, replay=407, final_predictions=1890,
        eval="diagonal_final", strict_gate=True, rollout_temperature=.5, max_tokens=64, beta=.5,
        eligible_length_exclusive=1024, epsilon=.25, cap="max(3,ceil(11/history)) when enabled",
        uniform="U3 ignores both tau and epsilon, keeps matched monitoring",
        optimizer="AdamW", lr=.0002, weight_decay=.01, clip=None, batch_size=2, lora=[16,32,.05],
        fresh_seed=62027, fresh_per_task=50, retries=2, auto_continue_after_completion=False), write)
    return items


def check_inputs(assets):
    manifest = load(LOCK/"order_manifest.json")
    require(build_orders(assets) == manifest, "Order assets changed")
    for key in ("llama", "qwen"):
        files = load(ROOT/"configs/model_files.json")[key]
        for name, fingerprint in files.items():
            require(sha256(assets/"models"/MODELS[key]/name) == fingerprint, "Changed asset "+name)
        print("Verified", key, len(files), flush=True)


def prepare(item, assets, work, attempt, revision):
    row, template, ref = item
    cfg = deepcopy(template)
    spec = load(LOCK/"order_manifest.json")["orders"][row["order"]]
    base = directory(assets, row["order"])
    source = base/spec["file"]
    require(sha256(source) == row["data_sha256"] and sha256(base/"manifest.json") == spec["manifest_sha256"],
            "Unregistered task stream")
    require(digest(cfg) == row["config_sha256"], "Unregistered configuration")
    cfg["model"]["hf_model_name_or_path"] = str(assets/"models"/MODELS[row["backbone"]])
    cfg["paths"].update(results_dir=str(attempt), processed_stream_dir=str(source.parent))
    cfg["v31"].update(execution_identity=digest([row, ref, revision]), model_identity=ref["model_sha256"],
                      compact_ce=False)
    cfg["output"]["v31_checkpoint"] = str(work/"checkpoint.pt")
    return cfg, [t["n_eval"] for t in spec["tasks"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--register-only", action="store_true")
    a = parser.parse_args()
    items = registration(a.register_only, a.assets.resolve())
    print("Verified", len(items), "training and", len(eval_cells(items)), "evaluation cells.")

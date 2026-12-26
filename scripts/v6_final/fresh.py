"""Build an independent, locked CITB holdout from the two frozen streams offline."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import random

from core.normalize_answer import normalize_for_eval
from scripts.artifacts import sha256
from scripts.prepare_v4_citb import REVISION, SOURCE, STREAMS, _raw_data, key

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/v6_final/fresh_manifest.json"
SEED = 62027
CAP = 50
# Finite single-answer class or multiple-choice tasks. Steps and deliberately
# incorrect POS tagging also have diagnostics, separated from the class mean.
CLOSED = {766, 611, 1500, 459, 379, 1360, 1501, 298, 573, 1427, 1203, 848, 1384, 1607}
OTHER = {1549: "step", 347: "tag_proxy"}
LABEL_CFG = {"enable_infer_token_audit": False, "format_normalize": True}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def csv_text(records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def freeze(path, content):
    if path.exists():
        require(path.read_bytes() == content.encode(), "different locked file "+path.name)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(path.suffix+".partial")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)


def exclusions(data):
    """Block the entire 50-row training slice including every holdout and memory."""
    used = {}
    for name, tasks in data.items():
        for split in ("train", "eval"):
            used[name+"_"+split] = {key(r) for t in tasks for r in t[split]}
    return used


def candidates(task, forbidden):
    out, seen = [], set()
    blocked = repeated = 0
    instruction = task["Definition"][0]
    for i, ex in enumerate(task["Instances"]):
        outputs = list(dict.fromkeys(ex["output"]))
        require(outputs, "empty CITB output list")
        row = dict(instruction=instruction, input=ex["input"], output=outputs[0], outputs=outputs)
        prompt = key(row)
        if prompt in forbidden:
            blocked += 1
        elif prompt in seen:
            repeated += 1
        else:
            out.append((i, row))
            seen.add(prompt)
    return out, blocked, repeated


def labels_of(task):
    out = set()
    for ex in task["Instances"]:
        values = {normalize_for_eval(x, cfg=LABEL_CFG) for x in ex["output"]}
        require(len(values) == 1, "expected a single target for class metrics")
        out.update(values)
    return sorted(out)


def build(assets, dest=ROOT/"results/v6_final"):
    source = assets/"benchmark"
    raw = _raw_data(source, offline=True)
    base = source/"v4"
    index = read(base/"manifest.json")
    require(index["source"] == SOURCE, "wrong CITB source")
    data, inputs = {}, {}
    for name in STREAMS:
        spec = index["streams"][name]
        path = base/spec["path"]
        require(spec["source_sha256"] == STREAMS[name][1] and sha256(path) == spec["sha256"], name)
        inputs[name] = spec["sha256"]
        data[name] = read(path)["stream"]
    used = exclusions(data)
    forbidden = set().union(*used.values())
    picked = set()
    rng = random.Random(SEED)
    tasks, audit, support = {}, [], []
    for segment, spec in zip(data["instrdialogpp"], index["streams"]["instrdialogpp"]["tasks"], strict=True):
        name = segment["segment_name"]
        path = raw/"data/tasks"/(name+".json")
        require(name == spec["task"] and sha256(path) == spec["raw_sha256"], "raw task mismatch")
        num = int(name.split("_")[0][4:])
        kind = "class" if num in CLOSED else OTHER.get(num, "open")
        task = read(path)
        pool, blocked, duplicates = candidates(task, forbidden | picked)
        sample = rng.sample(pool, min(CAP, len(pool)))
        rows = [ex for _, ex in sample]
        for row in rows:
            require(key(row) not in picked, "duplicate fresh prompt")
            picked.add(key(row))
        labels = labels_of(task) if kind != "open" else []
        if labels:
            for split, examples in (("train", segment["train"]), ("formal", segment["eval"]), ("fresh", rows)):
                counts = Counter(normalize_for_eval(x["output"], cfg=LABEL_CFG) for x in examples)
                require(counts.keys() <= set(labels), "unknown label")
                for i, label in enumerate(labels):
                    support.append(dict(task=name, kind=kind, split=split, label_id=f"L{i:03d}",
                                        support=counts[label], n=len(examples)))
        tasks[name] = dict(kind=kind, labels=labels, indices=[i for i, _ in sample], examples=rows)
        audit.append(dict(task=name, kind=kind, raw_n=len(task["Instances"]), excluded=blocked,
                          duplicate_remaining=duplicates, pool_n=len(pool), fresh_n=len(rows),
                          raw_sha256=spec["raw_sha256"]))
    overlap = {k: len(prompts & picked) for k, prompts in used.items()}
    require(not any(overlap.values()), "fresh overlap")
    require(len(tasks) == 38 and len(picked) == sum(t["fresh_n"] for t in audit), "invalid coverage")
    payload = encoded(tasks)
    lock = dict(citb=REVISION, seed=SEED, cap=CAP, inputs=inputs, sampling="canonical_order_one_rng",
                key="stripped_instruction_input", modes=["E0", "E1", "E2"],
                sha256=hashlib.sha256(payload.encode()).hexdigest(), fresh_n=len(picked),
                usable_tasks=sum(t["fresh_n"] > 0 for t in audit), tasks=audit)
    report = dict(lock, exclusions={k: len(v) for k, v in used.items()},
                  excluded_union=len(forbidden), overlaps=overlap, duplicates=0)
    freeze(LOCK, encoded(lock))
    freeze(assets/"v6_final_runs/assets/fresh/heldout.json", payload)
    freeze(dest/"overlap_audit.json", encoded(report))
    freeze(dest/"label_distribution.csv", csv_text(support))
    return lock


def load_locked(assets):
    path = assets/"v6_final_runs/assets/fresh/heldout.json"
    require(sha256(path) == read(LOCK)["sha256"], "fresh holdout changed")
    return read(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    info = build(cli.parse_args().assets.resolve())
    print(info["fresh_n"], info["usable_tasks"], info["sha256"])
    print([(t["task"], t["fresh_n"]) for t in info["tasks"] if t["fresh_n"] < CAP])

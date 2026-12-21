"""Rebuild the extended v4 holdouts from pinned CITB source data and v3 splits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

REVISION = "bf50533b5bced4c388691ecc75e26773da96b3fd"
SOURCE = "https://raw.githubusercontent.com/hyintell/CITB/" + REVISION + "/"
TREE_URL = "https://api.github.com/repos/hyintell/CITB/git/trees/" + REVISION + "?recursive=1"
STREAMS = {
    "instrdialog": ("cl_dialogue_tasks", "66d95a685fbea6f13fd12dbff980f9b393941ffaa77a4df96d2a9a817ee53136"),
    "instrdialogpp": ("cl_38_random_tasks", "2c9092686875bc4c6d4e88b54a9f0586dcdad334243db1912b5ec89d31bdf8d2"),
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch(url, target, offline, expected=None):
    def verified(raw):
        if expected is None:
            try:
                meta = json.loads(raw)
                return meta["sha"] == REVISION and not meta["truncated"]
            except (ValueError, KeyError):
                return False
        blob = b"blob %d\0" % len(raw) + raw
        return hashlib.sha1(blob).hexdigest() == expected

    if target.is_file() and verified(target.read_bytes()):
        return
    if offline:
        raise ValueError(f"Missing or invalid cached CITB file {target}")
    target.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                raw = response.read()
            if not verified(raw):
                raise ValueError(f"Source mismatch for {url}")
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(raw)
            tmp.replace(target)
            print("verified", target.name, flush=True)
            return
        except (OSError, ValueError) as exc:
            if attempt == 7:
                raise
            print("retry", target.name, str(exc)[:120], flush=True)
            time.sleep(min(10, 2 ** attempt))


def _raw_data(data_root, offline):
    raw = data_root / "raw_citb"
    tree = raw / "tree.json"
    _fetch(TREE_URL, tree, offline)
    index = {x["path"]: x["sha"] for x in json.loads(tree.read_text())["tree"]}

    def download(rel):
        _fetch(SOURCE + rel, raw / rel, offline, index[rel])

    splits = [f"data/splits/CIT_splits/{s}.txt" for s, _ in STREAMS.values()]
    scripts = ["continual_learning/" + name + ".py" for name in (
        "prepare_data", "ni_dataset_for_cl", "run_continual_instruct_tuning", "utils"
    )]
    scripts += [f'scripts/{length}_stream_scripts/run_cit_ft_instr.sh' for length in ('short', 'long')]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, splits + scripts))
        tasks = sorted({t.strip() for s in splits for t in (raw / s).read_text().splitlines() if t.strip()})
        if any(Path(t).name != t for t in tasks):
            raise ValueError("Unexpected task name")
        list(pool.map(download, ["data/tasks/" + t + ".json" for t in tasks]))
    return raw


def key(row):
    """The effective prompt uses stripped instruction and input in core.formatting."""
    return (row["instruction"].strip(), row["input"].strip())


def extend_eval(segment, raw, train_keys):
    """Take up to 50 distinct, unused source instances in the original CITB order.

    CITB utils.train_dev_test_split_by_task takes a configurable prefix.
    v3 sampled training examples after index 19, so extending that prefix
    blindly causes train/test leakage. Exclude both streams' training keys.
    """
    instruction = raw["Definition"][0]
    rows = []
    indices = []
    skipped_train = 0
    seen = set()
    for index, item in enumerate(raw["Instances"]):
        outputs = list(dict.fromkeys(item["output"]))
        row = {"instruction": instruction, "input": item["input"], "output": outputs[0], "outputs": outputs}
        identity = key(row)
        if identity in train_keys:
            skipped_train += 1
            continue
        if identity in seen:
            continue
        rows.append(row)
        indices.append(index)
        seen.add(identity)
        if len(rows) == 50:
            break
    if indices[:10] != list(range(10)) or rows[:10] != segment["eval"]:
        raise ValueError(f"Unexpected original test prefix for {segment['segment_name']}")
    return rows, {
        "task": segment["segment_name"], "raw_count": len(raw["Instances"]),
        "eval_count": len(rows), "source_indices": indices, "skipped_training": skipped_train,
    }


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(data_root: Path, offline: bool):
    raw = _raw_data(data_root, offline)
    train_keys = set()
    streams = {}
    for name, (split, expected) in STREAMS.items():
        src = data_root / name / f"citb_{split}_train50_eval10_multiref.json"
        if _sha256(src) != expected:
            raise ValueError(f"Unexpected v3 input for {name}")
        streams[name] = json.loads(src.read_text(encoding="utf-8"))
        tasks = (raw / "data/splits/CIT_splits" / (split + ".txt")).read_text().split()
        if [s["segment_name"] for s in streams[name]["stream"]] != tasks:
            raise ValueError(f"Task order mismatch for {name}")
        for segment in streams[name]["stream"]:
            train_keys.update(map(key, segment["train"]))

    index = {"source": SOURCE, "protocol": "v4_citb_heldout_cap50_train50", "streams": {}}
    for name, stream in streams.items():
        split, source_hash = STREAMS[name]
        stream["version"] = f"citb_{name}_train50_eval_cap50_multiref_v4"
        audits = []
        for segment in stream["stream"]:
            path = raw / "data/tasks" / (segment["segment_name"] + ".json")
            task = json.loads(path.read_text(encoding="utf-8"))
            segment["eval"], audit = extend_eval(segment, task, train_keys)
            audit["raw_sha256"] = _sha256(path)
            audits.append(audit)
        filename = f"citb_{split}_train50_eval50_multiref.json"
        dest = data_root / "v4" / name / filename
        _write_json(dest, stream)
        counts = [x["eval_count"] for x in audits]
        index["streams"][name] = {
            "source_sha256": source_hash, "sha256": _sha256(dest), "path": f"{name}/{filename}",
            "stage_count": len(audits), "eval_count": sum(counts), "tasks": audits,
        }
        print(name, "stages", len(audits), "eval", sum(counts), "min", min(counts), "max", max(counts))
        for row in audits:
            if row["eval_count"] < 50:
                print("  all held-out examples used", row["task"], row["eval_count"])
    _write_json(data_root / "v4/manifest.json", index)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True, help="Parent of the two v3 stream directories")
    parser.add_argument("--offline", action="store_true", help="Require locally cached, hash-verified CITB files")
    args = parser.parse_args()
    prepare(args.benchmark_root, args.offline)

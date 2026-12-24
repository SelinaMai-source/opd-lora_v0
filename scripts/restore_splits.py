"""Restore both held-out CITB streams and both task orders from source indices.

From the repository root run
    python -m scripts.restore_splits --benchmark-root benchmark
Add --offline to require a previously populated benchmark/raw_citb cache.
Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.prepare_v4_citb import STREAMS, _raw_data, prepare
from scripts.v4_order import prepare_order

INDEX = Path(__file__).resolve().parents[1] / "data" / "citb_indices.json"


def _initial_stream(raw: Path, split: str, spec: dict) -> bytes:
    names = (raw / "data/splits/CIT_splits" / f"{split}.txt").read_text(encoding="utf-8").split()
    if len(names) != len(spec["train"]) or set(names) != set(spec["train"]):
        raise ValueError(f"Task inventory differs from the split manifest for {split}")
    segments = []
    for stage, name in enumerate(names):
        task = json.loads((raw / "data/tasks" / f"{name}.json").read_bytes())
        instances = task["Instances"]
        indices = spec["train"][name]
        if (len(indices) != 50 or len(set(indices)) != 50
                or any(type(i) is not int or not 10 <= i < len(instances) for i in indices)):
            raise ValueError(f"Invalid training indices for {name}")

        def example(i):
            item = instances[i]
            outputs = list(dict.fromkeys(item["output"]))
            return {"instruction": task["Definition"][0], "input": item["input"],
                    "output": outputs[0], "outputs": outputs}

        segments.append({"segment_id": stage, "segment_name": name,
                         "train": [example(i) for i in indices], "eval": [example(i) for i in range(10)]})

    data = {"benchmark": spec["benchmark"], "version": spec["version"], "stream": segments}
    # The input split was serialized without a trailing newline.
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


def restore(root: Path, offline: bool = False) -> None:
    root = root.resolve()
    spec = json.loads(INDEX.read_bytes())["streams"]
    raw = _raw_data(root, offline)
    # Construct and check all outputs before adding files to an existing data directory.
    with TemporaryDirectory(dir=root) as work:
        tmp = Path(work)
        (tmp / "raw_citb").symlink_to(raw, target_is_directory=True)
        for name, (split, expected) in STREAMS.items():
            data = _initial_stream(raw, split, spec[name])
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Initial split checksum mismatch for {name}")
            (tmp / name).mkdir()
            (tmp / name / f"citb_{split}_train50_eval10_multiref.json").write_bytes(data)

        a = prepare(tmp, offline=True)
        b = prepare_order(tmp / "v4", tmp / "v4_order_b", seed=2027)
        outputs = []
        for name in STREAMS:
            outputs.extend((tmp / name).glob("*.json"))
            for order, index in (("v4", a), ("v4_order_b", b)):
                entry = index["streams"][name]
                if entry["sha256"] != spec[name][order + "_sha256"]:
                    raise ValueError(f"Unexpected {name} checksum for {order}")
                outputs.append(tmp / order / entry["path"])
        outputs.extend([tmp / "v4/manifest.json", tmp / "v4_order_b/manifest.json"])

        targets = {p: root / p.relative_to(tmp) for p in outputs}
        for src, dst in targets.items():
            if not dst.resolve().is_relative_to(root) or (dst.exists() and dst.read_bytes() != src.read_bytes()):
                raise ValueError(f"Refusing to replace a conflicting split file at {dst}")
        for src, dst in targets.items():
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
    print("Verified both initial splits and both task orders against the recorded SHA-256 values.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="Read only from the pinned raw CITB cache")
    args = parser.parse_args()
    restore(args.benchmark_root, args.offline)

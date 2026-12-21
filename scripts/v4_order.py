"""Create a single reproducible task permutation for each v4 CITB stream."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random


def _encoded(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def prepare_order(source: Path, dest: Path, seed: int) -> dict:
    """Retain all original examples and sampling IDs, renumber stages chronologically.

    One stream-specific order is shared across every training seed and method.
    Repeated registrations are idempotent. Different orders need separate roots.
    """
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest or source.is_relative_to(dest) or dest.is_relative_to(source):
        raise ValueError("The shuffled run needs an independent data directory")
    canonical = json.loads((source / "manifest.json").read_bytes())
    if "order_seed" in canonical or set(canonical["streams"]) != {"instrdialog", "instrdialogpp"}:
        raise ValueError("Expected both canonical v4 CITB streams")

    result = dict(canonical, order_seed=seed, streams={})
    files = {}
    for name, spec in canonical["streams"].items():
        relative = Path(spec["path"])
        if relative.parent != Path(name):
            raise ValueError(f"Invalid stream path {relative}")
        raw = (source / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError(f"Source checksum mismatch for {name}")
        data = json.loads(raw)
        segments = data["stream"]
        tasks = spec["tasks"]
        n = len(segments)
        if n < 2 or n != len(tasks) or n != spec["stage_count"]:
            raise ValueError(f"Invalid task count for {name}")
        for sid, (segment, task) in enumerate(zip(segments, tasks)):
            if ("original_segment_id" in segment or segment["segment_id"] != sid
                    or segment["segment_name"] != task["task"]
                    or len(segment["eval"]) != task["eval_count"]
                    or len(segment["train"]) != 50):
                raise ValueError(f"Invalid canonical task at {name} position {sid}")
        if sum(task["eval_count"] for task in tasks) != spec["eval_count"]:
            raise ValueError(f"Invalid evaluation count for {name}")

        order = list(range(n))
        rng = random.Random(f"citb-v4:{name}:{seed}")
        while order == list(range(n)):
            rng.shuffle(order)
        data["stream"] = [
            dict(segments[old], segment_id=new, original_segment_id=old)
            for new, old in enumerate(order)
        ]
        shuffled = _encoded(data)
        files[dest / relative] = shuffled
        result["streams"][name] = dict(
            spec, canonical_sha256=spec["sha256"], sha256=hashlib.sha256(shuffled).hexdigest(),
            original_segment_ids=order, order_sha256=hashlib.sha256(_encoded(order)).hexdigest(),
            tasks=[dict(tasks[old], original_segment_id=old) for old in order],
        )

    # Validate all existing paths before adding any new files. Publish the manifest last.
    files[dest / "manifest.json"] = _encoded(result)
    for path, content in files.items():
        if not path.resolve().is_relative_to(dest) or (path.exists() and path.read_bytes() != content):
            raise ValueError(f"Refusing to overwrite mismatched order artifact {path}")
    for path, content in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(content)
            tmp.replace(path)
    return result

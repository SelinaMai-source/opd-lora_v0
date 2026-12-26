"""Independent final-adapter inference with a durable checkpoint per task."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import gzip
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
import time

import yaml

from scripts.artifacts import atomic_json, sha256
from scripts.v6_final.fresh import LABEL_CFG, LOCK, ROOT, load_locked, read, require

ORDERS = {"B": 2027, "C": 2028, "D": 2029}
MODES = ("E0", "E1", "E2")


def normalization(mode):
    require(mode in MODES, "unknown decode mode")
    return dict(LABEL_CFG) if mode == "E0" else dict(LABEL_CFG, auto_short_answer_max_new_tokens=False)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def classes(labels, examples):
    """Average over supported gold classes. Invalid predictions remain false negatives."""
    if not labels:
        return [], None, None, None
    y = Counter(r["normalized_gold"] for r in examples)
    pred = Counter(r["normalized_prediction"] for r in examples)
    hits = Counter(r["normalized_gold"] for r in examples if r["strict_match"])
    require(set(y) <= set(labels) and all(r["num_golds"] == 1 for r in examples), "label mismatch")
    rows = []
    for i, label in enumerate(labels):
        tp, n, p = hits[label], y[label], pred[label]
        rows.append(dict(label_id=f"L{i:03d}", support=n, predicted=p, correct=tp,
                         recall=tp/n if n else None, f1=2*tp/(n+p) if n else None))
    return (rows, fmean(r["f1"] for r in rows if r["support"]),
            fmean(r["recall"] for r in rows if r["support"]), len(examples)-sum(pred[k] for k in labels))


def _configure(run, order, backbone, mode):
    cfg = yaml.safe_load((run/"config_snapshot.yaml").read_text())
    spec = cfg["v31"]
    require(mode in MODES and cfg["controlled_v6"] and spec["backbone"] == backbone
            and spec["order_seed"] == ORDERS[order] and spec["stream"] == "instrdialogpp"
            and cfg["eval_normalization"] == LABEL_CFG and cfg["eval"]["eval_batch_size"] == 8
            and cfg["model"]["gen_max_new_tokens"] == 64, "training/decode protocol mismatch")
    weights = run/"adapter/adapter_model.safetensors"
    adapter = read(run/"adapter/adapter_config.json")
    require(adapter["r"] == 16 and adapter["lora_alpha"] == 32 and adapter["lora_dropout"] == .05
            and set(adapter["target_modules"]) == {"q_proj", "v_proj"}, "wrong LoRA")
    meta = dict(run_id=spec["run_id"], method=cfg["v6_method"], seed=cfg["seed"],
                order=order, backbone=backbone, mode=mode, adapter_sha256=sha256(weights),
                model_sha256=spec["model_identity"], config_sha256=sha256(run/"config_snapshot.yaml"),
                holdout_sha256=read(LOCK)["sha256"], archive_sha256=sha256(run/"eval_debug/eval_segment_037.json.gz"))
    for marker in run.glob("*complete.json"):
        recorded = read(marker).get("adapter_sha256")
        require(recorded is None or recorded == meta["adapter_sha256"], "adapter digest mismatch")
    return cfg, meta


def _dataset(assets, order, mode):
    from core.data import _parse_stream_json, _parse_example

    fresh = load_locked(assets)
    base = assets/"benchmark"/("v4_order_"+order.lower())
    manifest = read(base/"manifest.json")
    spec = manifest["streams"]["instrdialogpp"]
    file = base/spec["path"]
    locked = read(LOCK.with_name("order_manifest.json"))["orders"][order]
    require(spec["sha256"] == locked["sha256"] and sha256(base/"manifest.json") == locked["manifest_sha256"],
            "order identity changed")
    require(manifest["order_seed"] == ORDERS[order] and spec["canonical_sha256"] == read(LOCK)["inputs"]["instrdialogpp"]
            and sha256(file) == spec["sha256"], "evaluation data changed")
    segments = _parse_stream_json(str(file)).stream
    require([s.segment_id for s in segments] == list(range(38)) and set(fresh) == {s.segment_name for s in segments}
            and sum(len(s.eval) for s in segments) == 1890, "formal coverage")
    if mode == "E2":
        segments = [replace(s, eval=[_parse_example(r) for r in fresh[s.segment_name]["examples"]])
                    for s in segments if fresh[s.segment_name]["examples"]]
    return segments, fresh, spec["sha256"]


def _load_adapter(model, cfg, folder):
    import torch
    from core.models.lora_wrapper import build_lora_wrapper
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    wrap = build_lora_wrapper(model, cfg)
    state = load_file(str(folder/"adapter_model.safetensors"), device="cpu")
    set_peft_model_state_dict(wrap.peft_model, state, adapter_name="default")
    loaded = get_peft_model_state_dict(wrap.peft_model, adapter_name="default", save_embedding_layers=False)
    require(loaded.keys() == state.keys() and state and all(torch.equal(t.cpu(), state[k]) for k, t in loaded.items()),
            "LoRA restoration did not match the saved weights")
    model.model.requires_grad_(False)
    model.model.eval()
    return wrap


def _model(assets, cfg, run):
    from core.models.base_model import build_backbone
    from core.utils import set_seed
    from scripts.reproduce import MODELS

    set_seed(cfg["seed"])
    path = assets/"models"/MODELS[cfg["v31"]["backbone"]]
    settings = dict(cfg["model"], hf_model_name_or_path=str(path))
    model = build_backbone(settings, mode=cfg["mode"], seed=cfg["seed"])
    model.tokenizer.truncation_side = "left"
    _load_adapter(model, cfg["lora"], run/"adapter")
    if cfg["v31"]["gradient_checkpointing"]:
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def continuation_lengths(sequences, width, stop):
    ids = set(stop if isinstance(stop, (list, tuple)) else [stop])
    return [next((i+1 for i, x in enumerate(row[width:]) if x in ids), len(row)-width)
            for row in sequences]


@contextmanager
def _count_tokens(model):
    """Observe the original batched generation results before text decoding."""
    original = model.generate
    lengths = []

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        lengths.extend(continuation_lengths(out.tolist(), kwargs["input_ids"].shape[-1],
                                            kwargs["generation_config"].eos_token_id))
        return out

    model.generate = wrapped
    try:
        yield lengths
    finally:
        model.generate = original


def _save(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        f.write(gzip.compress(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), mtime=0))
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def _read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def _file(out, i):
    return out/f"task_{i:03d}.json.gz"


def _measure(model, segment, mode, identity, out):
    import torch
    from core.evaluate import _eval_segment
    torch.cuda.synchronize()
    start = time.monotonic()
    retries = len(model.retries)
    with _count_tokens(model.model) as lengths:
        _, _, _, examples = _eval_segment(model=model, segment=segment, max_new_tokens=64, router=None,
                                          lora_bank=None, segment_id=37, normalization_cfg=normalization(mode))
    torch.cuda.synchronize()
    require(len(lengths) == len(examples) == len(segment.eval), "generation coverage")
    _save(_file(out, segment.segment_id), dict(identity=identity, examples=examples, generated=lengths,
          seconds=time.monotonic()-start, peak_vram_bytes=torch.cuda.max_memory_allocated(),
          retries=model.retries[retries:], next_batch=model._batch_size))


def _archive(run):
    grouped = defaultdict(list)
    data = _read(run/"eval_debug/eval_segment_037.json.gz")
    for row in data["examples"]:
        grouped[row["source_segment_name"]].append(row)
    require(len(grouped) == 38 and len(data["examples"]) == 1890, "invalid training archive")
    return grouped


def _stats(segment, task, mode, checkpoint, archive):
    from core.data import example_golds
    from core.evaluate import _resolve_eval_max_new_tokens
    from core.normalize_answer import normalize_for_eval

    examples = checkpoint["examples"]
    policy = normalization(mode)
    limit = _resolve_eval_max_new_tokens(max_new_tokens=64, eval_examples=segment.eval, normalization_cfg=policy)
    require(len(checkpoint["generated"]) == len(examples) == len(segment.eval)
            and all(0 < n <= limit for n in checkpoint["generated"]), "number of generated tokens")
    different = shifted = 0
    changed_rows = []
    for j, (row, expected) in enumerate(zip(examples, segment.eval, strict=True)):
        pred = normalize_for_eval(row["raw_generated_output"], cfg=policy)
        golds = example_golds(expected)
        require(row["source_example_idx"] == j and row["source_segment_name"] == segment.segment_name
                and row["source_segment_id"] == segment.segment_id and row["effective_max_new_tokens"] == limit
                and row["gold_outputs"] == golds and row["instruction"] == expected.instruction
                and row["input_text"] == expected.input and row["normalized_prediction"] == pred
                and row["strict_match"] == any(pred == normalize_for_eval(g, cfg=policy) for g in golds)
                and row["normalized_gold"] == normalize_for_eval(row["gold_output"], cfg=policy),
                "evaluation record mismatch")
        if mode != "E2":
            baseline = archive[j]
            require(baseline["input_text"] == row["input_text"] and baseline["gold_outputs"] == golds
                    and baseline["source_example_idx"] == j and baseline["source_segment_id"] == segment.segment_id
                    and baseline["instruction"] == row["instruction"]
                    and (mode != "E0" or baseline["effective_max_new_tokens"] == limit), "archive mismatch")
            if baseline["raw_generated_output"] != row["raw_generated_output"]:
                different += 1
                changed_rows.append(j)
            shifted += baseline["strict_match"] != row["strict_match"]
    label_rows, f1, balanced, unknown = classes(task["labels"], examples)
    n, correct = len(examples), sum(e["strict_match"] for e in examples)
    return dict(task=segment.segment_name, task_index=segment.segment_id, kind=task["kind"],
                fresh_available=bool(task["examples"]), limit=limit, n=n, correct=correct, Acc=correct/n,
                macro_f1=f1, balanced_accuracy=balanced, invalid_labels=unknown,
                archive_correct=sum(e["strict_match"] for e in archive) if mode != "E2" else None,
                changed_indices=changed_rows, generated_tokens=sum(checkpoint["generated"]), seconds=checkpoint["seconds"],
                peak_vram_bytes=checkpoint["peak_vram_bytes"], retries=len(checkpoint["retries"]),
                vs_archive_changed_text=different if mode != "E2" else None,
                vs_archive_changed_strict=shifted if mode != "E2" else None, labels=label_rows)


def _summarize(out, stats, meta):
    mode = meta["mode"]
    common = [r for r in stats if r["fresh_available"]]
    cls = [r for r in common if r["kind"] == "class"]
    lock = read(LOCK)
    require(len(common) == lock["usable_tasks"] and sum(r["n"] for r in stats) ==
            (lock["fresh_n"] if mode == "E2" else 1890), "invalid prediction coverage")
    summary = dict(**meta, tasks=len(stats), common_tasks=len(common), class_tasks=len(cls),
                   Acc=fmean(r["Acc"] for r in stats), common_Acc=fmean(r["Acc"] for r in common),
                   class_macro_f1=fmean(r["macro_f1"] for r in cls),
                   class_balanced_accuracy=fmean(r["balanced_accuracy"] for r in cls),
                   peak_vram_bytes=max(r["peak_vram_bytes"] for r in stats),
                   **{k: sum(r[k] for r in stats) for k in ("n", "correct", "generated_tokens", "seconds", "retries")})
    for metric in ("vs_archive_changed_text", "vs_archive_changed_strict"):
        summary[metric] = sum(r[metric] for r in stats) if mode != "E2" else None
    summary["archive_Acc"] = fmean(r["archive_correct"]/r["n"] for r in stats) if mode != "E2" else None
    summary["delta_archive_pp"] = 100*(summary["Acc"]-summary["archive_Acc"]) if mode != "E2" else None
    return dict(summary=summary, tasks=stats, evidence=digest([sha256(_file(out, r["task_index"])) for r in stats]))


def _audit(assets, out, run, meta):
    segments, fresh, checksum = _dataset(assets, meta["order"], meta["mode"])
    archive = _archive(run)
    identity = digest([meta, checksum])
    stats = []
    for s in segments:
        checkpoint = _read(_file(out, s.segment_id))
        require(checkpoint["identity"] == identity, "checkpoint belongs to another task run")
        stats.append(_stats(s, fresh[s.segment_name], meta["mode"], checkpoint, archive[s.segment_name]))
    return _summarize(out, stats, meta)


def validate(out: Path, run: Path, order: str, backbone: str, mode: str, assets=None):
    cfg, meta = _configure(run, order, backbone, mode)
    if assets is None:
        assets = Path(cfg["model"]["hf_model_name_or_path"]).parent.parent
    result = _audit(assets, out, run, meta)
    require(result == read(out/"complete.json"), "fresh aggregate differs from private evidence")
    return result["summary"]


def evaluate(assets, run, out, order, backbone, mode):
    import torch
    from core.v4_evaluate import BatchedEvalModel
    require(not out.resolve().is_relative_to(ROOT), "private output must stay outside Git")
    cfg, meta = _configure(run, order, backbone, mode)
    segments, _, checksum = _dataset(assets, order, mode)
    out.mkdir(exist_ok=True, parents=True)
    identity = digest([meta, checksum])
    model = None
    size = 8
    for i, s in enumerate(segments):
        path = _file(out, s.segment_id)
        if path.is_file():
            old = _read(path)
            require(old["identity"] == identity, "different completed task signature")
            size = old["next_batch"]
        else:
            if model is None:
                torch.cuda.reset_peak_memory_stats()
                model = BatchedEvalModel(_model(assets, cfg, run), size)
            _measure(model, s, mode, identity, out)
        print(mode, meta["run_id"], i+1, "/", len(segments), flush=True)
    result = _audit(assets, out, run, meta)
    atomic_json(out/"complete.json", result)
    print(json.dumps(result["summary"], allow_nan=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "run", "out"):
        cli.add_argument("--"+arg, type=Path, required=True)
    cli.add_argument("--order", choices=ORDERS, required=True)
    cli.add_argument("--backbone", choices=("llama", "qwen"), required=True)
    cli.add_argument("--mode", choices=MODES, required=True)
    evaluate(**vars(cli.parse_args()))

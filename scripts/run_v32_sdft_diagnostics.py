"""Audit the existing SDFT adaptation with fit and monitor examples only."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import time

import yaml

from scripts.v31_matrix import ROOT
from scripts.v3c_repro_instrument import atomic_json


TRIALS = (("sdft_overfit8", 1, 8, 4), ("sdft_single", 1, 45, 1), ("sdft_multi", 2, 45, 1),
          ("ce_single", 1, 45, 1), ("ce_opsd_single", 1, 45, 1))


def prediction_audit(previous, tokenizer):
    from collections import Counter
    from core.normalize_answer import basic_answer_normalize

    state = json.loads((previous / "status.json").read_text())
    rows = []
    for run_id, record in state.items():
        if "sdft_reference_" not in run_id or record["status"] != "completed":
            continue
        path = Path(record["result_dir"])
        dump = sorted((path / "eval_debug").glob("eval_segment_*.json"))[-1]
        examples = json.loads(dump.read_text())["examples"]
        rates = Counter()
        for item in examples:
            raw = item["raw_generated_output"]
            text = basic_answer_normalize(raw)
            gold = item["normalized_gold"]
            cap = item["effective_max_new_tokens"]
            rates["empty"] += not raw.strip()
            rates["thinking_prefix"] += bool(re.match(r"\s*(thinking process|reasoning)\s*:", raw, re.I))
            rates["strict_match"] += item["strict_match"]
            rates["possible_embedded_gold"] += bool(gold and len(gold) > 2 and gold in text and not item["strict_match"])
            rates["repetition"] += bool(re.search(r"(.{12,50})\1\1", raw, re.S))
            output_tokens = len(tokenizer(raw, add_special_tokens=False)["input_ids"])
            rates["at_or_near_cap"] += output_tokens >= cap - 1
            rates["prompt_exceeds_context"] += len(tokenizer(
                item["formatted_infer_prompt"], add_special_tokens=False,
            )["input_ids"]) > 2048
        rows.append({"run_id": run_id, "examples": len(examples), "counts": dict(rates),
                     "termination_tokens_available": all("generated_continuation_ids" in x for x in examples)})
    return rows


def main():
    from types import SimpleNamespace
    import gc
    import torch
    from transformers import AutoTokenizer
    from baselines.sdft import SDFTEMAMethod
    from core.evaluate import evaluate_stream
    from core.models.base_model import build_backbone
    from core.models.lora_wrapper import build_lora_wrapper
    from core.train import _load_stream
    from methods.pgdr import split_train_holdout
    from methods.v31_replay import V31Replay

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "model-root", "data-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    destination = args.root / "sdft_diagnostics"
    destination.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_root, local_files_only=True)
    atomic_json(destination / "existing_prediction_audit.json", prediction_audit(args.previous, tok))
    original = ROOT / "configs/v3_1/v31_sdft_reference_ema_adapter_forward_kl_instrdialog_seed456.yaml"

    for name, tasks, cap, epochs in TRIALS:
        output = destination / f"{name}.json"
        if output.is_file():
            continue
        cfg = yaml.safe_load(original.read_text())
        cfg["model"]["hf_model_name_or_path"] = str(args.model_root)
        cfg["paths"]["processed_stream_dir"] = str(args.data_root / "instrdialog")
        cfg["data"]["max_segments"] = tasks
        sdft = name.startswith("sdft")
        cfg["v31"]["policy"] = "sdft" if sdft else "matched_current"
        cfg["ce_opsd"]["lambda_opsd"] = 0.2 if name == "ce_opsd_single" else 0.0
        loaded = _load_stream(cfg, mode="baseline", logger=SimpleNamespace(log=lambda *_: None)).stream
        data = []
        for segment in loaded:
            fit, monitor, _ = split_train_holdout(segment.train, segment_id=segment.segment_id, seed=456, holdout_n=5)
            data.append((fit[:cap], replace(segment, eval=monitor)))
        print(f"Starting training-only diagnostic {name}", flush=True)
        started = time.monotonic()
        model = build_backbone(cfg["model"], mode="baseline", seed=456)
        lora = build_lora_wrapper(model, cfg["lora"])
        method = SDFTEMAMethod(cfg) if sdft else V31Replay(cfg)
        init = None
        updates = []
        if sdft:
            method.prepare_adapters(lora)
            students, teachers = method._parameters(lora)
            init = {"equal": all(torch.equal(students[k], teachers[k]) for k in students),
                    "teacher_frozen": all(not p.requires_grad for p in teachers.values()),
                    "optimizer_matches_students": {id(p) for p in students.values()} ==
                    {id(p) for g in lora._optimizer.param_groups for p in g["params"]}}
            assert all(init.values())
        original_step = lora.step_adapter

        def observed_step():
            if sdft:
                assert lora.get_active_adapter_name() == "default" and all(p.grad is None for p in teachers.values())
            stats = original_step()
            updates.append(stats)
            return stats

        lora.step_adapter = observed_step
        stages = []
        seen = []
        for fit, monitor in data:
            teacher_ema_verified = None
            before = {k: v.clone() for k, v in method.ema_shadow.items()} if sdft else {}
            metrics = method.train_presentations(train_examples=fit, model=model, lora=lora, lr=2e-4,
                                                 epochs=epochs, batch_size=2)
            if sdft:
                teacher_ema_verified = all(torch.equal(teachers[k].detach().cpu(), v.to(teachers[k].dtype))
                                           for k, v in method.ema_shadow.items())
                assert teacher_ema_verified and any(not torch.equal(before[k], v) for k,v in method.ema_shadow.items())
            seen.append(monitor)
            result = evaluate_stream(model=model, segments_seen=seen, max_new_tokens=64,
                                     segment_id=monitor.segment_id, normalization_cfg=cfg["eval_normalization"])
            stages.append({"fit_examples":len(fit), "monitor_examples":5, "train":metrics,
                           "monitor_accuracy":result["current_score"], "monitor_f1":result["token_f1_mean"],
                           "ema_matches_teacher":teacher_ema_verified})
        assert any(step["lora_params_changed"] for step in updates)
        atomic_json(output, {"trial":name, "initialization":init, "stages":stages,
                             "updates":updates, "gpu_wall_seconds":time.monotonic()-started})
        del model, lora, method, original_step, observed_step
        if sdft:
            del students, teachers
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Run repeated one-task frozen-v3c audits with observational training hooks."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from functools import wraps
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def child():
    reference = Path(sys.argv[2]).resolve()
    config = Path(sys.argv[4])
    destination = config.with_name("trace.json")
    sys.path.insert(0, str(reference))
    import numpy as np
    import torch
    from baselines.basic_baselines.ce_opsd import method as ce_opsd
    from baselines.basic_baselines.opsd import method as opsd
    from baselines.basic_baselines.ce_opsd_replay.method import CeOpsdReplayMethod
    from core import train
    import v3c_repro_instrument as io

    def tensor_hash(tensor):
        buffer = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
        return hashlib.sha256(memoryview(buffer)).hexdigest()

    def rng_state():
        return {
            "python": io.hash_rows(random.getstate()),
            "numpy": io.hash_rows(repr(np.random.get_state())),
            "torch": tensor_hash(torch.get_rng_state()),
            "cuda": [tensor_hash(state) for state in torch.cuda.get_rng_state_all()],
        }

    def named_parameters(lora):
        return {name: value for name, value in lora.peft_model.named_parameters() if "lora_" in name}

    def adapter_hash(lora):
        return io.hash_rows({name: tensor_hash(t) for name, t in named_parameters(lora).items()})

    trace = {
        "ce_encoding": [], "rollouts": [], "opsd": [], "teacher_forwards": [], "training_order": [],
        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                    "deterministic": torch.are_deterministic_algorithms_enabled(),
                    "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "allow_tf32": torch.backends.cuda.matmul.allow_tf32},
    }
    build = train.build_lora_wrapper
    encode = ce_opsd._encode_supervised
    training_examples = CeOpsdReplayMethod._training_examples
    run_opsd = ce_opsd.run_opsd_step
    teacher = opsd._teacher_forward_logits

    @wraps(build)
    def build_adapter(model, cfg):
        lora = build(model, cfg)
        params = named_parameters(lora)
        trace["initial_adapter"] = adapter_hash(lora)
        trace["initial_rng"] = rng_state()
        trace["active_adapter"] = lora.get_active_adapter_name()
        trace["trainable_names"] = [name for name, p in params.items() if p.requires_grad]
        trace["trainable_parameters"] = sum(p.numel() for p in params.values() if p.requires_grad)
        step = lora.step_adapter
        sample = model.sample_rollouts

        @wraps(sample)
        def rollout(*args, **kwargs):
            tokens = sample(*args, **kwargs)
            trace["rollouts"].append(tokens)
            return tokens

        @wraps(step)
        def optimizer_step():
            if "first_update" in trace:
                return step()
            trace["first_gradient"] = {
                n: {"sha256": tensor_hash(p.grad), "finite": bool(torch.isfinite(p.grad).all())}
                for n, p in params.items() if p.grad is not None
            }
            result = step()
            trace["first_update"] = result
            trace["updated_adapter"] = adapter_hash(lora)
            opt = lora._optimizer.state_dict()
            trace["optimizer"] = {
                "param_groups": opt["param_groups"],
                "state": {k: {name: tensor_hash(v.reshape(-1)) if isinstance(v, torch.Tensor) else v
                              for name, v in state.items()} for k, state in opt["state"].items()},
            }
            return result

        model.sample_rollouts = rollout
        lora.step_adapter = optimizer_step
        trace["rng_before_training"] = rng_state()
        trace["_lora"] = lora
        return lora

    @wraps(training_examples)
    def capture_examples(self, *args, **kwargs):
        trace["rng_before_selection"] = rng_state()
        examples = training_examples(self, *args, **kwargs)
        trace["rng_after_selection"] = rng_state()
        trace["training_order"] = [io.hash_rows([e.instruction, e.input, e.outputs]) for e in examples]
        return examples

    @wraps(encode)
    def capture_encoding(model, tokenizer, ins, inp, target, max_len):
        out = encode(model, tokenizer, ins, inp, target, max_len)
        trace["ce_encoding"].append({
            "example_sha256": io.hash_rows([ins, inp]), "reference_sha256": io.hash_rows(target),
            "token_ids": out.full_ids, "labels": out.labels,
        })
        return out

    @wraps(run_opsd)
    def capture_opsd(**kwargs):
        out = run_opsd(**kwargs)
        trace["opsd"].append({
            "teacher_source": kwargs.get("teacher_source", "base"),
            "teacher_reference_sha256": [io.hash_rows(r) for r in kwargs["b_targets"]],
            **{k: v for k, v in out.items() if k != "loss_tensor"},
        })
        return out

    @wraps(teacher)
    def capture_teacher(model, lora, ids, mask, **kwargs):
        out = teacher(model, lora, ids, mask, **kwargs)
        trace["teacher_forwards"].append({
            "requires_grad": out.requires_grad, "lengths": mask.sum(-1).tolist(), "input_ids": ids.cpu().tolist(),
        })
        return out

    train.build_lora_wrapper = build_adapter
    CeOpsdReplayMethod._training_examples = capture_examples
    ce_opsd._encode_supervised = capture_encoding
    ce_opsd.run_opsd_step = capture_opsd
    opsd._teacher_forward_logits = capture_teacher
    sys.argv[:] = [sys.argv[0], str(reference), "--config", str(config)]
    try:
        io.main()
    finally:
        if "_lora" in trace:
            trace["final_adapter"] = adapter_hash(trace.pop("_lora"))
        io.atomic_json(destination, trace)


def main():
    from scripts.run_v31_queue import file_manifest
    from scripts.v3c_repro_instrument import atomic_json, hash_rows

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "model-root", "data-root"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    directory = args.root / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    with (args.root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        revision = subprocess.check_output(["git", "-C", str(args.frozen), "rev-parse", "HEAD"], text=True).strip()
        expected = "9d94b1449ac386cdc178c7fbede260fe3833d3fe"
        if revision != expected:
            raise RuntimeError("Unexpected v3c diagnostic source revision")
        model_files = file_manifest(args.model_root)
        atomic_json(directory / "model_and_tokenizer.json", model_files)
        statuses = directory / "status.json"
        state = json.loads(statuses.read_text()) if statuses.is_file() else {}
        for stream in ("instrdialog", "instrdialogpp"):
            for objective in ("ce", "opsd"):
                for letter in "RUP":
                    for repetition in (1, 2):
                        source = f"v3c_{letter}_{objective}_{stream}_seed456"
                        name = f"v32_first_{letter}_{objective}_{stream}_rep{repetition}"
                        if state.get(name, {}).get("status") == "completed":
                            continue
                        work = directory / name
                        if work.exists():
                            work = work / str(time.time_ns())
                        work.mkdir(parents=True)
                        cfg = yaml.safe_load((args.frozen / "configs" / f"{source}.yaml").read_text())
                        cfg["paths"].update(processed_stream_dir=str(args.data_root / stream), results_dir=str(work))
                        cfg["model"]["hf_model_name_or_path"] = str(args.model_root)
                        cfg["output"].update(run_name=name, save_final_adapter=False)
                        cfg["data"]["max_segments"] = 1
                        checkpoint = work / "resume.pt"
                        cfg["reproduction"] = {"expected_tasks": 1, "identity": hash_rows(name), "checkpoint": str(checkpoint)}
                        config = work / "config.yaml"
                        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                        entry = {"status": "running", "source": source, "path": str(work)}
                        state[name] = entry
                        atomic_json(statuses, state)
                        print(f"Starting {name}", flush=True)
                        started = time.monotonic()
                        with (work / "console.log").open("w") as log:
                            rc = subprocess.run(
                                [sys.executable, __file__, "--child", str(args.frozen), "--config", str(config)],
                                env={**os.environ, "PYTHONHASHSEED": "456", "PYTHONDONTWRITEBYTECODE": "1",
                                     "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                                stdout=log, stderr=subprocess.STDOUT,
                            ).returncode
                        trace = work / "trace.json"
                        final = work / "runs" / name / "final_metrics.json"
                        entry.update(status="completed" if rc == 0 and trace.is_file() and final.is_file() else "failed",
                                     exit_code=rc, gpu_wall_seconds=time.monotonic()-started)
                        atomic_json(statuses, state)
                        if entry["status"] == "completed":
                            checkpoint.unlink(missing_ok=True)
                        print(f"{name} {entry['status']}", flush=True)


if __name__ == "__main__":
    child() if sys.argv[1:2] == ["--child"] else main()

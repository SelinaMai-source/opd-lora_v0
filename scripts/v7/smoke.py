"""Isolated synthetic intervention. Only CPU substitutes generation."""
import argparse
import tempfile
from pathlib import Path

import torch

from core.data import Example, Segment
from core.models.base_model import build_backbone
from core.models.lora_wrapper import build_lora_wrapper
from core.utils import set_seed
from methods.pgdr import split_train_holdout
from methods.v7_replay import V7Replay
from scripts.v7.protocol import registration


def segment(i, gold="yes"):
    instruction = "Return only the single word yes. Do not explain."
    examples = [Example(instruction, f"Item {i}-{j}. Answer yes.", gold) for j in range(50)]
    return Segment(i, f"task{i}_fixture", examples, [], i)


def scenario(cfg, model, n, incoming=None):
    method = V7Replay(cfg)
    for i in range(n):
        missed = str(i) == incoming
        task = segment(i, "no" if missed else "yes")
        fit, hold, _ = split_train_holdout(task.train, segment_id=i, seed=456, holdout_n=5)
        method._memories.append(method._build_memory(task, model, None, fit))
        method._holdouts[i] = hold
        method._v7_original_ids[i] = (str(i), task.segment_name)
        base = dict.fromkeys(map(str, range(5)), float(missed))
        low = dict.fromkeys(base, 0.)
        method._v7_monitor[i] = dict(baseline=base, previous=low, latest=low)
        method._forgetting_by_segment[i] = 0.
    presentations = method._training_examples(segment=segment(n), model=model, lora=None)
    return method, presentations, method._last_replay_log["jrd"]


def paired_fixture(configs, model):
    for n in range(12, 19):
        _, _, initial = scenario(configs["Local"], model, n)
        if initial["donor"] is not None:
            choices = set(initial["external"][str(initial["donor"])]) - {str(n-1), str(n-2)}
            if choices:
                incoming = min(choices)
                break
    else:
        raise RuntimeError("No legal test fixture")
    plans = {m: scenario(cfg, model, n, incoming) for m, cfg in configs.items()}
    ce, joint = plans["CE-Swap"][2], plans["Joint"][2]
    assert ce["final"] == joint["final"] and joint["exchanged"]
    assert ce["targets"] == joint["top"] and joint["targets"] == [ce["targets"][0], incoming]
    assert ce["selected"] != joint["selected"]
    assert plans["C+"][2]["final"] == plans["Local"][2]["final"] == joint["initial"]
    pos = joint["donor"]
    assert plans["Joint"][1][pos].output == "no" and plans["Local"][1][pos].output == "yes"
    assert plans["Joint"][1] == plans["CE-Swap"][1]
    print("Paired CE exchange, targets", ce["selected"], joint["selected"], flush=True)
    return plans


def run(gpu_assets=None):
    configs = {row["method"]: cfg for row,cfg,_ in registration() if row["seed"] == 456}
    with tempfile.TemporaryDirectory() as tmp:
        if gpu_assets:
            model_path = gpu_assets/"models"/"Meta-Llama-3.1-8B-Instruct"
        else:
            from scripts.smoke_v4_cpu import fixture
            fixture(Path(tmp))
            model_path = Path(tmp)/"tiny"
        set_seed(456)
        model_cfg = configs["C+"]["model"].copy()
        model_cfg.update(hf_model_name_or_path=str(model_path))
        if not gpu_assets:
            model_cfg.update(device="cpu", torch_dtype="float32", max_seq_len=128)
        model = build_backbone(model_cfg, mode="baseline", seed=456, debug_loading="dummy")
        model.tokenizer.truncation_side = "left"
        lora = build_lora_wrapper(model, configs["C+"]["lora"])
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        if not gpu_assets:
            model.sample_rollouts = lambda prompts, **kwargs: [[4,2] for _ in prompts]
        plans = paired_fixture(configs, model)
        for name in ("C+", "Joint"):
            method, examples, _ = plans[name]
            result = method.train_presentations(train_examples=examples, model=model, lora=lora,
                                                lr=2e-4, epochs=1, batch_size=2)
            observed = tuple(result[k] for k in ("attempted_rollouts", "student_prefix_js",
                                                  "gold_prefix_js", "effective_js_rows", "teacher_calls"))
            print(name, "attempts/student/gold/effective/calls", observed, flush=True)
            assert result["supervised_examples"] == 56 and result["batches"] == 28
            if name == "C+":
                assert observed == (0,0,0,0,0)
            else:
                assert observed[:4] == (2,1,1,2) and observed[4] > 0
        print("PASS", model.device, torch.cuda.max_memory_allocated() if gpu_assets else 0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--gpu-assets", type=Path)
    run(cli.parse_args().gpu_assets)

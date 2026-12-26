"""Use isolated two-task fixtures. Only CPU generation is stubbed."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import yaml

from methods.rrd import FINAL_ARMS
from scripts.reproduce import load
from scripts.run_v4 import validate_v4
from scripts.v6_final.protocol import LOCK, prepare, registration


def fixture_config(code, *, assets=None, work=None):
    if assets:
        row = next(i for i in registration() if i[0]["code"] == code and i[0]["order"] == "B"
                   and i[0]["seed"] == 456 and i[0]["backbone"] == "llama")
        cfg = prepare(row, assets, work, work, "gpu-smoke")[0]
    else:
        # Order B C/D are historical v6 adapters. Use their new C-order
        # templates in the tiny fixture. Synthetic rows are unchanged.
        order_seed = 2028 if code in ("C", "D") else 2027
        cfg = next(c for c in load(LOCK/"registered_configs.json").values()
                   if c["v6_method"] == code and c["v31"]["order_seed"] == order_seed
                   and c["v31"]["backbone"] == "llama" and c["seed"] == 456)
    run = "smoke_"+code
    cfg["v31"]["run_id"] = cfg["output"]["run_name"] = run
    return cfg


def tiny(cfg, fixture_root, out, checkpoint, *, interrupt=False, qwen=False):
    """Run one CPU attempt, optionally stopping between training and evaluation."""
    from scripts.smoke_v4_cpu import train, HFCausalLMBackbone
    from core.v4_evaluate import evaluate_stream

    cfg = deepcopy(cfg)
    out.mkdir(parents=True, exist_ok=True)
    cfg["paths"].update(processed_stream_file="toy.json", processed_stream_dir=str(fixture_root),
                        results_dir=str(out))
    cfg["model"].update(device="cpu", torch_dtype="float32", gen_max_new_tokens=2, max_seq_len=128,
                        hf_model_name_or_path=str(fixture_root/("tiny_qwen" if qwen else "tiny")))
    cfg["opsd"]["rollout_max_new_tokens"] = 2
    cfg["v31"].update(execution_identity="smoke-"+cfg["v6_method"], model_identity="smoke")
    cfg["output"]["v31_checkpoint"] = str(checkpoint)
    path = out/"smoke.yaml"
    path.write_text(yaml.safe_dump(cfg))

    def evaluator(**kw):
        if interrupt and kw["segment_id"] == 1:
            raise InterruptedError("Interrupted before evaluation")
        return evaluate_stream(**kw)

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, OPD_RUN_ROOT=str(out)))
        stack.enter_context(patch.object(sys, "argv", ["train", "--config", str(path)]))
        stack.enter_context(patch.object(HFCausalLMBackbone, "generate",
                                         lambda self, prompts, *a, **kw: ["yes"] * len(prompts)))
        rollout = stack.enter_context(patch.object(HFCausalLMBackbone, "sample_rollouts",
                                     side_effect=lambda prompts, **kw: [[4, 2] for _ in prompts]))
        if not cfg["ce_opsd"]["lambda_opsd"]:
            stack.enter_context(patch("baselines.basic_baselines.ce_opsd.method.run_opsd_step",
                                      side_effect=AssertionError("pure CE attempted a JS/teacher step")))
        stack.enter_context(patch("core.v4_evaluate.evaluate_stream", side_effect=evaluator))
        train()
    run = validate_v4(dict(cfg["v31"], counts=[10, 10]), out)
    expected = 11 if cfg["v6_method"] in ("D", "D+") else 0
    for i in range(2):
        metrics = load(run/f"segment_{i:03d}/train_metrics.json")
        assert metrics["opsd_effective_examples"] == metrics["rollout_sampled_examples"] == i*expected
        assert bool(metrics["teacher_calls"]) == bool(i*expected)
        assert sum(metrics["v6_selected"]) == i*expected and not metrics["v6_decisions"]
        assert len(metrics["holdout_audit"]["v6_probes"]) == i+1
    if not expected:
        rollout.assert_not_called()
    assert (run/"adapter/adapter_model.safetensors").is_file()
    return run


def cpu():
    from scripts.smoke_v4_cpu import fixture

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        fixture(root)
        for code in FINAL_ARMS:
            run = tiny(fixture_config(code), root, root/code, root/(code+".pt"))
            metrics = load(run/"segment_001/train_metrics.json")
            print("PASS CPU", code, metrics["rollout_sampled_examples"], metrics["teacher_calls"], flush=True)


def gpu(assets, out):
    out.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=out, prefix="smoke_"))
    cfg = fixture_config("D+", assets=assets, work=root)
    src = Path(cfg["paths"]["processed_stream_dir"])/cfg["paths"]["processed_stream_file"]
    data = load(src)
    data["stream"] = [dict(data["stream"][j], segment_id=i, eval=data["stream"][j]["eval"][:10])
                      for i, j in enumerate((7, 28))]
    (root/"tiny.json").write_text(json.dumps(data))
    cfg["paths"].update(processed_stream_dir=str(root), processed_stream_file="tiny.json")
    path = root/"smoke.yaml"
    path.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable, "-B", "-u", "-m", "core.trainer", "--config", str(path)],
                   check=True, env=dict(os.environ, OPD_RUN_ROOT=str(root), PYTHONHASHSEED="456"))
    run = validate_v4(dict(cfg["v31"], counts=[10, 10]), root)
    metrics = load(run/"segment_001/train_metrics.json")
    assert metrics["rollout_sampled_examples"] == sum(metrics["v6_eligible"]) > 1
    assert metrics["v6_selected"] == metrics["v6_eligible"] and not metrics["v6_decisions"]
    assert metrics["training_peak_gpu_bytes"] > 0
    assert len(metrics["holdout_audit"]["v6_probes"]) == 2
    assert (run/"adapter/adapter_model.safetensors").is_file()
    print("PASS GPU D+", {k: metrics[k] for k in ("rollout_sampled_examples", "opsd_effective_examples",
                                                 "teacher_calls", "training_peak_gpu_bytes")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-assets", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.gpu_assets:
        gpu(args.gpu_assets.resolve(), args.out.resolve())
    else:
        cpu()

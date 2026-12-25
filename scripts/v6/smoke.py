"""Offline Phase 1 integration checks. Smoke data never enter the formal directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import yaml

from scripts.reproduce import load
from scripts.run_v4 import validate_v4
from scripts.v6.protocol import prepare, registration


def cpu():
    from scripts.smoke_v4_cpu import fixture, train, HFCausalLMBackbone
    with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, OPD_RUN_ROOT=temp):
        root = Path(temp)
        fixture(root)
        for row, cfg, _ in registration()[:5]:
            cfg["paths"].update(processed_stream_file="toy.json", processed_stream_dir=temp, results_dir=temp)
            cfg["model"].update(device="cpu", hf_model_name_or_path=str(root/"tiny"),
                                torch_dtype="float32", gen_max_new_tokens=2, max_seq_len=128)
            cfg["opsd"]["rollout_max_new_tokens"] = 2
            cfg["v31"].update(execution_identity="smoke", model_identity="smoke")
            cfg["output"]["v31_checkpoint"] = str(root/(row["code"]+".pt"))
            path = root/"smoke.yaml"
            path.write_text(yaml.safe_dump(cfg))
            with (patch.object(sys, "argv", ["train", "--config", str(path)]),
                  patch.object(HFCausalLMBackbone, "generate",
                               lambda self, prompts, *a, **kw: ["yes"] * len(prompts)),
                  patch.object(HFCausalLMBackbone, "sample_rollouts",
                               lambda self, prompts, *a, **kw: [[4, 2] for _ in prompts])):
                train()
            run = validate_v4(dict(cfg["v31"], counts=[10, 10]), root)
            metrics = load(run/"segment_001/train_metrics.json")
            expected = {"C": 0, "D": 11}.get(row["code"], 1)
            assert metrics["opsd_effective_examples"] == metrics["rollout_sampled_examples"] == expected
            assert (run/"adapter/adapter_model.safetensors").is_file()
            print("PASS CPU", row["code"], expected, flush=True)


def gpu(assets, out):
    # Two compatible source tasks from the frozen file, ten validation rows each.
    root = Path(tempfile.mkdtemp(dir=out, prefix="smoke_"))
    cfg, _ = prepare(registration()[4], assets, root, root, "gpu-smoke")
    src = Path(cfg["paths"]["processed_stream_dir"])/cfg["paths"]["processed_stream_file"]
    data = load(src)
    data["stream"] = [dict(data["stream"][j], segment_id=i, eval=data["stream"][j]["eval"][:10])
                      for i, j in enumerate((7, 28))]
    (root/"tiny.json").write_text(json.dumps(data))
    cfg["paths"].update(processed_stream_dir=str(root), processed_stream_file="tiny.json")
    path = root/"smoke.yaml"
    path.write_text(yaml.safe_dump(cfg))
    print("GPU smoke", root, flush=True)
    subprocess.run([sys.executable, "-B", "-u", "-m", "core.trainer", "--config", str(path)],
                   check=True, env=dict(os.environ, OPD_RUN_ROOT=str(root), PYTHONHASHSEED="456"))
    run = validate_v4(dict(cfg["v31"], counts=[10, 10]), root)
    metrics = load(run/"segment_001/train_metrics.json")
    assert metrics["rollout_sampled_examples"] == 1 and metrics["training_peak_gpu_bytes"] > 0
    assert (run/"adapter/adapter_model.safetensors").is_file()
    print("PASS GPU", {k: metrics[k] for k in ("rollout_sampled_examples", "opsd_effective_examples",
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

"""Exercise v4 with synthetic inputs, a tiny random Llama and real LoRA updates.

Run offline with the auxiliary packages and encoders available. Generation is
stubbed to exercise positive gates deterministically. No task scores are kept.
"""
import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
import yaml
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from core.models.base_model import HFCausalLMBackbone
from core.train import main as train
from scripts.run_v4 import ADAPTATIONS, CONTROLS, PHASE0, config, export_summary, validate_v4


def fixture(root, *, acl_main=False):
    torch.manual_seed(456)
    words = ["[PAD]", "[UNK]", "[EOS]", "[BOS]", "yes", "no", "user", "assistant",
             "ask", "answer", "word", "item", "task", "please"] + list(map(str, range(100)))
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token=words[0], unk_token=words[1],
                                 eos_token=words[2], bos_token=words[3], model_max_length=512)
    tok.chat_template = ("{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}"
                         "{% if m['role']=='assistant' %}{{ eos_token }}{% endif %}{% endfor %}"
                         "{% if add_generation_prompt %}assistant {% endif %}")
    tok.save_pretrained(root / "tiny")
    model = LlamaForCausalLM(LlamaConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                             intermediate_size=64, num_hidden_layers=2, vocab_size=128,
                             max_position_embeddings=512, pad_token_id=0, bos_token_id=3, eos_token_id=2))
    model.save_pretrained(root / "tiny")
    if acl_main:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        tok.save_pretrained(root / "tiny_qwen")
        qwen = Qwen2ForCausalLM(Qwen2Config(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                              intermediate_size=64, num_hidden_layers=2, vocab_size=128,
                              max_position_embeddings=512, pad_token_id=0, bos_token_id=3, eos_token_id=2))
        qwen.generation_config.eos_token_id = [2, 127]
        qwen.save_pretrained(root / "tiny_qwen")
    tasks = []
    for sid in range(2):
        examples = [dict(instruction=f"answer task {sid} please", input=f"item {sid} word {i}",
                         output="yes", outputs=["yes"]) for i in range(60)]
        tasks.append(dict(segment_id=sid, segment_name=f"task{sid}_smoke",
                          train=examples[:50], eval=examples[50:]))
    (root / "toy.json").write_text(json.dumps(dict(benchmark="CITB-InstrDialog", version="toy", stream=tasks)))


def exercise(root, name, cfg=None):
    if cfg is None:
        diagnostics = name.startswith("diag_")
        name = name.removeprefix("diag_")
        cfg = config(name, "instrdialog", 456, "toy.json", group="diagnostics" if diagnostics else None)
    diagnostics = cfg["opsd"]["log_diagnostics"]
    tiny = "tiny_qwen" if cfg["v31"]["backbone"] == "qwen" else "tiny"
    if cfg["v31"]["order_seed"] is not None:
        data = json.loads((root / "toy.json").read_text())
        data["stream"] = [dict(task, original_segment_id=task["segment_id"], segment_id=i)
                          for i, task in enumerate(reversed(data["stream"]))]
        (root / "order_b.json").write_text(json.dumps(data))
        cfg["paths"]["processed_stream_file"] = "order_b.json"
    cfg["paths"].update(processed_stream_dir=str(root), results_dir=str(root))
    cfg["model"].update(device="cpu", hf_model_name_or_path=str(root/tiny),
                        torch_dtype="float32", gen_max_new_tokens=2, max_seq_len=128)
    cfg["opsd"]["rollout_max_new_tokens"] = 2
    cfg["v31"].update(execution_identity="smoke", model_identity="smoke")
    cfg["output"]["v31_checkpoint"] = str(root/(cfg["output"]["run_name"]+".pt"))
    path = root / (name+".yaml")
    path.write_text(yaml.safe_dump(cfg))
    def answer(self, prompts, *args, **kwargs):
        assert self.tokenizer.truncation_side == "left"
        return ["yes"] * len(prompts)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", ["train", "--config", str(path)]))
        stack.enter_context(patch.object(HFCausalLMBackbone, "generate", answer))
        stack.enter_context(patch.object(HFCausalLMBackbone, "sample_rollouts",
                                         lambda self, prompts, *a, **kw: [[4, 2] for _ in prompts]))
        if name == "sers":
            # The fixture does not need a pretrained SimCSE encoder.
            stack.enter_context(patch("baselines.v4_history.SERSFixed56._encode",
                                      lambda self, rows: torch.eye(len(rows)).numpy()))
            stack.enter_context(patch("baselines.v4_history.SERSFixed56._infill",
                                      lambda self, fit, model, rng: list(fit[:12])))
        train()
    entry = dict(**cfg["v31"], counts=[10, 10])
    run_dir = validate_v4(entry, root)
    statuses = {entry["run_id"]: dict(status="completed", result_dir=str(run_dir))}
    export_summary(root, [entry], statuses)
    row = json.loads((root / "summary.json").read_text())["measurements"][name+"/instrdialog"][str(cfg["seed"])]
    assert row["batches"] == 51
    if diagnostics:
        report = json.loads((root / "summary.json").read_text())["mechanisms"]
        evidence = report[name + "/instrdialog/" + str(cfg["seed"])]
        assert evidence["cosine"]["n"] > 0
        assert sum(evidence[label]["effective"] for label in
                   ("current", "compatible_replay", "incompatible_replay")) == row["opsd_effective_examples"]
    if name in ("sddr_replay", "sddr_current_replay", "sddr_ce"):
        assert row["opsd_effective_examples"] == {
            "sddr_replay": 11, "sddr_current_replay": 101, "sddr_ce": 0,
        }[name]


def acl_cases():
    from scripts.acl_plan import GROUPS, STREAMS, configs
    streams = {s: {"path": s + "/toy.json"} for s in STREAMS}
    for group in GROUPS:
        seen = set()
        for cfg in configs(group, streams, .5):
            name = cfg["v31"]["method_id"]
            if name not in seen:
                seen.add(name)
                yield group + "/" + name, name, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*")
    parser.add_argument("--acl-main", action="store_true")
    args = parser.parse_args()
    if args.acl_main and args.methods:
        parser.error("Run the ACL matrix or a list of methods")
    methods = args.methods or tuple(PHASE0) + ADAPTATIONS + CONTROLS
    if torch.cuda.is_available():
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' for CPU tests")
    torch.set_num_threads(1)
    failed = []
    with tempfile.TemporaryDirectory() as local, patch.dict(os.environ, OPD_RUN_ROOT=local):
        fixture(Path(local), acl_main=args.acl_main)
        cases = acl_cases() if args.acl_main else ((name, name, None) for name in methods)
        for label, name, cfg in cases:
            try:
                exercise(Path(local), name, cfg)
                print("PASS", label, flush=True)
            except Exception:
                traceback.print_exc()
                print("FAIL", label, flush=True)
                failed.append(label)
            gc.collect()
    if failed:
        raise SystemExit(f"Failures: {failed}")


if __name__ == "__main__":
    main()

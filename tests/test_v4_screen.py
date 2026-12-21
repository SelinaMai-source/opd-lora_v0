from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from baselines.v4_external import current_pool
from core.data import Example, Segment
from core.models.base_model import HFCausalLMBackbone
from methods.opsd import rollout_gate
from scripts.run_v4 import config, first_stage, parse_args, freeze, compare
from scripts.v4_plan import (GROUPS, STREAMS, SEEDS, EXTRA_SEEDS, stage2_plan, model_files,
                             planned_runs, combined_report)
from scripts.v4_review import (gate_counts, enforce_pilot, digest, approve, SCOPES,
                               decision, pilot_review)
from scripts import run_v31_queue as engine


class ReviewTests(unittest.TestCase):
    def test_local_references_are_independent_and_source_rows_unchanged(self):
        cases = [Example("x", str(i), "a", ["a", "b", "c"]) for i in range(50)]
        source = Segment(1, "demo", cases, [])
        protocol = dict(policy="sft", stream="instrdialog", seed=456)
        old = random.getstate()
        try:
            first, _ = current_pool(source, protocol)
            self.assertEqual(random.getstate(), old)
            random.seed(1)
            second, _ = current_pool(source, protocol)
            self.assertEqual(first.train, second.train)
            self.assertEqual(len(first.train), 56)
            self.assertEqual(len(set(e.output for e in first.train)), 3)
            self.assertTrue(all(e.output == "a" for e in source.train))
        finally:
            random.setstate(old)

    def test_gate_ablations(self):
        self.assertFalse(rollout_gate("no", "yes", 0))
        self.assertTrue(rollout_gate("no", "yes", 0, require_positive_f1=False))
        for m in ("yes", "yes no"):
            self.assertTrue(rollout_gate("yes " * 8, m, .1, short_answer_max_words=8))
            self.assertFalse(rollout_gate("yes " * 9, m, .1, short_answer_max_words=8))
            self.assertFalse(rollout_gate("", m, 0, require_positive_f1=False, short_answer_max_words=8))
        self.assertFalse(rollout_gate("yes " * 5, "yes", .1))
        self.assertFalse(rollout_gate("yes " * 13, "yes no x", .1, short_answer_max_words=8))

    def test_two_stream_pilot_never_pools_or_skips_missing_rows(self):
        def counts(a, b):
            return dict(rollout_sampled_examples=a, opsd_effective_examples=b)
        self.assertIsNone(gate_counts([counts(0, 0)])["survival"])
        self.assertTrue(gate_counts([counts(1, 1), counts(9, 2)])["passes"])
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            entries, statuses = [], {}
            for stream, effective in zip(STREAMS, [2, 10]):
                entries.append(dict(stream=stream, run_id=stream, seed=456,
                                    method_id="sddr_replay", counts=[50]))
                statuses[stream] = dict(status="completed", result_dir=str(folder / stream))
                segment = folder / stream / "segment_000"
                segment.mkdir(parents=True)
                (segment/"train_metrics.json").write_text(json.dumps(counts(10, effective)))
            with self.assertRaisesRegex(RuntimeError, "low_survival"):
                enforce_pilot(folder, entries, statuses)
            review = pilot_review(folder, entries, statuses)
            enforce_pilot(folder, entries, statuses, digest(review))
            statuses[STREAMS[0]]["status"] = "failed"
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                enforce_pilot(folder, entries, statuses, digest(review))
            statuses[STREAMS[0]]["status"] = "completed"
            path = folder / STREAMS[0] / "segment_000/train_metrics.json"
            path.write_text(json.dumps(counts(10, 3)))
            enforce_pilot(folder, entries, statuses)
            path.write_text(json.dumps(counts(0, 0)))
            with self.assertRaisesRegex(RuntimeError, "low_survival"):
                enforce_pilot(folder, entries, statuses)

    def test_explicit_approval_binding_and_no_all(self):
        self.assertEqual(parse_args([]).stage, "1")
        for argset in (["--stage", "all"], ["--stage", "2"], ["--winner", SCOPES[0]]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argset)
        pairs = {(name, st, s): .41 if name == SCOPES[0] else .4
                 for name in [*SCOPES,"sddr_ce","u_ce","r_ce"] for st in STREAMS for s in SEEDS}
        summary = dict(completed=36, comparisons=compare(pairs),
                       gates={f"{m}/{st}/{s}": dict(passes=True) for m in SCOPES for st in STREAMS for s in SEEDS})
        self.assertEqual(decision(summary)["eligible"], [SCOPES[0]])
        with self.assertRaises(ValueError):
            approve(summary, SCOPES[1], digest(summary))
        token = digest(summary)
        approve(summary, SCOPES[0], token)
        summary["completed"] = 35
        for stale in (token, digest(summary)):
            with self.assertRaises(ValueError):
                approve(summary, SCOPES[0], stale)

    def test_registration_and_coverage(self):
        rows = first_stage()
        self.assertEqual(len(rows), 36)
        self.assertEqual([r["method_id"] for r in rows[:2]], ["sddr_replay"]*2)
        self.assertEqual(len(stage2_plan(rows)["runs"]), 112)
        self.assertEqual([len(planned_runs(g)) for g in GROUPS], [42, 16, 24, 24, 6])
        self.assertIn("merges.txt", model_files("qwen"))
        for winner in SCOPES:
            ids = set()
            for group in GROUPS:
                for row in planned_runs(group, winner):
                    cfg = config(row["method_id"], row["stream"], row["seed"], "data", group=group)
                    self.assertEqual(cfg["v31"]["stage"], 2)
                    self.assertEqual(cfg["opsd"]["log_diagnostics"], group=="diagnostics")
                    self.assertEqual(cfg["v31"]["backbone"], row["backbone"])
                    if group=="diagnostics":
                        self.assertEqual(row["seed"],456)
                        self.assertIn(row["method_id"], ("r_opsd","sddr_vanilla",winner))
                    ids.add(cfg["v31"]["run_id"])
            self.assertEqual(len(ids),112)
        with tempfile.TemporaryDirectory() as base:
            base=Path(base)
            (base/"manifest.json").write_text("[]")
            with self.assertRaises(RuntimeError):
                freeze(base/"manifest.json", rows)
            args=SimpleNamespace(stage="all", manifest=base/"manifest.json")
            args.manifest.write_text(json.dumps([dict(version="v4",stage=1)]))
            with self.assertRaisesRegex(RuntimeError,"single reviewed"):
                engine.execute(base,base,base,args)

    def test_five_seed_report_cannot_mix_qwen(self):
        def measurements(seeds, score):
            return {"r_ce/instrdialog": {str(s): {"seen_avg_score":score} for s in seeds}}
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            for group,seeds,score in (("extra_seeds",EXTRA_SEEDS,.5),("qwen",SEEDS,.99)):
                dest=root/"stage2"/group
                dest.mkdir(parents=True)
                engine.atomic_json(dest/"summary.json",dict(completed=1,complete={},measurements=measurements(seeds,score)))
            combined_report(root, dict(measurements=measurements(SEEDS,.4)),SCOPES[0])
            out=json.loads((root/"stage2/report.json").read_text())["groups"]["extra_seeds"]
            self.assertAlmostEqual(out["five_seed_accuracy"]["r_ce/instrdialog"]["mean"],.44)

    def test_qwen_stops_without_changing_llama(self):
        import torch
        model=HFCausalLMBackbone.__new__(HFCausalLMBackbone)
        class Tokenizer:
            pad_token_id=1
            eos_token_id=2
            def __call__(self,*a,**k): return dict(input_ids=torch.tensor([[0]]))
        model.tokenizer=Tokenizer()
        model.device=torch.device("cpu")
        model.cfg=SimpleNamespace(gen_num_beams=1,gen_do_sample=False,gen_max_new_tokens=4,max_seq_len=10)
        model.model=SimpleNamespace(training=False,eval=lambda:None,config=SimpleNamespace(model_type="qwen2"),
            generation_config=SimpleNamespace(eos_token_id=[2,1]),
            generate=lambda **kwargs:torch.tensor([[0,7,1,1,1]]))
        self.assertEqual(model._make_generation_config(4).eos_token_id,[2,1])
        self.assertEqual(model.sample_rollouts(["p"]),[[7,1]])
        model.model.config.model_type="llama"
        self.assertEqual(model._make_generation_config(4).eos_token_id,2)

"""CPU-only boundary, tampering and private/public round-trip tests for v7."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from methods.jrd import plan
from scripts.v7 import report as r
from scripts.v7.verify_results import verify


def _run_evidence(root):
    """A synthetic CE run, fully isolated in a test directory."""
    tasks = r.signature()
    rid = r.run_id("C+", 42)
    folder = root/"runs"/rid
    (folder/"adapter").mkdir(parents=True)
    weights = folder/"adapter/adapter_model.safetensors"
    weights.write_bytes(b"synthetic test artifact")
    stamp = dict(method="C+", seed=42, git_sha="a"*40, config_sha256=r._manifest()[rid],
                 wall_seconds=200., adapter_sha256=r.sha256(weights))
    (folder/"v7_complete.json").write_text(json.dumps(stamp))
    (folder/"eval_debug").mkdir()
    for i, (name, n) in tasks.items():
        stage = folder/f"segment_{i:03d}"
        stage.mkdir()
        current = [f"{i}_{k}" for k in range(45)]
        slots = [dict(position=k, stage=k%i, source=str(k%i), source_name=tasks[k%i][0],
                      sha256=f"{k%i}_{k//i%10}", eligible=True, length=20, reference=0, encoding=str(k))
                 for k in range(11 if i else 0)]
        n_old = len(slots)
        scores = {str(j): 0. for j in range(i)}
        p = plan(42, i, "C+", slots, scores, {str(k): {} for k in range(11)})
        p.update(initial=slots, final=slots, scores=scores)
        old = [x["sha256"] for x in slots]
        total = 45+n_old
        steps = (total+1)//2
        log = dict(segment_id=i, segment_name=name, n_current=45, presentations=total,
                   n_replay_actual=n_old, sddr_tau=.2, sddr_epsilon=.25, sddr_task_cap=3,
                   current_ids=current, memory_ids=current[:10], replay_example_sha256=old,
                   replay_task_counts=r.Counter(x["stage"] for x in slots),
                   replay_insertion_positions=list(range(n_old)), jrd=p)
        t = dict(**dict.fromkeys(r.COUNTS, 0), replay_log=log, batches=steps,
                 n_replay=n_old, supervised_examples=total, skipped_unsupervised=0,
                 holdout_in_train=False, holdout_in_memory=False, eval_split_read_for_selection=False,
                 holdout_n=5, holdout_seed=456, holdout_audit=dict(fit_n=45, original_segment_id=i),
                 lambda_opsd=0., rollout_sampled_examples=0, rollout_completion_tokens=0,
                 opsd_effective_examples=0, opsd_effective_tokens=0,
                 v7_sample_sha256=old+current, v7_encoding_sha256=list(map(str, range(total))),
                 v7_lengths=[20]*total, v7_reference_indices=[0]*total,
                 v7_eligible=[True]*n_old+[False]*45, v7_selected=[False]*total, v7_effective=[False]*total,
                 v7_rollout_tokens=[0]*total, v7_prefixes=[],
                 v7_probes={str(k):dict.fromkeys(range(5), 1.) for k in range(i+1)},
                 training_peak_gpu_bytes=1024, monitor_peak_gpu_bytes=512,
                 training_seconds=3., training_exclusive_seconds=2., monitor_seconds=1.)
        t["train.n_steps"] = steps
        (stage/"train_metrics.json").write_text(json.dumps(t))
        ev = dict(coverage="final" if i == 37 else "diagonal", evaluated_tasks=38 if i == 37 else 1,
                  peak_gpu_bytes=1024, evaluation_seconds=1., evaluation_peak_gpu_bytes=1024,
                  current_acc=1.)
        if i == 37:
            ev.update({k: (0. if key == "BWT" else 1.) for key, k in r.SCORES.items()})
            (folder/"final_metrics.json").write_text(json.dumps(dict(
                run_id=rid, final=dict(segment_id=37, **{"eval."+k: v for k, v in ev.items()}))))
        (stage/"eval_metrics.json").write_text(json.dumps(ev))
        data = [dict(source_segment_id=j, source_segment_name=tasks[j][0], source_example_idx=k,
                     strict_match=True, token_f1=1., rouge_l=1., raw_generated_output="x")
                for j in (tasks if i == 37 else [i]) for k in range(tasks[j][1])]
        with gzip.open(folder/"eval_debug"/f"eval_segment_{i:03d}.json.gz", "wt") as fh:
            json.dump(dict(segment_id=i, examples=data), fh)
    return folder


class V7ReportTests(unittest.TestCase):
    def test_task_wins_ignore_rounding_residual(self):
        rows = []
        for seed, change in zip(r.SEEDS, (15, -23, 8)):
            for i in range(38):
                for method, count in (("Local", 25), ("Joint", 25 + (change if i == 13 else int(i == 0)))):
                    rows.append(dict(seed=seed, task_index=i, task=str(i), method=method,
                                     n_eval=50, final_strict_correct=count, Acc=count/50))
        self.assertEqual(r.concentration(rows, [])["by_comparator"][0]["positive_tasks"], 1)

    def test_private_reproduction_and_corruption(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            out = root/"summary"
            folder = _run_evidence(root)
            with self.assertRaises(ValueError):
                r.generate(root, out, True)
            result = r.generate(root, out)
            self.assertEqual(result["decision"], "BLOCKED")
            self.assertFalse(result["core_green"])
            self.assertEqual(result, verify(out, root, require_complete=False))
            with (out/"report.md").open("a") as fh:
                fh.write("altered")
            with self.assertRaisesRegex(ValueError, "report.md"):
                verify(out, require_complete=False)
            p = folder/"segment_010/train_metrics.json"
            t = r.read(p)
            t["v7_sample_sha256"][0] = "stale"
            p.write_text(json.dumps(t))
            with self.assertRaisesRegex(ValueError, "actual training data"):
                r.generate(root, out)
            p.write_text('{"train.loss":NaN}')
            with self.assertRaisesRegex(ValueError, "non-finite"):
                r.generate(root, out)

    def test_tail_and_bwt_from_integer_counts(self):
        rows = [dict(task_index=i, n_eval=10, diagonal_strict_correct=7, Learn=.7,
                     final_strict_correct=k, Acc=k/10) for i, k in enumerate([1, 2, 3, 4, 5, 9]+[7]*32)]
        s = r.task_scores(rows)
        self.assertAlmostEqual(s["PositiveForgetting_pp"], 200/37)
        self.assertAlmostEqual(s["WorstTask_pp"], 60.)
        self.assertAlmostEqual(s["Tail4_pp"], 45.)
        self.assertAlmostEqual(s["BWT"], -1.8/37)
        rows[0]["Acc"] = .2
        with self.assertRaisesRegex(ValueError, "accuracy"):
            r.task_scores(rows)

    def test_decision_routes_and_protections(self):
        def effect(acc=1., tail=0., n=3):
            return dict(Acc_pp=dict(mean=acc), Tail4_improvement_pp=dict(mean=tail),
                        Learn_pp=dict(mean=-1.), n=n, wins=2, tail_wins=2, min_delta_acc_pp=-4.)
        runs = [dict(method=m, seed=s, exchange_count=1) for m in r.CORE for s in r.SEEDS]
        pairs = {"Joint-"+m:effect() for m in (*r.PRIMARY, "C+", "v6 M+")}
        self.assertEqual(r.decide(runs, pairs)["route"], "A")
        self.assertTrue(r.decide(runs, pairs)["intervention_too_rare"])
        pairs["Joint-CE-Swap"] = effect(-.5, 3.)
        self.assertEqual(r.decide(runs, pairs)["decision"], "YELLOW")
        pairs["Joint-Local"] = effect(-.5, 3.)
        self.assertEqual(r.decide(runs, pairs)["route"], "B")
        pairs["Joint-Random-Swap"] = effect(.99, 2.99)
        self.assertFalse(r.decide(runs, pairs)["independent_ranking_support"])
        pairs.pop("Joint-Random-Swap")
        pairs["Joint-C+"]["min_delta_acc_pp"] = -4.00001
        self.assertEqual(r.decide(runs, pairs)["decision"], "RED")
        self.assertEqual(r.decide(runs[:-1], pairs)["decision"], "BLOCKED")
        with self.assertRaises(ValueError):
            r.routes(effect(n=2))

    def test_pairs_keep_seed_and_scale(self):
        def run(m, s, acc):
            row = dict.fromkeys(r.FIELDS, 0)
            row.update(method=m, seed=s, Acc=acc, rollouts=20)
            return row
        runs = [run("Joint", s, .400003 if s == 42 else .4) for s in r.SEEDS]
        runs.extend(run("Local", s, .4) for s in r.SEEDS)
        rows, pairs = r._pairs(runs, [])
        self.assertEqual([x["seed"] for x in rows], list(r.SEEDS))
        self.assertEqual(pairs["Joint-Local"]["wins"], 1)
        self.assertAlmostEqual(pairs["Joint-Local"]["Acc_pp"]["mean"], .0001)

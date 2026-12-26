"""Deterministic synthetic counts for the controlled_v6 statistics exports."""
import json
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest

from scripts.v6_final import stats as s


def fixture(dest, *, limit=None):
    manifest = json.loads((s.CONFIG/"v6_final/order_manifest.json").read_text())["orders"]
    runs = []
    tasks = []
    for idx, (rid, meta) in enumerate(s._registration().items()):
        if limit is not None and idx >= limit:
            break
        counts = []
        for i, spec in enumerate(manifest[meta["order"]]["tasks"]):
            n = spec["n_eval"]
            a = ((spec["original_segment_id"] * 19 + 7*idx) % (n+1))
            d = a if i == 37 else (a+idx*11+29) % (n+1)
            counts.append((spec["task"], i, F(d, n), F(a, n)))
            tasks.append(dict(run_id=rid, **meta, task=spec["task"], task_index=i, n_eval=n,
                              diagonal_strict_correct=d, final_strict_correct=a,
                              Learn=d/n, Acc=a/n))
        scores = s.strict_scores(counts)
        runs.append(dict(run_id=rid, **meta, **{k: float(scores[k+"_pp"]/100)
                                              for k in ("Acc", "Learn", "Hist", "BWT")},
                         PositiveForgetting_pp=float(scores["PositiveForgetting_pp"]),
                         Tail4_pp=float(scores["Tail4_pp"]), Token_F1=.5, ROUGE_L=.4,
                         **dict.fromkeys(s.COST, 1)))
    s._csv(dest/"runs.csv", runs)
    s._csv(dest/"tasks.csv", tasks)


class StatisticsTests(unittest.TestCase):
    def test_drops_recompute_top_and_roles_after_omission(self):
        rows = [(f"task{i}", i, F(1), F(1)-F(i, 100)) for i in range(38)]
        result = s.strict_scores(rows)
        self.assertEqual([result[f"Tail{k}_pp"] for k in s.TAILS], [36, 35, 34.5, 34, 31.5])
        self.assertEqual(result["PositiveForgetting_pp"], 18)
        self.assertEqual(result["BWT_pp"], -18)
        self.assertEqual(s.strict_scores(rows, "task36")["Tail4_pp"], 33.5)
        self.assertEqual(s.strict_scores(rows, "task37")["PositiveForgetting_pp"], 18)

    def test_factorial_and_missing_pair(self):
        values = {"C": 1, "C+": 3, "D": 8, "D+": 14, "U3": 2}
        panel = {("llama", "B", m, 42): {k: F(n) for k in s.METRICS} for m, n in values.items()}
        pairs, matrix = s._paired(panel)
        first = next(r for r in matrix if r["order"] == "B" and r["seed"] == 42 and r["metric"] == "Acc_pp")
        self.assertEqual([first[k] for k in s.EFFECTS], [2, 6, 11, 7, 4, 1])
        missing = next(r for r in pairs if r["contrast"] == "C+-M+")
        self.assertEqual(missing["complete"], 0)
        self.assertIsNone(missing["Acc_pp"])
        del panel[("llama", "B", "D", 42)]
        _, matrix = s._paired(panel)
        incomplete = next(r for r in matrix if r["order"] == "B" and r["seed"] == 42)
        self.assertEqual(incomplete["Delta_OPSD"], 11)
        self.assertIsNone(incomplete["Interaction"])

    def test_paired_sd_is_across_seeds_and_incomplete_seed_is_excluded(self):
        group = next(g for g in s.groups("llama", "BCD") if g.name == "C+-C")
        panel = {}
        for idx, seed in enumerate(s.SEEDS):
            for i, order in enumerate("BCD"):
                for m in ("C+", "C"):
                    row = dict.fromkeys(s.METRICS, F(idx+10*i if m == "C+" else 0))
                    panel["llama", order, m, seed] = row
        summary, omitted, _, worst = s._sensitivity(panel, [group])
        self.assertEqual(summary[0]["n"], 3)
        self.assertEqual(summary[0]["mean"], 11)
        self.assertEqual(summary[0]["sd"], 1)
        self.assertEqual(summary[0]["wins"], 3)
        self.assertEqual(next(r["wins"] for r in summary if r["metric"] == "Tail4_pp"), 0)
        self.assertEqual(worst[0]["worst_order"], "B")
        self.assertEqual(next(r["worst_order"] for r in worst if r["metric"] == "Tail4_pp"), "D")
        self.assertEqual(next(r["Acc_pp"] for r in omitted if r["omitted"] == "C"), 11)
        self.assertEqual(next(r["Acc_pp"] for r in omitted if r["omitted"] == 456), 11.5)
        del panel["llama", "B", "C", 42]
        summary, _, _, worst = s._sensitivity(panel, [group])
        self.assertEqual(summary[0]["n"], 2)
        self.assertIsNone(worst[0]["worst_mean"])

    def test_export_and_cross_order_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            fixture(dest)
            counts = s.export(dest)
            self.assertEqual(counts["tail_sensitivity"], 66)
            self.assertEqual(counts["paired_comparisons"], 198)
            self.assertTrue(all(x["complete"] == "1" for x in s._read(dest/"paired_comparisons.csv")))
            self.assertTrue(all(p.stat().st_size < 800_000 for p in dest.glob("*.csv")))
            loo = s._read(dest/"leave_one_task_BCD.csv")
            one = next(r for r in loo if r["name"] == "C+")
            held = one["omitted"]
            rows = [r for r in s._read(dest/"tasks.csv") if r["backbone"] == "llama"
                    and r["method"] == "C+" and r["task"].split("_")[0] != held]
            self.assertEqual(len(rows), 37*9)
            self.assertAlmostEqual(float(one["Acc_pp"]), 100*sum(float(r["Acc"]) for r in rows)/len(rows))
            with self.assertRaises(ValueError):
                all_rows = s._read(dest/"tasks.csv")
                all_rows[0]["final_strict_correct"] = "123"
                s._csv(dest/"tasks.csv", all_rows)
                s.export(dest)

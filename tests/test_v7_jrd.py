import itertools
import random
import unittest

from methods.jrd import plan, donors, validate_change


def slots(names, disabled=()):
    return [dict(source=k, stage=int(k), eligible=i not in disabled, position=i+1)
            for i, k in enumerate(names)]


def calculate(rows, scores, method="Joint", seed=42, excluded=()):
    hist = dict(enumerate(scores))
    values = {str(i): val for i, val in hist.items()}
    missing = sorted(values.keys() - {x["source"] for x in rows} - set(excluded))
    pool = {str(r["position"]): {k:[0, 2] for k in missing}
            for r in donors(seed, len(scores), rows)}
    d = plan(seed, len(scores), method, rows, values, pool)
    final = [dict(r, eligible=True, source=d["incoming"], stage=int(d["incoming"]))
             if d["exchanged"] and r["position"] == d["donor"] else r for r in rows]
    validate_change(rows, final, d, 11)
    return d


class TestJRD(unittest.TestCase):
    def test_boundaries(self):
        self.assertFalse(calculate([], [])["selected"])
        self.assertEqual(len(calculate(slots("0"*11), [.4])["selected"]), 1)
        rows = slots("00011122233")
        self.assertFalse(calculate(rows, [0]*5)["exchanged"])
        self.assertFalse(calculate(rows, [.1]*5)["exchanged"])
        self.assertFalse(calculate(rows, [.1]*4+[.1+1e-13])["exchanged"])
        self.assertFalse(calculate(rows, [.1]*4+[1], excluded={"4"})["exchanged"])
        distinct = slots([str(i) for i in range(11)])
        self.assertIsNone(calculate(distinct, [0]*11+[1])["donor"])
        insufficient = slots("00011122233", range(3,11))
        d = calculate(insufficient, [.1]*4+[1])
        self.assertFalse(d["exchanged"])
        self.assertEqual(len(d["protected"]), 4)
        self.assertEqual(len(d["top"]), 1)
        with self.assertRaises(ValueError):
            calculate(rows,[0,0,0])

    def test_shared_plan(self):
        rows = slots("00011122233", range(6,9))
        before = random.getstate()
        c, local, ce, joint, rand = [calculate(rows,[.6,.2,0.,.1,.8,.4], m)
                                     for m in ("C+", "Local", "CE-Swap", "Joint", "Random-Swap")]
        self.assertEqual(before, random.getstate())
        self.assertEqual(c["selected"], [])
        self.assertFalse(local["exchanged"])
        self.assertEqual(ce["targets"], local["targets"])
        self.assertEqual(ce["selected"], local["selected"])
        self.assertEqual(joint["targets"], ["0", "4"])
        for key in ("donor","top","external_best","representatives","protected"):
            self.assertEqual(ce[key],joint[key])
            self.assertEqual(rand[key],joint[key])
        self.assertEqual(ce["memory_index"],joint["memory_index"])
        self.assertNotIn(ce["donor"], ce["protected"].values())

    def test_1200_exhaustive_plans(self):
        rng = random.Random(7719)
        swaps = 0
        for trial in range(1200):
            n = rng.randint(4, 15)
            scores = [rng.randrange(6)/5 for _ in range(n)]
            names = rng.sample([str(i) for i in range(n)], k=rng.randint(4,min(n,11)))
            picks = names.copy()
            while len(picks) < 11:
                picks.append(rng.choice([k for k in names if picks.count(k) < 3]))
            rows = slots(picks, [j for j in range(11) if rng.random() < .24])
            excluded = {str(j) for j in range(n) if rng.random() < .17}
            d = calculate(rows, scores, seed=trial, excluded=excluded)
            eligible = {x["source"] for x in rows if x["eligible"]}
            cap = min(2,len(eligible))
            def best(options):
                return max(sum(scores[int(k)] for k in comb) for comb in itertools.combinations(options,cap))
            optimum = best(eligible)
            if cap == 2:
                for j, src in enumerate(picks):
                    if picks.count(src) <= 1 or j+1 in d["protected"].values():
                        continue
                    for k in range(n):
                        if str(k) not in picks and str(k) not in excluded:
                            optimum = max(optimum,best(eligible | {str(k)}))
            self.assertAlmostEqual(optimum,sum(scores[int(k)] for k in d["targets"]))
            self.assertAlmostEqual(optimum-best(eligible),d["gain"])
            swaps += d["exchanged"]
        self.assertGreater(swaps, 100)

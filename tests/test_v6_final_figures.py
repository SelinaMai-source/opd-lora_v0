"""Check the public plotting contract with synthetic data in temporary directories."""
import csv
import math
from pathlib import Path
import random
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET

from scripts.v6_final import figures as f


def write(path, data):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def fixture(path):
    randomizer = random.Random(7)
    def draw(lo, hi):
        return randomizer.uniform(lo, hi)

    runs, matrix = [], []
    for order in f.ORDERS:
        for seed in f.SEEDS:
            row = dict(backbone="llama", order=order, seed=seed, metric="Acc_pp")
            for m in ("C", "D", "C+", "D+", "U3", "Temp-only", "Cap-only"):
                if order != "B" and m.endswith("only"):
                    continue
                acc = draw(.25, .48)
                runs.append(dict(backbone="llama", order=order, seed=seed, method=m, Acc=acc, Tail4_pp=draw(15,80)))
                row[m.replace("+","plus")] = acc*100
            row["Delta_sampling"] = row["Cplus"]-row["C"]
            row["Delta_sampling_OPSD"] = row["Dplus"]-row["D"]
            row["Interaction"] = row["Delta_sampling_OPSD"]-row["Delta_sampling"]
            matrix.append(row)
    for seed in f.SEEDS:
        for m in ("C","C+"):
            runs.append(dict(backbone="qwen", order="B", seed=seed, method=m, Acc=draw(.2,.45), Tail4_pp=6.3))
    mech = [dict(**r, prob_hhi=draw(.1,.4), slot_hhi=draw(.15,.45), origin="v6-final") for r in runs]
    tv = []
    for i,(tau,a) in enumerate(((.1,.75),(.1,1),(.2,.75),(.2,1),(.2,0))):
        bound = a*math.tanh(1/(20*tau))
        tv.append(dict(tau=tau,a=a,tv_mean=bound*.2,tv_max=bound*.99,flips=(len(runs)-4 if i==0 else 1)*3515,
                       tv_bound=bound,tv_p95=bound*.5,violations=0))
    write(path/"runs.csv", runs)
    write(path/"interaction_2x2.csv", matrix)
    write(path/"mechanism_runs.csv", mech)
    write(path/"tv_by_mixture.csv", tv)


class FigureTest(unittest.TestCase):
    def test_reproducible_vector_output(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            fixture(dest)
            try:
                f.Renderer()
            except (OSError, AttributeError):
                self.skipTest("Rendering needs librsvg 2.46 and libcairo 1.16 or later")
            target = f.generate(dest)
            files = {p: p.read_bytes() for p in target.iterdir()}
            self.assertEqual(len(files),15)
            for path, data in files.items():
                if path.suffix == ".svg":
                    self.assertTrue(ET.fromstring(data).tag.endswith("svg"))
                elif path.suffix == ".png":
                    self.assertIn(struct.unpack(">I",data[16:20])[0], (960,1920))
                else:
                    self.assertTrue(data.startswith(b"%PDF"))
                    self.assertNotIn(b"/Subtype /Image", data)
            f.generate(dest)
            self.assertEqual(files, {p:p.read_bytes() for p in target.iterdir()})

    def test_rejects_inconsistent_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            fixture(dest)
            f.documents(dest)
            for file, key in (("interaction_2x2","Interaction"),("tv_by_mixture","tv_bound"),
                              ("mechanism_runs","Tail4_pp")):
                path = dest/(file+".csv")
                rows = f.read(path)
                value = rows[0][key]
                rows[0][key] = "99.1234"
                write(path,rows)
                with self.assertRaises(ValueError):
                    f.documents(dest)
                rows[0][key] = value
                write(path,rows)

    def test_unpaired_cells_stay_blank(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            fixture(dest)
            for name in ("runs", "mechanism_runs"):
                path = dest/(name+".csv")
                write(path, f.read(path)[1:])
            v = dest/"tv_by_mixture.csv"
            tv = f.read(v)
            tv[0]["flips"] = int(tv[0]["flips"])-3515
            write(v,tv)
            p = dest/"interaction_2x2.csv"
            rows = f.read(p)
            for key in ("C","Interaction","Delta_sampling"):
                rows[0][key] = ""
            write(p,rows)
            self.assertIn("n = 2", f.documents(dest)["factorial"].svg())

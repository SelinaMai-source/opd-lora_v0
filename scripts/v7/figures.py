"""Five publication SVGs from verified JRD results. Run after the exchange audit.

    python -B -m scripts.v7.figures [results/v7/phase1]

All coordinates are deterministic. No plotting library, GPU or network required.
"""
from __future__ import annotations

import argparse
import math
from html import escape
from pathlib import Path
from statistics import fmean, stdev

from scripts.v7 import report
from scripts.v7.verify_results import verify

W = 780
INK, SUB, GRID, PALE = "#142839", "#40566b", "#d4dfe6", "#f1f5f8"
BLUE, TEAL, ORANGE, PURPLE = "#1461a2", "#007964", "#b63f08", "#7751a0"
KEYS = {"C+": (SUB, "circle"), "Local": (BLUE, "square"), "CE-Swap": (TEAL, "triangle"),
        "Joint": (ORANGE, "diamond"), "Random-Swap": (PURPLE, "cross")}
SEEDS = report.SEEDS
SEED_STYLES = ((BLUE, "circle"), (TEAL, "triangle"), (PURPLE, "square"))


class SVG:
    """Editable text and vector marks sized for a double-column figure."""

    def __init__(self, height, title, description):
        self.h = height
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="7.2in" height="{7.2*height/W:.5f}in" '
            f'viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<g font-family="DejaVu Sans, Arial, sans-serif" font-size="14" fill="#142839">',
        ]
        self.rect(0, 0, W, height, "white")
        self.text(14, 26, title, size=20, bold=True)
        self.text(14, 49, description, size=13, color=SUB)

    def text(self, x, y, label, anchor="start", *, size=14, color=INK, bold=False):
        weight = 700 if bold else 400
        self.lines.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
                          f'font-size="{size}" font-weight="{weight}" fill="{color}">'
                          f'{escape(str(label))}</text>')

    def rect(self, x, y, w, h, fill):
        self.lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>')

    def line(self, x, y, xx, yy, color=GRID, width=1):
        self.lines.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" '
                          f'stroke="{color}" stroke-width="{width}"/>')

    def mark(self, x, y, color, shape, r=6., border="white", note=""):
        attr = f'fill="{color}" stroke="{border}" stroke-width="1.1" stroke-linejoin="round"'
        tip = f'<title>{escape(note)}</title>' if note else ""
        if shape == "circle":
            self.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" {attr}>{tip}</circle>')
            return
        vertices = {
            "square": [(-.9, -.9), (.9, -.9), (.9, .9), (-.9, .9)],
            "diamond": [(0, -1.25), (1.25, 0), (0, 1.25), (-1.25, 0)],
            "triangle": [(0, -1.25), (1.15, .9), (-1.15, .9)],
            "cross": [(-.4,-1.2), (.4,-1.2), (.4,-.4), (1.2,-.4), (1.2,.4), (.4,.4),
                      (.4,1.2), (-.4,1.2), (-.4,.4), (-1.2,.4), (-1.2,-.4), (-.4,-.4)],
        }
        points = " ".join(f"{x+r*a:.2f},{y+r*b:.2f}" for a, b in vertices[shape])
        self.lines.append(f'<polygon points="{points}" {attr}>{tip}</polygon>')

    def finish(self):
        return "\n".join(self.lines + ["</g></svg>", ""])


def _step(value):
    """Round up to a readable tick interval, including when all values tie."""
    ref = max(value, 0.01)
    scale = 10 ** math.floor(math.log10(ref))
    return next(scale*s for s in (1, 2, 2.5, 5, 10) if scale*s >= ref)


def _axis(values, a, b):
    lo, hi = min(values), max(values)
    pad = max(.08*(hi-lo), .1)
    step = _step((hi-lo+2*pad)/5)
    values = [i*step for i in range(math.floor((lo-pad)/step), math.ceil((hi+pad)/step)+1)]

    def project(v):
        return a+(b-a)*(v-values[0])/(values[-1]-values[0])
    return project, values


def _values(data, m, key):
    return [float(r[key]) for r in data[m]]


def _cost(data):
    f = SVG(370, "Final accuracy and training cost",
            "Large symbols show method means. Small symbols show individual runs. Training time includes monitoring.")
    points = {m: [(t/60, 100*a) for t, a in zip(_values(data, m, "train_sec"), _values(data, m, "Acc"))]
              for m in data}
    all_points = [p for group in points.values() for p in group]
    x, xticks = _axis([p[0] for p in all_points], 61, 396)
    y, yticks = _axis([p[1] for p in all_points], 313, 94)
    f.text(16, 78, "Final accuracy (%)", bold=True)
    for t in xticks:
        f.line(x(t), 94, x(t), 313)
        f.text(x(t), 332, f"{t:g}", "middle", size=13)
    for t in yticks:
        f.line(61, y(t), 396, y(t))
        f.text(50, y(t)+4, f"{t:g}", "end", size=13)
    f.text(229, 357, "Training time (min)", "middle", bold=True)
    for m, group in points.items():
        for s, (t, a) in zip(SEEDS, group):
            f.mark(x(t), y(a), *KEYS[m], 4, note=f"{m}, seed {s} · {t:.2f} min · {a:.2f}%")
    f.text(429, 78, "Three-seed means", bold=True)
    for x0, label in ((429, "Method"), (610, "Acc (%)"), (680, "Min"), (763, "Rollouts")):
        f.text(x0, 109, label, "start" if x0 == 429 else "end", size=13, color=SUB)
    f.line(427, 118, 765, 118, SUB)
    for i, (m, group) in enumerate(points.items()):
        t, a = map(fmean, zip(*group))
        f.mark(x(t), y(a), *KEYS[m], 8.5, note=f"{m} mean · {t:.2f} min · {a:.2f}%")
        yy = 140+i*38
        f.mark(436, yy-4, *KEYS[m])
        f.text(450, yy, m, size=13)
        for xx, val in ((610, f"{a:.2f}"), (680, f"{t:.2f}"), (763, f'{fmean(_values(data,m,"rollouts")):.1f}')):
            f.text(xx, yy, val, "end")
        f.line(427, yy+14, 765, yy+14)
    f.text(429, 333, "Rollouts count sampled continuations per run.", color=SUB, size=13)
    f.text(429, 353, "Accuracy is the macro mean over 38 tasks.", color=SUB, size=13)
    return f.finish()


def _paired(pairs):
    h = 185 + 53*len(pairs)
    f = SVG(h, "Joint compared with each control",
            "Positive values favor Joint. Both axes use percentage points. The v6 M+ reference is frozen.")
    for i, (s, style) in enumerate(zip(SEEDS, SEED_STYLES)):
        f.mark(154+i*121, 73, *style)
        f.text(167+i*121, 78, f"Seed {s}", size=13)
    f.mark(517, 73, INK, "diamond")
    f.text(530, 78, "Paired mean", size=13)
    for j, m in enumerate(pairs):
        yy = 122+j*53
        if j % 2 == 0:
            f.rect(12, yy, 756, 53, PALE)
        f.text(16, yy+31, m, size=14, bold=m in report.PRIMARY)
    f.text(16, 110, "Control", color=SUB, size=13)
    for left, key, label in ((148, "Acc_pp", "Accuracy (Joint − control)"),
                             (478, "Tail4_improvement_pp", "Tail4 (control − Joint)")):
        f.text(left, 110, label, bold=True)
        f.text(left+285, 110, "Mean", "end", size=13, color=SUB)
        bound = 2*_step(max(abs(v) for m in pairs for v in _values(pairs, m, key)) / 2)
        center = left+108
        for k in range(-2, 3):
            xx = center+51*k
            f.line(xx, 122, xx, h-63, SUB if not k else GRID, 1.4 if not k else 1)
            f.text(xx, h-42, f"{k*bound/2:g}", "middle", size=13, color=SUB)
        for j, m in enumerate(pairs):
            vals = _values(pairs, m, key)
            yy = 148+j*53
            for s, style, v, dy in zip(SEEDS, SEED_STYLES, vals, (-15, -5, 5)):
                f.mark(center+v*102/bound, yy+dy, *style, 5, note=f"{m}, seed {s} · {v:+.3f} pp")
            avg = fmean(vals)
            f.mark(center+avg*102/bound, yy+15, INK, "diamond", 5.1)
            f.text(left+285, yy+5, f"{avg:+.2f}", "end", bold=True)
    f.text(14, h-12, "Primary controls appear in bold. Each comparison pairs the same three training seeds.", size=13, color=SUB)
    return f.finish()


def _forgetting(data):
    h = 164+47*len(data)
    f = SVG(h, "Forgetting across historical tasks",
            "The accuracy drop from learning to the final stage is clipped at zero for each task. Lower is better.")
    for j, m in enumerate(data):
        yy = 118+j*47
        f.text(16, yy+5, m, size=14)
        f.line(14, yy+23, 764, yy+23)
    for start, key, label in ((142, "PositiveForgetting_pp", "Mean of all 37 drops"),
                              (466, "Tail4_pp", "Tail4 · four largest drops")):
        f.text(start, 80, label, bold=True)
        f.text(start+298, 80, "Mean ± SD", "end", size=12, color=SUB)
        upper = 2*_step(max(fmean(_values(data, m, key)) for m in data)/2)
        for k in range(3):
            xx = start+k*92
            f.line(xx, 94, xx, h-70)
            f.text(xx, h-49, f"{upper*k/2:g}", "middle", size=13, color=SUB)
        for j, m in enumerate(data):
            yy = 118+j*47
            vals = _values(data, m, key)
            avg = fmean(vals)
            f.rect(start, yy-8, 184*avg/upper, 16, KEYS[m][0])
            f.text(start+298, yy+5, f"{avg:.2f} ± {stdev(vals):.2f}", "end", size=13)
    f.text(14, h-16, "Both panels show percentage points on separate scales. SD is the sample standard deviation across seeds.",
           size=13, color=SUB)
    return f.finish()


def _coverage(exchange):
    h = 216+58*len(exchange)
    f = SVG(h, "Replay candidate coverage and exchanges",
            "Each cell represents one training stage. Shading shows the fraction of historical sources in the initial replay set.")

    def shade(p):
        return "#" + "".join(f"{round(a+(b-a)*p):02x}" for a, b in zip((240,245,249), (24,79,124)))

    f.text(14, 81, "Coverage", size=13)
    for i in range(5):
        f.rect(86+i*21, 68, 21, 15, shade(i/4))
    f.text(86, 98, "0%", color=SUB, size=12)
    f.text(191, 98, "100%", "end", color=SUB, size=12)
    f.mark(240, 76, "white", "circle", 4, INK)
    f.text(252, 81, "Opportunity without exchange", size=13)
    f.mark(520, 76, ORANGE, "diamond", 4)
    f.text(532, 81, "Actual exchange", size=13)
    for i in (1, 5, 10, 15, 20, 25, 30, 35, 37):
        f.text(151+10*(i-1), 121, i, "middle", size=12, color=SUB)
    for xx, name in ((14, "Method"), (103, "Seed"), (564, "Covered"), (641, "Missed"), (723, "Swaps")):
        f.text(xx, 121, name, "start" if xx < 110 else "middle", size=13, color=SUB)
    for j, (m, group) in enumerate(exchange.items()):
        y = 130 + j*58
        f.text(13, y+28, m, size=12, bold=True)
        for s, seed in enumerate(SEEDS):
            f.text(137, y+12+s*16, seed, "end", size=12)
        for cell in group:
            xx = 151 + 10*(int(cell["task_index"])-1)
            yy = y+8+SEEDS.index(int(cell["seed"]))*16
            ratio = int(cell["initial_sources"])/int(cell["history"])
            f.rect(xx-4.5, yy-7.5, 9, 15, shade(ratio))
            if int(cell["exchanged"]):
                f.mark(xx, yy, ORANGE, "diamond", 4)
            elif int(cell["opportunity"]):
                f.mark(xx, yy, "white", "circle", 3.5, INK)

        def total(k):
            return sum(int(r[k]) for r in group)
        missed = f'{total("positive_outside")/total("positive"):.1%}' if total("positive") else "—"
        f.text(564, y+28, f'{total("initial_sources")/total("history"):.1%}', "middle")
        f.text(641, y+28, missed, "middle")
        f.text(723, y+28, f'{total("exchanged")} / {total("opportunity")}', "middle")
        f.line(14, y+53, 764, y+53)
    f.text(14, h-55, "Columns 1–37 exclude the stage with no history. Covered pools all source–stage pairs across seeds.", size=13, color=SUB)
    f.text(14, h-35, "Missed is the fraction of positive-priority pairs outside the initial replay set. A dash denotes no such pairs.",
           size=13, color=SUB)
    f.text(14, h-15, "Swaps show actual exchanges / available opportunities across 111 stages per method.", size=13, color=SUB)
    return f.finish()


def _mechanisms(data, recovery):
    f = SVG(460, "How the second distillation target is assigned",
            "A and B are the top two eligible replay sources. R is a redundant slot. C is the best eligible outside source.")
    methods = ("Local", "CE-Swap", "Joint")
    f.text(14, 82, "Policy when a swap is available", bold=True)
    f.text(332, 82, "CE slots", "middle", bold=True)
    f.text(460, 82, "JS targets", "middle", bold=True)
    f.text(544, 82, "Action", bold=True)
    for j, (m, ce, js, action) in enumerate(zip(methods, ("ABR","ABC","ABC"), ("AB","AB","AC"),
            ("Keep the original slots", "Replace R with C for CE", "Also move JS from B to C"))):
        y = 113+41*j
        f.line(14, y-20, 764, y-20)
        f.mark(25, y, *KEYS[m])
        f.text(42, y+5, m, bold=True)
        for xx, letter in zip((298,332,366,443,477), ce+js):
            color = {"A": BLUE, "B": TEAL, "R": SUB, "C": ORANGE}[letter]
            f.rect(xx-13, y-13, 26, 26, color)
            f.text(xx, y+5, letter, "middle", color="white", bold=True)
        f.line(398, y-10, 398, y+10, GRID, 1.5)
        f.text(544, y+5, action)
    f.line(14, 216, 764, 216)
    f.text(14, 244, "Observed events pooled over the three seeds", bold=True, size=16)
    cols = (213, 328, 458, 588, 751)
    headings = ("Swaps", "JS on C", "All JS", "Gold JS", "Probe change (pp)")
    f.text(14, 271, "Method", size=13, color=SUB)
    for x, title in zip(cols, headings):
        f.text(x, 271, title, "end", size=13, color=SUB)
    f.line(14, 281, 764, 281, SUB)
    for j, m in enumerate(methods):
        rows = recovery[m]
        change = f'{100*fmean(float(r["post"])-float(r["before"]) for r in rows):+.2f}' if rows else "—"
        values = (len(rows), sum(int(r["effective_js"]) for r in rows),
                  sum(int(row["effective_js"]) for row in data[m]),
                  sum(int(row["gold_prefix_js"]) for row in data[m]), change)
        y = 303+33*j
        f.text(14, y, m)
        for x, value in zip(cols, values):
            f.text(x, y, value, "end")
        f.line(14, y+10, 764, y+10)
    f.text(14, 403, "The diagram shows only the affected CE and JS slots. JS counts effective rows. Gold JS uses a reference prefix.",
           size=13, color=SUB)
    f.text(14, 424, "Probe change averages the incoming source’s change over each swap stage. A dash indicates no swaps.",
           size=13, color=SUB)
    f.text(14, 445, "Training trajectories can diverge, so changes on selected sources are descriptive.", size=13, color=SUB)
    return f.finish()


def _render(dest, methods):
    """Require complete paired cells and cross-check the independent exchange audit."""
    data = {m: [] for m in methods}
    exchange = {m: [] for m in methods}
    recovery = {m: [] for m in methods}
    pairs = {m: [] for m in (*report.PRIMARY, "C+", "v6 M+", report.OPTION) if m in data or m == "v6 M+"}
    for name, groups in (("runs", data), ("exchange_diagnostics", exchange), ("recovery", recovery)):
        for row in report._rows(dest / f"{name}.csv"):
            m = row["method"]
            report.check(m in groups and int(row["seed"]) in SEEDS, f"Unexpected {name} row")
            if name != "exchange_diagnostics" or int(row["task_index"]) != 0:
                groups[m].append(row)
    for row in report._rows(dest / "paired_differences.csv"):
        m = row["pair"].removeprefix("Joint-")
        if m in pairs:
            pairs[m].append(row)
    for rows in (*data.values(), *pairs.values()):
        rows.sort(key=lambda r: SEEDS.index(int(r["seed"])))
        report.check(tuple(int(r["seed"]) for r in rows) == SEEDS, "Incomplete seed pairing")
    replay = {(r["run_id"], r["task_index"]): r for r in report._rows(dest / "replay_diagnostics.csv")}
    for method in methods:
        for run in data[method]:
            rid = run["run_id"]
            stages = [x for x in exchange[method] if x["run_id"] == rid]
            events = [x for x in recovery[method] if x["run_id"] == rid]
            report.check(sorted(int(r["task_index"]) for r in stages) == list(range(1,38))
                         and all(int(x["history"]) == int(x["task_index"])
                                 and x["seed"] == run["seed"] for x in stages), f"{rid} incomplete coverage")
            for x in stages:
                diag = replay[rid, x["task_index"]]
                report.check(diag["initial_sources"] == x["initial_sources"]
                             and int(x["exchanged"]) == (diag["exchanged"] == "True")
                             and int(x["opportunity"]) == (diag["opportunity"] == "True")
                             and 0 <= int(x["positive_outside"]) <= int(x["positive"]) <= int(x["history"]),
                             f"{rid} inconsistent source counts")
            expected = sorted((x["task_index"], x["incoming"]) for x in stages if int(x["exchanged"]))
            observed = sorted((x["task_index"], x["incoming"]) for x in events)
            report.check(expected == observed and len(events) == int(run["exchange_count"])
                         and all(int(x["effective_js"]) <= int(x["attempted"]) == (method != "CE-Swap")
                                 and 0 <= float(x["post"]) <= 1 and 0 <= float(x["before"]) <= 1
                                 for x in events), f"{rid} invalid exchanges")
        report.check(len(exchange[method]) == 111 and
                     len(recovery[method]) == sum(int(r["exchange_count"]) for r in data[method]),
                     f"{method} unexpected stages or swaps")
    return {
        "accuracy_cost": _cost(data),
        "paired_seeds": _paired(pairs),
        "forgetting": _forgetting(data),
        "coverage_exchange": _coverage(exchange),
        "mechanisms": _mechanisms(data, recovery),
    }


def generate(dest: Path):
    dest = Path(dest)
    summary = verify(dest, require_complete=True)
    methods = report.METHODS if summary["core_green"] else report.CORE
    figures = _render(dest, methods)
    folder = dest / "figures"
    folder.mkdir(exist_ok=True)
    for name, svg in figures.items():
        report._write(folder / f"{name}.svg", svg)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", nargs="?", type=Path, default=report.REPO / "results/v7/phase1")
    print(generate(parser.parse_args().dest))

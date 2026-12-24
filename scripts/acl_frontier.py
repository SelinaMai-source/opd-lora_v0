"""Print a self-contained SVG from a locked ACL Main JSON report (stdlib only)."""
import json
import math
import sys

# The same numbers identify methods in all four panels and in the key.
METHODS = {
    "sddr_replay": ("SDDR + gated OPSD (ours)", "#a12250"),
    "u_ce": ("U + CE", "#1760ab"),
    "sddr_ce": ("SDDR + CE", "#087766"),
    "sddr_vanilla": ("SDDR + vanilla OPSD", "#b55509"),
    "r_ce": ("R + CE", "#445569"),
    "r_opsd": ("R + CE + OPSD", "#445569"),
    "sft": ("Sequential SFT", "#445569"),
    "sdft": ("SDFT", "#60568d"),
    "kpig": ("KPIG", "#60568d"),
    "forever": ("FOREVER", "#60568d"),
    "sers": ("SERS", "#60568d"),
    "clora": ("CLoRA", "#60568d"),
    "slora": ("SLoRA", "#60568d"),
}
STREAMS = {"instrdialog": "InstrDialog", "instrdialogpp": "InstrDialog++"}
METRICS = {"seen_avg_score": "Acc", "historical_accuracy": "Hist"}
W, H = 500, 242


def _frontier(points):
    """Retain every non-dominated method, including exact ties."""
    return [k for k in sorted(points, key=points.get)
            if not any(t <= points[k][0] and a >= points[k][1] and (t, a) != points[k]
                       for t, a in points.values())]


def _layout(points):
    """Reserve label circles without moving any observations, even for tied means."""
    labels = {}
    for name, (x, y) in points.items():
        for r in range(22, W + H, 7):
            for j in range(16):
                theta = math.pi * (j / 8 - .25)
                a, b = round(x + r * math.cos(theta)), round(y + r * math.sin(theta))
                if (12 <= a <= W - 12 and 12 <= b <= H - 12
                        and all(math.hypot(a - c, b - d) >= 23 for c, d in labels.values())
                        and all(math.hypot(a - c, b - d) >= 21 for c, d in points.values())):
                    labels[name] = a, b
                    break
            if name in labels:
                break
        else:
            raise ValueError("Insufficient space for labels")
    return labels


def _axis(values, cap=math.inf):
    low, high = min(values), max(values)
    pad = max(.10 * (high - low), .05)
    start, end = max(0., low - pad), min(cap, high + pad)
    return start, (end - start) / 4


def _label(x, y, value, size=15, weight=400, anchor="start", color="#182c40"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color}">{value}</text>')


def _badge(x, y, i, color):
    return (f'<circle cx="{x}" cy="{y}" r="10.5" fill="white" stroke="{color}"/>'
            + _label(x, y+4.5, i, 13, 700, "middle", color))


def _panel(x, y, stream, metric, rows):
    points = {}
    for name in METHODS:
        t = rows[name]["total_training_seconds"]["mean"]
        score = rows[name][metric]["mean"]
        if not (math.isfinite(t) and t > 0 and 0 <= score <= 1):
            raise ValueError(f"Invalid observation for {stream}/{name}/{metric}")
        points[name] = t, score
    # Establish dominance on the original values before scaling or rounding.
    best = _frontier(points)
    t0, dt = _axis([t / 60 for t, _ in points.values()])
    a0, da = _axis([a * 100 for _, a in points.values()], 100.)
    coords = {k: (W * (t / 60 - t0) / (4 * dt), H - H * (100 * a - a0) / (4 * da))
              for k, (t, a) in points.items()}
    labels = _layout(coords)
    parts = [f'<g id="{stream}-{metric}" transform="translate({x} {y})">',
             _label(0, -22, f"{STREAMS[stream]}  ·  {METRICS[metric]} (%)", 19, 700),
             _label(W, -22, "Training time (min)", 15, 400, "end")]
    for i in range(5):
        u, v = W*i/4, H*(4-i)/4
        parts += [f'<path d="M{u} 0V{H} M0 {v}H{W}" stroke="#dbe3ea"/>',
                  _label(u, H+21, f"{t0 + dt*i:.{2 if dt < .1 else 1}f}", anchor="middle"),
                  _label(-10, v+5, f"{a0 + da*i:.{2 if da < .1 else 1}f}", anchor="end")]
    parts.append(f'<path d="M0 0V{H}H{W}" fill="none" stroke="#65788b"/>')
    path = " ".join(f"{coords[n][0]:.2f},{coords[n][1]:.2f}" for n in best)
    parts.append(f'<polyline points="{path}" fill="none" stroke="#172f47" stroke-width="2" stroke-dasharray="6 4"/>')
    for name, (a, b) in labels.items():
        u, v = coords[name]
        parts.append(f'<path d="M{u:.2f} {v:.2f}L{a} {b}" stroke="#8495a6" stroke-width="1.2"/>')
    for i, (name, (title, color)) in enumerate(METHODS.items(), 1):
        u, v = coords[name]
        t, a = points[name]
        parts.append(f'<g data-method="{name}" data-frontier="{int(name in best)}">'
                     f'<title>{title} · {t:.2f} s · {METRICS[metric]} {100*a:.3f}%</title>')
        if name in best:
            parts.append(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="8" fill="white" stroke="#172f47" stroke-width="2"/>')
        parts += [f'<circle cx="{u:.2f}" cy="{v:.2f}" r="5" fill="{color}"/>',
                  _badge(*labels[name], i, color), '</g>']
    return "\n".join(parts + ["</g>"])


def render_frontier(report: dict) -> str:
    """Render both streams of the complete three-seed main table from acl_metrics."""
    rows = report["tables"].get("main", {})
    lam = report["selected_lambda"]
    if lam not in (.2, .5, 1.) or any(set(rows.get(s, {})) != set(METHODS) for s in STREAMS):
        raise ValueError("Expected a locked lambda and 13 complete methods on both streams")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" '
             'viewBox="0 0 1240 982" width="1240" height="982" font-family="Arial, Helvetica, sans-serif">',
             '<title id="title">Training time and accuracy on InstrDialog and InstrDialog++</title>',
             '<desc id="desc">Points show three-seed means. The ringed frontier maximizes final or historical '
             'accuracy while minimizing training time. Number labels refer to the method key below.</desc>',
             '<rect width="1240" height="982" fill="white"/>',
             _label(36, 43, "Training time and final accuracy", 29, 700),
             _label(36, 72, f"Llama 3.1 8B Instruct  ·  Order A  ·  Three-seed means  ·  Replay-only λ = {lam:g}", 17),
             '<path d="M812 40h50" stroke="#172f47" stroke-width="2" stroke-dasharray="6 4"/>',
             '<circle cx="837" cy="40" r="8" fill="white" stroke="#172f47" stroke-width="2"/>',
             _label(877, 45, "Non-dominated means", 17, 700),
             _label(812, 72, "Higher scores and shorter times are better.", 16)]
    for j, metric in enumerate(METRICS):
        for i, stream in enumerate(STREAMS):
            parts.append(_panel(92 + 610*i, 133 + 335*j, stream, metric, rows[stream]))
    parts.append('<rect x="28" y="761" width="1184" height="169" rx="10" fill="#f2f6fa"/>')
    groups = [(52, "SDDR and compatible replay", 0, 4), (382, "Controls", 4, 7),
              (645, "Matched baseline adaptations", 7, 10), (935, "", 10, 13)]
    for x, title, start, end in groups:
        if title:
            parts.append(_label(x, 789, title, 16, 700))
        for j, (name, color) in enumerate(list(METHODS.values())[start:end]):
            y = 816 + 31*j
            parts.extend([_badge(x+10, y, 1+start+j, color), _label(x+30, y+5, name, 16)])
    parts.append(_label(36, 961, "Acc averages all final task scores. Hist excludes the last task. "
                        "Training time excludes evaluation. Dashed lines connect observed frontier points.", 15))
    return "\n".join(parts + ["</svg>", ""])


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        sys.stdout.write(render_frontier(json.load(source)))

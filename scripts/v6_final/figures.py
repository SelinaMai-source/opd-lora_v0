"""Render final figures offline from the published summaries.

    python -B -m scripts.v6_final.figures results/v6_final

Requires libcairo 1.16+, librsvg 2.46+ and DejaVu Sans. PDF and SVG have
matching physical widths of 3.2 or 6.4 inches. Previews are 300 pixels/inch.
All input scores are read at full precision. Missing three-seed estimates use —.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from html import escape
import math
from pathlib import Path
from statistics import fmean, stdev
import tempfile

SEEDS = (456, 42, 789)
ORDERS = "BCD"
INK, MUTED, RULE = "#142b40", "#41596a", "#d1dce3"
BLUE, RED, GREEN = "#006593", "#b13d13", "#006b56"
SEED_STYLE = (("circle", BLUE, True), ("square", INK, False), ("triangle", RED, True))
SOURCE_STYLE = {
    "C": ("circle", BLUE, False), "C+": ("circle", BLUE, True),
    "D": ("triangle", RED, False), "D+": ("triangle", RED, True),
    "U3": ("square", INK, False), "M+": ("cross", GREEN, True), "Joint": ("plus", INK, True),
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def number(x):
    y = float(x)
    require(math.isfinite(y), "non-finite figure data")
    return y


def signed(v):
    if v is None:
        return "—"
    return ("0.00" if abs(v) < .005 else f"{v:+.2f}").replace("-", "−")


def span(v, intervals):
    step = max(v / intervals, 1e-5)
    power = 10 ** math.floor(math.log10(step))
    return next(i * power for i in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if i * power >= step)


class Canvas:
    def __init__(self, w, h, title, desc):
        self.w, self.h = w, h
        self.data = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w*0.64:g}pt" height="{h*0.64:g}pt" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<g font-family="DejaVu Sans, sans-serif">',
            f'<rect width="{w}" height="{h}" fill="white"/>',
        ]
        self.text(10, 22, title, size=18, bold=True)

    def text(self, x, y, label, side="start", *, size=13, color=INK, bold=False):
        weight = ' font-weight="bold"' if bold else ""
        self.data.append(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" text-anchor="{side}" '
                         f'fill="{color}"{weight}>{escape(str(label))}</text>')

    def line(self, x, y, xx, yy, color=RULE, width=1):
        self.data.append(f'<path d="M{x:g} {y:g}L{xx:g} {yy:g}" stroke="{color}" stroke-width="{width:g}"/>')

    def box(self, x, y, w, h, fill):
        self.data.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}"/>')

    def mark(self, x, y, style, r=3.7):
        kind, color, solid = style
        fill = color if solid else "white"
        opts = f'stroke="{color}" stroke-width="1.5" fill="{fill}"'
        if kind == "circle":
            body = f'circle cx="{x:g}" cy="{y:g}" r="{r:g}"'
        elif kind == "square":
            body = f'rect x="{x-r:g}" y="{y-r:g}" width="{2*r:g}" height="{2*r:g}"'
        elif kind == "triangle":
            body = f'path d="M{x:g} {y-r*1.2:g}l{1.12*r:g} {2*r:g}h{-2.24*r:g}Z"'
        elif kind == "cross":
            body = f'path d="M{x-r:g} {y-r:g}l{2*r:g} {2*r:g}M{x-r:g} {y+r:g}l{2*r:g} {-2*r:g}"'
        else:
            body = f'path d="M{x:g} {y-r:g}v{2*r:g}M{x-r:g} {y:g}h{2*r:g}"'
        self.data.append(f'<{body} {opts}/>')

    def seed_key(self, y):
        self.text(10, y, "Seed", color=MUTED)
        for x, seed, style in zip((68, 144, 214), SEEDS, SEED_STYLE):
            self.mark(x, y-5, style)
            self.text(x+11, y, seed)

    def svg(self):
        return "\n".join([*self.data, "</g></svg>", ""])


def factorial(values):
    """Three separate 2×2 matrices with matched-seed sampling effects."""
    g = Canvas(720, 382, "Replay sampling and distillation",
               "Final accuracy and paired sampling effects for each Llama task order.")
    g.text(10, 44, "Llama 3.1 8B    •    Final accuracy (%)    •    Mean ± sample SD over seeds 456, 42 and 789", color=MUTED)
    centers = (225, 420, 615)
    contrasts = ("Delta_sampling", "Delta_sampling_OPSD", "Interaction")
    vals = [abs(fmean(v)) for (_, key), v in values.items() if key in contrasts and len(v) == 3]
    limit = span(max(vals+[1]), 1)
    for i, (line, label) in enumerate(((123, "CE"), (176, "CE + OPSD"))):
        g.text(10, line, label, size=14, bold=True)
        g.text(10, line+18, ("C  /  C+", "D  /  D+")[i], color=MUTED)
    g.text(10, 225, "Paired effects (pp)", bold=True)
    g.text(193, 225, "The interaction is (D+ − D) − (C+ − C).", color=MUTED)
    g.line(10, 234, 710, 234)
    for j, label in enumerate(("C+ − C", "D+ − D", "Interaction")):
        g.text(10, 256+j*30, label, bold=j == 2)
    for x, order in zip(centers, ORDERS):
        g.text(x, 69, "Order "+order, "middle", size=15, bold=True)
        for dx, head in ((-46, "Original"), (46, "Stabilized")):
            g.text(x+dx, 92, head, "middle", color=MUTED)
        for k, code in enumerate(("C", "Cplus", "D", "Dplus")):
            y = 100 + 53*(k // 2)
            cx = x + (-46, 46)[k%2]
            g.box(cx-45, y, 90, 51, ("#f1f4f6", "#dbeef7")[k%2])
            vals = values[order, code]
            mean = f"{fmean(vals):.2f}" if len(vals) == 3 else "—"
            sd = f"± {stdev(vals):.2f}" if len(vals) == 3 else f"n = {len(vals)}"
            g.text(cx, y+21, mean, "middle", size=17, bold=True)
            g.text(cx, y+40, sd, "middle", color=MUTED)
        zero = x-26
        g.line(zero, 238, zero, 324, MUTED)
        for i, name in enumerate(contrasts):
            vals = values[order, name]
            mean = fmean(vals) if len(vals) == 3 else None
            y = 251+30*i
            if mean is not None:
                dx = mean/limit*58
                g.line(zero, y, zero+dx, y, (BLUE, RED, INK)[i], 5)
                g.mark(zero+dx, y, ("circle", INK, True), 2)
            g.text(x+90, y+5, signed(mean), "end", bold=i == 2)
        for direction in (-1, 0, 1):
            g.text(zero+direction*58, 340, f"{direction*limit:g}".replace("-", "−"), "middle",
                   color=MUTED, size=12)
    g.line(10, 350, 710, 350)
    g.text(10, 370, "Original SDDR uses τ = 0.1. Stabilized SDDR uses τ = 0.2 with Cap3. D and D+ distil replay only.",
           color=MUTED)
    return g


def uniform(runs):
    g = Canvas(360, 422, "C+ against uniform replay",
               "Paired gains against U3 in final accuracy and Tail4 on Llama 3.1 8B.")
    g.text(10, 43, "Llama 3.1 8B    •    U3 draws tasks uniformly.", color=MUTED)
    g.seed_key(67)
    for j, title in enumerate(("Final accuracy    C+ − U3", "Tail4 forgetting    U3 − C+")):
        y = 96 + j*148
        g.text(10, y, title, bold=True)
        g.text(350, y, "Mean", "end", bold=True)
        d = {}
        for o in ORDERS:
            for s in SEEDS:
                a = runs.get(("llama", o, "C+", s))
                b = runs.get(("llama", o, "U3", s))
                if a and b:
                    d[o, s] = a[0]-b[0] if not j else b[1]-a[1]
        limit = span(max([abs(v) for v in d.values()]+[1]), 2)*2
        for k in range(-2, 3):
            x = 171 + 52*k
            g.line(x, y+9, x, y+110, RULE if k else MUTED, 1 if k else 1.6)
            label = f"{k*limit/2:g}".replace("-", "−")
            g.text(x, y+126, label, "middle", color=MUTED, size=12)
        for i, o in enumerate(ORDERS):
            cy = y+26+33*i
            vals = []
            g.text(10, cy+5, "Order "+o)
            for s, dy, style in zip(SEEDS, (-9,0,9), SEED_STYLE):
                if (o,s) in d:
                    val = d[o,s]
                    vals.append(val)
                    g.mark(171+104*val/limit, cy+dy, style, 3.0)
            g.text(350, cy+5, signed(fmean(vals) if len(vals)==3 else None), "end", bold=True)
    g.line(10, 379, 350, 379)
    g.text(10, 396, "Positive values favor C+ in both panels.", color=MUTED)
    g.text(10, 414, "All differences are in percentage points.", color=MUTED)
    return g


def components(runs):
    g = Canvas(360, 360, "Replay ablation by model",
               "Order B accuracy for the two components alone and together, and the paired Qwen check.")
    g.text(10, 44, "Order B    •    Final accuracy (%)", color=MUTED)
    g.seed_key(68)
    groups = [("llama", "Llama 3.1 8B", ["C","Temp-only","Cap-only","C+"]),
              ("qwen", "Qwen2.5 7B", ["C","C+"])]
    data = [r[0] for (b,o,m,s),r in runs.items()
            if o == "B" and any(b == code and m in arms for code,_,arms in groups)]
    low, high = min(data, default=0), max(data, default=1)
    step = span(max(4, high-low), 3)
    start = math.floor(low/step)*step
    x = lambda score: 88+(score-start)/(step*4)*140
    for k in range(5):
        pos = start+k*step
        g.line(x(pos), 98, x(pos), 292)
        g.text(x(pos), 309, f"{pos:g}", "middle", color=MUTED, size=12)
    for (b, label, arms), top in zip(groups, (93, 225)):
        g.box(9, top-16, 342, 23, "#edf2f4")
        g.text(12, top, label, bold=True)
        g.text(347, top, "Mean ± SD", "end")
        for j, m in enumerate(arms):
            y = top+24+27*j
            g.text(10, y+4, m, bold=m=="C+")
            vals = []
            for s, dy, style in zip(SEEDS, (-8,0,8), SEED_STYLE):
                v = runs.get((b, "B", m, s))
                if v:
                    vals.append(v[0])
                    g.mark(x(v[0]), y+dy, style, 2.9)
            txt = f"{fmean(vals):.2f} ± {stdev(vals):.2f}" if len(vals)==3 else "—"
            g.text(350, y+4, txt, "end", bold=m=="C+")
    g.line(10, 317, 350, 317)
    g.text(10, 335, "C uses τ = 0.1. Temp-only raises τ to 0.2.", color=MUTED)
    g.text(10, 352, "Cap-only adds Cap3. C+ uses both.", color=MUTED)
    return g


def concentration(rows):
    g = Canvas(720, 422, "Replay concentration and tail forgetting",
               "Mean stage Herfindahl concentration and Tail4. Each point represents one Llama trajectory.")
    g.text(10, 44, "Llama 3.1 8B    •    Each point is one run. H is averaged over 37 stages with replay.", color=MUTED)
    for (method, style), x in zip(SOURCE_STYLE.items(), (18, 80, 147, 210, 278, 375, 525)):
        g.mark(x, 66, style, 4.5)
        g.text(x+12, 71, {"M+": "M+ (v6, B)", "Joint": "Joint (v7, B)"}.get(method, method))
    data = [(r["method"], number(r["Tail4_pp"]), number(r["prob_hhi"]), number(r["slot_hhi"]))
            for r in rows if r["backbone"] == "llama" and r["method"] in SOURCE_STYLE]
    require(data and all(0 < p <= 1 and 0 < q <= 1 and 0 <= y <= 100 for _,y,p,q in data),
            "bad concentration range")
    ymax = 4*span(max(y for _,y,*_ in data)+1, 4)
    xmax = 4*span(max(max(x) for _,_,*x in data)+.005, 4)
    for j, name in enumerate(("Initial source probabilities", "Realized replay slots")):
        x0, y0 = 43+356*j, 318
        g.text(x0, 100, name, size=15, bold=True)
        g.text(x0, 121, "Tail4 (pp)", color=MUTED)
        for tick in range(5):
            x, y = x0+73*tick, y0-45*tick
            g.line(x, y0-180, x, y0)
            g.line(x0, y, x0+292, y)
            g.text(x0-8, y+4, f"{ymax*tick/4:g}", "end", color=MUTED, size=12)
            g.text(x, y0+18, f"{xmax*tick/4:g}", "middle", color=MUTED, size=12)
        for m, y, *xs in data:
            g.mark(x0+292*xs[j]/xmax, y0-180*y/ymax, SOURCE_STYLE[m], 3.7)
        g.text(x0+146, y0+40, "Mean H", "middle", bold=True)
    g.line(10, 372, 710, 372)
    g.text(10, 392, "H is the sum of squared source shares. Tail4 averages the four largest positive accuracy drops.",
           color=MUTED)
    g.text(10, 412, "Orders B–D for the five core arms. Historical references use B only. Associations are descriptive.",
           color=MUTED)
    return g


def tv_bound(rows):
    rows = sorted(rows, key=lambda r: (number(r["tau"]) if number(r["a"]) else 1, number(r["a"])))
    require(1 <= len(rows) <= 5, "unexpected number of mixtures")
    h = 169 + len(rows)*35
    g = Canvas(720, h, "One-probe sensitivity of the sampling distribution",
               "Total variation after changing one monitor observation, compared with the theoretical bound.")
    g.text(10, 45, "Initial weights before slot allocation    •    Five probes per task    •    Controlled v6 runs", color=MUTED)
    for x, label in zip((39,94,179,432,498,561,627,706), ("τ","a","Flips","Mean","P95","Max","Bound","Breaches")):
        g.text(x, 74, label, "end", bold=True)
    g.text(280, 74, "Total variation", "middle", bold=True)
    g.line(10, 83, 710, 83, MUTED)
    bottom = 83+35*len(rows)
    for i, r in enumerate(rows):
        y = 100+35*i
        tau, a = number(r["tau"]), number(r["a"])
        counts = int(r["flips"])
        avg, p95, peak, bound = [number(r[k]) for k in ("tv_mean","tv_p95","tv_max","tv_bound")]
        require(math.isclose(bound, a*math.tanh(1/(20*tau)), abs_tol=1.e-12)
                and 0 <= avg <= peak and 0 <= p95 <= peak and counts > 0, "invalid TV audit")
        breaches = int(r["violations"])
        require(bool(breaches) == (peak > bound+1.e-12), "inconsistent breach count")
        for x, txt in zip((39,94,179,432,498,561,627,706),
                          (f"{tau:g}" if a else "—",f"{a:g}",f"{counts:,}",f"{avg:.4f}",f"{p95:.4f}",
                           f"{peak:.4f}",f"{bound:.4f}", f"{breaches:,}")):
            g.text(x, y+5, txt, "end", color=RED if x==706 and breaches else INK)
        g.line(10, y+18, 710, y+18)
    axis_max = max(.5, max(number(r["tv_max"]) for r in rows))
    for i in range(3):
        x = 195+i*84
        g.line(x, 84, x, bottom)
        g.text(x, bottom+19, f"{i*axis_max/2:.2f}", "middle", size=12, color=MUTED)
    project = lambda v: 195+168*v/axis_max
    for i,r in enumerate(rows):
        y = 100+35*i
        p, m, b = [project(number(r[k])) for k in ("tv_p95","tv_max","tv_bound")]
        g.line(b, y-12, b, y+12, INK, 2)
        g.line(195, y-5, p, y-5, BLUE, 5)
        g.mark(m, y+5, ("circle", RED, True), 3.5)
    g.line(12, bottom+43, 37, bottom+43, BLUE, 5)
    g.text(46, bottom+48, "P95")
    g.mark(115, bottom+43, ("circle", RED, True), 3.5)
    g.text(126, bottom+48, "Maximum")
    g.line(226, bottom+35, 226, bottom+51, INK, 2)
    g.text(238, bottom+48, "Bound = a tanh(1 / (20τ))")
    g.text(10, bottom+72, "a is the softmax mass. Uniform U3 has a = 0. Breaches use a tolerance of 10⁻¹².", color=MUTED)
    return g


def documents(dest):
    runs = {}
    for r in read(dest/"runs.csv"):
        key = r["backbone"], r["order"], r["method"], int(r["seed"])
        require(key not in runs and key[3] in SEEDS and key[1] in ORDERS, "duplicate or invalid run")
        runs[key] = 100*number(r["Acc"]), number(r["Tail4_pp"])
        require(all(0 <= x <= 100 for x in runs[key]), "score range")
    effects = {"C": (("C",1),), "Cplus": (("C+",1),), "D": (("D",1),), "Dplus": (("D+",1),),
               "Delta_sampling": (("C+",1),("C",-1)), "Delta_sampling_OPSD": (("D+",1),("D",-1)),
               "Interaction": (("D+",1),("D",-1),("C+",-1),("C",1))}
    matrix = {(o,key): [] for o in ORDERS for key in effects}
    seen = set()
    for r in read(dest/"interaction_2x2.csv"):
        if r["metric"] != "Acc_pp":
            continue
        o, s = r["order"], int(r["seed"])
        require(r["backbone"] == "llama" and (o,s) not in seen, "duplicate interaction")
        seen.add((o,s))
        for k, terms in effects.items():
            inputs = [(runs.get(("llama",o,m,s)), sign) for m,sign in terms]
            if all(v for v,_ in inputs):
                actual = number(r[k])
                require(abs(actual-sum(v[0]*coeff for v,coeff in inputs)) < 1e-8, "interaction mismatch")
                matrix[o,k].append(actual)
            else:
                require(not r[k], "unmatched method in interaction")
    require(seen == {(o,s) for o in ORDERS for s in SEEDS}, "incomplete interaction rows")
    mech = read(dest/"mechanism_runs.csv")
    audited = set()
    for r in mech:
        key = r["backbone"], r["order"], r["method"], int(r["seed"])
        require(key not in audited, "duplicate mechanism row")
        audited.add(key)
        if r["origin"] != "v7":
            require(key in runs and abs(runs[key][1]-number(r["Tail4_pp"])) < 1e-8, "unmatched Tail4")
    require(set(runs) <= audited, "missing concentration data")
    mixtures = read(dest/"tv_by_mixture.csv")
    require(sum(int(r["flips"]) for r in mixtures) == 3515*len(runs), "incomplete audit")
    return dict(factorial=factorial(matrix), uniform=uniform(runs),
                concentration=concentration(mech), tv_bound=tv_bound(mixtures),
                components=components(runs))


class Renderer:
    """Use system librsvg and Cairo through their stable C ABIs."""

    def __init__(self):
        p, s, d, i = ct.c_void_p, ct.c_char_p, ct.c_double, ct.c_int
        self.c = ct.CDLL("libcairo.so.2")
        self.r = ct.CDLL("librsvg-2.so.2")
        self.g = ct.CDLL("libgobject-2.0.so.0")
        for fn, ret, args in (
            (self.c.cairo_pdf_surface_create, p, (s,d,d)),
            (self.c.cairo_pdf_surface_set_metadata, None, (p,i,s)),
            (self.c.cairo_image_surface_create, p, (i,i,i)),
            (self.c.cairo_create, p, (p,)),
            (self.c.cairo_set_source_rgb, None, (p,d,d,d)),
            (self.c.cairo_paint, None, (p,)),
            (self.c.cairo_scale, None, (p,d,d)),
            (self.c.cairo_status, i, (p,)),
            (self.c.cairo_destroy, None, (p,)),
            (self.c.cairo_surface_finish, None, (p,)),
            (self.c.cairo_surface_status, i, (p,)),
            (self.c.cairo_surface_destroy, None, (p,)),
            (self.c.cairo_surface_write_to_png, i, (p,s)),
            (self.r.rsvg_handle_new_from_data, p, (s,ct.c_size_t,p)),
            (self.r.rsvg_handle_render_document, i, (p,p,p,p)),
            (self.g.g_object_unref, None, (p,)),
        ):
            fn.argtypes, fn.restype = args, ret

    def write(self, path, canvas):
        data = canvas.svg().encode("utf-8")
        path.with_suffix(".svg").write_bytes(data)
        handle = self.r.rsvg_handle_new_from_data(data, len(data), None)
        require(handle, "SVG parse error")
        try:
            for fmt, scale in ((".pdf",.64), (".png",300*.64/72)):
                output = bytes(path.with_suffix(fmt))
                w, h = canvas.w*scale, canvas.h*scale
                if fmt == ".pdf":
                    surf = self.c.cairo_pdf_surface_create(output,w,h)
                    # Remove Cairo's automatic creation timestamp for byte reproducibility.
                    self.c.cairo_pdf_surface_set_metadata(surf,5,None)
                else:
                    surf = self.c.cairo_image_surface_create(1,round(w),math.ceil(h))
                ctx = self.c.cairo_create(surf)
                try:
                    self.c.cairo_set_source_rgb(ctx,1,1,1)
                    self.c.cairo_paint(ctx)
                    self.c.cairo_scale(ctx, scale, scale)
                    viewport = (ct.c_double*4)(0,0,canvas.w,canvas.h)
                    require(self.r.rsvg_handle_render_document(handle, ctx, viewport, None)
                            and not self.c.cairo_status(ctx), "rendering failed")
                    if fmt == ".png":
                        require(not self.c.cairo_surface_write_to_png(surf,output), "PNG export failed")
                    self.c.cairo_surface_finish(surf)
                    require(not self.c.cairo_surface_status(surf), "surface export failed")
                finally:
                    self.c.cairo_destroy(ctx)
                    self.c.cairo_surface_destroy(surf)
        finally:
            self.g.g_object_unref(handle)


def generate(dest: Path):
    dest = Path(dest)
    canvases = documents(dest)
    render = Renderer()
    target = dest/"figures"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        for stem, canvas in canvases.items():
            render.write(Path(tmp)/stem, canvas)
        for file in sorted(Path(tmp).iterdir()):
            file.replace(target/file.name)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[2]/"results/v6_final")
    print(generate(parser.parse_args().dest))

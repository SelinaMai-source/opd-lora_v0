"""Render the six seed-456 diagnostics in an ACL Main report as a standalone SVG."""

import json
import math
import sys
from pathlib import Path

STREAMS = {"instrdialog": "InstrDialog", "instrdialogpp": "InstrDialog++"}
METHODS = {"r_opsd": "R + OPSD", "sddr_vanilla": "SDDR + vanilla", "sddr_replay": "SDDR + gated"}
SOURCES = {"compatible_replay": "#007568", "incompatible_replay": "#aa460c"}
INK = "#142c43"
MUTED = "#445d71"


def _text(x, y, label, size=16, bold=False, anchor="start", color=INK):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{label}</text>')


def _check(row):
    n = row["cosine"]["n"]
    f = row["grad_cos_neg_frac"]
    if n < 0 or (n == 0 and f is not None) or (n > 0 and (f is None or not 0 <= f <= 1)):
        raise ValueError("Invalid gradient statistics")
    for source in SOURCES:
        s = row[source]
        d = s["jsd"]
        if d["n"] != s["effective"] or not 0 <= d["n"] <= s["presented"]:
            raise ValueError("JSD requires one observation per effective presentation")
        if d["n"] and not (0 <= d["p10"] <= d["median"] <= d["p90"] and math.isfinite(d["p90"])):
            raise ValueError("Invalid JSD quantiles")


def _mark(x, y, source):
    color = SOURCES[source]
    if source == "compatible_replay":
        return f'<circle cx="{x}" cy="{y}" r="5.5" fill="{color}"/>'
    return f'<path d="M{x} {y-7}l7 7 -7 7 -7 -7Z" fill="{color}"/>'


def _row(y, method, row, limit):
    f = row["grad_cos_neg_frac"]
    n = row["cosine"]["n"]
    parts = [_text(34, y+6, METHODS[method], 18, True)]
    if n:
        parts += [f'<rect x="236" y="{y-8}" width="{240*f:.2f}" height="16" fill="#395e94"/>',
                  _text(551, y+6, f"{f:.1%}", 17, True, "end"),
                  _text(624, y+6, f"{n:,}", anchor="end")]
    else:
        parts.append(_text(236, y+6, "No valid cosines", color=MUTED))
    for (source, color), dy in zip(SOURCES.items(), (-15, 15)):
        d = row[source]["jsd"]
        v = y + dy
        parts.append(f'<g data-source="{source}" data-n="{d["n"]}">')
        if d["n"]:
            a, b, c = [round(686 + 300 * d[k] / limit, 2) for k in ("p10", "median", "p90")]
            parts += [f'<path d="M{a} {v}H{c}M{a} {v-4}v8M{c} {v-4}v8" stroke="{color}" stroke-width="2"/>',
                      _mark(b, v, source),
                      _text(1102, v+5, f'{d["median"]:.4f}', 16, True, "end", color)]
        else:
            parts.append(_text(1102, v+5, "Unobserved", 15, False, "end", MUTED))
        parts += [_text(1192, v+5, f'{d["n"]:,}', anchor="end"), '</g>']
    return "\n".join(parts)


def render_mechanisms(report):
    data = report["mechanisms"]
    expected = {f"{m}/{s}/456" for m in METHODS for s in STREAMS}
    lam = report["selected_lambda"]
    if set(data) != expected or lam not in (.2, .5, 1.):
        raise ValueError("Expected all six seed-456 diagnostics and a locked lambda")
    for row in data.values():
        _check(row)
    maximum = max(row[k]["jsd"].get("p90", 0) for row in data.values() for k in SOURCES)
    limit = max(.04, math.ceil(maximum / .04) * .04)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1232 850" width="1232" height="850" '
        'role="img" aria-labelledby="title desc" font-family="Arial, Helvetica, sans-serif">',
        '<title id="title">Gradient conflict and replay divergence</title>',
        '<desc id="desc">Negative CE and OPSD cosine fractions on joint batches and replay JSD '
        'medians with 10th to 90th percentiles on scored presentations, separated by stream.</desc>',
        '<rect width="1232" height="850" fill="white"/>',
        _text(34, 45, "Gradient conflict and replay divergence", 29, True),
        _text(34, 75, f"Llama 3.1 8B Instruct   ·   Order A   ·   Seed 456   ·   Replay-only λ = {lam:g}", 17),
        _text(34, 126, "A    Negative gradient cosine", 21, True),
        _text(686, 126, "B    Replay JSD (nats per token)", 21, True),
        _text(34, 157, "CE and weighted OPSD gradients", color=MUTED),
        _mark(692, 152, "compatible_replay"), _text(706, 157, "Compatible"),
        _mark(842, 152, "incompatible_replay"), _text(856, 157, "Incompatible"),
    ]
    for i, (stream, title) in enumerate(STREAMS.items()):
        y = 205 + i * 284
        parts += [f'<rect x="22" y="{y-23}" width="1188" height="34" fill="#eef3f7"/>',
                  _text(34, y, title, 19, True),
                  _text(624, y, "Batches", 15, True, "end"),
                  _text(1102, y, "Median", 15, True, "end"),
                  _text(1192, y, "Scored", 15, True, "end")]
        for j in range(5):
            for x, value in [(236+j*60, f"{j*25}%"), (686+j*75, f"{limit*j/4:.2f}")]:
                parts += [_text(x, y, value, 14, False, "middle", MUTED),
                          f'<path d="M{x} {y+12}v218" stroke="#d8e2ea"/>']
        for j, method in enumerate(METHODS):
            key = f"{method}/{stream}/456"
            parts += [f'<g id="{stream}-{method}">', _row(y+51+73*j, method, data[key], limit), '</g>']
    parts += ['<path d="M34 744H1194" stroke="#a5b6c3"/>',
              _text(34, 773, "A    Bars show the share of joint batches with cosine below zero. Both gradient norms must be nonzero.", 16),
              _text(34, 800, "B    Points show medians and lines span the 10th to 90th percentiles of per-presentation mean token JSD.", 16),
              _text(34, 827, "Only scored replay enters B. Gating changes the observed samples and batches, so comparisons are descriptive.", 16),
              '</svg>']
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    sys.stdout.write(render_mechanisms(json.loads(Path(sys.argv[1]).read_text())))

"""Training-only diagnostics for the opt-in v4 replay runs."""
from __future__ import annotations

import math

import torch


SOURCES = ("current", "compatible_replay", "incompatible_replay")


@torch.no_grad()
def mean_entropy(span):
    """Token mean in nats, over exactly the positions scored by OPSD."""
    totals = [torch.special.entr(chunk.float().softmax(-1)).sum() for chunk in span.split(8)]
    return float(torch.stack(totals).sum() / span.shape[0])


def _take_grads(params):
    # Taking ownership avoids cloning the adapter gradients. Subsequent
    # backward calls write to fresh buffers.
    result = [p.grad for p in params]
    for p in params:
        p.grad = None
    return result


def backward_with_cosine(ce, weighted_opsd, peft_model):
    """Measure separate gradients and leave their sum for one optimizer step."""
    params = [p for name, p in peft_model.named_parameters() if "lora_" in name and p.requires_grad]
    if not params:
        raise RuntimeError("No trainable LoRA parameters for diagnostics")

    # Normal v4 steps start with cleared gradients. Preserve any accumulated
    # values without counting them in this minibatch's cosine.
    pending = _take_grads(params)
    ce.backward()
    ce_grads = _take_grads(params)
    weighted_opsd.backward()

    with torch.no_grad():
        squares_ce, squares_opsd, inner = torch.zeros(3, device=ce.device, dtype=torch.float32)
        for p, g_ce, previous in zip(params, ce_grads, pending):
            g_opsd = p.grad
            if g_ce is not None:
                a = g_ce.reshape(-1).float()
                squares_ce.add_(torch.dot(a, a))
            if g_opsd is not None:
                b = g_opsd.reshape(-1).float()
                squares_opsd.add_(torch.dot(b, b))
                if g_ce is not None:
                    inner.add_(torch.dot(a, b))
            for grad in (g_ce, previous):
                if grad is not None:
                    if p.grad is None:
                        p.grad = grad
                    else:
                        p.grad.add_(grad)
        ce_norm, opsd_norm, dot = torch.stack((squares_ce.sqrt(), squares_opsd.sqrt(), inner)).tolist()
    if not all(map(math.isfinite, (ce_norm, opsd_norm, dot))):
        raise RuntimeError("Non-finite gradient diagnostic")
    product = ce_norm * opsd_norm
    cosine = min(1., max(-1., dot / product)) if product else None
    return dict(ce_gnorm=ce_norm, opsd_gnorm=opsd_norm, cosine=cosine)


def _mean(values):
    return math.fsum(values) / len(values) if values else None


class Diagnostics:
    """Retain JSON scalars across batches and reset at each task boundary."""

    def __init__(self, sources):
        self.sources = sources
        self.probes = []
        self.by_source = {s: dict(n_presented=0, n_effective=0, samples=[]) for s in SOURCES}
        for source in sources:
            self.by_source[source]["n_presented"] += 1

    def observe(self, batch_idx, scored, opsd_rows):
        # The rollout array already excludes rows removed by the gates.
        # Empty rollouts are skipped inside OPSD, so use original row indices.
        for opsd_index, tokens, jsd, teacher_h, student_h in scored:
            index = opsd_rows[opsd_index]["presentation_index"]
            group = self.by_source[self.sources[index]]
            group["n_effective"] += 1
            group["samples"].append(dict(batch_index=batch_idx, presentation_index=index, tokens=tokens,
                                         jsd=jsd, teacher_entropy=teacher_h, student_entropy=student_h))

    def backward(self, batch_idx, ce, weighted_opsd, lora):
        probe = backward_with_cosine(ce, weighted_opsd, lora.peft_model)
        self.probes.append(dict(batch_index=batch_idx, **probe))

    def result(self, expected):
        if sum(g["n_effective"] for g in self.by_source.values()) != expected:
            raise RuntimeError("Diagnostic sample count disagrees with OPSD")
        cosines = [p["cosine"] for p in self.probes if p["cosine"] is not None]
        metrics = {
            "diag.grad_cos_mean": _mean(cosines),
            "diag.grad_cos_neg_frac": _mean([c < 0. for c in cosines]),
            "diag.ce_gnorm_mean": _mean([p["ce_gnorm"] for p in self.probes]),
            "diag.opsd_gnorm_mean": _mean([p["opsd_gnorm"] for p in self.probes]),
            "diagnostics": dict(by_source=self.by_source, gradient_probes=self.probes),
        }
        for source, group in self.by_source.items():
            metrics[f"diag.opsd_{source}_mean"] = _mean([r["jsd"] for r in group["samples"]])
        return metrics

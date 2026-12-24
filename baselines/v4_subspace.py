"""Fixed-budget LoRA adaptations of SLoRA-Pre and PaRSP.

SLoRA: ACL 2026 long.247, alina1031/SLoRA, online Sim-Search ('max').
PaRSP: ACL 2026 long.1244, JinhuiBot/PaRSP, constrained optimizer updates.
These are adaptations to one q/v LoRA, not reproductions of the authors'
full-model runs. See docs/v4_subspace.md for the deliberate differences.
"""
from __future__ import annotations

import torch

from baselines.citb.common import (
    batch_pairs, ensure_default_adapter, summarize_sft_metrics, to_pairs, zero_lora_grad,
)


def _modules(lora):
    active = lora.get_active_adapter_name()
    modules = {}
    for name, layer in lora.peft_model.named_modules():
        if hasattr(layer, "lora_A") and active in layer.lora_A:
            a, b = layer.lora_A[active], layer.lora_B[active]
            if a.weight.requires_grad and b.weight.requires_grad:
                modules[name] = (layer, a, b)
    if not modules:
        raise ValueError("Subspace baseline requires trainable LoRA factors")
    return modules


def _truncated_reference(weight, rank, generator):
    """Approximate the leading left singular vectors once per frozen weight."""
    w = weight.detach().float()
    width = min(rank + 16, *w.shape)
    probe = torch.randn(w.shape[1], width, device=w.device, generator=generator)
    q = torch.linalg.qr(w @ probe, mode="reduced").Q
    for _ in range(4):
        q = torch.linalg.qr(w @ (w.T @ q), mode="reduced").Q
    reduced = q.T @ w
    _, u = torch.linalg.eigh(reduced @ reduced.T)
    return q @ u.flip(1)[:, :rank]


def _factor_core(b, a):
    """Return skinny factors and a small core whose product is b @ a."""
    left, rb = torch.linalg.qr(b, mode="reduced")
    right, ra = torch.linalg.qr(a.T, mode="reduced")
    return left, rb @ ra.T, right.T


@torch.no_grad()
def _denoise(a, b, old_a, old_b, reference, generator):
    # Operator increment is B_new A_new - B_old A_old (possibly rank 2r).
    # The common PEFT scaling and input signs cancel for left subspace search.
    r = a.shape[0]
    u, core, vt = _factor_core(torch.cat((b.float(), -old_b), 1), torch.cat((a.float(), old_a)))
    candidates = sorted({max(1, r * i // 10) for i in range(1, 11)})
    candidates = [c for c in candidates if c <= min(*core.shape, reference.shape[1])]
    low_base = u.T @ reference
    scores = []
    factors = []
    for c in candidates:
        # Randomized range finding as in the released search, expressed in
        # the skinny basis to avoid materializing even one dense delta.
        omega = torch.randn(core.shape[1], c, device=core.device, generator=generator)
        q = torch.linalg.qr(core @ omega, mode="reduced").Q
        uc, sigma, vc = torch.linalg.svd(q.T @ core, full_matrices=False)
        uc = q @ uc
        # Compare to one fixed reference subspace as in Sim-Search. Average
        # over retained directions so larger ranks do not gain credit merely
        # for adding axes (or arbitrary zero-singular-value completions).
        scores.append((uc.T @ low_base).square().sum() / c)
        factors.append((uc * sigma, vc))
    best = int(torch.stack(scores).argmax())
    db, da = factors[best]

    # Maintain one rank-r adapter. No base weight or other adapter is modified.
    left, merged, right = _factor_core(torch.cat((old_b, u @ db), 1), torch.cat((old_a, da @ vt)))
    um, sm, vm = torch.linalg.svd(merged, full_matrices=False)
    k = min(r, sm.numel())
    # Keep valid A directions for currently unused rows so they can learn
    # again. Initializing both factors to zero would permanently kill them.
    live = sm[:k] > sm[0] * 1e-6
    a[:k].copy_(torch.where(live[:, None], vm[:k] @ right, a[:k].float()))
    b.zero_()
    b[:, :k].copy_((left @ um[:, :k]) * (sm[:k] * live))
    return candidates[best]


class _SLoRA:
    def __init__(self, cfg):
        self.reference = {}
        self.seed = int(cfg["v31"]["seed"])

    def begin(self, modules, stage):
        self.before = {n: (a.weight.detach().float().clone(), b.weight.detach().float().clone())
                       for n, (_, a, b) in modules.items()}
        device = next(iter(self.before.values()))[0].device
        self.generator = torch.Generator(device=device).manual_seed(self.seed + stage)

    @torch.no_grad()
    def finish(self, modules, lora):
        ranks = []
        for i, (n, (layer, a, b)) in enumerate(modules.items()):
            if n not in self.reference:
                generator = torch.Generator(device=a.weight.device).manual_seed(self.seed + i)
                ref = _truncated_reference(layer.base_layer.weight, a.weight.shape[0], generator)
                # v3's LoRAWrapper multiplies the effective output by D_out.
                # D_out is orthogonal, so compare B A to D_out U_base.
                active = lora.get_active_adapter_name()
                code = getattr(layer, "_cdma_adapter_aliases", {}).get(active, active)
                signs = getattr(layer, "_cdma_codes", {}).get(f"{code}_out_{ref.shape[0]}")
                if signs is not None:
                    ref = ref * signs.to(ref)[:, None]
                self.reference[n] = ref
            ranks.append(_denoise(a.weight, b.weight, *self.before[n], self.reference[n], self.generator))
            # Factor coordinates changed. Adam moments in the old basis no
            # longer correspond to the parameters used by the next stage.
            for param in (a.weight, b.weight):
                lora._optimizer.state.pop(param, None)
        self.before.clear()
        return {"slora_mean_selected_rank": sum(ranks) / len(ranks), "slora_selected_ranks": ranks}


def _update_sketch(previous, pooled, max_rank):
    """Store a low-rank square root of sum(x x^T) without retaining the examples."""
    rows = torch.cat([previous, pooled]) if previous is not None else pooled
    # Diagonalize the smaller Gram matrix. Drop directions at numerical zero.
    if rows.shape[0] <= rows.shape[1]:
        eig, v = torch.linalg.eigh(rows @ rows.T)
        basis = v.flip(1)[:, :max_rank].T @ rows
    else:
        eig, v = torch.linalg.eigh(rows.T @ rows)
        basis = eig.flip(0)[:max_rank].clamp_min(0).sqrt()[:, None] * v.flip(1)[:, :max_rank].T
    return basis


def _protected(sketch, rcond, min_ratio):
    """Right singular vectors complementary to PaRSP's null-space projector."""
    sq = sketch.square().sum(1)
    width = sketch.shape[1]
    limit = width - max(1, int(width * min_ratio))
    retained = sketch[sq > sq.max() * rcond][:limit]
    if retained.numel() == 0:
        return None
    return torch.linalg.qr(retained.T, mode="reduced").Q


def _constrain(delta, mask, protected):
    """Row mask followed by projection of the AdamW step, including decay."""
    update = delta * mask[:, None]
    if protected is not None:
        update = update - (update @ protected) @ protected.T
    return update


class _PaRSP:
    def __init__(self, cfg):
        block = cfg.get("parsp", {})
        self.layer_ratio = float(block.get("layer_ratio", 0.5))
        self.row_ratio = float(block.get("row_ratio", 0.34))
        self.rcond = float(block.get("rcond", 1e-6))
        self.min_ratio = float(block.get("min_ratio", 0.3))
        self.max_rank = int(block.get("sketch_rank", 64))
        if not (0 < self.layer_ratio <= 1 and 0 < self.row_ratio <= 1
                and 0 < self.min_ratio <= 1 and 0 < self.rcond < 1 and self.max_rank >= 1):
            raise ValueError("Invalid PaRSP mask or projection configuration")
        self.history = {}

    def begin(self, modules, stage):
        self.projectors = {k: _protected(v, self.rcond, self.min_ratio) for k, v in self.history.items()}
        self.pending = {(name, j): [] for name in modules for j in (0, 1)}
        self.scores = {}
        self.masks = {}

    def observe(self, modules, lora, model, pairs, targets):
        """Collect statistics once per training forward, excluding recomputation and padding."""
        hooks = []
        token_mask = None

        def set_mask(module, args, kwargs):
            nonlocal token_mask
            token_mask = kwargs.get("attention_mask")

        def pool(k):
            @torch.no_grad()
            def hook(module, args):
                x = args[0].detach().float()
                if x.ndim == 3:
                    if token_mask is not None:
                        mask = token_mask.to(x)[..., None]
                        x = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
                    else:
                        x = x.mean(1)
                self.pending[k].append(x)
            return hook

        def attribute(name):
            # First-order estimate of the supervised log-probability gain
            # per output channel on the first ordinary training batch.
            def hook(module, args, output):
                if not output.requires_grad:
                    return
                activation = output.detach()

                def save(gradient):
                    x = activation.float() * gradient.float()
                    self.scores[name] = -x.reshape(-1, x.shape[-1]).sum(0)

                output.register_hook(save)
            return hook

        try:
            hooks.append(lora.peft_model.register_forward_pre_hook(set_mask, with_kwargs=True))
            for name, (layer, a, b) in modules.items():
                hooks.append(a.register_forward_pre_hook(pool((name, 0))))
                hooks.append(b.register_forward_pre_hook(pool((name, 1))))
                if not self.masks:
                    hooks.append(layer.register_forward_hook(attribute(name)))
            loss, stats = model.compute_supervised_loss(pairs, targets)
        finally:
            for handle in hooks:
                handle.remove()
        loss.backward()
        return stats

    def _select_masks(self, modules):
        # Layer selection followed by output-row localization. A's rank
        # channels have no upstream gradient at zero-init B; use the
        # corresponding B column gradient magnitude for those directions.
        by_layer = {}
        for name, (_, a, b) in modules.items():
            score = self.scores.get(name)
            if score is None:
                # Reentrant checkpointing can run forwards under no_grad.
                score = b.weight.grad.float().norm(dim=1)
                self.scores[name] = score
            key = name.rpartition(".")[0]
            by_layer[key] = by_layer.get(key, 0.0) + score.mean()
        n_layers = max(1, round(len(by_layer) * self.layer_ratio))
        layers = list(by_layer)
        active = {layers[i] for i in torch.stack(list(by_layer.values())).topk(n_layers).indices.tolist()}
        for name, (_, a, b) in modules.items():
            rank_salience = b.weight.grad.float().norm(dim=0)
            for j, scores in enumerate((rank_salience, self.scores[name])):
                mask = torch.zeros_like(scores, dtype=torch.bool)
                if name.rpartition(".")[0] in active:
                    mask[scores.topk(max(1, round(len(scores) * self.row_ratio))).indices] = True
                self.masks[(name, j)] = mask

    @torch.no_grad()
    def step(self, modules, lora):
        if not self.masks:
            self._select_masks(modules)
        params = {(name, j): module.weight for name, (_, a, b) in modules.items()
                  for j, module in enumerate((a, b))}
        before = {key: p.float().clone() for key, p in params.items()}
        stats = lora.step_adapter()
        for key, param in params.items():
            step = param.float() - before[key]
            param.copy_(before[key] + _constrain(step, self.masks[key], self.projectors.get(key)))
        return stats

    @torch.no_grad()
    def finish(self, modules, lora):
        for key, pooled in self.pending.items():
            self.history[key] = _update_sketch(self.history.get(key), torch.cat(pooled), self.max_rank)
        self.pending.clear()
        return {
            "parsp_active_rows": sum(int(m.sum()) for m in self.masks.values()),
            "parsp_total_rows": sum(m.numel() for m in self.masks.values()),
            "parsp_projected_matrices": sum(p is not None for p in self.projectors.values()),
        }


class _SubspaceBaseline:
    def __init__(self, cfg):
        self.name = cfg["v31"]["policy"]
        self.compact = self.name == "slora" and cfg["v31"].get("compact_ce", cfg["v31"].get("version") == "v4")
        self.operator = {"slora": _SLoRA, "parsp": _PaRSP}[self.name](cfg)

    def on_segment_start(self, *, segment, model, lora):
        return {"active_adapter": ensure_default_adapter(lora)}

    def train_on_segment(self, *, segment, model, lora, lr, epochs, batch_size):
        modules = _modules(lora)
        op = self.operator
        op.begin(modules, segment.segment_id)
        pairs, targets = to_pairs(segment.train)
        rows, steps = [], []
        model._last_lr = float(lr)
        for _ in range(epochs):
            for bp, bt in batch_pairs(pairs, targets, batch_size):
                zero_lora_grad(lora)
                if isinstance(op, _PaRSP):
                    rows.append(op.observe(modules, lora, model, bp, bt))
                    steps.append(op.step(modules, lora))
                else:
                    options = {"compact_ce_min_length": 1024} if self.compact else {}
                    loss, stats = model.compute_supervised_loss(bp, bt, **options)
                    loss.backward()
                    rows.append(stats)
                    steps.append(lora.step_adapter())
        extra = op.finish(modules, lora)
        if self.compact:
            extra["slora_compact_ce_batches"] = sum(int(r["compact_ce"]) for r in rows)
        return summarize_sft_metrics(
            batches=len(steps), batch_accs=[r.get("train_batch_acc", 0.0) for r in rows],
            batch_losses=[r["train_loss"] for r in rows],
            answer_token_accs=[r.get("train_answer_token_acc", 0.0) for r in rows],
            grad_norms=[s["grad_norm"] for s in steps], lr_values=[s["lr"] for s in steps],
            total_tokens=sum(r.get("num_total_tokens", 0) for r in rows),
            supervised_tokens=sum(r.get("num_supervised_tokens", 0) for r in rows),
            extra=extra,
        )


def build_subspace(cfg):
    return _SubspaceBaseline(cfg)

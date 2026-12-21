"""Batched greedy decoding for v4; metric logic stays in the frozen v3 evaluator."""
from __future__ import annotations

from typing import Any

from core.evaluate import evaluate_stream as _evaluate_stream


class BatchedEvalModel:
    """Delegate tokenization and padded-width continuation slicing to HFCausalLM."""

    def __init__(self, model: Any, batch_size: int):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("evaluation batch_size must be a positive integer")
        self._wrapped = model
        self._batch_size = batch_size
        self.retries = []

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def generate(self, prompts, max_new_tokens=64):
        # Keep input order for exact per-example provenance. HF's generation
        # code reads the last logit, so right padding changes predictions.
        tokenizer = self._wrapped.tokenizer
        original_side = getattr(tokenizer, 'padding_side', None)
        backbone = getattr(self._wrapped, "model", None)
        was_training = getattr(backbone, "training", None)
        import torch

        predictions = []
        try:
            if original_side is not None:
                tokenizer.padding_side = "left"
            while len(predictions) < len(prompts):
                start = len(predictions)
                batch = prompts[start:start + self._batch_size]
                retry = False
                try:
                    outputs = self._wrapped.generate(
                        batch, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                    )
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    self._batch_size = len(batch) // 2
                    self.retries.append({"failed_size": len(batch), "new_size": self._batch_size})
                    retry = True
                if retry:
                    # Leave the exception scope before releasing cache so
                    # traceback-held tensors can be reclaimed. Retry the same
                    # unsatisfied prompt index, never truncate or skip a row.
                    torch.cuda.empty_cache()
                    continue
                if len(outputs) != len(batch):
                    raise RuntimeError("Model did not return one prediction per prompt")
                predictions.extend(outputs)
        finally:
            if original_side is not None:
                tokenizer.padding_side = original_side
            if was_training is not None and backbone.training != was_training:
                backbone.train(was_training)
        return predictions


def evaluate_stream(*, model: Any, eval_batch_size: int = 8, **kwargs):
    """Use v3's task-specific generation caps, normalization and multi-gold scorer."""
    if (kwargs.get("normalization_cfg") or {}).get("enable_infer_token_audit"):
        raise ValueError("Per-token audit is incompatible with v4 batched evaluation")
    wrapped = BatchedEvalModel(model, eval_batch_size)
    result = _evaluate_stream(model=wrapped, **kwargs)
    if wrapped.retries:
        result["extra"]["v4_eval_oom_retries"] = wrapped.retries
    return result

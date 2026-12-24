"""Demonstration-conditioned SDFT with a frozen, EMA LoRA teacher."""
from __future__ import annotations

import torch

from baselines.basic_baselines.ce_opsd.method import _batch_examples, _example_golds, _pick_nearest_gold
from baselines.basic_baselines.opsd.method import pad_right
from core.formatting import build_user_content, format_for_infer
from methods.v31_replay import V31Replay

TEACHER = "sdft_teacher"
STUDENT = "default"


class SDFTEMAMethod(V31Replay):
    def prepare_adapters(self, lora):
        device = lora.backbone.device
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            lora.create_adapter(TEACHER)
        lora.copy_adapter_weights(STUDENT, TEACHER)
        lora.freeze_adapter(TEACHER)
        lora.set_active_adapter(STUDENT)
        student, teacher = self._parameters(lora)
        # The repository's LoRA wrapper applies an adapter-name-dependent
        # modulation. Both EMA branches must use the same modulation.
        for module in lora.peft_model.modules():
            if hasattr(module, "lora_A") and TEACHER in module.lora_A:
                module._cdma_adapter_aliases = {TEACHER: STUDENT}
        self.ema_shadow = {name: value.detach().float().cpu().clone() for name, value in student.items()}
        initial_lr = float(self.cfg["train"]["lr"]) if self.protocol.get("version") == "v4" else 1e-4
        lora._optimizer = torch.optim.AdamW(list(student.values()), lr=initial_lr)
        assert all(not param.requires_grad for param in teacher.values())

    @staticmethod
    def _parameters(lora):
        student, teacher = {}, {}
        for name, value in lora.peft_model.named_parameters():
            if ".lora_" in name and f".{STUDENT}." in name:
                student[name] = value
            elif ".lora_" in name and f".{TEACHER}." in name:
                teacher[name.replace(f".{TEACHER}.", f".{STUDENT}.")] = value
        if not student or student.keys() != teacher.keys():
            raise ValueError("SDFT adapter parameter names differ")
        return student, teacher

    @torch.no_grad()
    def update_teacher(self, lora):
        student, teacher = self._parameters(lora)
        for name, value in student.items():
            shadow = self.ema_shadow[name]
            shadow.mul_(0.99).add_(value.detach().float().cpu(), alpha=0.01)
            teacher[name].copy_(shadow)

    def train_presentations(self, *, train_examples, model, lora, lr, epochs, batch_size):
        tok = model.tokenizer
        max_len = int(model.cfg.max_seq_len)
        tokens, skipped, examples, steps, truncated = 0, 0, 0, 0, 0
        loss_total = 0.0
        for _ in range(epochs):
            for batch in _batch_examples(train_examples, batch_size):
                prompts = [format_for_infer(tok, ex.instruction, ex.input) for ex in batch]
                rolls = model.sample_rollouts(prompts, max_new_tokens=64, temperature=1.0, top_p=1.0)
                if len(rolls) != len(prompts):
                    raise ValueError("Expected one SDFT rollout per presentation")
                student_ids, teacher_ids, spans = [], [], []
                for ex, prompt, roll in zip(batch, prompts, rolls):
                    if not roll:
                        skipped += 1
                        continue
                    gold = _pick_nearest_gold(tok.decode(roll, skip_special_tokens=True), _example_golds(ex))
                    task = build_user_content(ex.instruction, ex.input)
                    teacher_text = (
                        f"{task}\n\nThis is an example for a response to the question:\n{gold}\n\n"
                        "Now answer with a response of your own, including the thinking process."
                    )
                    if self.protocol.get("version") == "v4":
                        teacher_text = (
                            f"{task}\n\nExample response:\n{gold}\n\n"
                            "Provide only the answer in the demonstrated format."
                        )
                    teacher_prompt = tok.apply_chat_template(
                        [{"role": "user", "content": teacher_text}], tokenize=False, add_generation_prompt=True,
                    )
                    budget = max_len - len(roll)
                    student_prefix = tok(prompt, add_special_tokens=False)["input_ids"]
                    teacher_prefix = tok(teacher_prompt, add_special_tokens=False)["input_ids"]
                    truncated += len(student_prefix) > budget or len(teacher_prefix) > budget
                    student_prefix, teacher_prefix = student_prefix[-budget:], teacher_prefix[-budget:]
                    student_ids.append(student_prefix + roll)
                    teacher_ids.append(teacher_prefix + roll)
                    spans.append((len(student_prefix) - 1, len(teacher_prefix) - 1, len(roll)))
                if not spans:
                    continue
                t_ids, t_mask = pad_right(teacher_ids, pad_id=tok.pad_token_id, device=model.device)
                s_ids, s_mask = pad_right(student_ids, pad_id=tok.pad_token_id, device=model.device)
                lora.set_active_adapter(TEACHER)
                model.model.eval()
                try:
                    with torch.no_grad():
                        logits = model.forward_logits(t_ids, t_mask)
                        teacher_spans = [logits[i, t:t+n].float() for i, (_, t, n) in enumerate(spans)]
                        del logits
                finally:
                    lora.set_active_adapter(STUDENT)
                    model.model.train()
                student_logits = model.forward_logits(s_ids, s_mask)
                losses = [
                    forward_kl(teacher_spans[i], student_logits[i, s:s+n])
                    for i, (s, _, n) in enumerate(spans)
                ]
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite SDFT loss")
                model._last_lr = lr
                loss.backward()
                loss_total += float(loss.detach())
                del student_logits, losses, loss, teacher_spans
                lora.step_adapter()
                self.update_teacher(lora)
                steps += 1
                examples += len(spans)
                tokens += sum(n for _, _, n in spans)
        return {
            "batches": steps, "train.loss": loss_total / max(1, steps),
            "num_total_tokens": tokens, "rollout_completion_tokens": tokens,
            "rollout_sampled_examples": examples + skipped,
            "distilled_examples": examples, "empty_rollouts": skipped,
            "lr": float(lora._optimizer.param_groups[0]["lr"]),
            "truncated_examples": truncated, "ema_decay": 0.99,
            "num_loss_tokens_to_skip": 0, "teacher_source": "ema_adapter",
        }


def forward_kl(teacher, student):
    teacher_log = torch.log_softmax(teacher.float(), dim=-1)
    student_log = torch.log_softmax(student.float(), dim=-1)
    return (teacher_log.exp() * (teacher_log - student_log)).sum(dim=-1).mean()

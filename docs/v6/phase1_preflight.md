# Phase 1 preflight · controlled_v6

The training grid is limited to [15 runs](../../configs/v6/phase1_matrix.csv). [Protocol lock](../../configs/v6/protocol_lock.json) records the v5 revision, frozen data and model manifests, and configuration digest. The only stream is InstrDialog++ with the Order B permutation (2027). Each seed runs C, D, S, M and M+ in that order. The seed sequence is 456, 42, 789. The controller stops for human review after the fifteenth run.

## Checks before training

| Check | Outcome |
|---|---|
| v5 at `a252beeabc566dc3ce16a1a54ee25ec110f88d5e` | 75 tests passed. The offline verifier reconstructed 170 main runs, 4,845 task records and three Cap3 runs. |
| Inputs | 12 files matched the registered SHA-256 checksums. CITB revision `bf50533b5bced4c388691ecc75e26773da96b3fd`. Order B has 38 tasks and 1,890 final predictions per run. |
| Runtime | Python 3.10.20, PyTorch 2.8.0+cu128, CUDA 12.8 build, Transformers 4.48.3, PEFT 0.20.0, one RTX 4090 D (24,564 MiB). |
| v6 | 86 tests passed, including the original suite. Verified v5 results again. |
| CPU smoke | Two synthetic tasks on a tiny Llama with real LoRA updates and deterministic test generations. C, D, S, M, M+ recorded 0, 11, 1, 1, 1 effective JS presentations. |
| GPU smoke | Two compatible Order B tasks, 50 training rows and ten evaluation rows per task. The 8B BF16 M+ check completed 51 updates, evaluated both tasks and saved the adapter. One rollout was rejected by the strict quality filter. No teacher call was needed. This test covers generation and rejection on GPU. The CPU check covers active distillation. |
| Recovery | Tiny-model interrupted training and restored export matched uninterrupted LoRA tensors. A dry run checked the 15-cell order, duplicate suppression, three seed summaries and the manual stop. |

## What is paired

The v5 memory, interleaving, current permutation and SDDR sampler remain in use. The controlled path takes the same seed for model initialization and addresses reference draws by stage and presentation. CE dropout, rollout and OPSD use separate streams per stage and minibatch. Each forward restores Python, NumPy and PyTorch RNG state. Different training trajectories can still lead to different replay inputs and tensor shapes. Equal random addresses do not guarantee identical token masks in different shapes.

C trains with CE only. D distils all compatible replay presentations shorter than 1,024 encoded tokens, subject to the v5 strict quality rule. S draws one uniform representative per eligible original source before generation. M adds a separate uniform draw per representative, keeping it when u < r/p. Rejections never trigger another draw. M+ also sets the sampling temperature to 0.2 and applies the v5 Cap3 redistribution after the initial draw. C through M use 0.1. All methods retain 45 current examples, all 11 replay slots after the first task, learning rate 0.0002, AdamW weight decay 0.01 and no gradient clipping.

At each stage the previous training monitor supplies the accuracy and the historical peak before its last update. The lower envelope r includes the observed state and each feasible one-answer change. A task with its first measurement initializes its peak from that measurement in each state, giving zero degradation as in v5. All probability calculations use binary64 and the initial distribution before any replay draw. The compatibility mass is 0.25. Gates use no evaluation data. Local logs retain the pre-draw probabilities, original source IDs, sample hashes, selected representatives, uniforms, accepted rollouts and effective JS masks.

## Running and validating

Use the registered training commit with the v5 environment. Set `ASSETS` to the parent of the verified benchmark and models directories and `OUT` to an independent private run directory outside the checkout. Keep all caches in the private workspace. The same invocation resumes committed task boundaries and skips completed runs.

```bash
python -B -m unittest discover -s tests
python -B scripts/verify_results.py
CUDA_VISIBLE_DEVICES="" python -B -m scripts.v6.smoke
CUDA_VISIBLE_DEVICES=0 python -B -m scripts.v6.smoke --gpu-assets "$ASSETS" --out "$OUT"
CUDA_VISIBLE_DEVICES=0 nohup setsid python -B -u -m scripts.v6.run --assets "$ASSETS" --out "$OUT" </dev/null >>"$OUT/controller.log" 2>&1 &
python -B -m scripts.v6.report "$OUT" results/v6/phase1 --require-complete
```

Run the last command only after the controller reaches `manual_review`. A file named `PAUSE` in the output directory inhibits the next launch. A worker failure gets at most two retries in the same invocation. Checkpoint, prediction and adapter files stay private. Each seed summary is rebuilt from complete attempts. The decision file records comparisons against C, D and S, including parity with C and the one-point tolerance discussed for review. These are descriptive checks. No threshold authorizes further training.

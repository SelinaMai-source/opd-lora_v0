# Joint Replay and Distillation under fixed budgets

**v7 Phase 1 finished with a RED decision.** The 12 registered core runs used Llama 3.1 8B Instruct on InstrDialog++ Order B. C+ led final accuracy in all three seeds. Joint raised the constrained priority objective, but fell short of both primary controls on mean final accuracy and severe forgetting. The experimental schedule ended at manual review. The conditional Random-Swap training runs were never triggered.

[Final review](docs/v7/final_review.md) · [Per-seed results](results/v7/phase1/report.md) · [Mechanism diagnostics](results/v7/phase1/mechanisms.md) · [v6 comparison](results/v7/phase1/v6_vs_v7.md) · [Preregistration](docs/v7/preregistration.md) · [Reproduction](docs/v7/reproduction.md)

![Joint and its controls on paired accuracy and Tail4 forgetting](results/v7/phase1/figures/paired_seeds.svg)

Run `python -B -m scripts.v7.verify_results` from the repository root to check the public tables. The [training revision](https://github.com/SelinaMai-source/opd-lora_v0/commit/01ee8bbf79edeee4c318f42dbf2cf9e23809545f) precedes this release. Raw predictions, checkpoints, weights and logs remain private. A [digest of the private archive manifest](results/v7/phase1/inventory.json) accompanies the results.

---

# Replay selection and on-policy self-distillation in continual instruction tuning

**Anonymous research artifact** &nbsp; · &nbsp; [Results](results/v4/acl_main/README.md) &nbsp; · &nbsp; [Experimental protocol](docs/protocol.md) &nbsp; · &nbsp; [Data and models](docs/resources.md) &nbsp; · &nbsp; [Failure analysis](results/v4/acl_main/order_b_cap3/report.md)

We study how selecting historical training examples interacts with on-policy self-distillation (OPSD) under a fixed presentation budget. The paper compares random, compatibility-based and degradation-driven replay on two continual instruction-tuning streams. It also tests how the results change with the backbone and task order.

The artifact contains **170 runs** with 4,845 task records and **three additional runs** for the Order B failure analysis. The `v4` identifiers refer to the experimental protocol. They are retained so the tables, configuration hashes and per-task records join on the same run IDs.

## Check the paper results first

Run from the extracted repository root with Python 3.10 or later. The commands below work offline with the standard library. They do not require model files, a GPU or a Git checkout.

```bash
python scripts/verify_results.py --latex build/latex
python scripts/acl_cap3_report.py --from-metrics results/v4/acl_main/order_b_cap3/metrics.json --output build
```

The verifier reconstructs task macro scores, seed means, sample standard deviations and paired comparisons, then checks the Cap3 controls and stage allocations. The first command also writes four LaTeX tables for use with `graphicx`. [Ready-to-use tables](results/latex/) are included. The second command rebuilds the paired failure analysis.

## What changes under a different order?

The table shows final strict-match task macro accuracy in percent. Each comparison uses the same three seeds, 456, 789 and 42. Differences use unrounded values.

| Backbone and order | Stream | SDDR + CE | Replay-only OPSD | Δ (pp) |
|---|---|---:|---:|---:|
| Llama 3.1 8B · A | InstrDialog | 36.60 | 37.44 | +0.84 |
| Llama 3.1 8B · A | InstrDialog++ | 42.79 | 42.97 | +0.18 |
| Qwen2.5 7B · A | InstrDialog | 39.79 | 40.42 | +0.63 |
| Qwen2.5 7B · A | InstrDialog++ | 45.72 | 46.51 | +0.78 |
| Llama 3.1 8B · B | InstrDialog | 36.77 | 38.35 | +1.58 |
| Llama 3.1 8B · B | InstrDialog++ | 42.05 | 33.41 | −8.63 |

Under Order A, the five-seed paired intervals against SDDR + CE include zero on both streams. Under Order B, Replay-only loses accuracy on InstrDialog++ in all three seeds. Restricting draws from any one historical task raises the mean from **33.41% to 37.63%**, leaving a 4.41-point gap to SDDR + CE. Temperature stays fixed at 0.1. The intervention changes replay content and future monitor scores, so it cannot isolate temperature or the direct effect of the gate.

[All tables and paired tests](results/v4/acl_main/report.md) · [Order B task scores](results/v4/acl_main/order_b_tasks.md) · [Paired errors](results/v4/acl_main/order_b_diagnostics/error_cases.md) · [Gradient statistics](results/v4/acl_main/step5_diagnostics.md)

![Training time against final and historical accuracy for two streams on Llama in Order A](results/v4/acl_main/frontier.svg)

## Reproduce the experiments

### 1. Build the environment

For CPU-only regeneration of the main report, figures and run configurations, install only PyYAML in a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install PyYAML==6.0.3
python -m scripts.report --output build
python -m scripts.reproduce export --output build/configs
```

This expands all 173 YAMLs from [one template](configs/template.yaml) and checks them against the [recorded hashes](configs/registrations.json). Run IDs, per-run seeds and protocol groups are also available with `python -m scripts.reproduce list`.

For the training stack, the recorded platform was Linux with Python 3.10 and CUDA 12.8. Use the [version record](requirements.lock) and the SERS dependencies in [requirements.txt](requirements.txt). Other platforms may require compatible PyTorch builds.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest discover -s tests
CUDA_VISIBLE_DEVICES="" python -m scripts.smoke_v4_cpu --acl-main
```

The CPU smoke suite uses tiny randomly initialized models, deterministic stand-ins for decoding and rollouts, and synthetic SERS infills and embeddings. It exercises the training and evaluation paths without downloading weights. Its outputs are test fixtures.

### 2. Prepare assets and check the run

Follow the [data and model instructions](docs/resources.md) to set `ACL_ROOT`, restore the CITB splits from source indices and obtain the required local model files. The example below checks and runs one seed of the exploratory capped condition. The same commands accept any ID printed by `list`.

```bash
RUN=v4_cap3_sddr_replay_instrdialogpp_seed456
python -m scripts.reproduce check --assets "$ACL_ROOT" --run-id "$RUN"
python -m scripts.reproduce train --assets "$ACL_ROOT" --run-id "$RUN" --output outputs
```

### 3. Run a group or the full study

`train` requires a run ID or group name. The full command launches 173 training jobs sequentially on one visible GPU. Use an empty output directory. It includes the three capped cells after the six diagnostic runs. The reference experiment used about 62.3 hours of training and evaluation combined, excluding overhead and failed attempts.

```bash
python -m scripts.reproduce train --assets "$ACL_ROOT" --group all --output full
python -m scripts.report --from-runs full --output full/analysis
python scripts/acl_cap3_report.py --output full
```

The groups are `stage1`, `calib050`, `calib100`, `baselines`, `extra_seeds`, `qwen`, `shuffled`, `diagnostics` and `cap3`. The launcher follows the recorded scope and weight decisions. It stops if a requested run already exists. Each run writes its effective config under `execution/` and its audited metrics under `runs/`. The [Order B extractor](analysis/order_b/README.md) uses the uncapped shuffled runs. The Cap3 report requires three capped runs and their six controls.

## Implementation map

| Component | Source |
|---|---|
| Fixed budgets, memory and replay | [Allocator](core/replay_budget.py), [memory](methods/v31_replay.py), [SDDR and Cap3](methods/v4_replay.py) |
| Self-distillation | [Gates and losses](methods/opsd.py), [training steps](baselines/basic_baselines/ce_opsd/method.py), [diagnostics](methods/v4_diagnostics.py) |
| Baselines | [Adapters](baselines/v4_external.py), [history methods](baselines/v4_history.py), [subspace methods](baselines/v4_subspace.py) |
| Training and evaluation | [Trainer](core/train.py), [metrics](core/v4_evaluate.py), [schedule](core/v4_protocol.py) |
| Analysis | [Tables](scripts/acl_metrics.py), [verification](scripts/verify_results.py), [paired errors](analysis/order_b/README.md) |

## Scope and attribution

This snapshot includes the experimental code, configuration generator, source indices, analysis scripts and results. Raw prediction logs, full corpora, trained adapters and pretrained weights are excluded. The [resource guide](docs/resources.md) lists the third-party research, model terms and data sources. The [protocol](docs/protocol.md) describes selection, reused seeds, adaptations and limitations.

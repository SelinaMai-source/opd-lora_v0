# Reproducing the controlled_v6 extension

Use two worktrees. Train only at [the locked revision](https://github.com/SelinaMai-source/opd-lora_v0/commit/bb63b7168752abdd2d10a83c0e5d3e3144f78a61). Analyze from the published v6-final revision while keeping training HEAD unchanged. The command examples assume Linux, Python 3.10, the [pinned software versions](../../requirements.lock), CUDA 12.8 and a 24 GB RTX 4090 D. Set ASSETS to the absolute private asset root outside both worktrees. Keep all outputs and caches under that root. For figures also install system Cairo, librsvg and the fonts used in scripts/v6_final/figures.py.

## Public verification

Use the v6-final publication checkout. No GPU, private predictions or model weights are needed for public verification. The Python environment must provide PyYAML and the packages in requirements.lock.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
python -B -m scripts.v6_final.verify
python -B scripts/verify_results.py
python -B -m unittest discover -s tests
```

Use the verifier's `--require-complete` flag only on the final publication. Intermediate snapshots have a coverage table with explicit missing cells. The public verifier checks artifact digests, recomputes statistics from strict counts, checks compute and evaluation coverage and regenerates the report and LaTeX tables. [Statistics](statistics.md), [monitor audit](mechanisms.md) and [inference](fresh.md) describe denominators and limitations. Public files exclude raw inputs, prompts, model predictions, private paths, weights, optimizer states and access credentials.

## Inputs

Use the licensed local model snapshots under models, with the folder names in scripts/reproduce.py and [recorded file hashes](../../configs/model_files.json). Use the pinned CITB cache in benchmark/raw_citb. The existing v6 and v7 private execution archives must be available under runs/v6/phase1 and runs/v7/phase1 for the complete private rebuild. Six v6 adapters (C and D, three seeds each) are required for the independent B evaluation. The archived v7 Joint records supply only three concentration references.

```bash
export OUT="$ASSETS/v6_final_runs"
export TMPDIR="$ASSETS/tmp" HF_HOME="$ASSETS/cache/hf" XDG_CACHE_HOME="$ASSETS/cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT/logs" "$TMPDIR" "$HF_HOME"
python -B -m scripts.restore_splits --benchmark-root "$ASSETS/benchmark" --offline
python -B -m scripts.v6_final.protocol --assets "$ASSETS" --register-only
python -B -m scripts.v6_final.fresh --assets "$ASSETS"
```

Run split restoration for new asset directories. The order generator validates existing files before filling missing paths. No training initialization comes from an earlier trained adapter.

## Detached schedule

In a clean worktree of the training revision, verify inputs and run the CPU and isolated GPU fixtures first. The GPU must be free.

```bash
python -B -m scripts.v6_final.smoke
CUDA_VISIBLE_DEVICES=0 python -B -m scripts.v6_final.smoke --gpu-assets "$ASSETS" --out "$OUT/smoke"
CUDA_VISIBLE_DEVICES=0 nohup setsid python -B -u -m scripts.v6_final.run --assets "$ASSETS" --out "$OUT" --resume </dev/null >>"$OUT/controller.log" 2>&1 &
```

Read controller.pid and status.json under OUT. The child inherits the controller lock. Each attempt has its own worker.log and attempt.json. Training checkpoints save optimizer moments, LoRA tensors, memories, holdouts, monitor trace, RNG, completed stages and the experiment identity at task boundaries. An uncommitted partial task can be repeated. The private evaluation files are also committed per task. Resume by issuing the identical command with the same paths and revision. Creating PAUSE under OUT inhibits the next cell. Make sure no active controller or orphan worker holds the lock before launching a replacement. The queue records transient failures and allows two engineering retries. It continues independent cells after a failed job. An unsuccessful cell is never replaced with an estimate.

## Private rebuild

From the publication checkout with CUDA disabled, set DEST to an empty scratch directory inside the private project. Use the same ASSETS. These commands retain the archive and the published tables.

```bash
python -B -m scripts.v6_final.release --assets "$ASSETS" --dest "$DEST" --require-complete
python -B -m scripts.v6_final.verify --assets "$ASSETS" --dest "$DEST" --require-complete
```

During training omit both completeness flags. Add `--with-eval` to release when checking partial inference. Additional adapters will be included as they finish. Current queue state is read from disk. A new snapshot made during training may contain more runs than an earlier Git milestone. Exact wall times and file hashes are specific to the recorded execution. All formal results are derived from validated records. The LaTeX fragments require booktabs. Use a two-column table float and scale the longest fragments to the available line width.

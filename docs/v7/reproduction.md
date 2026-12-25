# Reproducing controlled v7

## Provenance

Use the [preregistration and training revision](https://github.com/SelinaMai-source/opd-lora_v0/commit/01ee8bbf79edeee4c318f42dbf2cf9e23809545f) in a clean training worktree. Use the final v7 revision in a second worktree for the publication steps. Keep the input bundle and private output root outside both checkouts. All paths below are parameters. The controller refuses a mixed revision or registration. Do not reuse a completed run directory for a fresh experiment.

See [the audit](asset_audit.md), [training rules](preregistration.md), [implementation notes](implementation_audit.md), [pinned environment](../../requirements.lock), [model file hashes](../../configs/model_files.json) and [benchmark indices](../../data/citb_indices.json). The [full configurations](../../configs/v7/registered_configs.json) include 12 core cells and three conditional cells. These are the portable dictionaries returned by scripts.v7.protocol.specifications. Inherited catalog fields such as version, stage and status describe templates. The registration, controller and verified results identify executed cells. The SHA256 in each matrix covers the portable configuration before local path binding. The runner records a separate execution identity incorporating the training revision, registered row and source identities. Each attempt preserves its effective YAML and worker snapshot privately.

Use Linux, the recorded Python environment and one CUDA device. Set ASSETS to the absolute path of the local project asset directory. Provide the licensed Meta-Llama-3.1-8B-Instruct snapshot in its models subdirectory and the pinned raw CITB cache in benchmark/raw_citb. The stream restoration command is only needed for a new asset directory. A prepared project already contains benchmark/v4_order_b.

```bash
export OUT="$ASSETS/runs/v7/phase1"
export TMPDIR="$ASSETS/tmp" HF_HOME="$ASSETS/cache/hf" XDG_CACHE_HOME="$ASSETS/cache"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$HF_HOME" "$OUT"
python -B -m scripts.restore_splits --benchmark-root "$ASSETS/benchmark" --offline
```

## Recorded host environment

Training used Linux 5.15.0-107-generic x86_64, driver 620.73.04, one RTX 4090 D with 24,564 MiB, Python 3.10.20, torch 2.8.0+cu128, transformers 4.48.3, peft 0.20.0, accelerate 1.14.0, NumPy 2.2.6, tokenizers 0.21.4, safetensors 0.8.0, huggingface-hub 0.36.2 and PyYAML 6.0.3.

## Tests and queue

Use an unoccupied device for the smoke fixture and the training queue. The fixture has its own synthetic state. It contributes no rows to the results.

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s tests
python -B scripts/verify_results.py
python -B -m scripts.v7.protocol
python -B -m scripts.v7.smoke
CUDA_VISIBLE_DEVICES=0 python -B -m scripts.v7.smoke --gpu-assets "$ASSETS"
CUDA_VISIBLE_DEVICES=0 nohup setsid python -B -u -m scripts.v7.run --assets "$ASSETS" --out "$OUT" </dev/null >>"$OUT/controller.log" 2>&1 &
```

The log and status.json identify the controller PID and active worker. Read execution/RUN_ID/attempt_NNN/worker.log for detailed progress. A PAUSE file in OUT prevents the next cell from starting. Let the active worker finish before lifting the pause. Resume with the same command, revision, environment, assets and OUT. The advisory lock is shared by controller and worker. A completed attempt is validated before promotion. The controller skips promoted cells, and a new attempt resumes a partial cell from its last atomically committed task checkpoint. A partially trained task with no committed evaluation can be replayed. Never load untrusted checkpoint files.

Only a verified GREEN core activates Random-Swap. Manual review ends the schedule. The historical comparison is read from the frozen public v6 task and run files. Rebuilding the historical opportunity audit additionally needs access to the private v6 outputs.

## Results and verification

For a public-only check from the publication checkout, run the following with CUDA disabled.

```bash
export CUDA_VISIBLE_DEVICES=""
python -B scripts/verify_results.py
python -B -m scripts.v7.verify_results
python -B -m scripts.v7.review --out "$TMPDIR/rebuilt_review.md"
```

The editorial review command is limited to this archived set of runs. The generic verifier and decision logic handle the other registered outcomes independently. The public verifier recomputes metrics, checks presentation and compute counts, and regenerates the tables, report and resource decision byte for byte. Reassessing the predictions, full shadow states and adapter hashes requires the private outputs. The commands below write a new export under the private project root. They can be compared with the published files.

```bash
export DEST="$ASSETS/runs/v7/rebuilt"
python -B -m scripts.v7.report "$OUT" "$DEST" --require-complete
python -B -m scripts.v7.verify_results --dest "$DEST" --root "$OUT"
python -B -m scripts.v7.audit_exchange "$OUT" "$DEST"
python -B -m scripts.v7.figures "$DEST"
python -B -m scripts.v7.inventory --assets "$ASSETS" --root "$OUT" --dest "$DEST" --manifest "$ASSETS/runs/v7/rebuilt_inventory.csv"
```

The private inventory uses relative logical names, byte counts and SHA256 fingerprints. It covers the pinned input files, preflight records and complete execution tree including failed attempts, private predictions, configurations, logs, model adapters and optimizer checkpoints. It excludes duplicate views through the runs symlinks and derived tables. The public inventory commits to this file by hash. Re-evaluating an unchanged archive should reproduce that commitment. Independent training has machine-dependent timing, paths, logs and kernel-level variation. Match the protocol and examine paired outcomes without requiring identical wall times or archive hashes.

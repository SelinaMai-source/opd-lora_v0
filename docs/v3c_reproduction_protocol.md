# v3c reference-commit reproduction

The 36 registered conditions come from the original v3c matrix. The repository
retains the original rounded report and its figures. The full precision original
artifacts were unavailable on the inspected server, including the documented
original run root, local snapshots, and Git history. See the recovery manifest
for the result of the check for each original identity.

The trainer, evaluator, replay allocator, normalization, and loss execute from
the clean reference checkout at `9d94b1449ac386cdc178c7fbede260fe3833d3fe`.
The reproduction runner adds observational audit hooks, compressed private
prediction storage, and atomic stage resume state in memory. It records the
reference and runner commits, instrumentation hashes, effective configuration,
model and tokenizer files, dataset and split hashes, and actual environment.
The original per-run scorer installations were unavailable. The recorded
reproduction uses the local evaluator's implementation and reports the observed
scorer backend. Every reproduced trajectory has its own identity.

The reference and published v3.1 code have identical evaluator, answer
normalization, metric helpers and standalone OPSD source at the audited
checkpoints. The newer trainer adds checkpoint and diagnostic hooks, the
replay-budget module adds v3.1 allocations, and the CE+OPSD replay code
adds method-specific RNG entry points. The frozen reproduction retains
the reference path, including its original underfilled replay behavior.

The local datasets contain 19 and 38 distinct task stages, respectively.
The fit, monitor, and official evaluation examples have no within-stage
or cross-stage overlap in either stream. The local PyTorch build is
`2.8.0+cu128`, and the recorded Transformers and PEFT versions match the
reference environment lock. ROUGE-L and BLEU use the locally observed
built-in backends. The original run-specific backend is undocumented.

R and P are scheduled first for both objectives and streams, using seeds 456,
789, and 42. U follows under the same protocol. The queue verifies split
isolation and records actual replay shortfalls, allocations, optimizer steps
and presentations. The full stage matrix stores evaluated tasks in its lower
triangle. The latest resume state includes adapter, optimizer, memory, and RNG
state. After validating the completed evidence, the queue retains the final
adapter and records the final resume-state hash. Per-stage predictions remain
on the compute server compressed without loss.

```bash
git worktree add --detach "$FROZEN_WORKTREE" 9d94b1449ac386cdc178c7fbede260fe3833d3fe
python -m unittest tests.test_v3c_reproduction tests.test_continual_metrics
python -m scripts.run_v3c_reproduction \
  --frozen "$FROZEN_WORKTREE" --root "$OPD_RUN_ROOT/v3c_reproduction" \
  --v31-root "$OPD_RUN_ROOT" --original-root "$OPD_V3C_RUNS" \
  --data-root "$OPD_DATA_ROOT" --model-root "$OPD_MODEL_ROOT"
python -m scripts.export_v3c_reproduction --root "$OPD_RUN_ROOT/v3c_reproduction"
```

Run the same queue command to resume an interrupted trajectory. Use
`--retry-failed` after checking the recorded failure. Each retry has a separate
attempt directory. Send SIGUSR1 to the queue to stop after the active run.


## Structured-intent InsCL

The six structured-intent experiments retain the original InsCL replay and
budget behavior. They add a system prompt that classifies the purpose of
the supplied benchmark instruction and greedy decoding constrained to a
bounded JSON tag schema. The local frozen model, maximum generation length,
transport and memory settings are shared with the earlier adaptation.
Tests reject incomplete arrays, isolated POS codes, and duplicate tags.
The six experiments use separate cache keys, run IDs and protocol identifiers.
The original 98-condition manifest retains the previous three blocked runs.

```bash
python -m pip install --no-deps --target "$OPD_RUN_ROOT/caches/inscl_json_deps" \
  -r experiments/inscl_intent_json/requirements.txt
python -m scripts.run_p0_inscl --v31-root "$OPD_RUN_ROOT" \
  --run-root "$OPD_RUN_ROOT/inscl_intent_json" \
  --model-root "$OPD_MODEL_ROOT" --data-root "$OPD_DATA_ROOT"
```

For a failed stage that exceeded GPU memory, `--retry-failed --run-id <original ID>
--cpu-offload-stage <one-based stage>` resumes the checkpoint and stores autograd
saved tensors on CPU for that stage only. The training source, random streams,
precision, batching and optimizer are the same. The run metadata records the
offloaded stages and the launcher hash.

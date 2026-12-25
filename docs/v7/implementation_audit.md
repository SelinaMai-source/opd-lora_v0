# Controlled v7 implementation audit

## Inheritance and isolation

The v4 catalog supplies the exact task records, inherited model and training configuration through scripts.v7.protocol. The controlled_v7 flag dispatches to V7Replay. Ordinary v4 and controlled_v6 still follow their previous paths. The restricted Cap3 exception for v7 allows the CE-only arm. The v6 runner, snapshots, reports and published scores remain frozen.

All arms cold-start the base model and a fresh LoRA. We inherit the training split, Llama tokenizer and template, memory rule, fit order, interleaving and task-mean SDDR monitor. Unlike v6, the categorical source draw and within-memory example draw use separate streams. Even with the same initial distribution, identical seeds need not reproduce v6 examples. No method identifier enters a shared random key. Model initialization, memory, shuffles, replay, position-specific reference, CE dropout, rollout and auxiliary scoring have controlled keys. Stable representative, priority, removal, entrant and uniform-control keys separate the new decisions. Shadow planning is independent of mutable generators.

## Data and supervision

The existing training holdout pass emits per-probe scores alongside the original task means. Stable IDs align observations across stages. Only completed stages update the history. Shape comes from fit answers. The planner has no evaluation inputs. Memory contains fit examples only. At the first replay stage, 11 draws from a single ten-example memory require one repetition. The inherited relaxation handles the shortage of historical sources.

The realized presentation is re-encoded after replacement. Training checks source, sample, reference, length, eligibility and encoded tensors against the planned identity. A CPU tokenizer check recovered all 1,955 eligible training reference suffixes out of 2,021 using the raw decoder. Standard text cleanup can change punctuation spacing. Token alignment uses the actual CE suffix. The rollout stop token is Llama EOT 128009. The teacher sees the fixed position reference, even when another legal reference wins the quality check. Effective rows are scored together within a minibatch. Student extra forwards count additional JS scoring batches, excluding CE, generation and checkpoint recomputation.

## Recovery and verification

The controller holds an exclusive lock inherited by its worker, records attempt metadata, writes logs and atomically updates status. The shared checkpoint is scoped to a run and includes model, optimizer, progression, history, RNG, input signatures and stage outputs. An interrupted evaluation in the CPU recovery fixture reproduced the uninterrupted export. Repeated invocations reuse finished cells. Failures keep their attempt records and have at most two engineering retries. Invalid completed outputs require investigation.

The test suite covers the empty and one-source cases, token boundaries, representative protection, stable ties, equivalent frozen-state CE plans, shadow purity, mixed-prefix and rejected rows, CE-only counters, result validation and a terminal controller. A fixed-state five-arm replay check passed independently. The v7 scope and fallback change the supervision path from v6. Historical comparisons estimate total protocol differences.

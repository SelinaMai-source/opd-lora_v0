# Phase 1 preregistration

Freeze [the protocol](../../configs/v7/protocol_lock.json), [12 core cells](../../configs/v7/phase1_matrix.csv) and [three conditional cells](../../configs/v7/conditional_matrix.csv) before training. The training commit is captured in registration and every run stamp. The matrix stores per-cell configuration digests. No pilot scores enter any decision.

## Question and schedule

Does moving the second distillation slot with a new CE source help relative to both unchanged replay and CE-only exchange? Run C+ for seeds 456, 42 and 789 first. For each seed in the same order run Local, CE-Swap and Joint. Use one GPU, one fresh model per cell, no hyperparameter selection, no exclusions and no retries for scores. Keep all v6 methods as frozen references.

Use Llama-3.1-8B-Instruct, InstrDialog++ Order B, order seed 2027, 38 stages, 45 fit and five monitor examples per task, monitor seed 456, memory ten per task. Use 11 replays after the first task, SDDR temperature 0.2, compatible mixture 0.25 and Cap3 with inherited early relaxation. Each cell has 2,117 presentations, 407 replays, 1,059 updates, diagonal plus final evaluation and 1,890 final predictions. Inherit q_proj and v_proj LoRA rank 16, alpha 32, dropout 0.05, BF16, batch two, AdamW at 0.0002 with weight decay 0.01 and no clipping. Use the locked prompt, evaluation and truncation rules. C+ sets the auxiliary weight to zero and performs no auxiliary calls. The other arms share JS weight 0.2, beta 0.5, temperature 0.5 and the [dual-prefix rule](method.md).

## Endpoints and decisions

Recompute strict task accuracies from correct counts over totals. Acc is the mean final accuracy over 38 tasks. Learn averages the diagonal. Hist averages the first 37 final accuracies. BWT averages final minus diagonal on those 37. Positive forgetting clips each diagonal-minus-final difference at zero before averaging. Tail4 averages the four largest clipped differences and Worst takes the maximum. Pair by seed at original precision, report equal-weight means and sample SD. Positive Tail4 improvement means comparator minus Joint. All thresholds below are in percentage points. Three training seeds give descriptive evidence only.

Both primary controls must pass the **same** route.

* A requires mean Acc improvement at least 1, at least two strict Acc wins and no mean Tail4 deterioration versus each.
* B requires mean Acc difference at least −0.5, mean Tail4 improvement at least 3 and at least two strict Tail4 wins versus each.

For either route require mean Learn loss at most 1 versus each primary, mean Acc loss at most 1 versus each of C+ and v6 M+, and no single Acc loss greater than 4 versus paired C+. Require validated records and actual exchanges in every Joint run across its 37 historical stages. Some early stages cannot exchange by construction. Flag intervention_too_rare if any Joint run exchanges in fewer than 5% of historical stages.

GREEN requires A or B with all protections, preferring A. YELLOW requires some positive mean Acc or Tail4 change versus at least one primary comparator without a severe paired collapse versus C+ when GREEN fails. Other complete outcomes are RED. Missing or untrustworthy core data are BLOCKED.

Only verified GREEN unlocks the three Random-Swap runs. Use the identical trigger and budget, sampling uniformly among legal outside sources including the top source. Test A or B against Random-Swap independently. Failure leaves ranking unsupported. No further cells are authorized. End in manual_review with auto_continue false. Decisions allocate research effort and carry no significance or acceptance claim.

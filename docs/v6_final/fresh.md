# Locked final-adapter evaluations

Run `python -B -m scripts.v6_final.fresh --assets "$ASSETS"` offline after restoring the v4 splits and the pinned raw CITB cache. Existing outputs must match. The private examples, labels and source indices stay in the asset directory. The public [selection manifest](../../configs/v6_final/fresh_manifest.json) records input fingerprints and per-task counts. The [overlap audit](../../results/v6_final/overlap_audit.json) checks both streams and the [label table](../../results/v6_final/label_distribution.csv) uses anonymous IDs.

The exclusion key is the case-sensitive pair of stripped instruction and input. All 50 training rows per task, including all holdouts and possible memory, and the formal evaluations from both streams are excluded. For each task in canonical InstrDialog++ order, scan the pinned CITB instances in source order, retain the first eligible occurrence of each key and sample up to 50 without replacement using a single Python Random instance seeded with 62027. Earlier selections also enter the exclusion set. Task order and adapter identity do not affect the draw.

The fresh sample has 1,767 rows in 36 tasks. The original splits exhaust task1549 and task459. Task1590 has 28 rows, task639 has 44 and task1713 has 45. The other 33 tasks each have 50. No estimates are imputed for unavailable tasks.

## Independent decoding

The registered controller runs a separate worker for every adapter and mode. The worker reloads the local backbone and default PEFT adapter, checks every adapter tensor against the saved file, disables gradients, uses the backbone chat template and inherits left truncation and left-padded greedy batches of eight. The evaluator retries smaller batches on OOM. Each task saves its private evidence atomically, including generated token counts through the first stop ID, time, peak allocated bytes and retry metadata. Time excludes model loading and artifact writing. Repeating a command resumes completed tasks only when the input signature matches. No optimizer step occurs.

```bash
python -B -m scripts.v6_final.fresh_eval --assets "$ASSETS" --run "$RUN" --out "$FRESH/$RID/$MODE" --order "$ORDER" --backbone "$BACKBONE" --mode "$MODE"
python -B -m scripts.v6_final.fresh_report "$FRESH" "$DEST" --require-complete
```

* E0 decodes all 1,890 formal examples again under the original automatic cap. Changed prediction strings and correctness flags are counted against the archived final evaluation. Any differences remain visible and never trigger score-based retries.
* E1 repeats formal inference with the automatic short-answer cap disabled and a fixed 64-token limit. E1 minus E0 describes the cap change.
* E2 independently generates answers on the fresh sample at the same 64-token limit. Compare common_Acc across E1 and E2 to hold the set of 36 tasks fixed. Acc is a full task macro average within the given mode. A different class mix or prompt sample may still affect the contrast.

Class diagnostics use normalized strict predictions on single-label classification, fixed-region and multiple-choice tasks. The task list is fixed in the manifest. The step ordering and intentionally incorrect tag generation tasks have separate diagnostic kinds and are excluded from the classification mean. Multiple valid references on generation tasks are evaluated with the unchanged multi-gold scorer. For each class task, the sorted normalized source label vocabulary gives stable task-local IDs. Class F1 and recall are macro averaged over positive gold support in that evaluation. Zero-support labels are shown with undefined rates. Unknown predictions count as misses. Balanced accuracy averages per-class recall. The reported classification means average supported class tasks from the common task set equally. The E2 per-class table joins the E2 task table by run ID and task index.

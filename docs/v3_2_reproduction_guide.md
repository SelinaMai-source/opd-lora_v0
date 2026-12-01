# Running the v3.2 queue

Use the recorded Llama-3.1-8B-Instruct model files, processed benchmark data,
PyTorch with CUDA, and the historical environment lock. Set `OPD_RUN_ROOT` to
a new result root and `OPD_V31_ROOT` to the root that retains the earlier replay
and evaluation evidence.

```bash
git worktree add --detach "$FROZEN_WORKTREE" 9d94b1449ac386cdc178c7fbede260fe3833d3fe
python -m unittest tests.test_v32_controls tests.test_v31_controls tests.test_v31_sdft
python -m scripts.run_v32_queue \
  --root "$OPD_RUN_ROOT" --previous "$OPD_V31_ROOT" --frozen "$FROZEN_WORKTREE" \
  --model-root "$OPD_MODEL_ROOT" --data-root "$OPD_DATA_ROOT"
python -m scripts.export_v32_results \
  --run-root "$OPD_RUN_ROOT" --previous "$OPD_V31_ROOT" --output "$OPD_RUN_ROOT/public"
python -m scripts.plot_v32_results "$OPD_RUN_ROOT/public"
python -m scripts.export_v32_paper "$OPD_RUN_ROOT/public" "$OPD_RUN_ROOT/paper_exports"
```

The queue resumes interrupted runs at their last stage boundary when the
recorded configuration and execution identity still match. Stage-level
predictions use lossless gzip. Published results contain no raw prediction text.
The paper build uses `pdflatex` and `bibtex` and exports complete LaTeX sources.

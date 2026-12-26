# Monitor perturbations and replay concentration

[Preregistration](preregistration.md) · [stage concentrations](../../results/v6_final/concentration_diagnostics.csv) · [monitor flips](../../results/v6_final/tv_bound_audit.csv) · [per-run summaries](../../results/v6_final/mechanism_runs.csv) · [groups](../../results/v6_final/mechanism_groups.csv) · [mixture regimes](../../results/v6_final/tv_by_mixture.csv) · [correlations](../../results/v6_final/concentration_correlations.csv)

## Population and timing

Every accepted run contributes 37 stages with history, indexed 1 to 37. Stage 0 has no historical candidates. The policy at stage $t$ uses the training holdout immediately after stage $t-1$. Its peak is the best score **before** that observation. A task's first observed score initializes its own peak. Its first degradation stays zero when its first score is changed.

The TV audit covers the 15 archived v6 runs and all completed v6-final runs. The concentration analysis additionally includes the three archived v7 Joint trajectories under a separate protocol. Their final scores are reconstructed from the diagonal and final strict prediction records. They never fill a v6 factorial cell or enter the v6 correlations. No audit decision is passed back into training.

## Single-probe perturbation

For each historical task, flip each of its $m=5$ binary strict matches separately. Keep the same history before that observation, eligible sources, training-derived compatibility set and model. Recompute that source's degradation as the positive part of peak minus changed accuracy. An observation of $k$ correct answers has $k$ possible correct-to-wrong flips and $5-k$ wrong-to-correct flips. Flips within either group give exactly the same changed source distribution. This lets us evaluate both groups with their exact multiplicities, even on v6 logs that retain only the strict mean. For v6-final we check the five per-example outcomes against that mean. No identity-specific effect can be recovered from historical v6 means.

The initial distribution is $p=a\\operatorname{softmax}(d/\\tau)+(1-a)u$, where $u$ is the compatible-uniform term. A nonempty compatibility set gives $a=0.75$. When it is empty, $a=1$ and all mass follows the degradation softmax. U3 samples uniformly over all historical tasks with $a=0$. Its stored temperature is a template parameter with no effect.

One flip changes a single softmax logit by at most $1/(m\\tau)$. For two or more sources, write $z$ for the log odds of that source under the softmax component and $\\delta$ for the perturbation. Every other source moves in the opposite direction or remains unchanged, so TV equals the absolute change in the perturbed coordinate. The logistic function $\\sigma$ gives

$$
\\mathrm{TV}(p,p')=\\tfrac12\\sum_i |p_i-p_i'|
= a|\\sigma(z+\\delta)-\\sigma(z)|
\\le a\\tanh(|\\delta|/4)
\\le a\\tanh(1/(4m\\tau)).
$$

For fixed $\\delta$, the maximum occurs at $z=-\\delta/2$ by symmetry and unimodality of the logistic density. A single source always has probability one and zero TV. This bound applies to the initial distribution, before finite memory exhaustion, cap redistribution or JRD exchange. It does not bound changes to actual replay draws, learned parameters or test accuracy.

A violation exceeds its own stage bound by more than $10^{-12}$. We sort probabilities in descending order and form a new group when the next value differs from the current group's leading value by more than $10^{-12}$. A change in group membership or ordering counts as one weak-rank change. Internal order in a tied group is irrelevant.

There are $5t$ interventions per stage and $5\\sum_{t=1}^{37}t=3515$ per audited run. All means and rank-change rates pool the underlying flips. P95 is the nearest-rank quantile at one-based index $\\lceil0.95n\\rceil$, including unchanged flips. The maximum bound in a run can exceed the bound for the stage with maximum TV. Use each stage's own bound for checking compliance. The mixture table pools by the actual pair $(\\tau,a)$.

## Source concentration

For shares $x_i$ define $H=\\sum_i x_i^2$ and $N_{\\rm eff}=1/H$. Fields prefixed with `prob_` use initial task probabilities. Fields prefixed with `slot_` use actual CE replay counts divided by 11. They measure distinct objects. The latter includes sampling variation, memory depletion, the first memory's required repeated example, any cap redistribution and any v7 exchange. It includes all CE replay slots, even when distillation is absent.

The auditor reconstructs the source draws from the registered stage seed and remaining memory sizes. In v6 a source draw shares the selector RNG with the within-source example draw. v7 draws the example on its own stream. For each capped stage, count initial draws beyond $\\max(3,\\lceil 11/t\\rceil)$ for each source. The cap triggers if any excess exists. Reassign those draws in original order over eligible remaining sources. Check the reconstructed overflow positions against the log and the post-cap plan against realized sources. In v7 compare against the initial JRD plan and count the subsequent change separately. The `cap` column gives the effective limit. Uncapped runs have a blank cap and cap-trigger rate. They have zero redistributed slots.

Each run's concentration and effective source counts average 37 stage values, taking reciprocals before averaging. The group table pools completed seeds within a backbone, order and method. It reports run means and sample SD for the main outcomes and concentration measures, and counts total redistributed slots across runs. Blank SD indicates only one completed seed.

## Outcome association

Acc is the task mean final strict accuracy. BWT is the mean final minus diagonal change over the first 37 tasks. Both are fractions. Tail4 is the mean of the four largest positive-part diagonal-to-final drops in percentage points. We reconstruct each from integer correct counts and split sizes. Correlations use one row per training run. We report Pearson and Spearman with average ranks for ties, leaving coefficients blank when fewer than three runs are available or either variable is constant. Scope labels distinguish pooled controlled v6, each backbone and order, and the three archived v7 trajectories. The pooled and stratified panels reuse records. They are descriptive, with no independence or causality claim. Changing seed, method, supervision, order and model can affect both axes.

## Reproduction

Use the project environment and write to a private export directory. The raw prediction files, training records, checksums and adapter files remain private. Set ASSETS to the workspace containing the archived runs, ROOT to the independent v6-final output directory and DEST to a separate export directory.

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -m scripts.v6_final.metrics "$ROOT" "$ASSETS" "$DEST"
python -B -m scripts.v6_final.mechanisms "$ROOT" "$ASSETS" "$DEST"
python -B -m unittest discover -s tests -p test_v6_final_mechanisms.py
```

The tests compare weighted perturbations with exhaustive per-observation flips, check ties, verify U3 and cap diagnostics, and enforce separate run-level associations. Public CSV files contain aggregate counts and full-precision measurements only.

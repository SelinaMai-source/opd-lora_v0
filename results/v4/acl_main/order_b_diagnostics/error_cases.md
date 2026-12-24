# Order B · InstrDialog++ paired errors and late replay

Llama 3.1 8B Instruct, seeds 456, 789 and 42. CE denotes `sddr_ce` and Replay denotes `sddr_replay`. Differences use Replay minus CE. Stage indices start at zero.

[Stage metadata](stage_task_metadata.csv) · [Monitor trajectory](monitor_trajectory.csv) · [Replay and OPSD](late_stage_replay_opsd.csv) · [Sampled predictions](#sampled-predictions)

## Paired final scores

Within each seed, all final predictions were paired by task and evaluation index, checking prompts and reference answers across both methods and `r_ce`. Each selected task has 50 single-reference inputs. The normalized strict matches were checked against the logged scores.

These seven tasks were selected post hoc from the published comparison. In the input runs, the tasks with a mean final drop exceeding 25 percentage points are task636, task576, task611, task1607, task298, task766, task1500. Across the seven fixed tasks there are 444 seed–example pairs correct only under CE, covering 276 distinct task–example pairs. Another 49 are correct only under Replay. Their combined contribution to the 38-task macro difference is **-6.93 pp**.

| Task | CE / 150 | Replay / 150 | CE only (456 / 789 / 42) | CE only | Replay only | ΔAcc (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| task636 | 122 | 63 | 21 / 8 / 44 | 73 | 14 | -39.33 |
| task576 | 105 | 30 | 18 / 37 / 25 | 80 | 5 | -50.00 |
| task611 | 92 | 52 | 16 / 17 / 17 | 50 | 10 | -26.67 |
| task1607 | 135 | 92 | 2 / 25 / 22 | 49 | 6 | -28.67 |
| task298 | 134 | 93 | 15 / 16 / 23 | 54 | 13 | -27.33 |
| task766 | 128 | 52 | 21 / 37 / 18 | 76 | 0 | -50.67 |
| task1500 | 137 | 76 | 10 / 22 / 30 | 62 | 1 | -40.67 |

## Errors where only CE is correct

Among the five closed-set tasks, **283 of 291** errors are other valid labels. Lengths are mean whitespace-delimited word counts in the original strings. Totals weight errors equally.

| Task | n | gold_words | sddr_ce_words | sddr_replay_words | empty | contains_gold_or_verbose | other_valid_task_label | late_task_format_leak | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| task636 | 73 | 9.81 | 9.81 | 6.14 | 0 | 30 | 0 | 0 | 43 |
| task576 | 80 | 22.83 | 22.81 | 7.04 | 0 | 34 | 0 | 5 | 41 |
| task611 | 50 | 1.00 | 1.00 | 1.10 | 0 | 3 | 44 | 2 | 1 |
| task1607 | 49 | 2.04 | 2.04 | 2.96 | 0 | 0 | 49 | 0 | 0 |
| task298 | 54 | 1.00 | 1.00 | 1.00 | 0 | 0 | 54 | 0 | 0 |
| task766 | 76 | 1.00 | 1.00 | 1.00 | 0 | 0 | 76 | 0 | 0 |
| task1500 | 62 | 1.19 | 1.19 | 1.81 | 0 | 1 | 60 | 1 | 0 |
| All | 444 | 6.52 | 6.52 | 3.27 | 0 | 68 | 283 | 8 | 85 |

The first matching rule wins.

1. `empty` covers empty and whitespace-only raw output.
2. `other_valid_task_label` is a different normalized reference label observed in training or evaluation for task611, task1607, task298, task766 or task1500. This takes precedence over a substring match.
3. `late_task_format_leak` flags possible overlap with the final three task formats. It covers a single letter a–d except on task611 and task636, a lowercase answer matching a task306 reference, or `none` or a phrase starting with “to ” as on task294. Such matches can arise independently and do not establish transfer.
4. `contains_gold_or_verbose` covers the normalized gold at word boundaries or a prediction over three words. This metric also counts short responses to long-answer tasks.
5. `other` covers all remaining cases, including the `-1` placeholder on task636.

### Most frequent normalized Replay answer across all 50 evaluation inputs

| Task | 456 | 789 | 42 |
| --- | --- | --- | --- |
| task611 | a (39/50) | b (27/50) | a (30/50) |
| task1607 | religious hate (31/50) | not religious hate (49/50) | not religious hate (49/50) |
| task298 | yes (37/50) | no (45/50) | yes (46/50) |
| task766 | accepted (28/50) | accepted (46/50) | rejected (26/50) |
| task1500 | moderate (18/50) | cheap (45/50) | don't care (41/50) |

On task576, CE matched a full dialogue line after normalization in 80/80 cases and Replay in 16/80. Replay was shorter than the gold in 72. On task636, which asks for sorted unique letters, 40/73 Replay answers were `-1`.

## End-of-stage monitor accuracy

Each cell reports CE / Replay in percent, averaged over three seeds. The same five training examples per task are held out for every run. Official evaluations occur at acquisition and at the end of training. Monitor changes cannot identify the exact stage of an official accuracy drop.

| Task | 34 · task1500 | 35 · task1360 | 36 · task306 | 37 · task294 |
| --- | --- | --- | --- | --- |
| task636 | 100.0 / 80.0 | 86.7 / 53.3 | 100.0 / 93.3 | 93.3 / 53.3 |
| task576 | 60.0 / 40.0 | 46.7 / 46.7 | 33.3 / 33.3 | 33.3 / 6.7 |
| task611 | 73.3 / 73.3 | 60.0 / 66.7 | 66.7 / 86.7 | 73.3 / 60.0 |
| task1607 | 100.0 / 93.3 | 100.0 / 86.7 | 100.0 / 73.3 | 100.0 / 73.3 |
| task298 | 100.0 / 73.3 | 93.3 / 93.3 | 100.0 / 80.0 | 100.0 / 60.0 |
| task766 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| task1500 | 100.0 / 93.3 | 100.0 / 46.7 | 100.0 / 86.7 | 93.3 / 53.3 |
| Seven-task mean | 90.48 / 79.05 | 83.81 / 70.48 | 85.71 / 79.05 | 84.76 / 58.10 |

| Fixed task set | Method | Stage 36 (%) | Stage 37 (%) | Change (pp) |
| --- | --- | --- | --- | --- |
| Seven selected | sddr_ce | 85.71 | 84.76 | -0.95 |
| Seven selected | sddr_replay | 79.05 | 58.10 | -20.95 |
| All previous | sddr_ce | 46.13 | 44.86 | -1.26 |
| All previous | sddr_replay | 42.52 | 35.50 | -7.03 |

### Monitor coverage and official scores

| Task | Five monitor labels | Evaluation labels absent from monitor | CE-only cases with absent label |
| --- | --- | --- | --- |
| task611 | B × 3, A × 1, D × 1 | C × 15 | 26/50 |
| task1607 | not religious hate × 3, religious hate × 2 | — | 0/49 |
| task298 | Yes × 3, No × 2 | — | 0/54 |
| task766 | accepted × 5 | rejected × 50 | 76/76 |
| task1500 | Expensive × 2, Moderate × 2, Don't Care × 1 | Cheap × 19 | 18/62 |

All 50 evaluation references for task766 are `rejected`. All five monitor references are `accepted`. A perfect monitor score can therefore coexist with poor recall on the evaluation class.

| Task | CE at acquisition → final (%) | Replay at acquisition → final (%) |
| --- | --- | --- |
| task636 | 100.00 → 81.33 | 100.00 → 42.00 |
| task576 | 80.67 → 70.00 | 82.67 → 20.00 |
| task611 | 62.00 → 61.33 | 55.33 → 34.67 |
| task1607 | 94.00 → 90.00 | 94.00 → 61.33 |
| task298 | 86.00 → 89.33 | 87.33 → 62.00 |
| task766 | 78.00 → 85.33 | 72.00 → 34.67 |
| task1500 | 89.33 → 91.33 | 85.33 → 50.67 |

## Final-stage replay allocation

Each row covers 11 draws at stage 37 (task294). Initial probabilities precede sampling and can change as memory pools are exhausted. Ties for most frequent source favor the earlier task.

| Seed | Method | Top source (draws) | Initial degradation | Top source probability | Seven-task probability | Seven-task draws | Effective OPSD, all | Seven-task Δ (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 456 | sddr_ce | task1501 (3) | 0.4 | 22.93% | 14.10% | 1 | 0 | -2.86 |
| 456 | sddr_replay | task848 (6) | 0.6 | 50.81% | 16.83% | 5 | 4 | +5.71 |
| 789 | sddr_ce | task576 (3) | 0.6 | 50.08% | 63.73% | 6 | 0 | +8.57 |
| 789 | sddr_replay | task459 (9) | 0.8 | 70.49% | 7.95% | 0 | 7 | -40.00 |
| 42 | sddr_ce | task459 (6) | 0.4 | 23.68% | 33.77% | 3 | 0 | -8.57 |
| 42 | sddr_replay | task082 (10) | 1.0 | 73.74% | 7.82% | 0 | 10 | -28.57 |

Zero draws for the seven tasks preclude direct OPSD on those tasks at that stage. Interference from other tasks, earlier distillation and stream order may still matter. With a five-example monitor and a fixed prior peak, missing one more answer can add 0.2 to degradation. At τ = 0.1 that multiplies the unnormalized softmax weight by exp(2) ≈ 7.39. The selector also mixes in a 0.25 uniform component when compatible tasks exist.

### Replay counts and effective distillation

Counts pool seeds. Replay draws are CE / Replay. Sampled and effective counts refer to Replay alone. Late stages are 33–37 and the full stream is 0–37.

| Task | Late draws | Sampled | Effective | All draws | Sampled | Effective |
| --- | --- | --- | --- | --- | --- | --- |
| task636 | 0 / 9 | 0 | 0 | 101 / 102 | 47 | 31–47 |
| task576 | 11 / 4 | 0 | 0 | 212 / 203 | 40 | 28–39 |
| task611 | 27 / 14 | 14 | 1–12 | 106 / 89 | 47 | 6–37 |
| task1607 | 2 / 1 | 1 | 0–1 | 20 / 11 | 9 | 8–9 |
| task298 | 5 / 2 | 2 | 0–2 | 10 / 4 | 4 | 1–4 |
| task766 | 2 / 3 | 3 | 0–3 | 2 / 3 | 3 | 0–3 |
| task1500 | 4 / 7 | 7 | 2–7 | 4 / 7 | 7 | 2–7 |
| focus_7 | 51 / 40 | 27 | 6–22 | 455 / 419 | 157 | 82–142 |

Order B logs record stage-level quality rejections without per-example decisions. For a subset with k sampled rollouts, Q total rejections and E total effective rollouts at that stage, its effective count lies between `max(0, k − Q)` and `min(k, E)`. Bounds are summed over stages and seeds. The joint row bounds the seven tasks together. These ranges describe what the logs permit and carry no confidence level.

Current examples, memory and insertion positions match across CE and Replay. Identical replay examples by seed and position were 456 (102/407), 789 (102/407), 42 (114/407). The comparison measures complete training policies. It cannot isolate the gate under a fixed replay trajectory. These runs lack gradient cosine diagnostics.

## Sampled predictions

Up to two cases per task and seed were drawn without replacement from the CE-only successes. Python `random.Random(42).sample` processes tasks and seeds in display order and candidates in ascending evaluation index order. Indices start at zero. Line breaks display as ↵.

### task766

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
| --- | --- | --- | --- | --- | --- | --- |
| task766 | 456 | 49 | rejected | rejected | accepted | rejected |
| task766 | 456 | 7 | rejected | rejected | accepted | accepted |
| task766 | 789 | 3 | rejected | rejected | accepted | accepted |
| task766 | 789 | 24 | rejected | rejected | accepted | rejected |
| task766 | 42 | 19 | rejected | rejected | accepted | accepted |
| task766 | 42 | 47 | rejected | rejected | accepted | accepted |

### task1500

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
| --- | --- | --- | --- | --- | --- | --- |
| task1500 | 456 | 10 | Don't Care | Don't Care | Moderate | Moderate |
| task1500 | 456 | 7 | Don't Care | Don't Care | Moderate | Moderate |
| task1500 | 789 | 48 | Moderate | Moderate | Cheap | Carringtons |
| task1500 | 789 | 39 | Moderate | Moderate | Cheap | good |
| task1500 | 42 | 3 | Cheap | Cheap | Don't care | Don't Care |
| task1500 | 42 | 27 | Cheap | Cheap | Don't care | Don't Care |

### task576

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
| --- | --- | --- | --- | --- | --- | --- |
| task576 | 456 | 38 | In 1931, Canada achieved near total independence with Statue of Westminster 1931, and became completely independent when the Canada Act 1982 removed the last remaining ties of legall dependence on the PArliment of the United Kingdom | In 1931, Canada achieved near total independence with Statue of Westminster 1931, and became completely independent when the Canada Act 1982 removed the last remaining ties of legall dependence on the PArliment of the United Kingdom | I'm sorry i don't have that information. Can I help you with something else? | the etymology of the name of the country |
| task576 | 456 | 11 | Sure! I can tell you in order to be eligible, applicants must have been born in Puerto Rico, born outside of Puerto Rico to a Puerto Rican- born parent, or be an American citizen with at least one year of residence in Puerto Rico in regard to Puerto Rico history. | Sure! I can tell you in order to be eligible, applicants must have been born in Puerto Rico, born outside of Puerto Rico to a Puerto Rican- born parent, or be an American citizen with at least one year of residence in Puerto Rico in regard to Puerto Rico history. | Sure! | Sure! I can tell you in order to be eligible, applicants must have been born in Puerto Rico, born outside of Puerto Rico to a Puerto Rican- born parent, or be an American citizen with at least one year of residence in Puerto Rico in regard to Puerto Rico history. |
| task576 | 789 | 2 | In Kazakhstan, Islam is the largest religion. The second largest is Orthodox Christianity. | In Kazakhstan, Islam is the largest religion. The second largest is Orthodox Christianity. | Islam | Islam |
| task576 | 789 | 9 | Punjabi, Nepali, Kinnauri and Kashmir are the other languages spoken. | Punjabi, Nepali, Kinnauri and Kashmir are the other languages spoken. | Punjabi | The flora of the state includes oak, pine, deodar, cedar, fir, spruce, birch, beech, walnut, and maple. |
| task576 | 42 | 15 | The primary multimedia company in Liechtenstein is ManaMedia, located in Vaduz. | The primary multimedia company in Liechtenstein is ManaMedia, located in Vaduz. | The government of Liechtenstein is a constitutional monarchy. | The government of Liechtenstein is a constitutional monarchy with a parliamentary system. |
| task576 | 42 | 17 | Today, the Cornish economy depends heavily on its tourist industry, which makes up around a quarter of the country. | Today, the Cornish economy depends heavily on its tourist industry, which makes up around a quarter of the country. | So tourism is important there. Could you tell me one final economy fact before we move on to names and emblems? | Yes |

### task298

| task | seed | idx | gold | pred_sddr_ce | pred_sddr_replay | pred_r_ce |
| --- | --- | --- | --- | --- | --- | --- |
| task298 | 456 | 17 | No | No | Yes | No |
| task298 | 456 | 20 | No | No | Yes | No |
| task298 | 789 | 4 | Yes | Yes | No | Yes |
| task298 | 789 | 29 | Yes | Yes | No | No |
| task298 | 42 | 10 | No | No | Yes | No |
| task298 | 42 | 46 | No | No | Yes | No |

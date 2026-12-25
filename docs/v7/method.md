# Joint Replay and Distillation under Fixed Budgets

## Persistent loss on probes

For each past task $i$, retain the initial scores $b_{ij}$ and two latest observations $u_{ij}$ on the same five held-out training probes. Missing observations equal the initial score. At the start of stage $t$ set

$$s_i = \\frac{1}{5} \\sum_j [ b_{ij} - \\max(u_{ij,t-2}, u_{ij,t-1}) ]_+.$$

Use strict match for short-answer tasks and token F1 otherwise, based on training answer shape. Two different one-probe errors at successive times contribute zero if both recover on the other observation. A repeated loss of one full point on a single probe contributes 0.2. The existing SDDR mean remains separate. These probe scores are available from one monitoring pass after training each stage.

## Constrained objective

After the first task the initial SDDR plan $R^0$ contains 11 replay presentations interleaved with 45 fit examples. Write $P$ for its sources and $H$ for historical memory. Choose one seeded uniform eligible representative per available source. Protect an original position even for sources with no eligible representative. An eligible presentation has a legal nonempty training target and fewer than 1,024 encoded tokens under the fixed position reference rule. Sort eligible sources by decreasing score with stable seeded ties. Let $a,b$ be the top two.

Maximize $\\sum_{i\\in S}s_i$ subject to all of the following.

* Keep the 11 replay slots, all current examples, all protected positions and the effective per-source cap. Preserve every original source and change at most one replay position.
* Keep the original representative set as the available choices for original sources. Select at most one representative per source and at most $\\min(2, k)$ sources, where $k$ is the initial eligible source count. Require $S\\subseteq\\mathrm{sources}(R)$.
* Permit an exchange only when $k\\ge2$. Fix the donor among unprotected repetitions by lowest source score, then highest multiplicity, then stable tie key. The replacement must come from eligible fit memory in $H\\setminus P$ at that position. Preserve the position and use a seeded eligible example of the entering source.

With two representatives and a legal donor, let $c$ maximize the external score at that donor. Without an exchange the optimum is $s_a+s_b$. Every legal exchange preserves these representatives and adds just one candidate $i$. The best attainable sum is $s_a+\\max(s_b,s_i)$ since all scores are nonnegative. Maximizing over the external set gives

$$\\Delta^* = \\max(0,s_c-s_b).$$

Keeping the original plan realizes zero gain. Choosing $a,c$ after exchanging realizes the positive optimum. The implementation ignores gains of at most $10^{-12}$ for numerical ties. Missing donor, empty external pool or fewer than two candidates imply no exchange. Source coverage increases by one on exchange and maximum multiplicity cannot increase. The first stage has no history, the second allows one target and each subsequent stage allows two, giving at most 73 generations.

The proof conditions on the chosen donor and fixed original representatives. A different position may select a different reference and change eligibility. A brute-force test checked 1,200 random plans within these constraints. The proxy carries no guarantee for future accuracy, forgetting or global training optimality.

## Intervention

C+ uses pure CE. Local retains the original plan and distils the top available representatives. CE-Swap uses the optimal exchange but keeps $a,b$ as targets. Joint substitutes $c$ for $b$ in the target set on exchange. Conditional Random-Swap uses the same trigger and a uniform eligible external source. The CE plans of CE-Swap and Joint coincide given the same state. Online parameters, monitors and later plans may diverge.

All presentations contribute CE. Each selected representative gets one temperature-0.5 student continuation. The inherited strict overlap and length rule checks legal references. Accepted rows use student histories. Rejected rows use the fixed CE answer prefix without resampling. The teacher is the frozen base with adapters disabled, conditioned on that same privileged answer in either case. The student prompt omits the privilege. Both paths share the 64-token cap, stop token and JS reduction, and can coexist in one batch. A differing token changes the conditioning only at subsequent positions. Reports separate the actual history changes from fallback counts. This shared supervision does not isolate the value of fallback.

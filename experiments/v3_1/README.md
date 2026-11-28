# PGDR–OPSD v3.1 experiment registration

The fixed manifest contains 36 phase-one and 62 phase-two training identities.
The three-seed design uses 456, 789 and 42. The independent sensitivity table
extends both fixed56 rho=0.20 selectors with 2024 and 2025. Both selectors share
the fixed56 rho=0 results. Neither these seeds nor the ratios depend on outcomes.

Phase one uses the corrected v3c current examples and replay capacity schedule.
Phase two also covers 25% and 50% replacement of the selected history and a
separate fixed56 ratio sweep with 0, 6, 11 or 22 historical presentations from
stage two onwards. A distinct local RNG is used for replacement. Fixed56
memory and current plans share RNG keys across selectors and replay fractions.

All runs use monitor seed 456 on training-only examples and finish the full
stream. The held-out evaluation cannot influence sample selection, optimizer
updates, stopping or checkpoints. The evaluation retains the v3c reference-aware
greedy output limits. Retries resume the same identity, with attempt records.

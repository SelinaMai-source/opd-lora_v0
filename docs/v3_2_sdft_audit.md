# SDFT benchmark adaptation audit

The upstream implementation initializes a separate full teacher, applies reference-model synchronization, conditions it on demonstrations, and asks for the thinking process. The reported benchmark adaptation uses an EMA on LoRA parameters, the shared Llama backbone, a completion cap of 64, and the benchmark learning rate of 2e-4. The upstream example uses a 1024-token completion cap, 0.1 warmup and a different base learning rate. This is an adaptation to the shared benchmark.

Across 1710 retained final predictions, 860 had an explicit thinking prefix, 1710 were near their output limit and 0 matched exactly. These descriptive audits do not use evaluation scores for configuration choices. The saved text cannot certify EOS/EOT token histories. The benchmark objective rewards short answers, so the reasoning-heavy output is evidence of a generation-protocol mismatch.

- sdft_overfit8, task 1: monitor accuracy 0.0000, monitor Token F1 0.0519, optimizer updates 16.
- sdft_single, task 1: monitor accuracy 0.0000, monitor Token F1 0.0768, optimizer updates 23.
- sdft_multi, task 1: monitor accuracy 0.0000, monitor Token F1 0.0836, optimizer updates 23.
- sdft_multi, task 2: monitor accuracy 0.0000, monitor Token F1 0.2333, optimizer updates 23.
- ce_single, task 1: monitor accuracy 0.0000, monitor Token F1 0.0670, optimizer updates 23.
- ce_opsd_single, task 1: monitor accuracy 0.0000, monitor Token F1 0.0525, optimizer updates 23.

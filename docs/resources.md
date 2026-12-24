# Data, models and compute

The [protocol](protocol.md) explains which runs use each resource. Reading or checking the released results requires no model files. Rebuilding the streams requires Python 3.10 or later and a copy of the pinned CITB sources. Training additionally requires local model files and the [training dependencies](../requirements.txt).

## Reconstruct the data

The source is [CITB, Findings of EMNLP 2023](https://github.com/hyintell/CITB), revision [bf50533](https://github.com/hyintell/CITB/tree/bf50533b5bced4c388691ecc75e26773da96b3fd). The source lists are `cl_dialogue_tasks.txt` and `cl_38_random_tasks.txt`. Names in the paper refer to **custom subsets and splits** of those tasks.

Use a fresh working directory outside the source tree for assets. Run the commands from the repository root on Linux.

```bash
export ACL_ROOT="$PWD/../experiment-assets"
mkdir -p "$ACL_ROOT/models" "$ACL_ROOT/benchmark"
python -m scripts.restore_splits --benchmark-root "$ACL_ROOT/benchmark"
```

The [reconstruction script](../scripts/restore_splits.py) downloads the pinned GitHub tree and source files, checks file identities and reads [zero-based training indices](../data/citb_indices.json) into each task's `Instances` list. It uses the first definition as instruction and keeps distinct references in source order. It recreates the two 50-train, 10-evaluation input files, then builds the expanded held-out sets. SHA-256 checks cover each initial split and each expanded order. The downloaded upstream training scripts are reference files and are never executed.

| Subdirectory of `benchmark/` | Contents |
|---|---|
| `raw_citb/` | Source cache, including the upstream tree index |
| `instrdialog/` and `instrdialogpp/` | Intermediate splits used to extend evaluation |
| `v4/` | Order A data files and `manifest.json` with evaluation indices |
| `v4_order_b/` | Order B data files, permutation and original task IDs |

On a disconnected machine, copy the complete `benchmark/raw_citb/` cache and add `--offline` to the reconstruction command. The split manifests and all six data files were compared byte for byte against the experiment inputs. The results package includes the source indices instead of the underlying task corpora. Consult the upstream tasks' source and use conditions before working with the data. Examples can contain conversational and other sensitive text. Avoid publishing unfiltered prompts, predictions or local logs.

## Obtain model files

Use an authorized download of each required snapshot. Place its runtime files directly under the indicated directory inside `$ACL_ROOT/models/`, preserving the original filenames. The [runtime file manifest](../configs/model_files.json) lists the exact filenames and SHA-256 values. The revision IDs below identify third-party assets.

| Required for | Snapshot and revision | Local directory |
|---|---|---|
| Llama runs | [LLM-Research/Meta-Llama-3.1-8B-Instruct on ModelScope](https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct) · `359efdbb8af05b788a4ad4185215c6b8caa9052c` | `Meta-Llama-3.1-8B-Instruct/` |
| Qwen transfer | [Qwen/Qwen2.5-7B-Instruct on ModelScope](https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct) · `16c174980d8a1492910551634b4969e69cdc2444` | `Qwen2.5-7B-Instruct/` |
| SERS only | [Princeton NLP supervised SimCSE on Hugging Face](https://huggingface.co/princeton-nlp/sup-simcse-roberta-base/tree/4bf73c6b5df517f74188c5e9ec159b2208c89c08) · `4bf73c6b5df517f74188c5e9ec159b2208c89c08` | `sup-simcse-roberta-base/` |

Allow about 30 GiB for the three sets of runtime files, plus separate space for downloads, caches, checkpoints and run outputs. For each backbone, keep the four safetensors shards, index, tokenizer, generation configuration and the snapshot-specific `configuration.json` alongside `config.json`. A different model mirror can change metadata or a tokenizer even if the model name matches. The input check reports mismatches before launching a run.

The model weights are obtained separately under their upstream terms. See the [Llama 3.1 model card and Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), the [Qwen2.5 model card and Apache 2.0 license](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and the [SimCSE model page](https://huggingface.co/princeton-nlp/sup-simcse-roberta-base). Keep any required notices with local copies. No new license for those assets is granted here.

After installing the Python dependencies in the [setup instructions](../README.md), verify one group or all groups without running training.

```bash
python -m scripts.reproduce check --assets "$ACL_ROOT" --group stage1
python -m scripts.reproduce check --assets "$ACL_ROOT" --group all
```

The first check needs Llama and Order A. The second includes Qwen, SimCSE and Order B. The training worker uses local files with model-hub access disabled. SERS runs the SimCSE encoder on CPU and uses scikit-learn for clustering.

## Recorded environment and costs

The reference environment used Linux, Python 3.10.20, PyTorch 2.8.0+cu128, Transformers 4.48.3, PEFT 0.20.0, Accelerate 1.14.0 and NumPy 2.2.6. The single-GPU setup used an NVIDIA GeForce RTX 4090 D with 24 GiB of memory. Library versions, hardware, stochastic generation and kernel selection can affect results even at fixed seeds.

| Successful runs | Training hours | Formal evaluation hours | Maximum allocated GPU memory |
|---|---:|---:|---:|
| 170 experiment runs | 42.43 | 18.33 | 23.04 GiB |
| 3 additional Cap3 runs | 1.12 | 0.43 | 20.07 GiB |
| Total | 43.55 | 18.76 | 23.04 GiB |

Times sum recorded wall-clock intervals for completed runs. Training includes method hooks and any training monitors. Formal evaluation is timed separately. These sums exclude model loading, queue time, data preparation, development and failed attempts. Peak memory is the maximum CUDA allocation during training or evaluation. Driver overhead and allocator reservations may require additional capacity. Two failed baseline attempts and their loss implementation changes are described in the [protocol](protocol.md).

Rollouts count stochastic training generations before quality filtering, including SDFT empty samples and SERS sampled completions. SERS greedy label generations are reported separately. Matching the number of updates does not equalize total tokens, auxiliary memory or model passes. The time–accuracy frontiers use three-seed means without uncertainty bands.

## Sources for baseline adaptations

These are references for the [local implementations](protocol.md#baseline-adaptations). The training worker does not need separate upstream trainer installations.

| Method | Publication | Reference implementation |
|---|---|---|
| SDFT | [ICML 2026](https://proceedings.mlr.press/v306/shenfeld26a.html) | [Self-Distillation](https://github.com/idanshen/Self-Distillation/tree/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e) |
| KPIG | [ACL 2025](https://aclanthology.org/2025.acl-long.1153/) | [Local implementation based on the paper](../baselines/kpig/method.py) |
| FOREVER | [ACL 2026](https://aclanthology.org/2026.acl-long.1144/) | [FOREVER](https://github.com/WoodScene/FOREVER/tree/bbeb549a21e59d9490f20a2b02099ee766a67f48) |
| SERS | [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/087b346ca4d6dd6fcd0663ff6c9a6b69-Abstract-Conference.html) | [LLM_CL_SERS](https://github.com/JerryWangJun/LLM_CL_SERS/tree/1916e0d96d602c4fab25651320342cc13ae508c7) |
| CLoRA | [ACL 2025](https://aclanthology.org/2025.acl-long.940/) | [CLoRA](https://github.com/sutakori/CLoRA/tree/802cda88cd21e839326701ba5c2ba48cbd317be0) |
| SLoRA-Pre | [ACL 2026](https://aclanthology.org/2026.acl-long.247/) | [SLoRA](https://github.com/alina1031/SLoRA/tree/0faf15fd6562ed3e146e8733205f59ef9742ba0f) |

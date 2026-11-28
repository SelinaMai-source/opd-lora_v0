# PGDR–OPSD v3.1 reproduction

The registered manifest fixes 98 independent runs and their configuration
hashes. The manifests and summaries retain the earlier 36 corrected v3c
identities separately. Unavailable metrics are missing values. The released
three-decimal v3c figures and tables are retained as display records.

## Inputs and common environment

Put the two multireference files under the stream subdirectories documented
in [data/README.md](../data/README.md). Obtain the authorized base model and
point the model variable at its local Hugging Face safetensors directory.
Use a Python 3.10 environment with the existing versions in
[requirements.lock](../requirements.lock). The original v3.1 environment had
neither rouge-score nor sacrebleu available. It uses the repository's
token-level ROUGE-L and BLEU fallbacks in training reference selection and
evaluation. Installing these scorers can change both training and evaluation.

```sh
pip install -e . --no-deps
export OPD_DATA_ROOT=/path/to/processed_benchmarks
export OPD_MODEL_ROOT=/path/to/Meta-Llama-3.1-8B-Instruct
export OPD_RUN_ROOT=/path/to/local/experiment_artifacts
export OPD_V3C_RUNS=/path/to/original_v3c/runs
```

For InsCL, install the pinned additions into a separate target directory, then
make the two NLP resources and phrase encoder available in the matching cache.

```sh
python -m pip install --no-deps --target "$OPD_RUN_ROOT/caches/inscl_deps" \
  -r experiments/v3_1/inscl-requirements.txt
PYTHONPATH="$OPD_RUN_ROOT/caches/inscl_deps" python -m nltk.downloader \
  -d "$OPD_RUN_ROOT/caches/nltk_data" punkt_tab averaged_perceptron_tagger_eng wordnet
HF_HOME="$OPD_RUN_ROOT/caches/phrase_bert_hf" python -c 'from huggingface_hub import snapshot_download; snapshot_download("whaleloops/phrase-bert", revision="6f68f4dc2d28aadefa038c79023dc7dfd51f6495")'
```

## Training and resume

From a committed checkout, use the complete phase queue, an individual phase,
or a registered run ID. Each launched attempt records its committed code
revision, launch configuration, dataset and model file hashes, package
versions, and state. Runtime paths and launch commands stay with the local
attempt.

```sh
python -m scripts.run_v31_queue --stage all
python -m scripts.run_v31_queue --stage 1
python -m scripts.run_v31_queue --stage 2
python -m scripts.run_v31_queue --run-id v31_no_replay_ce_instrdialog_seed456
python -m scripts.run_v31_queue --stage all --resume
```

The queue uses one GPU process at a time. Phase two starts after the initial
phase-one pass. An interrupted run resumes its own latest atomically saved
stage checkpoint in a fresh attempt directory. The checkpoint includes the
optimizer, trainable adapter, monitor and replay state, stage positions and
RNG states. SDFT also saves the EMA teacher. Each new checkpoint replaces the
preceding resume checkpoint for that run. Earlier attempts and their already
written local logs are retained. SIGUSR1 requests that the queue stop after
its current run.

The fixed56 methods share memory-building and current-order RNG keys within
each stream and training seed. The legacy corrected defaults stay available.
A fixed56 40% cell with a single prior task presents all ten unique lawful
history samples and uses repeats to reach 22. At the same history capacity,
the matched-current no-replay control presents 55 current examples. The
perturbation experiment preserves the unperturbed selector's 6+5 allocation
attempt, which can result in 6+4 actual samples.

SDFT-LoRA uses a demonstration-conditioned forward KL and EMA in the LoRA
parameterization. The adaptation is based on the paper and pinned official
implementation, which has no license file at that revision. The adaptation
uses the repository's shared model and training code.
[Paper](https://arxiv.org/abs/2601.19897)
[Pinned implementation](https://github.com/idanshen/Self-Distillation/tree/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e)

InsCL uses local tags with matched memory. The pinned upstream license is
retained alongside the adaptation. It uses empirical cosine-ground-cost
POT transport, English POS tagging and lemmatization, and cosine DBSCAN at
epsilon 0.1 and minimum five samples. Exact-zero distance uses uniform
weights. A tag or transport failure is recorded in the attempt.
[Paper](https://aclanthology.org/2024.naacl-long.37/)
[Pinned implementation](https://github.com/OPPO-Mente-Lab/InsCL/tree/3ad357c2e21ea1ac4c0a69f7e4d8b05d85873ec6)

## Numeric results, figures and manuscript exports

```sh
python -m scripts.export_v31_results --original-v3c "$OPD_V3C_RUNS"
python -m scripts.plot_v31_results
python -m scripts.export_v31_paper --output "$OPD_RUN_ROOT/paper_exports"
```

The main summary requires the original three seeds and the separate
sensitivity summary requires all five. Normalize each seed from a complete
stage matrix before grouping. Per-seed comparisons use the same stream and
seed. The first task lacks history, so its Historical Accuracy and BWT are
undefined. Predictions, model weights, checkpoints, and the private
Chinese history source stay local.

The supplemental manuscript compiles independently with pdflatex and bibtex.
It contains complete replacement setup, experiments, and appendix sections.
The reference manuscript was available as a PDF. The original ACL project
source is needed to produce a full replacement for the original submission.

# Stage 1 — domain-adaptive fine-tuning

Fine-tune and evaluate a protein language model entirely offline on HPC clusters.
This is the first stage of the RewardProt pipeline; see the top-level README for how
it feeds Stage 2. Self-contained scripts:

- `train_protgpt2.py` – handles dataset loading, optional sequence filtering, curriculum tokens, automatic batch-size tuning, and Hugging Face Trainer bookkeeping.
- `train_progen2.py` – the ProGen2 port, with optional LoRA (`--use_lora`). See [Other model families](#other-model-families-progen2-protgpt3).
- `train_protgpt3.py` – LoRA fine-tuning for ProtGPT3-10B. See [Other model families](#other-model-families-progen2-protgpt3).
- `merge_lora.py` – merges a LoRA adapter checkpoint into its base model.
- `evaluate_generation.py` – benchmarks any checkpoint via perplexity, compositional statistics, amino-acid distributions, and fresh sequence generation (optionally comparing against a baseline model).

The default workflow is orchestrated by `run_finetune.sh`, a SLURM-ready job that runs training first and then the full evaluation suite on the resulting checkpoint.

## Layout

- `train_protgpt2.py` / `evaluate_generation.py` – training and evaluation entry points, run directly from this directory.
- `run_finetune.sh` – SLURM batch script with configurable paths and hyperparameters.
- `data/` – placeholder for FASTA training corpora (not tracked).
- `outputs/` – default root for run artifacts (`<run_id>/checkpoints, metrics, plots, analysis`).

## Requirements & Setup

1. **Python** ≥3.9 with CUDA-enabled PyTorch, `transformers`, `datasets`, `matplotlib`, and `numpy` installed. The provided SLURM script assumes a conda env named `ProtRLenv`.
2. Ensure the pretrained ProtGPT2 weights are already cached locally (compute nodes run in offline mode). Update `MODEL` in the SLURM script or pass `--model_name` when running locally.
3. Place your FASTA file (single-letter amino-acid sequences) under `data/` or any accessible path.

Example environment creation:

```bash
conda create -n ProtRLenv python=3.10 pytorch cudatoolkit -c pytorch -y
conda activate ProtRLenv
pip install transformers datasets matplotlib numpy
```

## Training (`train_protgpt2.py`)

Basic invocation:

```bash
python train_protgpt2.py \
	--fasta_path data/your_dataset.fasta \
	--output_dir outputs \
	--model_name /path/to/protGPT2_model \
	--epochs 40 --block_size 512 --batch_size 2 --grad_accum 16
```

Key options:

- `--run_id` to override the auto `job_<SLURM_JOB_ID>` naming and keep runs organized.
- `--auto_tune_batch` scans the GPU to maximize per-device batch size safely.
- `--baseline_model_name` records reference metrics for an un-finetuned model before training starts.
- `--min_len / --max_len` filter sequences by length; `--add_length_bucket_tokens` prepends bucket tags (e.g., `<LEN_0100>`) for controllable generation.
- Early stopping is controlled via `--early_stopping_patience` and `--early_stopping_min_delta` (uses eval loss).
- Use `--eval_only` to skip training and just evaluate an existing checkpoint against the provided FASTA.

Artifacts per run are written under `outputs/<run_id>/`:

- `checkpoints/` – Hugging Face checkpoints plus a guaranteed `final/` directory.
- `metrics/` – `config.json`, `loss_history.json`, `summary.json`, and evaluation metrics.
- `plots/` – loss curves per epoch.

### Fine-tuning methodology

- **Data preparation:** FASTA entries are stripped of whitespace, filtered to sequences ≥20 aa, optionally length-clipped, and then tokenized per sequence with an explicit EOS token. The dataset is shuffled and split 90/10 so the Trainer always has a held-out evaluation set for early stopping.
- **Optional conditioning:** `--add_length_bucket_tokens` adds learnable `<LEN_xxxx>` markers (bucketed every `length_bucket_size` residues) so you can steer generation by prepending those tokens later.
- **Optimization:** Training relies on Hugging Face `Trainer` with gradient accumulation, cosine LR schedule, weight decay, mixed precision (bf16 when supported, else fp16), and gradient checkpointing to stay within GPU memory budgets. `--auto_tune_batch` probes the device with synthetic sequences to pick the largest safe per-device batch size.
- **Bookkeeping:** Every run writes `config.json`, `summary.json`, per-epoch `loss_history.json`, and a `plots/loss_curves.png`. All checkpoints land under `checkpoints/` with `save_total_limit=3` to keep storage bounded, plus a guaranteed `checkpoints/final` after `trainer.save_model` runs.
- **Early stopping & best model:** Evaluation happens at least once per epoch. If validation loss fails to improve by `early_stopping_min_delta` for `early_stopping_patience` epochs, training halts and `load_best_model_at_end=True` restores the best checkpoint before the final save. This checkpoint is later auto-discovered by the evaluator via `metrics/summary.json`.

## Evaluation & Generation (`evaluate_generation.py`)

This script can ingest either a full run directory (automatically picks the best or `checkpoints/final`) or an explicit `--model_path`.

```bash
python evaluate_generation.py \
	--run_dir outputs/job_12345678 \
	--baseline_model_path /path/to/protGPT2_model \
	--ref_fasta data/your_dataset.fasta \
	--output_dir outputs/job_12345678/analysis \
	--num_samples 3000 --max_new_tokens 350 \
	--temperature 1.0 --top_p 0.95 --top_k 950 \
	--repetition_penalty 1.2 --match_length_dist --cap_tokens_by_target
```

Highlights:

- Computes perplexity on the reference FASTA plus per-sequence perplexity summaries.
- Generates new sequences with configurable sampling parameters and optional reference length matching.
- Reports amino-acid composition metrics (L1 distance, JS divergence, cosine similarity to a 20-AA target distribution) and a custom `composition_score`.
- Produces plots (length histograms, composition bar charts, cosine/score boxplots) in `<output_dir>/plots` and dumps metrics to JSON.
- When `--baseline_model_path` is given, the script generates side-by-side statistics and FASTA files (`generated.fasta` vs `generated_baseline.fasta`).

Useful flags:

- `--match_length_dist` samples generation lengths from the reference distribution; combine with `--cap_tokens_by_target` (preferred) or `--trim_to_target` (disabled inside the script for reproducibility).
- `--hist_density` normalizes histograms; `--sample_ref` downsamples large reference FASTAs for fair comparisons.
- `--comp_beta`, `--comp_epsilon`, `--comp_gamma` tune how strict the composition score is relative to the target amino-acid profile.

## SLURM Workflow (`run_finetune.sh`)

`run_finetune.sh` captures the recommended end-to-end job for MareNostrum/NVIDIA clusters:

1. Loads the `ProtRLenv` conda environment and pins GPU 0.
2. Exports sane defaults (`WANDB_DISABLED`, `TRANSFORMERS_NO_ADVISORY_WARNINGS`, NCCL diagnostics).
3. Defines overridable environment variables:
	 - `FASTA` – training FASTA (required; no default).
	 - `OUTDIR` – base output directory.
	 - `MODEL` – path to the cached ProtGPT2 weights.
	 - `RUN_ID` – defaults to `job_<SLURM_JOB_ID>`.
4. Runs training unless `outputs/<run_id>/checkpoints/final` already exists (handy for reruns).
5. Launches `evaluate_generation.py` to populate `outputs/<run_id>/analysis` with metrics, plots, and generated sequences.

Submit with:

```bash
sbatch run_finetune.sh
```

Override defaults inline, e.g.:

```bash
FASTA=/path/to/new.fasta OUTDIR=/scratch/outputs MODEL=/models/protGPT2 sbatch run_finetune.sh
```

## Other model families (ProGen2, ProtGPT3)

`train_progen2.py` and `train_protgpt3.py` follow the same interface and output layout
as `train_protgpt2.py` (`outputs/<run_id>/{checkpoints,metrics,plots}`, a guaranteed
`checkpoints/final`), with these differences:

| | ProGen2 (`train_progen2.py`) | ProtGPT3-10B (`train_protgpt3.py`) |
|---|---|---|
| Training format | `<bos>1SEQUENCE<eos>`; the `1` is the N→C direction token, which base ProGen2 needs to generate | `<BOS>1SEQUENCE<EOS>`, same direction token |
| Fine-tuning | full by default; LoRA with `--use_lora` | LoRA only (full fine-tuning of 10B does not fit one H100) |
| Precision | bf16 when supported (but see the known issue below) | bf16 weights from load time |
| Early stopping | `ManualEarlyStopping` callback, since PEFT breaks the Trainer's best-metric tracking | Trainer `EarlyStoppingCallback` |
| Final model | LoRA adapters merged into the base model before saving | LoRA adapters always merged before saving |

Both load the model with `trust_remote_code=True`, need `peft` for LoRA, and require
`--model_name` pointing at a local copy of the base weights (offline mode is the default).

```bash
python train_progen2.py --fasta_path data/train.fasta --output_dir outputs \
    --model_name /path/to/progen2_hf --use_lora --epochs 40 --lr 2e-4 \
    --batch_size 2 --grad_accum 16 --early_stopping_patience 7 --early_stopping_min_delta 0.001

python train_protgpt3.py --fasta_path data/train.fasta --output_dir outputs \
    --model_name /path/to/protgpt3-10B --epochs 3 --lr 2e-4 --batch_size 2 --grad_accum 16
```

To merge an intermediate checkpoint instead of the last one, for example the epoch with
the lowest eval loss:

```bash
python merge_lora.py --base_model /path/to/progen2_hf \
    --adapter outputs/<run_id>/checkpoints/checkpoint-<step> \
    --output  outputs/<run_id>/checkpoints/final_best
```

### Known issue: `train_progen2.py` on transformers ≥ 4.46

The script passes `evaluation_strategy=` to `TrainingArguments`, which transformers
4.46 and later reject. The resulting `TypeError` is caught and a minimal fallback is
used instead: **fp32, linear learning-rate decay with no warmup, a checkpoint every
logging interval with no limit, and no restore of the best checkpoint**. Per-epoch
evaluation and early stopping still work, so `checkpoints/final` is the **last** epoch,
up to `--early_stopping_patience` epochs past the best one.

Our ProGen2 fine-tune was trained this way (transformers 4.57.1), so the script is
published unchanged to keep that run reproducible. If you are not reproducing it,
merge the best checkpoint with `merge_lora.py` as shown above, or change
`evaluation_strategy` to `eval_strategy` to get the intended configuration.

Both scripts only write `checkpoints/final` from the main process, so they are safe
under multi-GPU DDP launches. Our runs used a single GPU.

## Tips & Troubleshooting

- **Offline caching:** make sure both tokenizer and model reside locally; otherwise `transformers` will raise an error when `HF_HUB_OFFLINE=1`.
- **GPU memory:** reduce `--block_size`, disable `--auto_tune_batch`, or lower `--batch_size`/`--grad_accum` if you see OOMs.
- **Sequence hygiene:** the training script already strips whitespace and requires sequences ≥20 aa. Use `--min_len/--max_len` for additional constraints.
- **Reproducing generations:** seed control currently follows NumPy's RNG inside the evaluator; for deterministic runs set `PYTHONHASHSEED` and `TRANSFORMERS_SEED` if needed.
- **Monitoring:** SLURM logs live under `logs/<job_id>.out|err` as configured in the batch script.

Happy finetuning!

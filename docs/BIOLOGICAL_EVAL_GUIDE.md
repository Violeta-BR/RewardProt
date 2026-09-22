# Biological evaluation

`analysis/biological_eval.py` characterises a finished Stage-2 run: it samples sequences
across a run's checkpoints, then scores disorder, structure confidence, digestibility
(protease cleavage simulation) and pairwise diversity, and writes CSV/JSON summaries plus
plots. It complements `stage3_selection/analyze_sequences.py` (composition and cleavage on a
selected pool) by looking across the training trajectory rather than at one final pool.

## What each metric needs

| metric | tool | required | if unavailable |
|---|---|---|---|
| Disorder (long-disorder fraction) | IUPred3, via `analysis/iupred3.py` | `IUPRED3_DIR` env var (see [DEPENDENCIES.md](DEPENDENCIES.md)) | disorder columns are filled with `NaN`, run continues |
| Structure confidence (pLDDT, pTM, PAE) | ESMFold (`facebook/esmfold_v1`, via `transformers`) | GPU + ~2.5 GB model download on first use | pass `--structure_backend none`; structure columns are `NaN` |
| Diversity (nearest-neighbour identity, clustering) | MMseqs2 | `mmseqs` on `PATH` | **hard requirement** — the script raises if it isn't found |
| Digestibility (cleavage simulation) | pure Python | none | always runs |

`analysis/iupred3.py` is a thin wrapper that calls IUPred3's own CLI under `IUPRED3_DIR`; it
contains none of IUPred3's code (see [DEPENDENCIES.md](DEPENDENCIES.md) — redistribution
isn't permitted, so nothing is bundled here).

## Running it

The script expects a finished Stage-2 run directory at `experiments/<run_id>/` (the layout
`stage2_rl/run_rl.sh` produces: `fasta/`, `metrics/`), and is invoked from the directory that
contains `experiments/`.

```bash
python analysis/biological_eval.py \
  --repo_dir ../stage2_rl \
  --run_id job_12345678 \
  --target_freq_path examples/target_frequencies.example.json \
  --max_iterations 100 \
  --structure_backend none            # fast: skip ESMFold
```

With structure confidence, on a GPU node:

```bash
python analysis/biological_eval.py \
  --repo_dir ../stage2_rl --run_id job_12345678 \
  --target_freq_path your_target.json --max_iterations 100 \
  --structure_backend esmfold
```

`--repo_dir` must point at `stage2_rl/` — it's only used to locate `seq_gen.py` and
`log_metrics.py` for the optional base-model comparison arm (`--base_model_dir`); it's
required even when you don't pass `--base_model_dir`.

Include the un-fine-tuned base model as a comparison arm with `--base_model_dir`.

Useful flags:

- `--checkpoint_fractions` (default `0,0.5,0.75,1.0`) — which points along training to sample.
- `--sample_size` (default 200) — sequences per checkpoint; lower it if you're memory- or time-constrained.
- `--proteases` (default `trypsin,chymotrypsin,pepsin`) and `--long_fragment_len` control the digestibility simulation.
- `--identity_backend` is forced to `mmseqs` regardless of what's passed — the `simple` backend exists in `identity_utils.py` but isn't wired up for this script's diversity summary.

## Output

Written to `experiments/<run_id>/biological_eval/`:

```
sequence_level_metrics.{csv,json}   per-sequence: disorder, structure, digestibility, checkpoint
checkpoint_summary.{csv,json}       aggregated per checkpoint
eval_config_snapshot.json           the args this run used
plots/                              disorder/pLDDT/digestibility vs. checkpoint and vs. perplexity
```

## What this does and doesn't tell you

Disorder and structure-confidence predictors were trained on natural proteins and report low
confidence on designed sequences by construction — a low pLDDT or high disorder score here is
often the intended outcome of the composition/digestibility objective, not a failure. Treat
these as descriptive context alongside the digestibility and diversity numbers, not as a pass/fail
gate; `stage3_selection/sequence_liability_gate.py` is where gating actually happens, and it
deliberately excludes these two learned predictors for the same reason.

# Biological Evaluation Tools Status

## Current Status

### ESMFold (Structure Confidence)
- **Status**: Available in ProtRLenv (PyTorch + transformers)
- **Function**: Predicts mean pLDDT, pTM, and PAE for structure confidence
- **Note**: First run downloads the model (~2.5 GB); subsequent runs reuse cache
- **Current Setting**: Defaults to `--structure_backend none` for safety (can hang on first download). Enable with `--structure_backend esmfold` if you have GPU memory.

### IUPred3 (Disorder Prediction)
- **Status**: Available via local wrapper at `src/iupred3.py` (uses copied IUPred3 source tree)
- **Function**: Predict intrinsically disordered regions (long-disorder mode)
- **Current Setting**: Enabled through `--iupred3_cmd analysis/iupred3.py`.

### Digestibility & Diversity
- **Status**: Fully functional (pure Python)
- **Function**: Protease cleavage simulation + MMseqs clustering
- **Dependencies**: Already in ProtRLenv

---

## Quick Start: Run on Existing Experiment

Use the single launcher script:
`<experiment_root>/run_biological_eval.sh`

### Basic (no structure/disorder, fast):
```bash
sbatch <experiment_root>/run_biological_eval.sh \
  --experiment_dir <experiment_root>/experiments/job_<id> \
  --structure_backend none
```

Output: `experiments/job_<id>/biological_eval/`

### With ESMFold structure (requires GPU time):
```bash
sbatch <experiment_root>/run_biological_eval.sh \
  --experiment_dir <experiment_root>/experiments/job_<id> \
  --structure_backend esmfold
```

### With all tools:
```bash
sbatch <experiment_root>/run_biological_eval.sh \
  --experiment_dir <experiment_root>/experiments/job_<id> \
  --structure_backend esmfold \
  --iupred3_cmd analysis/iupred3.py
```

### Include base ProtGPT2 for comparison:
```bash
sbatch <experiment_root>/run_biological_eval.sh \
  --experiment_dir <experiment_root>/experiments/job_<id> \
  --base_model_dir <base_model_dir>
```

---

## Output Folder Structure

After running, you'll find:
```
experiments/job_<id>/biological_eval/
├── checkpoint_summary.csv          # Aggregated metrics per checkpoint
├── checkpoint_summary.json
├── sequence_level_metrics.csv      # Per-sequence details
├── sequence_level_metrics.json
├── eval_config_snapshot.json       # Config used for this run
└── plots/
    ├── plddt_by_checkpoint.png     (if structure enabled)
    ├── disorder_by_checkpoint.png  (if IUPred3 enabled)
  ├── disorder_vs_perplexity.png  (if IUPred3 enabled)
    ├── cleavage_density_by_checkpoint.png
    ├── fragment_length_distribution_by_checkpoint.png
    ├── perplexity_vs_plddt.png     (if structure enabled)
    └── perplexity_vs_digestibility.png
```

---

## Troubleshooting

### ESMFold hang/timeout
- ESMFold first-run downloads ~2.5 GB model. Run on compute node (sbatch) with GPU:
  ```bash
  sbatch <experiment_root>/run_biological_eval.sh \
    --experiment_dir <path> --structure_backend esmfold
  ```

### IUPred3 not found
- Verify wrapper exists and is executable: `analysis/iupred3.py`
- Verify command: `analysis/iupred3.py --help`
- Adjust `--iupred3_cmd` if needed

### Out of memory
- Reduce `--sample_size` (default 250 sequences per checkpoint)
- Disable structure (`--structure_backend none`)
- Run one checkpoint at a time by editing `--checkpoint_fractions`

---

## Recommendations

1. **For quick preview**: Use defaults (digestibility + diversity only), takes ~minutes
2. **For full analysis**: Run with ESMFold on a GPU node, ~30-60 min depending on sample size
3. **For production**: Pin tools and sample sizes in the SLURM pipeline config (already done in v3.sh)


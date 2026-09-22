#!/bin/bash
# ---------------------------------------------------------------------------
# RewardProt Stage 1: domain-adaptive fine-tuning of the base model on natural
# proteins already close to the target composition.
#
#   FASTA=training_set.fasta OUTDIR=./stage1_out bash stage1_finetune/run_finetune.sh
#
# On a SLURM cluster, submit it with your own resource header, e.g.
#   sbatch --gres=gpu:1 --cpus-per-task=20 --time=3:00:00 stage1_finetune/run_finetune.sh
# and activate your environment before it runs.
# ---------------------------------------------------------------------------

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

export WANDB_DISABLED=true
export PYTHONUNBUFFERED=1

set -euo pipefail

# --- Configuration ---
FASTA=${FASTA:?set FASTA to your composition-filtered training FASTA}
OUTDIR=${OUTDIR:-./outputs}
MODEL=${MODEL:-nferruz/ProtGPT2}
RUN_ID=${RUN_ID:-run_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}

# Training Hyperparameters
BLOCK=512
BATCH=2
ACC=16
EPOCHS=40
LR=5e-5
WARMUP=0.03
WD=0.01
EARLY_PATIENCE=3
EARLY_DELTA=0.01

# --- Script Start ---
START_ISO=$(date -Iseconds)
echo "[START] $START_ISO on $(hostname) (run_id=$RUN_ID)"
echo "GPU info:"; nvidia-smi -L || true; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# --- Training Step ---
CHECKPOINT_FINAL="$OUTDIR/$RUN_ID/checkpoints/final"
if [ ! -d "$CHECKPOINT_FINAL" ]; then
  echo "[TRAIN] No final checkpoint found at $CHECKPOINT_FINAL -> starting training"
  python "$(dirname "${BASH_SOURCE[0]}")/train_protgpt2.py" \
    --fasta_path "$FASTA" \
    --output_dir "$OUTDIR" \
    --model_name "$MODEL" \
    --block_size $BLOCK \
    --batch_size $BATCH \
    --grad_accum $ACC \
    --epochs $EPOCHS \
    --lr $LR \
    --warmup_ratio $WARMUP \
    --weight_decay $WD \
    --run_id "$RUN_ID" \
    --auto_tune_batch \
    --baseline_model_name "$MODEL" \
    --early_stopping_patience $EARLY_PATIENCE \
    --early_stopping_min_delta $EARLY_DELTA
else
    echo "[TRAIN] Final checkpoint exists, skipping training."
fi

# --- Analysis Step ---
ANALYSIS_DIR="$OUTDIR/$RUN_ID/analysis"
mkdir -p "$ANALYSIS_DIR"
echo "[ANALYSIS] Evaluating run_id=$RUN_ID (dir=$OUTDIR/$RUN_ID)"

python -u "$(dirname "${BASH_SOURCE[0]}")/evaluate_generation.py" \
  --run_dir "$OUTDIR/$RUN_ID" \
  --baseline_model_path "$MODEL" \
  --ref_fasta "$FASTA" \
  --output_dir "$ANALYSIS_DIR" \
  --num_samples 3000 \
  --max_new_tokens 350 \
  --temperature 1.0 \
  --top_p 0.95 \
  --top_k 950 \
  --repetition_penalty 1.2 \
  --match_length_dist \
  --cap_tokens_by_target \
  --block_size $BLOCK \
  --batch_size 8 \
  --comp_beta 0.5 \
  --comp_epsilon 0.05 \
  --comp_gamma 2.0 \
  --hist_density \
  --verbose 

# --- Script End ---
END_ISO=$(date -Iseconds)
ELAPSED=$(( $(date +%s) - $(date -d "$START_ISO" +%s) ))
echo "[DONE] Finished at $END_ISO | Elapsed: ${ELAPSED}s"

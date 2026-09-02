#!/bin/bash
# ---------------------------------------------------------------------------
# RewardProt Stage 2: reward-weighted RL against a frozen reference policy.
#
# Each iteration: generate a batch -> score it -> take one weighted update
# toward the better sequences -> log. The Stage-1 model stays frozen as the
# reference policy throughout.
#
# Resumable: every stage skips itself if its output already exists, so
# re-running with the same run_id continues where an interrupted run stopped.
#
#   MODEL_DIR=... TARGET_FREQ=... bash stage2_rl/run_rl.sh
# ---------------------------------------------------------------------------
set -uo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- required inputs -------------------------------------------------------
model_dir="${MODEL_DIR:?set MODEL_DIR to the Stage-1 checkpoint (the reference policy)}"
target_freq_path="${TARGET_FREQ:?set TARGET_FREQ to your composition target JSON}"

experiment_root="${EXPERIMENT_ROOT:-./experiments}"
run_id="${RUN_ID:-run_$(date +%Y%m%d_%H%M%S)}"
label="${LABEL:-rewardprot}"
NUM_GPUS="${NUM_GPUS:-1}"

# --- optimisation ----------------------------------------------------------
max_iterations=100
seed=1996
beta=0.5                    # inverse temperature on the reference-relative log-ratio
learning_rate=1e-5
batch_size=8
num_epochs=12
kl_coef=0.45                # KL to the reference policy; the main anti-collapse term
reward_temperature=0.35     # sharpness of the reward -> weight mapping
reward_norm_eps=1e-5
reward_clip_value=2.0

# --- generation ------------------------------------------------------------
num_rounds=100
max_new_tokens=125
top_p=0.9
temperature=1.0
repetition_penalty=1.5
target_valid_sequences=20

# --- composition term ------------------------------------------------------
# alpha sharpens the smooth maximum (worst-residue emphasis); beta sets how fast
# the reward decays with error; zero_alpha penalises residues with a zero target.
comp_alpha=160.0
comp_beta=20.0
comp_clip=2.0
comp_w_rms=1.0
comp_w_softmax=0.9
comp_zero_alpha=3.0
comp_epsilon=1e-12

# --- reward weights, ramped over training ----------------------------------
# Start with more weight on length so sequences reach a usable size, then shift
# weight onto composition once the length distribution has settled.
reward_comp_weight=0.93;          reward_comp_weight_target=0.97
reward_length_weight=0.20;        reward_length_weight_target=0.15
reward_solubility_weight=0.0;     reward_solubility_weight_target=0.0
reward_digestibility_weight=0.45; reward_digestibility_weight_target=0.45
reward_weight_ramp_start=$(( max_iterations * 20 / 100 ))
reward_weight_ramp_end=$((   max_iterations * 60 / 100 ))

# --- cleavage geometry -----------------------------------------------------
digestibility_evenness_share=0.50   # evenness vs. longest-gap split within Dig
digestibility_max_gap_filter=15     # hard drop above this longest uncleavable gap

# --- length preference (a reward shape, not a hard constraint) -------------
length_min=120; length_peak_start=200; length_peak_end=280; length_max=330
length_filter_enabled=true; length_filter_min=80; length_filter_max=360

# --- redundancy control ----------------------------------------------------
identity_threshold=0.70
identity_backend=mmseqs
mmseqs_min_seq_id=0.6
mmseqs_min_coverage=0.8
mmseqs_threads=8

# --- feasibility bands used to pick the per-iteration best sequences --------
# Two-sided, and looser where the nutritional requirement is looser.
best_essential_tol=0.30
best_nonessential_tol=0.60
best_interchangeable_tol=0.50
best_zero_target_tol=0.002
best_solubility_min=0.0

mkdir -p "${experiment_root}/${run_id}"/{checkpoints,metrics,fasta}
echo "RewardProt Stage 2 | run_id=${run_id} | reference policy=${model_dir}"

# Shard generation across visible GPUs, then concatenate the shards.
parallel_generate() {
  local final_fasta="$1"; shift
  local args=("$@")
  if (( NUM_GPUS <= 1 )); then
    python "${repo_dir}/stage2_rl/seq_gen.py" "${args[@]}" --suffix ""
    return
  fi
  local per_gpu=$(( (num_rounds + NUM_GPUS - 1) / NUM_GPUS )) pids=() sfx=()
  for g in $(seq 0 $((NUM_GPUS - 1))); do
    local offset=$(( g * per_gpu ))
    (( num_rounds - offset <= 0 )) && break
    local n=$(( num_rounds - offset < per_gpu ? num_rounds - offset : per_gpu ))
    sfx+=("_gpu${g}")
    CUDA_VISIBLE_DEVICES=$g python "${repo_dir}/stage2_rl/seq_gen.py" "${args[@]}" \
      --suffix "_gpu${g}" --gpu_id 0 --round_offset "$offset" --max_rounds "$n" &
    pids+=($!)
  done
  local failed=0
  for p in "${pids[@]}"; do wait "$p" || { echo "[ERROR] generation pid $p failed" >&2; failed=1; }; done
  (( failed )) && return 1
  : > "$final_fasta"
  for s in "${sfx[@]}"; do
    local shard="${final_fasta%.fasta}${s}.fasta"
    [[ -s "$shard" ]] && cat "$shard" >> "$final_fasta" && rm -f "$shard"
  done
}

for (( i=1; i<=max_iterations; i++ )); do
  echo "--- iteration ${i}/${max_iterations} ---"

  # Ramp the reward weights linearly between ramp_start and ramp_end.
  if   (( i <= reward_weight_ramp_start )); then f=0
  elif (( i >= reward_weight_ramp_end   )); then f=100
  else f=$(( 100 * (i - reward_weight_ramp_start) / (reward_weight_ramp_end - reward_weight_ramp_start) )); fi
  ramp() { python3 -c "print($1 + ($2 - $1) * $f / 100)"; }
  comp_w=$(ramp  "$reward_comp_weight"       "$reward_comp_weight_target")
  len_w=$(ramp   "$reward_length_weight"     "$reward_length_weight_target")
  sol_w=$(ramp   "$reward_solubility_weight" "$reward_solubility_weight_target")

  fasta="${experiment_root}/${run_id}/fasta/seq_gen_${label}_iteration${i}.fasta"

  if [[ -s "$fasta" ]]; then
    echo "[resume] generation already done for iteration ${i}"
  else
    parallel_generate "$fasta" \
      --iteration_num "$i" --label "$label" --model_dir "$model_dir" \
      --run_id "$run_id" --experiment_root "$experiment_root" \
      --target_freq_path "$target_freq_path" \
      --num_rounds "$num_rounds" --max_new_tokens "$max_new_tokens" \
      --top_p "$top_p" --temperature "$temperature" \
      --repetition_penalty "$repetition_penalty" \
      --target_valid_sequences "$target_valid_sequences" \
      --seed $(( seed + i )) || exit 1
  fi

  # Score the batch and record per-iteration metrics. CPU only; runs alongside
  # nothing else, so it never competes with the trainer for the GPU.
  CUDA_VISIBLE_DEVICES="" python "${repo_dir}/stage2_rl/log_metrics.py" \
    --fasta_file "$fasta" --iteration "$i" --run_id "$run_id" \
    --experiment_root "$experiment_root" --model_dir "$model_dir" \
    --target_freq_path "$target_freq_path" --perplexity_source reference \
    --comp_beta "$comp_beta" --reward_beta "$comp_beta" \
    --comp_epsilon "$comp_epsilon" --comp_clip "$comp_clip" \
    --comp_alpha "$comp_alpha" --comp_w_rms "$comp_w_rms" \
    --comp_w_softmax "$comp_w_softmax" --comp_zero_alpha "$comp_zero_alpha" \
    --reward_comp_weight "$comp_w" --reward_solubility_weight "$sol_w" \
    --reward_length_weight "$len_w" \
    --best_solubility_min "$best_solubility_min" \
    --best_essential_tol "$best_essential_tol" \
    --best_nonessential_tol "$best_nonessential_tol" \
    --best_interchangeable_tol "$best_interchangeable_tol" \
    --best_zero_target_tol "$best_zero_target_tol" \
    --identity_backend "$identity_backend" \
    --mmseqs_min_seq_id "$mmseqs_min_seq_id" \
    --mmseqs_min_coverage "$mmseqs_min_coverage" \
    --mmseqs_threads "$mmseqs_threads"

  length_args=()
  if [[ "$length_filter_enabled" == true ]]; then
    length_args=(--length_filter_min "$length_filter_min" --length_filter_max "$length_filter_max")
  else
    length_args=(--disable_length_filter)
  fi

  python "${repo_dir}/stage2_rl/train.py" \
    --iteration_num "$i" --label "$label" --model_dir "$model_dir" \
    --run_id "$run_id" --experiment_root "$experiment_root" --seed "$seed" \
    --target_freq_path "$target_freq_path" \
    --beta "$beta" --learning_rate "$learning_rate" \
    --batch_size "$batch_size" --num_epochs "$num_epochs" \
    --kl_coef "$kl_coef" \
    --reward_temperature "$reward_temperature" \
    --reward_norm_eps "$reward_norm_eps" --reward_clip_value "$reward_clip_value" \
    --comp_beta "$comp_beta" --comp_epsilon "$comp_epsilon" \
    --comp_clip "$comp_clip" --comp_alpha "$comp_alpha" \
    --comp_w_rms "$comp_w_rms" --comp_w_softmax "$comp_w_softmax" \
    --comp_zero_alpha "$comp_zero_alpha" \
    --reward_comp_weight "$comp_w" --reward_solubility_weight "$sol_w" \
    --reward_length_weight "$len_w" \
    --reward_digestibility_weight "$reward_digestibility_weight" \
    --digestibility_evenness_share "$digestibility_evenness_share" \
    --digestibility_max_gap_filter "$digestibility_max_gap_filter" \
    --length_min "$length_min" --length_peak_start "$length_peak_start" \
    --length_peak_end "$length_peak_end" --length_max "$length_max" \
    --identity_threshold "$identity_threshold" \
    --identity_backend "$identity_backend" \
    --mmseqs_min_seq_id "$mmseqs_min_seq_id" \
    --mmseqs_min_coverage "$mmseqs_min_coverage" \
    --mmseqs_threads "$mmseqs_threads" \
    "${length_args[@]}" || exit 1

  # The trainer writes .stop when the reward has stopped improving.
  if [[ -f "${experiment_root}/${run_id}/.stop" ]]; then
    echo "Early stopping at iteration ${i}."
    break
  fi

  # The updated policy becomes the generator for the next round. The reference
  # policy passed to train.py stays the original Stage-1 model.
  model_dir="${experiment_root}/${run_id}/checkpoints/iteration_${i}"
done

python "${repo_dir}/stage2_rl/plot_metrics.py" \
  --run_id "$run_id" --experiment_root "$experiment_root" \
  --target_freq_path "$target_freq_path" || true

echo "Done. Results in ${experiment_root}/${run_id}"

#!/bin/bash
#SBATCH --job-name=rewardprot
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --array=0-14
# Add your own --account and --qos for your cluster.

# ============================================================
# A production Stage-2 driver.
#
# stage2_rl/run_rl.sh is the readable core of the loop. This is what a real
# campaign looked like: the same four calls (generate, score, train, log) with
# scheduling, sweeping and resume handling around them. It is included as a
# worked example, not as the recommended starting point.
#
# What it adds over the reference driver:
#
#   Arm x seed sweep      A SLURM array over reward configurations crossed with
#                         seeds, so one submission runs the whole grid. Arm
#                         parameters are indexed by SLURM_ARRAY_TASK_ID.
#
#   Reward-weight ramp    Composition, length and digestibility weights move
#                         linearly between a start and target value across a
#                         window of the run.
#
#   Dynamic decoding      Temperature and top_p cool on a schedule, deliberately
#                         late, so diversity survives the early filter relaxation.
#
#   Identity relaxation   The redundancy threshold tightens as the run proceeds.
#
#   Diversity pulses      Every N iterations an extra generation round runs at
#                         higher temperature to reintroduce variety.
#
#   Collapse guard        The run stops early if the surviving sequence count
#                         stays below a floor for several consecutive iterations.
#
#   Stage metrics         Per-stage wall time and sequence counts are appended to
#                         a JSON record for each iteration.
#
# A note on reward dose. Weights are normalised in reward_utils.final_reward
# (total = comp + sol + len + dig), so a configured digestibility weight of 0.20
# is not 20% of the objective — and since digestibility_score is itself split
# between max_gap and evenness, the evenness signal ends up smaller still. If a
# term appears to have no effect, check its effective share before concluding the
# mechanism does not work.
#
# Submit with: sbatch examples/production_driver.sh
# ============================================================

module purge
if ! module load mmseqs2/17-b804f 2>/dev/null; then
  echo "Warning: MMseqs2 module not available; will fall back to simple identity matching" >&2
  identity_backend="simple"
fi
# Activate your environment here, e.g.
#   eval "$(conda shell.bash hook)" && conda activate rewardprot

export CUDA_VISIBLE_DEVICES=0
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
export DS_DISABLE_TRTON=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

set -euo pipefail

# Default the array indices so the script also runs standalone (arm 0, seed 0)
# rather than dying on an unbound variable outside sbatch.
SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
SLURM_ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-local}"
SLURM_JOB_ID="${SLURM_JOB_ID:-$$}"

# ---- Seeds (fixed across sweeps, so arms are directly comparable) ----
SEED_VALUES=(5555551 6666661 7777771 8888881 9876541 1234561 2345671 3456781 4567891 5678901 6789011 7890121 8901231 9012341 1020301 2030401 3040501 4050601 5060701 6070801)
# This campaign sweeps the LENGTH BAND across arms while holding a reward
# configuration that had already been tuned. Three lessons are baked into the
# constants below, and they are the reason the script looks the way it does.
#
# 1. Anti-collapse settings are mandatory, not optional.
#    temperature 1.0, kl_coef 0.45 and beta_min 0.50 together prevent the mode
#    collapse that otherwise caps any run pushing hard on a secondary objective.
#    Lower the temperature or the KL and the policy converges on a handful of
#    sequences that score well and nothing else.
#
# 2. Split the digestibility reward deliberately.
#    digestibility_score is a weighted mix of evenness (cv of fragment lengths)
#    and longest-gap. Sending all of it to evenness leaves the longest gap at
#    roughly its random-placement value: the two correlate, but not strongly
#    enough for one to drag the other. Give max_gap real weight (ev_share ~0.5)
#    if you want it to move.
#
# 3. The length band is the cheapest real diversity lever.
#    Sequences optimised at a single length tend to be self-similar, which caps
#    how large a diverse pool can be selected afterwards. Sweeping the length
#    band across arms broadens the candidate pool more cheaply than any change
#    to the reward. This script also tightens the in-iteration identity filter
#    and raises diversity-pulse re-injection for the same reason.
#
#   arm   length band (reward peak / len_max / max_new_tokens)
#   d1    100-160 / 200 / 90     (short)
#   d2    200-280 / 330 / 125    (medium)
#   d3    300-360 / 430 / 165    (longer)
#
ARM_NAMES=(d1 d2 d3)
ARM_PEAK_START=(100 200 300)
ARM_PEAK_END=(160 280 360)
ARM_LEN_MAX=(200 330 430)
ARM_LEN_MIN=(80 120 200)
ARM_FILTER_MAX=(220 360 460)
ARM_TOKENS=(90 125 165)

arm_idx=$(( SLURM_ARRAY_TASK_ID / 5 ))
seed_idx=$(( SLURM_ARRAY_TASK_ID % 5 ))
arm="${ARM_NAMES[$arm_idx]}"
seed="${SEED_VALUES[$seed_idx]}"
arm_peak_start="${ARM_PEAK_START[$arm_idx]}"
arm_peak_end="${ARM_PEAK_END[$arm_idx]}"
arm_len_max="${ARM_LEN_MAX[$arm_idx]}"
arm_len_min="${ARM_LEN_MIN[$arm_idx]}"
arm_filter_max="${ARM_FILTER_MAX[$arm_idx]}"
arm_tokens="${ARM_TOKENS[$arm_idx]}"
arm_dig_w="0.45"       # g3 digestibility dose (proven)
arm_ev_share="0.50"    # g3 balanced evenness / max_gap split (proven)
arm_temp="1.0"
arm_kl="0.45"
arm_betamin="0.50"

echo "=== arm=${arm} dig_w=${arm_dig_w} ev_share=${arm_ev_share} peak=${arm_peak_start}-${arm_peak_end}aa seed=${seed} (task ${SLURM_ARRAY_TASK_ID}) ==="

# ---- Fixed configuration ----
label=""
model_directory="${MODEL_DIR:?set MODEL_DIR to the Stage-1 checkpoint}"
repo_dir="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
target_freq_path="${TARGET_FREQ:?set TARGET_FREQ to your composition target JSON}"
experiment_root="${EXPERIMENT_ROOT:-experiments/rewardprot}"

EVAL_COMP_BETA=20.0
EVAL_COMP_ALPHA=60

# ---- Core optimisation parameters ----
max_iterations=100
beta=0.5
beta_schedule="cosine"
learning_rate=1e-5
batch_size=8
num_epochs=12
early_stopping_patience=3
split_percent=0.2
adam_beta1=0.9
adam_beta2=0.98
optimizer_epsilon=1e-8
weight_decay=1e-4
kl_coef="$arm_kl"
kl_coef_base=0.05
kl_clip_value=2.0
gradient_accumulation_steps=6
min_delta=1e-4
gradient_clip_norm=0.5
reward_temperature=0.35
reward_norm_eps=1e-5
reward_clip_value=2.0
beta_min="$arm_betamin"
beta_warmup_epochs=4
kl_warmup_epochs=2

num_rounds=100
max_new_tokens="$arm_tokens"
top_p=0.9
repetition_penalty=1.5
target_valid_sequences=20
temperature="$arm_temp"

comp_beta=20.0
comp_epsilon=1e-12
comp_clip=2.0
comp_alpha=160.0
comp_w_rms=1.0
comp_w_softmax=0.9
comp_zero_alpha=3.0

# ---- Digestibility: dose and evenness/max_gap split ----
reward_comp_weight=0.93
reward_solubility_weight=0.0
reward_length_weight=0.20
reward_digestibility_weight="$arm_dig_w"

reward_comp_weight_target=0.97
reward_solubility_weight_target=0.0
reward_length_weight_target=0.15
reward_digestibility_weight_target="$arm_dig_w"
digestibility_max_gap_filter=15

# Split of digestibility_score toward evenness (0.5 = stock even split)
digestibility_evenness_share="$arm_ev_share"

# Length reward trapezoid retuned for the 350-400 aa target. Defaults in
# reward_utils are 70/110/250/400, which scored this range 0.33 -> 0.0.
length_min="$arm_len_min"
length_peak_start="$arm_peak_start"
length_peak_end="$arm_peak_end"
length_max="$arm_len_max"

reward_weight_ramp_start_pct=20
reward_weight_ramp_end_pct=60

best_solubility_min=0.0
best_essential_tol=0.30
best_nonessential_tol=0.60
best_interchangeable_tol=0.50
best_zero_target_tol=0.002

length_filter_enabled=true
# An earlier configuration set 320/420, which became the binding constraint:
# generation drifted to
# 400-420 aa, the filter culled nearly everything, seq_count collapsed and runs
# died with "Filtered dataset is empty". The filter is now wide enough to never
# bind; the length REWARD does the shaping instead.
length_filter_min=80
length_filter_max="$arm_filter_max"

identity_threshold=0.70
identity_backend="${identity_backend:-mmseqs}"
mmseqs_min_seq_id=0.6
mmseqs_min_coverage=0.5
mmseqs_threads=${SLURM_CPUS_PER_TASK:-20}

filter_init_quantile_base=0.45
filter_init_quantile_relax_start_pct=20
filter_init_quantile_relax_end_pct=65
filter_init_quantile_target=0.35
filter_init_quantile_increment=0.005
filter_init_quantile_cap=0.45
filter_keep_min_frac=0.40
filter_min_keep_n=220

boost_iters_pct=5
temp_mid_cool_start_pct=60
temp_cold_start_pct=85
kl_schedule_end_pct=55
diversity_rescue_start_pct=80
identity_strict_start_pct=65
identity_very_strict_start_pct=85

identity_threshold_late=0.72
identity_threshold_very_late=0.72
pulse_period_base=2
pulse_period_late=1
pulse_include_frac_late=0.35
reinject_frac_late=0.65
temperature_mid=0.80
temperature_late=0.88
top_p_mid=0.90
top_p_late=0.93

# ---- Derived milestones ----
reward_weight_ramp_start=$(( max_iterations * reward_weight_ramp_start_pct / 100 ))
reward_weight_ramp_end=$(( max_iterations * reward_weight_ramp_end_pct / 100 ))
if (( reward_weight_ramp_end <= reward_weight_ramp_start )); then
  reward_weight_ramp_end=$((reward_weight_ramp_start + 1))
fi

filter_init_quantile_relax_start=$(( max_iterations * filter_init_quantile_relax_start_pct / 100 ))
filter_init_quantile_relax_end=$(( max_iterations * filter_init_quantile_relax_end_pct / 100 ))
if (( filter_init_quantile_relax_end <= filter_init_quantile_relax_start )); then
  filter_init_quantile_relax_end=$((filter_init_quantile_relax_start + 1))
fi

boost_iters=$(( max_iterations * boost_iters_pct / 100 ))
if (( boost_iters < 1 )); then boost_iters=1; fi

temp_mid_cool_start=$(( max_iterations * temp_mid_cool_start_pct / 100 ))
temp_cold_start=$(( max_iterations * temp_cold_start_pct / 100 ))
if (( temp_cold_start <= temp_mid_cool_start )); then
  temp_cold_start=$((temp_mid_cool_start + 1))
fi

diversity_rescue_start=$(( max_iterations * diversity_rescue_start_pct / 100 ))
identity_strict_start=$(( max_iterations * identity_strict_start_pct / 100 ))
identity_very_strict_start=$(( max_iterations * identity_very_strict_start_pct / 100 ))
if (( identity_very_strict_start <= identity_strict_start )); then
  identity_very_strict_start=$((identity_strict_start + 1))
fi

kl_schedule_end_iter=$(( max_iterations * kl_schedule_end_pct / 100 ))
if (( kl_schedule_end_iter < 1 )); then kl_schedule_end_iter=1; fi
kl_coef_increment=$(echo "scale=8; ($kl_coef - $kl_coef_base) / $kl_schedule_end_iter" | bc -l)
if [[ "$kl_coef_increment" == .* ]]; then
  kl_coef_increment="0${kl_coef_increment}"
elif [[ "$kl_coef_increment" == -.* ]]; then
  kl_coef_increment="-0${kl_coef_increment#-}"
fi

reinject_frac_base=0.45
reinject_frac_boost=0.45
pulse_include_frac_base=0.20
pulse_include_frac_boost=0.30
pulse_suffix="_div_boost"
permute_frac_base=0.0
permute_frac_boost=0.0
dynamic_underrep_enabled=false

length_filter_args=()
if [ "$length_filter_enabled" = true ]; then
  length_filter_args+=(--length_filter_min "$length_filter_min")
  length_filter_args+=(--length_filter_max "$length_filter_max")
else
  length_filter_args+=(--disable_length_filter)
fi

dynamic_underrep_flag=()
if [ "$dynamic_underrep_enabled" != true ]; then
  dynamic_underrep_flag+=(--disable_dynamic_underrep)
fi

# ---- Run ID ----
run_id="run_${arm}_seed${seed}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

echo "RewardProt campaign (run_id=$run_id, arm=$arm, dig_w=$arm_dig_w, ev_share=$arm_ev_share, peak=${arm_peak_start}-${arm_peak_end}, seed=$seed)"

RUN_START_TS=$(date +%s)
RUN_START_ISO=$(date -Iseconds)
echo "[START] $RUN_START_ISO on $(hostname) (job_id=${SLURM_JOB_ID})"

mkdir -p ${experiment_root}/${run_id}
mkdir -p ${experiment_root}/${run_id}/metrics

stage_metrics_file="${experiment_root}/${run_id}/metrics/stage_timing.ndjson"
: > "$stage_metrics_file"

count_fasta_sequences() {
  local fasta_file="$1"
  if [[ -s "$fasta_file" ]]; then grep -c '^>' "$fasta_file"; else echo 0; fi
}

append_stage_metric() {
  local stage="$1" iteration="$2" status="$3" duration_sec="$4"
  local seq_count="${5:-null}" epoch_count="${6:-null}"
  local h m s duration_hms ts
  h=$((duration_sec / 3600)); m=$(((duration_sec % 3600) / 60)); s=$((duration_sec % 60))
  duration_hms=$(printf "%02d:%02d:%02d" "$h" "$m" "$s")
  ts=$(date -Iseconds)
  cat >> "$stage_metrics_file" <<EOF
{"timestamp":"${ts}","iteration":${iteration},"stage":"${stage}","status":"${status}","duration_sec":${duration_sec},"duration_hms":"${duration_hms}","seq_count":${seq_count},"epoch_count":${epoch_count}}
EOF
}

# Save config
cat <<EOF | tee ${experiment_root}/${run_id}/config.json
{
  "run_id": "${run_id}",
  "sweep": "${SWEEP_NAME:-rewardprot}",
  "length_peak_start": ${arm_peak_start},
  "length_peak_end": ${arm_peak_end},
  "temperature": ${arm_temp},
  "kl_coef": ${arm_kl},
  "beta_min_eff": ${arm_betamin},
  "seed": ${seed},
  "comp_alpha": ${comp_alpha},
  "beta": ${beta},
  "learning_rate": "${learning_rate}",
  "max_iterations": ${max_iterations},
  "reward_digestibility_weight": ${reward_digestibility_weight},
  "digestibility_max_gap_filter": ${digestibility_max_gap_filter},
  "arm": "${arm}",
  "digestibility_evenness_share": ${digestibility_evenness_share},
  "length_peak_start": ${length_peak_start},
  "length_peak_end": ${length_peak_end},
  "job_id": "${SLURM_JOB_ID}",
  "hostname": "$(hostname)",
  "started_at": "${RUN_START_ISO}",
  "model_directory": "${model_directory}",
  "target_freq_path": "${target_freq_path}"
}
EOF

bg_metrics_pids=()

_prune_checkpoints() {
  local current_iter="$1"
  local ckpt_dir="${experiment_root}/${run_id}/checkpoints"
  local metrics_dir="${experiment_root}/${run_id}/metrics"
  [[ -d "$ckpt_dir" ]] || return 0

  local best_iter="$current_iter"
  local best_file="${experiment_root}/${run_id}/.best_ckpt_iter"
  local prev_best_reward="-9999"

  if [[ -f "$best_file" ]]; then
    best_iter=$(cut -d: -f1 < "$best_file")
    prev_best_reward=$(cut -d: -f2 < "$best_file")
  fi

  local cur_mf="${metrics_dir}/detailed_metrics_iteration_${current_iter}.json"
  if [[ -f "$cur_mf" ]]; then
    local cur_reward
    cur_reward=$(python3 -c "
import json, statistics
try:
    d = json.load(open('${cur_mf}'))
    print(round(statistics.mean(x.get('reward', 0) for x in d), 8) if d else -9999)
except: print(-9999)
" 2>/dev/null) || cur_reward="-9999"
    if python3 -c "import sys; sys.exit(0 if float('${cur_reward}') > float('${prev_best_reward}') else 1)" 2>/dev/null; then
      best_iter="$current_iter"
      echo "${current_iter}:${cur_reward}" > "$best_file"
    fi
  fi

  for ckpt in "${ckpt_dir}"/output_iteration*; do
    [[ -d "$ckpt" ]] || continue
    local it
    it=$(basename "$ckpt" | grep -oE '[0-9]+$')
    if [[ -n "$it" && "$it" != "$best_iter" && "$it" != "$current_iter" ]]; then
      rm -rf "$ckpt"
      echo "[PRUNE] Deleted checkpoint output_iteration${it} (best=${best_iter}, current=${current_iter})"
    fi
  done
}

# Counter for early-stop-on-collapse detection
consec_low_count=0

for i in $(seq 0 "$max_iterations"); do
    echo "==> Iteration $i"

    if (( ${#bg_metrics_pids[@]} > 0 )); then
      for _pid in "${bg_metrics_pids[@]}"; do wait "$_pid" 2>/dev/null || true; done
      bg_metrics_pids=()
    fi

    comp_beta_eff=$comp_beta

    # Dynamic reward weights
    reward_comp_weight_eff="$reward_comp_weight"
    reward_solubility_weight_eff="$reward_solubility_weight"
    reward_length_weight_eff="$reward_length_weight"
    reward_digestibility_weight_eff="$reward_digestibility_weight"
    if (( i >= reward_weight_ramp_start )); then
      rw_progress=$(echo "scale=6; ($i - $reward_weight_ramp_start) / ($reward_weight_ramp_end - $reward_weight_ramp_start)" | bc -l)
      rw_progress=$(echo "scale=6; if ($rw_progress > 1.0) 1.0 else if ($rw_progress < 0) 0 else $rw_progress" | bc -l)
      reward_comp_weight_eff=$(echo "scale=6; $reward_comp_weight + ($rw_progress * ($reward_comp_weight_target - $reward_comp_weight))" | bc -l)
      reward_solubility_weight_eff=$(echo "scale=6; $reward_solubility_weight + ($rw_progress * ($reward_solubility_weight_target - $reward_solubility_weight))" | bc -l)
      reward_length_weight_eff=$(echo "scale=6; $reward_length_weight + ($rw_progress * ($reward_length_weight_target - $reward_length_weight))" | bc -l)
      reward_digestibility_weight_eff=$(echo "scale=6; $reward_digestibility_weight + ($rw_progress * ($reward_digestibility_weight_target - $reward_digestibility_weight))" | bc -l)
    fi

    # KL scheduling
    kl_coef_eff=$(echo "$kl_coef_base + ($i * $kl_coef_increment)" | bc -l)
    kl_coef_eff=$(echo "scale=6; if ($kl_coef_eff > $kl_coef) $kl_coef else $kl_coef_eff" | bc -l)

    # Filter quantile
    filter_quantile_eff="$filter_init_quantile_base"
    if (( i >= filter_init_quantile_relax_start )); then
      relax_progress=$(echo "scale=6; ($i - $filter_init_quantile_relax_start) / ($filter_init_quantile_relax_end - $filter_init_quantile_relax_start)" | bc -l)
      relax_progress=$(echo "scale=6; if ($relax_progress > 1.0) 1.0 else if ($relax_progress < 0) 0 else $relax_progress" | bc -l)
      filter_quantile_eff=$(echo "scale=6; $filter_init_quantile_base - ($relax_progress * ($filter_init_quantile_base - $filter_init_quantile_target))" | bc -l)
    fi

    # Adaptive parameters
    reinject_frac_eff="$reinject_frac_base"
    pulse_include_frac_eff="$pulse_include_frac_base"
    permute_frac_eff="$permute_frac_base"
    pulse_period_eff=$pulse_period_base
    identity_threshold_eff="$identity_threshold"

    if (( i >= identity_very_strict_start )); then
      identity_threshold_eff="$identity_threshold_very_late"
    elif (( i >= identity_strict_start )); then
      identity_threshold_eff="$identity_threshold_late"
    fi
    if (( i > 0 )) && (( i <= boost_iters )); then
      reinject_frac_eff="$reinject_frac_boost"
      pulse_include_frac_eff="$pulse_include_frac_boost"
      permute_frac_eff="$permute_frac_boost"
    fi
    if (( i >= diversity_rescue_start )); then
      pulse_period_eff=$pulse_period_late
      pulse_include_frac_eff="$pulse_include_frac_late"
      reinject_frac_eff="$reinject_frac_late"
    fi

    # ---- TRAIN ----
    checkpoint_i="${experiment_root}/${run_id}/checkpoints/output_iteration${i}"
    if [ "$i" -ne 0 ] && [ -d "$checkpoint_i" ]; then
      echo "[RESUME] Checkpoint exists for iteration $i; skipping."
      append_stage_metric "train" "$i" "skipped" 0 null null
    elif [ "$i" -ne 0 ]; then
      echo "Training iteration $i..."
      train_stage_start=$(date +%s)
      python ${repo_dir}/stage2_rl/train.py \
        --iteration_num "$i" --label "$label" --model_dir "$model_directory" \
        --run_id "$run_id" --experiment_root "$experiment_root" \
        --seed "$seed" --target_freq_path "$target_freq_path" \
        --beta "$beta" --beta_schedule "$beta_schedule" \
        --learning_rate "$learning_rate" --adam_beta1 "$adam_beta1" --adam_beta2 "$adam_beta2" \
        --optimizer_epsilon "$optimizer_epsilon" --batch_size "$batch_size" \
        --num_epochs "$num_epochs" --early_stopping_patience "$early_stopping_patience" \
        --split_percent "$split_percent" --weight_decay "$weight_decay" \
        --early_stopping_min_delta "$min_delta" --beta_min "$beta_min" \
        --beta_warmup_epochs "$beta_warmup_epochs" --kl_warmup_epochs "$kl_warmup_epochs" \
        --gradient_clip_norm "$gradient_clip_norm" \
        --gradient_accumulation_steps "$gradient_accumulation_steps" \
        --reward_temperature "$reward_temperature" --reward_norm_eps "$reward_norm_eps" \
        --reward_clip_value "$reward_clip_value" \
        --kl_coef "$kl_coef_eff" --kl_clip_value "$kl_clip_value" \
        --comp_beta "$comp_beta_eff" --comp_epsilon "$comp_epsilon" \
        --comp_clip "$comp_clip" --comp_alpha "$comp_alpha" \
        --comp_w_rms "$comp_w_rms" --comp_w_softmax "$comp_w_softmax" \
        --comp_zero_alpha "$comp_zero_alpha" \
        --reward_comp_weight "$reward_comp_weight_eff" \
        --reward_solubility_weight "$reward_solubility_weight_eff" \
        --reward_length_weight "$reward_length_weight_eff" \
        --reward_digestibility_weight "$reward_digestibility_weight_eff" \
        --digestibility_evenness_share "$digestibility_evenness_share" \
        --length_min "$length_min" \
        --length_peak_start "$length_peak_start" \
        --length_peak_end "$length_peak_end" \
        --length_max "$length_max" \
        --reinject_frac "$reinject_frac_eff" \
        --pulse_include_frac "$pulse_include_frac_eff" \
        --permute_frac "$permute_frac_eff" \
        --filter_init_quantile_base "$filter_quantile_eff" \
        --filter_init_quantile_increment "$filter_init_quantile_increment" \
        --filter_init_quantile_cap "$filter_init_quantile_cap" \
        --filter_keep_min_frac "$filter_keep_min_frac" \
        --filter_min_keep_n "$filter_min_keep_n" \
        --identity_threshold "$identity_threshold_eff" \
        --identity_backend "$identity_backend" \
        --mmseqs_min_seq_id "$mmseqs_min_seq_id" \
        --mmseqs_min_coverage "$mmseqs_min_coverage" \
        --mmseqs_threads "$mmseqs_threads" \
        --pulse_suffix "$pulse_suffix" \
        --digestibility_max_gap_filter "$digestibility_max_gap_filter" \
        "${length_filter_args[@]}" "${dynamic_underrep_flag[@]}"
      train_stage_end=$(date +%s)
      train_stage_dur=$((train_stage_end - train_stage_start))
      loss_file="${experiment_root}/${run_id}/metrics/losses_iteration_${i}.json"
      epoch_count=null
      if [[ -f "$loss_file" ]]; then
        epoch_count=$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d) if isinstance(d,list) else "null")' "$loss_file")
      fi
      append_stage_metric "train" "$i" "ok" "$train_stage_dur" null "$epoch_count"
      _prune_checkpoints "$i"
      if [ -f ${experiment_root}/${run_id}/.stop ]; then
        echo "Early stopping at iter $i"; break
      fi
    fi

    # ---- GENERATE BASELINE ----
    baseline_fasta="${experiment_root}/${run_id}/fasta/seq_gen_${label}_iteration${i}.fasta"
    if [[ -s "$baseline_fasta" ]]; then
      echo "[RESUME] Baseline FASTA exists for iteration $i; skipping."
      append_stage_metric "generate_baseline" "$i" "skipped" 0 "$(count_fasta_sequences "$baseline_fasta")" null
    else
      if (( i >= temp_cold_start )); then
        temperature_eff="$temperature_late"; top_p_eff="$top_p_late"
      elif (( i >= temp_mid_cool_start )); then
        temperature_eff="$temperature_mid"; top_p_eff="$top_p_mid"
      else
        temperature_eff="$temperature"; top_p_eff="$top_p"
      fi
      gen_base_start=$(date +%s)
      python ${repo_dir}/stage2_rl/seq_gen.py \
        --iteration_num "$i" --label "$label" --model_dir "$model_directory" \
        --run_id "$run_id" --experiment_root "$experiment_root" \
        --target_freq_path "$target_freq_path" \
        --num_rounds "$num_rounds" --max_new_tokens "$max_new_tokens" \
        --top_p "$top_p_eff" --temperature "$temperature_eff" \
        --repetition_penalty "$repetition_penalty" \
        --target_valid_sequences "$target_valid_sequences" \
        --seed $(( seed + i ))
      gen_base_end=$(date +%s)
      cur_seq_count=$(count_fasta_sequences "$baseline_fasta")
      append_stage_metric "generate_baseline" "$i" "ok" "$((gen_base_end - gen_base_start))" "$cur_seq_count" null

      # Early stop if model has collapsed (seq_count < 50 for 3 consecutive iters)
      # An earlier configuration stopped many runs at iteration 23-31 while composition
# was still climbing,
      # largely because the over-tight length filter starved the pool rather than a
      # true policy collapse. Threshold lowered and patience raised so only a real
      # collapse stops the run.
      if (( cur_seq_count < 25 )); then
        consec_low_count=$(( consec_low_count + 1 ))
        echo "[WARN] seq_count=${cur_seq_count} < 25 (consecutive low: ${consec_low_count}/6)"
        if (( consec_low_count >= 6 )); then
          echo "[EARLY STOP] Collapse detected for 6 consecutive iters; stopping at iter $i"
          break
        fi
      else
        consec_low_count=0
      fi
    fi

    # ---- GENERATE DIVERSITY BOOST ----
    if (( i > 0 )) && (( i % pulse_period_eff == 0 )); then
      pulse_fasta="${experiment_root}/${run_id}/fasta/seq_gen_${label}_iteration${i}_div_boost.fasta"
      if [[ -s "$pulse_fasta" ]]; then
        append_stage_metric "generate_div_boost" "$i" "skipped" 0 "$(count_fasta_sequences "$pulse_fasta")" null
      else
        gen_pulse_start=$(date +%s)
        python ${repo_dir}/stage2_rl/seq_gen.py \
          --iteration_num "$i" --label "$label" --model_dir "$model_directory" \
          --run_id "$run_id" --experiment_root "$experiment_root" \
          --target_freq_path "$target_freq_path" \
          --num_rounds "$(( num_rounds * 9 / 10 ))" --max_new_tokens 240 \
          --top_p 0.97 --temperature 1.0 \
          --repetition_penalty "$repetition_penalty" \
          --target_valid_sequences "$target_valid_sequences" \
          --seed $(( seed + 1000 + i )) --suffix "_div_boost"
        gen_pulse_end=$(date +%s)
        append_stage_metric "generate_div_boost" "$i" "ok" "$((gen_pulse_end - gen_pulse_start))" "$(count_fasta_sequences "$pulse_fasta")" null
      fi
    fi

    # ---- LOG METRICS (background, CPU) ----
    baseline_best="${experiment_root}/${run_id}/fasta/best_seq_iteration${i}.fasta"
    if [[ -s "$baseline_best" ]]; then
      append_stage_metric "log_metrics_baseline" "$i" "skipped" 0 "$(count_fasta_sequences "$baseline_fasta")" null
    elif [[ ! -s "$baseline_fasta" ]]; then
      append_stage_metric "log_metrics_baseline" "$i" "missing_input" 0 0 null
    else
      CUDA_VISIBLE_DEVICES="" python ${repo_dir}/stage2_rl/log_metrics.py \
        --fasta_file "${baseline_fasta}" --iteration "$i" \
        --run_id "$run_id" --experiment_root "$experiment_root" \
        --model_dir "$model_directory" --target_freq_path "$target_freq_path" \
        --perplexity_source reference \
        --comp_beta "$EVAL_COMP_BETA" --reward_beta "$EVAL_COMP_BETA" \
        --comp_epsilon "$comp_epsilon" --comp_clip "$comp_clip" \
        --comp_alpha "$EVAL_COMP_ALPHA" --comp_w_rms "$comp_w_rms" \
        --comp_w_softmax "$comp_w_softmax" --comp_zero_alpha "$comp_zero_alpha" \
        --reward_comp_weight "$reward_comp_weight_eff" \
        --reward_solubility_weight "$reward_solubility_weight_eff" \
        --reward_length_weight "$reward_length_weight_eff" \
        --reward_digestibility_weight "$reward_digestibility_weight_eff" \
        --digestibility_evenness_share "$digestibility_evenness_share" \
        --length_min "$length_min" \
        --length_peak_start "$length_peak_start" \
        --length_peak_end "$length_peak_end" \
        --length_max "$length_max" \
        --best_solubility_min "$best_solubility_min" \
        --best_essential_tol "$best_essential_tol" \
        --best_nonessential_tol "$best_nonessential_tol" \
        --best_interchangeable_tol "$best_interchangeable_tol" \
        --best_zero_target_tol "$best_zero_target_tol" \
        --identity_backend "$identity_backend" \
        --mmseqs_min_seq_id "$mmseqs_min_seq_id" \
        --mmseqs_min_coverage "$mmseqs_min_coverage" \
        --mmseqs_threads "$mmseqs_threads" &
      bg_metrics_pids+=($!)
    fi

    # Diversity boost metrics
    if (( i > 0 )) && (( i % pulse_period_eff == 0 )); then
      pulse_fasta="${experiment_root}/${run_id}/fasta/seq_gen_${label}_iteration${i}_div_boost.fasta"
      pulse_best="${experiment_root}/${run_id}/fasta/best_seq_iteration${i}_div_boost.fasta"
      if [[ ! -s "$pulse_best" ]] && [[ -f "$pulse_fasta" ]]; then
        CUDA_VISIBLE_DEVICES="" python ${repo_dir}/stage2_rl/log_metrics.py \
          --fasta_file "$pulse_fasta" --iteration "$i" \
          --run_id "$run_id" --experiment_root "$experiment_root" \
          --model_dir "$model_directory" --target_freq_path "$target_freq_path" \
          --perplexity_source reference \
          --comp_beta "$EVAL_COMP_BETA" --reward_beta "$EVAL_COMP_BETA" \
          --comp_epsilon "$comp_epsilon" --comp_clip "$comp_clip" \
          --comp_alpha "$EVAL_COMP_ALPHA" --comp_w_rms "$comp_w_rms" \
          --comp_w_softmax "$comp_w_softmax" --comp_zero_alpha "$comp_zero_alpha" \
          --suffix "_div_boost" \
          --reward_comp_weight "$reward_comp_weight_eff" \
          --reward_solubility_weight "$reward_solubility_weight_eff" \
          --reward_length_weight "$reward_length_weight_eff" \
          --reward_digestibility_weight "$reward_digestibility_weight_eff" \
          --digestibility_evenness_share "$digestibility_evenness_share" \
          --length_min "$length_min" \
          --length_peak_start "$length_peak_start" \
          --length_peak_end "$length_peak_end" \
          --length_max "$length_max" \
          --best_solubility_min "$best_solubility_min" \
          --best_essential_tol "$best_essential_tol" \
          --best_nonessential_tol "$best_nonessential_tol" \
          --best_interchangeable_tol "$best_interchangeable_tol" \
          --best_zero_target_tol "$best_zero_target_tol" \
          --identity_backend "$identity_backend" \
          --mmseqs_min_seq_id "$mmseqs_min_seq_id" \
          --mmseqs_min_coverage "$mmseqs_min_coverage" \
          --mmseqs_threads "$mmseqs_threads" &
        bg_metrics_pids+=($!)
      fi
    fi
done

for _pid in "${bg_metrics_pids[@]}"; do wait "$_pid" 2>/dev/null || true; done

echo "Generating plots for $run_id..."
python ${repo_dir}/stage2_rl/plot_metrics.py --run_id "$run_id" --experiment_root "$experiment_root" --target_freq_path "$target_freq_path"

RUN_END_TS=$(date +%s)
ELAPSED=$((RUN_END_TS - RUN_START_TS))
printf "[DONE] seed=%s | Elapsed: %02d:%02d:%02d\n" \
  "$seed" $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))

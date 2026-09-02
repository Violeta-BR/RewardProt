import argparse
import os
import json
import math
from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from functions import parse_fasta_with_ids, cosine_similarity, calculatePerplexity
from identity_utils import compute_pair_scores, identity_stats_from_pairs
from reward_utils import (
    final_reward,
    composition_score,
    composition_score_legacy,
    length_score,
    solubility_score,
    configure_target_frequencies,
    REWARD_CONFIG,
    TARGET_FREQ,
    _cleavage_sites,
    _fragment_lengths,
    _PEPSIN_P1,
    _TRYPSIN_P1,
    ESSENTIAL_AAS,
    NONESSENTIAL_AAS,
    INTERCHANGEABLE_GROUPS,
)


def _batch_perplexity(sequences, model, tokenizer, device, batch_size=32):
    """Compute perplexity for many sequences in batches (much faster than per-sequence)."""
    if not sequences:
        return []
    perplexities = []
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        pad_token_id = tokenizer.pad_token_id
    with torch.inference_mode():
        for i in range(0, len(sequences), batch_size):
            batch_seqs = sequences[i:i + batch_size]
            inputs = tokenizer(
                batch_seqs, return_tensors='pt', padding=True, truncation=True
            ).to(device)
            input_ids = inputs['input_ids']
            attention_mask = inputs['attention_mask']
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            # Shift for causal LM: predict next token
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous().float()
            # Per-token cross-entropy
            per_token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='none'
            ).view(shift_labels.size())
            # Per-sequence average loss (only non-padded tokens)
            masked_loss = per_token_loss * shift_mask
            seq_lengths = shift_mask.sum(dim=1).clamp(min=1)
            per_seq_loss = masked_loss.sum(dim=1) / seq_lengths
            for loss_val in per_seq_loss:
                perplexities.append(math.exp(loss_val.item()))
    return perplexities


def _hard_feasibility_constraints(
    seq,
    essential_tol=0.30,
    nonessential_tol=0.60,
    interchangeable_tol=0.50,
    zero_target_tol=0.002,
    eps=1e-9,
):
    if not seq:
        return False
    if not TARGET_FREQ:
        return False

    seq_u = seq.upper()
    L = len(seq_u)
    counts = Counter(seq_u)

    essential_set = set(ESSENTIAL_AAS)
    nonessential_set = set(NONESSENTIAL_AAS) if NONESSENTIAL_AAS else set(TARGET_FREQ.keys()) - essential_set

    for aa, target in TARGET_FREQ.items():
        observed = counts.get(aa, 0) / L

        if target <= eps:
            # Q has target 0 in this setup, but allow a tiny tolerance instead of absolute zero.
            if aa == "Q":
                if observed > zero_target_tol:
                    return False
            elif observed > eps:
                return False
            continue

        tol = essential_tol if aa in essential_set else nonessential_tol
        if aa not in essential_set and aa not in nonessential_set:
            tol = nonessential_tol
        if abs(observed - target) > (target * tol + eps):
            return False

    for group in INTERCHANGEABLE_GROUPS:
        members = group.get("members", [])
        target = float(group.get("target", 0.0))
        if target <= eps:
            continue
        observed = sum(counts.get(aa, 0) for aa in members) / L
        if abs(observed - target) > (target * interchangeable_tol + eps):
            return False

    return True


def _aa_deviation_penalty(seq, essential_tol=0.30, nonessential_tol=0.60, zero_target_tol=0.002, eps=1e-9):
    if not seq or not TARGET_FREQ:
        return float("inf")

    seq_u = seq.upper()
    L = len(seq_u)
    counts = Counter(seq_u)

    essential_set = set(ESSENTIAL_AAS)
    nonessential_set = set(NONESSENTIAL_AAS) if NONESSENTIAL_AAS else set(TARGET_FREQ.keys()) - essential_set

    penalty = 0.0
    for aa, target in TARGET_FREQ.items():
        if target <= eps:
            if aa == "Q" and observed > zero_target_tol:
                penalty += (observed - zero_target_tol) / max(zero_target_tol, eps)
            continue
        observed = counts.get(aa, 0) / L
        tol = essential_tol if aa in essential_set else nonessential_tol
        if aa not in essential_set and aa not in nonessential_set:
            tol = nonessential_tol
        allowed = target * tol + eps
        excess = max(0.0, abs(observed - target) - allowed)
        if allowed > 0:
            penalty += excess / allowed
        else:
            penalty += excess
    return penalty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta_file", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--experiment_root", type=str, default="experiments", help="Base directory for experiment runs")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--target_freq_path", type=str, required=True, help="Path to target frequencies JSON")
    # composition params for this run (optional)
    parser.add_argument("--comp_beta", type=float, default=None, help="Fixed beta used for composition score")
    parser.add_argument("--reward_beta", type=float, default=None, help="Optional beta used only for reward; defaults to comp_beta")
    parser.add_argument("--comp_epsilon", type=float, default=None)
    parser.add_argument("--comp_clip", type=float, default=2.0)
    parser.add_argument("--comp_alpha", type=float, default=120.0)
    parser.add_argument("--comp_w_rms", type=float, default=1.0)
    parser.add_argument("--comp_w_softmax", type=float, default=1.0)
    parser.add_argument("--comp_zero_alpha", type=float, default=10.0)
    parser.add_argument("--comp_rel_boost", type=float, default=0.0, help="Relative-deviation boost factor (0=disabled)")
    parser.add_argument("--comp_rel_floor", type=float, default=0.005, help="Floor frequency for relative-deviation boost")
    parser.add_argument("--composition_mode", type=str, default="differentiated", choices=["differentiated", "v2", "cosine", "global_dev", "l2"], help="Composition score function used for rewards and composition metrics")
    parser.add_argument("--suffix", type=str, default="", help="Optional suffix tag for pulse or variant datasets")
    parser.add_argument("--reward_comp_weight", type=float, default=None, help="Composition weight override in reward config")
    parser.add_argument("--reward_solubility_weight", type=float, default=None, help="Solubility weight override in reward config")
    parser.add_argument("--reward_length_weight", type=float, default=None, help="Length weight override in reward config")
    parser.add_argument("--reward_digestibility_weight", type=float, default=None, help="Digestibility weight override in reward config (0=disabled)")
    parser.add_argument("--digestibility_context_share", type=float, default=None,
                        help="Reward config override: share of the digestibility term given "
                             "to the fraction of trypsin sites with clean P2/P1'/P2' context "
                             "(cleavage-site selectivity rule). 0 (default) reproduces prior behaviour.")
    parser.add_argument("--digestibility_window_share", type=float, default=None,
                        help="Reward config override: share of the digestibility term given "
                             "to the fraction of fragments landing in the wanted peptide-size "
                             "window. 0 (default) reproduces prior behaviour.")
    parser.add_argument("--digestibility_phase_share", type=float, default=None,
                        help="Reward config override: share of the digestibility term given to "
                             "the weaker of the gastric and pancreatic phases scored separately. "
                             "0 (default) reproduces prior behaviour.")
    parser.add_argument("--digestibility_window_min", type=int, default=None,
                        help="Lower bound of the wanted peptide-size window (default 3).")
    parser.add_argument("--digestibility_window_max", type=int, default=None,
                        help="Upper bound of the wanted peptide-size window (default 4).")
    parser.add_argument("--pepsin_block_before_p", action="store_true",
                        help="Apply the trypsin-style proline block to pepsin as well.")
    parser.add_argument("--digestibility_evenness_share", type=float, default=None, help="Reward config override: digestibility_evenness_share")
    parser.add_argument("--digestibility_comp_gate", type=float, default=None, help="Reward config override: digestibility_comp_gate")
    parser.add_argument("--digestibility_comp_gate_sharpness", type=float, default=None, help="Reward config override: digestibility_comp_gate_sharpness")
    parser.add_argument("--length_min", type=float, default=None, help="Reward config override: length_min")
    parser.add_argument("--length_peak_start", type=float, default=None, help="Reward config override: length_peak_start")
    parser.add_argument("--length_peak_end", type=float, default=None, help="Reward config override: length_peak_end")
    parser.add_argument("--length_max", type=float, default=None, help="Reward config override: length_max")
    parser.add_argument("--essential_under_weight", type=float, default=None, help="Override essential AA under-representation penalty weight")
    parser.add_argument("--essential_over_weight", type=float, default=None, help="Override essential AA over-representation penalty weight")
    parser.add_argument(
        "--perplexity_source",
        type=str,
        choices=["iteration", "reference"],
        default="iteration",
        help="Use iteration checkpoint (default) or the reference model for perplexity",
    )
    parser.add_argument(
        "--identity_backend",
        type=str,
        choices=["simple", "mmseqs"],
        default="mmseqs",
        help="Select identity metric backend",
    )
    parser.add_argument("--mmseqs_min_seq_id", type=float, default=0.3, help="Minimum MMseqs2 identity filter (0-1)")
    parser.add_argument("--mmseqs_min_coverage", type=float, default=0.6, help="Minimum per-sequence coverage filter (0-1)")
    parser.add_argument("--mmseqs_threads", type=int, default=None, help="Threads for MMseqs2 (None=auto)")
    parser.add_argument("--best_solubility_min", type=float, default=0.60, help="Minimum solubility score for best-sequence feasibility")
    parser.add_argument("--best_essential_tol", type=float, default=0.30, help="Relative tolerance for essential amino-acid targets")
    parser.add_argument("--best_nonessential_tol", type=float, default=0.60, help="Relative tolerance for non-essential amino-acid targets")
    parser.add_argument("--best_interchangeable_tol", type=float, default=0.50, help="Relative tolerance for interchangeable-group targets")
    parser.add_argument("--best_zero_target_tol", type=float, default=0.002, help="Tiny allowed frequency for Q when target is zero")
    
    args = parser.parse_args()

    if args.target_freq_path:
        configure_target_frequencies(args.target_freq_path)
    if args.reward_comp_weight is not None:
        REWARD_CONFIG["composition_weight"] = float(args.reward_comp_weight)
    if args.reward_solubility_weight is not None:
        REWARD_CONFIG["solubility_weight"] = float(args.reward_solubility_weight)
    if args.reward_length_weight is not None:
        REWARD_CONFIG["length_weight"] = float(args.reward_length_weight)
    if args.reward_digestibility_weight is not None:
        REWARD_CONFIG["digestibility_weight"] = float(args.reward_digestibility_weight)
    if args.digestibility_evenness_share is not None:
        REWARD_CONFIG["digestibility_evenness_share"] = float(args.digestibility_evenness_share)
    for _k in ("digestibility_window_share", "digestibility_phase_share",
               "digestibility_context_share",
               "digestibility_window_min", "digestibility_window_max"):
        _v = getattr(args, _k, None)
        if _v is not None:
            REWARD_CONFIG[_k] = _v
    if getattr(args, "pepsin_block_before_p", False):
        REWARD_CONFIG["pepsin_block_before_p"] = True

    if args.digestibility_comp_gate is not None:
        REWARD_CONFIG["digestibility_comp_gate"] = float(args.digestibility_comp_gate)
    if args.digestibility_comp_gate_sharpness is not None:
        REWARD_CONFIG["digestibility_comp_gate_sharpness"] = float(args.digestibility_comp_gate_sharpness)
    if args.length_min is not None:
        REWARD_CONFIG["length_min"] = float(args.length_min)
    if args.length_peak_start is not None:
        REWARD_CONFIG["length_peak_start"] = float(args.length_peak_start)
    if args.length_peak_end is not None:
        REWARD_CONFIG["length_peak_end"] = float(args.length_peak_end)
    if args.length_max is not None:
        REWARD_CONFIG["length_max"] = float(args.length_max)
    if args.composition_mode is not None:
        REWARD_CONFIG["composition_mode"] = args.composition_mode
    if args.essential_under_weight is not None:
        REWARD_CONFIG["essential_under_weight"] = float(args.essential_under_weight)
    if args.essential_over_weight is not None:
        REWARD_CONFIG["essential_over_weight"] = float(args.essential_over_weight)


    base = os.path.join(args.experiment_root, args.run_id) if args.run_id else os.path.join(args.experiment_root, max(os.listdir(args.experiment_root)))
    metrics_dir = os.path.join(base, "metrics")
    plots_dir = os.path.join(base, "plots")
    fasta_dir = os.path.join(base, "fasta")
    os.makedirs(fasta_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # Load model and tokenizer for perplexity calculation
    if args.perplexity_source == "reference" or args.iteration == 0:
        model_path = args.model_dir
    else:
        model_path = os.path.join(base, "checkpoints", f"output_iteration{args.iteration}")
    print(f"[INFO] Perplexity source: {args.perplexity_source} model loaded from {model_path}")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model.to(device)
    model.eval()

    sequences_with_ids = parse_fasta_with_ids(args.fasta_file)
    if not sequences_with_ids:
        print(f"[WARNING] No sequences found in {args.fasta_file} for iteration {args.iteration}. Skipping metrics logging.")
        return

    all_metrics = []
    seqs_only = []
    ids = []

    for seq_id, seq in sequences_with_ids:
        ids.append(seq_id)
        seqs_only.append(seq)
        # Use consistent parameters for reward and composition to make them directly comparable
        beta_val = args.comp_beta if args.comp_beta is not None else 0.3
        reward_beta = args.reward_beta if args.reward_beta is not None else beta_val
        eps_val = args.comp_epsilon if args.comp_epsilon is not None else 1e-12
        clip_val = args.comp_clip

        reward = final_reward(
            seq,
            beta=reward_beta,
            epsilon=eps_val,
            clip=clip_val,
            alpha=args.comp_alpha,
            w_rms=args.comp_w_rms,
            w_softmax=args.comp_w_softmax,
            zero_alpha=args.comp_zero_alpha,
            rel_boost=args.comp_rel_boost,
            rel_floor=args.comp_rel_floor,
            composition_mode=args.composition_mode,
        )
        
        length = len(seq)
        
        comp_score = composition_score(
            seq,
            beta=beta_val,
            epsilon=eps_val,
            clip=clip_val,
            alpha=args.comp_alpha,
            w_rms=args.comp_w_rms,
            w_softmax=args.comp_w_softmax,
            zero_alpha=args.comp_zero_alpha,
            rel_boost=args.comp_rel_boost,
            rel_floor=args.comp_rel_floor,
            composition_mode=args.composition_mode,
        )

        comp_score_original = composition_score_legacy(
            seq,
            beta=beta_val,
            epsilon=eps_val,
            clip=clip_val,
            alpha=args.comp_alpha,
            w_rms=args.comp_w_rms,
            w_softmax=args.comp_w_softmax,
            zero_alpha=args.comp_zero_alpha,
        )
        
        len_score = length_score(seq)
        cos_sim = cosine_similarity(seq)

        sol_score = solubility_score(seq)

        # Digestibility: combined pepsin + trypsin cleavage metrics
        _pep  = _cleavage_sites(seq, _PEPSIN_P1,  block_before_p=False)
        _tryp = _cleavage_sites(seq, _TRYPSIN_P1, block_before_p=True)
        _sites = sorted(set(_pep) | set(_tryp))
        _frags = _fragment_lengths(length, _sites)
        _max_gap = float(max(_frags)) if _frags else float(length)
        if len(_frags) >= 2:
            _mean_f = sum(_frags) / len(_frags)
            _std_f  = (sum((g - _mean_f) ** 2 for g in _frags) / len(_frags)) ** 0.5
            _cv = _std_f / _mean_f if _mean_f > 0 else 0.0
        else:
            _cv = 0.0

        all_metrics.append({
            "id": seq_id,
            "sequence": seq,
            "reward": reward,
            "length": length,
            "composition_score": comp_score,
            "composition_score_original": comp_score_original,
            "solubility_score": sol_score,
            "length_score": len_score,
            "cosine_similarity": cos_sim,
            "perplexity": 0.0,
            "reward_comp_weight": REWARD_CONFIG["composition_weight"],
            "reward_solubility_weight": REWARD_CONFIG["solubility_weight"],
            "reward_length_weight": REWARD_CONFIG["length_weight"],
            "composition_mode": args.composition_mode,
            "cv_inter_site_spacing_combined": _cv,
            "max_uncleavable_gap_combined": _max_gap,
        })

    # Batch perplexity computation (much faster than per-sequence)
    if seqs_only:
        perplexities = _batch_perplexity(seqs_only, model, tokenizer, device, batch_size=32)
        for m, ppl in zip(all_metrics, perplexities):
            m["perplexity"] = ppl

    # Calculate aggregate metrics
    mmseqs_opts = {
        "min_seq_id": args.mmseqs_min_seq_id,
        "min_coverage": args.mmseqs_min_coverage,
        "threads": args.mmseqs_threads,
    }
    unique_ratio = len(set(seqs_only)) / len(seqs_only) if seqs_only else 0.0
    identity_backend_used, identity_pairs_map = compute_pair_scores(
        ids,
        seqs_only,
        fasta_path=args.fasta_file,
        backend=args.identity_backend,
        mmseqs_kwargs=mmseqs_opts,
    )
    avg_identity, avg_identity_dist, identity_pairs = identity_stats_from_pairs(identity_pairs_map)
    rewards = [m['reward'] for m in all_metrics]
    comp_scores = [m['composition_score'] for m in all_metrics]
    comp_scores_original = [m['composition_score_original'] for m in all_metrics]
    
    summary_metrics = {
        "iteration": args.iteration,
        "num_sequences": len(all_metrics),
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "length_mean": float(np.mean([m['length'] for m in all_metrics])),
        "comp_score_mean": float(np.mean(comp_scores)),
        "comp_score_original_mean": float(np.mean(comp_scores_original)),
        "length_score_mean": float(np.mean([m['length_score'] for m in all_metrics])),
        "perplexity_mean": float(np.mean([m['perplexity'] for m in all_metrics])),
        "solubility_score_mean": float(np.mean([m["solubility_score"] for m in all_metrics])),
        "unique_ratio": unique_ratio,
        "avg_identity": avg_identity,
        "avg_identity_distance": avg_identity_dist,
        # backward compatible key for existing plot scripts
        "avg_levenshtein_distance": avg_identity_dist,
        "reward_comp_weight": REWARD_CONFIG["composition_weight"],
        "reward_solubility_weight": REWARD_CONFIG["solubility_weight"],
        "reward_length_weight": REWARD_CONFIG["length_weight"],
        "identity_backend": identity_backend_used,
        "identity_pairs": identity_pairs,
    }

    # Find best sequence
    feasible_metrics = []
    for m in all_metrics:
        if m.get("solubility_score", 0.0) < args.best_solubility_min:
            continue
        seq = m.get("sequence", "")
        if not _hard_feasibility_constraints(
            seq,
            essential_tol=args.best_essential_tol,
            nonessential_tol=args.best_nonessential_tol,
            interchangeable_tol=args.best_interchangeable_tol,
            zero_target_tol=args.best_zero_target_tol,
        ):
            continue
        mm = dict(m)
        mm["aa_deviation_penalty"] = _aa_deviation_penalty(
            seq,
            essential_tol=args.best_essential_tol,
            nonessential_tol=args.best_nonessential_tol,
            zero_target_tol=args.best_zero_target_tol,
        )
        feasible_metrics.append(mm)
    positive_rewards_metrics = [m for m in all_metrics if m['reward'] > 0]

    def rank_key(m):
        return (
            m.get("composition_score", float("-inf")),
            m.get("reward", float("-inf")),
            m.get("solubility_score", float("-inf")),
            -m.get("aa_deviation_penalty", 0.0),
        )

    if feasible_metrics:
        best_seq_metric = max(feasible_metrics, key=rank_key)
        best_mode = "feasible_reward"
    elif positive_rewards_metrics:
        best_seq_metric = max(positive_rewards_metrics, key=rank_key)
        best_mode = "reward_fallback"
    else:
        best_seq_metric = max(all_metrics, key=rank_key)
        best_mode = "global_fallback"
    
    summary_metrics.update({
        "best_sequence_id": best_seq_metric["id"],
        "best_sequence": best_seq_metric["sequence"],
        "best_reward": best_seq_metric["reward"],
        "best_cosine": best_seq_metric["cosine_similarity"],
        "best_composition": best_seq_metric["composition_score"],
        "best_perplexity": best_seq_metric["perplexity"],
        "best_selection_mode": best_mode,
        "best_constraints": {
            "solubility_min": args.best_solubility_min,
            "essential_tol": args.best_essential_tol,
            "nonessential_tol": args.best_nonessential_tol,
            "interchangeable_tol": args.best_interchangeable_tol,
            "zero_target_tol": args.best_zero_target_tol,
        },
    })

    # Save detailed metrics for all sequences
    suffix = args.suffix if args.suffix else ""
    detailed_name = f"detailed_metrics_iteration_{args.iteration}{suffix}.json"
    summary_name = f"summary_metrics_iteration_{args.iteration}{suffix}.json"

    with open(os.path.join(metrics_dir, detailed_name), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Save summary metrics
    with open(os.path.join(metrics_dir, summary_name), "w") as f:
        json.dump(summary_metrics, f, indent=2)

    # write best sequence to fasta for plotting and record
    best_seq = summary_metrics.get("best_sequence")
    if best_seq:
        best_path = os.path.join(fasta_dir, f"best_seq_iteration{args.iteration}{suffix}.fasta")
        with open(best_path, "w") as bf:
            bf.write(f">best_seq_iter{args.iteration}\n{best_seq}\n")
        print(f"[INFO] Saved best sequence to {best_path}")

    print(f"[INFO] Logged metrics for iteration {args.iteration}{suffix}")

if __name__ == '__main__':
    main()
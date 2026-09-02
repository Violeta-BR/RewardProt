import os
import argparse
import json
from datetime import datetime
import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
import torch.utils.data._utils.collate as torch_collate
from torch.amp import autocast, GradScaler
from transformers import logging
logging.set_verbosity_error()
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import get_cosine_schedule_with_warmup
from functions import seed_everything, save_model_and_tokenizer
from rwr_utils import generate_dataset, train, evaluate
from reward_utils import LENGTH_MIN, LENGTH_MAX, configure_target_frequencies, REWARD_CONFIG


def main_label(args):
    if getattr(args, "target_freq_path", None):
        configure_target_frequencies(args.target_freq_path)

    if args.reward_comp_weight is not None:
        REWARD_CONFIG["composition_weight"] = args.reward_comp_weight
    if args.reward_solubility_weight is not None:
        REWARD_CONFIG["solubility_weight"] = args.reward_solubility_weight
    if args.reward_length_weight is not None:
        REWARD_CONFIG["length_weight"] = args.reward_length_weight
    if args.reward_digestibility_weight is not None:
        REWARD_CONFIG["digestibility_weight"] = args.reward_digestibility_weight
    if args.digestibility_evenness_share is not None:
        REWARD_CONFIG["digestibility_evenness_share"] = args.digestibility_evenness_share
    for _k in ("digestibility_window_share", "digestibility_phase_share",
               "digestibility_context_share",
               "digestibility_window_min", "digestibility_window_max"):
        _v = getattr(args, _k, None)
        if _v is not None:
            REWARD_CONFIG[_k] = _v
    if getattr(args, "pepsin_block_before_p", False):
        REWARD_CONFIG["pepsin_block_before_p"] = True

    if args.digestibility_comp_gate is not None:
        REWARD_CONFIG["digestibility_comp_gate"] = args.digestibility_comp_gate
    if args.digestibility_comp_gate_sharpness is not None:
        REWARD_CONFIG["digestibility_comp_gate_sharpness"] = args.digestibility_comp_gate_sharpness
    if args.length_min is not None:
        REWARD_CONFIG["length_min"] = args.length_min
    if args.length_peak_start is not None:
        REWARD_CONFIG["length_peak_start"] = args.length_peak_start
    if args.length_peak_end is not None:
        REWARD_CONFIG["length_peak_end"] = args.length_peak_end
    if args.length_max is not None:
        REWARD_CONFIG["length_max"] = args.length_max
    if args.composition_mode is not None:
        REWARD_CONFIG["composition_mode"] = args.composition_mode
    if args.essential_under_weight is not None:
        REWARD_CONFIG["essential_under_weight"] = args.essential_under_weight
    if args.essential_over_weight is not None:
        REWARD_CONFIG["essential_over_weight"] = args.essential_over_weight

    # set up run directory
    if args.run_id:
        run_id = args.run_id
    else:
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.experiment_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    fasta_dir = os.path.join(run_dir, "fasta")
    os.makedirs(fasta_dir, exist_ok=True)
    metrics_dir = os.path.join(run_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    iteration = args.iteration_num

    # seed
    seed_everything(args.seed)

    # Consolidated configuration for printing and passing
    CONFIG = {
        "beta": args.beta,
        "reward_temperature": getattr(args, "reward_temperature", 0.25),
        "reward_norm_eps": getattr(args, "reward_norm_eps", 1e-5),
        "reward_clip_value": getattr(args, "reward_clip_value", 2.0),
        "learning_rate": args.learning_rate,
        "adam_betas": (args.adam_beta1, args.adam_beta2),
        "epsilon": args.optimizer_epsilon,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "split_percent": args.split_percent,
        "weight_decay": args.weight_decay,
        "beta_schedule": args.beta_schedule,
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        "kl_coef": args.kl_coef,
        "beta_min": args.beta_min,
        "beta_warmup_epochs": args.beta_warmup_epochs,
        "kl_warmup_epochs": args.kl_warmup_epochs,
        "gradient_clip_norm": getattr(args, "gradient_clip_norm", None),
        "gradient_accumulation_steps": getattr(args, "gradient_accumulation_steps", 1),
        "use_amp": bool(getattr(args, "use_amp", False)),
        "kl_clip_value": getattr(args, "kl_clip_value", None),
    }

    best_eval = float('inf')

    if iteration > 0:
        ds = generate_dataset(
            iteration,
            args.label,
            run_dir,
            seed=args.seed,
            split_percent=args.split_percent,
            beta=args.comp_beta,
            epsilon=args.comp_epsilon,
            clip=args.comp_clip,
            alpha=args.comp_alpha,
            w_rms=args.comp_w_rms,
            w_softmax=args.comp_w_softmax,
            zero_alpha=args.comp_zero_alpha,
            rel_boost=args.comp_rel_boost,
            rel_floor=args.comp_rel_floor,
            composition_mode=args.composition_mode,
            length_filter_enabled=not args.disable_length_filter,
            length_filter_min=args.length_filter_min,
            length_filter_max=args.length_filter_max,
            init_quantile_base=args.filter_init_quantile_base,
            init_quantile_increment=args.filter_init_quantile_increment,
            init_quantile_cap=args.filter_init_quantile_cap,
            keep_min_frac=args.filter_keep_min_frac,
            min_keep_n=args.filter_min_keep_n,
            reinject_frac=args.reinject_frac,
            pulse_include_frac=args.pulse_include_frac,
            pulse_suffix=args.pulse_suffix,
            dynamic_underrep=not args.disable_dynamic_underrep,
            identity_threshold=args.identity_threshold,
            identity_backend=args.identity_backend,
            mmseqs_min_seq_id=args.mmseqs_min_seq_id,
            mmseqs_min_coverage=args.mmseqs_min_coverage,
            mmseqs_threads=args.mmseqs_threads,
            permute_frac=args.permute_frac,
            digestibility_max_gap_filter=args.digestibility_max_gap_filter,
            novelty_reference_fasta=args.novelty_reference_fasta,
            novelty_weight=args.novelty_weight,
            novelty_min_coverage=args.novelty_min_coverage,
        )
        # Safety: avoid empty training set by swapping in eval or skipping
        train_ds = ds["train"]
        eval_ds = ds["eval"]
        if len(train_ds) == 0 and len(eval_ds) > 0:
            print("[WARN] Training split is empty after filtering; using eval split as training data for this iteration.")
            train_ds = eval_ds
        if len(train_ds) == 0 and len(eval_ds) == 0:
            raise RuntimeError("Filtered dataset is empty for both train and eval. Check generation and filtering settings.")

        num_loader_workers = 4
        common_loader_kwargs = {
            "batch_size": CONFIG["batch_size"],
            "pin_memory": CONFIG["device"].type == "cuda",
            "num_workers": num_loader_workers,
            "persistent_workers": num_loader_workers > 0,
            "collate_fn": safe_collate,
        }
        if num_loader_workers > 0:
            common_loader_kwargs["prefetch_factor"] = 4

        train_loader = DataLoader(
            train_ds,
            shuffle=True,
            **common_loader_kwargs,
        )
        eval_loader  = DataLoader(
            eval_ds if len(eval_ds) > 0 else train_ds,
            shuffle=False,
            **common_loader_kwargs,
        )
        print(f"[INFO] Iter {iteration} dataset sizes: train={len(train_ds)}, "
              f"eval={len(eval_ds)}, train_batches={len(train_loader)}")
        # load or init models
        model_name = args.model_dir if iteration == 1 else os.path.join(ckpt_dir, f"output_iteration{iteration-1}")
        print(f"[INFO] Loading tokenizer and model from: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        # --- NEW: ensure padding token is defined and consistent ---
        if tokenizer.pad_token_id is None:
            # use EOS as PAD for causal LM if no dedicated pad token
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id

        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
        # Make sure model knows the pad token too
        model.config.pad_token_id = pad_id
        model.to(CONFIG["device"])

        # Multi-GPU: place ref_model on a separate GPU to save memory
        n_gpus = torch.cuda.device_count()

        # NEW: expose to downstream code that needs to mask PAD positions
        CONFIG["pad_token_id"] = pad_id

        print(f"[INFO] Loading reference model from: {args.model_dir}")

        ref_model = AutoModelForCausalLM.from_pretrained(args.model_dir, trust_remote_code=True, torch_dtype=torch.float16)
        ref_model.config.pad_token_id = pad_id
        # Freeze ref model completely (saves mem & avoids grads)
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.eval()
        if n_gpus > 1:
            ref_device = torch.device("cuda:1")
            ref_model.to(ref_device)
            print(f"[INFO] Ref model on cuda:1 ({next(ref_model.parameters()).dtype}), training model on cuda:0")
        else:
            ref_model.to(CONFIG["device"])
            print(f"[INFO] Ref model loaded in {next(ref_model.parameters()).dtype}")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=CONFIG["learning_rate"],
            betas=CONFIG["adam_betas"],
            eps=CONFIG["epsilon"],
            weight_decay=CONFIG["weight_decay"],  # Use the new weight_decay parameter
        )
        # Scheduler: disable for 1-epoch runs; otherwise use cosine with short warmup
        use_scheduler = CONFIG["num_epochs"] > 2
        if use_scheduler:
            total_steps = CONFIG["num_epochs"] * len(train_loader)
            warmup_steps = max(1, int(0.03 * total_steps))
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        epoch_losses = []

        # Early stopping setup
        best_eval_loss = float('inf')
        epochs_no_improve = 0
        patience = CONFIG.get("early_stopping_patience", 3)

        def update_schedules(epoch_idx):
            beta_start = CONFIG.get("beta_min", CONFIG["beta"])
            beta_target = CONFIG.get("beta", beta_start)
            beta_warm = CONFIG.get("beta_warmup_epochs", 0)
            beta_schedule = CONFIG.get("beta_schedule", "constant")
            
            if beta_warm <= 0:
                beta_eff = beta_target
            else:
                progress = min(1.0, (epoch_idx + 1) / beta_warm)
                
                # Apply scheduling strategy
                if beta_schedule == "linear":
                    beta_eff = beta_start + (beta_target - beta_start) * progress
                elif beta_schedule == "cosine":
                    import math
                    # Cosine warmup from beta_start -> beta_target (start low, end high)
                    cosine_progress = (1 - math.cos(math.pi * progress)) / 2.0
                    beta_eff = beta_start + (beta_target - beta_start) * cosine_progress
                else:  # "constant"
                    beta_eff = beta_target

            kl_target = CONFIG.get("kl_coef", 0.0)
            kl_warm = CONFIG.get("kl_warmup_epochs", 0)
            if kl_warm <= 0 or kl_target == 0.0:
                kl_eff = kl_target
            else:
                progress = min(1.0, (epoch_idx + 1) / kl_warm)
                kl_eff = kl_target * progress

            CONFIG["beta_current"] = beta_eff
            CONFIG["kl_current"] = kl_eff
            return beta_eff, kl_eff

        for epoch in range(CONFIG["num_epochs"]):
            # snapshot a parameter to check updates
            track_name, track_param = next(model.named_parameters())
            before_update = track_param.data.clone()
            beta_eff, kl_eff = update_schedules(epoch)
            # perform training and evaluation (scheduler stepped inside train() now)
            tr_loss, tr_metrics = train(model, iteration, ref_model, tokenizer, train_loader, optimizer, CONFIG["device"], CONFIG, scheduler=scheduler if use_scheduler else None)
            ev_loss = evaluate(model, iteration, ref_model, tokenizer, eval_loader, CONFIG["device"], CONFIG)
            # check parameter update magnitude
            after_update = dict(model.named_parameters())[track_name].data
            update_norm = torch.norm(after_update - before_update).item()
            print(f"[DEBUG] Parameter {track_name} update norm: {update_norm:.6f}")
            kl_mean = tr_metrics.get("kl_mean", 0.0)
            reward_summary = tr_metrics.get("reward_summary", {}) or {}
            # Adaptive temperature based on ESS band
            ess_val = reward_summary.get("ess_mean")
            if ess_val is not None:
                bs = CONFIG.get("batch_size", 8)
                if ess_val > 0.75 * bs:
                    CONFIG["reward_temperature"] = max(0.10, CONFIG["reward_temperature"] * 0.9)
                elif ess_val < 0.30 * bs:
                    CONFIG["reward_temperature"] = min(0.6, CONFIG["reward_temperature"] * 1.1)
            
            # REWARD COLLAPSE DETECTION
            reward_std_val = reward_summary.get("reward_std", 0.0)
            if reward_std_val < 1e-4:
                print(f"⚠️  [WARNING] REWARD COLLAPSE DETECTED at iter {iteration}, epoch {epoch+1}!")
                print(f"    Reward std = {reward_std_val:.6f} (threshold: 1e-4)")
                print(f"    ESS = {ess_val:.2f} (target: >4.0)")
                print(f"    Consider stopping this iteration or adjusting hyperparameters.")
                # Optionally trigger early stop for this iteration
                if epoch >= 3:  # Allow at least 3 epochs before stopping
                    print(f"    Early stopping triggered due to reward collapse.")
                    break
            
            print(
                f"[Iteration {iteration}] [Epoch {epoch+1}] Train: {tr_loss:.4f}, Eval: {ev_loss:.4f}, "
                f"KL: {kl_mean:.4f}, beta: {beta_eff:.4f} ({CONFIG['beta_schedule']}), kl_coef: {kl_eff:.4f}, "
                f"reward_std: {reward_std_val:.4f}"
            )
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": tr_loss,
                "eval_loss": ev_loss,
                "kl_mean": kl_mean,
                "beta": beta_eff,
                "kl_coef": kl_eff,
            }
            if reward_summary:
                epoch_record.update({
                    "reward_mean": reward_summary.get("reward_mean"),
                    "reward_std": reward_summary.get("reward_std"),
                    "reward_logit_min": reward_summary.get("logit_min"),
                    "reward_logit_max": reward_summary.get("logit_max"),
                    "ess_mean": reward_summary.get("ess_mean"),
                    "reward_temperature": CONFIG.get("reward_temperature"),
                })
            epoch_losses.append(epoch_record)
            
            # Early stopping check
            if ev_loss < (best_eval_loss - CONFIG["early_stopping_min_delta"]):
                best_eval_loss = ev_loss
                epochs_no_improve = 0
                # Save the best model of this iteration (unwrap DataParallel if needed)
                save_model = model.module if hasattr(model, 'module') else model
                save_model_and_tokenizer(save_model, tokenizer, base_output_dir=run_dir, iteration_num=iteration)
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                print(f"[INFO] Early stopping triggered after {epoch + 1} epochs due to no improvement in evaluation loss.")
                break
            
            # Scheduler is now stepped per optimizer update inside train()
            if use_scheduler:
                print(f"[DEBUG] Learning rate after epoch {epoch+1}: {scheduler.get_last_lr()[0]:.6f}")
            else:
                print(f"[DEBUG] LR (constant): {optimizer.param_groups[0]['lr']:.6f}")
        # save losses and checkpoint (unwrap DataParallel if needed)
        with open(os.path.join(metrics_dir, f"losses_iteration_{iteration}.json"), "w") as f:
            json.dump(epoch_losses, f, indent=2)
        save_model = model.module if hasattr(model, 'module') else model
        save_model_and_tokenizer(save_model, tokenizer, base_output_dir=run_dir, iteration_num=iteration)
            
    print(f"[INFO] Training complete. Outputs under '{run_dir}'")

# Safe collate function to avoid None entries causing default_collate errors
def safe_collate(batch):
    def is_valid(sample):
        if sample is None:
            return False
        if isinstance(sample, dict):
            return all(v is not None for v in sample.values())
        return True
    filtered = [b for b in batch if is_valid(b)]
    if not filtered:
        return None
    return default_collate(filtered)

# Ensure all DataLoaders without explicit collate_fn use safe_collate by default
torch_collate.default_collate = safe_collate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reward-weighted RL training across iterations")
    # iteration and data
    parser.add_argument("--iteration_num", type=int, default=1, help="Iteration number for training")
    parser.add_argument("--label", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--experiment_root", type=str, default="experiments", help="Base directory for experiment runs")
    parser.add_argument("--target_freq_path", type=str, required=True, help="Path to target frequencies JSON")
    # core hyperparameters (was CONFIG)
    parser.add_argument("--seed", type=int, default=1996)
    parser.add_argument("--beta", type=float, default=0.2, help="Inverse-temperature on the reference-relative log-ratio")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--optimizer_epsilon", type=float, default=1e-8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--split_percent", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Additional weight decay for regularization")
    parser.add_argument("--beta_schedule", type=str, default="constant", choices=["constant", "linear", "cosine"], help="Beta scheduling strategy")
    parser.add_argument("--kl_coef", type=float, default=0.01)
    parser.add_argument("--early_stopping_min_delta", type=float, default=1e-4)
    parser.add_argument("--beta_min", type=float, default=0.1, help="Starting beta value for warmup")
    parser.add_argument("--beta_warmup_epochs", type=int, default=3, help="Number of epochs to anneal beta from beta_min to beta")
    parser.add_argument("--kl_warmup_epochs", type=int, default=3, help="Number of epochs to ramp KL coefficient from 0 to kl_coef")
    parser.add_argument("--use_amp", action="store_true", default=True, help="Enable mixed precision training (default on)")
    parser.add_argument("--gradient_clip_norm", type=float, default=None, help="Gradient clipping norm (None to disable)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of steps to accumulate gradients")
    parser.add_argument("--kl_clip_value", type=float, default=None, help="KL clipping threshold to prevent divergence (None to disable)")
    parser.add_argument("--reward_temperature", type=float, default=0.3, help="Initial reward temperature for weight logits")
    parser.add_argument("--reward_norm_eps", type=float, default=1e-5, help="Epsilon for reward std normalization")
    parser.add_argument("--reward_clip_value", type=float, default=2.0, help="Clip value for normalized reward logits")
    parser.add_argument("--disable_length_filter", action="store_true", help="Allow training data at any length (override hard length window)")
    parser.add_argument("--length_filter_min", type=int, default=LENGTH_MIN, help="Minimum sequence length when filtering is active")
    parser.add_argument("--length_filter_max", type=int, default=LENGTH_MAX, help="Maximum sequence length when filtering is active (<=0 to disable upper bound)")
    # composition score params
    parser.add_argument("--comp_beta", type=float, default=20.0)
    parser.add_argument("--comp_epsilon", type=float, default=1e-12)
    parser.add_argument("--comp_clip", type=float, default=2.0)
    parser.add_argument("--comp_alpha", type=float, default=120.0)
    parser.add_argument("--comp_w_rms", type=float, default=1.0)
    parser.add_argument("--comp_w_softmax", type=float, default=1.0)
    parser.add_argument("--comp_zero_alpha", type=float, default=10.0)
    parser.add_argument("--comp_rel_boost", type=float, default=0.0, help="Relative-deviation boost factor (0=disabled). Amplifies loss terms proportional to their relative deviation from target.")
    parser.add_argument("--comp_rel_floor", type=float, default=0.005, help="Floor frequency for relative-deviation boost (prevents division by near-zero targets).")
    parser.add_argument("--composition_mode", type=str, default="differentiated", choices=["differentiated", "v2", "cosine", "global_dev", "l2"], help="Composition score function: differentiated (default), v2 absolute-deviation, cosine similarity, simple global-deviation baseline, or l2 (squared-deviation) baseline")
    parser.add_argument("--reward_comp_weight", type=float, default=None)
    parser.add_argument("--reward_solubility_weight", type=float, default=None)
    parser.add_argument("--reward_length_weight", type=float, default=None)
    parser.add_argument("--reward_digestibility_weight", type=float, default=None,
                        help="Digestibility reward weight (0=disabled, default). "
                             "Blends max_gap + CV evenness into final_reward.")
    parser.add_argument("--digestibility_comp_gate", type=float, default=None,
                        help="Reward config override: digestibility_comp_gate")
    parser.add_argument("--digestibility_comp_gate_sharpness", type=float, default=None,
                        help="Reward config override: digestibility_comp_gate_sharpness")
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
    parser.add_argument("--digestibility_evenness_share", type=float, default=None,
                        help="Split of digestibility_score toward evenness (0-1, default 0.5)")
    parser.add_argument("--length_min", type=float, default=None,
                        help="Length reward: lower bound (score 0 below this)")
    parser.add_argument("--length_peak_start", type=float, default=None,
                        help="Length reward: start of the score=1.0 plateau")
    parser.add_argument("--length_peak_end", type=float, default=None,
                        help="Length reward: end of the score=1.0 plateau")
    parser.add_argument("--length_max", type=float, default=None,
                        help="Length reward: upper bound (score 0 above this)")
    parser.add_argument("--digestibility_max_gap_filter", type=int, default=None,
                        help="Hard filter: drop sequences with max uncleavable gap > this value before reward weighting. "
                             "Default None = disabled.")
    parser.add_argument("--novelty_reference_fasta", type=str, default=None,
                        help="FASTA of a frozen reference pool (e.g. the already-selected diverse pool). "
                             "When set with --novelty_weight>0, generated sequences are rewarded for being "
                             "FAR from this pool (cross-run novelty). Default None = disabled.")
    parser.add_argument("--novelty_weight", type=float, default=0.0,
                        help="Soft novelty reward strength, in units of batch reward-std per unit novelty "
                             "(novelty = 1 - max identity to reference). 0 = disabled. Try ~0.15.")
    parser.add_argument("--novelty_min_coverage", type=float, default=0.5,
                        help="MMseqs coverage (cov-mode 1) for the novelty identity search. Default 0.5.")
    parser.add_argument("--essential_under_weight", type=float, default=None, help="Override essential AA under-representation penalty weight (default 3.0 from config)")
    parser.add_argument("--essential_over_weight", type=float, default=None, help="Override essential AA over-representation penalty weight (default 0.35 from config)")
    # dataset filtering schedule (configurable, reward-invariant)
    parser.add_argument("--filter_init_quantile_base", type=float, default=0.55, help="Base quantile for reward filtering at iteration 0")
    parser.add_argument("--filter_init_quantile_increment", type=float, default=0.05, help="Increment per iteration for initial quantile")
    parser.add_argument("--filter_init_quantile_cap", type=float, default=0.85, help="Upper cap for the initial quantile schedule")
    parser.add_argument("--filter_keep_min_frac", type=float, default=0.25, help="Ensure at least this fraction of sequences are kept after reward quantile filtering")
    parser.add_argument("--filter_min_keep_n", type=int, default=120, help="Ensure at least this many sequences are kept after filtering when available")
    parser.add_argument("--reinject_frac", type=float, default=0.20, help="Fraction of removed sequences to reinject for diversity (raised for more exploration)")
    parser.add_argument("--pulse_include_frac", type=float, default=0.25, help="Fraction of filtered dataset size to add from diversity pulse file (temporarily boosted)")
    parser.add_argument("--pulse_suffix", type=str, default="_pulse", help="Suffix used for diversity pulse FASTA files ('' to disable)")
    parser.add_argument("--permute_frac", type=float, default=0.0, help="Fraction of filtered dataset to add as composition-preserving permutations")
    parser.add_argument("--disable_dynamic_underrep", action="store_true", help="Disable dynamic underrepresented-AA reinforcement in dataset generation")
    parser.add_argument("--identity_threshold", type=float, default=0.85, help="Maximum allowed pairwise identity (>=1 disables filtering)")
    parser.add_argument("--identity_backend", type=str, default="mmseqs", choices=["simple", "mmseqs"], help="Backend used for identity filtering and logging")
    parser.add_argument("--mmseqs_min_seq_id", type=float, default=0.3, help="Minimum MMseqs2 identity (fraction) to keep in pairwise results")
    parser.add_argument("--mmseqs_min_coverage", type=float, default=0.6, help="Minimum per-sequence coverage threshold for MMseqs2 pairs")
    parser.add_argument("--mmseqs_threads", type=int, default=None, help="Number of threads for MMseqs2 self-search (None=autodetect)")

    args = parser.parse_args()
    main_label(args)
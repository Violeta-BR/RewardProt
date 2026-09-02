#!/usr/bin/env python
import argparse
import math
import os
from typing import List

import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
    TrainerCallback,
)

try:
    from transformers import EarlyStoppingCallback
except Exception:  # older versions
    from transformers.trainer_callback import EarlyStoppingCallback  # type: ignore
try:
    from transformers.trainer_utils import IntervalStrategy
except Exception:
    IntervalStrategy = None  # type: ignore

import json, time, datetime, socket
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import inspect


def read_fasta(fp: str) -> List[str]:
    seqs = []
    current = []
    with open(fp, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
            else:
                current.append(line)
        if current:
            seqs.append("".join(current))
    # Basic cleanup/filtering
    seqs = [s.replace(" ", "").replace("\t", "") for s in seqs]
    seqs = [s for s in seqs if len(s) >= 20]
    return seqs


def build_dataset(seqs: List[str], tokenizer, block_size: int) -> DatasetDict:
    # Per-sequence examples with explicit EOS; do not concatenate across sequences
    def tokenize_fn(ex):
        texts = [s + tokenizer.eos_token for s in ex["text"]]
        toks = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=block_size)
        # Do NOT add labels here; the DataCollatorForLanguageModeling (mlm=False) will clone input_ids into labels after padding
        return toks

    ds = Dataset.from_dict({"text": seqs})
    ds = ds.shuffle(seed=42)
    split = ds.train_test_split(test_size=max(1, int(0.1 * len(ds))))
    tok_train = split["train"].map(tokenize_fn, batched=True, remove_columns=["text"])  # dynamic padding by collator
    tok_eval = split["test"].map(tokenize_fn, batched=True, remove_columns=["text"])   # dynamic padding by collator
    return DatasetDict(train=tok_train, test=tok_eval)


def main():
    parser = argparse.ArgumentParser(description="Finetune ProtGPT2 on protein FASTA for next-token LM")
    parser.add_argument("--fasta_path", type=str, required=True, help="Path to FASTA file with protein sequences")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store checkpoints")
    parser.add_argument("--model_name", type=str, default="nferruz/ProtGPT2", help="HF model id or path")
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    # NEW: optional external run id
    parser.add_argument("--run_id", type=str, default=None, help="Run identifier; if not set, auto-generates from SLURM_JOB_ID or timestamp")
    # NEW: auto tuning of per-device batch size
    parser.add_argument("--auto_tune_batch", action="store_true", help="Probe the largest per-device batch size that fits GPU memory")
    # NEW flags for evaluation
    parser.add_argument("--eval_only", action="store_true", help="Only evaluate the model on the dataset without training")
    parser.add_argument("--baseline_model_name", type=str, default=None, help="Optional baseline model to evaluate before training for comparison")
    # NEW: early stopping and best model
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="Stop if eval metric doesn't improve for this many evals")
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0, help="Minimum improvement in eval metric to qualify as improvement")
    # NEW: length-based dataset filtering for short sequence specialization
    parser.add_argument("--min_len", type=int, default=0, help="Minimum sequence length to keep (0 disables lower bound)")
    parser.add_argument("--max_len", type=int, default=0, help="Maximum sequence length to keep (0 disables upper bound)")
    # NEW: optional length bucket conditioning tokens (prepended to each sequence)
    parser.add_argument("--add_length_bucket_tokens", action="store_true", help="Prepend a <LEN_xxx> token per sequence (bucketed) to enable controllable generation")
    parser.add_argument("--length_bucket_size", type=int, default=50, help="Size of length buckets for <LEN_> tokens (e.g. 50 -> 0-49,50-99,...)")
    args = parser.parse_args()

    # Force offline mode (compute nodes without internet)
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    # Experiment bookkeeping
    start_ts = time.time()
    start_iso = datetime.datetime.now().isoformat()
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    if args.run_id:
        run_id = args.run_id
    else:
        run_id = f"job_{job_id}" if job_id != "local" else datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")

    # Create per-run directory under provided output root
    os.makedirs(args.output_dir, exist_ok=True)
    run_dir = os.path.join(args.output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    # NEW: structured subfolders
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    metrics_dir = os.path.join(run_dir, "metrics")
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    set_seed(args.seed)

    # Helper: load tokenizer+model strictly from local files
    def load_local_tok_model(model_path: str):
        try:
            tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            # Ensure distinct PAD token and left padding for causal LM
            if tok.pad_token is None or tok.pad_token == tok.eos_token:
                tok.add_special_tokens({"pad_token": "<|pad|>"})
            tok.padding_side = 'left'
            mdl = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
            # Resize embeddings if tokenizer was expanded
            try:
                mdl.resize_token_embeddings(len(tok))
            except Exception:
                pass
            if getattr(mdl.config, "pad_token_id", None) is None or mdl.config.pad_token_id != tok.pad_token_id:
                mdl.config.pad_token_id = tok.pad_token_id
            return tok, mdl
        except Exception as e:
            raise OSError(
                f"Failed to load model/tokenizer locally from '{model_path}'. Ensure the path exists on the filesystem or run with internet to cache it. Original error: {e}"
            )

    # Load main model/tokenizer locally
    tokenizer, model = load_local_tok_model(args.model_name)

    # Build dataset
    seqs = read_fasta(args.fasta_path)
    if len(seqs) == 0:
        raise ValueError("No sequences read from FASTA.")

    # Apply length filtering if requested (max_len or min_len > 0)
    if args.min_len > 0 or args.max_len > 0:
        filtered = []
        for s in seqs:
            L = len(s)
            if args.min_len > 0 and L < args.min_len:
                continue
            if args.max_len > 0 and L > args.max_len:
                continue
            filtered.append(s)
        seqs = filtered
        if len(seqs) == 0:
            raise ValueError("All sequences filtered out by length constraints.")

    # Optionally add length bucket tokens for controllable generation of shorter sequences
    if args.add_length_bucket_tokens:
        bucket_size = max(1, args.length_bucket_size)
        bucket_tokens = set()
        bucketed_seqs = []
        for s in seqs:
            b = (len(s) // bucket_size) * bucket_size  # bucket lower bound
            token = f"<LEN_{b:04d}>"  # zero-padded for stable sorting
            bucket_tokens.add(token)
            bucketed_seqs.append(token + s)  # prepend token (no space)
        # Register new special tokens (avoid duplicates)
        new_tokens = [t for t in bucket_tokens if t not in tokenizer.get_vocab()]
        if new_tokens:
            tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
            try:
                model.resize_token_embeddings(len(tokenizer))
            except Exception:
                pass
        seqs = bucketed_seqs

    dsd = build_dataset(seqs, tokenizer, args.block_size)

    # Mixed precision choice
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Optional: auto-tune batch size per device by probing a forward+backward pass
    tuned_batch = args.batch_size
    if args.auto_tune_batch:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            seq_len = args.block_size
            test_ids = torch.full((1, seq_len), fill_value=tokenizer.eos_token_id or 0, dtype=torch.long, device=device)
            max_try = 1
            while True:
                try:
                    for _ in range(2):
                        input_ids = test_ids.expand(max_try, -1)
                        labels = input_ids.clone()
                        outputs = model(input_ids=input_ids, labels=labels)
                        loss = outputs.loss
                        loss.backward()
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    max_try *= 2
                    if max_try > 2048:
                        break
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        max_try = max(1, max_try // 2)
                        break
                    else:
                        raise
            # Add safety margin: divide by 2
            safe_batch = max(1, max_try // 2)
            tuned_batch = max(1, min(safe_batch, 64))
            print(f"[AUTO-TUNE] Selected per-device batch_size={tuned_batch} for block_size={args.block_size} (fwd+bwd, safety margin)")
        except Exception as e:
            print(f"[AUTO-TUNE] Skipped due to error: {e}")
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()

    # Determine logging frequency (we evaluate per-epoch to ensure eval points)
    try:
        world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count() or 1))
        num_samples = len(dsd["train"])  # HF Dataset supports len()
        mini_batches_per_epoch_est = max(1, math.ceil(num_samples / (tuned_batch * max(1, world_size))))
        optimizer_steps_per_epoch_est = max(1, math.ceil(mini_batches_per_epoch_est / max(1, args.grad_accum)))
        dynamic_logging_steps = max(1, optimizer_steps_per_epoch_est // 5)
    except Exception:
        dynamic_logging_steps = 1

    # Track whether early stopping is effectively enabled
    early_stop_enabled = False

    # Use the per-run directory for trainer outputs
    try:
        training_args = TrainingArguments(
            output_dir=checkpoints_dir,
            overwrite_output_dir=True,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=tuned_batch,
            per_device_eval_batch_size=max(1, tuned_batch),
            gradient_accumulation_steps=args.grad_accum,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="steps",
            logging_steps=dynamic_logging_steps,
            logging_first_step=True,
            learning_rate=args.lr,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            lr_scheduler_type="cosine",
            report_to=["none"],
            bf16=bf16,
            fp16=fp16,
            gradient_checkpointing=True,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
    except TypeError:
        # Fallback for older Transformers versions: do not pass evaluation_strategy/save_strategy
        training_args = TrainingArguments(
            output_dir=checkpoints_dir,
            overwrite_output_dir=True,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=tuned_batch,
            per_device_eval_batch_size=max(1, tuned_batch),
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            logging_steps=dynamic_logging_steps,
            save_steps=max(1, dynamic_logging_steps),
            fp16=fp16,
        )
        # Best-model tracking when supported
        try:
            if hasattr(training_args, "metric_for_best_model"):
                training_args.metric_for_best_model = "eval_loss"
            if hasattr(training_args, "greater_is_better"):
                training_args.greater_is_better = False
            if hasattr(training_args, "load_best_model_at_end"):
                training_args.load_best_model_at_end = True
        except Exception:
            pass

    # Ensure evaluation is enabled (for very old versions)
    try:
        def _ensure_epoch_strategy(obj, attr_name):
            if not hasattr(obj, attr_name):
                return
            current = getattr(obj, attr_name)
            try:
                # Handle IntervalStrategy enums when available
                if IntervalStrategy is not None and isinstance(current, IntervalStrategy):
                    if current == IntervalStrategy.NO:
                        setattr(obj, attr_name, IntervalStrategy.EPOCH)
                        return
                    return
            except Exception:
                pass
            # Fallback for string/None values
            current_str = str(current).lower() if current is not None else ""
            if current is None or current_str in {"no", "none", "", "intervalstrategy.no"}:
                setattr(obj, attr_name, "epoch")

        _ensure_epoch_strategy(training_args, "evaluation_strategy")
        _ensure_epoch_strategy(training_args, "eval_strategy")
    except Exception:
        pass

    # Instantiate Trainer with forward-compatible processing_class/tokenizer handling
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "data_collator": collator,
        "train_dataset": dsd["train"],
        "eval_dataset": dsd["test"],
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    # Ensure eval metrics are pushed into log history on every evaluation
    class EvalLoggerCallback(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            try:
                if metrics and metrics.get("eval_loss") is not None:
                    state.log_history.append({
                        "eval_loss": metrics["eval_loss"],
                        "epoch": state.epoch,
                        "step": state.global_step,
                    })
            except Exception:
                pass

    # Force evaluation at end of each epoch (covers older HF versions)
    class ForceEvalEachEpoch(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            try:
                control.should_evaluate = True
            except Exception:
                pass
            return control

    trainer.add_callback(EvalLoggerCallback())
    trainer.add_callback(ForceEvalEachEpoch())

    # Add EarlyStopping only if evaluation is active and supported
    try:
        strat = None
        if hasattr(training_args, "evaluation_strategy"):
            strat = getattr(training_args, "evaluation_strategy")
        elif hasattr(training_args, "eval_strategy"):
            strat = getattr(training_args, "eval_strategy")
        eval_active = False
        if strat is not None:
            eval_active = str(strat) != "no"
        supports_best = (
            hasattr(training_args, "metric_for_best_model")
            and getattr(training_args, "metric_for_best_model", None)
            and hasattr(training_args, "load_best_model_at_end")
            and bool(getattr(training_args, "load_best_model_at_end", False))
        )
        if eval_active and supports_best:
            trainer.add_callback(
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stopping_patience,
                    early_stopping_threshold=args.early_stopping_min_delta,
                )
            )
            early_stop_enabled = True
        else:
            print("[EARLY-STOP] Disabled (no evaluation strategy or best-model tracking unsupported).")
    except Exception as e:
        print(f"[EARLY-STOP] Skipped due to error: {e}")

    # Save config snapshot
    config = {
        "run_id": run_id,
        "job_id": job_id,
        "hostname": socket.gethostname(),
        "started_at": start_iso,
        "model_name": args.model_name,
        "fasta_path": args.fasta_path,
        "training": {
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "block_size": args.block_size,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
    }
    # Add auto-tune results
    config["auto_tune"] = {"enabled": bool(args.auto_tune_batch), "per_device_batch_size": tuned_batch}
    # Record length filtering + buckets
    config["length_control"] = {
        "min_len": args.min_len,
        "max_len": args.max_len,
        "add_length_bucket_tokens": bool(args.add_length_bucket_tokens),
        "length_bucket_size": args.length_bucket_size if args.add_length_bucket_tokens else None,
    }
    with open(os.path.join(metrics_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Helper to run evaluation on a given model/tokenizer locally
    def run_eval(model_name: str, tag: str):
        try:
            btok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            if btok.pad_token is None:
                btok.pad_token = btok.eos_token
            bmodel = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
            if getattr(bmodel.config, "pad_token_id", None) is None:
                bmodel.config.pad_token_id = btok.pad_token_id
        except Exception as e:
            print(f"[BASELINE] Skipping '{tag}' eval; model not available offline: {e}")
            return {"skipped": True, "reason": "not_available_offline", "model": model_name}
        bdsd = build_dataset(seqs, btok, args.block_size)
        bcoll = DataCollatorForLanguageModeling(tokenizer=btok, mlm=False)
        try:
            bargs = TrainingArguments(output_dir=os.path.join(checkpoints_dir, f"tmp_{tag}"), per_device_eval_batch_size=max(1, args.batch_size), report_to=["none"], fp16=torch.cuda.is_available())
        except TypeError:
            bargs = TrainingArguments(output_dir=os.path.join(checkpoints_dir, f"tmp_{tag}"), per_device_eval_batch_size=max(1, args.batch_size), fp16=torch.cuda.is_available())
        btrainer = Trainer(model=bmodel, args=bargs, data_collator=bcoll, eval_dataset=bdsd["test"])
        m = btrainer.evaluate()
        if "eval_loss" in m:
            try:
                m["perplexity"] = float(math.exp(m["eval_loss"]))
            except OverflowError:
                m["perplexity"] = float("inf")
        with open(os.path.join(metrics_dir, f"{tag}_eval.json"), "w") as f:
            json.dump(m, f, indent=2)
        return m

    # Optional: evaluate baseline model before training
    baseline_metrics = None
    if args.baseline_model_name:
        print(f"[BASELINE] Evaluating baseline model: {args.baseline_model_name}")
        baseline_metrics = run_eval(args.baseline_model_name, "baseline")

    # If eval-only, just evaluate current model and exit
    if args.eval_only:
        print("[EVAL-ONLY] Evaluating provided model without training...")
        cur_metrics = run_eval(args.model_name, "eval_only")
        summary = {"run_id": run_id, "mode": "eval_only", "eval_metrics": cur_metrics, "baseline_metrics": baseline_metrics}
        with open(os.path.join(metrics_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        return

    trainer.train()

    # Explicitly save the final model to ensure all weights (incl. lm_head) are present.
    # This is crucial because load_best_model_at_end can leave the model in a state
    # with missing keys, which this call corrects before the analysis step.
    final_dir = os.path.join(checkpoints_dir, "final")
    trainer.save_model(final_dir)

    metrics = trainer.evaluate()
    if "eval_loss" in metrics:
        try:
            metrics["perplexity"] = float(math.exp(metrics["eval_loss"]))
        except OverflowError:
            metrics["perplexity"] = float("inf")

    # Persist trainer logs
    log_hist = trainer.state.log_history
    # If no eval points were logged, append the final eval metrics for plotting
    if not any("eval_loss" in x for x in log_hist) and metrics.get("eval_loss") is not None:
        log_hist.append({"eval_loss": metrics.get("eval_loss"), "epoch": args.epochs, "step": trainer.state.global_step})
    with open(os.path.join(metrics_dir, "loss_history.json"), "w") as f:
        json.dump(log_hist, f, indent=2)

    # Plot train/eval loss curves by epoch when available
    try:
        # Prefer epoch on x-axis; fall back to step
        x_train = []
        y_train = []
        x_eval = []
        y_eval = []
        for rec in log_hist:
            if "loss" in rec:
                x_train.append(rec.get("epoch", rec.get("step", 0)))
                y_train.append(rec["loss"])
            if "eval_loss" in rec and rec.get("eval_loss") is not None:
                x_eval.append(rec.get("epoch", rec.get("step", 0)))
                y_eval.append(rec["eval_loss"])
        plt.figure(figsize=(8,5))
        if x_train:
            plt.plot(x_train, y_train, label="Train Loss", marker="o")
        if x_eval:
            plt.plot(x_eval, y_eval, "--", label="Eval Loss", marker="o")
        plt.xlabel("Epoch" if any("epoch" in r for r in log_hist) else "Step")
        plt.ylabel("Loss")
        plt.title("Training/Evaluation Loss")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "loss_curve.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] Failed to plot loss curves: {e}")

    # Save metrics and model
    trainer.save_metrics("eval", metrics)
    with open(os.path.join(metrics_dir, "eval_results.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    trainer.save_state()
    # Save final/best model
    final_dir = os.path.join(checkpoints_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    # Print steps/epoch estimate (account for grad_accum and world size)
    try:
        world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count() or 1))
        num_samples = len(dsd["train"])  # HF Dataset supports len()
        mini_batches_per_epoch = math.ceil(num_samples / (tuned_batch * max(1, world_size)))
        optimizer_steps_per_epoch = math.ceil(mini_batches_per_epoch / max(1, args.grad_accum))
        print(
            f"[INFO] Epoch sizes: mini-batches={mini_batches_per_epoch}, optimizer-steps={optimizer_steps_per_epoch} | "
            f"per_device_batch={tuned_batch}, grad_accum={args.grad_accum}, world_size={world_size}, "
            f"logging_steps={dynamic_logging_steps}, eval_steps={dynamic_logging_steps}"
        )
    except Exception:
        mini_batches_per_epoch = None
        optimizer_steps_per_epoch = None

    # Write summary with elapsed time
    end_ts = time.time()
    end_iso = datetime.datetime.now().isoformat()
    elapsed = int(end_ts - start_ts)
    summary = {
        "run_id": run_id,
        "ended_at": end_iso,
        "elapsed_seconds": elapsed,
        "eval_metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "epoch_sizes": {
            "mini_batches_per_epoch": mini_batches_per_epoch,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "per_device_batch_size": tuned_batch,
            "grad_accum": args.grad_accum,
            "world_size": int(os.environ.get("WORLD_SIZE", torch.cuda.device_count() or 1)),
        },
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "best_metric": getattr(trainer.state, "best_metric", None),
        "early_stopping": {
            "enabled": early_stop_enabled,
            "patience": args.early_stopping_patience,
            "min_delta": args.early_stopping_min_delta,
        },
    }
    with open(os.path.join(metrics_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

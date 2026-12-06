#!/usr/bin/env python
# ProtGPT3-10B LoRA fine-tuning (domain-adaptive)
# Key differences vs train_progen2.py:
#   - LoRA via PEFT (10B full-FT needs ~120 GB optimizer; LoRA fits in 1 H100)
#   - BF16 loaded at model load time (torch_dtype=bfloat16)
#   - Direction token "1" prepended after BOS: [BOS, "1", aa1, ..., EOS]
#   - trust_remote_code=True required for custom MoE architecture
#   - Adapters merged into base model before final save (eval/RL use merged model)
import argparse
import math
import os
import re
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
except Exception:
    from transformers.trainer_callback import EarlyStoppingCallback  # type: ignore
try:
    from transformers.trainer_utils import IntervalStrategy
except Exception:
    IntervalStrategy = None  # type: ignore

from peft import LoraConfig, get_peft_model, TaskType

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
    seqs = [s.replace(" ", "").replace("\t", "") for s in seqs]
    seqs = [s for s in seqs if len(s) >= 20]
    return seqs


def build_dataset(seqs: List[str], tokenizer, block_size: int) -> DatasetDict:
    # ProtGPT3 training format: <BOS>"1"<SEQUENCE><EOS>
    # "1" = N-to-C direction token. BOS is added automatically (add_bos_token=True).
    # EOS appended manually since add_eos_token=False in tokenizer config.
    def tokenize_fn(ex):
        eos = tokenizer.eos_token or ""
        if getattr(tokenizer, "add_bos_token", False):
            texts = ["1" + s + eos for s in ex["text"]]
            toks = tokenizer(texts, add_special_tokens=True, truncation=True, max_length=block_size)
        else:
            bos = tokenizer.bos_token or ""
            texts = [bos + "1" + s + eos for s in ex["text"]]
            toks = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=block_size)
        return toks

    ds = Dataset.from_dict({"text": seqs})
    ds = ds.shuffle(seed=42)
    split = ds.train_test_split(test_size=max(1, int(0.1 * len(ds))))
    tok_train = split["train"].map(tokenize_fn, batched=True, remove_columns=["text"])
    tok_eval  = split["test"].map(tokenize_fn,  batched=True, remove_columns=["text"])
    return DatasetDict(train=tok_train, test=tok_eval)


def get_lora_target_modules(model) -> List[str]:
    """Auto-detect linear projection module names for LoRA targeting."""
    patterns = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "w1", "w2", "w3",
    }
    found = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        part = name.split(".")[-1]
        if part in patterns:
            found.add(part)

    if not found:
        # Fallback: all Linear layers except embedding/head
        exclude = {"lm_head", "embed_tokens", "wte", "wpe"}
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                part = name.split(".")[-1]
                if part not in exclude:
                    found.add(part)

    result = sorted(found) or ["q_proj", "v_proj"]
    print(f"[LORA] Target modules: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune ProtGPT3-10B on protein FASTA")
    parser.add_argument("--fasta_path",  type=str, required=True)
    parser.add_argument("--output_dir",  type=str, required=True)
    parser.add_argument("--model_name",  type=str, required=True,
                        help="Local directory holding the ProtGPT3 base weights")
    parser.add_argument("--block_size",  type=int, default=512)
    parser.add_argument("--epochs",      type=int, default=40)
    parser.add_argument("--lr",          type=float, default=2e-4,
                        help="LoRA learning rate (typically 1e-4 – 2e-4)")
    parser.add_argument("--batch_size",  type=int, default=2)
    parser.add_argument("--grad_accum",  type=int, default=16)
    parser.add_argument("--warmup_ratio",type=float, default=0.03)
    parser.add_argument("--weight_decay",type=float, default=0.01)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--run_id",      type=str, default=None)
    parser.add_argument("--early_stopping_patience",  type=int,   default=7)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.001)
    parser.add_argument("--min_len",     type=int, default=0)
    parser.add_argument("--max_len",     type=int, default=0)
    parser.add_argument("--lora_r",      type=int, default=16)
    parser.add_argument("--lora_alpha",  type=int, default=32)
    parser.add_argument("--lora_dropout",type=float, default=0.05)
    args = parser.parse_args()

    os.environ.setdefault("HF_MODULES_CACHE", f"/tmp/hf_modules_{os.getpid()}")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    start_ts  = time.time()
    start_iso = datetime.datetime.now().isoformat()
    job_id    = os.environ.get("SLURM_JOB_ID", "local")
    if args.run_id:
        run_id = args.run_id
    else:
        run_id = f"job_{job_id}" if job_id != "local" else datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")

    os.makedirs(args.output_dir, exist_ok=True)
    run_dir         = os.path.join(args.output_dir, run_id)
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    metrics_dir     = os.path.join(run_dir, "metrics")
    plots_dir       = os.path.join(run_dir, "plots")
    for d in [run_dir, checkpoints_dir, metrics_dir, plots_dir]:
        os.makedirs(d, exist_ok=True)

    set_seed(args.seed)

    print(f"[LOAD] Loading ProtGPT3 tokenizer from {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, local_files_only=True, trust_remote_code=True)
    # ProtGPT3 tokenizer config: add_bos_token=True, add_eos_token=False, padding_side=left
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    print(f"[LOAD] Loading ProtGPT3-10B base model in BF16 from {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    if getattr(model.config, "pad_token_id", None) != tokenizer.pad_token_id:
        model.config.pad_token_id = tokenizer.pad_token_id

    # Gradient checkpointing needs input grads before LoRA wrapping
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_target_modules = get_lora_target_modules(model)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    seqs = read_fasta(args.fasta_path)
    if not seqs:
        raise ValueError("No sequences read from FASTA.")
    if args.min_len > 0 or args.max_len > 0:
        seqs = [s for s in seqs
                if (args.min_len <= 0 or len(s) >= args.min_len)
                and (args.max_len <= 0 or len(s) <= args.max_len)]
        if not seqs:
            raise ValueError("All sequences filtered out by length constraints.")

    dsd = build_dataset(seqs, tokenizer, args.block_size)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    try:
        world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count() or 1))
        num_samples = len(dsd["train"])
        mini_batches_per_epoch_est = max(1, math.ceil(
            num_samples / (args.batch_size * max(1, world_size))))
        optimizer_steps_per_epoch_est = max(1, math.ceil(
            mini_batches_per_epoch_est / max(1, args.grad_accum)))
        dynamic_logging_steps = max(1, optimizer_steps_per_epoch_est // 5)
    except Exception:
        dynamic_logging_steps = 1

    early_stop_enabled = False

    # transformers 4.47+ renamed evaluation_strategy → eval_strategy; try new name first.
    _ta_kwargs = dict(
        output_dir=checkpoints_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size),
        gradient_accumulation_steps=args.grad_accum,
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=dynamic_logging_steps,
        logging_first_step=True,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        report_to=["none"],
        bf16=True,
        fp16=False,
        gradient_checkpointing=False,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    try:
        training_args = TrainingArguments(eval_strategy="epoch", **_ta_kwargs)
    except TypeError:
        try:
            training_args = TrainingArguments(evaluation_strategy="epoch", **_ta_kwargs)
        except TypeError:
            training_args = TrainingArguments(
                output_dir=checkpoints_dir,
                overwrite_output_dir=True,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=max(1, args.batch_size),
                gradient_accumulation_steps=args.grad_accum,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
            logging_steps=dynamic_logging_steps,
            save_steps=max(1, dynamic_logging_steps),
            bf16=True,
        )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "data_collator": collator,
        "train_dataset": dsd["train"],
        "eval_dataset":  dsd["test"],
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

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

    class ForceEvalEachEpoch(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            try:
                control.should_evaluate = True
            except Exception:
                pass
            return control

    class PeftCheckpointCleanup(TrainerCallback):
        """PEFT doesn't honour save_total_limit; this callback does it manually."""
        def on_save(self, args, state, control, **kwargs):
            try:
                import glob, shutil
                limit = args.save_total_limit
                if not limit or limit <= 0:
                    return
                ckpt_dir = args.output_dir
                all_ckpts = sorted(
                    glob.glob(os.path.join(ckpt_dir, "checkpoint-*")),
                    key=lambda p: int(p.rsplit("-", 1)[-1]),
                )
                best = getattr(state, "best_model_checkpoint", None)
                to_keep = set()
                if best:
                    to_keep.add(os.path.abspath(best))
                # Keep the most recent `limit` checkpoints + the best
                for ckpt in all_ckpts[-limit:]:
                    to_keep.add(os.path.abspath(ckpt))
                for ckpt in all_ckpts:
                    if os.path.abspath(ckpt) not in to_keep:
                        shutil.rmtree(ckpt, ignore_errors=True)
            except Exception:
                pass

    trainer.add_callback(EvalLoggerCallback())
    trainer.add_callback(ForceEvalEachEpoch())
    trainer.add_callback(PeftCheckpointCleanup())

    try:
        strat = getattr(training_args, "evaluation_strategy",
                        getattr(training_args, "eval_strategy", None))
        eval_active = strat is not None and str(strat) != "no"
        supports_best = (
            getattr(training_args, "metric_for_best_model", None)
            and bool(getattr(training_args, "load_best_model_at_end", False))
        )
        if eval_active and supports_best:
            trainer.add_callback(EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_min_delta,
            ))
            early_stop_enabled = True
    except Exception as e:
        print(f"[EARLY-STOP] Skipped: {e}")

    config = {
        "run_id": run_id, "job_id": job_id, "hostname": socket.gethostname(),
        "started_at": start_iso, "model_name": args.model_name,
        "fasta_path": args.fasta_path,
        "training": {
            "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
            "grad_accum": args.grad_accum, "block_size": args.block_size,
            "warmup_ratio": args.warmup_ratio, "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "lora": {
            "r": args.lora_r, "alpha": args.lora_alpha,
            "dropout": args.lora_dropout, "target_modules": lora_target_modules,
        },
    }
    with open(os.path.join(metrics_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    trainer.train()

    # Merge LoRA adapters into the base model and save the full model.
    # This produces a standard AutoModelForCausalLM directory usable by eval and RL scripts.
    final_dir = os.path.join(checkpoints_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    print("[MERGE] Merging LoRA adapters into base model...")
    merged_model = trainer.model.merge_and_unload()
    # Only the main process writes; under DDP every rank would otherwise race on final_dir.
    if trainer.is_world_process_zero():
        merged_model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"[SAVE] Merged model saved to: {final_dir}")
    trainer.accelerator.wait_for_everyone()

    metrics = trainer.evaluate()
    if "eval_loss" in metrics:
        try:
            metrics["perplexity"] = float(math.exp(metrics["eval_loss"]))
        except OverflowError:
            metrics["perplexity"] = float("inf")

    log_hist = trainer.state.log_history
    if not any("eval_loss" in x for x in log_hist) and metrics.get("eval_loss") is not None:
        log_hist.append({"eval_loss": metrics["eval_loss"], "epoch": args.epochs,
                         "step": trainer.state.global_step})
    with open(os.path.join(metrics_dir, "loss_history.json"), "w") as f:
        json.dump(log_hist, f, indent=2)

    try:
        x_train, y_train, x_eval, y_eval = [], [], [], []
        for rec in log_hist:
            if "loss" in rec:
                x_train.append(rec.get("epoch", rec.get("step", 0)))
                y_train.append(rec["loss"])
            if "eval_loss" in rec and rec.get("eval_loss") is not None:
                x_eval.append(rec.get("epoch", rec.get("step", 0)))
                y_eval.append(rec["eval_loss"])
        plt.figure(figsize=(8, 5))
        if x_train:
            plt.plot(x_train, y_train, label="Train Loss", marker="o")
        if x_eval:
            plt.plot(x_eval, y_eval, "--", label="Eval Loss", marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("ProtGPT3-10B LoRA Finetuning Loss")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "loss_curve.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] Failed to plot: {e}")

    trainer.save_metrics("eval", metrics)
    with open(os.path.join(metrics_dir, "eval_results.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    trainer.save_state()

    end_ts  = time.time()
    end_iso = datetime.datetime.now().isoformat()
    elapsed = int(end_ts - start_ts)
    summary = {
        "run_id": run_id, "ended_at": end_iso, "elapsed_seconds": elapsed,
        "eval_metrics": metrics,
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "best_metric": getattr(trainer.state, "best_metric", None),
        "early_stopping": {
            "enabled": early_stop_enabled,
            "patience": args.early_stopping_patience,
            "min_delta": args.early_stopping_min_delta,
        },
        "lora": config["lora"],
        "merged_model_path": final_dir,
    }
    with open(os.path.join(metrics_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Finetuning complete. run_id={run_id}, elapsed={elapsed}s")
    print(f"[DONE] Merged model: {final_dir}")


if __name__ == "__main__":
    main()

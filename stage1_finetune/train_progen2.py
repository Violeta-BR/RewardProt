#!/usr/bin/env python
# ProGen2 adaptation of train_protgpt2.py
# Key changes vs ProtGPT2:
#   - trust_remote_code=True for custom ProGen2 architecture
#   - BOS token prepended during training: 1+SEQ+2 format
#   - HF_MODULES_CACHE set per-process to avoid stale trust_remote_code cache
#   - Optional LoRA fine-tuning via --use_lora to prevent mode collapse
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
except Exception:
    from transformers.trainer_callback import EarlyStoppingCallback  # type: ignore
try:
    from transformers.trainer_utils import IntervalStrategy
except Exception:
    IntervalStrategy = None  # type: ignore

try:
    from peft import LoraConfig, get_peft_model, TaskType
    _PEFT_AVAILABLE = True
except ImportError:
    _PEFT_AVAILABLE = False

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
    # ProGen2 training format: <bos>1SEQUENCE<eos>
    # bos_token = "<|bos|>" (id=1), "1" = direction token N-to-C (id=3), eos_token = "<|eos|>" (id=2)
    # Direction token "1" is required: base ProGen2 only generates from [BOS, direction] prefix.
    def tokenize_fn(ex):
        texts = [tokenizer.bos_token + "1" + s + tokenizer.eos_token for s in ex["text"]]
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
        "qkv_proj", "out_proj", "fc_in", "fc_out",
    }
    found = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        part = name.split(".")[-1]
        if part in patterns:
            found.add(part)

    if not found:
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
    parser = argparse.ArgumentParser(description="Finetune ProGen2 on protein FASTA for next-token LM")
    parser.add_argument("--fasta_path",  type=str, required=True)
    parser.add_argument("--output_dir",  type=str, required=True)
    parser.add_argument("--model_name",  type=str, required=True,
                        help="Local ProGen2 directory in Hugging Face format")
    parser.add_argument("--block_size",  type=int, default=512)
    parser.add_argument("--epochs",      type=int, default=3)
    parser.add_argument("--lr",          type=float, default=5e-5)
    parser.add_argument("--batch_size",  type=int, default=2)
    parser.add_argument("--grad_accum",  type=int, default=8)
    parser.add_argument("--warmup_ratio",type=float, default=0.03)
    parser.add_argument("--weight_decay",type=float, default=0.01)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--run_id",      type=str, default=None)
    parser.add_argument("--auto_tune_batch",   action="store_true")
    parser.add_argument("--eval_only",         action="store_true")
    parser.add_argument("--baseline_model_name", type=str, default=None)
    parser.add_argument("--early_stopping_patience",  type=int,   default=3)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--min_len", type=int, default=0)
    parser.add_argument("--max_len", type=int, default=0)
    parser.add_argument("--use_lora", action="store_true",
                        help="Use LoRA fine-tuning instead of full fine-tuning")
    parser.add_argument("--lora_r",      type=int,   default=16)
    parser.add_argument("--lora_alpha",  type=int,   default=32)
    parser.add_argument("--lora_dropout",type=float, default=0.05)
    args = parser.parse_args()

    # Per-process HF module cache to avoid stale trust_remote_code issues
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
    run_dir       = os.path.join(args.output_dir, run_id)
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    metrics_dir   = os.path.join(run_dir, "metrics")
    plots_dir     = os.path.join(run_dir, "plots")
    for d in [run_dir, checkpoints_dir, metrics_dir, plots_dir]:
        os.makedirs(d, exist_ok=True)

    set_seed(args.seed)

    def load_local_tok_model(model_path: str):
        try:
            tok = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True)
            # ProGen2 already has pad_token=<|pad|> != eos_token=<|eos|>; no resize needed.
            # Do NOT call resize_token_embeddings: ProGen2's get_output_embeddings() returns None,
            # so resize only shrinks wte while lm_head stays at vocab_size=51200, corrupting the
            # checkpoint. The 30 AA token IDs are a valid subset of the 51200-token vocabulary.
            if tok.pad_token is None or tok.pad_token == tok.eos_token:
                tok.add_special_tokens({"pad_token": "<|pad|>"})
            tok.padding_side = "left"
            mdl = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=True)
            if getattr(mdl.config, "pad_token_id", None) != tok.pad_token_id:
                mdl.config.pad_token_id = tok.pad_token_id
            return tok, mdl
        except Exception as e:
            raise OSError(
                f"Failed to load ProGen2 model from '{model_path}'. "
                f"Ensure the path is correct and progen2_hf is properly set up. Error: {e}"
            )

    tokenizer, model = load_local_tok_model(args.model_name)

    lora_target_modules = None
    if args.use_lora:
        if not _PEFT_AVAILABLE:
            raise ImportError("peft is required for --use_lora. Install it with: pip install peft")
        # ProGen2 does not support gradient checkpointing; skip those calls.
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

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    tuned_batch = args.batch_size
    if args.auto_tune_batch:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            seq_len  = args.block_size
            test_ids = torch.full((1, seq_len), fill_value=tokenizer.eos_token_id or 0,
                                  dtype=torch.long, device=device)
            max_try = 1
            while True:
                try:
                    for _ in range(2):
                        input_ids = test_ids.expand(max_try, -1)
                        labels    = input_ids.clone()
                        outputs   = model(input_ids=input_ids, labels=labels)
                        outputs.loss.backward()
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
            tuned_batch = max(1, min(max_try // 2, 64))
            print(f"[AUTO-TUNE] Selected per-device batch_size={tuned_batch}")
        except Exception as e:
            print(f"[AUTO-TUNE] Skipped: {e}")
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()

    try:
        world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count() or 1))
        num_samples = len(dsd["train"])
        mini_batches_per_epoch_est = max(1, math.ceil(
            num_samples / (tuned_batch * max(1, world_size))))
        optimizer_steps_per_epoch_est = max(1, math.ceil(
            mini_batches_per_epoch_est / max(1, args.grad_accum)))
        dynamic_logging_steps = max(1, optimizer_steps_per_epoch_est // 5)
    except Exception:
        dynamic_logging_steps = 1

    early_stop_enabled = False

    # KNOWN ISSUE: transformers >= 4.46 rejects `evaluation_strategy`, so on current
    # versions this first call raises TypeError and the minimal fallback below is used
    # instead: fp32 (fp16 is only set when bf16 is unsupported), linear LR decay with no
    # warmup, a checkpoint every `logging_steps`, no save_total_limit, and no restore of
    # the best checkpoint. _ensure_epoch_strategy then turns per-epoch evaluation back on,
    # so ManualEarlyStopping still works. The final model is the LAST epoch, not the best.
    # Our published ProGen2 fine-tune was trained under this fallback; the code is left
    # as it ran so that run can be reproduced. See README.md.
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
            gradient_checkpointing=False,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )
    except TypeError:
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

    try:
        def _ensure_epoch_strategy(obj, attr_name):
            if not hasattr(obj, attr_name):
                return
            current = getattr(obj, attr_name)
            try:
                if IntervalStrategy is not None and isinstance(current, IntervalStrategy):
                    if current == IntervalStrategy.NO:
                        setattr(obj, attr_name, IntervalStrategy.EPOCH)
                    return
            except Exception:
                pass
            current_str = str(current).lower() if current is not None else ""
            if current is None or current_str in {"no", "none", "", "intervalstrategy.no"}:
                setattr(obj, attr_name, "epoch")

        _ensure_epoch_strategy(training_args, "evaluation_strategy")
        _ensure_epoch_strategy(training_args, "eval_strategy")
    except Exception:
        pass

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

    class ManualEarlyStopping(TrainerCallback):
        """Self-contained early stopping that doesn't rely on Trainer's best_metric tracking.
        Required because PEFT/LoRA adapters don't support load_best_model_at_end,
        which causes EarlyStoppingCallback's state.best_metric to stay None."""
        def __init__(self, patience, min_delta):
            self.patience = patience
            self.min_delta = min_delta
            self.best_loss = float("inf")
            self.wait = 0

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics or metrics.get("eval_loss") is None:
                return
            loss = metrics["eval_loss"]
            if loss < self.best_loss - self.min_delta:
                self.best_loss = loss
                self.wait = 0
                print(f"[EARLY-STOP] New best eval_loss={loss:.4f} at epoch {state.epoch:.0f}")
            else:
                self.wait += 1
                print(f"[EARLY-STOP] No improvement ({self.wait}/{self.patience}). "
                      f"best={self.best_loss:.4f} current={loss:.4f}")
                if self.wait >= self.patience:
                    print(f"[EARLY-STOP] Stopping after {self.patience} epochs without improvement.")
                    control.should_training_stop = True

    trainer.add_callback(EvalLoggerCallback())
    trainer.add_callback(ForceEvalEachEpoch())

    try:
        trainer.add_callback(ManualEarlyStopping(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
        ))
        early_stop_enabled = True
        print(f"[EARLY-STOP] ManualEarlyStopping enabled (patience={args.early_stopping_patience}, "
              f"min_delta={args.early_stopping_min_delta})")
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
            "enabled": args.use_lora,
            "r": args.lora_r if args.use_lora else None,
            "alpha": args.lora_alpha if args.use_lora else None,
            "dropout": args.lora_dropout if args.use_lora else None,
            "target_modules": lora_target_modules,
        },
    }
    with open(os.path.join(metrics_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    if args.eval_only:
        metrics = trainer.evaluate()
        if "eval_loss" in metrics:
            try:
                metrics["perplexity"] = float(math.exp(metrics["eval_loss"]))
            except OverflowError:
                metrics["perplexity"] = float("inf")
        with open(os.path.join(metrics_dir, "summary.json"), "w") as f:
            json.dump({"run_id": run_id, "mode": "eval_only", "eval_metrics": metrics}, f, indent=2)
        return

    trainer.train()

    # Save final model. If LoRA, merge adapters into base model first.
    final_dir = os.path.join(checkpoints_dir, "final")
    os.makedirs(final_dir, exist_ok=True)
    if args.use_lora:
        print("[MERGE] Merging LoRA adapters into base model...")
        merged_model = trainer.model.merge_and_unload()
        # Only the main process writes; under DDP every rank would otherwise race on final_dir.
        if trainer.is_world_process_zero():
            merged_model.save_pretrained(final_dir)
            tokenizer.save_pretrained(final_dir)
            print(f"[SAVE] Merged model saved to: {final_dir}")
        trainer.accelerator.wait_for_everyone()
    else:
        trainer.save_model(final_dir)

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
        plt.title("ProGen2 Finetuning Loss")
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
    if not args.use_lora:
        # LoRA case: merged model already saved above; skip to avoid overwriting with adapter files.
        os.makedirs(final_dir, exist_ok=True)
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)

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
    }
    with open(os.path.join(metrics_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Finetuning complete. run_id={run_id}, elapsed={elapsed}s")
    print(f"[DONE] Final model saved to: {final_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Merge a LoRA adapter checkpoint into its base model and save a standalone model.

train_progen2.py --use_lora and train_protgpt3.py already merge at the end of
training. Use this to merge an intermediate checkpoint instead, e.g. the
best-eval-loss epoch when training stopped later than that.

    python merge_lora.py \
        --base_model /path/to/progen2_hf \
        --adapter    outputs/<run_id>/checkpoints/checkpoint-1470 \
        --output     outputs/<run_id>/checkpoints/final
"""
import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base_model", required=True, help="Base model directory")
    ap.add_argument("--adapter", required=True, help="LoRA adapter checkpoint directory")
    ap.add_argument("--output", required=True, help="Where to write the merged model")
    ap.add_argument("--dtype", choices=DTYPES, default="float16")
    ap.add_argument("--safetensors", action="store_true",
                    help="Save as safetensors (default: PyTorch .bin, as our runs did)")
    args = ap.parse_args()

    print(f"Loading base model from {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, trust_remote_code=True, dtype=DTYPES[args.dtype])
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)

    print(f"Applying LoRA adapter from {args.adapter}")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()

    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=args.safetensors)
    tokenizer.save_pretrained(args.output)
    print(f"Merged model saved to {args.output}")


if __name__ == "__main__":
    main()

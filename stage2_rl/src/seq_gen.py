import os
import argparse
import torch
import random
import numpy as np
from transformers import logging
logging.set_verbosity_error()
from transformers import AutoModelForCausalLM, AutoTokenizer
from datetime import datetime
from functions import remove_characters, seed_everything


def find_latest_run_dir(base_dir="experiments"):
    runs = sorted([d for d in os.listdir(base_dir) if d.startswith("run_")])
    if not runs:
        # Create a new run directory if none exists
        run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = os.path.join(base_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
        print(f"[INFO] Created new experiment directory: {run_dir}")
        return run_dir
    return os.path.join(base_dir, runs[-1])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--iteration_num", type=int, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--run_id",   type=str, default=None)
    parser.add_argument("--experiment_root", type=str, default="experiments", help="Base directory for experiment runs")
    parser.add_argument("--target_freq_path", type=str, required=True, help="Path to target frequencies JSON (unused in generation)")
    # generation configs
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=250)
    parser.add_argument("--top_p", type=float, default=0.9)
    # Lower default temperature to produce more conservative, target-like sequences
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--target_valid_sequences", type=int, default=20)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3)
    parser.add_argument("--suffix", type=str, default="", help="Optional suffix for output FASTA filename (e.g., '_pulse')")
    # seed
    parser.add_argument("--seed", type=int, default=1996)
    parser.add_argument("--round_seed_stride", type=int, default=10000, help="Seed stride used to derive per-round seeds")
    parser.add_argument("--gpu_id", type=int, default=None, help="Specific GPU index (for multi-GPU parallel generation)")
    parser.add_argument("--round_offset", type=int, default=0, help="Skip the first N rounds (for multi-GPU splitting)")
    parser.add_argument("--max_rounds", type=int, default=None, help="Cap rounds (for multi-GPU splitting)")
    parser.add_argument("--prompt_prefix", type=str, default=None, help="Override prompt (e.g. '1' for ProGen2). If unset, uses '[LABEL] ' format.")
    args = parser.parse_args()

    # seed everything for reproducibility of this process only
    seed_everything(args.seed)

    run_dir = os.path.join(args.experiment_root, args.run_id) if args.run_id else find_latest_run_dir(base_dir=args.experiment_root)
    fasta_dir = os.path.join(run_dir, "fasta")
    os.makedirs(fasta_dir, exist_ok=True)

    # Determine model checkpoint path
    model_path = args.model_dir if args.iteration_num == 0 else os.path.join(run_dir, "checkpoints", f"output_iteration{args.iteration_num}")
    # GPU selection: explicit --gpu_id or fall back to first available
    if args.gpu_id is not None:
        device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load tokenizer and model from local checkpoint directory
    model_path = os.path.abspath(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model.to(device)
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.prompt_prefix is not None:
        prompt = args.prompt_prefix
    else:
        prompt = f"[{args.label.upper()}] "

    all_sequences = []
    seen = set()
    prompt_inputs = tokenizer(prompt, return_tensors='pt')
    input_ids = prompt_inputs['input_ids'].to(device)
    attention_mask = prompt_inputs['attention_mask'].to(device)

    # Aim to collect approximately num_rounds * target_valid_sequences unique sequences
    effective_num_rounds = args.max_rounds if args.max_rounds is not None else args.num_rounds
    target_total = effective_num_rounds * args.target_valid_sequences
    rounds_done = 0
    max_extra_rounds = 3  # allow up to 3x extra rounds if collapse yields duplicates
    while rounds_done < effective_num_rounds + max_extra_rounds and len(all_sequences) < target_total:
        round_seed = args.seed + (args.iteration_num * args.round_seed_stride) + args.round_offset + rounds_done
        random.seed(round_seed)
        np.random.seed(round_seed)
        torch.manual_seed(round_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(round_seed)

        generate_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": True,
            "top_p": args.top_p,
            "temperature": args.temperature,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "num_return_sequences": args.target_valid_sequences,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        with torch.inference_mode():
            outputs = model.generate(**generate_kwargs)

        prompt_length = input_ids.shape[1]
        new_added = 0
        for seq_ids in outputs:
            generated_ids = seq_ids[prompt_length:].detach().cpu()
            # Decode removing special tokens to get cleaner amino-acid sequences
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            # Strip non-amino-acid characters (handles ProGen2 terminal markers etc.)
            clean_text = ''.join(c for c in generated_text if c.isalpha())
            if clean_text and clean_text not in seen:
                seen.add(clean_text)
                all_sequences.append({"generated_text": generated_text, "clean_text": clean_text})
                new_added += 1
        rounds_done += 1
        if new_added == 0 and rounds_done >= effective_num_rounds:
            # If we're not adding anything new after the planned rounds, bail early
            break

    out = []
    idx = 0
    for res in all_sequences:
        if args.prompt_prefix is not None:
            # ProGen2 / custom prompt: use the alpha-only cleaned text directly
            text = res.get("clean_text", res["generated_text"])
        else:
            # ProtGPT2: strip prompt prefix then clean special tokens
            generated_text = res['generated_text']
            text = remove_characters(generated_text.replace(prompt, ''))
        name = f"{args.label}_{idx}_iter{args.iteration_num}"
        out.append(f">{name}\n{text}\n")
        idx += 1

    suffix = args.suffix if args.suffix else ""
    fasta = os.path.join(fasta_dir, f"seq_gen_{args.label}_iteration{args.iteration_num}{suffix}.fasta")
    with open(fasta, 'w') as f:
        f.write(''.join(out))
    print(f"Generated {idx} seqs -> {fasta}")
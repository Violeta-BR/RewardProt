#!/usr/bin/env python
import argparse
import os
import json
from typing import List, Tuple, Dict, Optional
import sys

import numpy as np
from collections import Counter
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import reward_utils for composition score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "stage2_rl", "src"))
import reward_utils


def select_model_from_run_dir(run_dir: str) -> str:
    """
    Select best checkpoint if recorded in metrics/summary.json, else fall back to checkpoints/final.
    Handles relative best_model_checkpoint paths.
    """
    ck_dir = os.path.join(run_dir, "checkpoints")
    metrics_dir = os.path.join(run_dir, "metrics")
    final_dir = os.path.join(ck_dir, "final")
    model_path = final_dir
    try:
        with open(os.path.join(metrics_dir, "summary.json")) as f:
            summ = json.load(f)
        best = summ.get("best_model_checkpoint")
        if best:
            if not os.path.isabs(best):
                best = os.path.join(run_dir, best)
            if os.path.isdir(best):
                model_path = best
    except Exception:
        pass
    if not os.path.isdir(model_path):
        tried = [
            os.path.join(run_dir, "metrics", "summary.json"),
            os.path.join(run_dir, "checkpoints", "final"),
        ]
        raise FileNotFoundError(
            f"[select_model_from_run_dir] Could not find a usable checkpoint.\n"
            f"Run dir: {run_dir}\n"
            f"Tried best_model_checkpoint in summary.json and fallback 'checkpoints/final'.\n"
            f"Checked paths: {tried}"
        )
    return model_path


AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA20)

LABEL_REFERENCE = "Training Data"
LABEL_PRETRAINED = "Pre-trained"
LABEL_ORIGINAL = "Original"

COLOR_REFERENCE = "#4c78a8"   # blue
COLOR_PRETRAINED = "#1b7837"  # green (dark)
COLOR_ORIGINAL = "#a6dba0"    # green (light)
COLOR_TARGET = "#d62728"      # red

# Target amino-acid frequency vector (ordered by AA20). Must be loaded from JSON.
TARGET_FREQ: Dict[str, float] = {}


def load_target_freqs(json_path: str) -> Dict[str, float]:
    with open(json_path, "r") as f:
        data = json.load(f)
    freqs = {aa: float(data[aa]) for aa in AA20 if aa in data}
    missing = [aa for aa in AA20 if aa not in freqs]
    if missing:
        raise ValueError(f"Target frequency file missing amino acids: {missing}")
    total = sum(freqs.values())
    if total <= 0:
        raise ValueError("Target frequency file sums to zero.")
    return {aa: val / total for aa, val in freqs.items()}


def override_target_freqs(json_path: str) -> None:
    global TARGET_FREQ
    TARGET_FREQ = load_target_freqs(json_path)
    # Also configure reward_utils with the same target frequencies
    reward_utils.configure_target_frequencies(json_path)

def target_freq_vector() -> np.ndarray:
    if not TARGET_FREQ:
        raise ValueError("Target frequencies not loaded. Provide --target_freq_json.")
    return np.array([TARGET_FREQ[a] for a in AA20], dtype=float)

def cosine_similarity(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    pn = np.linalg.norm(p) + eps
    qn = np.linalg.norm(q) + eps
    return float(np.dot(p, q) / (pn * qn))


def composition_score(
    seq: str,
    beta: float,
    epsilon: float,
    clip: Optional[float],
    alpha: float,
    w_rms: float,
    w_softmax: float,
    zero_alpha: float,
) -> float:
    """Wrapper around reward_utils.composition_score with explicit parameters."""
    return reward_utils.composition_score(
        seq,
        beta=beta,
        epsilon=epsilon,
        clip=clip,
        alpha=alpha,
        w_rms=w_rms,
        w_softmax=w_softmax,
        zero_alpha=zero_alpha,
    )


def composition_score_from_args(seq: str, args) -> float:
    return composition_score(
        seq,
        beta=args.comp_beta,
        epsilon=args.comp_epsilon,
        clip=args.comp_clip,
        alpha=args.comp_alpha,
        w_rms=args.comp_w_rms,
        w_softmax=args.comp_w_softmax,
        zero_alpha=args.comp_zero_alpha,
    )


def read_fasta(fp: str) -> List[str]:
    seqs = []
    cur = []
    with open(fp, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line)
        if cur:
            seqs.append("".join(cur))
    seqs = [s.replace(" ", "").replace("\t", "") for s in seqs]
    return seqs


def build_dataset(seqs: List[str], tokenizer, block_size: int, seq_prefix: str = "") -> DatasetDict:
    def tokenize_fn(ex):
        eos = tokenizer.eos_token or ""
        return tokenizer([seq_prefix + s + eos for s in ex["text"]], add_special_tokens=False)

    def group_texts(examples):
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated[list(concatenated.keys())[0]])
        total_length = (total_length // block_size) * block_size
        result = {k: [t[i : i + block_size] for i in range(0, total_length, block_size)] for k, t in concatenated.items()}
        result["labels"] = result["input_ids"].copy()
        return result

    ds = Dataset.from_dict({"text": seqs})
    tok = ds.map(tokenize_fn, batched=True, remove_columns=["text"]).map(group_texts, batched=True)
    return DatasetDict(train=tok, test=tok)


def comp_counts(seqs: List[str]) -> Dict[str, int]:
    counts = {aa: 0 for aa in AA20}
    for s in seqs:
        for ch in s:
            if ch in AA_SET:
                counts[ch] += 1
    return counts


def comp_freqs(counts: Dict[str, int]) -> np.ndarray:
    vec = np.array([counts[a] for a in AA20], dtype=float)
    total = vec.sum()
    return vec / total if total > 0 else np.ones(len(AA20)) / len(AA20)


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p) - np.log(m)))
    kl_qm = np.sum(q * (np.log(q) - np.log(m)))
    return float(0.5 * (kl_pm + kl_qm))


def generate_samples(
    model,
    tokenizer,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
    batch_size: int = 16,
    target_lengths: Optional[List[int]] = None,
    trim_to_target: bool = False,
    cap_tokens_by_target: bool = False,
    seq_prefix: str = "",
) -> List[str]:
    # --- Global policy: never trim sequences after generation ---
    if trim_to_target:
        # Informative print only (stdout); could also use logging if preferred
        print("[LENGTH] trim_to_target was True but global policy forbids trimming; ignoring and keeping full generated sequences.")
        trim_to_target = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    bos_id = getattr(tokenizer, 'bos_token_id', None)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id or eos_id
    start_id = bos_id if bos_id is not None else eos_id if eos_id is not None else pad_id
    tokenizer.padding_side = 'left'
    # Ensure generation config carries correct special ids
    try:
        gc = model.generation_config
        if getattr(gc, 'pad_token_id', None) is None:
            gc.pad_token_id = pad_id
        if getattr(gc, 'eos_token_id', None) is None:
            gc.eos_token_id = eos_id
    except Exception:
        pass
    if seq_prefix:
        prefix_ids = tokenizer.encode(seq_prefix, add_special_tokens=False)
        start_ids = ([start_id] if start_id is not None else []) + prefix_ids
    else:
        start_ids = [start_id] if start_id is not None else []
    inputs = torch.tensor([start_ids], dtype=torch.long, device=device).expand(batch_size, -1).contiguous()
    out: List[str] = []

    # Helper to run one batch with a given max_new_tokens (no post-trim)
    def run_batch(cur_bs: int, cur_max_new: int):
        in_ids = inputs[:cur_bs]
        attn = torch.ones_like(in_ids, device=device)
        gen_kwargs = dict(
            input_ids=in_ids,
            attention_mask=attn,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            max_new_tokens=cur_max_new,
        )
        if top_k is not None and top_k > 0:
            gen_kwargs["top_k"] = top_k
        if repetition_penalty is not None and repetition_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty
        gen = model.generate(**gen_kwargs)
        return [tokenizer.decode(g.tolist(), skip_special_tokens=True) for g in gen]

    with torch.no_grad():
        if cap_tokens_by_target and target_lengths is not None and len(target_lengths) >= num_samples:
            # Group by target length to share the same max_new_tokens within a batch
            idxs = np.arange(num_samples)
            # Sort indices by target length so nearby items can share caps
            sorted_idxs = list(sorted(idxs, key=lambda i: target_lengths[i]))
            pos = 0
            while pos < num_samples:
                cur_batch_idxs = sorted_idxs[pos:pos+batch_size]
                pos += len(cur_batch_idxs)
                cap = int(max(1, target_lengths[cur_batch_idxs[-1]]))
                decoded = run_batch(len(cur_batch_idxs), cap)
                for i, txt in enumerate(decoded):
                    seq = "".join([c for c in txt if c.isalpha()]).upper()
                    # Optionally trim if requested
                    tgt = target_lengths[cur_batch_idxs[i]]
                    if trim_to_target and tgt is not None and tgt > 0 and len(seq) > tgt:
                        seq = seq[:tgt]
                    out.append(seq)
        else:
            for start in range(0, num_samples, batch_size):
                cur_bs = min(batch_size, num_samples - start)
                decoded = run_batch(cur_bs, max_new_tokens)
                for i, txt in enumerate(decoded):
                    seq = "".join([c for c in txt if c.isalpha()]).upper()
                    tgt = target_lengths[start + i] if target_lengths is not None and (start + i) < len(target_lengths) else None
                    if trim_to_target and tgt is not None and tgt > 0 and len(seq) > tgt:
                        seq = seq[:tgt]
                    out.append(seq)
    return out


def summarize_lengths(seqs: List[str]) -> Dict[str, float]:
    L = np.array([len(s) for s in seqs], dtype=float)
    if len(L) == 0:
        return {"count": 0, "mean": 0, "std": 0, "p25": 0, "p50": 0, "p75": 0}
    return {
        "count": int(L.size),
        "mean": float(L.mean()),
        "std": float(L.std(ddof=0)),
        "p25": float(np.percentile(L, 25)),
        "p50": float(L[len(L) // 2]),
        "p75": float(np.percentile(L, 75)),
    }


def save_plots(ref_seqs: List[str], gen_seqs: List[str], ref_freq: np.ndarray, gen_freq: np.ndarray, outdir: str, prefix: str = "", density: bool = True):
    os.makedirs(outdir, exist_ok=True)
    # Length histogram
    plt.figure(figsize=(8,5))
    ref_len = [len(s) for s in ref_seqs]
    gen_len = [len(s) for s in gen_seqs]
    bins = np.linspace(0, max(ref_len + gen_len + [1]), 30, dtype=int)
    plt.hist(ref_len, bins=bins, alpha=0.6, label=LABEL_REFERENCE, density=density, color=COLOR_REFERENCE, edgecolor=COLOR_REFERENCE, linewidth=0.8)
    plt.hist(gen_len, bins=bins, alpha=0.55, label=LABEL_PRETRAINED, density=density, color=COLOR_PRETRAINED, edgecolor=COLOR_PRETRAINED, linewidth=0.8)
    plt.xlabel("Sequence length")
    plt.ylabel("Count")
    plt.title(f"Length Distribution ({LABEL_REFERENCE} vs {LABEL_PRETRAINED})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{prefix}length_hist.png"))
    plt.close()

    # Composition bar chart
    x = np.arange(len(AA20))
    w = 0.4
    plt.figure(figsize=(10,5))
    plt.bar(x - w/2, ref_freq, width=w, label=LABEL_REFERENCE, color=COLOR_REFERENCE)
    plt.bar(x + w/2, gen_freq, width=w, label=LABEL_PRETRAINED, color=COLOR_PRETRAINED)
    plt.xticks(x, AA20)
    plt.ylabel("Frequency")
    plt.title(f"Amino Acid Composition ({LABEL_REFERENCE} vs {LABEL_PRETRAINED})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{prefix}composition.png"))
    plt.close()


def save_plots_combined(ref_seqs, finetuned_seqs, baseline_seqs, ref_freq, finetuned_freq, baseline_freq, target_freq, outdir, density: bool = True):
    os.makedirs(outdir, exist_ok=True)
    # Combined length histogram
    plt.figure(figsize=(9, 5))
    ref_len = [len(s) for s in ref_seqs]
    ft_len = [len(s) for s in finetuned_seqs]
    bl_len = [len(s) for s in baseline_seqs]
    bins = np.linspace(0, max(ref_len + ft_len + bl_len + [1]), 40, dtype=int)
    plt.hist(ref_len, bins=bins, alpha=0.5, label=LABEL_REFERENCE, density=density, color=COLOR_REFERENCE, edgecolor=COLOR_REFERENCE, linewidth=0.8)
    plt.hist(ft_len, bins=bins, alpha=0.45, label=LABEL_PRETRAINED, density=density, color=COLOR_PRETRAINED, edgecolor=COLOR_PRETRAINED, linewidth=0.8)
    plt.hist(bl_len, bins=bins, alpha=0.55, label=LABEL_ORIGINAL, density=density, color=COLOR_ORIGINAL, edgecolor="#5aae61", linewidth=0.8)
    plt.xlabel("Sequence length")
    plt.ylabel("Count")
    plt.title(f"Length Distribution ({LABEL_REFERENCE} vs {LABEL_PRETRAINED} vs {LABEL_ORIGINAL})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "combined_length_hist.png"))
    plt.close()

    # Combined composition bar chart (includes target distribution)
    x = np.arange(len(AA20))
    w = 0.20
    plt.figure(figsize=(11, 5))
    plt.bar(x - 1.5 * w, ref_freq, width=w, label=LABEL_REFERENCE, color=COLOR_REFERENCE)
    plt.bar(x - 0.5 * w, finetuned_freq, width=w, label=LABEL_PRETRAINED, color=COLOR_PRETRAINED)
    plt.bar(x + 0.5 * w, baseline_freq, width=w, label=LABEL_ORIGINAL, color=COLOR_ORIGINAL)
    plt.bar(x + 1.5 * w, target_freq, width=w, label="Target", color=COLOR_TARGET)
    plt.xticks(x, AA20)
    plt.ylabel("Frequency")
    plt.title(f"Amino Acid Composition ({LABEL_REFERENCE} vs {LABEL_PRETRAINED} vs {LABEL_ORIGINAL} vs Target)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "combined_composition.png"))
    plt.close()


def save_ppl_histograms(ft_ppls: List[float], bl_ppls: Optional[List[float]], outdir: str):
    os.makedirs(outdir, exist_ok=True)
    # Only save combined PPL histogram when a baseline is provided
    if bl_ppls is None or len(bl_ppls) == 0:
        return
    eps = 1e-8
    ft_log = np.log10(np.maximum(np.array(ft_ppls, dtype=float), eps))
    bl_log = np.log10(np.maximum(np.array(bl_ppls, dtype=float), eps))
    lo = float(min(ft_log.min(), bl_log.min()))
    hi = float(max(ft_log.max(), bl_log.max()))
    bins = 40
    edges = np.linspace(lo, hi, bins + 1)
    plt.figure(figsize=(9,5))
    plt.hist(ft_log, bins=edges, alpha=0.55, label=LABEL_PRETRAINED, color=COLOR_PRETRAINED, edgecolor=COLOR_PRETRAINED, linewidth=0.8)
    plt.hist(bl_log, bins=edges, alpha=0.55, label=LABEL_ORIGINAL, color=COLOR_ORIGINAL, edgecolor="#5aae61", linewidth=0.8)
    plt.xlabel("log10(perplexity)")
    plt.ylabel("Count")
    plt.title(f"Per-sequence Perplexity ({LABEL_PRETRAINED} vs {LABEL_ORIGINAL})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "ppl_hist_combined.png"))
    plt.close()


def summarize_array(arr: List[float]) -> Dict[str, float]:
    if not arr:
        return {"count": 0}
    a = np.array(arr, dtype=float)
    loga = np.log10(np.maximum(a, 1e-8))
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "std": float(a.std(ddof=0)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "log10_mean": float(loga.mean()),
        "log10_std": float(loga.std(ddof=0)),
    }


def compute_per_seq_perplexities(model, tokenizer, seqs: List[str], batch_size: int = 16,
                                 seq_prefix: str = "") -> List[float]:
    device = next(model.parameters()).device
    eos_text = tokenizer.eos_token or ""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    encoded = [torch.tensor(tokenizer.encode(seq_prefix + s + eos_text, add_special_tokens=False), dtype=torch.long) for s in seqs]
    ppls: List[float] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i:i+batch_size]
            if not batch:
                continue
            max_len = max(x.size(0) for x in batch)
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            for r, x in enumerate(batch):
                inp[r, : x.size(0)] = x.to(device)
            attn = (inp != pad_id).long()
            out = model(input_ids=inp, attention_mask=attn)
            logits = out.logits[:, :-1, :]
            labels = inp[:, 1:]
            mask = attn[:, 1:].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            tok_logp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            tok_logp = tok_logp * mask
            lengths = mask.sum(dim=1).clamp(min=1.0)
            nll = (-tok_logp.sum(dim=1)) / lengths
            ppls.extend(torch.exp(nll).detach().cpu().tolist())
    return ppls


def evaluate_perplexity(model_path: str, fasta_path: str, block_size: int, batch_size: int, tmp_outdir: str,
                        trust_remote_code: bool = False, ignore_mismatched_sizes: bool = False,
                        seq_prefix: str = "", torch_dtype=None) -> Tuple[float, Dict]:
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    load_kwargs = dict(local_files_only=True, trust_remote_code=trust_remote_code,
                       ignore_mismatched_sizes=ignore_mismatched_sizes)
    if torch_dtype is not None:
        load_kwargs["dtype"] = torch_dtype
    mdl = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    seqs = read_fasta(fasta_path)
    dsd = build_dataset(seqs, tok, block_size, seq_prefix=seq_prefix)
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)
    try:
        targs = TrainingArguments(output_dir=tmp_outdir, per_device_eval_batch_size=max(1, batch_size), report_to=["none"], fp16=torch.cuda.is_available())
    except TypeError:
        targs = TrainingArguments(output_dir=tmp_outdir, per_device_eval_batch_size=max(1, batch_size), fp16=torch.cuda.is_available())
    trainer = Trainer(model=mdl, args=targs, data_collator=collator, eval_dataset=dsd["test"])
    m = trainer.evaluate()
    ppl = None
    if "eval_loss" in m:
        try:
            ppl = float(np.exp(m["eval_loss"]))
            m["perplexity"] = ppl
        except OverflowError:
            m["perplexity"] = float("inf")
    return ppl if ppl is not None else float("nan"), m

def save_cosine_boxplot(cos_ref_list, cos_ft_list, outdir: str, cos_bl_list=None):
    os.makedirs(outdir, exist_ok=True)
    data = [cos_ref_list, cos_ft_list]
    labels = [LABEL_REFERENCE, LABEL_PRETRAINED]
    if cos_bl_list is not None:
        data.append(cos_bl_list)
        labels.append(LABEL_ORIGINAL)
    plt.figure(figsize=(7,4))
    box = plt.boxplot(data, labels=labels, patch_artist=True)
    colors = [COLOR_REFERENCE, COLOR_PRETRAINED, COLOR_ORIGINAL]
    for patch, c in zip(box['boxes'], colors[:len(data)]):
        patch.set_facecolor(c)
    for med, d in zip(box['medians'], data):
        x = med.get_xdata().mean(); y = med.get_ydata().mean()
        plt.text(x, y+0.02, f"med {np.median(d):.3f}", ha='center', va='bottom', fontsize=8)
    plt.ylim(0,1.05)
    plt.ylabel("Per-sequence cosine to target")
    plt.title("Per-sequence cosine similarity vs TARGET_FREQ")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "cosine_to_target_boxplot.png"))
    plt.close()


def save_comp_score_boxplot(ref_scores, ft_scores, outdir: str, bl_scores=None):
    os.makedirs(outdir, exist_ok=True)
    data = [ref_scores, ft_scores]
    labels = [LABEL_REFERENCE, LABEL_PRETRAINED]
    if bl_scores is not None:
        data.append(bl_scores)
        labels.append(LABEL_ORIGINAL)
    plt.figure(figsize=(7,4))
    box = plt.boxplot(data, labels=labels, patch_artist=True)
    colors = [COLOR_REFERENCE, COLOR_PRETRAINED, COLOR_ORIGINAL]
    for patch, c in zip(box['boxes'], colors[:len(data)]):
        patch.set_facecolor(c)
    for med, d in zip(box['medians'], data):
        x = med.get_xdata().mean(); y = med.get_ydata().mean()
        plt.text(x, y+0.02, f"med {np.median(d):.3f}", ha='center', va='bottom', fontsize=8)
    plt.ylim(0,1.05)
    plt.ylabel("composition_score")
    plt.title("Per-sequence composition_score distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "composition_score_boxplot.png"))
    plt.close()


def load_model_and_tokenizer(model_path: str, trust_remote_code: bool = False,
                             ignore_mismatched_sizes: bool = False, torch_dtype=None):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    load_kwargs = dict(local_files_only=True, trust_remote_code=trust_remote_code,
                       ignore_mismatched_sizes=ignore_mismatched_sizes)
    if torch_dtype is not None:
        load_kwargs["dtype"] = torch_dtype
    mdl = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    return mdl, tok


def main():
    parser = argparse.ArgumentParser(description="Offline evaluation of finetuned ProtGPT2 checkpoints: perplexity, lengths, composition, sampling")
    parser.add_argument("--run_dir", type=str, default=None, help="If provided, auto-select model (best or final) from this run directory; overrides --model_path if --model_path not given.")
    parser.add_argument("--model_path", type=str, default=None, help="Explicit model/checkpoint path. If omitted and --run_dir given, it is auto-detected.")
    parser.add_argument("--baseline_model_path", type=str, default=None, help="Optional baseline (unfined) model path to compare against")
    parser.add_argument("--ref_fasta", type=str, required=True, help="Reference FASTA file to compare against")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for metrics and plots")
    parser.add_argument("--num_samples", type=int, default=3500)
    parser.add_argument("--max_length", type=int, default=512, help="Deprecated; use --max_new_tokens. Kept for backward compatibility")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max new tokens to generate per sequence before trimming")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=950)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--match_length_dist", action="store_true", help="Sample target lengths from reference distribution and trim outputs to match")
    parser.add_argument("--trim_to_target", action="store_true", help="If set, trim generated sequences to the sampled target lengths")
    parser.add_argument("--cap_tokens_by_target", action="store_true", help="If set with --match_length_dist, use the sampled length as max_new_tokens per sequence (no trimming)")
    parser.add_argument("--sample_ref", action="store_true", help="If set, sample reference sequences to match --num_samples for fair comparison")
    parser.add_argument("--hist_density", action="store_true", help="Normalize histograms to probability density for length plots")
    parser.add_argument("--comp_beta", type=float, default=80.0, help="Composition score sharpness (higher penalizes deviations more)")
    parser.add_argument("--comp_epsilon", type=float, default=1e-12, help="Numerical stability epsilon for composition_score")
    parser.add_argument("--comp_clip", type=float, default=None, help="Optional absolute deviation clip for composition_score")
    parser.add_argument("--comp_alpha", type=float, default=120.0, help="Softmax-max temperature for composition_score")
    parser.add_argument("--comp_w_rms", type=float, default=1.0, help="Weight for RMS deviation term in composition_score")
    parser.add_argument("--comp_w_softmax", type=float, default=1.0, help="Weight for softmax-max deviation term in composition_score")
    parser.add_argument("--comp_zero_alpha", type=float, default=10.0, help="Extra penalty multiplier for amino acids with target frequency ~0")
    parser.add_argument("--comp_gamma", type=float, default=None, help="[DEPRECATED] Alias for --comp_clip")
    parser.add_argument("--target_freq_json", type=str, default=None, help="JSON file with target amino-acid frequencies (keys=A,R,...,V)")
    parser.add_argument("--plots-only", action="store_true", help="Regenerate plots from existing FASTA outputs in output_dir without generating new samples")
    parser.add_argument("--trust_remote_code", action="store_true", help="Pass trust_remote_code=True when loading model (needed for custom architectures like ProGen2)")
    parser.add_argument("--ignore_mismatched_sizes", action="store_true", help="Skip weight tensors with size mismatches when loading (needed for ProGen2 when vocab was resized during finetune)")
    parser.add_argument("--seq_prefix", type=str, default="", help="Token string prepended to each sequence during tokenization and generation (e.g. '1' for ProtGPT3 N-to-C direction token)")
    parser.add_argument("--torch_dtype", type=str, default=None, help="Model dtype override (e.g. 'bfloat16', 'float16', 'auto'). Needed for large models like ProtGPT3-10B to avoid OOM.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose progress prints")
    args = parser.parse_args()

    def vprint(msg: str):
        if args.verbose:
            print(msg, flush=True)

    if args.comp_clip is None and args.comp_gamma is not None:
        args.comp_clip = args.comp_gamma

    # Resolve --torch_dtype string to an actual dtype object
    _dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                  "float32": torch.float32, "auto": "auto"}
    resolved_dtype = _dtype_map.get(args.torch_dtype) if args.torch_dtype else None

    if not args.target_freq_json:
        raise ValueError("--target_freq_json is required; no default target frequencies are used.")
    override_target_freqs(args.target_freq_json)
    vprint(f"[TARGET] Loaded target frequencies from {args.target_freq_json}")

    vprint("[INIT] Starting evaluate_generation.py")
    if not args.model_path:
        if not args.run_dir:
            raise ValueError("Either --model_path or --run_dir must be specified.")
        args.model_path = select_model_from_run_dir(args.run_dir)
    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(f"[ERROR] model_path does not exist: {args.model_path}")

    os.makedirs(args.output_dir, exist_ok=True)
    plots_dir = os.path.join(args.output_dir, "plots")
    metrics_dir = os.path.join(args.output_dir, "metrics")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    vprint(f"[DIRS] output_dir={args.output_dir}")

    if args.plots_only:
        vprint("[PLOTS-ONLY] Rebuilding plots from existing FASTA outputs")

        # Reference sequences and composition
        ref_seqs = read_fasta(args.ref_fasta)
        if args.sample_ref and len(ref_seqs) > args.num_samples:
            rng = np.random.default_rng(42)
            indices = rng.choice(len(ref_seqs), size=args.num_samples, replace=False)
            ref_seqs = [ref_seqs[i] for i in indices]
        if not ref_seqs:
            raise ValueError(f"[ERROR] No sequences loaded from {args.ref_fasta}")

        ref_counts = comp_counts(ref_seqs)
        ref_freq = comp_freqs(ref_counts)
        tgt_vec = target_freq_vector()
        ref_cos_list = []
        for s in ref_seqs:
            if not s:
                continue
            cnt = Counter(s)
            Ls = len(s)
            freq = np.array([cnt.get(a, 0) / Ls for a in AA20], dtype=float)
            ref_cos_list.append(cosine_similarity(freq, tgt_vec))
        ref_scores = [composition_score_from_args(s, args) for s in ref_seqs]

        # Fine-tuned/pre-trained generated sequences from existing output
        gen_fasta = os.path.join(args.output_dir, "generated.fasta")
        if not os.path.isfile(gen_fasta):
            raise FileNotFoundError(f"[PLOTS-ONLY] Missing generated FASTA: {gen_fasta}")
        gen_raw = read_fasta(gen_fasta)
        gen_seqs = ["".join([c for c in s if c in AA_SET]) for s in gen_raw]
        gen_seqs = [s for s in gen_seqs if len(s) > 0]
        if not gen_seqs:
            raise ValueError(f"[PLOTS-ONLY] No valid sequences in {gen_fasta}")

        gen_counts = comp_counts(gen_seqs)
        gen_freq = comp_freqs(gen_counts)
        gen_cos_list = []
        for s in gen_seqs:
            if not s:
                continue
            cnt = Counter(s)
            Ls = len(s)
            freq = np.array([cnt.get(a, 0) / Ls for a in AA20], dtype=float)
            gen_cos_list.append(cosine_similarity(freq, tgt_vec))
        gen_scores = [composition_score_from_args(s, args) for s in gen_seqs]

        # Per-sequence perplexity distributions (computed on reference seqs)
        vprint("[PLOTS-ONLY] Computing perplexity histograms")
        mdl, tok = load_model_and_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code, ignore_mismatched_sizes=args.ignore_mismatched_sizes, torch_dtype=resolved_dtype)
        ft_ppls = compute_per_seq_perplexities(mdl, tok, ref_seqs, batch_size=args.batch_size, seq_prefix=args.seq_prefix)

        bl_ppls = None
        b_cos_list = None
        bgen_scores = None
        if args.baseline_model_path:
            baseline_fasta = os.path.join(args.output_dir, "generated_baseline.fasta")
            if os.path.isfile(baseline_fasta):
                bgen_raw = read_fasta(baseline_fasta)
                bgen_seqs = ["".join([c for c in s if c in AA_SET]) for s in bgen_raw]
                bgen_seqs = [s for s in bgen_seqs if len(s) > 0]

                if bgen_seqs:
                    b_counts = comp_counts(bgen_seqs)
                    b_freq = comp_freqs(b_counts)

                    b_cos_list = []
                    for s in bgen_seqs:
                        if not s:
                            continue
                        cntb = Counter(s)
                        Ls = len(s)
                        bfreq_seq = np.array([cntb.get(a, 0) / Ls for a in AA20], dtype=float)
                        b_cos_list.append(cosine_similarity(bfreq_seq, tgt_vec))
                    bgen_scores = [composition_score_from_args(s, args) for s in bgen_seqs]

                    bmdl, btok = load_model_and_tokenizer(args.baseline_model_path, trust_remote_code=args.trust_remote_code, ignore_mismatched_sizes=args.ignore_mismatched_sizes, torch_dtype=resolved_dtype)
                    bl_ppls = compute_per_seq_perplexities(bmdl, btok, ref_seqs, batch_size=args.batch_size, seq_prefix=args.seq_prefix)

                    save_plots_combined(
                        ref_seqs,
                        gen_seqs,
                        bgen_seqs,
                        ref_freq,
                        gen_freq,
                        b_freq,
                        tgt_vec,
                        plots_dir,
                        density=args.hist_density,
                    )
                else:
                    vprint(f"[PLOTS-ONLY] {baseline_fasta} has no valid sequences; skipping baseline-comparison plots")
                    save_plots(ref_seqs, gen_seqs, ref_freq, gen_freq, plots_dir, density=args.hist_density)
            else:
                vprint(f"[PLOTS-ONLY] Missing {baseline_fasta}; generating plots without baseline")
                save_plots(ref_seqs, gen_seqs, ref_freq, gen_freq, plots_dir, density=args.hist_density)
        else:
            save_plots(ref_seqs, gen_seqs, ref_freq, gen_freq, plots_dir, density=args.hist_density)

        # Always refresh boxplots and perplexity plot based on available datasets
        save_ppl_histograms(ft_ppls, bl_ppls, plots_dir)
        if b_cos_list is not None and bgen_scores is not None:
            save_cosine_boxplot(ref_cos_list, gen_cos_list, plots_dir, cos_bl_list=b_cos_list)
            save_comp_score_boxplot(ref_scores, gen_scores, plots_dir, bl_scores=bgen_scores)
        else:
            save_cosine_boxplot(ref_cos_list, gen_cos_list, plots_dir)
            save_comp_score_boxplot(ref_scores, gen_scores, plots_dir)

        print(f"Saved plots-only analysis to {args.output_dir}", flush=True)
        return

    # Load model/tokenizer
    vprint(f"[LOAD] Loading model/tokenizer from {args.model_path}")
    mdl, tok = load_model_and_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code, ignore_mismatched_sizes=args.ignore_mismatched_sizes, torch_dtype=resolved_dtype)
    vprint("[LOAD] Model + tokenizer loaded")

    # Perplexity on reference (finetuned)
    vprint("[STEP] Computing perplexity on reference")
    ppl, eval_metrics = evaluate_perplexity(args.model_path, args.ref_fasta, args.block_size, args.batch_size, os.path.join(args.output_dir, "tmp_eval"),
                                            trust_remote_code=args.trust_remote_code, ignore_mismatched_sizes=args.ignore_mismatched_sizes,
                                            seq_prefix=args.seq_prefix, torch_dtype=resolved_dtype)
    vprint(f"[PPL] Perplexity={ppl}")

    # Reference sequences and composition
    vprint("[STEP] Reading reference FASTA")
    ref_seqs = read_fasta(args.ref_fasta)
    if args.sample_ref and len(ref_seqs) > args.num_samples:
        vprint(f"[SAMPLE] Sampling {args.num_samples} sequences from {len(ref_seqs)} reference sequences for comparison.")
        rng = np.random.default_rng(42)
        indices = rng.choice(len(ref_seqs), size=args.num_samples, replace=False)
        ref_seqs = [ref_seqs[i] for i in indices]

    if not ref_seqs:
        raise ValueError(f"[ERROR] No sequences loaded from {args.ref_fasta}")
    ref_counts = comp_counts(ref_seqs)
    ref_freq = comp_freqs(ref_counts)
    ref_lens = [len(s) for s in ref_seqs]
    ref_len_stats = summarize_lengths(ref_seqs)  # FIX: was undefined later
    tgt_vec = target_freq_vector()
    cos_tgt_ref = cosine_similarity(ref_freq, tgt_vec)
    # Per-sequence cosine similarities for reference
    ref_cos_list = []
    for s in ref_seqs:
        if not s:
            continue
        cnt = Counter(s); Ls = len(s)
        freq = np.array([cnt.get(a,0)/Ls for a in AA20], dtype=float)
        ref_cos_list.append(cosine_similarity(freq, tgt_vec))
    ref_scores = [composition_score_from_args(s, args) for s in ref_seqs]

    # Target lengths for generation
    target_lengths = None
    if args.match_length_dist and len(ref_lens) > 0:
        rng = np.random.default_rng(42)
        target_lengths = rng.choice(ref_lens, size=args.num_samples, replace=True).tolist()

    # Generate samples and compute stats (finetuned)
    vprint("[STEP] Generating sequences (fine-tuned)")
    max_new = args.max_new_tokens if args.max_new_tokens else args.max_length
    gen_raw = generate_samples(
        mdl,
        tok,
        args.num_samples,
        max_new_tokens=max_new,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        batch_size=args.batch_size,
        target_lengths=target_lengths,
        trim_to_target=args.trim_to_target,
        cap_tokens_by_target=args.cap_tokens_by_target,
        seq_prefix=args.seq_prefix,
    )
    vprint(f"[GEN] Raw generated={len(gen_raw)}")
    gen_seqs = ["".join([c for c in s if c in AA_SET]) for s in gen_raw]
    gen_seqs = [s for s in gen_seqs if len(s) > 0]
    uniq_frac = len(set(gen_seqs)) / max(1, len(gen_seqs))
    valid_frac = len(gen_seqs) / max(1, len(gen_raw))

    gen_counts = comp_counts(gen_seqs)
    gen_freq = comp_freqs(gen_counts)

    l1_dist = float(np.sum(np.abs(ref_freq - gen_freq)))
    jsd = js_divergence(ref_freq, gen_freq)
    cos_tgt_ft = cosine_similarity(gen_freq, tgt_vec)
    gen_cos_list = []
    for s in gen_seqs:
        if not s:
            continue
        cnt = Counter(s); Ls = len(s)
        freq = np.array([cnt.get(a,0)/Ls for a in AA20], dtype=float)
        gen_cos_list.append(cosine_similarity(freq, tgt_vec))
    gen_scores = [composition_score_from_args(s, args) for s in gen_seqs]
    gen_len_stats = summarize_lengths(gen_seqs)  # FIX: ensure defined before metrics
    ft_ppls = compute_per_seq_perplexities(mdl, tok, ref_seqs, batch_size=args.batch_size, seq_prefix=args.seq_prefix)
    # Save plots: only standalone if no baseline; combined will be created later when baseline exists
    if not args.baseline_model_path:
        save_plots(ref_seqs, gen_seqs, ref_freq, gen_freq, plots_dir, density=args.hist_density)

    # Save finetuned outputs
    vprint("[SAVE] Writing finetuned metrics + generated.fasta")
    with open(os.path.join(metrics_dir, "metrics.json"), "w") as f:
        json.dump({
            "perplexity": ppl,
            "eval_metrics": eval_metrics,
            "n_ref": len(ref_seqs),
            "n_generated": len(gen_raw),
            "n_generated_kept": len(gen_seqs),
            "valid_fraction": valid_frac,
            "unique_fraction": uniq_frac,
            "generation_params": {
                "max_new_tokens": max_new,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "repetition_penalty": args.repetition_penalty,
                "match_length_dist": bool(args.match_length_dist),
                "trim_to_target": bool(args.trim_to_target),
                "cap_tokens_by_target": bool(args.cap_tokens_by_target),
            },
            "composition": {
                "AAs": AA20,
                "reference_freq": ref_freq.tolist(),
                "generated_freq": gen_freq.tolist(),
                "l1_distance": l1_dist,
                "js_divergence": jsd,
                "cosine_to_target": {
                    "reference_aggregate": cos_tgt_ref,
                    "finetuned_aggregate": cos_tgt_ft,
                    "reference_per_sequence": summarize_array(ref_cos_list),
                    "finetuned_per_sequence": summarize_array(gen_cos_list),
                },
            },
            "composition_score": {
                "params": {
                    "beta": args.comp_beta,
                    "epsilon": args.comp_epsilon,
                    "clip": args.comp_clip,
                    "alpha": args.comp_alpha,
                    "w_rms": args.comp_w_rms,
                    "w_softmax": args.comp_w_softmax,
                    "zero_alpha": args.comp_zero_alpha,
                },
                "reference_summary": summarize_array(ref_scores),
                "generated_summary": summarize_array([composition_score_from_args(s, args) for s in gen_seqs]),
            },
            "lengths": {
                "reference": ref_len_stats,
                "generated": gen_len_stats,
            },
            "per_sequence_perplexity_summary": summarize_array(ft_ppls),
        }, f, indent=2)
    with open(os.path.join(args.output_dir, "generated.fasta"), "w") as f:
        for i, s in enumerate(gen_seqs):
            f.write(f">gen_{i}\n{s}\n")

    # Optional baseline comparison
    bl_ppls = None
    cos_tgt_bl = None
    if args.baseline_model_path:
        vprint(f"[BASELINE] Loading baseline model from {args.baseline_model_path}")
        bmdl, btok = load_model_and_tokenizer(args.baseline_model_path, trust_remote_code=args.trust_remote_code, ignore_mismatched_sizes=args.ignore_mismatched_sizes, torch_dtype=resolved_dtype)

        vprint("[STEP] Generating sequences (baseline)")
        bgen_raw = generate_samples(
            bmdl,
            btok,
            args.num_samples,
            max_new_tokens=max_new,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            batch_size=args.batch_size,
            target_lengths=target_lengths,
            trim_to_target=args.trim_to_target,
            cap_tokens_by_target=args.cap_tokens_by_target,
            seq_prefix=args.seq_prefix,
        )
        vprint(f"[GEN] Raw generated (baseline)={len(bgen_raw)}")
        bgen_seqs = ["".join([c for c in s if c in AA_SET]) for s in bgen_raw]
        bgen_seqs = [s for s in bgen_seqs if len(s) > 0]
        b_counts = comp_counts(bgen_seqs)
        b_freq = comp_freqs(b_counts)
        b_ref_len = summarize_lengths(ref_seqs)
        b_len = summarize_lengths(bgen_seqs)
        b_l1 = float(np.sum(np.abs(ref_freq - b_freq)))
        b_jsd = js_divergence(ref_freq, b_freq)
        b_cos_list = []
        cos_tgt_bl = cosine_similarity(b_freq, tgt_vec)
        for s in bgen_seqs:
            if not s:
                continue
            cntb = Counter(s); Ls = len(s)
            bfreq_seq = np.array([cntb.get(a,0)/Ls for a in AA20], dtype=float)
            b_cos_list.append(cosine_similarity(bfreq_seq, tgt_vec))
        bgen_scores = [composition_score_from_args(s, args) for s in bgen_seqs]

        # Compute baseline per-sequence perplexities
        bl_ppls = compute_per_seq_perplexities(bmdl, btok, ref_seqs, batch_size=args.batch_size, seq_prefix=args.seq_prefix)

        # Plots for baseline: skip standalone; create combined only
        save_plots_combined(ref_seqs, gen_seqs, bgen_seqs, ref_freq, gen_freq, b_freq, tgt_vec, plots_dir, density=args.hist_density)

        with open(os.path.join(metrics_dir, "metrics_baseline.json"), "w") as f:
            json.dump({
                "model": "baseline",
                "n_generated": len(bgen_raw),
                "n_generated_kept": len(bgen_seqs),
                "generation_params": {
                    "max_new_tokens": max_new,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "repetition_penalty": args.repetition_penalty,
                    "match_length_dist": bool(args.match_length_dist),
                    "trim_to_target": bool(args.trim_to_target),
                    "cap_tokens_by_target": bool(args.cap_tokens_by_target),
                },
                "composition": {
                    "AAs": AA20,
                    "reference_freq": ref_freq.tolist(),
                    "generated_freq": b_freq.tolist(),
                    "l1_distance": b_l1,
                    "js_divergence": b_jsd,
                    "cosine_to_target": {
                        "baseline_aggregate": cos_tgt_bl,
                        "baseline_per_sequence": summarize_array(b_cos_list),
                    },
                },
                "composition_score": {
                    "params": {
                        "beta": args.comp_beta,
                        "epsilon": args.comp_epsilon,
                        "clip": args.comp_clip,
                        "alpha": args.comp_alpha,
                        "w_rms": args.comp_w_rms,
                        "w_softmax": args.comp_w_softmax,
                        "zero_alpha": args.comp_zero_alpha,
                    },
                    "generated_summary": summarize_array(bgen_scores),
                },
                "lengths": {
                    "reference": b_ref_len,
                    "generated": b_len,
                },
                "per_sequence_perplexity_summary": summarize_array(bl_ppls),
            }, f, indent=2)
        with open(os.path.join(args.output_dir, "generated_baseline.fasta"), "w") as f:
            for i, s in enumerate(bgen_seqs):
                f.write(f">baseline_gen_{i}\n{s}\n")
        vprint("[BASELINE] Baseline generation & metrics saved")

    vprint("[PLOTS] Generating plots")
    # Perplexity histograms (log10) - only combined
    save_ppl_histograms(ft_ppls, bl_ppls, plots_dir)

    # Boxplots for cosine & composition score (always)
    if args.baseline_model_path:
        save_cosine_boxplot(ref_cos_list, gen_cos_list, plots_dir, cos_bl_list=b_cos_list)
        save_comp_score_boxplot(ref_scores, gen_scores, plots_dir, bl_scores=bgen_scores)
    else:
        save_cosine_boxplot(ref_cos_list, gen_cos_list, plots_dir)
        save_comp_score_boxplot(ref_scores, gen_scores, plots_dir)

    print(f"Saved analysis to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
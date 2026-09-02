import os
import torch
import random
import numpy as np
import math
from collections import Counter
from reward_utils import TARGET_FREQ

# at top of functions.py
CANONICAL_AAS = set("ACDEFGHIKLMNPQRSTVWY")
SPECIAL_TOKENS = ['<start>', '<end>', '<|endoftext|>', '<pad>', '<sep>', ' ']

def remove_characters(raw: str) -> str:
    """Strip out all special tokens and whitespace."""
    seq = raw
    for tok in SPECIAL_TOKENS:
        seq = seq.replace(tok, '')
    return seq.replace('\n', '').strip()

def calculatePerplexity(input_ids,model,tokenizer):
    "This function computes perplexities for the generated sequences"
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    loss, logits = outputs[:2]
    return math.exp(loss.item())

def cosine_similarity(seq):
    """
    Compute cosine similarity between sequence amino acid composition and target frequency.
    This measures how similar the amino acid distribution of the sequence is to the target.
    Returns a value between 0 and 1, where 1 means perfect similarity.
    """
    if not seq:
        return 0.0

    seq = seq.upper()
    length = len(seq)
    counts = Counter(seq)

    # Use a stable ordering for amino acids equal to the keys in TARGET_FREQ
    aa_list = list(TARGET_FREQ.keys())
    seq_freq = np.array([counts.get(aa, 0) / length for aa in aa_list], dtype=float)
    tgt_freq = np.array([TARGET_FREQ[aa] for aa in aa_list], dtype=float)

    # Compute cosine similarity with numerical safety
    dot_product = float(np.dot(seq_freq, tgt_freq))
    norm_product = float(np.linalg.norm(seq_freq) * np.linalg.norm(tgt_freq))
    return float(dot_product / norm_product) if norm_product > 0.0 else 0.0

def parse_fasta(fp: str) -> list[str]:
    """
    Parses FASTA and returns only sequences made up entirely of canonical AAs.
    Drops any record containing non-AA characters.
    """
    cleaned_sequences = []
    with open(fp, 'r') as f:
        seq_lines = []
        for line in f:
            if line.startswith('>'):
                if seq_lines:
                    raw = ''.join(seq_lines)
                    s = remove_characters(raw)
                    if all(c in CANONICAL_AAS for c in s):
                        cleaned_sequences.append(s)
                    seq_lines = []
            else:
                seq_lines.append(line)
        # handle last record
        if seq_lines:
            raw = ''.join(seq_lines)
            s = remove_characters(raw)
            if all(c in CANONICAL_AAS for c in s):
                cleaned_sequences.append(s)
    return cleaned_sequences

def parse_fasta_with_ids(fp: str) -> list[tuple[str, str]]:
    """
    Parses FASTA and returns tuples of (ID, sequence).
    Filters for sequences made up entirely of canonical AAs.
    """
    sequences = []
    with open(fp, 'r') as f:
        seq_id = None
        seq_lines = []
        for line in f:
            if line.startswith('>'):
                if seq_id and seq_lines:
                    raw = ''.join(seq_lines)
                    s = remove_characters(raw)
                    if all(c in CANONICAL_AAS for c in s):
                        sequences.append((seq_id, s))
                seq_id = line[1:].strip()
                seq_lines = []
            else:
                seq_lines.append(line)
        # handle last record
        if seq_id and seq_lines:
            raw = ''.join(seq_lines)
            s = remove_characters(raw)
            if all(c in CANONICAL_AAS for c in s):
                sequences.append((seq_id, s))
    return sequences

def calculate_aa_composition(sequences: list[str]) -> dict:
    """Calculates the amino acid composition of a list of sequences."""
    composition = {aa: 0 for aa in CANONICAL_AAS}
    total_aas = 0
    for seq in sequences:
        for aa in seq:
            if aa in composition:
                composition[aa] += 1
                total_aas += 1
    
    if total_aas > 0:
        for aa in composition:
            composition[aa] /= total_aas
            
    return composition

def seed_everything(seed=2003):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def models_equal(model1, model2):
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        if not torch.equal(p1, p2):
            return False
    return True

def formatting_sequence(sequence):
    return "<|endoftext|>\n" + "\n".join(sequence[i:i+60] for i in range(0, len(sequence), 60)) + "\n"

def save_model_and_tokenizer(model, tokenizer, base_output_dir, iteration_num):
    save_path = os.path.join(base_output_dir, "checkpoints", f"output_iteration{iteration_num}")
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    #print(f"[INFO] Model and tokenizer saved to {save_path}")


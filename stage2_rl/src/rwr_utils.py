import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.amp import autocast, GradScaler
from datasets import Dataset, DatasetDict
from reward_utils import final_reward, LENGTH_MIN, LENGTH_MAX, TARGET_FREQ
from functions import CANONICAL_AAS
from identity_utils import compute_pair_scores, lookup_identity

import shutil
import subprocess
import tempfile


def _max_identity_to_reference(seqs, reference_fasta, min_coverage=0.5, threads=None):
    """For each sequence in `seqs`, the max sequence identity to any sequence in
    `reference_fasta`, via a single MMseqs2 easy-search (batch = query, reference =
    target). Returns a float array in [0, 1]; 0.0 for sequences with no hit (fully
    novel relative to the reference). Used to build a cross-run novelty reward:
    novelty = 1 - max_identity, so sequences far from the frozen reference pool are
    rewarded. Reference is small (the selected pool), so this stays cheap. Falls back
    to all-zeros (i.e. treat everything as novel -> no penalty) if MMseqs is
    unavailable, so training never breaks on this optional signal."""
    n = len(seqs)
    if n == 0 or not reference_fasta or not os.path.isfile(reference_fasta):
        return np.zeros(n, dtype=np.float32)
    mmseqs = shutil.which("mmseqs")
    if mmseqs is None:
        print("[WARN] Novelty reward requested but mmseqs not found; skipping (novelty=0).")
        return np.zeros(n, dtype=np.float32)

    tmp = tempfile.mkdtemp(prefix="novelty_")
    try:
        q_fa = os.path.join(tmp, "batch.fasta")
        with open(q_fa, "w") as f:
            for i, s in enumerate(seqs):
                f.write(f">q{i}\n{s}\n")
        m8 = os.path.join(tmp, "hits.m8")
        try:
            subprocess.run(
                [mmseqs, "easy-search", q_fa, reference_fasta, m8, os.path.join(tmp, "t"),
                 "--min-seq-id", "0.0", "-c", str(min_coverage), "--cov-mode", "1",
                 "-s", "6.0", "--max-seqs", "50",
                 "--threads", str(threads or 4),
                 "--format-output", "query,fident"],
                check=True, capture_output=True,
            )
        except subprocess.CalledProcessError as e:
            print(f"[WARN] Novelty search failed ({e}); skipping (novelty=0).")
            return np.zeros(n, dtype=np.float32)

        max_id = np.zeros(n, dtype=np.float32)
        if os.path.isfile(m8):
            with open(m8) as f:
                for line in f:
                    q, fid = line.rstrip("\n").split("\t")
                    idx = int(q[1:])
                    v = float(fid)
                    if v > max_id[idx]:
                        max_id[idx] = v
        return max_id
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _parse_fasta_optimized(fasta_path, length_min=None, length_max=None,
                           reward_params=None):
    """Parse FASTA with streaming and inline filtering for better performance.
    
    Args:
        fasta_path: Path to FASTA file
        length_min: Minimum sequence length (None to disable)
        length_max: Maximum sequence length (None to disable)
        reward_params: Dict with keys: beta, epsilon, clip, length_weight, alpha, w_rms, w_softmax, zero_alpha
    
    Returns:
        Dict with keys: sequence, seq_name, weight
    """
    data = {"sequence": [], "seq_name": [], "weight": []}
    stats = {"total": 0, "filtered_noncanonical": 0, "filtered_length": 0}
    
    reward_params = reward_params or {}
    
    with open(fasta_path, "r") as f:
        seq_id = None
        seq_buffer = []
        
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                # Process previous sequence
                if seq_id and seq_buffer:
                    stats["total"] += 1
                    seq = ''.join(seq_buffer)
                    
                    # Filter by canonical amino acids
                    if all(c in CANONICAL_AAS for c in seq):
                        seq_len = len(seq)
                        
                        # Filter by length range
                        if ((length_min is None or seq_len >= length_min) and
                            (length_max is None or seq_len <= length_max)):
                            # Compute reward inline
                            reward = final_reward(seq, **reward_params)
                            data["seq_name"].append(seq_id)
                            data["sequence"].append(seq)
                            data["weight"].append(reward)
                        else:
                            stats["filtered_length"] += 1
                    else:
                        stats["filtered_noncanonical"] += 1
                
                seq_id = line[1:]  # Remove '>'
                seq_buffer = []
            else:
                seq_buffer.append(line)
        
        # Process last sequence
        if seq_id and seq_buffer:
            stats["total"] += 1
            seq = ''.join(seq_buffer)
            
            if all(c in CANONICAL_AAS for c in seq):
                seq_len = len(seq)
                if ((length_min is None or seq_len >= length_min) and
                    (length_max is None or seq_len <= length_max)):
                    reward = final_reward(seq, **reward_params)
                    data["seq_name"].append(seq_id)
                    data["sequence"].append(seq)
                    data["weight"].append(reward)
                else:
                    stats["filtered_length"] += 1
            else:
                stats["filtered_noncanonical"] += 1
    
    return data, stats


def _filter_high_identity(df, threshold, identity_backend="simple", fasta_path=None, mmseqs_kwargs=None):
    """Greedy filter that keeps the highest-reward representative under a similarity ceiling."""
    if df is None or df.empty:
        return df, 0, identity_backend
    if threshold is None or threshold >= 1.0:
        return df, 0, identity_backend

    mmseqs_kwargs = mmseqs_kwargs or {}
    names = df["seq_name"].tolist()
    sequences = df["sequence"].tolist()
    backend_used, pair_scores = compute_pair_scores(
        names,
        sequences,
        fasta_path=fasta_path,
        backend=identity_backend,
        mmseqs_kwargs=mmseqs_kwargs,
    )

    min_seq_id = mmseqs_kwargs.get("min_seq_id")
    if (
        backend_used == "mmseqs"
        and min_seq_id is not None
        and min_seq_id > threshold
    ):
        print(
            f"[WARN] MMseqs2 min_seq_id ({min_seq_id:.2f}) exceeds identity threshold {threshold:.2f}; duplicates below min_seq_id may pass the filter."
        )

    sorted_df = df.sort_values("weight", ascending=False).reset_index(drop=True)
    kept_rows = []
    kept_names = []

    for _, row in sorted_df.iterrows():
        name = row["seq_name"]
        keep = True
        for kept_name in kept_names:
            identity = lookup_identity(pair_scores, name, kept_name, default=0.0)
            if identity >= threshold:
                keep = False
                break
        if keep:
            kept_rows.append(row)
            kept_names.append(name)

    filtered_df = pd.DataFrame(kept_rows)
    removed = len(sorted_df) - len(filtered_df)
    return filtered_df.reset_index(drop=True), removed, backend_used


def _permute_sequence(seq, rng):
    if len(seq) < 2:
        return seq
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def _tokenize_sequences(sequences, tokenizer, device):
    """Tokenize a batch of sequences once and move tensors to the target device."""
    return tokenizer(
        sequences,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(device)


def _log_likelihood_from_inputs(inputs, model, training, pad_token_id):
    """Compute per-sequence log-likelihood from pre-tokenized model inputs."""
    # Handle model on a different device (e.g. ref_model on cuda:1)
    model_device = next(model.parameters()).device
    orig_device = inputs["input_ids"].device
    if model_device != orig_device:
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        outputs = model(**inputs, labels=inputs["input_ids"])
        logprobs = -F.cross_entropy(
            outputs.logits[:, :-1, :].transpose(1, 2),
            inputs["input_ids"][:, 1:],
            reduction="none",
            ignore_index=pad_token_id if pad_token_id is not None else -100,
        )
        if pad_token_id is not None:
            mask = (inputs["input_ids"][:, 1:] != pad_token_id)
        else:
            mask = torch.ones_like(inputs["input_ids"][:, 1:], dtype=torch.bool)
        per_seq = (logprobs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return per_seq.to(orig_device)


def log_likelihood(
    sequences,
    model,
    tokenizer,
    device,
    batch_size=8,
    training=False,
    pad_token_id=None,
    tokenized_inputs=None,
):
    """Return per-sequence log-likelihoods (higher is better). This version computes a log-likelihood
    per sequence by masking pads and averaging over tokens for each item.
    """
    if pad_token_id is None:
        # fall back to tokenizer/model config if available
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None and hasattr(model, "config"):
            pad_token_id = getattr(model.config, "pad_token_id", None)

    if tokenized_inputs is not None:
        return _log_likelihood_from_inputs(tokenized_inputs, model, training, pad_token_id)

    seq_ll_list = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(device)

        seq_ll_list.append(
            _log_likelihood_from_inputs(inputs, model, training, pad_token_id)
        )

    return torch.cat(seq_ll_list, dim=0)


def reward_weighted_loss(pi_log_probs, ref_log_probs, weight_logits, beta):
    if ref_log_probs is not None:
        ratios = beta * (pi_log_probs - ref_log_probs)
    else:
        ratios = beta * pi_log_probs
    w = torch.softmax(weight_logits.detach(), dim=0)
    return -(w * ratios).sum() / w.sum()


def _normalize_batch_weights(raw_weights, config):
    eps = config.get("reward_norm_eps", 1e-5)
    temperature = max(config.get("reward_temperature", 0.3), eps)
    clip_value = config.get("reward_clip_value", 5.0)

    centered = raw_weights - raw_weights.mean()
    std = raw_weights.std(unbiased=False)
    if std < eps:
        std = 1.0
    normalized = centered / std
    if clip_value is not None:
        normalized = torch.clamp(normalized, -clip_value, clip_value)

    logits = normalized / temperature
    # Effective Sample Size (diagnostic only; larger is better, max=batch_size)
    with torch.no_grad():
        w_det = torch.softmax(logits.detach(), dim=0)
        ess = (w_det.sum() ** 2) / (w_det.pow(2).sum() + eps)
    stats = {
        "reward_mean": raw_weights.mean().item(),
        "reward_std": raw_weights.std(unbiased=False).item(),
        "logit_min": logits.min().item(),
        "logit_max": logits.max().item(),
        "ess": ess.item(),
        "temperature": temperature,
    }
    return logits, stats


def train(model, iteration_num, ref_model, tokenizer, train_loader, optimizer, device, config, scheduler=None):
    model.train()
    # Create scaler once per epoch / call
    scaler = GradScaler("cuda", enabled=config.get("use_amp", False))

    total_loss = 0.0
    total_batches = 0
    reward_stats = []
    kl_values = []
    accum_steps = config.get("gradient_accumulation_steps", 1)
    beta = config.get("beta_current", config.get("beta", 0.2))
    kl_coef = config.get("kl_current", config.get("kl_coef", 0.0))
    MAX_STATS_BATCHES = 100  # Prevent memory accumulation

    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(train_loader):
        # Skip batches that were fully filtered out by safe_collate
        if batch is None:
            continue
        
        # forward pass under autocast
        with autocast('cuda', enabled=config.get("use_amp", False)):
            seqs = batch["sequence"] if isinstance(batch, dict) else batch
            weights = batch["weight"].to(device)
            tokenized = _tokenize_sequences(seqs, tokenizer, device)

            pi_ll = _log_likelihood_from_inputs(
                tokenized,
                model,
                training=True,
                pad_token_id=config.get("pad_token_id"),
            )
            ref_ll = None if iteration_num == 1 or ref_model is None else \
                _log_likelihood_from_inputs(
                    tokenized,
                    ref_model,
                    training=False,
                    pad_token_id=config.get("pad_token_id"),
                )

            weight_logits, stats = _normalize_batch_weights(weights, config)
            reward_stats.append(stats)
            # Limit stats collection to prevent memory accumulation
            if len(reward_stats) > MAX_STATS_BATCHES:
                reward_stats = reward_stats[-MAX_STATS_BATCHES:]

            loss = reward_weighted_loss(pi_ll, ref_ll, weight_logits, beta)

            if ref_ll is not None:
                kl = (pi_ll - ref_ll).mean()
                kl_values.append(kl.item())
                # Apply KL clipping to prevent divergence explosion
                kl_clip_value = config.get("kl_clip_value", None)
                if kl_clip_value is not None:
                    kl_clipped = torch.min(kl, torch.tensor(kl_clip_value, device=device))
                else:
                    kl_clipped = kl
                loss = loss + kl_coef * kl_clipped
                if batch_idx % 50 == 0:
                    print(f"[DEBUG] KL divergence (step {batch_idx}): {kl.item():.4f}, Clipped: {kl_clipped.item():.4f}")

        loss = loss / accum_steps
        scaler.scale(loss).backward()

        if (batch_idx + 1) % accum_steps == 0 or batch_idx == len(train_loader) - 1:
            clip_value = config.get("gradient_clip_norm")
            if clip_value is not None:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), clip_value)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()  # Step scheduler after each optimizer update
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps
        total_batches += 1

    mean_loss = total_loss / max(total_batches, 1)
    reward_summary = {}
    if reward_stats:
        reward_summary = {
            "reward_mean": float(np.mean([s["reward_mean"] for s in reward_stats])),
            "reward_std": float(np.mean([s["reward_std"] for s in reward_stats])),
            "logit_min": min(s["logit_min"] for s in reward_stats),
            "logit_max": max(s["logit_max"] for s in reward_stats),
            "ess_mean": float(np.mean([s.get("ess", 0.0) for s in reward_stats])),
            "temperature_mean": float(np.mean([s.get("temperature", 0.0) for s in reward_stats])),
        }
    kl_mean = float(sum(kl_values) / len(kl_values)) if kl_values else 0.0

    metrics = {
        "kl_mean": kl_mean,
        "reward_summary": reward_summary,
        "beta": beta,
        "kl_coef": kl_coef,
    }

    return mean_loss, metrics


def evaluate(model, iteration_num, ref_model, tokenizer, eval_loader, device, config):
    model.eval()
    total_loss = []
    beta = config.get("beta_current", config.get("beta", 0.2))

    with torch.no_grad():
        for batch in eval_loader:
            with autocast('cuda', enabled=config.get("use_amp", False)):
                seqs = batch["sequence"]
                weights = batch["weight"].to(device)
                tokenized = _tokenize_sequences(seqs, tokenizer, device)
                pi_ll = _log_likelihood_from_inputs(
                    tokenized,
                    model,
                    training=False,
                    pad_token_id=config.get("pad_token_id"),
                )
                ref_ll = None if iteration_num == 1 or ref_model is None else \
                    _log_likelihood_from_inputs(
                        tokenized,
                        ref_model,
                        training=False,
                        pad_token_id=config.get("pad_token_id"),
                    )
                weight_logits, _ = _normalize_batch_weights(weights, config)
                loss = reward_weighted_loss(pi_ll, ref_ll, weight_logits, beta)
            total_loss.append(loss.item())

    return np.mean(total_loss)


def generate_dataset(
    iteration_num,
    label,
    base_output_dir,
    seed,
    split_percent,
    beta=0.3,
    epsilon=1e-6,
    clip=2,
    alpha=120.0,
    w_rms=1.0,
    w_softmax=1.0,
    zero_alpha=10.0,
    rel_boost=0.0,
    rel_floor=0.005,
    composition_mode="differentiated",
    length_weight=0.0,
    length_filter_enabled=True,
    length_filter_min=LENGTH_MIN,
    length_filter_max=LENGTH_MAX,
    init_quantile_base=0.7,
    init_quantile_increment=0.05,
    init_quantile_cap=0.75,
    keep_min_frac=0.25,
    min_keep_n=100,
    reinject_frac=0.2,
    pulse_include_frac=0.15,
    pulse_suffix="_pulse",
    dynamic_underrep=False,
    identity_threshold=0.85,
    identity_backend="simple",
    mmseqs_min_seq_id=0.3,
    mmseqs_min_coverage=0.6,
    mmseqs_threads=None,
    permute_frac=0.0,
    digestibility_max_gap_filter=None,
    novelty_reference_fasta=None,
    novelty_weight=0.0,
    novelty_min_coverage=0.5,
):
    fasta_dir = os.path.join(base_output_dir, "fasta")
    expected_path = os.path.join(fasta_dir, f"seq_gen_{label}_iteration{iteration_num-1}.fasta")
    if not os.path.isfile(expected_path):
        raise FileNotFoundError(f"Expected FASTA file for iteration {iteration_num-1} not found at {expected_path}")
    fasta_path = expected_path

    # Set length bounds for filtering
    length_min = None
    length_max = None
    if length_filter_enabled:
        if length_filter_min is not None and length_filter_min > 0:
            length_min = length_filter_min
        else:
            length_min = 0
        if length_filter_max is not None and length_filter_max > 0:
            length_max = length_filter_max
    
    # Prepare reward parameters for optimized parser
    reward_params = {
        "beta": beta,
        "epsilon": epsilon,
        "clip": clip,
        "alpha": alpha,
        "w_rms": w_rms,
        "w_softmax": w_softmax,
        "zero_alpha": zero_alpha,
        "rel_boost": rel_boost,
        "rel_floor": rel_floor,
        "composition_mode": composition_mode,
        "length_weight": length_weight,
    }
    
    # Use optimized streaming parser (3-5x faster)
    data, parse_stats = _parse_fasta_optimized(
        fasta_path, 
        length_min=length_min, 
        length_max=length_max,
        reward_params=reward_params
    )
    
    # Parse canonical-only pool for fallback (without length filter)
    canon_pool, _ = _parse_fasta_optimized(
        fasta_path,
        length_min=None,
        length_max=None,
        reward_params=reward_params
    )

    total_records = parse_stats["total"]
    print(
        f"[INFO] Dataset filtering: kept={len(data['sequence'])}/{total_records} | "
        f"noncanonical_filtered={parse_stats['filtered_noncanonical']} | "
        f"length_filtered={parse_stats['filtered_length']}"
    )

    # Use a DataFrame so we can robustly relax filtering if it removes everything
    df = pd.DataFrame(data)
    canon_df = pd.DataFrame(canon_pool)

    # If strict filters removed everything, relax length constraint and use canonical-only pool
    if df.empty and not canon_df.empty:
        print("[WARN] Length + canonical filtering produced an empty dataset. Relaxing length constraint (using all canonical sequences).")
        # Recompute rewards for canonical pool
        canon_df["weight"] = canon_df["sequence"].apply(
            lambda s: final_reward(
                s,
                beta=beta,
                epsilon=epsilon,
                clip=clip,
                length_weight=length_weight,
                alpha=alpha,
                w_rms=w_rms,
                w_softmax=w_softmax,
                zero_alpha=zero_alpha,
                rel_boost=rel_boost,
                rel_floor=rel_floor,
                composition_mode=composition_mode,
            )
        )
        df = canon_df.copy().reset_index(drop=True)
    # Drop duplicate sequences early to avoid overweighting cloned generations
    if not df.empty:
        before = len(df)
        df = df.drop_duplicates(subset=["sequence"]).reset_index(drop=True)
        removed_dups = before - len(df)
        if removed_dups > 0:
            print(f"[INFO] Removed {removed_dups} duplicate sequences from baseline pool.")
    # Hard digestibility filter: drop sequences with max uncleavable gap above threshold.
    # Prevents bad-gap sequences from ever carrying weight in the update.
    if digestibility_max_gap_filter is not None and not df.empty:
        from reward_utils import digestibility_score as _dig_score, REWARD_CONFIG as _RC
        _ref = _RC.get("digestibility_max_gap_ref", 20.0)
        def _max_gap(seq):
            # Re-use internal helpers via digestibility_score internals
            from reward_utils import _cleavage_sites, _fragment_lengths, _PEPSIN_P1, _TRYPSIN_P1
            pep  = _cleavage_sites(seq, _PEPSIN_P1, block_before_p=False)
            tryp = _cleavage_sites(seq, _TRYPSIN_P1, block_before_p=True)
            sites = sorted(set(pep) | set(tryp))
            frags = _fragment_lengths(len(seq), sites)
            return max(frags) if frags else len(seq)
        before_dig = len(df)
        gaps = df["sequence"].apply(_max_gap)
        mask = gaps <= digestibility_max_gap_filter
        df = df[mask].reset_index(drop=True)
        removed_dig = before_dig - len(df)
        if removed_dig > 0:
            print(f"[INFO] Digestibility filter (max_gap<={digestibility_max_gap_filter}) removed {removed_dig}/{before_dig} sequences.")

    # Cross-run novelty reward (soft): reward sequences that are FAR from a frozen
    # reference pool (e.g. the already-selected diverse pool), so parallel seeds are
    # pushed into regions we don't already cover. Scale by the batch reward std so
    # novelty_weight is interpretable as "fraction of a reward-std per unit novelty"
    # and is robust to the absolute reward scale. Off unless a reference + weight given.
    if novelty_weight and novelty_weight > 0 and novelty_reference_fasta and not df.empty:
        max_id = _max_identity_to_reference(
            df["sequence"].tolist(), novelty_reference_fasta,
            min_coverage=novelty_min_coverage, threads=mmseqs_threads,
        )
        novelty = 1.0 - max_id  # in [0,1]; 1 = fully novel vs reference
        w = df["weight"].astype(float).to_numpy()
        scale = float(np.std(w)) or 1.0
        df["weight"] = w + novelty_weight * scale * novelty
        print(
            f"[INFO] Novelty reward applied (weight={novelty_weight}, ref="
            f"{os.path.basename(novelty_reference_fasta)}): "
            f"mean novelty={float(np.mean(novelty)):.3f}, "
            f"frac >=0.9 identity to ref={float(np.mean(max_id >= 0.9)):.3f}"
        )

    df_original = df.copy()

    # Optional: read diversity pulse file if present (use optimized parser)
    df_pulse = pd.DataFrame(columns=["sequence", "seq_name", "weight"])  # default empty
    if pulse_suffix:
        pulse_path = os.path.join(fasta_dir, f"seq_gen_{label}_iteration{iteration_num-1}{pulse_suffix}.fasta")
        if os.path.isfile(pulse_path):
            # Use optimized streaming parser
            p_data, _ = _parse_fasta_optimized(
                pulse_path,
                length_min=length_min,
                length_max=length_max,
                reward_params=reward_params
            )
            df_pulse = pd.DataFrame(p_data)
            if not df_pulse.empty:
                before_p = len(df_pulse)
                df_pulse = df_pulse.drop_duplicates(subset=["sequence"]).reset_index(drop=True)
                removed_p = before_p - len(df_pulse)
                if removed_p > 0:
                    print(f"[INFO] Removed {removed_p} duplicate sequences from pulse pool.")
            if not df_pulse.empty:
                print(f"[INFO] Diversity pulse loaded: {len(df_pulse)} sequences from {os.path.basename(pulse_path)}")

    # Keep only the top reward quantile to focus training on composition-faithful samples.
    # If the quantile filter removes all sequences, progressively relax the quantile.
    weights = np.array(df["weight"], dtype=np.float32)
    if len(weights) >= 10:
        # Anneal initial quantile with iteration (keeps diversity early)
        init_q = min(init_quantile_cap, init_quantile_base + init_quantile_increment * iteration_num)
        min_q = 0.10
        step = 0.05
        q = init_q
        thresh_init = float(np.quantile(weights, q))
        mask_keep = df["weight"] >= thresh_init
        filtered_df = df[mask_keep]

        # Lower the quantile until we hit minimum size/frac or reach min_q
        target_min = max(min_keep_n, int(keep_min_frac * len(df)))
        while (filtered_df.shape[0] < target_min) and (q > min_q):
            q = max(min_q, q - step)
            thresh = float(np.quantile(weights, q))
            filtered_df = df[df["weight"] >= thresh]

        if filtered_df.shape[0] == 0:
            # As a last resort, keep the top-N sequences by reward to avoid crashing.
            # Choose N as 10% of all sequences but at least 1 and at most 50.
            keep_n = max(1, int(len(df) * 0.1))
            keep_n = min(keep_n, 50)
            idx = np.argsort(weights)[::-1][:keep_n]
            filtered_df = df.iloc[idx]
            print(f"[WARN] Reward-based filtering removed all sequences even after relaxing quantile. Falling back to top-{keep_n} sequences.")
        else:
            thresh = float(np.quantile(weights, q))
            print(f"[INFO] Filtered dataset with reward quantile {q:.2f} (>= {thresh:.4f}); remaining={filtered_df.shape[0]} (target_min={target_min})")

    # Collect all additions first, then concat once (30% faster)
        additions = [filtered_df]
        removed_df = df_original.loc[~df_original.index.isin(filtered_df.index)]
        
        # Diversity reinjection: add back a small random subset of removed samples
        if not removed_df.empty and reinject_frac > 0:
            reinject_n = max(0, int(reinject_frac * len(removed_df)))
            if reinject_n > 0:
                reinject_samples = removed_df.sample(n=min(reinject_n, len(removed_df)), random_state=seed)
                additions.append(reinject_samples)
                print(f"[INFO] Reinjected {len(reinject_samples)} sequences for diversity.")

        # Composition-preserving permutation augmentation (optional)
        if permute_frac and not filtered_df.empty:
            rng = np.random.default_rng(seed + iteration_num)
            permute_n = max(0, int(permute_frac * len(filtered_df)))
            if permute_n > 0:
                sample_idx = rng.choice(filtered_df.index, size=min(permute_n, len(filtered_df)), replace=False)
                permuted_rows = []
                for idx in sample_idx:
                    row = filtered_df.loc[idx]
                    perm_seq = _permute_sequence(row["sequence"], rng)
                    if perm_seq == row["sequence"]:
                        continue
                    permuted_rows.append({
                        "sequence": perm_seq,
                        "seq_name": f"{row['seq_name']}_perm",
                        "weight": row["weight"],
                    })
                if permuted_rows:
                    additions.append(pd.DataFrame(permuted_rows))
                    print(f"[INFO] Added {len(permuted_rows)} permuted sequences (permute_frac={permute_frac}).")

        # Dynamic underrepresented AA reinforcement beyond the rare set (optional)
        # Compute approximate composition over filtered_df and compare to target frequencies
        if dynamic_underrep and not filtered_df.empty:
            aa_list = list(TARGET_FREQ.keys())
            # Count occurrences across all sequences
            counts = {aa: 0 for aa in aa_list}
            total = 0
            for seq in filtered_df["sequence"]:
                total += len(seq)
                for aa in aa_list:
                    counts[aa] += seq.count(aa)
            if total > 0:
                comp = {aa: counts[aa] / float(total) for aa in aa_list}
                # Find AAs underrepresented below 60% of target
                underrep = [aa for aa in aa_list if TARGET_FREQ.get(aa, 0) > 0 and comp.get(aa, 0) < 0.6 * TARGET_FREQ[aa]]
                if underrep:
                    dyn_frac = 0.20
                    dyn_min = max(1, int(dyn_frac * max(1, filtered_df.shape[0])))
                    for aa in underrep:
                        have = filtered_df["sequence"].str.contains(aa).sum()
                        if have < dyn_min:
                            need = dyn_min - have
                            candidates = removed_df[removed_df["sequence"].str.contains(aa)]
                            if not candidates.empty:
                                add_n = min(need, len(candidates))
                                add_samples = candidates.sample(n=add_n, random_state=seed)
                                additions.append(add_samples)
                                print(f"[INFO] Dynamically added {add_n} sequences for underrepresented AA '{aa}'.")

        # Include a fraction of the pulse sequences regardless of reward
        if not df_pulse.empty and pulse_include_frac > 0:
            n_add = max(1, int(pulse_include_frac * max(1, filtered_df.shape[0])))
            add_samples = df_pulse.sample(n=min(n_add, len(df_pulse)), random_state=seed)
            additions.append(add_samples)
            print(f"[INFO] Added {len(add_samples)} diversity-pulse sequences (pulse_include_frac={pulse_include_frac}).")
        
        # Single concat operation instead of multiple (much faster)
        if len(additions) > 1:
            filtered_df = pd.concat(additions, axis=0).drop_duplicates().reset_index(drop=True)

        df = filtered_df.reset_index(drop=True)

    if identity_threshold is not None and identity_threshold < 1.0 and not df.empty:
        mmseqs_opts = {
            "min_seq_id": mmseqs_min_seq_id,
            "min_coverage": mmseqs_min_coverage,
            "threads": mmseqs_threads,
        }
        df_filtered, removed_similar, identity_backend_used = _filter_high_identity(
            df,
            identity_threshold,
            identity_backend=identity_backend,
            fasta_path=fasta_path,
            mmseqs_kwargs=mmseqs_opts,
        )
        if removed_similar > 0:
            print(
                f"[INFO] Identity filter removed {removed_similar} sequences (threshold={identity_threshold:.2f}, backend={identity_backend_used})."
            )
        df = df_filtered

    dataset = Dataset.from_pandas(df)

    shuffled = dataset.shuffle(seed=seed)
    split = int(len(shuffled) * (1 - split_percent))

    return DatasetDict({
        "train": shuffled.select(range(split)),
        "eval": shuffled.select(range(split, len(shuffled)))
    })

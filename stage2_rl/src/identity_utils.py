import os
import subprocess
import tempfile
import numpy as np


def _simple_identity(seq_a, seq_b):
    if not seq_a and not seq_b:
        return 1.0
    max_len = max(len(seq_a), len(seq_b))
    if max_len == 0:
        return 1.0
    matches = sum(1 for a, b in zip(seq_a, seq_b) if a == b)
    return matches / float(max_len)


def _normalize_coverage(value):
    cov = float(value)
    if cov > 1.0:
        cov = cov / 100.0
    return np.clip(cov, 0.0, 1.0)


def _compute_simple_pairs(names, sequences):
    pair_scores = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = tuple(sorted((names[i], names[j])))
            pair_scores[key] = _simple_identity(sequences[i], sequences[j])
    return pair_scores


def _run_mmseqs_easy_search(fasta_path, include_ids=None, min_seq_id=0.0, min_coverage=0.6, threads=None):
    include_ids = set(include_ids) if include_ids is not None else None
    with tempfile.TemporaryDirectory() as run_dir:
        tmp_dir = os.path.join(run_dir, "tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        out_path = os.path.join(run_dir, "mmseqs_pairs.tsv")
        cmd = [
            "mmseqs",
            "easy-search",
            fasta_path,
            fasta_path,
            out_path,
            tmp_dir,
            "--min-seq-id",
            str(min_seq_id),
            "--format-output",
            "query,target,pident,qcov,tcov",
        ]
        if threads:
            cmd.extend(["--threads", str(threads)])
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"MMseqs2 easy-search failed with code {result.returncode}: {result.stderr.strip()}"
            )

        pair_scores = {}
        with open(out_path, "r") as handle:
            for line in handle:
                parts = line.rstrip().split("\t")
                if len(parts) < 5:
                    continue
                query, target, pident, qcov, tcov = parts[:5]
                if query == target:
                    continue
                if include_ids is not None and (query not in include_ids or target not in include_ids):
                    continue
                qcov = _normalize_coverage(qcov)
                tcov = _normalize_coverage(tcov)
                if min_coverage and (qcov < min_coverage or tcov < min_coverage):
                    continue
                ident_val = float(pident) / 100.0
                key = tuple(sorted((query, target)))
                prev = pair_scores.get(key)
                if prev is None or ident_val > prev:
                    pair_scores[key] = ident_val
    return pair_scores


def compute_pair_scores(names, sequences, fasta_path=None, backend="simple", mmseqs_kwargs=None):
    mmseqs_kwargs = mmseqs_kwargs or {}
    backend_used = backend
    if backend == "mmseqs":
        if not fasta_path:
            raise ValueError("MMseqs2 backend requires a FASTA file path")
        try:
            pair_scores = _run_mmseqs_easy_search(
                fasta_path,
                include_ids=names,
                min_seq_id=mmseqs_kwargs.get("min_seq_id", 0.0),
                min_coverage=mmseqs_kwargs.get("min_coverage", 0.6),
                threads=mmseqs_kwargs.get("threads"),
            )
        except (FileNotFoundError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"[WARN] MMseqs2 identity failed ({exc}); falling back to simple metric.")
            backend_used = "simple"
            pair_scores = _compute_simple_pairs(names, sequences)
    else:
        backend_used = "simple"
        pair_scores = _compute_simple_pairs(names, sequences)
    return backend_used, pair_scores


def identity_stats_from_pairs(pair_scores):
    if not pair_scores:
        return 0.0, 0.0, 0
    identities = np.array(list(pair_scores.values()), dtype=np.float32)
    avg_identity = float(np.mean(identities))
    avg_distance = float(np.mean(1.0 - identities))
    return avg_identity, avg_distance, len(identities)


def lookup_identity(pair_scores, name_a, name_b, default=0.0):
    return pair_scores.get(tuple(sorted((name_a, name_b))), default)
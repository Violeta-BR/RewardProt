import argparse
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from identity_utils import compute_pair_scores


@dataclass
class CheckpointSpec:
    name: str
    source: str
    iteration: int
    fasta_path: str
    detailed_metrics_path: str


def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _quantized_iteration(max_iterations: int, fraction: float) -> int:
    fraction = max(0.0, min(1.0, fraction))
    return int(round(max_iterations * fraction))


def _run(cmd: List[str], cwd: Optional[str] = None) -> None:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Command failed: {}\nstdout:\n{}\nstderr:\n{}".format(
                " ".join(cmd), proc.stdout, proc.stderr
            )
        )


def _maybe_generate_base_arm(
    args,
    run_dir: str,
    fasta_dir: str,
    metrics_dir: str,
) -> Optional[CheckpointSpec]:
    if not args.base_model_dir:
        print("[WARN] --base_model_dir not provided; skipping base ProtGPT2 arm.")
        return None

    if not os.path.isdir(args.base_model_dir):
        print(f"[WARN] base model path does not exist: {args.base_model_dir}; skipping base arm.")
        return None

    suffix = args.base_suffix
    base_name = "base_protgpt2"
    fasta_path = os.path.join(fasta_dir, f"seq_gen_{args.base_label}_iteration0{suffix}.fasta")
    detailed_metrics_path = os.path.join(metrics_dir, f"detailed_metrics_iteration_0{suffix}.json")

    if (not os.path.exists(fasta_path)) or os.path.getsize(fasta_path) == 0:
        print("[INFO] Generating base ProtGPT2 FASTA for biological evaluation.")
        cmd = [
            args.python_bin,
            os.path.join(args.repo_dir, "src", "seq_gen.py"),
            "--iteration_num",
            "0",
            "--label",
            args.base_label,
            "--model_dir",
            args.base_model_dir,
            "--run_id",
            args.run_id,
            "--target_freq_path",
            args.target_freq_path,
            "--num_rounds",
            str(args.gen_num_rounds),
            "--max_new_tokens",
            str(args.gen_max_new_tokens),
            "--top_p",
            str(args.gen_top_p),
            "--temperature",
            str(args.gen_temperature),
            "--repetition_penalty",
            str(args.gen_repetition_penalty),
            "--target_valid_sequences",
            str(args.gen_target_valid_sequences),
            "--seed",
            str(args.seed + 777),
            "--suffix",
            suffix,
        ]
        _run(cmd)

    if (not os.path.exists(detailed_metrics_path)) or os.path.getsize(detailed_metrics_path) == 0:
        print("[INFO] Logging base ProtGPT2 metrics for biological evaluation.")
        cmd = [
            args.python_bin,
            os.path.join(args.repo_dir, "src", "log_metrics.py"),
            "--fasta_file",
            fasta_path,
            "--iteration",
            "0",
            "--run_id",
            args.run_id,
            "--model_dir",
            args.base_model_dir,
            "--target_freq_path",
            args.target_freq_path,
            "--perplexity_source",
            "reference",
            "--suffix",
            suffix,
            "--identity_backend",
            args.identity_backend,
            "--mmseqs_min_seq_id",
            str(args.mmseqs_min_seq_id),
            "--mmseqs_min_coverage",
            str(args.mmseqs_min_coverage),
            "--mmseqs_threads",
            str(args.mmseqs_threads),
        ]
        _run(cmd)

    return CheckpointSpec(
        name=base_name,
        source="base",
        iteration=0,
        fasta_path=fasta_path,
        detailed_metrics_path=detailed_metrics_path,
    )


def _collect_aligned_specs(args, run_dir: str) -> List[CheckpointSpec]:
    fasta_dir = os.path.join(run_dir, "fasta")
    metrics_dir = os.path.join(run_dir, "metrics")

    fractions = [float(x.strip()) for x in args.checkpoint_fractions.split(",") if x.strip()]

    fasta_pat = re.compile(rf"^seq_gen_{re.escape(args.alignment_label)}_iteration(\d+)\.fasta$")
    metrics_pat = re.compile(r"^detailed_metrics_iteration_(\d+)\.json$")

    fasta_iters = set()
    metrics_iters = set()

    if os.path.isdir(fasta_dir):
        for name in os.listdir(fasta_dir):
            match = fasta_pat.match(name)
            if match:
                fasta_iters.add(int(match.group(1)))

    if os.path.isdir(metrics_dir):
        for name in os.listdir(metrics_dir):
            match = metrics_pat.match(name)
            if match:
                metrics_iters.add(int(match.group(1)))

    available_iters = sorted(fasta_iters & metrics_iters)

    # Auto-detect actual max iteration from available data, not from config.
    actual_max_iter = max(available_iters) if available_iters else args.max_iterations
    target_iters = sorted(set(_quantized_iteration(actual_max_iter, frac) for frac in fractions))

    if available_iters:
        remap_notes = []
        chosen_iters = []
        for target in target_iters:
            lower_or_equal = [it for it in available_iters if it <= target]
            chosen = lower_or_equal[-1] if lower_or_equal else available_iters[0]
            chosen_iters.append(chosen)
            if chosen != target:
                remap_notes.append((target, chosen))

        if remap_notes:
            msg = ", ".join(f"{src}->{dst}" for src, dst in sorted(set(remap_notes)))
            print(f"[INFO] Auto-detected max iteration {actual_max_iter} from available data (config says {args.max_iterations})")
            print(f"[INFO] Requested checkpoints remapped to available iterations: {msg}")

        iters = sorted(set(chosen_iters))
    else:
        iters = target_iters

    specs: List[CheckpointSpec] = []
    for it in iters:
        fasta_path = os.path.join(fasta_dir, f"seq_gen_{args.alignment_label}_iteration{it}.fasta")
        detailed_metrics_path = os.path.join(metrics_dir, f"detailed_metrics_iteration_{it}.json")
        if not os.path.exists(fasta_path):
            print(f"[WARN] Missing FASTA for iteration {it}: {fasta_path}; skipping this checkpoint.")
            continue
        if not os.path.exists(detailed_metrics_path):
            print(f"[WARN] Missing detailed metrics for iteration {it}: {detailed_metrics_path}; skipping this checkpoint.")
            continue
        name = f"aligned_iter_{it}"
        specs.append(
            CheckpointSpec(
                name=name,
                source="aligned",
                iteration=it,
                fasta_path=fasta_path,
                detailed_metrics_path=detailed_metrics_path,
            )
        )
    return specs


def _load_detailed_metrics(path: str) -> List[Dict]:
    with open(path, "r") as handle:
        return json.load(handle)


def _sample_records(records: List[Dict], sample_size: int, seed: int) -> List[Dict]:
    if len(records) <= sample_size:
        return list(records)
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    keep = sorted(idx[:sample_size])
    return [records[i] for i in keep]


def _prepare_sequence_records(specs: List[CheckpointSpec], sample_size: int, seed: int) -> pd.DataFrame:
    rows: List[Dict] = []
    for pos, spec in enumerate(specs):
        detailed = _load_detailed_metrics(spec.detailed_metrics_path)
        sampled = _sample_records(detailed, sample_size=sample_size, seed=seed + 37 * (pos + 1))
        for rec in sampled:
            rows.append(
                {
                    "checkpoint": spec.name,
                    "source": spec.source,
                    "iteration": spec.iteration,
                    "id": rec.get("id", ""),
                    "sequence": rec.get("sequence", ""),
                    "reward": float(rec.get("reward", float("nan"))),
                    "composition_score": float(rec.get("composition_score", float("nan"))),
                    "length": float(rec.get("length", float("nan"))),
                    "solubility_score": float(rec.get("solubility_score", float("nan"))),
                    "perplexity": float(rec.get("perplexity", float("nan"))),
                }
            )
    return pd.DataFrame(rows)


def _write_fasta(records: pd.DataFrame, path: str) -> None:
    with open(path, "w") as handle:
        for i, row in records.iterrows():
            rid = row["id"] if row["id"] else f"seq_{i}"
            handle.write(f">{rid}\n{row['sequence']}\n")


def _parse_iupred_output(output: str) -> Dict[str, List[float]]:
    current_id = None
    by_seq: Dict[str, List[float]] = {}
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            current_id = line[1:].strip()
            by_seq.setdefault(current_id, [])
            continue
        if line.startswith("#"):
            continue
        toks = line.split()
        if len(toks) < 3:
            continue
        if not toks[0].isdigit():
            continue
        try:
            score = float(toks[2])
        except ValueError:
            continue
        if current_id is not None:
            by_seq.setdefault(current_id, []).append(score)
    return by_seq


def _run_iupred_one(sequence: str, iupred_cmd: str, mode: str = "long") -> List[float]:
    with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as tmp:
        tmp.write(">seq\n")
        tmp.write(sequence)
        tmp.write("\n")
        tmp_path = tmp.name

    try:
        # IUPred3's default Savitzky-Golay smoothing can fail on short sequences.
        # Try default first, then retry with smoothing disabled.
        cmd_candidates = [
            [iupred_cmd, tmp_path, mode],
            [iupred_cmd, tmp_path, mode, "-s", "no"],
        ]
        if len(sequence) < 19:
            cmd_candidates = [
                [iupred_cmd, tmp_path, mode, "-s", "no"],
                [iupred_cmd, tmp_path, mode],
            ]

        last_err = ""
        for cmd in cmd_candidates:
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode != 0:
                last_err = proc.stderr.strip()
                continue

            scores: List[float] = []
            for stream in (proc.stdout, proc.stderr):
                for raw in stream.splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    toks = line.split()
                    if len(toks) < 3 or not toks[0].isdigit():
                        continue
                    try:
                        scores.append(float(toks[2]))
                    except ValueError:
                        continue

            if scores:
                return scores

            last_err = "IUPred3 output could not be parsed."

        raise RuntimeError(f"IUPred3 failed: {last_err}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _add_disorder_metrics(df: pd.DataFrame, args) -> pd.DataFrame:
    if df.empty:
        return df
    try:
        disorder_fraction = []
        long_disorder_flag = []
        for idx, row in df.iterrows():
            try:
                seq_scores = _run_iupred_one(str(row["sequence"]), args.iupred3_cmd, mode=args.iupred_mode)
            except Exception as seq_exc:
                print(f"[WARN] IUPred3 failed for sequence {row.get('id', idx)} ({seq_exc}); using NaN disorder values.")
                disorder_fraction.append(float("nan"))
                long_disorder_flag.append(float("nan"))
                continue

            arr = np.array(seq_scores, dtype=float)
            dis_mask = arr >= args.disorder_threshold
            frac = float(np.mean(dis_mask))

            longest = 0
            cur = 0
            for val in dis_mask:
                if val:
                    cur += 1
                    longest = max(longest, cur)
                else:
                    cur = 0
            long_flag = 1.0 if longest >= args.long_disorder_min_len else 0.0

            disorder_fraction.append(frac)
            long_disorder_flag.append(long_flag)

        df = df.copy()
        df["disorder_fraction"] = disorder_fraction
        df["long_disorder_flag"] = long_disorder_flag
        return df
    except Exception as exc:
        print(f"[WARN] Disorder prediction failed ({exc}); filling NaN disorder metrics.")
        df = df.copy()
        df["disorder_fraction"] = float("nan")
        df["long_disorder_flag"] = float("nan")
        return df


def _to_cpu_float(x) -> Optional[float]:
    if x is None:
        return None
    try:
        if hasattr(x, "detach"):
            x = x.detach().cpu().float().numpy()
        x = np.array(x)
        if x.size == 0:
            return None
        return float(np.nanmean(x))
    except Exception:
        return None


def _add_structure_metrics(df: pd.DataFrame, args) -> pd.DataFrame:
    if args.structure_backend == "none":
        df = df.copy()
        df["plddt_mean"] = np.nan
        df["ptm"] = np.nan
        df["pae_mean"] = np.nan
        return df

    try:
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding
    except Exception as exc:
        print(f"[WARN] Structure backend unavailable ({exc}); writing NaN structure metrics.")
        df = df.copy()
        df["plddt_mean"] = np.nan
        df["ptm"] = np.nan
        df["pae_mean"] = np.nan
        return df

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading structure model {args.structure_model_name} on {device}.")

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.structure_model_name, local_files_only=True)
        model = EsmForProteinFolding.from_pretrained(args.structure_model_name, local_files_only=True)
    except Exception as exc:
        print(f"[WARN] Structure model not available in local cache ({exc}); writing NaN structure metrics.")
        df = df.copy()
        df["plddt_mean"] = np.nan
        df["ptm"] = np.nan
        df["pae_mean"] = np.nan
        return df

    model = model.to(device)
    model.eval()

    plddt_vals = []
    ptm_vals = []
    pae_vals = []

    with torch.no_grad():
        for _, row in df.iterrows():
            seq = str(row["sequence"])
            if not seq:
                plddt_vals.append(np.nan)
                ptm_vals.append(np.nan)
                pae_vals.append(np.nan)
                continue

            inputs = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model(**inputs)

            plddt = None
            if hasattr(out, "plddt"):
                plddt = _to_cpu_float(out.plddt)
            elif isinstance(out, dict) and "plddt" in out:
                plddt = _to_cpu_float(out["plddt"])

            ptm = None
            if hasattr(out, "ptm"):
                ptm = _to_cpu_float(out.ptm)
            elif isinstance(out, dict) and "ptm" in out:
                ptm = _to_cpu_float(out["ptm"])

            pae = None
            if hasattr(out, "predicted_aligned_error"):
                pae = _to_cpu_float(out.predicted_aligned_error)
            elif isinstance(out, dict) and "predicted_aligned_error" in out:
                pae = _to_cpu_float(out["predicted_aligned_error"])

            plddt_vals.append(plddt if plddt is not None else np.nan)
            ptm_vals.append(ptm if ptm is not None else np.nan)
            pae_vals.append(pae if pae is not None else np.nan)

    df = df.copy()
    df["plddt_mean"] = plddt_vals
    df["ptm"] = ptm_vals
    df["pae_mean"] = pae_vals
    return df


def _find_cleavage_positions(seq: str, protease: str) -> List[int]:
    seq = seq.upper()
    positions = []

    # Cut after residue index i (fragment boundary at i+1).
    if protease == "trypsin":
        for i, aa in enumerate(seq[:-1]):
            if aa in {"K", "R"} and seq[i + 1] != "P":
                positions.append(i + 1)
    elif protease == "chymotrypsin":
        for i, aa in enumerate(seq[:-1]):
            if aa in {"F", "W", "Y", "L"} and seq[i + 1] != "P":
                positions.append(i + 1)
    elif protease == "pepsin":
        for i, aa in enumerate(seq[:-1]):
            if aa in {"F", "L", "W", "Y"}:
                positions.append(i + 1)
    else:
        raise ValueError(f"Unsupported protease: {protease}")

    return positions


def _fragments_from_cleavage_positions(seq_len: int, cuts: List[int]) -> List[int]:
    if seq_len <= 0:
        return []
    if not cuts:
        return [seq_len]
    cuts = sorted(set(c for c in cuts if 0 < c < seq_len))
    points = [0] + cuts + [seq_len]
    return [points[i + 1] - points[i] for i in range(len(points) - 1)]


def _add_digestibility_metrics(df: pd.DataFrame, args) -> pd.DataFrame:
    proteases = [p.strip().lower() for p in args.proteases.split(",") if p.strip()]
    if not proteases:
        proteases = ["trypsin"]

    digest_rows = []
    for _, row in df.iterrows():
        seq = str(row["sequence"])
        if not seq:
            digest_rows.append(
                {
                    "cleavage_sites_per_100aa": np.nan,
                    "expected_fragment_count": np.nan,
                    "expected_fragment_mean_len": np.nan,
                    "long_fragment_fraction": np.nan,
                }
            )
            continue

        per_protease = []
        for p in proteases:
            cuts = _find_cleavage_positions(seq, p)
            frags = _fragments_from_cleavage_positions(len(seq), cuts)
            long_frac = float(np.mean(np.array(frags) >= args.long_fragment_len)) if frags else np.nan
            per_protease.append(
                {
                    "sites": len(cuts),
                    "sites_per_100": 100.0 * len(cuts) / max(len(seq), 1),
                    "frag_count": len(frags),
                    "frag_mean": float(np.mean(frags)) if frags else np.nan,
                    "long_frac": long_frac,
                }
            )

        digest_rows.append(
            {
                "cleavage_sites_per_100aa": float(np.mean([x["sites_per_100"] for x in per_protease])),
                "expected_fragment_count": float(np.mean([x["frag_count"] for x in per_protease])),
                "expected_fragment_mean_len": float(np.mean([x["frag_mean"] for x in per_protease])),
                "long_fragment_fraction": float(np.mean([x["long_frac"] for x in per_protease])),
            }
        )

    digest_df = pd.DataFrame(digest_rows)
    out = df.copy()
    for col in digest_df.columns:
        out[col] = digest_df[col]
    return out


def _cluster_stats_one_checkpoint(df_ckpt: pd.DataFrame, args) -> Dict[str, float]:
    seqs = df_ckpt["sequence"].tolist()
    ids = [str(x) for x in df_ckpt["id"].tolist()]
    n = len(seqs)
    if n <= 1:
        return {
            "cluster_count": float(n),
            "largest_cluster_fraction": 1.0 if n == 1 else 0.0,
            "avg_within_cluster_identity": np.nan,
            "identity_backend_used": "na",
        }

    # Build identity map (mmseqs preferred, simple fallback inside utility).
    with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as tmp:
        tmp_fasta = tmp.name
    try:
        with open(tmp_fasta, "w") as handle:
            for sid, seq in zip(ids, seqs):
                handle.write(f">{sid}\n{seq}\n")

        backend_used, pair_scores = compute_pair_scores(
            ids,
            seqs,
            fasta_path=tmp_fasta,
            backend=args.identity_backend,
            mmseqs_kwargs={
                "min_seq_id": args.mmseqs_min_seq_id,
                "min_coverage": args.mmseqs_min_coverage,
                "threads": args.mmseqs_threads,
            },
        )

        # Connected components at identity threshold as a clustering proxy.
        parent = {sid: sid for sid in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra = find(a)
            rb = find(b)
            if ra != rb:
                parent[rb] = ra

        for (a, b), ident in pair_scores.items():
            if ident >= args.cluster_identity_threshold:
                union(a, b)

        clusters: Dict[str, List[str]] = {}
        for sid in ids:
            root = find(sid)
            clusters.setdefault(root, []).append(sid)

        cluster_sizes = [len(v) for v in clusters.values()]
        largest_cluster_fraction = max(cluster_sizes) / float(n) if cluster_sizes else np.nan

        # Average pairwise identity only for pairs in same cluster.
        sid_to_cluster = {}
        for cidx, members in enumerate(clusters.values()):
            for sid in members:
                sid_to_cluster[sid] = cidx

        within_id = []
        for (a, b), ident in pair_scores.items():
            if sid_to_cluster.get(a) == sid_to_cluster.get(b):
                within_id.append(ident)

        return {
            "cluster_count": float(len(clusters)),
            "largest_cluster_fraction": float(largest_cluster_fraction),
            "avg_within_cluster_identity": float(np.mean(within_id)) if within_id else np.nan,
            "identity_backend_used": backend_used,
        }
    finally:
        if os.path.exists(tmp_fasta):
            os.remove(tmp_fasta)


def _add_diversity_summary(df: pd.DataFrame, args) -> pd.DataFrame:
    out_rows = []
    for checkpoint, grp in df.groupby("checkpoint"):
        stats = _cluster_stats_one_checkpoint(grp, args)
        out_rows.append({"checkpoint": checkpoint, **stats})
    return pd.DataFrame(out_rows)


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    merged = pd.concat([a, b], axis=1).dropna()
    if len(merged) < 3:
        return float("nan")
    return float(merged.iloc[:, 0].corr(merged.iloc[:, 1]))


def _build_summary(df: pd.DataFrame, diversity_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["checkpoint", "source", "iteration"], as_index=False)
        .agg(
            n=("sequence", "count"),
            reward_mean=("reward", "mean"),
            comp_mean=("composition_score", "mean"),
            len_mean=("length", "mean"),
            solubility_mean=("solubility_score", "mean"),
            perplexity_mean=("perplexity", "mean"),
            disorder_fraction_mean=("disorder_fraction", "mean"),
            long_disorder_seq_fraction=("long_disorder_flag", "mean"),
            plddt_mean=("plddt_mean", "mean"),
            ptm_mean=("ptm", "mean"),
            pae_mean=("pae_mean", "mean"),
            cleavage_sites_per_100aa_mean=("cleavage_sites_per_100aa", "mean"),
            expected_fragment_count_mean=("expected_fragment_count", "mean"),
            expected_fragment_mean_len_mean=("expected_fragment_mean_len", "mean"),
            long_fragment_fraction_mean=("long_fragment_fraction", "mean"),
        )
        .copy()
    )

    # Correlations requested across proxies.
    corr_rows = []
    for ckpt, grp in df.groupby("checkpoint"):
        corr_rows.append(
            {
                "checkpoint": ckpt,
                "corr_reward_plddt": _safe_corr(grp["reward"], grp["plddt_mean"]),
                "corr_comp_plddt": _safe_corr(grp["composition_score"], grp["plddt_mean"]),
                "corr_disorder_comp": _safe_corr(grp["disorder_fraction"], grp["composition_score"]),
                "corr_disorder_perplexity": _safe_corr(grp["disorder_fraction"], grp["perplexity"]),
                "corr_digestibility_comp": _safe_corr(grp["cleavage_sites_per_100aa"], grp["composition_score"]),
                "corr_perplexity_plddt": _safe_corr(grp["perplexity"], grp["plddt_mean"]),
                "corr_perplexity_disorder": _safe_corr(grp["perplexity"], grp["disorder_fraction"]),
                "corr_perplexity_digestibility": _safe_corr(grp["perplexity"], grp["cleavage_sites_per_100aa"]),
            }
        )
    corr_df = pd.DataFrame(corr_rows)

    merged = agg.merge(diversity_df, on="checkpoint", how="left").merge(corr_df, on="checkpoint", how="left")
    return merged


def _save_plot(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _make_plots(df: pd.DataFrame, plots_dir: str) -> None:
    _safe_mkdir(plots_dir)

    def _apply_log_perplexity_x(ax, data: pd.DataFrame) -> None:
        if "perplexity" not in data.columns:
            return
        vals = pd.to_numeric(data["perplexity"], errors="coerce")
        vals = vals[np.isfinite(vals)]
        vals = vals[vals > 0]
        if len(vals) > 0:
            ax.set_xscale("log")
            ax.set_xlabel("Perplexity (log scale)")

    # 1) pLDDT by checkpoint (boxplot)
    if "plddt_mean" in df.columns and df["plddt_mean"].notna().any():
        fig = plt.figure(figsize=(11, 6))
        ax = sns.boxplot(data=df, x="checkpoint", y="plddt_mean")
        ax.set_title("Structure Confidence (mean pLDDT) by checkpoint")
        ax.set_xlabel("Checkpoint")
        ax.set_ylabel("mean pLDDT")
        ax.tick_params(axis="x", rotation=25)
        _save_plot(fig, os.path.join(plots_dir, "plddt_by_checkpoint.png"))

    # 2) Disorder plots
    if "disorder_fraction" in df.columns and df["disorder_fraction"].notna().any():
        fig = plt.figure(figsize=(11, 6))
        ax = sns.boxplot(data=df[df["disorder_fraction"].notna()], x="checkpoint", y="disorder_fraction")
        ax.set_title("Disorder fraction by checkpoint")
        ax.tick_params(axis="x", rotation=25)
        _save_plot(fig, os.path.join(plots_dir, "disorder_by_checkpoint.png"))

        fig = plt.figure(figsize=(8, 6))
        ax = sns.scatterplot(data=df, x="perplexity", y="disorder_fraction", hue="checkpoint", alpha=0.75)
        ax.set_title("Disorder fraction vs perplexity")
        _apply_log_perplexity_x(ax, df)
        _save_plot(fig, os.path.join(plots_dir, "disorder_vs_perplexity.png"))

    # 3) Digestibility plots
    if "cleavage_sites_per_100aa" in df.columns:
        fig = plt.figure(figsize=(11, 6))
        ax = sns.boxplot(data=df, x="checkpoint", y="cleavage_sites_per_100aa")
        ax.set_title("Cleavage density by checkpoint")
        ax.tick_params(axis="x", rotation=25)
        _save_plot(fig, os.path.join(plots_dir, "cleavage_density_by_checkpoint.png"))

        fig = plt.figure(figsize=(10, 6))
        ax = sns.histplot(data=df, x="expected_fragment_mean_len", hue="checkpoint", element="step", stat="density", common_norm=False)
        ax.set_title("Fragment-length distribution by checkpoint")
        _save_plot(fig, os.path.join(plots_dir, "fragment_length_distribution_by_checkpoint.png"))

    # 4) Perplexity role-demotion plots
    if "perplexity" in df.columns and "plddt_mean" in df.columns and df["plddt_mean"].notna().any():
        plddt_df = df[df["plddt_mean"].notna()].copy()
        fig = plt.figure(figsize=(8, 6))
        ax = sns.scatterplot(data=plddt_df, x="perplexity", y="plddt_mean", hue="checkpoint", alpha=0.75)
        ax.set_title("Perplexity vs pLDDT")
        _apply_log_perplexity_x(ax, plddt_df)
        _save_plot(fig, os.path.join(plots_dir, "perplexity_vs_plddt.png"))

    if "perplexity" in df.columns and "cleavage_sites_per_100aa" in df.columns:
        fig = plt.figure(figsize=(8, 6))
        ax = sns.scatterplot(data=df, x="perplexity", y="cleavage_sites_per_100aa", hue="checkpoint", alpha=0.75)
        ax.set_title("Perplexity vs digestibility proxy")
        _apply_log_perplexity_x(ax, df)
        _save_plot(fig, os.path.join(plots_dir, "perplexity_vs_digestibility.png"))


def _write_metadata(path: str, args, selected_checkpoints: List[str]) -> None:
    payload = {
        "run_id": args.run_id,
        "max_iterations": args.max_iterations,
        "checkpoint_fractions": args.checkpoint_fractions,
        "selected_checkpoints": selected_checkpoints,
        "sample_size": args.sample_size,
        "includes_base_protgpt2": bool(args.base_model_dir),
        "base_model_dir": args.base_model_dir,
        "structure_backend": args.structure_backend,
        "structure_model_name": args.structure_model_name,
        "iupred3_cmd": args.iupred3_cmd,
        "iupred_mode": args.iupred_mode,
        "proteases": args.proteases,
    }
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Biological evaluation for RewardProt checkpoints.")
    parser.add_argument("--repo_dir", required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--target_freq_path", required=True)
    parser.add_argument("--max_iterations", type=int, required=True)

    parser.add_argument("--checkpoint_fractions", default="0,0.5,0.75,1.0")
    parser.add_argument("--sample_size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1996)

    parser.add_argument("--alignment_label", default="")

    parser.add_argument("--base_model_dir", default="")
    parser.add_argument("--base_label", default="BASE")
    parser.add_argument("--base_suffix", default="_base_protgpt2")

    parser.add_argument("--python_bin", default="python")

    parser.add_argument("--gen_num_rounds", type=int, default=35)
    parser.add_argument("--gen_max_new_tokens", type=int, default=180)
    parser.add_argument("--gen_top_p", type=float, default=0.92)
    parser.add_argument("--gen_temperature", type=float, default=0.85)
    parser.add_argument("--gen_repetition_penalty", type=float, default=1.5)
    parser.add_argument("--gen_target_valid_sequences", type=int, default=30)

    parser.add_argument("--identity_backend", choices=["simple", "mmseqs"], default="mmseqs")
    parser.add_argument("--mmseqs_min_seq_id", type=float, default=0.6)
    parser.add_argument("--mmseqs_min_coverage", type=float, default=0.5)
    parser.add_argument("--mmseqs_threads", type=int, default=8)
    parser.add_argument("--cluster_identity_threshold", type=float, default=0.85)

    parser.add_argument("--iupred3_cmd", default="iupred3.py")
    parser.add_argument("--iupred_mode", default="long")
    parser.add_argument("--disorder_threshold", type=float, default=0.5)
    parser.add_argument("--long_disorder_min_len", type=int, default=30)

    parser.add_argument("--structure_backend", choices=["none", "esmfold"], default="esmfold")
    parser.add_argument("--structure_model_name", default="facebook/esmfold_v1")

    parser.add_argument("--proteases", default="trypsin,chymotrypsin,pepsin")
    parser.add_argument("--long_fragment_len", type=int, default=35)

    return parser.parse_args()


def main():
    args = parse_args()

    run_dir = os.path.join("experiments", args.run_id)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    fasta_dir = os.path.join(run_dir, "fasta")
    metrics_dir = os.path.join(run_dir, "metrics")

    out_dir = os.path.join(run_dir, "biological_eval")
    plots_dir = os.path.join(out_dir, "plots")
    _safe_mkdir(out_dir)
    _safe_mkdir(plots_dir)

    aligned_specs = _collect_aligned_specs(args, run_dir)
    base_spec = _maybe_generate_base_arm(args, run_dir, fasta_dir, metrics_dir)

    specs = []
    if base_spec is not None:
        specs.append(base_spec)
    specs.extend(aligned_specs)

    if not specs:
        raise RuntimeError("No valid checkpoints found for biological evaluation.")

    print("[INFO] Checkpoints selected:")
    for s in specs:
        print(f"  - {s.name} (source={s.source}, iter={s.iteration})")

    df = _prepare_sequence_records(specs, sample_size=args.sample_size, seed=args.seed)

    print("[INFO] Running disorder prediction.")
    try:
        df = _add_disorder_metrics(df, args)
    except Exception as exc:
        print(f"[WARN] Disorder prediction failed ({exc}); filling NaN disorder metrics.")
        df["disorder_fraction"] = np.nan
        df["long_disorder_flag"] = np.nan

    print("[INFO] Running structure confidence estimation.")
    try:
        df = _add_structure_metrics(df, args)
    except Exception as exc:
        print(f"[WARN] Structure confidence failed ({exc}); filling NaN structure metrics.")
        df["plddt_mean"] = np.nan
        df["ptm"] = np.nan
        df["pae_mean"] = np.nan

    print("[INFO] Running digestibility proxy analysis.")
    df = _add_digestibility_metrics(df, args)

    print("[INFO] Running diversity clustering summary.")
    if args.identity_backend != "mmseqs":
        print(f"[INFO] Forcing identity backend from '{args.identity_backend}' to 'mmseqs'.")
        args.identity_backend = "mmseqs"
    if shutil.which("mmseqs") is None:
        raise RuntimeError(
            "MMseqs2 is required but 'mmseqs' was not found in PATH. "
            "Install MMseqs2 in the active environment before running biological evaluation."
        )
    diversity_df = _add_diversity_summary(df, args)

    summary_df = _build_summary(df, diversity_df)

    seq_csv = os.path.join(out_dir, "sequence_level_metrics.csv")
    seq_json = os.path.join(out_dir, "sequence_level_metrics.json")
    sum_csv = os.path.join(out_dir, "checkpoint_summary.csv")
    sum_json = os.path.join(out_dir, "checkpoint_summary.json")

    df.to_csv(seq_csv, index=False)
    df.to_json(seq_json, orient="records", indent=2)
    summary_df.to_csv(sum_csv, index=False)
    summary_df.to_json(sum_json, orient="records", indent=2)

    _write_metadata(
        os.path.join(out_dir, "eval_config_snapshot.json"),
        args,
        [s.name for s in specs],
    )

    print("[INFO] Generating plots.")
    _make_plots(df, plots_dir)

    print(f"[DONE] Biological evaluation completed. Outputs in: {out_dir}")


if __name__ == "__main__":
    main()

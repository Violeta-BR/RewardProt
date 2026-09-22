"""Compare NetSolP and protein-sol solubility predictions across a Stage-2 run.

Runs both solubility predictors on the run's generated sequences, correlates them
per iteration (Pearson + Spearman), and plots the agreement. This is the analysis
behind the "agreement between the two independent solubility predictors" criterion
that stage3_selection/sequence_liability_gate.py's --proteinsol flag consumes.

See docs/DEPENDENCIES.md for how to obtain protein-sol and NetSolP.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def extract_iteration_and_suffix(path):
    name = os.path.basename(path)
    stem = name.replace("detailed_metrics_iteration_", "").replace(".json", "")
    digits = []
    for ch in stem:
        if ch.isdigit():
            digits.append(ch)
        else:
            break
    if not digits:
        return None, ""
    it = int("".join(digits))
    suffix = stem[len(digits):]
    return it, suffix


def suffix_to_group(suffix):
    return suffix.lstrip("_") if suffix else "baseline"


def write_fasta(records, fasta_path):
    with open(fasta_path, "w") as handle:
        for rec in records:
            seq = rec["sequence"].strip().upper()
            handle.write(f">{rec['ps_id']}\n{seq}\n")


def normalize_ps_id(seq_id):
    # Protein-Sol emits FASTA headers with a leading '>' in prediction rows.
    return str(seq_id).strip().lstrip(">")


def parse_protein_sol_predictions(seq_prediction_path):
    out = {}
    with open(seq_prediction_path, "r") as handle:
        for raw in handle:
            line = raw.strip()
            if not line.startswith("SEQUENCE PREDICTIONS,"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            seq_id = normalize_ps_id(parts[1])
            out[seq_id] = {
                "protein_sol_percent": float(parts[2]),
                "protein_sol_scaled": float(parts[3]),
                "protein_sol_population": float(parts[4]),
                "protein_sol_pI": float(parts[5]),
            }
    return out


def run_protein_sol(tool_dir, input_fasta, work_dir):
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    for item in tool_dir.iterdir():
        target = work_dir / item.name
        if item.is_file():
            shutil.copy2(item, target)

    local_fasta = work_dir / "input_sequences.fasta"
    shutil.copy2(input_fasta, local_fasta)

    cmd = ["bash", "multiple_prediction_wrapper_export.sh", local_fasta.name]
    subprocess.run(cmd, cwd=work_dir, check=True)

    seq_prediction = work_dir / "seq_prediction.txt"
    if not seq_prediction.exists():
        raise RuntimeError("Protein-Sol run completed but seq_prediction.txt was not generated")

    return parse_protein_sol_predictions(seq_prediction)


def parse_netsolp_predictions(predictions_path):
    # NetSolP outputs vary by wrapper; autodetect delimiter and map likely columns.
    df = pd.read_csv(predictions_path, sep=None, engine="python")
    if df.empty:
        return {}

    col_map = {str(c).strip().lower(): c for c in df.columns}

    id_candidates = ["id", "seq_id", "sequence_id", "name", "identifier", "protein", "header"]
    score_candidates = [
        "netsolp_score",
        "solubility",
        "solubility_score",
        "solubility_probability",
        "p_soluble",
        "probability",
        "prediction",
        "score",
    ]

    id_col = next((col_map[c] for c in id_candidates if c in col_map), None)
    if id_col is None:
        id_col = df.columns[0]

    score_col = next((col_map[c] for c in score_candidates if c in col_map), None)
    if score_col is None:
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        score_col = numeric_cols[0] if numeric_cols else None

    if score_col is None:
        raise RuntimeError(f"Could not infer NetSolP score column from {predictions_path}")

    out = {}
    for _, row in df.iterrows():
        seq_id = normalize_ps_id(str(row[id_col]))
        if not seq_id:
            continue
        score_val = pd.to_numeric(row[score_col], errors="coerce")
        if pd.isna(score_val):
            continue
        out[seq_id] = {"netsolp_score": float(score_val)}
    return out


def run_netsolp(command_template, input_fasta, output_path, work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    command = command_template.format(input_fasta=str(input_fasta), output_csv=str(output_path))
    subprocess.run(command, cwd=work_dir, check=True, shell=True)
    if not output_path.exists():
        raise RuntimeError(
            "NetSolP command completed but output file was not generated. "
            "Ensure --netsolp_command writes to {output_csv}."
        )
    return parse_netsolp_predictions(output_path)


def run_netsolp_model(repo_dir, models_path, input_fasta, output_path, model_type, num_threads=0):
    pred_dir = repo_dir / "PredictionServer"
    predict_py = pred_dir / "predict.py"
    if not predict_py.exists():
        raise RuntimeError(f"NetSolP predict.py not found at {predict_py}")

    cmd = [
        sys.executable,
        str(predict_py),
        "--FASTA_PATH",
        str(input_fasta),
        "--OUTPUT_PATH",
        str(output_path),
        "--MODELS_PATH",
        str(models_path),
        "--MODEL_TYPE",
        model_type,
        "--PREDICTION_TYPE",
        "S",
    ]
    if num_threads and num_threads > 0:
        cmd.extend(["--NUM_THREADS", str(num_threads)])

    subprocess.run(cmd, cwd=pred_dir, check=True)
    if not output_path.exists():
        raise RuntimeError(f"NetSolP did not produce output file: {output_path}")
    return parse_netsolp_predictions(output_path)


def safe_corr(a, b, method="pearson"):
    sa = pd.Series(a)
    sb = pd.Series(b)
    valid = sa.notna() & sb.notna()
    if valid.sum() < 3:
        return np.nan
    return sa[valid].corr(sb[valid], method=method)


def main():
    t0_total = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--tool_dir", required=True, help="Path to unzipped protein-sol-sequence-prediction-software")
    parser.add_argument(
        "--netsolp_command",
        default="",
        help="Optional shell command template for NetSolP with placeholders {input_fasta} and {output_csv}",
    )
    parser.add_argument(
        "--netsolp_repo_dir",
        default="",
        help="Optional path to NetSolP-1.0 repo. If provided, runs full and distilled models.",
    )
    parser.add_argument(
        "--netsolp_models_path",
        default="",
        help="Optional path to NetSolP models directory. Defaults to <netsolp_repo_dir>/PredictionServer/models.",
    )
    parser.add_argument(
        "--netsolp_full_model_type",
        default="Both",
        choices=["ESM12", "ESM1b", "Both"],
        help="Full NetSolP model type for comparison with Distilled.",
    )
    parser.add_argument(
        "--netsolp_num_threads",
        type=int,
        default=0,
        help="Threads for NetSolP prediction (0 uses NetSolP default).",
    )
    parser.add_argument("--base_dir", default="experiments", help="Base experiments directory")
    parser.add_argument("--include_groups", default="baseline,div_boost",
                        help="Comma-separated iteration-file suffix groups to include (e.g. 'baseline' for "
                             "unsuffixed iterations, 'div_boost' for a diversity-pulse round run with "
                             "--suffix _div_boost, as in examples/production_driver.sh's pulse_suffix)")
    parser.add_argument("--top_n", type=int, default=50, help="Top-N per iteration for optional focused view")
    parser.add_argument("--batch_size", type=int, default=400, help="Sequences per Protein-Sol invocation")
    parser.add_argument("--max_sequences", type=int, default=0, help="Optional cap for quick tests (0 means all)")
    parser.add_argument(
        "--skip_protein_sol",
        action="store_true",
        help="Skip Protein-Sol execution and reuse existing CSV results.",
    )
    parser.add_argument(
        "--netsolp_sample_size",
        type=int,
        default=0,
        help="Subsample N sequences for NetSolP (0 = all). Useful to fit ESM inference in walltime.",
    )
    args = parser.parse_args()

    run_dir = Path(args.base_dir) / args.run_id
    metrics_dir = run_dir / "metrics"
    analysis_dir = run_dir / "analysis" / "protein_sol"
    plots_dir = analysis_dir / "plots"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    include_groups = {g.strip() for g in args.include_groups.split(",") if g.strip()}
    timings = {
        "run_id": args.run_id,
        "num_sequences_input": 0,
        "num_sequences_scored": 0,
        "stages_seconds": {},
        "model_seconds": {},
        "analysis_seconds": {},
    }

    t0_collect = time.perf_counter()
    detailed_files = sorted(glob.glob(str(metrics_dir / "detailed_metrics_iteration_*.json")))
    records = []
    idx = 0
    for fp in detailed_files:
        it, suffix = extract_iteration_and_suffix(fp)
        if it is None:
            continue
        group = suffix_to_group(suffix)
        if group not in include_groups:
            continue
        with open(fp, "r") as handle:
            data = json.load(handle)
        for rec in data:
            seq = rec.get("sequence", "")
            if not seq:
                continue
            row = {
                "iteration": it,
                "group": group,
                "orig_id": rec.get("id", f"missing_{idx}"),
                "ps_id": f"r{it}_{group}_{idx}",
                "sequence": seq,
                "reward": rec.get("reward"),
                "composition_score": rec.get("composition_score"),
                "solubility_score": rec.get("solubility_score"),
                "length": rec.get("length"),
                "perplexity": rec.get("perplexity"),
            }
            records.append(row)
            idx += 1

    if not records:
        raise RuntimeError("No sequences found in detailed metrics for selected groups")

    if args.max_sequences > 0:
        records = records[: args.max_sequences]
    timings["num_sequences_input"] = int(len(records))
    timings["stages_seconds"]["collect_records"] = round(time.perf_counter() - t0_collect, 3)

    fasta_path = analysis_dir / "protein_sol_input.fasta"
    write_fasta(records, fasta_path)

    # ── Protein-Sol ─────────────────────────────────────────────────────
    existing_csv = analysis_dir / "protein_sol_comparison_all_sequences.csv"
    pred_map = {}
    if args.skip_protein_sol and existing_csv.exists():
        print(f"[INFO] --skip_protein_sol: loading existing results from {existing_csv}")
        prev_df = pd.read_csv(existing_csv)
        for _, row in prev_df.iterrows():
            ps_id = normalize_ps_id(str(row.get("ps_id", "")))
            if ps_id and "protein_sol_scaled" in row and pd.notna(row["protein_sol_scaled"]):
                pred_map[ps_id] = {
                    "protein_sol_percent": float(row["protein_sol_percent"]) if pd.notna(row.get("protein_sol_percent")) else np.nan,
                    "protein_sol_scaled": float(row["protein_sol_scaled"]),
                    "protein_sol_population": float(row["protein_sol_population"]) if pd.notna(row.get("protein_sol_population")) else np.nan,
                    "protein_sol_pI": float(row["protein_sol_pI"]) if pd.notna(row.get("protein_sol_pI")) else np.nan,
                }
        timings["model_seconds"]["protein_sol_total"] = 0.0
        timings["model_seconds"]["protein_sol_note"] = "skipped, reused existing CSV"
        print(f"[INFO] Loaded {len(pred_map)} existing Protein-Sol predictions")
    else:
        tool_dir = Path(args.tool_dir)
        work_root = analysis_dir / "protein_sol_work"
        t0_ps = time.perf_counter()
        protein_sol_batch_timings = []
        for start in range(0, len(records), args.batch_size):
            t0_batch = time.perf_counter()
            end = min(start + args.batch_size, len(records))
            batch_records = records[start:end]
            batch_fasta = analysis_dir / f"protein_sol_input_{start}_{end}.fasta"
            write_fasta(batch_records, batch_fasta)
            batch_work = work_root / f"batch_{start}_{end}"
            batch_pred = run_protein_sol(tool_dir, batch_fasta, batch_work)
            pred_map.update(batch_pred)
            dt_batch = time.perf_counter() - t0_batch
            protein_sol_batch_timings.append(
                {
                    "start": int(start),
                    "end": int(end),
                    "num_sequences": int(end - start),
                    "seconds": round(dt_batch, 3),
                    "seq_per_sec": round((end - start) / dt_batch, 3) if dt_batch > 0 else None,
                }
            )
        dt_ps = time.perf_counter() - t0_ps
        timings["model_seconds"]["protein_sol_total"] = round(dt_ps, 3)
        timings["model_seconds"]["protein_sol_batches"] = protein_sol_batch_timings
        timings["model_seconds"]["protein_sol_seq_per_sec"] = round(len(records) / dt_ps, 3) if dt_ps > 0 else None

    # ── NetSolP ─────────────────────────────────────────────────────────
    # Optionally subsample for NetSolP (ESM inference is the bottleneck)
    netsolp_records = records
    if args.netsolp_sample_size > 0 and args.netsolp_sample_size < len(records):
        rng = np.random.RandomState(42)
        # Stratified sample: pick proportionally from each (iteration, group)
        rec_df = pd.DataFrame(records)
        sampled = rec_df.groupby(["iteration", "group"], group_keys=False).apply(
            lambda g: g.sample(n=min(len(g), max(1, int(args.netsolp_sample_size * len(g) / len(rec_df)))), random_state=rng)
        )
        netsolp_records = sampled.to_dict("records")
        print(f"[INFO] NetSolP subsampled: {len(netsolp_records)} / {len(records)} sequences (stratified)")
        timings["netsolp_sample_size"] = len(netsolp_records)

    netsolp_fasta = analysis_dir / "netsolp_input.fasta"
    write_fasta(netsolp_records, netsolp_fasta)

    netsolp_map = {}
    netsolp_full_map = {}
    netsolp_distilled_map = {}
    netsolp_enabled = bool(args.netsolp_command.strip())
    if netsolp_enabled:
        netsolp_work = analysis_dir / "netsolp_work"
        netsolp_csv = analysis_dir / "netsolp_predictions.csv"
        t0_net_cmd = time.perf_counter()
        netsolp_map = run_netsolp(args.netsolp_command, netsolp_fasta, netsolp_csv, netsolp_work)
        dt_net_cmd = time.perf_counter() - t0_net_cmd
        timings["model_seconds"]["netsolp_command_total"] = round(dt_net_cmd, 3)
        timings["model_seconds"]["netsolp_command_seq_per_sec"] = round(len(netsolp_records) / dt_net_cmd, 3) if dt_net_cmd > 0 else None

    netsolp_repo_enabled = bool(args.netsolp_repo_dir.strip())
    if netsolp_repo_enabled:
        netsolp_repo_dir = Path(args.netsolp_repo_dir)
        if args.netsolp_models_path.strip():
            netsolp_models_path = Path(args.netsolp_models_path)
        else:
            netsolp_models_path = netsolp_repo_dir / "PredictionServer" / "models"

        if not netsolp_models_path.exists():
            raise RuntimeError(
                f"NetSolP models path not found: {netsolp_models_path}. "
                "Download pretrained ONNX models into this directory."
            )

        netsolp_full_csv = analysis_dir / "netsolp_predictions_full.csv"
        netsolp_distilled_csv = analysis_dir / "netsolp_predictions_distilled.csv"

        t0_net_full = time.perf_counter()
        netsolp_full_map = run_netsolp_model(
            netsolp_repo_dir,
            netsolp_models_path,
            netsolp_fasta,
            netsolp_full_csv,
            args.netsolp_full_model_type,
            num_threads=args.netsolp_num_threads,
        )
        dt_net_full = time.perf_counter() - t0_net_full
        timings["model_seconds"]["netsolp_full_total"] = round(dt_net_full, 3)
        timings["model_seconds"]["netsolp_full_seq_per_sec"] = round(len(netsolp_records) / dt_net_full, 3) if dt_net_full > 0 else None

        t0_net_dist = time.perf_counter()
        distilled_model_path = netsolp_models_path / "Solubility_ESM1b_distilled_quantized.onnx"
        if distilled_model_path.exists():
            netsolp_distilled_map = run_netsolp_model(
                netsolp_repo_dir,
                netsolp_models_path,
                netsolp_fasta,
                netsolp_distilled_csv,
                "Distilled",
                num_threads=args.netsolp_num_threads,
            )
            dt_net_dist = time.perf_counter() - t0_net_dist
            timings["model_seconds"]["netsolp_distilled_total"] = round(dt_net_dist, 3)
            timings["model_seconds"]["netsolp_distilled_seq_per_sec"] = round(len(netsolp_records) / dt_net_dist, 3) if dt_net_dist > 0 else None
        else:
            print("[WARN] Distilled model not found, skipping NetSolP Distilled run")
            netsolp_distilled_map = {}

    # ── Merge all predictions ───────────────────────────────────────────
    merged = []
    for rec in records:
        pid = normalize_ps_id(rec["ps_id"])
        pred = pred_map.get(pid)
        if pred is None:
            continue
        out = dict(rec)
        out.update(pred)
        if netsolp_enabled:
            net_pred = netsolp_map.get(pid)
            out["netsolp_score"] = net_pred["netsolp_score"] if net_pred else np.nan
        if netsolp_repo_enabled:
            full_pred = netsolp_full_map.get(pid)
            dist_pred = netsolp_distilled_map.get(pid)
            out["netsolp_full_score"] = full_pred["netsolp_score"] if full_pred else np.nan
            out["netsolp_distilled_score"] = dist_pred["netsolp_score"] if dist_pred else np.nan
        merged.append(out)

    if not merged:
        raise RuntimeError("No predictions matched input records")

    df = pd.DataFrame(merged)
    timings["num_sequences_scored"] = int(len(df))

    t0_analysis = time.perf_counter()
    csv_path = analysis_dir / "protein_sol_comparison_all_sequences.csv"
    df.to_csv(csv_path, index=False)

    corr_cols = ["solubility_score", "protein_sol_scaled", "protein_sol_percent", "reward", "composition_score", "length", "perplexity"]
    if netsolp_enabled:
        corr_cols.insert(2, "netsolp_score")
    if netsolp_repo_enabled:
        corr_cols.insert(2, "netsolp_distilled_score")
        corr_cols.insert(2, "netsolp_full_score")
    corr_df = df[corr_cols].corr(method="pearson")
    spearman_df = df[corr_cols].corr(method="spearman")
    corr_df.to_csv(analysis_dir / "correlation_pearson.csv")
    spearman_df.to_csv(analysis_dir / "correlation_spearman.csv")

    plt.figure(figsize=(8, 6))
    sns.regplot(data=df, x="solubility_score", y="protein_sol_scaled", scatter_kws={"s": 12, "alpha": 0.35}, line_kws={"color": "red"})
    p = safe_corr(df["solubility_score"], df["protein_sol_scaled"], method="pearson")
    s = safe_corr(df["solubility_score"], df["protein_sol_scaled"], method="spearman")
    plt.title(f"Current Solubility vs Protein-Sol Scaled\nPearson={p:.3f} Spearman={s:.3f}")
    plt.xlabel("Current solubility_score")
    plt.ylabel("Protein-Sol scaled-sol")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "solubility_vs_protein_sol_scatter.png", dpi=220)
    plt.close()

    p_net = np.nan
    s_net = np.nan
    if netsolp_enabled and "netsolp_score" in df.columns:
        plt.figure(figsize=(8, 6))
        sns.regplot(data=df, x="solubility_score", y="netsolp_score", scatter_kws={"s": 12, "alpha": 0.35}, line_kws={"color": "darkgreen"})
        p_net = safe_corr(df["solubility_score"], df["netsolp_score"], method="pearson")
        s_net = safe_corr(df["solubility_score"], df["netsolp_score"], method="spearman")
        plt.title(f"Current Solubility vs NetSolP\nPearson={p_net:.3f} Spearman={s_net:.3f}")
        plt.xlabel("Current solubility_score")
        plt.ylabel("NetSolP score")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(plots_dir / "solubility_vs_netsolp_scatter.png", dpi=220)
        plt.close()

    p_net_full = np.nan
    s_net_full = np.nan
    if netsolp_repo_enabled and "netsolp_full_score" in df.columns:
        plt.figure(figsize=(8, 6))
        sns.regplot(data=df, x="solubility_score", y="netsolp_full_score", scatter_kws={"s": 12, "alpha": 0.35}, line_kws={"color": "navy"})
        p_net_full = safe_corr(df["solubility_score"], df["netsolp_full_score"], method="pearson")
        s_net_full = safe_corr(df["solubility_score"], df["netsolp_full_score"], method="spearman")
        plt.title(f"Current Solubility vs NetSolP Full ({args.netsolp_full_model_type})\nPearson={p_net_full:.3f} Spearman={s_net_full:.3f}")
        plt.xlabel("Current solubility_score")
        plt.ylabel("NetSolP full score")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(plots_dir / "solubility_vs_netsolp_full_scatter.png", dpi=220)
        plt.close()

    p_net_dist = np.nan
    s_net_dist = np.nan
    if netsolp_repo_enabled and "netsolp_distilled_score" in df.columns:
        plt.figure(figsize=(8, 6))
        sns.regplot(data=df, x="solubility_score", y="netsolp_distilled_score", scatter_kws={"s": 12, "alpha": 0.35}, line_kws={"color": "teal"})
        p_net_dist = safe_corr(df["solubility_score"], df["netsolp_distilled_score"], method="pearson")
        s_net_dist = safe_corr(df["solubility_score"], df["netsolp_distilled_score"], method="spearman")
        plt.title(f"Current Solubility vs NetSolP Distilled\nPearson={p_net_dist:.3f} Spearman={s_net_dist:.3f}")
        plt.xlabel("Current solubility_score")
        plt.ylabel("NetSolP distilled score")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(plots_dir / "solubility_vs_netsolp_distilled_scatter.png", dpi=220)
        plt.close()

    by_iter_cols = ["solubility_score", "protein_sol_scaled", "reward", "composition_score"]
    if netsolp_enabled:
        by_iter_cols.append("netsolp_score")
    if netsolp_repo_enabled:
        by_iter_cols.extend(["netsolp_full_score", "netsolp_distilled_score"])
    by_iter = df.groupby(["iteration", "group"], as_index=False)[by_iter_cols].mean()
    plt.figure(figsize=(11, 6))
    for grp, grp_df in by_iter.groupby("group"):
        plt.plot(grp_df["iteration"], grp_df["solubility_score"], marker="o", label=f"current ({grp})")
        plt.plot(grp_df["iteration"], grp_df["protein_sol_scaled"], marker="s", linestyle="--", label=f"protein-sol ({grp})")
        if netsolp_enabled and "netsolp_score" in grp_df.columns:
            plt.plot(grp_df["iteration"], grp_df["netsolp_score"], marker="^", linestyle=":", label=f"netsolp ({grp})")
        if netsolp_repo_enabled and "netsolp_full_score" in grp_df.columns:
            plt.plot(grp_df["iteration"], grp_df["netsolp_full_score"], marker="D", linestyle="-.", label=f"netsolp-full ({grp})")
        if netsolp_repo_enabled and "netsolp_distilled_score" in grp_df.columns:
            plt.plot(grp_df["iteration"], grp_df["netsolp_distilled_score"], marker="v", linestyle="--", label=f"netsolp-distilled ({grp})")
    plt.title("Mean Solubility by Iteration: Current Metric vs External Predictors")
    plt.xlabel("Iteration")
    plt.ylabel("Mean score")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "mean_solubility_by_iteration_comparison.png", dpi=220)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Pearson Correlation Matrix (All Sequences)")
    plt.tight_layout()
    plt.savefig(plots_dir / "pearson_correlation_heatmap.png", dpi=220)
    plt.close()

    # Optional top-N view per iteration/group (rank by composition_score then reward)
    top_frames = []
    for (_, _), gdf in df.groupby(["iteration", "group"]):
        gdf_sorted = gdf.sort_values(["composition_score", "reward"], ascending=[False, False])
        top_frames.append(gdf_sorted.head(args.top_n))
    top_df = pd.concat(top_frames, ignore_index=True) if top_frames else pd.DataFrame(columns=df.columns)
    if not top_df.empty:
        top_df.to_csv(analysis_dir / f"protein_sol_comparison_top{args.top_n}_per_iter_group.csv", index=False)
        p_top = safe_corr(top_df["solubility_score"], top_df["protein_sol_scaled"], method="pearson")
        s_top = safe_corr(top_df["solubility_score"], top_df["protein_sol_scaled"], method="spearman")

        plt.figure(figsize=(8, 6))
        sns.regplot(data=top_df, x="solubility_score", y="protein_sol_scaled", scatter_kws={"s": 16, "alpha": 0.45}, line_kws={"color": "red"})
        plt.title(f"Top {args.top_n} per Iter/Group: Current vs Protein-Sol\nPearson={p_top:.3f} Spearman={s_top:.3f}")
        plt.xlabel("Current solubility_score")
        plt.ylabel("Protein-Sol scaled-sol")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(plots_dir / f"top{args.top_n}_scatter_current_vs_protein_sol.png", dpi=220)
        plt.close()

        if netsolp_enabled and "netsolp_score" in top_df.columns:
            p_top_net = safe_corr(top_df["solubility_score"], top_df["netsolp_score"], method="pearson")
            s_top_net = safe_corr(top_df["solubility_score"], top_df["netsolp_score"], method="spearman")

            plt.figure(figsize=(8, 6))
            sns.regplot(data=top_df, x="solubility_score", y="netsolp_score", scatter_kws={"s": 16, "alpha": 0.45}, line_kws={"color": "darkgreen"})
            plt.title(f"Top {args.top_n} per Iter/Group: Current vs NetSolP\nPearson={p_top_net:.3f} Spearman={s_top_net:.3f}")
            plt.xlabel("Current solubility_score")
            plt.ylabel("NetSolP score")
            plt.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(plots_dir / f"top{args.top_n}_scatter_current_vs_netsolp.png", dpi=220)
            plt.close()

        if netsolp_repo_enabled and "netsolp_full_score" in top_df.columns:
            p_top_full = safe_corr(top_df["solubility_score"], top_df["netsolp_full_score"], method="pearson")
            s_top_full = safe_corr(top_df["solubility_score"], top_df["netsolp_full_score"], method="spearman")

            plt.figure(figsize=(8, 6))
            sns.regplot(data=top_df, x="solubility_score", y="netsolp_full_score", scatter_kws={"s": 16, "alpha": 0.45}, line_kws={"color": "navy"})
            plt.title(f"Top {args.top_n} per Iter/Group: Current vs NetSolP Full\nPearson={p_top_full:.3f} Spearman={s_top_full:.3f}")
            plt.xlabel("Current solubility_score")
            plt.ylabel("NetSolP full score")
            plt.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(plots_dir / f"top{args.top_n}_scatter_current_vs_netsolp_full.png", dpi=220)
            plt.close()

        if netsolp_repo_enabled and "netsolp_distilled_score" in top_df.columns:
            p_top_dist = safe_corr(top_df["solubility_score"], top_df["netsolp_distilled_score"], method="pearson")
            s_top_dist = safe_corr(top_df["solubility_score"], top_df["netsolp_distilled_score"], method="spearman")

            plt.figure(figsize=(8, 6))
            sns.regplot(data=top_df, x="solubility_score", y="netsolp_distilled_score", scatter_kws={"s": 16, "alpha": 0.45}, line_kws={"color": "teal"})
            plt.title(f"Top {args.top_n} per Iter/Group: Current vs NetSolP Distilled\nPearson={p_top_dist:.3f} Spearman={s_top_dist:.3f}")
            plt.xlabel("Current solubility_score")
            plt.ylabel("NetSolP distilled score")
            plt.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(plots_dir / f"top{args.top_n}_scatter_current_vs_netsolp_distilled.png", dpi=220)
            plt.close()

    # ── Distribution histograms per predictor ──────────────────────────────
    predictor_cols = [("solubility_score", "Current heuristic", "steelblue"),
                      ("protein_sol_scaled", "Protein-Sol", "darkorange")]
    if netsolp_enabled and "netsolp_score" in df.columns:
        predictor_cols.append(("netsolp_score", "NetSolP (cmd)", "green"))
    if netsolp_repo_enabled and "netsolp_full_score" in df.columns:
        predictor_cols.append(("netsolp_full_score", f"NetSolP Full ({args.netsolp_full_model_type})", "navy"))
    if netsolp_repo_enabled and "netsolp_distilled_score" in df.columns:
        predictor_cols.append(("netsolp_distilled_score", "NetSolP Distilled", "teal"))

    # Combined overlay histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, label, color in predictor_cols:
        vals = df[col].dropna()
        if len(vals) > 0:
            ax.hist(vals, bins=80, alpha=0.45, label=f"{label} (μ={vals.mean():.3f}, σ={vals.std():.3f})", color=color, density=True)
    ax.set_xlabel("Solubility score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution: All Predictors")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "score_distribution_overlay.png", dpi=220)
    plt.close(fig)

    # Per-predictor histograms split by early (iter 0-10) vs late (iter > 50) iterations
    early_mask = df["iteration"] <= 10
    late_mask = df["iteration"] > 50
    if early_mask.any() and late_mask.any():
        n_pred = len(predictor_cols)
        fig, axes = plt.subplots(1, n_pred, figsize=(5 * n_pred, 5), squeeze=False)
        for i, (col, label, color) in enumerate(predictor_cols):
            ax = axes[0, i]
            early_vals = df.loc[early_mask, col].dropna()
            late_vals = df.loc[late_mask, col].dropna()
            if len(early_vals) > 0:
                ax.hist(early_vals, bins=60, alpha=0.5, label=f"Early (≤10) μ={early_vals.mean():.3f}", color="skyblue", density=True)
            if len(late_vals) > 0:
                ax.hist(late_vals, bins=60, alpha=0.5, label=f"Late (>50) μ={late_vals.mean():.3f}", color="salmon", density=True)
            ax.set_title(label)
            ax.set_xlabel("Score")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        fig.suptitle("Score Shift: Early vs Late Training Iterations", fontsize=13)
        fig.tight_layout()
        fig.savefig(plots_dir / "score_distribution_early_vs_late.png", dpi=220)
        plt.close(fig)

    # ── Threshold / filter curve analysis ─────────────────────────────────
    thresholds = np.linspace(0.0, 1.0, 101)
    filter_results = {}
    fig, ax = plt.subplots(figsize=(10, 6))
    for col, label, color in predictor_cols:
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        fracs = [(vals >= t).mean() for t in thresholds]
        ax.plot(thresholds, fracs, label=label, color=color, linewidth=2)
        filter_results[col] = {
            "median": float(vals.median()),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "frac_above_0.3": float((vals >= 0.3).mean()),
            "frac_above_0.4": float((vals >= 0.4).mean()),
            "frac_above_0.5": float((vals >= 0.5).mean()),
            "frac_above_0.6": float((vals >= 0.6).mean()),
            "frac_above_0.7": float((vals >= 0.7).mean()),
        }
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Fraction of sequences passing (score ≥ threshold)")
    ax.set_title("Filter Survival Curve: Fraction Passing at Each Threshold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "filter_survival_curve.png", dpi=220)
    plt.close(fig)

    # Filter impact across training: at median threshold, what % survives per iteration?
    fig, ax = plt.subplots(figsize=(11, 6))
    for col, label, color in predictor_cols:
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        med = vals.median()
        per_iter = df.groupby("iteration").apply(lambda g: (g[col].dropna() >= med).mean() if g[col].notna().any() else np.nan)
        ax.plot(per_iter.index, per_iter.values, label=f"{label} (threshold={med:.3f})", color=color, marker=".", markersize=4)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="50% line")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Fraction passing median threshold")
    ax.set_title("Filter Impact Across Training (threshold = global median)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "filter_impact_by_iteration.png", dpi=220)
    plt.close(fig)

    with open(analysis_dir / "filter_analysis.json", "w") as handle:
        json.dump(filter_results, handle, indent=2)

    # ── Discriminative power: effect size between top-reward and bottom-reward halves ─
    disc_results = {}
    if "reward" in df.columns and df["reward"].notna().sum() > 10:
        reward_median = df["reward"].median()
        high_reward = df[df["reward"] >= reward_median]
        low_reward = df[df["reward"] < reward_median]
        for col, label, _ in predictor_cols:
            high_vals = high_reward[col].dropna()
            low_vals = low_reward[col].dropna()
            if len(high_vals) > 1 and len(low_vals) > 1:
                pooled_std = np.sqrt((high_vals.var() + low_vals.var()) / 2)
                cohens_d = (high_vals.mean() - low_vals.mean()) / pooled_std if pooled_std > 0 else 0.0
                disc_results[col] = {
                    "label": label,
                    "high_reward_mean": float(high_vals.mean()),
                    "low_reward_mean": float(low_vals.mean()),
                    "cohens_d": float(cohens_d),
                    "separation": "good" if abs(cohens_d) > 0.5 else "weak" if abs(cohens_d) > 0.2 else "negligible",
                }

    if disc_results:
        with open(analysis_dir / "discriminative_power.json", "w") as handle:
            json.dump(disc_results, handle, indent=2)

        fig, ax = plt.subplots(figsize=(8, 5))
        labels_d = [disc_results[k]["label"] for k in disc_results]
        cohens = [disc_results[k]["cohens_d"] for k in disc_results]
        colors_d = ["steelblue" if d > 0 else "salmon" for d in cohens]
        ax.barh(labels_d, cohens, color=colors_d, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5, label="|d|=0.5 (medium)")
        ax.axvline(-0.5, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Cohen's d (high-reward vs low-reward)")
        ax.set_title("Discriminative Power: Which Predictor Separates\nHigh-Reward from Low-Reward Sequences?")
        ax.legend()
        ax.grid(alpha=0.25, axis="x")
        fig.tight_layout()
        fig.savefig(plots_dir / "discriminative_power.png", dpi=220)
        plt.close(fig)

    # ── Inter-predictor agreement ─────────────────────────────────────────
    if len(predictor_cols) >= 2:
        n_pred = len(predictor_cols)
        fig, axes = plt.subplots(n_pred, n_pred, figsize=(4 * n_pred, 4 * n_pred))
        for i, (col_i, label_i, _) in enumerate(predictor_cols):
            for j, (col_j, label_j, _) in enumerate(predictor_cols):
                ax = axes[i, j] if n_pred > 1 else axes
                if i == j:
                    vals = df[col_i].dropna()
                    ax.hist(vals, bins=50, color="gray", alpha=0.6)
                    ax.set_title(label_i, fontsize=9)
                elif i < j:
                    valid = df[[col_i, col_j]].dropna()
                    if len(valid) > 0:
                        ax.scatter(valid[col_j], valid[col_i], s=3, alpha=0.15)
                        p_ij = safe_corr(valid[col_i], valid[col_j], method="pearson")
                        s_ij = safe_corr(valid[col_i], valid[col_j], method="spearman")
                        ax.set_title(f"P={p_ij:.2f} S={s_ij:.2f}", fontsize=8)
                    ax.set_xlabel(label_j, fontsize=7)
                    ax.set_ylabel(label_i, fontsize=7)
                else:
                    ax.axis("off")
                ax.tick_params(labelsize=6)
        fig.suptitle("Inter-Predictor Pairwise Comparison", fontsize=14)
        fig.tight_layout()
        fig.savefig(plots_dir / "inter_predictor_pairwise.png", dpi=180)
        plt.close(fig)

    summary = {
        "run_id": args.run_id,
        "num_sequences_scored": int(len(df)),
        "groups_included": sorted(include_groups),
        "pearson_current_vs_proteinsol": float(p) if np.isfinite(p) else None,
        "spearman_current_vs_proteinsol": float(s) if np.isfinite(s) else None,
        "pearson_current_vs_netsolp": float(p_net) if np.isfinite(p_net) else None,
        "spearman_current_vs_netsolp": float(s_net) if np.isfinite(s_net) else None,
        "pearson_current_vs_netsolp_full": float(p_net_full) if np.isfinite(p_net_full) else None,
        "spearman_current_vs_netsolp_full": float(s_net_full) if np.isfinite(s_net_full) else None,
        "pearson_current_vs_netsolp_distilled": float(p_net_dist) if np.isfinite(p_net_dist) else None,
        "spearman_current_vs_netsolp_distilled": float(s_net_dist) if np.isfinite(s_net_dist) else None,
        "filter_analysis": filter_results,
        "discriminative_power": disc_results,
        "outputs": {
            "csv_all": str(csv_path),
            "plots_dir": str(plots_dir),
        },
    }

    with open(analysis_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    dt_analysis = time.perf_counter() - t0_analysis
    timings["analysis_seconds"]["analysis_and_plots_total"] = round(dt_analysis, 3)
    timings["analysis_seconds"]["analysis_seq_per_sec"] = round(len(df) / dt_analysis, 3) if dt_analysis > 0 else None
    timings["stages_seconds"]["total_runtime"] = round(time.perf_counter() - t0_total, 3)

    timing_path = analysis_dir / "timing_summary.json"
    with open(timing_path, "w") as handle:
        json.dump(timings, handle, indent=2)

    summary["outputs"]["timing_summary"] = str(timing_path)
    with open(analysis_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

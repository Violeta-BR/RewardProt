"""Unified sequence analysis, filtering, and ranking pipeline.

Pipeline stages:
	1.  Load sequences from FASTA/plain-text (globs supported) or CSV.
	2.  Cheap filters: length, allowed AAs, consecutive prolines, aromatic cap.
	3.  Digestibility metrics (always computed):
		- Pepsin sites (FYWLM, no proline block) and trypsin sites (KR, proline blocked)
		- Combined spacing: max uncleavable gap, min inter-site spacing, fraction of
		  site pairs <3 AA apart (sites closer than 3-4 AA are poorly used)
		- Fragment analysis after trypsin + chymotrypsin pancreatic phase
		- Net charge at pH 2.5 via Henderson-Hasselbalch (solubility proxy at pepsin pH)
		- Aromatic fraction (FWY)
	4.  Cleavage-derived threshold filters.
	5.  Optional NetSolP-D solubility/usability prediction (batched, disk-cached).
	6.  Sort by configurable key, top-K truncation.
	7.  Optional greedy farthest-first diverse selection.
	8.  Optional plots (--plot-dir): histograms + scatter for all metrics.

CSV columns: sequence_id, sequence, length, composition_score,
	pepsin_sites_per_100aa, trypsin_sites_per_100aa,
	max_uncleavable_gap_combined, predicted_fragments, mean_fragment_length,
	median_fragment_length, max_fragment_length, frac_short_fragments,
	aromatic_fraction, net_charge_at_ph2_5,
	min_inter_site_spacing_combined, frac_sites_too_close_combined,
	[netsolp_solubility, netsolp_usability if --netsolp],
	[source if --include-source].
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import tempfile
from glob import glob
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("analyze_sequences")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CANONICAL_AA = set("ARNDCQEGHILKMFPSTWYV")

# pKa values for titratable groups (standard textbook values)
# Positive (basic) residues: K, R, H, N-terminus
# Negative (acidic) residues: D, E, C, Y, C-terminus
PKA: Dict[str, float] = {
	"D": 3.65, "E": 4.25, "C": 8.30, "Y": 10.50,
	"H": 6.00, "K": 10.50, "R": 12.50,
	"NTERM": 8.00, "CTERM": 3.10,
}

# Kyte-Doolittle hydropathicity scale (positive = hydrophobic)
KYTE_DOOLITTLE: Dict[str, float] = {
	"A":  1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C":  2.5,
	"Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I":  4.5,
	"L":  3.8, "K": -3.9, "M":  1.9, "F":  2.8, "P": -1.6,
	"S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V":  4.2,
}

# Hydrophobic residues for patch detection (Kyte-Doolittle positive subset)
HYDROPHOBIC_AA: frozenset = frozenset("VILFWMY")


def net_charge_hh(seq: str, pH: float) -> float:
	"""Net charge at given pH via Henderson-Hasselbalch.

	Basic residues (K, R, H, N-term) contribute positive charge.
	Acidic residues (D, E, C, Y, C-term) contribute negative charge.
	At pH 2.5: K/R/H ≈ +1 each, D/E mostly neutral, so net charge is
	strongly positive — making aggregation unlikely for K/R/H-rich sequences.
	"""
	charge = 0.0
	# N-terminus (basic)
	charge += 1.0 / (1.0 + 10 ** (pH - PKA["NTERM"]))
	# C-terminus (acidic)
	charge -= 1.0 / (1.0 + 10 ** (PKA["CTERM"] - pH))
	# Side chains
	for aa in seq:
		if aa in ("K", "R", "H"):
			charge += 1.0 / (1.0 + 10 ** (pH - PKA[aa]))
		elif aa in ("D", "E", "C", "Y"):
			charge -= 1.0 / (1.0 + 10 ** (PKA[aa] - pH))
	return charge

# Cleavage specificities (P1 site, residue C-terminal to which cut occurs)
PEPSIN_P1: frozenset = frozenset({"F", "L", "W", "Y", "M"})
TRYPSIN_P1: frozenset = frozenset({"K", "R"})
CHYMOTRYPSIN_P1: frozenset = frozenset({"F", "W", "Y"})
# Combined trypsin + chymotrypsin (pancreatic phase, pH 7)
TC_COMBINED_P1: frozenset = TRYPSIN_P1 | CHYMOTRYPSIN_P1

NEW_NUMERIC_METRICS: Tuple[str, ...] = (
	"pepsin_sites_per_100aa",
	"trypsin_sites_per_100aa",
	"max_uncleavable_gap_combined",
	"predicted_fragments",
	"mean_fragment_length",
	"median_fragment_length",
	"max_fragment_length",
	"frac_short_fragments",
	"aromatic_fraction",
	"net_charge_at_ph2_5",
	"min_inter_site_spacing_combined",
	"frac_sites_too_close_combined",
	"cv_inter_site_spacing_combined",
	"gravy_score",
	"max_hydrophobic_run",
	"netsolp_solubility",
	"netsolp_usability",
	"esm2_pseudo_ppl",
	"esmfold_mean_plddt",
	"esmfold_min_plddt",
	"esmfold_ptm",
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Filter, score and select protein sequences.")
	# Inputs
	p.add_argument("--input", help="Single input file (FASTA / text / CSV)")
	p.add_argument("--inputs", nargs="*", default=[], help="Multiple input files")
	p.add_argument("--input-glob", nargs="*", default=[], dest="input_glob", help="Glob patterns for input files")
	p.add_argument("--output", required=False, help="Output CSV (omit only with --self-test)")
	# Existing filters
	p.add_argument("--min-len", type=int, default=30)
	p.add_argument("--max-len", type=int, default=2048)
	p.add_argument("--max-consecutive-proline", type=int, default=4)
	# Composition
	p.add_argument("--config-path", help="Path to run config.json (composition params source)")
	p.add_argument("--comp-beta", type=float, default=None)
	p.add_argument("--comp-epsilon", type=float, default=None)
	p.add_argument("--comp-clip", type=float, default=None)
	p.add_argument("--comp-alpha", type=float, default=None)
	p.add_argument("--comp-w-rms", type=float, default=None)
	p.add_argument("--comp-w-softmax", type=float, default=None)
	p.add_argument("--comp-zero-alpha", type=float, default=None)
	p.add_argument("--target-freq-path", required=False, help="Path to target_frequencies JSON")
	p.add_argument("--reward-utils-dir", default=None,
		help="Directory containing reward_utils.py (defaults to parent of --target-freq-path)")
	p.add_argument("--job-id", default="job", help="Job id prefix for sequence ids")
	# Top-K / dedup / sort
	p.add_argument("--top-k", type=int, default=0)
	sort_choices = ["composition_score", "length"] + list(NEW_NUMERIC_METRICS)
	p.add_argument("--sort-by", choices=sort_choices, default="composition_score")
	p.add_argument("--reverse", action="store_true")
	p.add_argument("--include-source", action="store_true")
	# Filter thresholds
	p.add_argument("--min-pepsin-sites-per-100aa", type=float, default=None)
	p.add_argument("--min-trypsin-sites-per-100aa", type=float, default=None)
	p.add_argument("--max-uncleavable-gap", type=int, default=None)
	p.add_argument("--trypsin-context-rule", action="store_true",
			   help="Require trypsin sites to have no charged or cleavage residue at "
				"P2, P1' or P2' (cleavage-site selectivity rule). Off by default.")
	p.add_argument("--pepsin-block-proline", action="store_true",
				   help="Apply the trypsin-style proline block to pepsin as well. Off by "
						"default, which reproduces pools selected before this flag existed.")
	p.add_argument("--min-net-charge-ph2-5", type=float, default=None,
				   help="Minimum net charge at pH 2.5 (solubility proxy under gastric conditions)")
	p.add_argument("--max-frac-sites-too-close", type=float, default=None,
				   help="Maximum fraction of consecutive cleavage site pairs with spacing <3 AA")
	# NetSolP-D
	p.add_argument("--netsolp", action="store_true", help="Enable NetSolP-D solubility prediction")
	p.add_argument("--netsolp-bin", default=None,
				   help="Path to NetSolP-1.0 predict.py (e.g. .../NetSolP-1.0/PredictionServer/predict.py)")
	p.add_argument("--netsolp-models-path", default=None,
				   help="NetSolP --MODELS_PATH (directory with *.onnx + ESM12_alphabet.pkl)")
	p.add_argument("--netsolp-python", default=None,
				   help="Python interpreter to run NetSolP (default: current sys.executable)")
	p.add_argument("--netsolp-num-threads", type=int, default=None,
				   help="NetSolP --NUM_THREADS (default: $SLURM_CPUS_PER_TASK or os.cpu_count())")
	p.add_argument("--netsolp-extra-args", default="", help="Extra args passed to the NetSolP CLI")
	p.add_argument("--netsolp-cache", default=None, help="JSON cache file (default: next to output)")
	# ESM-2 pseudo-perplexity
	p.add_argument("--esm2-model-path", default=None,
				   help="Path to local ESM-2 HuggingFace model directory (for pseudo-perplexity scoring)")
	p.add_argument("--esm2-cache", default=None, help="JSON cache file for ESM-2 scores")
	p.add_argument("--esm2-inner-batch-size", type=int, default=64,
				   help="Number of masked positions processed per GPU forward pass (default: 64)")
	# ESMFold pLDDT
	p.add_argument("--esmfold", action="store_true", help="Enable ESMFold pLDDT + pTM prediction")
	p.add_argument("--esmfold-model-path", default="facebook/esmfold_v1",
				   help="Local path or HuggingFace ID for ESMFold (default: facebook/esmfold_v1)")
	p.add_argument("--esmfold-cache", default=None, help="JSON cache file for ESMFold scores")
	p.add_argument("--esmfold-chunk-size", type=int, default=128,
				   help="ESMFold trunk chunk_size to reduce VRAM usage (default: 128)")
	# Plots
	p.add_argument("--plot-dir", default=None,
				   help="Directory to write metric distribution plots (PNG). Created if absent.")
	# Self-test
	p.add_argument("--self-test", action="store_true", help="Run unit tests of cleavage logic and exit")
	return p.parse_args()


# ---------------------------------------------------------------------------
# Composition score (delegates to repo's reward_utils)
# ---------------------------------------------------------------------------

def load_reward_utils(target_freq_path: str, reward_utils_dir: Optional[str] = None) -> Tuple[Callable[..., float], Callable[[str], None]]:
	# Search, in order: an explicit --reward-utils-dir, the directory holding the
	# target profile, then the Stage-2 source tree that ships reward_utils.py.
	candidates = []
	if reward_utils_dir:
		candidates.append(Path(reward_utils_dir).resolve())
	if target_freq_path:
		candidates.append(Path(target_freq_path).resolve().parent)
	candidates.append((Path(__file__).resolve().parent.parent.parent / "stage2_rl" / "src"))
	for d in candidates:
		if (d / "reward_utils.py").is_file() and str(d) not in sys.path:
			sys.path.insert(0, str(d))
			break
	else:
		raise SystemExit(
			"reward_utils.py not found. Looked in: "
			+ ", ".join(str(c) for c in candidates)
			+ "\nPass --reward-utils-dir explicitly.")
	from reward_utils import composition_score, configure_target_frequencies  # type: ignore
	return composition_score, configure_target_frequencies


def load_composition_params_from_config(config_path: Optional[str]) -> Dict[str, Any]:
	if not config_path:
		return {}
	with open(config_path) as f:
		cfg = json.load(f)
	return cfg.get("composition", {}) if isinstance(cfg, dict) else {}


def resolve_composition_params(args: argparse.Namespace) -> Dict[str, float]:
	from_config = load_composition_params_from_config(args.config_path)
	return {
		"beta":      args.comp_beta      if args.comp_beta      is not None else from_config.get("comp_beta",       80.0),
		"epsilon":   args.comp_epsilon   if args.comp_epsilon   is not None else from_config.get("comp_epsilon",    1e-12),
		"clip":      args.comp_clip      if args.comp_clip      is not None else from_config.get("comp_clip",       None),
		"alpha":     args.comp_alpha     if args.comp_alpha     is not None else from_config.get("comp_alpha",      120.0),
		"w_rms":     args.comp_w_rms     if args.comp_w_rms     is not None else from_config.get("comp_w_rms",      1.0),
		"w_softmax": args.comp_w_softmax if args.comp_w_softmax is not None else from_config.get("comp_w_softmax",  1.0),
		"zero_alpha": args.comp_zero_alpha if args.comp_zero_alpha is not None else from_config.get("comp_zero_alpha", 10.0),
	}


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def sanitize_identifier(raw: Optional[str], fallback: str) -> str:
	clean = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (raw or "").strip())
	clean = clean.strip("_")
	return clean if clean else fallback


def read_sequences_file(path: Path, csv_seq_column: str) -> List[Tuple[str, str]]:
	"""Read (sequence, id) tuples from FASTA, plain text, or CSV (with header)."""
	if path.suffix.lower() == ".csv":
		out: List[Tuple[str, str]] = []
		with path.open(newline="") as f:
			reader = csv.DictReader(f)
			if csv_seq_column not in (reader.fieldnames or []):
				raise ValueError(f"CSV {path} lacks '{csv_seq_column}' column")
			for idx, row in enumerate(reader):
				seq = (row.get(csv_seq_column) or "").strip()
				if not seq:
					continue
				rid = row.get("sequence_id") or row.get("id") or f"seq{idx:05d}"
				out.append((seq, sanitize_identifier(rid, f"seq{idx:05d}")))
		return out

	seqs: List[Tuple[str, str]] = []
	with path.open() as f:
		is_fasta: Optional[bool] = None
		current: List[str] = []
		current_id: Optional[str] = None
		idx = 0
		for line in f:
			line = line.strip()
			if not line:
				continue
			if line.startswith('>'):
				is_fasta = True
				if current:
					seqs.append((''.join(current), sanitize_identifier(current_id, f"seq{idx:05d}")))
					idx += 1
					current = []
				current_id = line[1:].strip()
				continue
			if is_fasta:
				current.append(line)
				continue
			is_fasta = False
			seqs.append((line, f"seq{idx:05d}"))
			idx += 1
		if current:
			seqs.append((''.join(current), sanitize_identifier(current_id, f"seq{idx:05d}")))
	return seqs


def collect_input_files(args: argparse.Namespace) -> List[Path]:
	items: List[str] = []
	if args.input:
		items.append(args.input)
	items.extend(args.inputs or [])
	for pat in (args.input_glob or []):
		items.extend(glob(pat))
	expanded: List[str] = []
	for it in items:
		if any(ch in it for ch in "*?["):
			expanded.extend(glob(it))
		else:
			expanded.append(it)
	seen: set = set()
	files: List[Path] = []
	for s in expanded:
		p = Path(s)
		if p.is_file() and p not in seen:
			files.append(p)
			seen.add(p)
	return files


# ---------------------------------------------------------------------------
# Cleavage analysis
# ---------------------------------------------------------------------------

CONTEXT_FORBID: frozenset = frozenset("DEKRFLWYM")  # charged, or another cleavage residue


def cleavage_sites(seq: str, p1: Iterable[str], block_before_p: bool,
                   context_forbid: Optional[Iterable[str]] = None,
                   context_positions: Sequence[int] = (-1, 1, 2)) -> List[int]:
	"""Return 0-based positions of C-terminal cleavages (cut after position i).

	Rule origin: standard P1 specificity; the "not before P" exclusion applies to the
	serine proteases (trypsin, chymotrypsin) of the pancreatic phase at pH 7.

	With `context_forbid`, a site is kept only when none of the residues at the given
	offsets from P1 lies in that set. Trypsin is hindered by charged residues or by other
	cleavage residues at P2 (-1), P1' (+1) and P2' (+2) (Schechter-Berger nomenclature). Default None keeps
	the residue-identity-only behaviour used for every pool selected to date.
	"""
	if len(seq) < 2:
		return []
	p1_set = set(p1)
	ctx = set(context_forbid) if context_forbid is not None else None
	sites: List[int] = []
	last = len(seq) - 1
	for i in range(last):  # no cut after final residue (no peptide bond)
		if seq[i] in p1_set:
			if block_before_p and seq[i + 1] == "P":
				continue
			if ctx is not None and any(
					0 <= i + off < len(seq) and seq[i + off] in ctx
					for off in context_positions):
				continue
			sites.append(i)
	return sites


def max_uncleavable_gap(seq: str, site_positions: Sequence[int]) -> int:
	"""Longest residue stretch with no cleavage site (combined enzyme union)."""
	n = len(seq)
	if n == 0:
		return 0
	if not site_positions:
		return n
	prev = -1
	max_gap = 0
	for pos in site_positions:
		gap = pos - prev  # residues in (prev, pos]
		if gap > max_gap:
			max_gap = gap
		prev = pos
	# trailing residues after last cleavage
	max_gap = max(max_gap, (n - 1) - prev)
	return max_gap


def fragment_lengths_from_sites(seq_len: int, sites: Sequence[int]) -> List[int]:
	"""Fragment lengths produced by cutting C-terminal to each site index."""
	if seq_len == 0:
		return []
	if not sites:
		return [seq_len]
	lengths: List[int] = []
	prev = -1
	for s in sites:
		lengths.append(s - prev)
		prev = s
	lengths.append(seq_len - 1 - prev)
	return [L for L in lengths if L > 0]


def fragment_subsequences(seq: str, sites: Sequence[int]) -> List[str]:
	"""Subsequences produced by cutting C-terminal to each site index.

	Mirrors fragment_lengths_from_sites but returns actual strings so that
	sequential digestion can apply a second enzyme to each fragment.
	Cut after position i → fragment ends at seq[i] inclusive.
	"""
	if not seq:
		return []
	if not sites:
		return [seq]
	frags: List[str] = []
	prev = 0
	for s in sites:
		frags.append(seq[prev: s + 1])
		prev = s + 1
	if prev < len(seq):
		frags.append(seq[prev:])
	return [f for f in frags if f]


TRYPSIN_CONTEXT_RULE = False  # True (or --trypsin-context-rule) applies the
# P2/P1'/P2' selectivity rule to trypsin sites.
PEPSIN_BLOCK_BEFORE_P = False  # set True (or --pepsin-block-proline) to apply the
# trypsin-style proline block to pepsin as well. Default False reproduces every pool
# selected before this option existed.


def cleavage_metrics(seq: str, pepsin_block_before_p: Optional[bool] = None) -> Dict[str, float]:
	"""All cleavage / fragment / proxy metrics for a sequence."""
	n = len(seq)
	if n == 0:
		return {m: 0.0 for m in NEW_NUMERIC_METRICS if m not in ("netsolp_solubility", "netsolp_usability")}

	pep_block_p = (PEPSIN_BLOCK_BEFORE_P if pepsin_block_before_p is None
	               else bool(pepsin_block_before_p))
	pepsin = cleavage_sites(seq, PEPSIN_P1, block_before_p=pep_block_p)
	trypsin = cleavage_sites(seq, TRYPSIN_P1, block_before_p=True,
						 context_forbid=(CONTEXT_FORBID if TRYPSIN_CONTEXT_RULE else None))
	# Combined for spacing: all residues cut by any enzyme across the full protocol.
	# Pepsin (FYWLM) covers all chymotrypsin sites plus L and M.
	combined_sorted = sorted(set(pepsin) | set(trypsin))

	# Trypsin + chymotrypsin combined digest (pancreatic phase)
	tc_sites = cleavage_sites(seq, TC_COMBINED_P1, block_before_p=True)
	frags = fragment_lengths_from_sites(n, tc_sites)
	n_frags = len(frags)
	mean_f = (sum(frags) / n_frags) if n_frags else 0.0
	median_f = statistics.median(frags) if n_frags else 0.0
	max_f = max(frags) if n_frags else 0.0
	frac_short = (sum(1 for L in frags if L <= 10) / n_frags) if n_frags else 0.0

	aromatic = sum(1 for c in seq if c in "FWY") / n

	# Net charge at pH 2.5 via Henderson-Hasselbalch (solubility proxy at pepsin pH).
	# K/R/H ≈ +1; D/E ≈ 0. Strongly positive → good gastric solubility.
	net_charge_ph25 = net_charge_hh(seq, 2.5)

	# Inter-site spacing (≥3-4 AA between any two consecutive cleavage sites).
	# Spacing = position difference; < 4 means fewer than 3 AA between sites.
	if len(combined_sorted) >= 2:
		spacings = [combined_sorted[i+1] - combined_sorted[i]
		            for i in range(len(combined_sorted) - 1)]
		min_spacing = float(min(spacings))
		frac_too_close = sum(1 for s in spacings if s < 4) / len(spacings)
	else:
		min_spacing = float(n) if combined_sorted else 0.0
		frac_too_close = 0.0

	# Evenness of cleavage site distribution ("good spread" across the sequence).
	# CV = std/mean of all fragment lengths (gaps between consecutive combined sites,
	# including terminal fragments). CV=0 → perfectly even; high CV → clustered sites.
	combined_frags = fragment_lengths_from_sites(n, combined_sorted)
	if len(combined_frags) >= 2:
		mean_gap = sum(combined_frags) / len(combined_frags)
		std_gap = (sum((g - mean_gap) ** 2 for g in combined_frags) / len(combined_frags)) ** 0.5
		cv_spacing = std_gap / mean_gap if mean_gap > 0 else 0.0
	else:
		cv_spacing = 0.0

	# GRAVY (Grand Average of Hydropathicity, Kyte-Doolittle).
	# Positive = overall hydrophobic; negative = hydrophilic.
	gravy = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq) / n

	# Max hydrophobic run: longest unbroken stretch of VILFWMY residues.
	# Long patches drive aggregation independently of overall hydrophobicity.
	max_hrun = cur_hrun = 0
	for aa in seq:
		if aa in HYDROPHOBIC_AA:
			cur_hrun += 1
			if cur_hrun > max_hrun:
				max_hrun = cur_hrun
		else:
			cur_hrun = 0

	per100 = 100.0 / n
	return {
		"pepsin_sites_per_100aa": len(pepsin) * per100,
		"trypsin_sites_per_100aa": len(trypsin) * per100,
		"max_uncleavable_gap_combined": float(max_uncleavable_gap(seq, combined_sorted)),
		"predicted_fragments": float(n_frags),
		"mean_fragment_length": float(mean_f),
		"median_fragment_length": float(median_f),
		"max_fragment_length": float(max_f),
		"frac_short_fragments": float(frac_short),
		"aromatic_fraction": float(aromatic),
		"net_charge_at_ph2_5": float(net_charge_ph25),
		"min_inter_site_spacing_combined": min_spacing,
		"frac_sites_too_close_combined": frac_too_close,
		"cv_inter_site_spacing_combined": cv_spacing,
		"gravy_score": gravy,
		"max_hydrophobic_run": float(max_hrun),
	}


# ---------------------------------------------------------------------------
# NetSolP-D wrapper
# ---------------------------------------------------------------------------

def _seq_hash(seq: str) -> str:
	return hashlib.sha256(seq.encode("utf-8")).hexdigest()


def _load_cache(cache_path: Path) -> Dict[str, Dict[str, float]]:
	if cache_path.is_file():
		try:
			with cache_path.open() as f:
				return json.load(f)
		except Exception as e:
			log.warning("NetSolP cache unreadable (%s); starting empty", e)
	return {}


def _save_cache(cache_path: Path, cache: Dict[str, Dict[str, float]]) -> None:
	cache_path.parent.mkdir(parents=True, exist_ok=True)
	tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
	with tmp.open("w") as f:
		json.dump(cache, f)
	tmp.replace(cache_path)


def _run_netsolp_cli(
	sequences: List[str],
	bin_path: str,
	extra_args: str,
	models_path: Optional[str] = None,
	python_exe: Optional[str] = None,
	num_threads: Optional[int] = None,
) -> List[Dict[str, float]]:
	"""Run the NetSolP-1.0 (distilled) predict.py CLI in a subprocess.

	The script writes a CSV with at least columns 'sid', 'predicted_solubility'
	and 'predicted_usability'. We pass MODEL_TYPE=Distilled and
	PREDICTION_TYPE=SU. Working directory is set to the script's folder so
	its relative imports (`from data import *`) resolve.
	"""
	bin_p = Path(bin_path).resolve()
	if not bin_p.is_file():
		raise RuntimeError(f"NetSolP CLI not found: {bin_p}")
	work_dir = bin_p.parent
	models_dir = models_path or str((work_dir / "models").resolve())
	py = python_exe or sys.executable
	threads = num_threads or int(os.environ.get("SLURM_CPUS_PER_TASK", str(os.cpu_count() or 1)))

	with tempfile.TemporaryDirectory() as tmp:
		tmp_path = Path(tmp)
		fasta = tmp_path / "in.fasta"
		csv_out = tmp_path / "out.csv"
		with fasta.open("w") as fh:
			for i, s in enumerate(sequences):
				fh.write(f">seq{i}\n{s}\n")
		cmd = [
			py, str(bin_p),
			"--FASTA_PATH", str(fasta),
			"--OUTPUT_PATH", str(csv_out),
			"--MODELS_PATH", models_dir,
			"--MODEL_TYPE", "Distilled",
			"--PREDICTION_TYPE", "SU",
			"--NUM_THREADS", str(threads),
		]
		if extra_args:
			cmd.extend(extra_args.split())
		log.info("Calling NetSolP-D: %s", " ".join(cmd))
		subprocess.run(cmd, check=True, cwd=str(work_dir))
		if not csv_out.is_file():
			raise RuntimeError(f"NetSolP-D did not produce {csv_out}")
		results_by_idx: Dict[int, Dict[str, float]] = {}
		with csv_out.open(newline="") as fh:
			reader = csv.DictReader(fh)
			fns = reader.fieldnames or []
			sol_col = next((c for c in fns if c in ("predicted_solubility", "solubility")), None)
			use_col = next((c for c in fns if c in ("predicted_usability", "usability")), None)
			id_col = next((c for c in fns if c.lower() in ("sid", "id", "name", "sequence_id")), None)
			if sol_col is None or use_col is None:
				raise RuntimeError(f"Unexpected NetSolP-D CSV columns: {fns}")
			fallback = 0
			for row in reader:
				idx = fallback
				if id_col and row.get(id_col, "").startswith("seq"):
					try:
						idx = int(row[id_col][3:])
					except ValueError:
						pass
				results_by_idx[idx] = {
					"netsolp_solubility": float(row[sol_col]),
					"netsolp_usability": float(row[use_col]),
				}
				fallback += 1
		return [results_by_idx.get(i, {}) for i in range(len(sequences))]


def compute_netsolp_scores(
	sequences: List[str],
	bin_path: Optional[str],
	cache_path: Path,
	extra_args: str = "",
	models_path: Optional[str] = None,
	python_exe: Optional[str] = None,
	num_threads: Optional[int] = None,
) -> List[Dict[str, float]]:
	"""Batch-predict NetSolP-D solubility + usability with on-disk caching.

	Returns one dict per input sequence with keys 'netsolp_solubility' and
	'netsolp_usability'. On failure, returns empty dicts and logs a warning.
	"""
	cache = _load_cache(cache_path)
	uncached_idx: List[int] = []
	uncached_seqs: List[str] = []
	results: List[Dict[str, float]] = [{} for _ in sequences]
	for i, s in enumerate(sequences):
		h = _seq_hash(s)
		hit = cache.get(h)
		if hit is not None:
			results[i] = dict(hit)
		else:
			uncached_idx.append(i)
			uncached_seqs.append(s)
	log.info("NetSolP-D: %d cache hits, %d to predict", len(sequences) - len(uncached_seqs), len(uncached_seqs))
	if not uncached_seqs:
		return results
	if not bin_path:
		log.warning("NetSolP-D enabled but --netsolp-bin not provided; leaving columns empty")
		return results
	try:
		new_results = _run_netsolp_cli(
			uncached_seqs, bin_path, extra_args,
			models_path=models_path, python_exe=python_exe, num_threads=num_threads,
		)
	except Exception as e:
		log.warning("NetSolP-D inference failed (%s); leaving columns empty", e)
		return results
	for i, r in zip(uncached_idx, new_results):
		results[i] = r
		cache[_seq_hash(sequences[i])] = r
	try:
		_save_cache(cache_path, cache)
	except Exception as e:
		log.warning("Failed to persist NetSolP cache: %s", e)
	return results


# ---------------------------------------------------------------------------
# ESM-2 pseudo-perplexity
# ---------------------------------------------------------------------------

def compute_esm2_scores(
	sequences: List[str],
	model_path: str,
	cache_path: Path,
	inner_batch_size: int = 64,
	device: str = "cuda",
) -> List[Dict[str, float]]:
	"""Masked marginal pseudo-perplexity using a local ESM-2 HuggingFace model.

	For each sequence, every amino acid position is masked once; the log-prob
	of the true token is summed and exponentiated to give pseudo-PPL.
	Lower = more natural according to ESM-2's evolutionary prior.
	"""
	cache = _load_cache(cache_path)
	uncached_idx: List[int] = []
	uncached_seqs: List[str] = []
	results: List[Dict[str, float]] = [{} for _ in sequences]
	for i, s in enumerate(sequences):
		h = _seq_hash(s)
		if h in cache:
			results[i] = dict(cache[h])
		else:
			uncached_idx.append(i)
			uncached_seqs.append(s)
	log.info("ESM-2: %d cache hits, %d to score", len(sequences) - len(uncached_seqs), len(uncached_seqs))
	if not uncached_seqs:
		return results
	try:
		from transformers import EsmTokenizer, EsmForMaskedLM  # type: ignore
		import torch
		log.info("Loading ESM-2 from %s ...", model_path)
		tokenizer = EsmTokenizer.from_pretrained(model_path)
		model = EsmForMaskedLM.from_pretrained(model_path).eval().to(device)
		log.info("ESM-2 loaded.")
		# Build set of special token ids (CLS, EOS, PAD) to skip when masking
		_special: set = set()
		for attr in ("cls_token_id", "eos_token_id", "pad_token_id"):
			v = getattr(tokenizer, attr, None)
			if v is not None:
				_special.add(v)
		for seq_idx, seq in zip(uncached_idx, uncached_seqs):
			try:
				enc = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
				input_ids = enc["input_ids"][0]  # (L,)
				aa_positions = [i for i in range(len(input_ids)) if input_ids[i].item() not in _special]
				n_aa = len(aa_positions)
				if n_aa == 0:
					r: Dict[str, float] = {"esm2_pseudo_ppl": float("nan")}
				else:
					total_nll = 0.0
					for start in range(0, n_aa, inner_batch_size):
						pos_batch = aa_positions[start: start + inner_batch_size]
						b = len(pos_batch)
						batch_ids = input_ids.unsqueeze(0).expand(b, -1).clone().to(device)
						for j, pos in enumerate(pos_batch):
							batch_ids[j, pos] = tokenizer.mask_token_id
						with torch.no_grad():
							logits = model(input_ids=batch_ids).logits  # (b, L, vocab)
						for j, pos in enumerate(pos_batch):
							lp = torch.log_softmax(logits[j, pos], dim=-1)
							total_nll -= lp[input_ids[pos].item()].item()
					r = {"esm2_pseudo_ppl": math.exp(total_nll / n_aa)}
			except Exception as e:
				log.warning("ESM-2 failed on seq %d (%s): %s", seq_idx, seq[:20], e)
				r = {}
			results[seq_idx] = r
			# Only cache successes. Caching {} makes the next run count the
			# failure as a cache hit and never retry it.
			if r:
				cache[_seq_hash(sequences[seq_idx])] = r
		try:
			_save_cache(cache_path, cache)
		except Exception as e:
			log.warning("Failed to save ESM-2 cache: %s", e)
		del model
		try:
			import torch; torch.cuda.empty_cache()
		except Exception:
			pass
	except Exception as e:
		log.warning("ESM-2 scoring skipped: %s", e)
	return results


# ---------------------------------------------------------------------------
# ESMFold pLDDT
# ---------------------------------------------------------------------------

def compute_esmfold_scores(
	sequences: List[str],
	cache_path: Path,
	model_path: str = "facebook/esmfold_v1",
	chunk_size: int = 128,
	device: str = "cuda",
) -> List[Dict[str, float]]:
	"""Run ESMFold (HuggingFace EsmForProteinFolding) and extract pLDDT + pTM.

	Uses the transformers reimplementation — no openfold dependency required.
	pLDDT (0-100): per-residue fold confidence. Mean > 70 = confident fold.
	pTM: predicted TM-score against own structure (global quality, 0-1).
	model_path: local directory or HuggingFace model ID (facebook/esmfold_v1).
	"""
	cache = _load_cache(cache_path)
	uncached_idx: List[int] = []
	uncached_seqs: List[str] = []
	results: List[Dict[str, float]] = [{} for _ in sequences]
	for i, s in enumerate(sequences):
		h = _seq_hash(s)
		if h in cache:
			results[i] = dict(cache[h])
		else:
			uncached_idx.append(i)
			uncached_seqs.append(s)
	log.info("ESMFold: %d cache hits, %d to predict", len(sequences) - len(uncached_seqs), len(uncached_seqs))
	if not uncached_seqs:
		return results
	try:
		from transformers import EsmForProteinFolding, EsmTokenizer  # type: ignore
		import torch
		log.info("Loading ESMFold from %s ...", model_path)
		tokenizer = EsmTokenizer.from_pretrained(model_path)
		model = EsmForProteinFolding.from_pretrained(
			model_path, low_cpu_mem_usage=True,
			dtype=__import__("torch").bfloat16,
		)
		model = model.eval().to(device)
		if hasattr(model, "trunk") and hasattr(model.trunk, "set_chunk_size"):
			model.trunk.set_chunk_size(chunk_size)
		log.info("ESMFold loaded.")
		for seq_idx, seq in zip(uncached_idx, uncached_seqs):
			try:
				enc = tokenizer([seq], return_tensors="pt",
				                add_special_tokens=False, padding=False).to(device)
				with torch.no_grad():
					output = model(**enc)
				# plddt is (batch, seq_len, 37) over the atom37 representation, not
				# (batch, seq_len): take the CA slot (atom37 index 1) for the
				# per-residue score, matching the AlphaFold pLDDT convention.
				# Averaging over all 37 slots would mix in atoms that do not exist
				# for a given residue, and min would be dominated by them.
				plddt_t = output.plddt
				if plddt_t is not None:
					plddt_res = plddt_t[0]
					if plddt_res.ndim > 1:
						plddt_res = plddt_res[:, 1]
					# HF EsmForProteinFolding returns plddt in [0, 1]; scale to the
					# 0-100 convention this module documents and plots against.
					plddt_np = plddt_res.cpu().float().numpy() * 100.0
					mean_plddt = float(plddt_np.mean())
					min_plddt = float(plddt_np.min())
				else:
					mean_plddt = min_plddt = float("nan")
				# ptm is a 0-dim scalar tensor (not batched like plddt), so it
				# cannot be indexed: ptm_t[0] raises "invalid index of a 0-dim tensor".
				ptm_t = getattr(output, "ptm", None)
				ptm_val = float(ptm_t.reshape(-1)[0].item()) if ptm_t is not None else float("nan")
				r: Dict[str, float] = {
					"esmfold_mean_plddt": mean_plddt,
					"esmfold_min_plddt": min_plddt,
					"esmfold_ptm": ptm_val,
				}
			except Exception as e:
				log.warning("ESMFold failed on seq %d (%s): %s", seq_idx, seq[:20], e)
				r = {}
			results[seq_idx] = r
			# Only cache successes. Caching {} makes the next run count the
			# failure as a cache hit and never retry it.
			if r:
				cache[_seq_hash(sequences[seq_idx])] = r
		try:
			_save_cache(cache_path, cache)
		except Exception as e:
			log.warning("Failed to save ESMFold cache: %s", e)
		del model
		try:
			torch.cuda.empty_cache()
		except Exception:
			pass
	except Exception as e:
		log.warning("ESMFold scoring skipped: %s", e)
	return results

# ---------------------------------------------------------------------------
# Diverse subset selection (greedy farthest-first)
# ---------------------------------------------------------------------------

def _kmer_profile(seq: str, k: int) -> Dict[str, float]:
	if len(seq) < k or k <= 0:
		return {}
	from collections import Counter
	c = Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
	total = float(sum(c.values()))
	return {m: n / total for m, n in c.items()}


def _weighted_jaccard(a: Dict[str, float], b: Dict[str, float]) -> float:
	if not a and not b:
		return 0.0
	keys = set(a) | set(b)
	inter = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
	union = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
	return 0.0 if union == 0.0 else 1.0 - inter / union


def _norm_levenshtein(a: str, b: str) -> float:
	if a == b:
		return 0.0
	if not a or not b:
		return 1.0
	if len(a) < len(b):
		a, b = b, a
	prev = list(range(len(b) + 1))
	for i, ca in enumerate(a, 1):
		cur = [i]
		for j, cb in enumerate(b, 1):
			cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
		prev = cur
	return prev[-1] / max(len(a), len(b))


def farthest_first(sequences: List[str], k: int, metric: str, kmer_size: int) -> List[int]:
	"""Greedy farthest-first selection of k indices."""
	n = len(sequences)
	if k >= n:
		return list(range(n))
	if metric == "levenshtein":
		cache: Dict[Tuple[int, int], float] = {}

		def d(i: int, j: int) -> float:
			key = (min(i, j), max(i, j))
			if key not in cache:
				cache[key] = _norm_levenshtein(sequences[i], sequences[j])
			return cache[key]
	else:
		profiles = [_kmer_profile(s, kmer_size) for s in sequences]
		cache = {}

		def d(i: int, j: int) -> float:
			key = (min(i, j), max(i, j))
			if key not in cache:
				cache[key] = _weighted_jaccard(profiles[i], profiles[j])
			return cache[key]

	avg = [sum(d(i, j) for j in range(n) if j != i) / max(1, n - 1) for i in range(n)]
	selected = [max(range(n), key=lambda i: avg[i])]
	while len(selected) < k:
		best_i, best_score = -1, -1.0
		for c in range(n):
			if c in selected:
				continue
			md = min(d(c, s) for s in selected)
			if md > best_score:
				best_score, best_i = md, c
		if best_i < 0:
			break
		selected.append(best_i)
	return selected


# ---------------------------------------------------------------------------
# Cheap filters
# ---------------------------------------------------------------------------

def max_consecutive_char(seq: str, ch: str) -> int:
	"""Length of the longest run of `ch` in `seq`."""
	best = run = 0
	for c in seq:
		if c == ch:
			run += 1
			best = max(best, run)
		else:
			run = 0
	return best


def passes_filters(
	seq: str,
	args: argparse.Namespace,
	reward_composition_score: Callable[..., float],
	composition_params: Dict[str, float],
) -> Tuple[bool, Dict[str, float]]:
	"""Apply cheap filters and compute base + digestibility metrics.

	Returns (ok, metrics). NetSolP is NOT computed here —
	it runs only on survivors as a later batch stage.
	"""
	n = len(seq)
	if n < args.min_len or n > args.max_len:
		return False, {}
	if not all(c in CANONICAL_AA for c in seq):
		return False, {}
	if max_consecutive_char(seq, "P") > args.max_consecutive_proline:
		return False, {}

	comp = reward_composition_score(seq, **composition_params)
	metrics: Dict[str, float] = {"length": float(n), "composition_score": float(comp)}
	metrics.update(cleavage_metrics(seq))

	if args.min_pepsin_sites_per_100aa is not None and metrics["pepsin_sites_per_100aa"] < args.min_pepsin_sites_per_100aa:
		return False, {}
	if args.min_trypsin_sites_per_100aa is not None and metrics["trypsin_sites_per_100aa"] < args.min_trypsin_sites_per_100aa:
		return False, {}
	if args.max_uncleavable_gap is not None and metrics["max_uncleavable_gap_combined"] > args.max_uncleavable_gap:
		return False, {}
	if args.min_net_charge_ph2_5 is not None and metrics["net_charge_at_ph2_5"] < args.min_net_charge_ph2_5:
		return False, {}
	if args.max_frac_sites_too_close is not None and metrics["frac_sites_too_close_combined"] > args.max_frac_sites_too_close:
		return False, {}
	return True, metrics


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _self_test() -> int:
	failures: List[str] = []

	def check(cond: bool, msg: str) -> None:
		if not cond:
			failures.append(msg)

	# Trypsin: AAAKAAA -> 1 site at index 3
	t = cleavage_sites("AAAKAAA", TRYPSIN_P1, block_before_p=True)
	check(t == [3], f"trypsin AAAKAAA expected [3], got {t}")
	# Trypsin blocked: AAAKPAAA -> 0
	t = cleavage_sites("AAAKPAAA", TRYPSIN_P1, block_before_p=True)
	check(t == [], f"trypsin AAAKPAAA expected [], got {t}")
	# Pepsin: AAAFAAAWAAAYAAA -> 3 sites (no proline block)
	p = cleavage_sites("AAAFAAAWAAAYAAA", PEPSIN_P1, block_before_p=False)
	check(len(p) == 3, f"pepsin AAAFAAAWAAAYAAA expected 3 sites, got {p}")
	# Empty + single residue must not crash
	for s in ("", "A", "K"):
		_ = cleavage_metrics(s)
		_ = cleavage_sites(s, TRYPSIN_P1, block_before_p=True)
		_ = max_uncleavable_gap(s, [])
	# Fragment lengths consistency
	frags = fragment_lengths_from_sites(10, [2, 5])
	check(sum(frags) == 10 and frags == [3, 3, 4], f"frag lengths wrong: {frags}")
	# net_charge_hh sanity: K/R/H ≈ +1 each at pH 2.5
	charge = net_charge_hh("KRH", 2.5)
	check(charge > 2.9, f"net_charge_hh KRH at pH2.5 expected >2.9, got {charge:.3f}")
	# Spacing metric: KR adjacent → min_spacing=1, frac_too_close=1
	m = cleavage_metrics("AAAAAKRAAAAAAAAAA")
	check(m["min_inter_site_spacing_combined"] == 1.0, "spacing KR adjacent should be 1")
	check(m["frac_sites_too_close_combined"] == 1.0, "frac_too_close KR adjacent should be 1")

	if failures:
		for f in failures:
			print("FAIL:", f, file=sys.stderr)
		return 1
	print("All self-tests passed.")
	return 0


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

# Human-readable labels and x-axis range hints per metric column
_PLOT_META: Dict[str, Tuple[str, Optional[Tuple[float, float]]]] = {
	"composition_score":            ("Composition score",                 (0.0, 1.0)),
	"length":                       ("Sequence length (AA)",               None),
	"pepsin_sites_per_100aa":       ("Pepsin sites / 100 AA\n(FYWLM, no Pro block)", None),
	"trypsin_sites_per_100aa":      ("Trypsin sites / 100 AA\n(KR, Pro blocked)",    None),
	"max_uncleavable_gap_combined": ("Max uncleavable gap (AA)",           None),
	"predicted_fragments":          ("Predicted fragments\n(trypsin+chymotrypsin pancreatic phase)", None),
	"mean_fragment_length":         ("Mean fragment length (AA)",          None),
	"median_fragment_length":       ("Median fragment length (AA)",        None),
	"max_fragment_length":          ("Max fragment length (AA)",           None),
	"frac_short_fragments":         ("Fraction of fragments ≤10 AA",      (0.0, 1.0)),
	"aromatic_fraction":            ("Aromatic fraction (FWY)",            (0.0, 0.3)),
	"net_charge_at_ph2_5":          ("Net charge at pH 2.5\n(Henderson-Hasselbalch)", None),
	"min_inter_site_spacing_combined": ("Min inter-site spacing (positions)\ntarget: ≥4", None),
	"frac_sites_too_close_combined":   ("Fraction of site pairs with\nspacing <4 (guideline: should be ~0)", (0.0, 1.0)),
	"cv_inter_site_spacing_combined":  ("CV of inter-site gap lengths\n(evenness; 0=perfect, lower is better)", (0.0, 2.0)),
	"gravy_score":                  ("GRAVY score (Kyte-Doolittle)\n(positive=hydrophobic, negative=hydrophilic)", (-2.0, 2.0)),
	"max_hydrophobic_run":          ("Max hydrophobic run (AA)\n(VILFWMY; long patches → aggregation risk)", None),
	"netsolp_solubility":           ("NetSolP-D solubility",              (0.0, 1.0)),
	"netsolp_usability":            ("NetSolP-D usability",               (0.0, 1.0)),
	"esm2_pseudo_ppl":              ("ESM-2 pseudo-perplexity\n(lower = more natural)", None),
	"esmfold_mean_plddt":           ("ESMFold mean pLDDT\n(>70 = confident fold; <50 = disordered)", (0.0, 100.0)),
	"esmfold_min_plddt":            ("ESMFold min pLDDT\n(worst-case residue confidence)", (0.0, 100.0)),
	"esmfold_ptm":                  ("ESMFold pTM\n(global fold quality, 0-1)", (0.0, 1.0)),
}


def generate_plots(
	kept: List[Tuple[str, Dict[str, float], str, str]],
	args: argparse.Namespace,
	plot_dir: Path,
	job_id: str,
) -> None:
	"""Generate metric distribution histograms and scatter plots; save to plot_dir."""
	try:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except ImportError:
		log.warning("matplotlib not available — skipping plots")
		return

	plot_dir.mkdir(parents=True, exist_ok=True)

	# Collect values
	all_cols = ["composition_score", "length"] + [
		c for c in NEW_NUMERIC_METRICS
		if c not in ("netsolp_solubility", "netsolp_usability")
	]
	has_netsolp = any(
		m.get("netsolp_solubility") not in (None, "", float("nan"))
		for _, m, _, _ in kept
	)
	if has_netsolp:
		all_cols += ["netsolp_solubility", "netsolp_usability"]

	values: Dict[str, List[float]] = {col: [] for col in all_cols}
	for _, m, _, _ in kept:
		for col in all_cols:
			v = m.get(col)
			if v is not None and v == v:  # skip NaN
				try:
					values[col].append(float(v))
				except (TypeError, ValueError):
					pass

	n_seqs = len(kept)

	# ── 1. Histogram grid ──────────────────────────────────────────────────
	n_cols_grid = 4
	n_rows_grid = -(-len(all_cols) // n_cols_grid)  # ceiling division
	fig, axes = plt.subplots(
		n_rows_grid, n_cols_grid,
		figsize=(5 * n_cols_grid, 3.5 * n_rows_grid),
	)
	axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

	for ax, col in zip(axes_flat, all_cols):
		vals = values[col]
		label, xlim = _PLOT_META.get(col, (col, None))
		if not vals:
			ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
			ax.set_title(label, fontsize=9)
			continue
		ax.hist(vals, bins=25, color="#4C72B0", edgecolor="white", linewidth=0.4)
		mean_v = sum(vals) / len(vals)
		ax.axvline(mean_v, color="#DD4444", linewidth=1.2, linestyle="--", label=f"mean {mean_v:.2f}")
		ax.set_title(label, fontsize=9)
		ax.set_xlabel("")
		ax.set_ylabel("Count", fontsize=8)
		ax.tick_params(labelsize=7)
		if xlim:
			ax.set_xlim(*xlim)
		ax.legend(fontsize=7, framealpha=0.5)

	# Hide unused subplots
	for ax in axes_flat[len(all_cols):]:
		ax.set_visible(False)

	fig.suptitle(f"{job_id}  —  {n_seqs} sequences", fontsize=12, y=1.01)
	fig.tight_layout()
	overview_path = plot_dir / f"{job_id}_metrics_overview.png"
	fig.savefig(overview_path, dpi=150, bbox_inches="tight")
	plt.close(fig)
	log.info("Saved overview plot: %s", overview_path)

	# ── 2. Scatter: composition_score vs key digestibility metrics ─────────
	scatter_pairs = [
		("trypsin_sites_per_100aa",      "Trypsin sites / 100 AA"),
		("max_uncleavable_gap_combined",  "Max uncleavable gap (AA)"),
		("net_charge_at_ph2_5",           "Net charge pH 2.5"),
		("min_inter_site_spacing_combined", "Min inter-site spacing"),
		("frac_sites_too_close_combined", "Frac sites too close"),
		("length",                        "Length (AA)"),
	]
	# Only plot pairs where we have data
	scatter_pairs = [(c, lbl) for c, lbl in scatter_pairs if values.get(c)]
	if scatter_pairs:
		comp_vals = values["composition_score"]
		n_sp = len(scatter_pairs)
		n_sc_cols = min(3, n_sp)
		n_sc_rows = -(-n_sp // n_sc_cols)
		fig2, axes2 = plt.subplots(
			n_sc_rows, n_sc_cols,
			figsize=(5 * n_sc_cols, 4 * n_sc_rows),
		)
		axes2_flat = axes2.flatten() if hasattr(axes2, "flatten") else [axes2]
		for ax, (col, lbl) in zip(axes2_flat, scatter_pairs):
			y_vals = values[col]
			# align lengths (comp might be same length if all sequences have it)
			x = comp_vals[:len(y_vals)]
			ax.scatter(x, y_vals, alpha=0.5, s=20, color="#4C72B0")
			ax.set_xlabel("Composition score", fontsize=9)
			ax.set_ylabel(lbl, fontsize=9)
			ax.tick_params(labelsize=7)
			_, xlim = _PLOT_META.get("composition_score", (None, None))
			if xlim:
				ax.set_xlim(*xlim)
		for ax in axes2_flat[len(scatter_pairs):]:
			ax.set_visible(False)
		fig2.suptitle(f"{job_id}  —  comp_score vs digestibility", fontsize=11, y=1.01)
		fig2.tight_layout()
		scatter_path = plot_dir / f"{job_id}_scatter_comp_vs_metrics.png"
		fig2.savefig(scatter_path, dpi=150, bbox_inches="tight")
		plt.close(fig2)
		log.info("Saved scatter plot: %s", scatter_path)

	# ── 3. Cleavage spacing detail ─────────────────────────────────────────
	spacing_cols = [
		("trypsin_sites_per_100aa",         "Trypsin sites/100aa"),
		("pepsin_sites_per_100aa",          "Pepsin sites/100aa"),
		("max_uncleavable_gap_combined",    "Max uncleavable gap (AA)\nfilter: ≤20"),
		("frac_sites_too_close_combined",   "Frac site pairs too close\n(<3 AA between sites)"),
		("cv_inter_site_spacing_combined",  "CV of inter-site gaps\n(evenness; lower = more even)"),
		("max_fragment_length",             "Max fragment length (AA)"),
	]
	spacing_cols = [(c, lbl) for c, lbl in spacing_cols if values.get(c)]
	if spacing_cols:
		fig3, axes3 = plt.subplots(2, 3, figsize=(15, 8))
		axes3_flat = axes3.flatten()
		for ax, (col, lbl) in zip(axes3_flat, spacing_cols):
			vals = values[col]
			ax.hist(vals, bins=20, color="#55A868", edgecolor="white", linewidth=0.4)
			mean_v = sum(vals) / len(vals)
			ax.axvline(mean_v, color="#DD4444", linewidth=1.2, linestyle="--", label=f"mean {mean_v:.2f}")
			ax.set_title(lbl, fontsize=10)
			ax.set_ylabel("Count", fontsize=9)
			ax.tick_params(labelsize=8)
			ax.legend(fontsize=8)
		for ax in axes3_flat[len(spacing_cols):]:
			ax.set_visible(False)
		fig3.suptitle(f"{job_id}  —  cleavage site detail", fontsize=12, y=1.01)
		fig3.tight_layout()
		cleavage_path = plot_dir / f"{job_id}_cleavage_detail.png"
		fig3.savefig(cleavage_path, dpi=150, bbox_inches="tight")
		plt.close(fig3)
		log.info("Saved cleavage detail plot: %s", cleavage_path)

	# ── 4. Fragment length distribution (pooled across all sequences) ──────
	# Sequential digestion matching the in vivo digestion protocol:
	#   Step 1 (gastric):    pepsin on full sequence   → gastric fragments
	#   Step 2 (pancreatic): trypsin+chymotrypsin on each gastric fragment
	#                        → final peptides
	# This mirrors what actually happens in the in vitro assay: pepsin
	# pre-cuts at FYWLM first; TC then acts on what remains.
	gastric_frags: List[int] = []   # after step 1 only
	final_frags: List[int] = []     # after step 1 then step 2

	for seq, _, _, _ in kept:
		if not seq:
			continue
		# Step 1: pepsin (gastric, pH 2.5, no proline block)
		pep_sites = cleavage_sites(seq, PEPSIN_P1, block_before_p=False)
		gastric_subseqs = fragment_subsequences(seq, pep_sites)
		gastric_frags.extend(len(f) for f in gastric_subseqs)
		# Step 2: trypsin + chymotrypsin on each gastric fragment (pancreatic, pH 7)
		for frag in gastric_subseqs:
			tc_sites = cleavage_sites(frag, TC_COMBINED_P1, block_before_p=True)
			final_frags.extend(fragment_lengths_from_sites(len(frag), tc_sites))

	if gastric_frags or final_frags:
		fig4, (ax_g, ax_p) = plt.subplots(1, 2, figsize=(14, 5))

		def _frag_hist(ax: Any, frags: List[int], color: str, title: str) -> None:
			if not frags:
				ax.text(0.5, 0.5, "no data", ha="center", va="center",
				        transform=ax.transAxes)
				ax.set_title(title, fontsize=11)
				return
			max_len = max(frags)
			# Use 1-AA bins up to 60, then group the tail
			bin_edge = min(max_len + 1, 61)
			bins = list(range(1, bin_edge + 1))
			clipped = [min(f, 60) for f in frags]
			ax.hist(clipped, bins=bins, color=color, edgecolor="white",
			        linewidth=0.3, align="left")
			total = len(frags)
			pct_le20 = 100 * sum(1 for f in frags if f <= 20) / total
			pct_le10 = 100 * sum(1 for f in frags if f <= 10) / total
			ax.set_xlabel("Fragment length (AA)", fontsize=10)
			ax.set_ylabel("Number of fragments\n(pooled across all sequences)", fontsize=10)
			ax.set_title(title, fontsize=11)
			ax.tick_params(labelsize=9)
			# Annotate with key percentages
			info = (f"Total fragments: {total:,}\n"
			        f"≤10 AA: {pct_le10:.1f}%\n"
			        f"≤20 AA: {pct_le20:.1f}%\n"
			        f"Mean: {sum(frags)/total:.1f} AA\n"
			        f"Max: {max_len} AA")
			ax.text(0.97, 0.97, info, transform=ax.transAxes,
			        ha="right", va="top", fontsize=9,
			        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
			if max_len > 60:
				ax.set_xticks(list(range(0, 61, 10)) + [60])
				ax.set_xticklabels([str(x) for x in range(0, 61, 10)] + ["≥60"])

		_frag_hist(ax_g, gastric_frags, "#E67E22",
		           f"Step 1 — Gastric (pepsin, pH 2.5)\ncuts after FYWLM, no Pro block — {n_seqs} sequences")
		_frag_hist(ax_p, final_frags, "#2980B9",
		           f"Step 2 — Pancreatic (trypsin + chymotrypsin, pH 7)\napplied to each gastric fragment — {n_seqs} sequences")

		fig4.suptitle(f"{job_id}  —  fragment length distribution", fontsize=12, y=1.02)
		fig4.tight_layout()
		frag_path = plot_dir / f"{job_id}_fragment_length_distribution.png"
		fig4.savefig(frag_path, dpi=150, bbox_inches="tight")
		plt.close(fig4)
		log.info("Saved fragment distribution plot: %s", frag_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
	args = parse_args()

	if args.self_test:
		return _self_test()

	if getattr(args, "trypsin_context_rule", False):
		global TRYPSIN_CONTEXT_RULE
		TRYPSIN_CONTEXT_RULE = True
		print("[INFO] Trypsin context rule ENABLED (P2/P1'/P2' must be clean)")
	if getattr(args, "pepsin_block_proline", False):
		global PEPSIN_BLOCK_BEFORE_P
		PEPSIN_BLOCK_BEFORE_P = True
		print("[INFO] Pepsin proline block ENABLED (sites followed by P are not counted)")

	if not args.output:
		print("Error: --output is required (or pass --self-test).", file=sys.stderr)
		return 2
	if not args.target_freq_path:
		print("Error: --target-freq-path is required.", file=sys.stderr)
		return 2

	# Composition
	composition_score, configure_target_frequencies = load_reward_utils(args.target_freq_path, args.reward_utils_dir)
	configure_target_frequencies(args.target_freq_path)
	composition_params = resolve_composition_params(args)
	log.info("Composition params: %s", composition_params)

	job_id = sanitize_identifier(args.job_id, "job")

	# Input
	files = collect_input_files(args)
	if not files:
		print("No input files found. Use --input or --inputs.", file=sys.stderr)
		return 2
	log.info("Loading %d files", len(files))
	pairs: List[Tuple[str, str, str]] = []
	for fp in files:
		for seq, sid in read_sequences_file(fp, "sequence"):
			pairs.append((seq, str(fp), sid))
	log.info("Loaded %d raw sequences", len(pairs))

	seen: set = set()
	dedup: List[Tuple[str, str, str]] = []
	for seq, src, sid in pairs:
		if seq not in seen:
			dedup.append((seq, src, sid))
			seen.add(seq)
	log.info("Removed %d duplicates", len(pairs) - len(dedup))
	pairs = dedup

	# Cheap filters + digestibility metrics
	kept: List[Tuple[str, Dict[str, float], str, str]] = []
	rejected = 0
	for seq, src, sid in pairs:
		ok, m = passes_filters(seq, args, composition_score, composition_params)
		if ok:
			kept.append((seq, m, src, sid))
		else:
			rejected += 1
	log.info("Cheap filters: kept %d, rejected %d", len(kept), rejected)

	# NetSolP-D (expensive, batched, cached) — only on survivors
	if args.netsolp and kept:
		cache_path = Path(args.netsolp_cache) if args.netsolp_cache else (
			Path(args.output).resolve().parent / ".netsolp_cache.json"
		)
		seqs_only = [k[0] for k in kept]
		scores = compute_netsolp_scores(
			seqs_only, args.netsolp_bin, cache_path, args.netsolp_extra_args,
			models_path=args.netsolp_models_path,
			python_exe=args.netsolp_python,
			num_threads=args.netsolp_num_threads,
		)
		for (seq, m, src, sid), sc in zip(kept, scores):
			if sc:
				m["netsolp_solubility"] = sc.get("netsolp_solubility", float("nan"))
				m["netsolp_usability"] = sc.get("netsolp_usability", float("nan"))

	# ESM-2 pseudo-perplexity
	if args.esm2_model_path and kept:
		esm2_cache = Path(args.esm2_cache) if args.esm2_cache else (
			Path(args.output).resolve().parent / ".esm2_cache.json"
		)
		device = "cuda" if __import__("shutil").which("nvidia-smi") else "cpu"
		esm2_scores = compute_esm2_scores(
			[k[0] for k in kept], args.esm2_model_path, esm2_cache,
			inner_batch_size=args.esm2_inner_batch_size, device=device,
		)
		for (seq, m, src, sid), sc in zip(kept, esm2_scores):
			m.update(sc)

	# ESMFold pLDDT + pTM
	if args.esmfold and kept:
		esmfold_cache = Path(args.esmfold_cache) if args.esmfold_cache else (
			Path(args.output).resolve().parent / ".esmfold_cache.json"
		)
		device = "cuda" if __import__("shutil").which("nvidia-smi") else "cpu"
		esmfold_scores = compute_esmfold_scores(
			[k[0] for k in kept], esmfold_cache,
			model_path=args.esmfold_model_path,
			chunk_size=args.esmfold_chunk_size, device=device,
		)
		for (seq, m, src, sid), sc in zip(kept, esmfold_scores):
			m.update(sc)

	# Sort
	def _key(item: Tuple[str, Dict[str, float], str, str]) -> float:
		return item[1].get(args.sort_by, 0.0)

	kept.sort(key=_key, reverse=args.reverse)

	# Top-K
	if args.top_k > 0:
		kept = kept[: args.top_k]
		log.info("Top-K applied: %d", len(kept))

	# Write CSV
	out_path = Path(args.output)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	base_cols = ["sequence_id", "sequence", "length", "composition_score"]
	metric_cols: List[str] = list(NEW_NUMERIC_METRICS)
	tail_cols = (["source"] if args.include_source else [])
	fieldnames = base_cols + metric_cols + tail_cols

	with out_path.open("w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for seq, m, src, sid in kept:
			row: Dict[str, Any] = {
				"sequence_id": f"{job_id}_{sid}",
				"sequence": seq,
				"length": m.get("length", 0.0),
				"composition_score": m.get("composition_score", 0.0),
			}
			for c in metric_cols:
				row[c] = m.get(c, "")
			if args.include_source:
				row["source"] = src
			writer.writerow(row)
	log.info("Wrote %d rows to %s", len(kept), out_path)

	# Plots
	if args.plot_dir and kept:
		generate_plots(kept, args, Path(args.plot_dir), job_id)

	return 0


if __name__ == "__main__":
	sys.exit(main())

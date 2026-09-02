#!/usr/bin/env python3
"""
select_pool.py  —  build the best diverse pool with digestibility pre-filtering.

Replaces the separate build_diverse_pool.py + run_analyze_pool.sh pipeline.
Digestibility metrics are computed for every candidate BEFORE clustering, so
the final N sequences are guaranteed to satisfy all hard filters.

Pipeline
--------
1. Scan all experiment groups × seeds × iterations (same as build_diverse_pool.py)
2. Hard filters
       comp_score    > --comp-min           (composition quality)
       length        in [--length-min, --length-max]
       consecutive P ≤ --max-proline        (proline blocking rule)
       max_uncleavable_gap_combined ≤ --max-gap  (guideline: avoid large undigested pieces)
3. MMseqs2 easy-linclust at --identity-max (default 0.50); greedy fallback if unavailable
4. Per cluster: pick the sequence with the highest composition_score;
   ties broken by cv_inter_site_spacing_combined (lower = more even = better)
5. Take top --n-target by composition_score
6. Write
       <out_dir>/best_pool_<variant>.fasta           sequences
       <out_dir>/best_pool_<variant>_metrics.csv     all computed digestibility metrics

NetSolP (GPU-dependent) is not run here — submit run_analyze_pool.sh afterwards
to add solubility predictions to the final pool.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Import digestibility helpers from co-located src/
# ---------------------------------------------------------------------------
_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from analyze_sequences import cleavage_metrics, CANONICAL_AA, load_reward_utils  # type: ignore

# Canonical composition config. The DPO runs stored composition_score computed
# with each run's own comp_alpha (40–300 across sweep_core/sweep_extreme; 160 for
# every other campaign), so a --comp-min applied to the stored value is not one
# consistent bar. When --rescore-comp is set, every candidate is re-scored with
# THIS single config before filtering and ranking, so --comp-min means one thing.
# Values are the training config the dominant campaigns actually used (see
# stage2_rl/run_rl.sh), which also makes the rescored value agree
# with analyze_pool once that step is passed the same params.
CANONICAL_COMP_PARAMS = {
    "beta": 20.0,
    "epsilon": 1e-12,
    "clip": 2.0,
    "alpha": 160.0,
    "w_rms": 1.0,
    "w_softmax": 0.9,
    "zero_alpha": 3.0,
}


def make_comp_rescorer(target_freq_path, reward_utils_dir, params):
    """Return seq -> composition_score under one fixed config, or None if disabled."""
    if not target_freq_path:
        return None
    composition_score, configure_target_frequencies = load_reward_utils(
        target_freq_path, reward_utils_dir)
    configure_target_frequencies(target_freq_path)
    print(f"  Rescoring composition with fixed config: {params}")

    def _score(seq):
        return float(composition_score(seq, **params))
    return _score

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# WARNING: this list is the candidate reservoir. Adding a group changes the output of
# EVERY selection script, so a pool built earlier no longer reproduces. If you need to
# reproduce a past selection, truncate this list to the groups that existed at the time
# and record which those were alongside the pool.
SCAN_GROUPS = [
    "sweep_seeds", "sweep_seeds_v2", "collab_seeds", "diverse_seeds",
    "short_seeds", "length_seeds", "stage2", "collab_best_ckpt",
    "digestibility_seeds", "digestibility2_seeds", "digestibility3_seeds", "digestibility4_seeds",
    "diverse_novel_seeds",
    # Added 2026-07-23. sweep_core (45 runs) and sweep_extreme (8) were never scanned,
    # despite sweep_core having the highest digestibility pass rate of any campaign
    # (76.9% at max_gap<=15 in a matched 350-450 aa band, vs 56-67% for the
    # digestibility campaigns). Being a hyperparameter grid, its runs explore genuinely
    # different generation regimes, so it is a useful diversity source. Low-quality
    # arms are removed anyway by the comp-min and max-gap filters.
    "sweep_core", "sweep_extreme",
    # dig5 dose x targeting sweep
    "dig5_evenness",
    # dig6/dig7 dose+gate sweeps (mostly mode-collapsed before reaching comp 0.80, so
    # they contribute little at the 0.80 bar, but scanned for completeness).
    "dig6_grid", "dig7_gated",
    # dig8 anti-collapse sweep (2026-07-24). The temperature-1.0 arms (t1, t4) broke the
    # mode collapse that capped every earlier digestibility campaign, and are the first
    # runs to generate sequences at comp>=0.80 AND cv<=0.78 in quantity (~1,500 vs ~5 in
    # all prior data). This is the key new candidate source for digestibility.
    "dig8_anticollapse",
    # dig9 (max-digestibility) and dig10 (short-targeted), 2026-07-31. Most runs
    # crashed on quota errors mid-training, but their generated sequences are
    # preserved: dig9 ~12k candidates at comp>=0.80 (350-400), dig10 ~2.4k at
    # comp>=0.80 in the SHORT band (80-349) — the first real supply of short
    # high-composition sequences.
    "dig9_maxdig", "dig10_short",
    # dig11 (max-gap experiment, 2026-08-04): arm g3 supplies short + tightly-
    # cleavable sequences (mean max_gap 10.9, 78% below gap 12) the earlier
    # campaigns lacked. All arms scanned; the gap filter favours g3.
    "dig11_gap",
    "dig12_diverse",  # diversity campaign (2026-08-04): g3 recipe x 3 length bands
    "dig13_evenness",  # push cv lower via higher dose (2026-08-07)
    "fleet_diverse",   # 100-run diversity fleet: g3 x 5 length bands x 20 seeds (2026-08-07)
    # Added 2026-08-24. Five campaigns run since the v5 pool was built and never scanned.
    # dig17_ctx matters most: its populations reach trypsin context quality ~0.30 against
    # 0.18-0.20 for every earlier campaign, and 96 % of its comp>=0.80 output clears the
    # 0.27 context bar, so it is the only real supply for a context-filtered pool. Its
    # diversity is narrow by construction (all 20 runs share one warm-start checkpoint),
    # so it is scanned alongside the older groups rather than on its own.
    # NOTE dig18_wscale holds two campaigns (dead job 44845475 and dig18b 44881033).
    # Pool selection filters on sequence quality regardless of provenance, so both are
    # scanned here, but any per-run ANALYSIS of that directory must filter by job id.
    "dig14_winphase", "dig15_rebal", "dig16_warm", "dig17_ctx", "dig18_wscale",
    # dig19 diversity fleet (2026-08-26). Submitted twice as a scheduling race - 45050885 at
    # a 48 h limit into dig19_fleet, 45055xxx at 24 h into dig19b_fleet - because a 27-task
    # array reserving 48 h each backfills poorly. They are the SAME experiment, so at most one
    # of these directories should ever hold data; both are listed so selection works whichever
    # won. Deliberately separate roots, unlike dig18_wscale.
    "dig19_fleet", "dig19b_fleet",
]

EXP_ROOTS = {
    # Map a short campaign name to the experiment root holding its runs.
    # Override with --experiment-root, or set REWARDPROT_EXPERIMENTS.
    "default": os.environ.get("REWARDPROT_EXPERIMENTS", "./experiments"),
}

METRICS_CSV_HEADER = [
    "id", "sequence", "combined_score", "composition_score", "composition_score_stored",
    "digestibility_score",
    "length", "group", "seed", "iteration",
    "max_uncleavable_gap_combined", "cv_inter_site_spacing_combined",
    "pepsin_sites_per_100aa", "trypsin_sites_per_100aa",
    "mean_fragment_length", "max_fragment_length",
    "frac_short_fragments", "frac_sites_too_close_combined",
    "min_inter_site_spacing_combined", "aromatic_fraction",
    "net_charge_at_ph2_5",
]


def recompute_combined_scores(records: List[Dict], digestibility_weight: float,
                              length_weight: float = 0.0) -> None:
    """Normalize each metric to [0,1] across the full candidate pool, then combine.

    Without normalization the raw ranges differ (comp ~0.80–0.93, digestibility
    ~0.46–0.58), so a weight would not reflect true relative importance. After
    normalization a 1-point move in any dimension is equally significant.

    Three ranking dimensions, per the project objective (composition first, then
    shorter, then more even cleavage):
      composition   : higher is better
      digestibility : higher digestibility_score = lower cv / smaller max_gap
      shortness     : shorter is better  (norm_short = 1 for the shortest candidate)
    composition_weight = 1 - digestibility_weight - length_weight, so composition
    stays dominant unless the other two are set high. length_weight=0 (default)
    reproduces the previous composition+digestibility behaviour exactly.
    """
    comps = [r["composition_score"]  for r in records]
    digs  = [r["digestibility_score"] for r in records]
    lens  = [r["length"] for r in records]

    comp_min, comp_max = min(comps), max(comps)
    dig_min,  dig_max  = min(digs),  max(digs)
    len_min,  len_max  = min(lens),  max(lens)
    comp_range = comp_max - comp_min or 1.0
    dig_range  = dig_max  - dig_min  or 1.0
    len_range  = len_max  - len_min  or 1.0

    comp_weight = 1.0 - digestibility_weight - length_weight
    if comp_weight < 0.0:
        raise ValueError("digestibility-weight + length-weight must not exceed 1.0")

    for r in records:
        norm_comp  = (r["composition_score"]  - comp_min) / comp_range
        norm_dig   = (r["digestibility_score"] - dig_min)  / dig_range
        norm_short = (len_max - r["length"])   / len_range   # 1.0 = shortest
        r["combined_score"] = (
            comp_weight * norm_comp
            + digestibility_weight * norm_dig
            + length_weight * norm_short
        )

# ---------------------------------------------------------------------------
# Step 1 — load candidates from experiment metrics JSONs
# ---------------------------------------------------------------------------

_CTX_TRYPSIN = frozenset("KR")
_CTX_FORBID = frozenset("DEKRFLWYM")   # charged, or another cleavage residue


def _trypsin_context_quality(seq: str) -> float:
    """Fraction of this sequence's trypsin sites whose P2, P1' and P2' positions are free
    of charged residues and of other cleavage residues.

    Trypsin is hindered by charged residues or further cleavage residues at these
    positions, so a site failing the test is expected to be used poorly or not at all.
    The baseline value depends strongly on the target: the denser the forbidden residues
    are in the profile, the lower a randomly arranged sequence scores. Compare a pool
    against a shuffled control rather than against an absolute number.
    """
    total = clean = 0
    for i in range(len(seq) - 1):
        if seq[i] not in _CTX_TRYPSIN:
            continue
        if seq[i + 1] == "P":          # proline at P1' hinders trypsin; treated here as blocking
            continue
        total += 1
        ok = True
        for off in (-1, 1, 2):
            j = i + off
            if 0 <= j < len(seq) and seq[j] in _CTX_FORBID:
                ok = False
                break
        if ok:
            clean += 1
    return clean / total if total else 0.0


def _kmer_set(seq: str, k: int = 20) -> set:
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def _block_overlap(seq: str, seq_kmers: set, other_kmers: set, k: int = 20) -> float:
    """Fraction of `seq`'s residues lying inside k-mers that also occur in another
    sequence. Unlike MMseqs2 identity this has no coverage gate, so it still sees a pair
    that shares a long identical block but diverges elsewhere - exactly the case that
    slipped through in the v1-v3 pools, where sequences sharing 100+ identical residues
    passed a 60 % identity / 80 % coverage filter."""
    shared = seq_kmers & other_kmers
    if not shared:
        return 0.0
    covered = [False] * len(seq)
    for i in range(len(seq) - k + 1):
        if seq[i:i + k] in shared:
            for j in range(i, i + k):
                covered[j] = True
    return sum(covered) / len(seq) if seq else 0.0


def _longest_run(seq: str, aa: str) -> int:
    """Length of the longest run of consecutive `aa` in `seq`."""
    best = run = 0
    for c in seq:
        run = run + 1 if c == aa else 0
        if run > best:
            best = run
    return best


def load_candidates(
    exp_root: str,
    comp_min: float,
    length_min: int,
    length_max: int,
    max_gap: int,
    max_per_group: Optional[int],
    rescorer=None,
    cv_max: Optional[float] = None,
    max_proline: Optional[int] = None,
    min_context_quality: Optional[float] = None,
) -> List[Dict]:
    """Scan all groups × seeds × iterations; return records that pass all filters.

    If `rescorer` is given, composition_score is recomputed with a single fixed
    config for every candidate and the comp_min filter is applied to that value
    instead of the per-run stored score. The stored score is kept as
    composition_score_stored for provenance.
    """
    all_records: List[Dict] = []

    for group in SCAN_GROUPS:
        run_dirs = sorted(glob.glob(f"{exp_root}/{group}/*/"))
        if not run_dirs:
            continue

        group_seen: set = set()
        group_records: List[Dict] = []

        for run_dir in run_dirs:
            seed_name = os.path.basename(run_dir.rstrip("/"))
            metrics_dir = os.path.join(run_dir, "metrics")
            if not os.path.isdir(metrics_dir):
                continue

            metric_files = sorted(
                [f for f in os.listdir(metrics_dir)
                 if re.match(r"detailed_metrics_iteration_(\d+)\.json$", f)],
                key=lambda f: int(re.search(r"(\d+)", f).group(1)),
            )

            for mf in metric_files:
                iteration = int(re.search(r"(\d+)", mf).group(1))
                try:
                    with open(os.path.join(metrics_dir, mf)) as fh:
                        pool = json.load(fh)
                except Exception:
                    continue
                if not isinstance(pool, list):
                    continue

                for s in pool:
                    seq  = s.get("sequence", "")
                    comp = s.get("composition_score", 0.0)
                    length = s.get("length", len(seq))
                    # When rescoring, defer the comp_min cut until after the fixed
                    # config is applied; still cut on length/validity/dedup here.
                    if (not seq
                            or (rescorer is None and comp < comp_min)
                            or length < length_min
                            or length >= length_max
                            or seq in group_seen
                            or not all(c in CANONICAL_AA for c in seq)
                            or (max_proline is not None
                                and _longest_run(seq, "P") > max_proline)):
                        continue
                    group_seen.add(seq)
                    group_records.append({
                        "sequence":          seq,
                        "composition_score": comp,
                        "length":            length,
                        "seed":              seed_name,
                        "iteration":         iteration,
                        "group":             group,
                    })

        # Re-score composition with a single fixed config, then apply comp_min to
        # the rescored value. Composition scoring is cheap (amino-acid counting),
        # so doing it here on the length/dedup-passing set is inexpensive.
        if rescorer is not None:
            kept = []
            for r in group_records:
                r["composition_score_stored"] = r["composition_score"]
                r["composition_score"] = rescorer(r["sequence"])
                if r["composition_score"] >= comp_min:
                    kept.append(r)
            group_records = kept

        # Cap per group before computing (expensive) digestibility metrics
        if max_per_group and len(group_records) > max_per_group:
            group_records.sort(key=lambda r: r["composition_score"], reverse=True)
            group_records = group_records[:max_per_group]

        # Apply digestibility hard filters
        passed = 0
        for r in group_records:
            seq = r["sequence"]
            dm = cleavage_metrics(seq)
            if dm["max_uncleavable_gap_combined"] > max_gap:
                continue
            if cv_max is not None and dm.get("cv_inter_site_spacing_combined", 1.0) > cv_max:
                continue
            r.update(dm)
            r["trypsin_context_quality"] = _trypsin_context_quality(seq)
            if min_context_quality is not None and \
                    r["trypsin_context_quality"] < min_context_quality:
                continue
            cv = dm.get("cv_inter_site_spacing_combined", 1.0)
            max_gap_val = dm.get("max_uncleavable_gap_combined", float(max_gap))
            # max_gap_score: 1.0 when gap=0, ~0.5 at hard filter ceiling
            max_gap_score = 1.0 / (1.0 + max_gap_val / max_gap)
            cv_score = 1.0 / (1.0 + cv)
            r["digestibility_score"] = 0.5 * max_gap_score + 0.5 * cv_score
            all_records.append(r)
            passed += 1

        print(
            f"  {group:20s}  {len(run_dirs):3d} runs  "
            f"{len(group_seen):6d} unique  "
            f"{len(group_records):6d} after comp/len cap  "
            f"{passed:6d} pass digestibility"
        )

    print(f"\n  Total candidates: {len(all_records)}")
    return all_records


# ---------------------------------------------------------------------------
# Step 2 — diversity clustering (MMseqs2 or greedy fallback)
# ---------------------------------------------------------------------------

def _mmseqs_cluster_select(
    records: List[Dict],
    n_target: int,
    identity_max: float,
    threads: int,
    tmp_base: Optional[str],
    per_cluster: int = 1,
    strict_dedup: bool = False,
    max_block_overlap: Optional[float] = None,
) -> List[Dict]:
    tmpdir = tempfile.mkdtemp(dir=tmp_base, prefix="mm_pool_")
    try:
        fa_path = os.path.join(tmpdir, "candidates.fasta")
        with open(fa_path, "w") as f:
            for i, r in enumerate(records):
                f.write(f">cand_{i}\n{r['sequence']}\n")

        prefix = os.path.join(tmpdir, "clust")
        mmtmp  = os.path.join(tmpdir, "tmp")
        os.makedirs(mmtmp, exist_ok=True)

        subprocess.run(
            ["mmseqs", "easy-linclust",
             fa_path, prefix, mmtmp,
             "--min-seq-id", str(identity_max),
             "-c", "0.8", "--cov-mode", "1",
             "--threads", str(threads)],
            check=True, capture_output=True,
        )

        cluster_tsv = prefix + "_cluster.tsv"
        clusters: Dict[str, List[int]] = collections.defaultdict(list)
        with open(cluster_tsv) as f:
            for line in f:
                rep, member = line.strip().split("\t")
                clusters[rep].append(int(member.split("_")[1]))

        print(f"  MMseqs2: {len(clusters)} clusters from {len(records)} candidates")

        # Take the top per_cluster members of each cluster, not just the single best.
        # The dedup pass below enforces the pairwise identity constraint anyway, so
        # admitting runners-up can only add sequences that genuinely pass it. With
        # per_cluster=1 the candidate set is capped at the cluster count, which
        # becomes the binding limit once dedup removes most representatives.
        best_per_cluster = []
        for members in clusters.values():
            best_per_cluster.extend(_top_in_cluster(records, members, per_cluster))
        best_per_cluster.sort(key=lambda r: r["combined_score"], reverse=True)
        if per_cluster > 1:
            print(f"  Considering up to {per_cluster}/cluster: "
                  f"{len(best_per_cluster)} candidates into dedup")

        # linclust is a linear-time APPROXIMATE clustering: it is not transitive and
        # does not guarantee that the representatives of different clusters are below
        # identity_max. Two near-identical sequences can each become a cluster rep and
        # both leak into the pool. Re-verify the chosen reps with an all-vs-all search
        # and drop any that is >= identity_max to a higher-scoring rep already kept.
        deduped = _greedy_dedup_mmseqs(
            best_per_cluster, n_target, identity_max, threads, tmp_base, strict_dedup,
            max_block_overlap
        )
        return deduped

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _mmseqs_redundant_pairs(
    records: List[Dict],
    identity_max: float,
    threads: int,
    tmp_base: Optional[str],
    strict: bool = False,
) -> set:
    """All-vs-all MMseqs2 search over `records`; return the set of redundant index
    pairs {frozenset({i, j})} whose alignment satisfies the SAME identity + coverage
    criteria used for clustering (>= identity_max over >= 80% target coverage)."""
    if len(records) < 2:
        return set()
    tmpdir = tempfile.mkdtemp(dir=tmp_base, prefix="mm_dedup_")
    try:
        fa_path = os.path.join(tmpdir, "reps.fasta")
        with open(fa_path, "w") as f:
            for i, r in enumerate(records):
                f.write(f">rep_{i}\n{r['sequence']}\n")
        m8 = os.path.join(tmpdir, "aln.m8")
        mmtmp = os.path.join(tmpdir, "tmp")
        os.makedirs(mmtmp, exist_ok=True)
        pairs: set = set()
        # cov-mode 1 requires the target to be covered; cov-mode 0 requires both query
        # and target. A borderline pair can satisfy one and not the other, so `strict`
        # takes the union instead of trusting a single mode.
        for cov_mode in (["1", "0"] if strict else ["1"]):
            subprocess.run(
                ["mmseqs", "easy-search",
                 fa_path, fa_path, m8, mmtmp,
                 "--min-seq-id", str(identity_max),
                 "-c", "0.8", "--cov-mode", cov_mode,
                 "-s", "6.0",  # high sensitivity: this set is small, don't miss pairs
                 "--max-seqs", str(len(records)),
                 "--threads", str(threads),
                 "--format-output", "query,target,fident"],
                check=True, capture_output=True,
            )
            with open(m8) as fh:
                for line in fh:
                    q, t = line.split("\t")[:2]
                    qi, ti = int(q.split("_")[1]), int(t.split("_")[1])
                    if qi != ti:
                        pairs.add(frozenset((qi, ti)))

        # easy-search's prefilter can miss genuine near-duplicates that easy-cluster
        # merges: a 77% identity / 83% coverage pair survived the search-based check
        # under BOTH coverage modes. easy-cluster is the criterion the pool is judged
        # by downstream, so under `strict` we also cluster and treat any co-clustered
        # pair as redundant.
        if strict:
            for cov_mode in ("0", "1"):
                cl_pref = os.path.join(tmpdir, f"cl{cov_mode}")
                cl_tmp = os.path.join(tmpdir, f"cltmp{cov_mode}")
                os.makedirs(cl_tmp, exist_ok=True)
                subprocess.run(
                    ["mmseqs", "easy-cluster", fa_path, cl_pref, cl_tmp,
                     "--min-seq-id", str(identity_max),
                     "-c", "0.8", "--cov-mode", cov_mode,
                     "--threads", str(threads)],
                    check=False, capture_output=True,
                )
                tsv = cl_pref + "_cluster.tsv"
                if not os.path.exists(tsv):
                    continue
                members: dict = {}
                with open(tsv) as fh:
                    for line in fh:
                        parts = line.split()
                        if len(parts) < 2:
                            continue
                        rep_id, mem_id = parts[0], parts[1]
                        members.setdefault(rep_id, []).append(mem_id)
                for grp in members.values():
                    idx = [int(x.split("_")[1]) for x in grp]
                    for i in range(len(idx)):
                        for j in range(i + 1, len(idx)):
                            if idx[i] != idx[j]:
                                pairs.add(frozenset((idx[i], idx[j])))
        return pairs
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _greedy_dedup_mmseqs(
    sorted_records: List[Dict],
    n_target: int,
    identity_max: float,
    threads: int,
    tmp_base: Optional[str],
    strict: bool = False,
    max_block_overlap: Optional[float] = None,
    block_k: int = 20,
) -> List[Dict]:
    """Greedily keep the highest-scoring records such that no two kept records are
    >= identity_max to each other. `sorted_records` must already be sorted best-first.

    With `max_block_overlap`, a candidate is additionally rejected when more than that
    fraction of its residues sit in k-mers shared with an already-kept sequence. This
    catches near-duplicates that share a long block but fall below MMseqs2's coverage
    threshold, which identity filtering alone does not."""
    redundant = _mmseqs_redundant_pairs(sorted_records, identity_max, threads, tmp_base,
                                        strict)
    kmers = ([_kmer_set(r["sequence"], block_k) for r in sorted_records]
             if max_block_overlap is not None else None)
    kept_idx: List[int] = []
    blocked = 0
    for i in range(len(sorted_records)):
        if len(kept_idx) >= n_target:
            break
        if any(frozenset((i, j)) in redundant for j in kept_idx):
            continue
        if max_block_overlap is not None:
            seq_i = sorted_records[i]["sequence"]
            # _block_overlap is asymmetric: it reports the fraction of the FIRST sequence
            # covered. A short sequence can be heavily covered by a long one while the
            # reverse reads low, so both directions must be checked.
            if any(max(_block_overlap(seq_i, kmers[i], kmers[j], block_k),
                       _block_overlap(sorted_records[j]["sequence"], kmers[j], kmers[i],
                                      block_k)) > max_block_overlap
                   for j in kept_idx):
                blocked += 1
                continue
        kept_idx.append(i)
    if max_block_overlap is not None:
        print(f"  Block-overlap filter (>{max_block_overlap:.2f} of residues in shared "
              f"{block_k}-mers): rejected {blocked}")
    kept_set = set(kept_idx)
    dropped = sum(
        1 for i in range(len(sorted_records))
        if i not in kept_set and any(frozenset((i, j)) in redundant for j in kept_idx)
    )
    print(f"  Dedup verify: kept {len(kept_idx)} reps, "
          f"dropped {dropped} redundant (>= {identity_max} id) of {len(sorted_records)}")
    return [sorted_records[i] for i in kept_idx]


def _best_in_cluster(records: List[Dict], member_indices: List[int]) -> Dict:
    """Pick the record with the highest combined_score (composition + digestibility)."""
    return max(
        (records[i] for i in member_indices),
        key=lambda r: r["combined_score"],
    )


def _top_in_cluster(records: List[Dict], member_indices: List[int], k: int) -> List[Dict]:
    """The k highest-scoring records in a cluster, best first (k=1 -> [_best_in_cluster])."""
    members = sorted((records[i] for i in member_indices),
                     key=lambda r: r["combined_score"], reverse=True)
    return members[:max(1, k)]


def _simple_identity(a: str, b: str) -> float:
    """Indel-aware identity estimate (stdlib only).

    A positional zip() comparison is wrong for this data: a single insertion or
    deletion frame-shifts the rest of the sequence and drops the score to ~random,
    so two sequences that differ only by an indel look "diverse" and both survive.
    SequenceMatcher finds matching blocks across gaps, so an insertion no longer
    hides a near-duplicate. Normalized by the shorter sequence so that a short
    sequence fully contained in a longer one scores ~1.0."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    from difflib import SequenceMatcher
    # autojunk=False is essential: with a 20-letter amino-acid alphabet every residue
    # exceeds SequenceMatcher's 1%-frequency "junk" threshold on sequences >200 aa,
    # which would otherwise silently collapse the match count to near zero.
    sm = SequenceMatcher(None, a, b, autojunk=False)
    matches = sum(block.size for block in sm.get_matching_blocks())
    return matches / min(len(a), len(b))


def _greedy_select(records: List[Dict], n_target: int, identity_max: float) -> List[Dict]:
    candidates = sorted(records, key=lambda r: r["combined_score"], reverse=True)
    selected: List[Dict] = []
    selected_seqs: List[str] = []
    for cand in candidates:
        if len(selected) >= n_target:
            break
        seq = cand["sequence"]
        if not any(_simple_identity(seq, s) >= identity_max for s in selected_seqs):
            selected.append(cand)
            selected_seqs.append(seq)
    return selected


def select_diverse(
    records: List[Dict],
    n_target: int,
    identity_max: float,
    backend: str,
    threads: int,
    tmp_base: Optional[str],
    digestibility_weight: float = 0.3,
    per_cluster: int = 1,
    strict_dedup: bool = False,
    max_block_overlap: Optional[float] = None,
) -> List[Dict]:
    if backend == "mmseqs":
        try:
            return _mmseqs_cluster_select(records, n_target, identity_max, threads,
                                          tmp_base, per_cluster, strict_dedup,
                                          max_block_overlap)
        except Exception as e:
            print(f"  [MMseqs2 failed: {e} — falling back to greedy]")
    print("  Using greedy diversity selection (slow for large pools)")
    return _greedy_select(records, n_target, identity_max)


# ---------------------------------------------------------------------------
# Step 3 — write outputs
# ---------------------------------------------------------------------------

def write_outputs(selected: List[Dict], out_dir: str, variant: str, out_prefix: str = "best_pool") -> None:
    os.makedirs(out_dir, exist_ok=True)

    fasta_path = os.path.join(out_dir, f"{out_prefix}_{variant}.fasta")
    with open(fasta_path, "w") as f:
        for i, r in enumerate(selected):
            f.write(
                f">{out_prefix}_{variant}_{i:03d}"
                f"|score={r['combined_score']:.4f}"
                f"|comp={r['composition_score']:.4f}"
                f"|cv={r.get('cv_inter_site_spacing_combined', 0):.2f}"
                f"|gap={r.get('max_uncleavable_gap_combined', 0):.0f}"
                f"|len={r['length']}"
                f"|{r['group']}|{r['seed']}|iter{r['iteration']}\n"
            )
            f.write(r["sequence"] + "\n")
    print(f"  FASTA : {fasta_path}")

    csv_path = os.path.join(out_dir, f"{out_prefix}_{variant}_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_CSV_HEADER, extrasaction="ignore")
        writer.writeheader()
        for i, r in enumerate(selected):
            row = dict(r)
            row["id"] = f"{out_prefix}_{variant}_{i:03d}"
            writer.writerow(row)
    print(f"  CSV   : {csv_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    variant: str,
    out_dir: str,
    n_target: int,
    comp_min: float,
    length_min: int,
    length_max: int,
    max_gap: int,
    identity_max: float,
    backend: str,
    threads: int,
    tmp_base: Optional[str],
    max_per_group: Optional[int],
    digestibility_weight: float = 0.3,
    length_weight: float = 0.0,
    out_prefix: str = "best_pool",
    per_cluster: int = 1,
    rescorer=None,
    cv_max: Optional[float] = None,
    max_proline: Optional[int] = None,
    strict_dedup: bool = False,
    max_block_overlap: Optional[float] = None,
    min_context_quality: Optional[float] = None,
) -> None:
    exp_root = EXP_ROOTS[variant]

    print(f"\n{'='*65}")
    print(f"  {variant}  —  {exp_root}")
    print(f"  Comp filter      : score > {comp_min}"
          f"{'  (rescored, single fixed config)' if rescorer else '  (per-run stored score)'}")
    print(f"  Length filter    : {length_min} – {length_max} AA")
    print(f"  Digest filter    : max_gap ≤ {max_gap} AA" + (f", cv ≤ {cv_max}" if cv_max is not None else ""))
    print(f"  Ranking          : combined = {1-digestibility_weight-length_weight:.0%} comp"
          f" + {digestibility_weight:.0%} digestibility + {length_weight:.0%} shortness")
    if max_per_group:
        print(f"  Group cap        : {max_per_group} per sweep group (pre-filter)")
    print(f"  Selection        : {n_target} seqs,  identity_max={identity_max}  ({backend})")
    print(f"{'='*65}\n")

    candidates = load_candidates(
        exp_root, comp_min, length_min, length_max,
        max_gap, max_per_group, rescorer, cv_max, max_proline, min_context_quality,
    )
    if not candidates:
        print("No candidates passed filters — check thresholds.")
        return

    recompute_combined_scores(candidates, digestibility_weight, length_weight)

    print(f"\nClustering and selecting {n_target} diverse sequences...")
    selected = select_diverse(candidates, n_target, identity_max, backend, threads,
                              tmp_base, digestibility_weight, per_cluster, strict_dedup,
                              max_block_overlap)

    if len(selected) < n_target:
        print(
            f"  WARNING: only {len(selected)} sequences selected (target {n_target}). "
            f"Try lowering --comp-min or --identity-max."
        )

    comb_vals = [r["combined_score"] for r in selected]
    comp_vals = [r["composition_score"] for r in selected]
    cv_vals   = [r.get("cv_inter_site_spacing_combined", 0) for r in selected]
    gap_vals  = [r.get("max_uncleavable_gap_combined", 0) for r in selected]
    print(f"\n  combined_score    : mean={np.mean(comb_vals):.4f}  "
          f"min={min(comb_vals):.4f}  max={max(comb_vals):.4f}")
    print(f"  composition_score : mean={np.mean(comp_vals):.4f}  "
          f"min={min(comp_vals):.4f}  max={max(comp_vals):.4f}")
    print(f"  cv_spacing        : mean={np.mean(cv_vals):.3f}  "
          f"min={min(cv_vals):.3f}  max={max(cv_vals):.3f}")
    print(f"  max_gap           : mean={np.mean(gap_vals):.1f}  "
          f"max={max(gap_vals):.0f}  (hard filter: ≤{max_gap})")

    write_outputs(selected, out_dir, variant, out_prefix=out_prefix)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Select a diverse, digestibility-filtered pool of protein sequences."
    )
    p.add_argument("--variants",       default="default",
                   help="Comma-separated campaign names, each a key of EXP_ROOTS")
    p.add_argument("--out-dir",        default="./pools")
    p.add_argument("--n-target",       type=int,   default=200)
    p.add_argument("--comp-min",       type=float, default=0.85,
                   help="Minimum composition_score (default 0.85)")
    p.add_argument("--length-min",     type=int,   default=80)
    p.add_argument("--length-max",     type=int,   default=400)
    p.add_argument("--max-gap",        type=int,   default=20,
                   help="Max uncleavable gap in AA (default 20, ≈5× target spacing)")
    p.add_argument("--identity-max",   type=float, default=0.50,
                   help="MMseqs2 cluster identity threshold (default 0.50)")
    p.add_argument("--per-cluster",    type=int, default=1,
                   help="How many top members per MMseqs2 cluster to feed into the dedup "
                        "pass (default 1). The dedup pass enforces identity_max regardless, "
                        "so >1 only admits sequences that genuinely pass it; it lifts the "
                        "cap imposed by the raw cluster count.")
    p.add_argument("--backend",        choices=["mmseqs", "simple"], default="mmseqs")
    p.add_argument("--threads",        type=int,   default=4)
    p.add_argument("--mmseqs-tmp",     default=None)
    p.add_argument("--max-per-group",  type=int,   default=5000,
                   help="Cap candidates per sweep group before digestibility filter "
                        "(keeps memory manageable; default 5000)")
    p.add_argument("--digestibility-weight", type=float, default=0.3,
                   help="Weight of digestibility (cv_spacing) in combined ranking score "
                        "(0=pure composition, 1=pure digestibility, default 0.3)")
    p.add_argument("--out-prefix", default="best_pool",
                   help="Prefix for output filenames: <out-prefix>_<variant>.fasta (default: best_pool)")
    p.add_argument("--length-weight", type=float, default=0.0,
                   help="Share of the combined ranking score given to shortness "
                        "(shorter = better). composition gets 1 - digestibility-weight "
                        "- length-weight. Default 0 = composition+digestibility only.")
    p.add_argument("--max-proline", type=int, default=None,
                   help="Reject sequences with a run of more than N consecutive prolines "
                        "(the proline-blocking rule named in this file's docstring). "
                        "Off by default, reproducing pools selected before it existed.")
    p.add_argument("--min-context-quality", type=float, default=None,
                   help="Require at least this fraction of a candidate's trypsin sites to "
                        "have P2, P1' and P2' free of charged and cleavage residues ("
                        "selectivity rule). Pools to date sit near 0.20. Off by default.")
    p.add_argument("--max-block-overlap", type=float, default=None,
                   help="Reject a candidate when more than this fraction of its residues "
                        "lie in 20-mers shared with an already-selected sequence. Catches "
                        "near-duplicates that share a long block but fall under MMseqs2's "
                        "coverage gate. Off by default. 0.25 is a reasonable setting.")
    p.add_argument("--strict-dedup", action="store_true",
                   help="Verify final redundancy under both MMseqs2 coverage modes and "
                        "take the union, catching borderline pairs a single mode misses.")
    p.add_argument("--cv-max", type=float, default=None,
                   help="Hard filter: drop candidates with cv_inter_site_spacing_combined "
                        "above this (lower cv = more even cleavage). Off by default.")
    p.add_argument("--rescore-comp", action="store_true",
                   help="Recompute composition_score for every candidate with a single "
                        "fixed config before applying --comp-min, instead of using each "
                        "run's stored score (which used the run's own comp_alpha). "
                        "Requires --target-freq-path.")
    p.add_argument("--target-freq-path", default=None,
                   help="Target amino-acid frequencies JSON, required with --rescore-comp.")
    p.add_argument("--reward-utils-dir", default=None,
                   help="Directory containing reward_utils.py (default: alongside the "
                        "target-freq file).")
    p.add_argument("--comp-alpha", type=float, default=CANONICAL_COMP_PARAMS["alpha"],
                   help=f"Rescore composition alpha (default {CANONICAL_COMP_PARAMS['alpha']}, "
                        "the config the dominant campaigns trained with).")
    p.add_argument("--comp-beta", type=float, default=CANONICAL_COMP_PARAMS["beta"])
    p.add_argument("--comp-w-softmax", type=float, default=CANONICAL_COMP_PARAMS["w_softmax"])
    p.add_argument("--comp-zero-alpha", type=float, default=CANONICAL_COMP_PARAMS["zero_alpha"])
    p.add_argument("--comp-clip", type=float, default=CANONICAL_COMP_PARAMS["clip"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    rescorer = None
    if args.rescore_comp:
        if not args.target_freq_path:
            sys.exit("--rescore-comp requires --target-freq-path")
        params = {
            "beta": args.comp_beta,
            "epsilon": CANONICAL_COMP_PARAMS["epsilon"],
            "clip": args.comp_clip,
            "alpha": args.comp_alpha,
            "w_rms": CANONICAL_COMP_PARAMS["w_rms"],
            "w_softmax": args.comp_w_softmax,
            "zero_alpha": args.comp_zero_alpha,
        }
        rescorer = make_comp_rescorer(
            args.target_freq_path, args.reward_utils_dir, params)

    for variant in [v.strip() for v in args.variants.split(",")]:
        if variant not in EXP_ROOTS:
            print(f"Unknown variant '{variant}' — skipping")
            continue
        run(
            variant=variant,
            out_dir=args.out_dir,
            n_target=args.n_target,
            comp_min=args.comp_min,
            length_min=args.length_min,
            length_max=args.length_max,
            max_gap=args.max_gap,
            identity_max=args.identity_max,
            backend=args.backend,
            threads=args.threads,
            tmp_base=args.mmseqs_tmp,
            max_per_group=args.max_per_group,
            digestibility_weight=args.digestibility_weight,
            length_weight=args.length_weight,
            out_prefix=args.out_prefix,
            per_cluster=args.per_cluster,
            rescorer=rescorer,
            cv_max=args.cv_max,
            max_proline=args.max_proline,
            strict_dedup=args.strict_dedup,
            max_block_overlap=args.max_block_overlap,
            min_context_quality=args.min_context_quality,
        )

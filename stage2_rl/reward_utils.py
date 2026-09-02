from collections import Counter
import numpy as np
import math
import json

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False


TARGET_FREQ = {}
ESSENTIAL_AAS = set()
NONESSENTIAL_AAS = set()
INTERCHANGEABLE_GROUPS = []
PRECURSOR_PRODUCT_GROUPS = []
TAG_SEQUENCES = []

REWARD_CONFIG = {
    "composition_mode": "differentiated",
    "essential_under_weight": 3.0,
    "essential_over_weight": 0.35,
    "nonessential_weight": 1.0,
    "interchangeable_weight": 1.5,
    "composition_weight": 0.55,
    "solubility_weight": 0.30,
    "length_weight": 0.15,
    "digestibility_weight": 0.0,   # 0 = disabled (backward-compatible default)
    "digestibility_max_gap_ref": 20.0,  # AA reference for max-gap normalization
    # Split of digestibility_score between its two components. 0.5 reproduces the
    # original fixed 0.5*max_gap + 0.5*evenness. Raise to push the reward toward
    # evenly spaced sites when max-gap is already handled by a hard filter.
    "digestibility_evenness_share": 0.5,
    # Composition gate for the digestibility term: below this composition the
    # digestibility reward is suppressed, so composition must be earned first.
    # 0.0 = disabled (default, original behaviour).
    "digestibility_comp_gate": 0.0,
    "digestibility_comp_gate_sharpness": 40.0,
    # Length reward trapezoid: score ramps MIN->PEAK_START, is 1.0 across the peak,
    # then decays PEAK_END->MAX. Defaults match the historical module constants.
    "length_min": None,
    "length_peak_start": None,
    "length_peak_end": None,
    "length_max": None,
    "hydrophobic_run_penalty": 0.6,
    "cysteine_penalty": 0.7,
    "aromatic_penalty": 0.8,
    "instability_bonus": 0.5,
}

# ---------------------------------------------------------------------------
# Digestibility helpers (self-contained; no external imports needed)
# Cleavage rules mirror analyze_sequences.py:
#   pepsin  : cuts after F/L/W/Y/M; proline block optional via
#             REWARD_CONFIG["pepsin_block_before_p"] (default False = historical behaviour)
#   trypsin : cuts after K/R, blocked before P    (pancreatic, pH 7)
# Combined site union → max gap + CV of fragment lengths
# ---------------------------------------------------------------------------
_PEPSIN_P1  = frozenset("FLWYM")
_TRYPSIN_P1 = frozenset("KR")
_CHYMOTRYPSIN_P1 = frozenset("FWY")  # pancreatic phase, used by the per-phase component


_CONTEXT_FORBID = frozenset("DEKRFLWYM")  # charged, or another cleavage residue


def _cleavage_sites(seq: str, p1: frozenset, block_before_p: bool,
                    context_forbid: frozenset = None,
                    context_positions: tuple = (-1, 1, 2)):
    """Cleavage sites for one specificity.

    With `context_forbid`, a site is kept only when none of the residues at the given
    offsets from P1 is in that set. Trypsin is hindered by charged
    residues, or by other cleavage residues, at P2 (-1), P1' (+1) and P2' (+2); avoiding
    them at P2' also means the next usable site lies no closer than P3', which releases a
    tripeptide. Default None reproduces the residue-identity-only behaviour of every run
    before this option existed.
    """
    sites = []
    last = len(seq) - 1
    for i in range(last):
        if seq[i] in p1:
            if block_before_p and seq[i + 1] == "P":
                continue
            if context_forbid is not None:
                bad = False
                for off in context_positions:
                    j = i + off
                    if 0 <= j < len(seq) and seq[j] in context_forbid:
                        bad = True
                        break
                if bad:
                    continue
            sites.append(i)
    return sites


def _fragment_lengths(seq_len: int, sites: list):
    if seq_len == 0:
        return []
    if not sites:
        return [seq_len]
    lengths = []
    prev = -1
    for s in sites:
        lengths.append(s - prev)
        prev = s
    lengths.append(seq_len - 1 - prev)
    return [ln for ln in lengths if ln > 0]

LENGTH_PEAK_START = 110
LENGTH_PEAK_END   = 250
LENGTH_MIN        = 70
LENGTH_MAX        = 400

HYDROPHOBIC = set("VILFWMY")
AROMATIC = set("FWY")
POLAR_CHARGED = set("DEKRNSTQH")


def _load_target_frequencies(config_path):
    if not config_path:
        raise ValueError("target frequencies path is required")
    with open(config_path, "r") as f:
        return json.load(f)


def configure_target_frequencies(config_path):
    data = _load_target_frequencies(config_path)

    reserved = {
        "essential_aas",
        "nonessential_aas",
        "interchangeable_groups",
        "precursor_product_groups",
        "tag_sequences",
        "composition_mode",
        "essential_under_weight",
        "essential_over_weight",
        "nonessential_weight",
        "interchangeable_weight",
        "composition_weight",
        "solubility_weight",
        "length_weight",
        "digestibility_weight",
        "digestibility_max_gap_ref",
        "digestibility_evenness_share",
        "digestibility_comp_gate",
        "digestibility_comp_gate_sharpness",
        "length_min",
        "length_peak_start",
        "length_peak_end",
        "length_max",
        "hydrophobic_run_penalty",
        "cysteine_penalty",
        "aromatic_penalty",
        "instability_bonus",
    }

    TARGET_FREQ.clear()
    TARGET_FREQ.update({k: v for k, v in data.items() if k not in reserved})

    ESSENTIAL_AAS.clear()
    ESSENTIAL_AAS.update(data.get("essential_aas", ["R", "H", "I", "L", "K", "M", "F", "T", "W", "V"]))

    NONESSENTIAL_AAS.clear()
    NONESSENTIAL_AAS.update(data.get("nonessential_aas", [aa for aa in TARGET_FREQ if aa not in ESSENTIAL_AAS]))

    INTERCHANGEABLE_GROUPS.clear()
    INTERCHANGEABLE_GROUPS.extend(data.get("interchangeable_groups", []))

    PRECURSOR_PRODUCT_GROUPS.clear()
    PRECURSOR_PRODUCT_GROUPS.extend(data.get("precursor_product_groups", []))

    TAG_SEQUENCES.clear()
    TAG_SEQUENCES.extend(data.get("tag_sequences", []))

    for k in REWARD_CONFIG:
        if k in data:
            REWARD_CONFIG[k] = data[k]

    return config_path


def _ensure_configured():
    if not TARGET_FREQ:
        raise RuntimeError("target frequencies are not configured; pass --target_freq_path and call configure_target_frequencies")


def strip_known_tags(seq: str) -> str:
    seq = seq.upper()
    for tag in TAG_SEQUENCES:
        tag = tag.upper()
        if seq.startswith(tag):
            seq = seq[len(tag):]
        if seq.endswith(tag):
            seq = seq[:-len(tag)]
    return seq


def max_run_of_set(seq: str, aa_set: set) -> int:
    best = 0
    cur = 0
    for aa in seq:
        if aa in aa_set:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def length_window():
    """Effective (min, peak_start, peak_end, max) for the length reward.

    Falls back to the module constants when REWARD_CONFIG leaves a bound as None,
    so callers that never set them keep the historical 70/110/250/400 trapezoid.
    """
    def _g(key, default):
        v = REWARD_CONFIG.get(key)
        return default if v is None else float(v)
    return (_g("length_min", LENGTH_MIN),
            _g("length_peak_start", LENGTH_PEAK_START),
            _g("length_peak_end", LENGTH_PEAK_END),
            _g("length_max", LENGTH_MAX))


def length_score(seq: str) -> float:
    L = len(seq)
    lo, peak_start, peak_end, hi = length_window()
    if L < lo:
        return 0.0
    if peak_start > lo and L < peak_start:
        return (L - lo) / (peak_start - lo)
    if L <= peak_end:
        return 1.0
    if hi > peak_end and L <= hi:
        return (hi - L) / (hi - peak_end)
    return 0.0


def composition_score_differentiated(seq: str, beta=20.0, epsilon=1e-12, clip=None, alpha=60.0, w_rms=1.0, w_softmax=0.9, zero_alpha=3.0, rel_boost=0.0, rel_floor=0.005):
    _ensure_configured()
    seq = strip_known_tags(seq.upper())
    L = len(seq)
    if L == 0:
        return 0.0

    counts = Counter(seq)

    essential_under = REWARD_CONFIG["essential_under_weight"]
    essential_over = REWARD_CONFIG["essential_over_weight"]
    nonessential_w = REWARD_CONFIG["nonessential_weight"]
    interchangeable_w = REWARD_CONFIG["interchangeable_weight"]

    # Map product AA -> precursor AA for asymmetric (one-way) biosynthetic
    # relations (e.g. F -> Y via phenylalanine hydroxylase, M -> C via
    # transsulfuration). Surplus precursor counts toward the product, but
    # NOT the other way around.
    product_to_precursor = {
        g["product"]: g["precursor"]
        for g in PRECURSOR_PRODUCT_GROUPS
        if "product" in g and "precursor" in g
    }
    precursor_set = set(product_to_precursor.values())

    loss_terms = []

    for aa, q in TARGET_FREQ.items():
        p = counts.get(aa, 0) / L

        if aa in product_to_precursor:
            # Conditionally biosynthesisable product: surplus precursor flows in.
            prec = product_to_precursor[aa]
            q_prec = TARGET_FREQ.get(prec, 0.0)
            p_prec = counts.get(prec, 0) / L
            surplus_prec = max(0.0, p_prec - q_prec)
            p_eff = p + surplus_prec
            # Respect essential classification: C and Y can be in essential_aas,
            # so apply the appropriate penalty weight on the effective deficit.
            # One-directional: surplus product does NOT help the precursor.
            if p_eff < q:
                w_under = essential_under if aa in ESSENTIAL_AAS else nonessential_w
                e = w_under * (q - p_eff)
            else:
                # Use raw p here (not p_eff) so we don't double-count
                # precursor surplus as product over-shoot.
                w_over = essential_over if aa in ESSENTIAL_AAS else nonessential_w
                e = w_over * max(0.0, p - q)
        elif aa in ESSENTIAL_AAS:
            if p < q:
                e = essential_under * (q - p)
            else:
                # If this essential AA is a precursor for a product, mild
                # surplus is biologically fine (it can be hydroxylated /
                # transsulfurated). We use the same `essential_over` weight
                # to keep extreme over-shoot in check.
                e = essential_over * (p - q)
        else:
            e = nonessential_w * abs(p - q)

        if q < epsilon and p > epsilon:
            e *= zero_alpha

        if rel_boost > 0:
            q_eff = max(q, rel_floor)
            e *= (1.0 + rel_boost * abs(p - q) / q_eff)

        if clip is not None:
            e = min(e, clip)

        loss_terms.append(e)

    # Legacy symmetric pools (kept for backward compatibility with old configs
    # that still define `interchangeable_groups`). New configs should use
    # `precursor_product_groups` instead.
    for group in INTERCHANGEABLE_GROUPS:
        members = group["members"]
        target = float(group["target"])
        observed = sum(counts.get(aa, 0) for aa in members) / L
        group_err = interchangeable_w * abs(observed - target)
        if clip is not None:
            group_err = min(group_err, clip)
        loss_terms.append(group_err)

    if not loss_terms:
        return 0.0

    e = np.array(loss_terms, dtype=np.float64)
    e_rms = float(np.sqrt(np.mean(e ** 2)))
    # Smooth-max (log-sum-exp) replaces hard max; alpha controls sharpness
    e_clipped = np.clip(alpha * e, -500, 500)
    e_smooth_max = float((1.0 / alpha) * np.log(np.mean(np.exp(e_clipped))))
    loss = w_rms * e_rms + w_softmax * e_smooth_max
    return float(math.exp(-beta * loss))


def solubility_score(seq: str) -> float:
    seq = strip_known_tags(seq.upper())
    if not seq:
        return 0.0

    L = len(seq)

    hydrophobic_frac = sum(aa in HYDROPHOBIC for aa in seq) / L
    aromatic_frac = sum(aa in AROMATIC for aa in seq) / L
    polar_frac = sum(aa in POLAR_CHARGED for aa in seq) / L
    cysteine_frac = seq.count("C") / L
    hydrophobic_run = max_run_of_set(seq, HYDROPHOBIC)

    score = (
        0.8 * polar_frac
        - 0.9 * hydrophobic_frac
        - REWARD_CONFIG["aromatic_penalty"] * aromatic_frac
        - REWARD_CONFIG["cysteine_penalty"] * cysteine_frac
        - REWARD_CONFIG["hydrophobic_run_penalty"] * min(hydrophobic_run / 6.0, 1.0)
    )

    if BIOPYTHON_AVAILABLE:
        pa = ProteinAnalysis(seq)
        gravy = pa.gravy()
        instability = pa.instability_index()
        charge = abs(pa.charge_at_pH(7.0)) / L

        score += (
            0.8 * (-gravy)
            + 0.7 * charge
            + REWARD_CONFIG["instability_bonus"] * min(instability / 60.0, 1.0)
        )

    # squash to [0,1]
    return float(1.0 / (1.0 + math.exp(-score)))


def composition_score_v2(seq, beta=80.0, epsilon=1e-12, clip=None, alpha=120.0, w_rms=1.0, w_softmax=1.0, zero_alpha=10.0):
    """Original v2 absolute-deviation composition score (copy2 implementation)."""
    _ensure_configured()
    seq = strip_known_tags(seq.upper())
    L = len(seq)
    if L == 0:
        return 0.0

    counts = Counter(seq)
    aa_list = list(TARGET_FREQ.keys())

    p = np.array([counts.get(aa, 0) / L for aa in aa_list], dtype=np.float64)
    q = np.array([TARGET_FREQ[aa] for aa in aa_list], dtype=np.float64)

    e = np.abs(p - q)

    zero_mask = q < 1e-9
    if np.any(zero_mask):
        e[zero_mask] = e[zero_mask] * zero_alpha

    if clip is not None:
        e = np.minimum(e, clip)

    e_rms = float(np.sqrt(np.mean(e ** 2)))

    x = alpha * e
    x_max = np.max(x)
    e_softmax = float((np.log(np.mean(np.exp(x - x_max)) + epsilon) + x_max) / alpha)

    loss = w_rms * e_rms + w_softmax * e_softmax
    return float(math.exp(-beta * loss))


def composition_score_cosine(seq, beta=200.0, epsilon=1e-12, **kwargs):
    """Cosine-similarity composition score.

    Treats the observed AA frequency vector p and the target vector q as
    points on R^{|AA|} and scores how well their directions match:

        loss  = 1 - cos_sim(p, q)
        score = exp(-beta * loss)

    No essential/non-essential weighting, no smooth-max. This is a pure
    direction-matching baseline for the paper ablation.
    """
    _ensure_configured()
    seq = strip_known_tags(seq.upper())
    L = len(seq)
    if L == 0:
        return 0.0

    counts = Counter(seq)
    aa_list = list(TARGET_FREQ.keys())

    p = np.array([counts.get(aa, 0) / L for aa in aa_list], dtype=np.float64)
    q = np.array([TARGET_FREQ[aa] for aa in aa_list], dtype=np.float64)

    p_norm = float(np.linalg.norm(p))
    q_norm = float(np.linalg.norm(q))
    if p_norm < epsilon or q_norm < epsilon:
        return 0.0

    cos_sim = float(np.dot(p, q) / (p_norm * q_norm))
    # Numerical clamp; theoretical range for non-negative vectors is [0, 1].
    cos_sim = max(-1.0, min(1.0, cos_sim))
    loss = 1.0 - cos_sim
    return float(math.exp(-beta * loss))


def composition_score_global_dev(seq, beta=300.0, epsilon=1e-12, **kwargs):
    """Simple global-deviation composition score.

    Symmetric, uniform-weight L1 deviation between observed and target
    amino-acid frequencies (no essential/non-essential distinction, no
    smooth-max, no zero-target amplification):

        loss  = mean_i |p_i - q_i|
        score = exp(-beta * loss)

    Serves as the simplest possible composition-matching baseline.
    """
    _ensure_configured()
    seq = strip_known_tags(seq.upper())
    L = len(seq)
    if L == 0:
        return 0.0

    counts = Counter(seq)
    aa_list = list(TARGET_FREQ.keys())

    p = np.array([counts.get(aa, 0) / L for aa in aa_list], dtype=np.float64)
    q = np.array([TARGET_FREQ[aa] for aa in aa_list], dtype=np.float64)

    loss = float(np.mean(np.abs(p - q)))
    return float(math.exp(-beta * loss))


def composition_score_l2(seq, beta=100.0, epsilon=1e-12, **kwargs):
    """L2 (RMS) composition score.

    Symmetric, uniform-weight Euclidean deviation between observed and
    target amino-acid frequencies (no essential/non-essential distinction,
    no smooth-max, no zero-target amplification):

        loss  = sqrt( mean_i (p_i - q_i)^2 )
        score = exp(-beta * loss)

    Differs from global_dev (L1) in that quadratic weighting penalises
    a single large residue residual disproportionately more than several
    small ones, while still avoiding the smooth-max/asymmetric machinery
    of the differentiated reward.
    """
    _ensure_configured()
    seq = strip_known_tags(seq.upper())
    L = len(seq)
    if L == 0:
        return 0.0

    counts = Counter(seq)
    aa_list = list(TARGET_FREQ.keys())

    p = np.array([counts.get(aa, 0) / L for aa in aa_list], dtype=np.float64)
    q = np.array([TARGET_FREQ[aa] for aa in aa_list], dtype=np.float64)

    loss = float(np.sqrt(np.mean((p - q) ** 2)))
    return float(math.exp(-beta * loss))


def composition_score(seq, beta=20.0, epsilon=1e-12, clip=None, alpha=60.0, w_rms=1.0, w_softmax=0.9, zero_alpha=3.0, rel_boost=0.0, rel_floor=0.005, composition_mode=None, **kwargs):
    mode = (composition_mode or REWARD_CONFIG.get("composition_mode", "differentiated")).lower()
    if mode == "v2":
        return composition_score_v2(seq, beta=beta, epsilon=epsilon, clip=clip, alpha=alpha, w_rms=w_rms, w_softmax=w_softmax, zero_alpha=zero_alpha)
    if mode == "cosine":
        return composition_score_cosine(seq, beta=beta, epsilon=epsilon)
    if mode in ("global_dev", "global_deviation"):
        return composition_score_global_dev(seq, beta=beta, epsilon=epsilon)
    if mode == "l2":
        return composition_score_l2(seq, beta=beta, epsilon=epsilon)
    return composition_score_differentiated(seq, beta=beta, epsilon=epsilon, clip=clip, alpha=alpha, w_rms=w_rms, w_softmax=w_softmax, zero_alpha=zero_alpha, rel_boost=rel_boost, rel_floor=rel_floor)


def composition_score_legacy(seq, beta=20.0, epsilon=1e-12, clip=None, alpha=60.0, w_rms=1.0, w_softmax=0.9, zero_alpha=10.0):
    """Legacy composition score used in copy2 for side-by-side comparison plots."""
    _ensure_configured()
    seq = strip_known_tags(seq.upper())
    L = len(seq)
    if L == 0:
        return 0.0

    counts = Counter(seq)
    aa_list = list(TARGET_FREQ.keys())

    p = np.array([counts.get(aa, 0) / L for aa in aa_list], dtype=np.float64)
    q = np.array([TARGET_FREQ[aa] for aa in aa_list], dtype=np.float64)

    e = np.abs(p - q)

    zero_mask = q < epsilon
    if np.any(zero_mask):
        e[zero_mask] = e[zero_mask] * zero_alpha

    if clip is not None:
        e = np.minimum(e, clip)

    e_rms = float(np.sqrt(np.mean(e ** 2)))

    # Numerically stable log-mean-exp smooth max
    x = alpha * e
    x_max = np.max(x)
    e_softmax = float((np.log(np.mean(np.exp(x - x_max)) + epsilon) + x_max) / alpha)

    loss = w_rms * e_rms + w_softmax * e_softmax
    return float(math.exp(-beta * loss))


def digestibility_score(seq: str, max_gap_ref: float = None) -> float:
    """Combined digestibility score, split by REWARD_CONFIG["digestibility_evenness_share"]
    (default 0.5, i.e. the original 0.5 * max_gap_score + 0.5 * evenness_score).

    Higher is better. Both components are in [0, 1].
      max_gap_score  : penalises long undigested stretches (the main digestibility concern)
      evenness_score : penalises clustered vs. evenly spaced cleavage sites

    max_gap_ref: AA reference for max-gap normalisation (default from REWARD_CONFIG).
    Disabled when REWARD_CONFIG["digestibility_weight"] == 0 (default), so calling
    this explicitly is only needed if you want the raw score.
    """
    seq = strip_known_tags(seq.upper())
    n = len(seq)
    if n == 0:
        return 0.0

    if max_gap_ref is None:
        max_gap_ref = float(REWARD_CONFIG.get("digestibility_max_gap_ref", 20.0))

    # Pepsin is proline-permissive by default, preserving the behaviour of every run
    # before this option existed. Set `pepsin_block_before_p: true` to apply the same
    # proline block used for trypsin; this is biochemically the stricter reading and it closes a
    # loophole (a cleavage residue parked before a proline scores as a site but does not
    # cut). It matters most when the target is proline-rich.
    pep_block_p = bool(REWARD_CONFIG.get("pepsin_block_before_p", False))
    # Context rule for trypsin: P2/P1'/P2' free of charged and cleavage residues.
    # Off by default. Enabling it can remove most trypsin sites, by a fraction that
    # depends on how much of the target profile the forbidden residues occupy.
    tryp_ctx = _CONTEXT_FORBID if REWARD_CONFIG.get("trypsin_context_rule", False) else None
    pepsin  = _cleavage_sites(seq, _PEPSIN_P1,  block_before_p=pep_block_p)
    trypsin = _cleavage_sites(seq, _TRYPSIN_P1, block_before_p=True,
                              context_forbid=tryp_ctx)
    combined = sorted(set(pepsin) | set(trypsin))

    # Max-gap component
    if not combined:
        max_gap = n
    else:
        prev = -1
        max_gap = 0
        for pos in combined:
            gap = pos - prev
            if gap > max_gap:
                max_gap = gap
            prev = pos
        max_gap = max(max_gap, (n - 1) - prev)
    max_gap_s = 1.0 / (1.0 + max_gap / max_gap_ref)

    # Evenness (CV) component
    frags = _fragment_lengths(n, combined)
    if len(frags) >= 2:
        mean_g = sum(frags) / len(frags)
        std_g  = (sum((g - mean_g) ** 2 for g in frags) / len(frags)) ** 0.5
        cv = std_g / mean_g if mean_g > 0 else 0.0
    else:
        cv = 0.0
    cv_s = 1.0 / (1.0 + cv)

    # Default 0.5 reproduces the original fixed even split.
    ev_share = REWARD_CONFIG.get("digestibility_evenness_share", 0.5)
    ev_share = 0.5 if ev_share is None else min(1.0, max(0.0, float(ev_share)))
    base = (1.0 - ev_share) * max_gap_s + ev_share * cv_s

    # ---- optional components, all default to 0.0 = historical behaviour ----
    win_share   = float(REWARD_CONFIG.get("digestibility_window_share", 0.0) or 0.0)
    phase_share = float(REWARD_CONFIG.get("digestibility_phase_share", 0.0) or 0.0)
    ctx_share   = float(REWARD_CONFIG.get("digestibility_context_share", 0.0) or 0.0)
    if win_share <= 0.0 and phase_share <= 0.0 and ctx_share <= 0.0:
        return base

    # Window component: the protocol targets peptides close to three residues. The composition
    # target already fixes the MEAN fragment length, so what is optimisable is the share
    # of fragments actually landing in the wanted window rather than above or below it.
    win_lo = int(REWARD_CONFIG.get("digestibility_window_min", 3))
    win_hi = int(REWARD_CONFIG.get("digestibility_window_max", 4))
    window_s = (sum(1 for g in frags if win_lo <= g <= win_hi) / len(frags)) if frags else 0.0

    # Phase component: digestion is sequential, pepsin alone in the stomach and the
    # pancreatic enzymes later, so scoring only the union of all sites overstates how
    # finely the protein is cut at each stage. Score the phases separately and take the
    # weaker one, so a candidate cannot pass on the strength of one phase alone.
    def _phase_cv(sites):
        fr = _fragment_lengths(n, sorted(set(sites)))
        if len(fr) < 2:
            return 1.0
        m = sum(fr) / len(fr)
        if m <= 0:
            return 1.0
        sd = (sum((g - m) ** 2 for g in fr) / len(fr)) ** 0.5
        return 1.0 / (1.0 + sd / m)
    gastric_s    = _phase_cv(pepsin)
    chymo        = _cleavage_sites(seq, _CHYMOTRYPSIN_P1, block_before_p=True)
    pancreatic_s = _phase_cv(list(trypsin) + list(chymo))
    phase_s = min(gastric_s, pancreatic_s)

    # Context component: a trypsin site is used poorly unless P2, P1' and P2'
    # are free of charged residues and of other cleavage residues. At this composition the
    # forbidden set is ~44 % of the profile, so only ~1 site in 5 qualifies by chance and
    # no campaign to date has moved the number. This term rewards the share that do.
    if ctx_share > 0.0:
        tot_t = clean_t = 0
        for i in range(n - 1):
            if seq[i] not in _TRYPSIN_P1:
                continue
            if seq[i + 1] == "P":
                continue
            tot_t += 1
            ok = True
            for off in (-1, 1, 2):
                j = i + off
                if 0 <= j < n and seq[j] in _CONTEXT_FORBID:
                    ok = False
                    break
            if ok:
                clean_t += 1
        context_s = (clean_t / tot_t) if tot_t else 0.0
    else:
        context_s = 0.0

    base_share = max(0.0, 1.0 - win_share - phase_share - ctx_share)
    return (base_share * base + win_share * window_s
            + phase_share * phase_s + ctx_share * context_s)


def final_reward(
    seq,
    beta=20.0,
    epsilon=1e-12,
    clip=None,
    length_weight=None,
    digestibility_weight=None,
    alpha=60.0,
    w_rms=1.0,
    w_softmax=0.9,
    zero_alpha=3.0,
    rel_boost=0.0,
    rel_floor=0.005,
    composition_mode=None,
    **kwargs,
):
    seq = strip_known_tags(seq)

    comp = composition_score(
        seq,
        beta=beta,
        epsilon=epsilon,
        clip=clip,
        alpha=alpha,
        w_rms=w_rms,
        w_softmax=w_softmax,
        zero_alpha=zero_alpha,
        rel_boost=rel_boost,
        rel_floor=rel_floor,
        composition_mode=composition_mode,
    )
    sol = solubility_score(seq)
    length = length_score(seq)

    comp_w = REWARD_CONFIG["composition_weight"]
    sol_w  = REWARD_CONFIG["solubility_weight"]
    len_w  = REWARD_CONFIG["length_weight"] if length_weight is None else float(length_weight)
    dig_w  = REWARD_CONFIG.get("digestibility_weight", 0.0) if digestibility_weight is None else float(digestibility_weight)

    total = comp_w + sol_w + len_w + dig_w
    comp_w /= total
    sol_w  /= total
    len_w  /= total
    dig_w  /= total

    dig = digestibility_score(seq) if dig_w > 0 else 0.0

    # Optional composition gate. With a weighted sum, any reward spent on
    # digestibility is taken from composition, so pushing digestibility always
    # costs composition. Gating makes the trade conditional instead: below the
    # threshold the digestibility term is suppressed, so the only way to gain
    # reward is to raise composition; once composition clears the threshold the
    # digestibility term switches on and differentiates among already-good
    # sequences. Soft (logistic) rather than a hard step so the gradient is
    # usable near the boundary.
    # Disabled by default (0.0) — set REWARD_CONFIG["digestibility_comp_gate"].
    gate_thr = REWARD_CONFIG.get("digestibility_comp_gate", 0.0) or 0.0
    if dig_w > 0 and gate_thr > 0.0:
        sharp = REWARD_CONFIG.get("digestibility_comp_gate_sharpness", 40.0) or 40.0
        x = max(-60.0, min(60.0, float(sharp) * (comp - float(gate_thr))))
        dig *= 1.0 / (1.0 + math.exp(-x))

    return float(comp_w * comp + sol_w * sol + len_w * length + dig_w * dig)
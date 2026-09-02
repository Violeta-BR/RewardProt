"""Stage 3 of the selection pipeline: the sequence-liability gate.

Selection (Section 2.6) ranks and diversifies on composition, cleavage geometry and
shortness. The characterisation panel (Section 2.7) runs afterwards, on the selected pool,
so it cannot rank candidates. This script is the third stage: it takes the panel output and
applies explicit accept/reject bounds, so that a pool is not delivered until it has cleared
them.

WHAT MAY GATE AND WHAT MAY NOT
  Closed-form sequence measures gate. GRAVY, the longest hydrophobic run, net charge at
  pH 2.5 and consecutive-proline runs are arithmetic on the amino-acid sequence with no
  training set, so the out-of-distribution objection that rules out the learned predictors
  does not apply to them.

  Learned predictors do NOT gate individually. NetSolP, protein-sol, ESM-2, ESMFold and
  IUPred3 were trained on natural proteins and report low confidence on these sequences
  (NetSolP usability averages 0.25). ESMFold pLDDT and IUPred3 disorder would additionally
  point the wrong way, since low foldability and high disorder are the designed outcome.
  The one learned criterion admitted is AGREEMENT between the two independent solubility
  predictors, which is stronger than either alone.

Exit status is non-zero if any sequence fails, so the gate can sit in a pipeline.
"""
import argparse, csv, re, sys

KD = {  # Kyte-Doolittle
 'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,
 'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
HYDROPHOBIC = set("VILFWMY")   # matches analyze_sequences.py; do not widen

# Every bound is referenced to the 36-protein feed set (pools/feed_proteins_v2.fasta),
# so it reads as "no worse than real dietary protein" rather than as a chosen number.
BOUNDS = {
    # no protein in the feed set carries a proline run longer than 2
    "max_consecutive_proline": (None, 2),
    # feed set runs 2-9, median 4, Q3 6; <=6 admits 34 of 36
    "max_hydrophobic_run":     (None, 6),
    # hydrophilic; 33 of 36 feed proteins are negative
    "gravy_score":             (None, 0.0),
    # positive at gastric pH; all 36 feed proteins are positive, so this is a floor
    # rather than a discriminating filter
    "net_charge_at_ph2_5":     (0.0, None),
}

def read_fasta(p):
    out, name, buf = {}, None, []
    for line in open(p):
        line = line.rstrip()
        if line.startswith(">"):
            if name: out[name] = "".join(buf)
            name, buf = line[1:], []
        elif line:
            buf.append(line)
    if name: out[name] = "".join(buf)
    return out

def longest_run(seq, alphabet):
    best = cur = 0
    for ch in seq:
        cur = cur + 1 if ch in alphabet else 0
        best = max(best, cur)
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--trust", required=True)
    ap.add_argument("--proteinsol")
    ap.add_argument("--out", required=True)
    ap.add_argument("--netsolp-min", type=float, default=0.5)
    a = ap.parse_args()

    seqs = read_fasta(a.pool)
    trust = {r["sequence_id"]: r for r in csv.DictReader(open(a.trust))}
    psol = {}
    if a.proteinsol:
        for r in csv.DictReader(open(a.proteinsol)):
            psol[r["sequence_id"].split("|")[0]] = r

    rows, failures = [], 0
    for name, seq in seqs.items():
        sid = name.split("|")[0]
        t = trust.get(sid) or trust.get(name) or {}
        obs = {
            "max_consecutive_proline": longest_run(seq, {"P"}),
            "max_hydrophobic_run":     longest_run(seq, HYDROPHOBIC),
            "gravy_score":             sum(KD.get(c, 0) for c in seq) / len(seq),
            "net_charge_at_ph2_5":     sum(seq.count(c) for c in "KRH"),
        }
        rec = {"sequence_id": sid}
        ok = True
        for k, (lo, hi) in BOUNDS.items():
            v = obs[k]; good = (lo is None or v > lo) and (hi is None or v <= hi)
            rec[k] = round(v, 3); rec[k + "_ok"] = int(good); ok &= good
        # solubility admitted only on agreement between two independent predictors
        ns = float(t["netsolp_solubility"]) if t.get("netsolp_solubility") else None
        ps = psol.get(sid)
        ps_v = float(ps["scaled_sol"]) if ps else None
        ps_t = float(ps["population_sol"]) if ps else None
        sol_ok = (ns is not None and ns >= a.netsolp_min) and (ps_v is not None and ps_v >= ps_t)
        rec.update(netsolp=ns, proteinsol=ps_v, proteinsol_threshold=ps_t,
                   solubility_agreement_ok=int(sol_ok))
        ok &= sol_ok
        rec["PASS"] = int(ok)
        failures += (not ok)
        rows.append(rec)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print(f"sequence-liability gate: {len(rows) - failures}/{len(rows)} pass")
    for k in list(BOUNDS) + ["solubility_agreement"]:
        col = k + "_ok"
        n = sum(r[col] for r in rows)
        print(f"    {k:<26} {n}/{len(rows)}")
    print(f"  written to {a.out}")
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())

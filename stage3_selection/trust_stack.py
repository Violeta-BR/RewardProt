#!/usr/bin/env python
"""Per-sequence 'trust' table for a pool: join independent evidence layers.

  naturalness  esm2_pseudo_ppl        (from the analysis CSV)
  fold         esmfold_mean_plddt     (from the analysis CSV)
  disorder     iupred3 mean + frac    (run here, per sequence)
  solubility   NetSolP solubility+usability  (from --netsolp-csv)
  hazards      gravy, max_hydrophobic_run, net_charge (from analysis CSV)

No single metric is trusted. These sequences are composition-constrained, hence
out-of-distribution for every predictor, so treat all values as RELATIVE rankings
within the pool, never absolute verdicts. A composite counts independent checks.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile


def read_fasta(path):
    ids, seqs, cur = [], [], None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(">"):
            ids.append(line[1:])
            seqs.append([])
            cur = seqs[-1]
        elif cur is not None:
            cur.append(line.strip())
    return ids, ["".join(s) for s in seqs]


def iupred_mean(seq, iupred_py):
    with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as fh:
        fh.write(">q\n" + seq + "\n")
        tmp = fh.name
    try:
        out = subprocess.run([sys.executable, iupred_py, tmp, "long"],
                             capture_output=True, text=True, timeout=300)
        vals = []
        for ln in out.stdout.splitlines():
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.split("\t")
            if len(p) >= 3:
                try:
                    vals.append(float(p[2]))
                except ValueError:
                    pass
        if not vals:
            return None, None
        return sum(vals) / len(vals), sum(1 for v in vals if v > 0.5) / len(vals)
    except Exception:
        return None, None
    finally:
        os.unlink(tmp)


def load_netsolp(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as fh:
        for row in csv.DictReader(fh):
            sid = row.get("sid") or row.get("id") or ""
            sol = row.get("predicted_solubility")
            use = row.get("predicted_usability")
            out[sid.split("|")[0]] = (
                float(sol) if sol not in (None, "") else None,
                float(use) if use not in (None, "") else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-fasta", required=True)
    ap.add_argument("--analysis-csv", required=True)
    ap.add_argument("--netsolp-csv", default=None)
    ap.add_argument("--iupred-py", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ids, seqs = read_fasta(args.pool_fasta)
    print(f"pool: {len(seqs)} sequences")
    # Key analysis metrics by SEQUENCE string — sequence_id numbering differs
    # between the FASTA and the analysis CSV, so ids do not match.
    analysis = {}
    with open(args.analysis_csv) as fh:
        for row in csv.DictReader(fh):
            s = (row.get("sequence") or "").strip().upper()
            if s:
                analysis[s] = row
    print(f"analysis rows keyed by sequence: {len(analysis)}")
    netsolp = load_netsolp(args.netsolp_csv)
    print(f"NetSolP rows: {len(netsolp)}")

    rows = []
    matched = 0
    for i, (hdr, seq) in enumerate(zip(ids, seqs)):
        sid = hdr.split("|")[0]
        a = analysis.get(seq.strip().upper(), {})
        if a:
            matched += 1
        mdis, fdis = iupred_mean(seq, args.iupred_py)
        sol, use = netsolp.get(sid, (None, None))

        def fnum(k):
            try:
                return float(a.get(k, ""))
            except (TypeError, ValueError):
                return None
        rows.append({
            "sequence_id": sid, "length": len(seq),
            "composition_score": fnum("composition_score"),
            "cv_inter_site_spacing_combined": fnum("cv_inter_site_spacing_combined"),
            "esm2_pseudo_ppl": fnum("esm2_pseudo_ppl"),
            "esmfold_mean_plddt": fnum("esmfold_mean_plddt"),
            "iupred_mean_disorder": mdis, "iupred_frac_disordered": fdis,
            "netsolp_solubility": sol, "netsolp_usability": use,
            "gravy_score": fnum("gravy_score"),
            "max_hydrophobic_run": fnum("max_hydrophobic_run"),
            "net_charge_at_ph2_5": fnum("net_charge_at_ph2_5"),
        })
        if (i + 1) % 50 == 0:
            print(f"  ...{i+1}/{len(seqs)} disorder-scored", flush=True)

    ppls = [r["esm2_pseudo_ppl"] for r in rows if r["esm2_pseudo_ppl"] is not None]
    ppl_hi = sorted(ppls)[int(0.9 * (len(ppls) - 1))] if ppls else None
    for r in rows:
        checks = {
            "naturalness": (r["esm2_pseudo_ppl"] is not None and ppl_hi is not None
                            and r["esm2_pseudo_ppl"] <= ppl_hi),
            "soluble": (r["netsolp_solubility"] is not None and r["netsolp_solubility"] >= 0.5),
            "no_hydrophobic_flag": (r["max_hydrophobic_run"] is not None
                                    and r["max_hydrophobic_run"] <= 6),
        }
        r["checks_passed"] = sum(1 for v in checks.values() if v)
        r["n_checks"] = len(checks)
        for k, v in checks.items():
            r[f"pass_{k}"] = int(v)

    print(f"analysis matched by sequence: {matched}/{len(seqs)}")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def stat(key):
        v = [r[key] for r in rows if r[key] is not None]
        return (sum(v) / len(v), min(v), max(v)) if v else (None, None, None)

    print(f"\nwrote {args.out}  ({len(rows)} sequences)\n")
    for key, label in [("iupred_mean_disorder", "iupred disorder (high=disordered)"),
                       ("esmfold_mean_plddt", "ESMFold pLDDT (high=folded)"),
                       ("netsolp_solubility", "NetSolP solubility"),
                       ("netsolp_usability", "NetSolP usability"),
                       ("esm2_pseudo_ppl", "ESM-2 pseudo-perplexity (low=natural)")]:
        m, lo, hi = stat(key)
        if m is not None:
            print(f"  {label:40s} mean {m:7.3f}  [{lo:.3f}, {hi:.3f}]")
    from collections import Counter
    c = Counter(r["checks_passed"] for r in rows)
    print(f"\n  sequences by # independent checks passed (of {rows[0]['n_checks']}):")
    for k in sorted(c):
        print(f"    {k}: {c[k]}")


if __name__ == "__main__":
    main()

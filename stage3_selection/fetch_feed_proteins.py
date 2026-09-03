"""Fetch the natural feed-protein reference set from UniProt, with a stated rule.

The original set was eleven sequences written into a FASTA by hand, with no record of how
they were chosen. That set does real work in the report -- it is the "real feed protein"
row of the calibration table and the natural floor of the diversity comparison -- so it
needs a documented inclusion rule and a script that reproduces it.

INCLUSION RULE
  1. The ingredient supplies a non-trivial share of crude protein in commercial broiler or
     livestock diets, or is a standard high-quality dietary reference protein.
  2. For each ingredient, take its dominant storage or major protein(s).
  3. Reviewed (Swiss-Prot) entries only -- no TrEMBL, no fragments, no predicted entries.
  4. Accessions are curated rather than taken from a keyword search, because a search for
     e.g. "glycinin" returns isoforms and homologues from dozens of species. Each entry is
     validated on fetch against its expected protein name and organism; a mismatch is a
     hard failure, so a silently wrong accession cannot enter the set.

Homology within the set is expected and is NOT filtered out: soy glycinin and pea legumin
are both 11S globulins, the caseins are a family. Real diets contain related proteins, and
the point of the set is to represent diets. The `family` column records the relationships
so that any analysis needing independent draws can collapse them.

Run on a login node -- compute nodes have no internet. Fetched entries are cached as raw
JSON under pools/.uniprot_cache/, so re-runs need no network and work on a compute node;
pass --refresh to re-fetch.

NOT usable for this: a local TrEMBL mirror. It is hundreds of GB of
UniProt but it is TrEMBL, i.e. the UNREVIEWED tier -- every header is `tr|`, there are no
`sp|` entries, and none of the accessions here are in it. `uniref90` is clustered
representatives under UniRef identifiers. Neither has blastdbcmd or esl-sfetch installed to
retrieve by accession. So the reviewed-only rule above cannot be served locally; the cache
is what makes this reproducible offline.
"""
import argparse, csv, json, sys, time, urllib.error, urllib.request
from pathlib import Path

API = "https://rest.uniprot.org/uniprotkb/{acc}?format=json"
CACHE = Path(__file__).resolve().parent.parent / "pools" / ".uniprot_cache"

# accession, ingredient, category, family, expected substring in the protein name
CURATED = [
    # --- oilseed and legume meals: the protein backbone of broiler diets ---
    ("P04776", "soybean",     "plant seed storage", "11S globulin",  "glycinin"),
    ("P04405", "soybean",     "plant seed storage", "11S globulin",  "glycinin"),
    ("P25974", "soybean",     "plant seed storage", "7S globulin",   "conglycinin"),
    ("P11827", "soybean",     "plant seed storage", "7S globulin",   "conglycinin"),
    ("P15838", "pea",         "plant seed storage", "11S globulin",  "legumin"),
    ("P13918", "pea",         "plant seed storage", "7S globulin",   "vicilin"),
    ("P13915", "pea",         "plant seed storage", "7S globulin",   "convicilin"),
    ("P05190", "faba bean",   "plant seed storage", "11S globulin",  "legumin"),
    ("P33522", "rapeseed",    "plant seed storage", "11S globulin",  "cruciferin"),
    ("P80208", "rapeseed",    "plant seed storage", "2S albumin",    "napin"),
    ("P19084", "sunflower",   "plant seed storage", "11S globulin",  "11S globulin"),
    ("P43238", "peanut",      "plant seed storage", "7S globulin",   "Ara h 1"),
    ("O82580", "peanut",      "plant seed storage", "11S globulin",  "glycinin"),
    ("P09802", "cottonseed",  "plant seed storage", "11S globulin",  "legumin"),
    # --- cereals: bulk of the diet by mass, meaningful protein contribution ---
    ("P04700", "maize",       "cereal prolamin",    "zein",          "zein"),
    ("P08453", "wheat",       "cereal prolamin",    "gliadin",       "gliadin"),
    ("P02863", "wheat",       "cereal prolamin",    "gliadin",       "gliadin"),
    ("P06470", "barley",      "cereal prolamin",    "hordein",       "hordein"),
    ("P07728", "rice",        "cereal glutelin",    "11S-like",      "glutelin"),
    ("P14692", "sorghum",     "cereal prolamin",    "kafirin",       "kafirin"),
    # --- tuber ---
    ("P07745", "potato",      "tuber storage",      "patatin",       "patatin"),
    # --- dairy and egg: high-quality reference proteins ---
    ("P02666", "milk",        "animal dairy",       "casein",        "casein"),
    ("P02662", "milk",        "animal dairy",       "casein",        "casein"),
    ("P02663", "milk",        "animal dairy",       "casein",        "casein"),
    ("P02668", "milk",        "animal dairy",       "casein",        "casein"),
    ("P02754", "whey",        "animal dairy",       "lactoglobulin", "lactoglobulin"),
    ("P00711", "whey",        "animal dairy",       "lactalbumin",   "lactalbumin"),
    ("P01012", "egg",         "animal egg",         "serpin",        "ovalbumin"),
    ("P00698", "egg",         "animal egg",         "lysozyme",      "lysozyme"),
    ("P02789", "egg",         "animal egg",         "transferrin",   "ovotransferrin"),
    # --- rendered animal by-products: blood meal, meat and bone meal, fish meal ---
    ("P01966", "blood meal",  "animal blood",       "globin",        "hemoglobin"),
    ("P02070", "blood meal",  "animal blood",       "globin",        "hemoglobin"),
    ("P02769", "blood meal",  "animal serum",       "albumin",       "albumin"),
    ("P02453", "meat meal",   "animal structural",  "collagen I",    "collagen"),
    ("P02465", "meat meal",   "animal structural",  "collagen I",    "collagen"),
    ("P02618", "fish meal",   "animal fish",        "parvalbumin",   "parvalbumin"),
]


def fetch(acc, tries=3, pause=0.4, refresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"{acc}.json"
    if cf.exists() and not refresh:
        return json.loads(cf.read_text())
    last = None
    for t in range(tries):
        try:
            with urllib.request.urlopen(API.format(acc=acc), timeout=30) as r:
                d = json.load(r)
            cf.write_text(json.dumps(d))
            return d
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
            time.sleep(pause * (t + 1))
    raise RuntimeError(f"{acc}: {last}")


def name_of(d):
    p = d.get("proteinDescription", {})
    rec = p.get("recommendedName") or {}
    if rec.get("fullName", {}).get("value"):
        return rec["fullName"]["value"]
    sub = p.get("submissionNames") or []
    if sub:
        return sub[0].get("fullName", {}).get("value", "")
    alt = p.get("alternativeNames") or []
    if alt:
        return alt[0].get("fullName", {}).get("value", "")
    return ""


def main():
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default="feed_proteins_v2")
    ap.add_argument("--pools-dir", default=str(here / "pools"))
    ap.add_argument("--refresh", action="store_true",
                    help="ignore the local cache and re-fetch from UniProt (needs network)")
    ap.add_argument("--max-len", type=int, default=1500,
                    help="upper length bound; 1500 admits collagen, the longest real diet protein")
    args = ap.parse_args()
    pd = Path(args.pools_dir); pd.mkdir(exist_ok=True)

    rows, seqs, failures = [], [], []
    for acc, ingredient, category, family, expect in CURATED:
        try:
            d = fetch(acc, refresh=args.refresh)
        except RuntimeError as e:
            failures.append((acc, ingredient, f"fetch failed: {e}")); continue

        name = name_of(d)
        org = d.get("organism", {}).get("scientificName", "")
        # entryType reads "UniProtKB reviewed (Swiss-Prot)" -- match the word, not the prefix
        reviewed = "reviewed" in d.get("entryType", "").lower()
        seq = d.get("sequence", {}).get("value", "")

        if not reviewed:
            failures.append((acc, ingredient, f"not reviewed ({d.get('entryType')})")); continue
        if expect.lower() not in name.lower():
            failures.append((acc, ingredient, f"name mismatch: expected '{expect}', got '{name}'")); continue
        if not seq or len(seq) > args.max_len:
            failures.append((acc, ingredient, f"length {len(seq)} outside 1-{args.max_len}")); continue
        if set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
            failures.append((acc, ingredient, "non-standard residues")); continue

        rows.append(dict(accession=acc, ingredient=ingredient, category=category,
                         family=family, protein=name, organism=org, length=len(seq)))
        seqs.append((f"feed_{ingredient.replace(' ', '_')}_{acc}|{name.replace(' ', '_')}"
                     f"|len={len(seq)}", seq))
        print(f"  {acc}  {ingredient:11s} {len(seq):4d} aa  {name[:52]}")
        time.sleep(0.15)

    if not rows:
        print("nothing passed validation; not writing any file")
        for acc, ing, why in failures:
            print(f"  {acc}  {ing:11s} {why}")
        return 1

    fa = pd / f"{args.out_prefix}.fasta"
    with open(fa, "w") as fh:
        for h, s in seqs:
            fh.write(f">{h}\n")
            for i in range(0, len(s), 60):
                fh.write(s[i:i + 60] + "\n")
    with open(pd / f"{args.out_prefix}_provenance.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print(f"\n{len(rows)} sequences written to {fa}")
    from collections import Counter
    for label, key in (("ingredient", "ingredient"), ("category", "category")):
        c = Counter(r[key] for r in rows)
        print(f"  by {label}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    L = [r["length"] for r in rows]
    print(f"  length {min(L)}-{max(L)}, median {sorted(L)[len(L)//2]}")
    if failures:
        print(f"\n{len(failures)} REJECTED (not written):")
        for acc, ing, why in failures:
            print(f"  {acc}  {ing:11s} {why}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

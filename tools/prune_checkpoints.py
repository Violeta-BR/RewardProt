#!/usr/bin/env python3
"""Prune per-iteration checkpoints, keeping the ones worth keeping.

For each run under <root>/<campaign>/<run>/checkpoints/ this keeps:
  - the LAST iteration, always;
  - the BEST iteration by mean reward, chosen only from iterations whose generation
    was canonically healthy.

WHY THE CANONICAL GUARD EXISTS
  `detailed_metrics_iteration_*.json` stores only sequences that PASSED the non-canonical
  filter, so a policy emitting 99.9 % X/U/Z/B still records an excellent mean reward on the
  surviving 0.1 %. Choosing "best" from that file alone can preserve a checkpoint that
  cannot be warm-started from. The rate is therefore measured from
  `fasta/seq_gen__iteration*.fasta`, which is PRE-filter, and a minimum sample is required
  because a collapsed run can score 100 % on the two sequences it still emits.

  If no iteration in a run clears the guard, the run is SKIPPED ENTIRELY and nothing is
  deleted. When it cannot tell, it does not guess.

DRY RUN IS THE DEFAULT. Pass --apply to actually delete.
"""
import argparse, glob, json, os, re, shutil, statistics
from pathlib import Path

CANON = set("ACDEFGHIKLMNPQRSTVWY")

def canonical_rate(run_dir: Path, it: int):
    """(rate, n) from the pre-filter generation FASTA for one iteration, or (None, 0)."""
    hits = list(run_dir.glob(f"fasta/seq_gen__iteration{it}.fasta")) or \
           list(run_dir.glob(f"fasta/seq_gen__iteration_{it}.fasta"))
    if not hits:
        return None, 0
    total = good = 0
    for p in hits:
        seq = []
        for line in p.read_text(errors="ignore").splitlines():
            if line.startswith(">"):
                if seq:
                    total += 1; good += set("".join(seq)) <= CANON
                seq = []
            elif line.strip():
                seq.append(line.strip())
        if seq:
            total += 1; good += set("".join(seq)) <= CANON
    return (good / total if total else None), total

def mean_reward(metrics_dir: Path, it: int):
    f = metrics_dir / f"detailed_metrics_iteration_{it}.json"
    if not f.is_file():
        return None
    try:
        data = json.loads(f.read_text())
        vals = [x["reward"] for x in data if isinstance(x, dict) and "reward" in x]
        return statistics.mean(vals) if vals else None
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="an experiments/ directory")
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry run)")
    ap.add_argument("--min-canonical", type=float, default=0.70)
    ap.add_argument("--min-seqs", type=int, default=100)
    a = ap.parse_args()

    root = Path(a.root)
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")
    mode = "APPLY — deleting" if a.apply else "DRY RUN — nothing will be deleted"
    print(f"{mode}\nroot: {root}\nguard: canonical >= {a.min_canonical:.0%} on >= {a.min_seqs} pre-filter sequences\n")

    n_del = n_keep = n_skip = 0
    bytes_del = 0
    for camp in sorted(p for p in root.iterdir() if p.is_dir()):
        for run in sorted(p for p in camp.iterdir() if p.is_dir()):
            ck = run / "checkpoints"
            if not ck.is_dir():
                continue
            ckpts = {}
            for c in ck.iterdir():
                m = re.fullmatch(r"output_iteration(\d+)", c.name)
                if c.is_dir() and m:
                    ckpts[int(m.group(1))] = c
            if len(ckpts) <= 1:
                continue

            last = max(ckpts)
            healthy = []
            for it in ckpts:
                rate, n = canonical_rate(run, it)
                if rate is not None and n >= a.min_seqs and rate >= a.min_canonical:
                    healthy.append(it)

            if not healthy:
                n_skip += 1
                print(f"  SKIP  {camp.name}/{run.name}: no iteration clears the canonical "
                      f"guard; keeping all {len(ckpts)} checkpoints")
                continue

            scored = [(mean_reward(run / "metrics", it), it) for it in healthy]
            scored = [(r, it) for r, it in scored if r is not None]
            best = max(scored)[1] if scored else max(healthy)
            keep = {best, last}

            for it, c in sorted(ckpts.items()):
                if it in keep:
                    n_keep += 1
                else:
                    sz = sum(f.stat().st_size for f in c.rglob("*") if f.is_file())
                    bytes_del += sz
                    n_del += 1
                    if a.apply:
                        shutil.rmtree(c)
            print(f"  {camp.name}/{run.name}: keep iter {best} (best, healthy) + {last} (last), "
                  f"{'deleted' if a.apply else 'would delete'} {len(ckpts)-len(keep)}")

    print(f"\n{'deleted' if a.apply else 'would delete'} {n_del} checkpoints "
          f"({bytes_del/2**30:.1f} GiB); kept {n_keep}; skipped {n_skip} runs on the guard")
    if not a.apply and n_del:
        print("re-run with --apply to delete")

if __name__ == "__main__":
    main()

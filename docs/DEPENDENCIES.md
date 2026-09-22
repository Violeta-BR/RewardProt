# External tools

The pipeline calls four third-party tools. **None is bundled here**, and none should
be: they carry their own licences, several require registration, and two ship model
weights far larger than this repository. Every one is optional — the stage that uses
it degrades or is skipped rather than failing the run.

Each is located at runtime, never by a compiled-in path.

| tool | used by | how this repo finds it | if absent |
|---|---|---|---|
| **MMseqs2** | redundancy filtering during RL; clustering in selection | `shutil.which("mmseqs")` on `PATH` | falls back to the `simple` identity backend, which is slower and less accurate |
| **IUPred3** | disorder in the characterisation panel | `IUPRED3_DIR` env var (`analysis/iupred3.py` wrapper), or `--iupred-py` | disorder columns are omitted |
| **NetSolP-1.0** | solubility / usability prediction | `stage3_selection/trust_stack.py --netsolp-csv` (a CSV you produced by running NetSolP yourself), or `analysis/compare_protein_sol.py --netsolp_repo_dir` (runs it directly) | solubility prediction skipped |
| **protein-sol** | second, independent solubility estimate | `analysis/compare_protein_sol.py --tool_dir` | the two-predictor agreement check is unavailable |

## Getting them

**MMseqs2** — open source (GPLv3), packaged:

```bash
conda install -c bioconda mmseqs2
```

**IUPred3** — free for academic use, but **redistribution is not permitted**;
download it yourself from <https://iupred3.elte.hu/download_new>. Then:

```bash
export IUPRED3_DIR=/path/to/iupred3
```

`analysis/iupred3.py` is a small wrapper of ours that runs IUPred3's own CLI under
the active interpreter. It contains none of IUPred3's code and exits with an
explanatory message if `IUPRED3_DIR` is unset.

**NetSolP-1.0** — from DTU, <https://services.healthtech.dtu.dk/services/NetSolP-1.0/>.
Check its licence for your use; the model weights are a separate download from the
code. `trust_stack.py` expects you to have already run it and points `--netsolp-csv`
at the output; `compare_protein_sol.py` can instead run it itself via
`--netsolp_repo_dir` (pointing at the unpacked NetSolP-1.0 repo) or a custom
`--netsolp_command` shell template.

**protein-sol** — from the University of Manchester,
<https://protein-sol.manchester.ac.uk/>. Distributed as an archive you unpack and
point `analysis/compare_protein_sol.py --tool_dir` at.

## Python packages

`requirements.txt` covers the core. Two extras are pulled in only by the
characterisation stage:

```bash
pip install fair-esm      # ESM-2 embeddings and ESMFold pLDDT
pip install biopython     # FASTA handling in some analysis scripts
```

ESM weights download on first use, so that stage needs network access once. Compute
nodes on an offline cluster will not be able to fetch them mid-run — pre-populate the
cache from a login node.

## A note on what these predictors are for

They characterise a finished pool; they do not select it. All five learned
predictors were trained on natural proteins and report low confidence on designed
sequences, and two of them (ESMFold pLDDT, IUPred3 disorder) would point the wrong
way if used as filters, since low foldability and high disorder can be intended
outcomes. `stage3_selection/sequence_liability_gate.py` therefore gates only on
closed-form sequence arithmetic — GRAVY, hydrophobic-run length, net charge,
consecutive prolines — and admits exactly one learned criterion: agreement between
the two independent solubility predictors, which is stronger than either alone.

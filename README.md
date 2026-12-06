# RewardProt

Steering a protein language model toward an explicit sequence specification with
reward-weighted reinforcement learning.

Given a target amino-acid composition and a cleavage-geometry objective, RewardProt
post-trains a pretrained protein language model so that **individual generated sequences**
meet the specification, rather than only matching it on average.

## Method

Two stages.

**Stage 1 — domain-adaptive fine-tuning.** Continue training the base model on natural
proteins whose composition already lies close to the target. This moves the *population*
mean onto the target but cannot enforce anything per sequence.

**Stage 2 — reward-weighted reinforcement learning.** Freeze the Stage-1 model as a
reference policy and improve a trainable copy against a scalar reward. Each round scores a
batch of generated sequences, converts scores into weights so better sequences count for
more, and updates the policy toward them. A second term applies uniform downward pressure on
the batch, which prevents the model from satisfying the first by repeating one good sequence.

The objective minimised each round is

```
L(θ) = -Σ_i w_i · η · ( log π_θ(s_i) − log π_ref(s_i) ) + λ_KL · ( log π_θ − log π_ref )
```

This is **reward-weighted regression** (Peters & Schaal, 2007) / **advantage-weighted
regression** (Peng et al., 2019), not direct preference optimisation. The repository was
previously named for DPO; that name asserted an algorithm the code never implemented.

The reward combines up to three terms with normalised weights,

```
r(s) = w_c · Comp(s) + w_l · Len(s) + w_d · Dig(s)
```

- **`Comp`** — closeness to the target composition, `exp(−β · E)` over a blended
  root-mean-square and smooth-maximum error. Supports asymmetric penalties (a shortfall
  weighted more heavily than an excess) and one-way substitution between precursor–product
  residue pairs.
- **`Len`** — a trapezoidal length preference, not a hard constraint.
- **`Dig`** — cleavage geometry: `share · 1/(1+cv) + (1−share) · 1/(1+max_gap/20)`, where
  `cv` is the coefficient of variation of fragment lengths and `max_gap` the longest stretch
  with no cleavage site.

## Layout

```
stage1_finetune/   domain-adaptive fine-tuning (ProtGPT2, ProGen2, ProtGPT3)
stage2_rl/         reward-weighted RL: training loop, reward, generation, metrics
stage3_selection/  pool selection, characterisation panel, liability gate
analysis/          disorder, solubility and biological evaluation of a finished pool
tools/             operational utilities (checkpoint pruning)
examples/          an example target profile
```

## Running it

```bash
pip install -r requirements.txt
```

Four external tools (MMseqs2, IUPred3, NetSolP-1.0, protein-sol) are used by the
characterisation stage. None is bundled, all are optional, and each is located at
runtime — see [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

**Stage 1 — fine-tune.** Needs a training FASTA of natural proteins already close to
the target composition.

```bash
FASTA=your_training_set.fasta OUTDIR=./stage1_out bash stage1_finetune/run_finetune.sh
```

**Stage 2 — reward-weighted RL.** Point it at the Stage-1 checkpoint, which becomes the
frozen reference policy, and at your target.

```bash
MODEL_DIR=./stage1_out/checkpoints/final \
TARGET_FREQ=examples/target_frequencies.example.json \
NUM_GPUS=1 bash stage2_rl/run_rl.sh
```

Every stage skips itself when its output already exists, so re-running with the same
`RUN_ID` resumes an interrupted run rather than starting over.

**Stage 3 — select and gate.** Rank and diversify the accumulated candidates into a pool,
then apply accept/reject bounds. The gate exits non-zero if any sequence fails, so it can
sit in a pipeline.

```bash
# rank and diversify the accumulated candidates into a pool
python stage3_selection/select_pool.py --n-target 50 --out-dir ./pools

# characterise the pool (disorder, solubility, naturalness), then gate on it
python stage3_selection/trust_stack.py  --pool ./pools/best_pool.fasta --out-dir ./pools/trust
python stage3_selection/sequence_liability_gate.py \
    --pool ./pools/best_pool.fasta --trust ./pools/trust --out ./pools/liability.csv
```

`fetch_feed_proteins.py` rebuilds the reference set the gate's bounds are calibrated
against. `tools/prune_checkpoints.py` reclaims disk from finished runs; it is dry-run
by default and refuses to touch a run whose canonical-residue rate looks wrong.

### Two Stage-2 drivers

`stage2_rl/run_rl.sh` is the readable core of the loop, about 220 lines. Start here.

`examples/production_driver.sh` is what a real campaign looked like — the same four
calls with a SLURM array sweep over reward arms and seeds, ramped reward weights,
scheduled decoding temperature, a tightening identity filter, periodic diversity
pulses, a collapse guard and per-stage timing. Roughly 700 lines, most of it
scheduling.

```bash
MODEL_DIR=./stage1_out/checkpoints/final \
TARGET_FREQ=your_target.json \
sbatch examples/production_driver.sh          # or run it directly for arm 0, seed 0
```

Its header records three things worth knowing before you tune anything: the
anti-collapse settings are mandatory rather than optional, the digestibility reward
has to be split deliberately between evenness and longest-gap, and the length band
is the cheapest real diversity lever.

The composition target is a JSON file of the twenty canonical residue frequencies summing
to 1.0; see `examples/target_frequencies.example.json`.

## A practical warning

Reward-weighted training on a protein LM can drift into emitting non-canonical residues
(X, U, Z, B). It does not look like mode collapse — generation stays diverse, but the
downstream filter rejects nearly everything, and per-iteration metrics computed on the
surviving fraction still look healthy. **Measure the canonical rate on pre-filter generation
output, not on stored metrics**, and require a meaningful sample before trusting the number.

## Citation

If you use this, please cite the paper:

- Basten-Romero, V., Muñoz-Tafalla, R., Díaz-Rovira, A. M., Miquel-Oliver, B.,
  Filella-Merce, I. & Guallar, V. (2026). Two-Stage Fine-Tuning for Protein Sequence
  Generation with Targeted Amino-Acid Composition. *Workshop on Generative and Agentic
  AI for Biology (GenBio), ICML 2026*. arXiv:2606.27939.

and, for the underlying methods:

- Peters, J. & Schaal, S. (2007). Reinforcement learning by reward-weighted regression for
  operational space control. *ICML*, 745–750.
- Peng, X. B., Kumar, A., Zhang, G. & Levine, S. (2019). Advantage-weighted regression.
  arXiv:1910.00177.
- Ferruz, N., Schmidt, S. & Höcker, B. (2022). ProtGPT2 is a deep unsupervised language
  model for protein design. *Nature Communications*, 13, 4348.

## Note on data

This repository contains **code only**. Amino-acid composition targets and generated
sequence sets are not included: in the project this was built for they are partner data
under a consortium agreement. `.gitignore` blocks `target_frequencies*.json` for that reason.
Supply your own target.

## Acknowledgement

Developed at the Barcelona Supercomputing Center (Electronic and Atomic Protein Modelling
group) within the SYNFEED project, Horizon EIC Pathfinder Open, grant agreement 101186580.

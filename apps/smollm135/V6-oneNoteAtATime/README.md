# V6: one note at a time (SmolLM2-135M)

V6 is an isolated experiment under `output_oneNoteAtATime_v1`. It uses the same
pinned SmolLM2-135M base, LoRA architecture, native Tweeter sources, split
metadata, loop rotations, trainable remapped embeddings, and fixed percussion
preset as V5. It trains its own tokenizer and starts from the base model. V5
tokenizers, adapters, datasets, and checkpoints are incompatible.

## Representation and objective

The input starts with the V5 conditioning track array in original order, but
without its requested note count: `["V6-ONE-NOTE-INPUT-1", tracks]`. The target
percussion track is removed from that array. The suffix
`PERCUSSION_SO_FAR=[...]\nNEXT_PERCUSSION=` lists only positions already
revealed or generated, sorted ascending. No reference note count, hidden
reference position, density, or target-track length appears in the prompt.

The tokenizer has 65 indivisible output identifiers: `[POS_0]` through
`[POS_63]` and `[END]`. Its **maximum** vocabulary size is 16,384; the actual
size depends on the corpus. The model predicts exactly one of these 65 classes
per state. Other vocabulary logits are gathered out before normalization.
There is no EOS or language-modeling loss on the input. The decoder may select
positions in any order; the partial input and exported track remain sorted.

For a reference track with positions `R` and revealed positions `P`, the valid
target set is `R - P` until complete, then `{END}`. The loss is
`logsumexp(all 65 logits) - logsumexp(valid target logits)`. This rewards total
probability on valid unrevealed positions, without choosing one exclusive
next note. END is penalized at every incomplete state. Already occupied notes
remain in the denominator and are incorrect.

Each source pair with N notes defines N+1 virtual states. Preparation stores
the conditioning text and reference positions once; it does not duplicate
the long composition for each state. Deterministic held-out evaluation visits
all N+1 states. Training gives each pair one randomly ordered, randomly sized
incomplete state **and one completed END state per dataset pass**. Thus each
pair has equal training weight regardless of N, END comprises 50% of state
presentations, and every pair's completed state is guaranteed to be trained.
For a length-N pair, each incomplete size has probability 1/(2N) per
presentation. The random state and coverage permutation are checkpointed at
completed optimizer steps. The prepared manifest reports derived state and
partial-size counts, track-length distribution, and source frequencies.

Generation starts empty. On every step it re-encodes the conditioning
composition and the current partial track, masks occupied positions, and
samples from the remaining positions plus END. END may be chosen immediately;
after all 64 positions are occupied, it is the sole available class. A model
remains loaded for the whole generation. Density is a probability adjustment,
never an input feature: after temperature scaling, the END logit becomes
`end_logit - log(density)`. If its probability before adjustment is p, afterward
it is `p / (p + density * (1-p))`. Density below 1 encourages sparser tracks;
above 1 encourages denser tracks. It does not multiply the note count directly.
Default temperature and density are both 1.0. No top-k or top-p filtering is
used. Each output records original and adjusted END probabilities per step.

## Evaluation and runtime

`evaluate-teacher` reports set loss, top-1/3/5 valid-target accuracy, valid
probability mass, END behavior, occupied-position probability, and breakdowns
by revealed/unrevealed count. Completed and incomplete states are separate.
`evaluate-free` samples complete tracks from conditioning alone; it reports
rhythm, note-count, density, empty-track, structural, native-export, and
per-note/per-track timing metrics. Reports include `runtime_seconds` and,
where model loading is involved, `total_runtime_seconds`.

`calibrate-density` uses **only the ten original validation pairs** and the
same seeds/repetitions at each density. It begins at 0.0625, 0.125, 0.25, 0.5,
0.75, 1, 1.5, 2, 4, 8, and 16, refines around the metric optima, and expands
at grid boundaries. It selects distinct optima for aggregate mean, aggregate
median, per-composition mean and median absolute error, and exact count. Ties
prefer lower mean absolute error, then lower density. Saved results include
`density_calibration.json`, `density_sweep.csv`, and three PNG plots. Freeze
calibration before final test evaluation; the test split is never used to
choose density. Matching aggregate mean/median does not imply accurate counts
for every individual composition.

## PowerShell commands

Run from this directory. The first three commands create the V6 tokenizer and
dataset, then validate all splits. The tokenizer size is a **maximum**.

```powershell
Set-Location 'C:\Users\jklus\Downloads\APCSA Code\l2ork2\apps\smollm135\V6-oneNoteAtATime'
python -m percussion_generation_v4ea train-tokenizer --vocab-size 16384
python -m percussion_generation_v4ea prepare
python -m percussion_generation_v4ea validate
```

Train two complete passes over the pair-balanced state pool, saving every ten
successful optimizer steps. To resume an interrupted run, use the second
command instead of starting another run:

```powershell
python -m percussion_generation_v4ea train --dataset-passes 2 --examples-per-epoch 536 --lora-learning-rate 1e-4 --embedding-learning-rate 1e-4 --save-steps 10 --patience 3
python -m percussion_generation_v4ea train --resume-checkpoint latest --dataset-passes 2 --examples-per-epoch 536 --lora-learning-rate 1e-4 --embedding-learning-rate 1e-4 --save-steps 10 --patience 3
```

Evaluate and calibrate after training:

```powershell
python -m percussion_generation_v4ea evaluate-teacher --partition validation
python -m percussion_generation_v4ea evaluate-free --partition validation --density 1
python -m percussion_generation_v4ea calibrate-density --repetitions 20
python -m percussion_generation_v4ea evaluate-teacher --partition test
python -m percussion_generation_v4ea evaluate-free --partition test --density 1
python -m percussion_generation_v4ea evaluate-free --partition test --density-source mean
python -m percussion_generation_v4ea evaluate-free --partition test --density-source median
```

For an unattended train-then-evaluate run, start after `prepare` and `validate`:

```powershell
$ErrorActionPreference = 'Stop'
python -m percussion_generation_v4ea train --dataset-passes 2 --examples-per-epoch 536 --save-steps 10 --patience 3
if ($LASTEXITCODE -ne 0) { throw 'V6 training failed' }
python -m percussion_generation_v4ea evaluate-teacher --partition validation
if ($LASTEXITCODE -ne 0) { throw 'V6 validation teacher evaluation failed' }
python -m percussion_generation_v4ea evaluate-free --partition validation --density 1
if ($LASTEXITCODE -ne 0) { throw 'V6 validation free-running evaluation failed' }
python -m percussion_generation_v4ea calibrate-density --repetitions 20
if ($LASTEXITCODE -ne 0) { throw 'V6 density calibration failed' }
python -m percussion_generation_v4ea evaluate-teacher --partition test
if ($LASTEXITCODE -ne 0) { throw 'V6 test teacher evaluation failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density 1
if ($LASTEXITCODE -ne 0) { throw 'V6 natural-density test evaluation failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density-source mean
if ($LASTEXITCODE -ne 0) { throw 'V6 mean-calibrated test evaluation failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density-source median
if ($LASTEXITCODE -ne 0) { throw 'V6 median-calibrated test evaluation failed' }
```

Each evaluation JSON contains measured `runtime_seconds`; free-running JSON
also contains `total_runtime_seconds` including model loading.

Native generation needs no note count:

```powershell
python -m percussion_generation_v4ea generate --input ..\..\L2Ork-Tweeter\sessions\canada-start-session-coll.txt --output .\generated_v6.txt --density 1 --seed 415 --loop-ms 11429
```

The active Tweeter plugin remains on V5. V6 has no plugin or DPO CLI commands.

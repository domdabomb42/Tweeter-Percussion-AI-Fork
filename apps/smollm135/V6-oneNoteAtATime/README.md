# V6 one-note-at-a-time percussion: factorized V2 run

The new run uses `output_oneNoteAtATime_v2`. The first V6 tokenizer, dataset,
checkpoints, evaluation, and plots in `output_oneNoteAtATime_v1` remain intact.
Preparation copies the compatible V1 tokenizer into V2, checks its hash and
65 single-token output classes, then rebuilds the same source-pair dataset.
Training starts from the pretrained SmolLM2-135M base with fresh LoRA and
embedding optimization; it does not warm-start from the V1 adapter. The
conditioning representation, absence of requested note count, 64 position
tokens plus `[END]`, LoRA settings, and inference sampler are unchanged.

## Training states and losses

Every one of the 2,688 training source pairs receives one presentation per
dataset pass, regardless of reference track length. At the default END-state
fraction of 0.125, each pair receives one completed state and seven incomplete
states over eight passes. Exactly 336 completed states occur in each complete
pass. Incomplete states use a randomly shuffled reveal order and a random
partial size from 0 through N-1. A pair's previously seen subsets are stored
in resumable checkpoints and avoided until its possible subsets are exhausted.
Pairs with very short tracks can necessarily repeat partial states.

Let `z[0:64]` be the note-position logits and `z[64]` the END logit. For an
incomplete state with valid unrevealed positions `S`:

```
note_loss = logsumexp(z[0:64]) - logsumexp(z[S])
stop_logit = z[64] - logsumexp(z[0:64])
stop_loss = BCEWithLogits(stop_logit, 0)
total_loss = note_loss + stop_loss_weight * stop_loss
```

For a complete state, note loss is zero and `stop_loss` uses target 1. The
default stop-loss weight is 1.0. All 64 positions, including occupied ones,
remain in the note-loss denominator. Each presented state contributes once to
the optimizer average; completed states receive no extra normalization. The
training log reports total, note, and stop losses, END frequency, revealed
sizes, unique/repeated partial states, pair coverage, and completed passes.
Validation reports the same three losses over deterministic held-out states.
Early stopping requires at least two complete passes and then ten stale
validation evaluations by default. Step checkpoints save optimizer, scheduler,
sampler, RNG, and partial-state history; `--resume-checkpoint latest` restores
all of them.

## Evaluation

Teacher-forced evaluation reports the original 65-class metrics and, on every
incomplete state, metrics with END masked and with END plus occupied positions
masked. Each view reports top-1/3/5/10 valid accuracy, valid probability mass,
set cross-entropy, and reciprocal rank. Breakdowns cover revealed/remaining
counts, empty starts, partial tracks, and one remaining note. END reports mean
probabilities by state, their difference, AUROC, AUPRC, and balanced accuracy
at probability 0.5. AUROC and AUPRC measure ranking and threshold quality;
they do not measure free-running rhythmic quality.

Free-running test evaluation defaults to 100 seeded generations per each of
the five original test targets, or 500 tracks per density configuration.
Validation-only calibration defaults to 20 repetitions per original validation
target. Natural density 1, and the frozen validation optima for mean, median,
and per-composition MAE, use identical test seeds. Reports include all prior
rhythm, count, export, and timing metrics, plus per-target count distributions,
means, medians, standard deviations, empty rate, Jaccard, and exact count;
overall count percentiles and histogram; mean/median track runtime; total
runtime; and note frequencies in each 16-step quarter. The final four reports
also produce `test_note_count_distributions.png`.

Inference still samples one of the 65 classes, masks occupied positions,
applies temperature, and adjusts only the END logit by `-log(density)`.
Density is an inference-time control, never a prompt feature. The active
Tweeter plugin is unchanged and does not use V6.

## Unattended PowerShell run

Run from the repository root. This block prepares V2, validates it, trains,
evaluates teacher-forced validation and test states, calibrates on validation,
and runs all four final test densities. Each command must succeed before the
next begins. The first `prepare` command reuses the compatible V1 tokenizer.

```powershell
Set-Location '.\apps\smollm135\V6-oneNoteAtATime'
$ErrorActionPreference = 'Stop'
python -m percussion_generation_v4ea prepare
if ($LASTEXITCODE -ne 0) { throw 'V2 preparation failed' }
python -m percussion_generation_v4ea validate
if ($LASTEXITCODE -ne 0) { throw 'V2 dataset validation failed' }
python -m percussion_generation_v4ea train --dataset-passes 8 --examples-per-epoch 536 --lora-learning-rate 1e-4 --embedding-learning-rate 1e-4 --save-steps 10 --patience 10 --end-state-fraction 0.125 --stop-loss-weight 1
if ($LASTEXITCODE -ne 0) { throw 'V2 training failed' }
python -m percussion_generation_v4ea evaluate-teacher --partition validation
if ($LASTEXITCODE -ne 0) { throw 'Teacher-forced validation failed' }
python -m percussion_generation_v4ea calibrate-density --repetitions 20 --seed 415
if ($LASTEXITCODE -ne 0) { throw 'Validation density calibration failed' }
python -m percussion_generation_v4ea evaluate-teacher --partition test
if ($LASTEXITCODE -ne 0) { throw 'Teacher-forced test failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density 1 --repetitions 100 --seed 415
if ($LASTEXITCODE -ne 0) { throw 'Natural-density test failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density-source mean --repetitions 100 --seed 415
if ($LASTEXITCODE -ne 0) { throw 'Mean-calibrated test failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density-source median --repetitions 100 --seed 415
if ($LASTEXITCODE -ne 0) { throw 'Median-calibrated test failed' }
python -m percussion_generation_v4ea evaluate-free --partition test --density-source mae --repetitions 100 --seed 415
if ($LASTEXITCODE -ne 0) { throw 'MAE-calibrated test failed' }
```

If training is interrupted, resume it before running the evaluation commands:

```powershell
Set-Location '.\apps\smollm135\V6-oneNoteAtATime'
python -m percussion_generation_v4ea train --resume-checkpoint latest --dataset-passes 8 --examples-per-epoch 536 --lora-learning-rate 1e-4 --embedding-learning-rate 1e-4 --save-steps 10 --patience 10 --end-state-fraction 0.125 --stop-loss-weight 1
```

`evaluate-free --partition validation` defaults to one repetition; pass
`--repetitions` explicitly to change it. Test evaluation defaults to 100.
Reports include measured `runtime_seconds` and `total_runtime_seconds` where
model loading is included. Existing V1 evaluation remains historical and is
not directly comparable as a controlled experiment because both the sampling
schedule and loss changed.

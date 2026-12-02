# V5 countdown percussion experiment (SmolLM2-135M)

V5 is an isolated copy of the V4EA position generator. It uses the same
`V4EA-MUSIC-INPUT-3` conditioning array, requested note count, ascending
0–63 tracker positions, fixed native percussion preset, 2,688-pair augmented
training pool, source splits, coverage sampler, LoRA architecture, and
SmolLM2-135M base revision. V5 adds note-count countdown tokens to the
**target**. It does not use a V4EA tokenizer, dataset, or checkpoint as a V5
result. All new artifacts default to `./output_countdown_v1/`.

This is inspired by the programmatically inserted countdown events in
[Naruse et al., *Pop Music Generation with Controllable Phrase Lengths*,
ISMIR 2022](https://archives.ismir.net/ismir2022/paper/000014.pdf). V5 counts
percussion notes rather than bars.

## Target format

The input prefix is unchanged. For three original positions `0 4 8`, the V5
target is:

```text
[REMAINING_3]0 [REMAINING_2]4 [REMAINING_1]8
[REMAINING_0][END_RHYTHM]
```

Removing the countdown tokens recovers the V4EA target exactly:
`0 4 8\n[END_RHYTHM]`. The marker after each separator announces how many
requested notes remain. It stays at `[REMAINING_0]` if greedy generation
produces excess notes. The historical `musical-v2` target can also be selected;
its `[step,pitch]` note pairs remain intact and end with `[END_MUSIC]`.

The 65 `[REMAINING_0]` through `[REMAINING_64]` strings are added as distinct,
single-ID special tokens. The tokenizer training **limit** defaults to 16,384;
the actual vocabulary may be smaller if the source corpus supplies fewer
pieces. V5 checks the actual size and resizes the base model's tied embeddings
to it. The tokenizer is trained anew from the existing V3 split metadata and
native Tweeter sessions. No new sessions or labels are needed.

During supervised training, countdown tokens are present in teacher-forced
inputs but carry label `-100`. Note positions, separators, end marker, and EOS
retain normal loss. The model starts from the original pinned SmolLM2-135M
base weights with fresh LoRA and remapped trainable embeddings.

Generation advances one token at a time with a retained KV cache. The program
inserts countdown IDs at completed note boundaries; the model cannot select
those IDs itself. Greedy decoding may end early or produce extra notes.
Constrained decoding requires the requested number of ascending positions
and the end marker. Countdown markers are removed before native Tweeter
conversion.

Evaluation writes separate greedy and constrained JSON reports. Both retain
V4EA metrics and add signed and absolute note-count error, early and excess
rates, exact-count accuracy by requested count, position frequencies, circular
inter-onset gaps, maximum gap, and final-16-step percentage. Test evaluation
uses the same five held-out original target pairs as V4EA.

## PowerShell commands

Run these from `apps\smollm135\V5-variedOrder`. The first two steps create
new V5 artifacts and can take time; none has been run as part of this code
change.

```powershell
python -m percussion_generation_v4ea train-tokenizer --vocab-size 16384
python -m percussion_generation_v4ea prepare
python -m percussion_generation_v4ea validate
```

Start a new supervised run from the original base model. Step checkpoints
allow exact resume at the last completed optimizer step:

```powershell
python -m percussion_generation_v4ea train --dataset-passes 2 --examples-per-epoch 536 --lora-learning-rate 1e-4 --embedding-learning-rate 1e-4 --save-steps 10 --patience 3
```

Resume that run without resetting the optimizer or sampler:

```powershell
python -m percussion_generation_v4ea train --resume-checkpoint latest --dataset-passes 2 --examples-per-epoch 536 --lora-learning-rate 1e-4 --embedding-learning-rate 1e-4 --save-steps 10 --patience 3
```

Evaluate both decoders after training:

```powershell
python -m percussion_generation_v4ea evaluate --partition test
python -m percussion_generation_v4ea evaluate --partition test --constrained
```

The Tweeter feedback plugin now loads this experiment's `best_adapter` and
uses seeded constrained sampling at temperature 0.8 and top-p 0.95. It keeps
the same conditioning prompt for all five candidates, rejects duplicate
rhythms, and saves the original countdown completion IDs for DPO. Feedback
and DPO runs are stored separately from V4EA under
`%LOCALAPPDATA%\TweeterAIPercussionV5` and `output_countdown_v1`.
Launch it from the repository root with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\apps\L2Ork-Tweeter\Start-AIPercussion.ps1
```

If the old V4EA bridge is still listening, run the same command with `-Stop`
first, then launch again. The launcher recognizes and stops the previous
default bridge without mixing its feedback into V5.

The outputs are `output_countdown_v1\evaluation_test_greedy.json` and
`output_countdown_v1\evaluation_test_constrained.json`. Preparation and
training refuse to overwrite an existing tokenizer, dataset, or run. To
select the optional full musical target, pass `--target-format musical-v2`
to both tokenizer training and preparation in a **different V5 output
directory**. The default position experiment is the direct V4EA comparison.

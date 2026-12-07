"""V6 one-note-at-a-time commands; inherited plugin and DPO commands are disabled."""
import argparse
import json
from pathlib import Path

from . import OUTPUT


def main(argv=None):
    parser = argparse.ArgumentParser(description="V6 one-note-at-a-time percussion model")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    commands = parser.add_subparsers(dest="command", required=True)
    tokenizer = commands.add_parser("train-tokenizer")
    tokenizer.add_argument("--source-output", type=Path)
    tokenizer.add_argument("--vocab-size", type=int, default=16384)
    tokenizer.add_argument("--dry-run", action="store_true")
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--source-output", type=Path)
    preparation.add_argument("--dry-run", action="store_true")
    commands.add_parser("validate")
    training = commands.add_parser("train")
    training.add_argument("--resume-checkpoint")
    training.add_argument("--dataset-passes", type=int, default=8)
    training.add_argument("--examples-per-epoch", type=int, default=536)
    training.add_argument("--lora-learning-rate", type=float, default=1e-4)
    training.add_argument("--embedding-learning-rate", type=float, default=1e-4)
    training.add_argument("--warmup-fraction", type=float, default=.1)
    training.add_argument("--accumulation", type=int, default=8)
    training.add_argument("--save-steps", type=int, default=10)
    training.add_argument("--patience", type=int, default=10)
    training.add_argument("--end-state-fraction", type=float, default=.125)
    training.add_argument("--stop-loss-weight", type=float, default=1.0)
    training.add_argument("--seed", type=int, default=415)
    training.add_argument("--progress-seconds", type=int, default=180)
    training.add_argument("--cpu", action="store_true")
    training.add_argument("--dry-run", action="store_true")
    teacher = commands.add_parser("evaluate-teacher")
    teacher.add_argument("--partition", choices=("validation", "validation20", "test"), default="validation")
    teacher.add_argument("--checkpoint", default="best")
    teacher.add_argument("--seed", type=int, default=415)
    teacher.add_argument("--cpu", action="store_true")
    free = commands.add_parser("evaluate-free")
    free.add_argument("--partition", choices=("validation", "validation20", "test"), default="test")
    free.add_argument("--checkpoint", default="best")
    free.add_argument("--density", type=float, default=1.0)
    free.add_argument("--density-source", choices=("mean", "median", "mae"))
    free.add_argument("--temperature", type=float, default=1.0)
    free.add_argument("--seed", type=int, default=415)
    free.add_argument("--repetitions", type=int)
    free.add_argument("--cpu", action="store_true")
    calibration = commands.add_parser("calibrate-density")
    calibration.add_argument("--checkpoint", default="best")
    calibration.add_argument("--density-grid", type=float, nargs="+")
    calibration.add_argument("--repetitions", type=int, default=20)
    calibration.add_argument("--temperature", type=float, default=1.0)
    calibration.add_argument("--seed", type=int, default=415)
    calibration.add_argument("--cpu", action="store_true")
    generation = commands.add_parser("generate")
    generation.add_argument("--input", type=Path, required=True)
    generation.add_argument("--output", type=Path, required=True)
    generation.add_argument("--checkpoint", default="best")
    generation.add_argument("--density", type=float, default=1.0)
    generation.add_argument("--temperature", type=float, default=1.0)
    generation.add_argument("--seed", type=int, default=415)
    generation.add_argument("--loop-ms", type=int)
    generation.add_argument("--reference-track-id", type=int)
    generation.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "train-tokenizer":
            from .pipeline import train_tokenizer
            result = train_tokenizer(args.output_dir, args.source_output, args.vocab_size,
                                     dry_run=args.dry_run)
        elif args.command == "prepare":
            from .pipeline import prepare
            result = prepare(args.output_dir, args.source_output, dry_run=args.dry_run)
        elif args.command == "validate":
            from .pipeline import verify_dataset
            manifest, groups = verify_dataset(args.output_dir)
            result = {"version": manifest["version"],
                      "pairs": {split: len(rows) for split, rows in groups.items()},
                      "splits": manifest["splits"]}
        elif args.command == "train":
            from .trainer import train
            result = train(args.output_dir, resume_checkpoint=args.resume_checkpoint,
                           examples_per_epoch=args.examples_per_epoch,
                           dataset_passes=args.dataset_passes,
                           lora_learning_rate=args.lora_learning_rate,
                           embedding_learning_rate=args.embedding_learning_rate,
                           warmup_fraction=args.warmup_fraction,
                           accumulation=args.accumulation, save_steps=args.save_steps,
                           patience=args.patience,
                           end_state_fraction=args.end_state_fraction,
                           stop_loss_weight=args.stop_loss_weight,
                           seed=args.seed, cpu=args.cpu,
                           dry_run=args.dry_run, progress_seconds=args.progress_seconds)
        elif args.command == "evaluate-teacher":
            from .evaluation import teacher_forced
            result = teacher_forced(args.output_dir, args.partition, args.cpu,
                                    args.checkpoint, args.seed)
        elif args.command == "evaluate-free":
            from .evaluation import free_running
            result = free_running(args.output_dir, args.partition, args.density,
                                  args.temperature, args.seed, args.repetitions,
                                  args.cpu, args.checkpoint, args.density_source)
        elif args.command == "calibrate-density":
            from .evaluation import DEFAULT_GRID, calibrate_density
            result = calibrate_density(args.output_dir,
                                       args.density_grid or DEFAULT_GRID,
                                       args.repetitions, args.temperature,
                                       args.seed, args.cpu, args.checkpoint)
        else:
            from .inference import generate
            result = generate(args.output_dir, args.input, args.output,
                              args.density, args.temperature, args.seed,
                              args.cpu, args.checkpoint, args.loop_ms,
                              args.reference_track_id)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError, OSError) as exc:
        parser.exit(2, f"V6: {exc}\n")
    print(json.dumps(result, indent=2, default=str))
    return 0

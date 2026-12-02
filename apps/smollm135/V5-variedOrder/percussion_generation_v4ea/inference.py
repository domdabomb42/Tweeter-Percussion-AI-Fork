"""Versioned V4EA generation, native reconstruction, and evaluation."""
from copy import deepcopy
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import tempfile
import time

from . import MODEL_ID, MODEL_REVISION, OUTPUT
from .model import load_model
from .music import reconstruct
from .pipeline import load_new_tokenizer, prompt_for_composition, verify_dataset
from .target_format import decode, format_for_version
from .countdown_decode import CountdownGenerationError, generate_countdown
from percussion_generation_v3.inference import choose_loop_ms, build_track
from percussion_generation_v3.evaluation import remove_target
from .trainer import validation_loss
from custom_extractor import extract_tweeter, export_tweeter
from custom_extractor.validator import ValidationError, validate
from percussion_generation_v3.lossless_dataset import _source_path
from percussion_generation_v3.data import AUGMENTED_SESSIONS


def _best(output_dir, checkpoint_run="auto"):
    root = Path(output_dir)
    manifest, groups = verify_dataset(root)
    if checkpoint_run not in ("auto", "coverage", "legacy"):
        raise ValueError("unknown checkpoint run")
    coverage = root / "checkpoints/rhythm_coverage_v1/best_adapter"
    legacy = root / "checkpoints/rhythm/best_adapter"
    adapter = (coverage if checkpoint_run == "coverage" or
               (checkpoint_run == "auto" and coverage.is_dir()) else legacy)
    metadata = json.loads((adapter / "experiment_metadata.json").read_text(encoding="utf-8"))
    for key, expected in (("version", manifest["version"]), ("model_id", MODEL_ID),
                          ("revision", MODEL_REVISION),
                          ("tokenizer_sha256", manifest["tokenizer_sha256"]),
                          ("prepared_dataset_sha256", manifest["prepared_dataset_sha256"]),
                          ("codec_schema_sha256", manifest["codec_schema_sha256"]),
                          ("preset_catalog_sha256", manifest["preset_catalog_sha256"])):
        if metadata.get(key) != expected:
            raise ValueError(f"best adapter has incompatible {key}")
    if (manifest.get("fixed_preset_sha256") is not None and
            metadata.get("fixed_preset_sha256") != manifest["fixed_preset_sha256"]):
        raise ValueError("best adapter has incompatible fixed preset")
    return adapter, groups


def _decode_generated(model, tokenizer, device, composition, count, catalog,
                      max_new_tokens, enforce_count=True, target_format="musical-v2",
                      constrained=False, return_trace=False):
    ids = tokenizer.encode(prompt_for_composition(composition, count, target_format), add_special_tokens=False)
    limit = min(max_new_tokens, 8192 - len(ids))
    if limit < 2:
        raise ValueError("V4EA input leaves no target context")
    target, trace, duration = generate_countdown(
        model, tokenizer, device, ids, count, target_format, constrained, limit)
    try:
        musical = decode(target, count, target_format,
                         catalog if target_format == "musical-v2" else None,
                         enforce_count=enforce_count or constrained)
    except ValueError as exc:
        raise CountdownGenerationError(str(exc), trace) from exc
    return (musical, duration, trace) if return_trace else (musical, duration)


def _export_checked(composition, musical, catalog, output_path, preexisting_warnings=None):
    # The native baseline identifies unchanged source values that predate
    # generation. The new track has no baseline entry and remains strict.
    try:
        source_warnings = validate(composition)
    except ValidationError as exc:
        raise ValueError(f"pre-existing accompaniment validation failed: {exc}") from exc
    if preexisting_warnings is not None:
        preexisting_warnings.extend(w for w in source_warnings if w["code"] == "legacy_range")
    try:
        if isinstance(musical, list):
            track = build_track(composition, musical, catalog, choose_loop_ms(composition))
            candidate = deepcopy(composition)
            candidate.tracks.append(track)
        else:
            candidate, track = reconstruct(composition, musical, catalog)
        validate(candidate)
    except ValidationError as exc:
        raise ValueError(f"generated percussion validation failed: {exc}") from exc
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_tweeter(candidate, output_path)
    restored = extract_tweeter(output_path)
    if (restored.global_settings != composition.global_settings or
            restored.tracks[:-1] != composition.tracks or restored.tracks[-1] != track):
        output_path.unlink(missing_ok=True)
        raise ValueError("native export/reimport changed source or generated track")
    return track


def generate(output_dir=OUTPUT, input_path=None, output_path=None,
             target_note_count=None, max_new_tokens=512, cpu=False,
             checkpoint_run="auto", constrained=False):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    adapter, _ = _best(output_dir, checkpoint_run)
    manifest, _ = verify_dataset(output_dir)
    target_format = format_for_version(manifest["version"])
    tokenizer, _ = load_new_tokenizer(output_dir)
    catalog_path = "fixed_preset.json" if target_format == "positions-v1" else "preset_catalog.json"
    catalog = json.loads((Path(output_dir) / catalog_path).read_text(encoding="utf-8"))
    composition = extract_tweeter(input_path)
    model, device = load_model(output_dir, adapter=adapter, cpu=cpu, trainable=False)
    model.eval()
    musical, duration = _decode_generated(model, tokenizer, device, composition,
                                          target_note_count, catalog, max_new_tokens,
                                          target_format=target_format, constrained=constrained)
    native_warnings = []
    track = _export_checked(composition, musical, catalog, output_path, native_warnings)
    return {"output": str(output_path), "track_id": track["id"],
            "instrument": track["instrument"]["name"], "notes": len(track["notes"]),
            "generation_seconds": duration, "target_format": target_format,
            "preexisting_native_warnings": native_warnings}


def evaluate(output_dir=OUTPUT, partition="validation20", cpu=False,
             max_new_tokens=512, checkpoint_run="auto", constrained=False):
    adapter, groups = _best(output_dir, checkpoint_run)
    manifest, _ = verify_dataset(output_dir)
    target_format = format_for_version(manifest["version"])
    if partition not in ("validation20", "validation", "test"):
        raise ValueError("evaluation partition must be validation20, validation, or test")
    tokenizer, _ = load_new_tokenizer(output_dir)
    catalog_path = "fixed_preset.json" if target_format == "positions-v1" else "preset_catalog.json"
    catalog = json.loads((Path(output_dir) / catalog_path).read_text(encoding="utf-8"))
    augmentation = json.loads((AUGMENTED_SESSIONS / "manifest.json").read_text(encoding="utf-8"))
    generated_lookup = {item["augmented_filename"]: item for item in augmentation["generated"]}
    model, device = load_model(output_dir, adapter=adapter, cpu=cpu, trainable=False)
    model.eval()
    rows = groups[partition]
    teacher = validation_loss(model, rows, device)
    counts = {"structurally_valid": 0, "exact_note_count": 0,
              "instrument_correct": 0, "native_export_success": 0}
    overlaps, patterns, durations, errors, source_violations = [], set(), [], [], []
    positions, circular_gaps, maximum_gaps = Counter(), [], []
    count_results = defaultdict(lambda: {"requests": 0, "exact": 0})
    count_errors, premature, excess = [], 0, 0
    with tempfile.TemporaryDirectory() as temporary:
        for index, row in enumerate(rows):
            original = extract_tweeter(_source_path(row, generated_lookup))
            expected = original.track(row["target_track_id"])
            requested = len(expected["notes"])
            count_results[requested]["requests"] += 1
            conditioning = remove_target(original, row["target_track_id"])
            try:
                legacy_warnings = [warning for warning in validate(conditioning)
                                   if warning["code"] == "legacy_range"]
            except ValidationError as exc:
                message = f"pre-existing accompaniment validation failed: {exc}"
                source_violations.append({"index": index, "source": row["source"],
                                          "error": str(exc)})
                errors.append({"index": index, "source": row["source"], "error": message})
                durations.append(0.0)
                continue
            if legacy_warnings:
                source_violations.append({"index": index, "source": row["source"],
                                          "warnings": legacy_warnings})
            attempt_started = time.perf_counter()
            duration_recorded = False
            try:
                musical, seconds, trace = _decode_generated(
                    model, tokenizer, device, conditioning, requested,
                    catalog, max_new_tokens, enforce_count=False,
                    target_format=target_format, constrained=constrained,
                    return_trace=True)
                counts["structurally_valid"] += 1
                actual_notes = ([{"step": step} for step in musical] if isinstance(musical, list)
                                else musical["notes"])
                counts["exact_note_count"] += len(actual_notes) == requested
                count_results[requested]["exact"] += len(actual_notes) == requested
                count_errors.append(len(actual_notes)-requested)
                premature += trace["premature_termination"]
                excess += len(actual_notes) > requested
                instrument = (catalog["instrument_name"] if isinstance(musical, list)
                              else musical["instrument"])
                counts["instrument_correct"] += instrument == expected["instrument"]["name"]
                actual_steps = {item["step"] for item in actual_notes}
                positions.update(actual_steps)
                if actual_steps:
                    ordered = sorted(actual_steps)
                    gaps = [b-a for a, b in zip(ordered, ordered[1:])]
                    gaps.append(ordered[0]+64-ordered[-1])
                    circular_gaps.extend(gaps)
                    maximum_gaps.append(max(gaps))
                expected_steps = {item["step"] for item in expected["notes"]}
                overlaps.append(len(actual_steps & expected_steps) / len(actual_steps | expected_steps))
                patterns.add(tuple(sorted(actual_steps)))
                durations.append(seconds)
                duration_recorded = True
                _export_checked(conditioning, musical, catalog, Path(temporary) / f"sample_{index}.txt")
                counts["native_export_success"] += 1
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                trace = getattr(exc, "trace", None)
                if trace is not None:
                    count_errors.append(trace["completed_notes"]-requested)
                    premature += trace["premature_termination"]
                    excess += trace["excess_notes"]
                if not duration_recorded:
                    durations.append(time.perf_counter() - attempt_started)
                errors.append({"index": index, "source": row["source"], "error": str(exc)})
    history_path = adapter.parent / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else {}
    epochs = history.get("epochs", [])
    result = {"model_id": MODEL_ID, "partition": partition, "examples": len(rows),
              "checkpoint_run": adapter.parent.name,
              "token_cross_entropy": teacher["loss"],
              "token_cross_entropy_note": "Tokenizer-specific; do not compare directly across models",
              "training_loss": epochs[-1]["training_loss"] if epochs else None,
              "validation_loss": epochs[-1]["validation20"]["loss"] if epochs else None,
              "test_loss": teacher["loss"] if partition == "test" else None,
              **{name + "_rate": value / len(rows) for name, value in counts.items()},
              "rhythmic_jaccard": sum(overlaps) / len(overlaps) if overlaps else None,
              "rhythmic_diversity": len(patterns) / len(overlaps) if overlaps else None,
              "decoding": "constrained" if constrained else "greedy",
              "mean_absolute_note_count_error": (statistics.mean(map(abs, count_errors))
                                                 if count_errors else None),
              "mean_signed_note_count_error": (statistics.mean(count_errors)
                                               if count_errors else None),
              "note_count_error_denominator": len(count_errors),
              "count_metric_scope": "observed completed notes, including failed generations with a decoder trace",
              "position_metric_scope": "structurally valid generated lines only",
              "premature_termination_rate": premature / len(rows),
              "excess_note_generation_rate": excess / len(rows),
              "note_count_accuracy_by_requested_count": {
                  str(count): {**values, "accuracy": values["exact"]/values["requests"]}
                  for count, values in sorted(count_results.items())},
              "generated_position_frequencies_0_to_63": [positions[step] for step in range(64)],
              "circular_inter_onset_gap": {
                  "count": len(circular_gaps),
                  "mean": statistics.mean(circular_gaps) if circular_gaps else None,
                  "median": statistics.median(circular_gaps) if circular_gaps else None,
                  "population_stddev": statistics.pstdev(circular_gaps) if circular_gaps else None,
                  "maximum": max(circular_gaps) if circular_gaps else None},
              "maximum_circular_gap": max(maximum_gaps) if maximum_gaps else None,
              "mean_maximum_circular_gap": statistics.mean(maximum_gaps) if maximum_gaps else None,
              "percentage_notes_in_final_16_steps": (sum(positions[step] for step in range(48,64)) /
                                                     sum(positions.values()) * 100 if positions else None),
              "mean_generation_seconds": sum(durations) / len(durations) if durations else None,
              "training_duration_seconds": epochs[-1]["cumulative_seconds"] if epochs else None,
              "peak_gpu_memory_bytes": max((entry.get("peak_gpu_memory_bytes") or 0 for entry in epochs), default=0),
              "trainable_parameters": history.get("plan", {}).get("trainable_parameters"),
              "preexisting_native_violations": source_violations,
              "errors": errors}
    report = Path(output_dir) / f"evaluation_{partition}_{'constrained' if constrained else 'greedy'}.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def compare_reports(paths, output_path):
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if len({report["model_id"] for report in reports}) != 3:
        raise ValueError("comparison requires one report from each model")
    columns = ("training_loss", "validation_loss", "test_loss",
               "structurally_valid_rate", "exact_note_count_rate",
               "instrument_correct_rate", "rhythmic_jaccard", "rhythmic_diversity",
               "native_export_success_rate", "mean_generation_seconds",
               "training_duration_seconds", "peak_gpu_memory_bytes", "trainable_parameters")
    result = {"warning": "Token cross-entropy is tokenizer-specific and is not ranked across models",
              "models": [{"model_id": report["model_id"],
                          **{key: report.get(key) for key in columns}} for report in reports]}
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

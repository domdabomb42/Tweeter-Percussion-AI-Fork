"""Teacher-forced and free-running V6 evaluation plus validation-only density search."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import time

from . import OUTPUT
from .inference import export_checked, load_inference, loop_ms_for_export
from .one_note import (generate_positions, reveal_order, set_mass_loss,
                       state_logits, target_classes)
from percussion_generation_v3.data import AUGMENTED_SESSIONS
from percussion_generation_v3.evaluation import remove_target
from percussion_generation_v3.lossless_dataset import _source_path
from custom_extractor import extract_tweeter

DEFAULT_GRID = (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0)


def _summary(values):
    return {"count": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None}


def _percentile(values, percent):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * percent / 100
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _teacher_bucket():
    return {"states": 0, "loss": 0.0, "top1": 0, "top3": 0, "top5": 0,
            "valid_mass": 0.0, "end_probability": 0.0,
            "end_top1": 0, "occupied_probability": 0.0}


def _finalize_teacher(bucket):
    n = bucket["states"]
    return {"states": n, "set_cross_entropy": bucket["loss"]/n if n else None,
            "top1_valid_accuracy": bucket["top1"]/n if n else None,
            "top3_valid_accuracy": bucket["top3"]/n if n else None,
            "top5_valid_accuracy": bucket["top5"]/n if n else None,
            "mean_valid_probability_mass": bucket["valid_mass"]/n if n else None,
            "mean_end_probability": bucket["end_probability"]/n if n else None,
            "end_top1_rate": bucket["end_top1"]/n if n else None,
            "mean_occupied_probability_before_mask": bucket["occupied_probability"]/n if n else None}


def _rank_bucket():
    return {"states": 0, "loss": 0.0, "mass": 0.0, "mrr": 0.0,
            **{f"top{k}": 0 for k in (1, 3, 5, 10)}}


def rank_metrics(logits, valid, excluded=()):
    """Score valid notes under one precisely specified 65-class mask."""
    import torch
    masked = logits.float().clone()
    if excluded:
        masked[list(excluded)] = -torch.inf
    if not torch.isfinite(masked).any():
        raise ValueError("all output classes were masked")
    probabilities = torch.softmax(masked, dim=-1)
    ranked = [int(i) for i in torch.argsort(masked, descending=True)
              if torch.isfinite(masked[i])]
    valid_set = set(valid)
    first_rank = next(index for index, item in enumerate(ranked, 1) if item in valid_set)
    return {"loss": float(torch.logsumexp(masked, dim=-1) -
                           torch.logsumexp(masked[list(valid)], dim=-1)),
            "mass": float(probabilities[list(valid)].sum()),
            "mrr": 1 / first_rank,
            **{f"top{k}": bool(valid_set.intersection(ranked[:k])) for k in (1, 3, 5, 10)}}


def _finalize_rank(bucket):
    n = bucket["states"]
    return {"states": n, "set_cross_entropy": bucket["loss"] / n if n else None,
            "mean_valid_probability_mass": bucket["mass"] / n if n else None,
            "mean_reciprocal_rank": bucket["mrr"] / n if n else None,
            **{f"top{k}_valid_accuracy": bucket[f"top{k}"] / n if n else None
               for k in (1, 3, 5, 10)}}


def end_classification_metrics(examples):
    """AUROC uses pairwise ranking; AUPRC groups tied scores as one threshold."""
    positives = [score for score, completed in examples if completed]
    negatives = [score for score, completed in examples if not completed]
    if not positives or not negatives:
        return {"auroc": None, "auprc": None, "balanced_accuracy_at_0p5": None}
    pairs = len(positives) * len(negatives)
    auroc = sum((p > n) + .5 * (p == n) for p in positives for n in negatives) / pairs
    grouped = Counter()
    for score, completed in examples:
        grouped[score] += int(completed)
    tp = fp = 0
    auprc = 0.0
    for score in sorted(grouped, reverse=True):
        count = sum(value == score for value, _ in examples)
        new_tp = grouped[score]
        tp += new_tp
        fp += count - new_tp
        auprc += (new_tp / len(positives)) * (tp / (tp + fp))
    tpr = sum(score >= .5 for score in positives) / len(positives)
    tnr = sum(score < .5 for score in negatives) / len(negatives)
    return {"auroc": auroc, "auprc": auprc,
            "balanced_accuracy_at_0p5": (tpr + tnr) / 2}


def teacher_forced(output_dir=OUTPUT, partition="validation", cpu=False,
                   checkpoint="best", seed=415):
    import torch
    if partition not in ("validation", "validation20", "test"):
        raise ValueError("teacher-forced evaluation requires a held-out split")
    started = time.perf_counter()
    model, tokenizer, device, _, adapter, manifest, groups = load_inference(output_dir, checkpoint, cpu)
    buckets = defaultdict(_teacher_bucket)
    ranked_buckets = defaultdict(_rank_bucket)
    end_examples = []
    with torch.inference_mode():
        for row in groups[partition]:
            order = reveal_order(row, seed)
            for size in range(len(order)+1):
                revealed = order[:size]
                valid = target_classes(row["target_positions"], revealed)
                logits = state_logits(model, tokenizer, device, row["base_input"],
                                      revealed, manifest["output_token_ids"])
                probabilities = torch.softmax(logits.float(), dim=-1)
                end_examples.append((float(probabilities[64]), size == len(order)))
                ranked = torch.argsort(logits, descending=True).tolist()
                loss = float(set_mass_loss(logits, valid))
                keys = ("all", "complete" if size == len(order) else "incomplete",
                        f"revealed_{size}", f"unrevealed_{len(order)-size}")
                for key in keys:
                    bucket = buckets[key]
                    bucket["states"] += 1
                    bucket["loss"] += loss
                    for k in (1, 3, 5):
                        bucket[f"top{k}"] += bool(set(ranked[:k]) & set(valid))
                    bucket["valid_mass"] += float(probabilities[valid].sum())
                    bucket["end_probability"] += float(probabilities[64])
                    bucket["end_top1"] += ranked[0] == 64
                    bucket["occupied_probability"] += float(probabilities[revealed].sum()) if revealed else 0
                if size < len(order):
                    categories = ("all", f"revealed_{size}",
                                  f"remaining_{len(order)-size}",
                                  "empty_start" if size == 0 else "partially_completed")
                    if len(order)-size == 1:
                        categories += ("one_remaining",)
                    variants = {"all_65": (), "end_masked": (64,),
                                "end_and_occupied_masked": (64, *revealed)}
                    for variant, excluded in variants.items():
                        metrics = rank_metrics(logits, valid, excluded)
                        for category in categories:
                            bucket = ranked_buckets[(variant, category)]
                            bucket["states"] += 1
                            for key in ("loss", "mass", "mrr", "top1", "top3", "top5", "top10"):
                                bucket[key] += metrics[key]
    complete_end = _finalize_teacher(buckets["complete"])["mean_end_probability"]
    incomplete_end = _finalize_teacher(buckets["incomplete"])["mean_end_probability"]
    report = {"partition": partition, "checkpoint": str(adapter),
              "prepared_dataset_sha256": manifest["prepared_dataset_sha256"],
              "pairs": len(groups[partition]), "states": buckets["all"]["states"],
              "all": _finalize_teacher(buckets["all"]),
              "incomplete": _finalize_teacher(buckets["incomplete"]),
              "completed": _finalize_teacher(buckets["complete"]),
              "by_revealed_count": {key.removeprefix("revealed_"): _finalize_teacher(value)
                                    for key, value in buckets.items() if key.startswith("revealed_")},
              "by_unrevealed_count": {key.removeprefix("unrevealed_"): _finalize_teacher(value)
                                      for key, value in buckets.items() if key.startswith("unrevealed_")},
              "end_prediction_accuracy_completed": _finalize_teacher(buckets["complete"])["top1_valid_accuracy"],
              "premature_end_top1_rate_incomplete": _finalize_teacher(buckets["incomplete"])["end_top1_rate"],
              "incomplete_note_prediction": {
                  variant: {category: _finalize_rank(bucket)
                            for (name, category), bucket in ranked_buckets.items() if name == variant}
                  for variant in ("all_65", "end_masked", "end_and_occupied_masked")},
              "end_classification": {
                  "mean_end_probability_completed": complete_end,
                  "mean_end_probability_incomplete": incomplete_end,
                  "completed_minus_incomplete": complete_end - incomplete_end,
                  **end_classification_metrics(end_examples)},
              "runtime_seconds": time.perf_counter()-started}
    path = Path(output_dir) / f"teacher_forced_{partition}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _cases(rows):
    augmentation = json.loads((AUGMENTED_SESSIONS / "manifest.json").read_text(encoding="utf-8"))
    generated = {item["augmented_filename"]: item for item in augmentation["generated"]}
    cases = []
    for row in rows:
        original = extract_tweeter(_source_path(row, generated))
        condition = remove_target(original, row["target_track_id"])
        cases.append({"row": row, "condition": condition,
                      "reference": set(row["target_positions"]),
                      "loop_ms": loop_ms_for_export(condition)})
    return cases


def calibration_rows(groups):
    rows = groups["validation"]
    if any(row.get("augmentation") for row in rows):
        raise ValueError("density calibration requires original validation pairs only")
    return rows


def _circular_gaps(positions):
    if not positions:
        return []
    ordered = sorted(positions)
    return [b-a for a, b in zip(ordered, ordered[1:])] + [ordered[0]+64-ordered[-1]]


def evaluate_cases(model, tokenizer, device, preset, cases, output_ids, density=1.0,
                   temperature=1.0, seed=415, repetitions=1, native_export=True,
                   logit_caches=None):
    if not cases or type(repetitions) is not int or repetitions < 1:
        raise ValueError("evaluation requires cases and positive repetitions")
    started = time.perf_counter()
    counts, errors, jaccards, durations, note_durations = [], [], [], [], []
    patterns, frequencies, gaps, max_gaps = set(), Counter(), [], []
    failures, per_case = [], []
    empty = max_length = ended = exported = structurally_valid = 0
    caches = logit_caches if logit_caches is not None else [None] * len(cases)
    with tempfile.TemporaryDirectory() as temporary:
        for case_index, case in enumerate(cases):
            case_errors, case_counts, case_jaccards = [], [], []
            for repetition in range(repetitions):
                run_seed = seed + case_index*1000003 + repetition
                try:
                    positions, diagnostics, seconds = generate_positions(
                        model, tokenizer, device, case["condition"], density,
                        temperature, run_seed, output_ids, caches[case_index])
                    structurally_valid += 1
                    reference = case["reference"]
                    actual = set(positions)
                    count_error = len(positions)-len(reference)
                    counts.append(len(positions))
                    case_counts.append(len(positions))
                    errors.append(count_error)
                    case_errors.append(count_error)
                    similarity = (len(actual & reference)/len(actual | reference)
                                  if actual | reference else 1.0)
                    jaccards.append(similarity)
                    case_jaccards.append(similarity)
                    patterns.add(tuple(positions))
                    frequencies.update(positions)
                    circular = _circular_gaps(positions)
                    gaps.extend(circular)
                    if circular:
                        max_gaps.append(max(circular))
                    empty += not positions
                    max_length += len(positions) == 64
                    ended += bool(diagnostics and diagnostics[-1]["selected_class"] == 64)
                    durations.append(seconds)
                    if positions:
                        note_durations.append(seconds/len(positions))
                    if native_export:
                        path = Path(temporary) / f"case_{case_index}_{repetition}.txt"
                        export_checked(case["condition"], positions, preset,
                                       case["loop_ms"], path, case["row"]["target_track_id"])
                        exported += 1
                except (ValueError, RuntimeError, OSError, KeyError) as exc:
                    failures.append({"case": case_index, "repetition": repetition, "error": str(exc)})
            absolute = list(map(abs, case_errors))
            per_case.append({"source": case["row"]["source"],
                             "target_track_id": case["row"].get("target_track_id"),
                             "reference_count": len(case["reference"]),
                             "generated_errors": case_errors,
                             "generated_mean_note_count": statistics.mean(case_counts) if case_counts else None,
                             "generated_median_note_count": statistics.median(case_counts) if case_counts else None,
                             "generated_note_count_stddev": statistics.pstdev(case_counts) if case_counts else None,
                             "generated_note_count_histogram": dict(sorted(Counter(case_counts).items())),
                             "empty_track_rate": case_counts.count(0)/len(case_counts) if case_counts else None,
                             "mean_rhythmic_jaccard": statistics.mean(case_jaccards) if case_jaccards else None,
                             "exact_note_count_accuracy": sum(error == 0 for error in case_errors)/len(case_errors)
                                                          if case_errors else None,
                             "mean_absolute_error": statistics.mean(absolute) if absolute else None,
                             "median_absolute_error": statistics.median(absolute) if absolute else None})
    n = len(cases)*repetitions
    ref_counts = [len(case["reference"]) for case in cases]
    report = {"compositions": len(cases), "repetitions": repetitions,
              "density": density, "temperature": temperature, "seed": seed,
              "structurally_valid_rate": structurally_valid/n,
              "native_export_success_rate": exported/n if native_export else None,
              "natural_end_selection_rate": ended/n,
              "empty_track_rate": empty/n, "maximum_length_track_rate": max_length/n,
              "exact_note_count_accuracy": sum(error == 0 for error in errors)/n,
              "mean_absolute_note_count_error": statistics.mean(map(abs, errors)) if errors else None,
              "median_absolute_note_count_error": statistics.median(map(abs, errors)) if errors else None,
              "per_composition_mean_absolute_error": statistics.mean(
                  item["mean_absolute_error"] for item in per_case if item["mean_absolute_error"] is not None)
                  if all(item["mean_absolute_error"] is not None for item in per_case) else None,
              "per_composition_median_absolute_error": statistics.mean(
                  item["median_absolute_error"] for item in per_case if item["median_absolute_error"] is not None)
                  if all(item["median_absolute_error"] is not None for item in per_case) else None,
              "mean_signed_note_count_error": statistics.mean(errors) if errors else None,
              "median_signed_note_count_error": statistics.median(errors) if errors else None,
              "generated_mean_note_count": statistics.mean(counts) if counts else None,
              "generated_median_note_count": statistics.median(counts) if counts else None,
              "generated_note_count_stddev": statistics.pstdev(counts) if counts else None,
              "generated_note_count_histogram": dict(sorted(Counter(counts).items())),
              "generated_note_count_percentiles": {
                  str(percent): _percentile(counts, percent) for percent in (5, 25, 50, 75, 95)},
              "reference_mean_note_count": statistics.mean(ref_counts),
              "reference_median_note_count": statistics.median(ref_counts),
              "rhythmic_jaccard": statistics.mean(jaccards) if jaccards else None,
              "rhythmic_diversity": len(patterns)/len(counts) if counts else None,
              "generated_position_frequencies_0_to_63": [frequencies[i] for i in range(64)],
              "circular_inter_onset_gap": {**_summary(gaps),
                                           "maximum": max(gaps) if gaps else None},
              "maximum_circular_gap": max(max_gaps) if max_gaps else None,
              "mean_maximum_circular_gap": statistics.mean(max_gaps) if max_gaps else None,
              "percentage_notes_in_final_16_steps":
                  100*sum(frequencies[i] for i in range(48, 64))/sum(frequencies.values())
                  if frequencies else 0.0,
              "percentage_notes_by_16_step_quarter": [
                  100*sum(frequencies[i] for i in range(start, start+16))/sum(frequencies.values())
                  if frequencies else 0.0 for start in (0, 16, 32, 48)],
              "average_inference_seconds_per_note": statistics.mean(note_durations) if note_durations else None,
              "average_inference_seconds_per_track": statistics.mean(durations) if durations else None,
              "median_inference_seconds_per_track": statistics.median(durations) if durations else None,
              "runtime_seconds": time.perf_counter()-started,
              "per_composition": per_case, "failures": failures}
    return report


def free_running(output_dir=OUTPUT, partition="test", density=1.0, temperature=1.0,
                 seed=415, repetitions=None, cpu=False, checkpoint="best",
                 density_source=None):
    if partition not in ("validation", "validation20", "test"):
        raise ValueError("free-running evaluation requires a held-out split")
    repetitions = (100 if partition == "test" else 1) if repetitions is None else repetitions
    started = time.perf_counter()
    model, tokenizer, device, preset, adapter, manifest, groups = load_inference(output_dir, checkpoint, cpu)
    if density_source:
        if partition != "test" or density_source not in ("mean", "median", "mae"):
            raise ValueError("frozen calibrated densities apply only to final test evaluation")
        calibration = json.loads((Path(output_dir) / "density_calibration.json").read_text(encoding="utf-8"))
        if (calibration["prepared_dataset_sha256"] != manifest["prepared_dataset_sha256"] or
                calibration["adapter_sha256"] != hashlib.sha256(
                    (adapter / "adapter_model.safetensors").read_bytes()).hexdigest()):
            raise ValueError("calibration belongs to another dataset or checkpoint")
        density = calibration["optimal"][density_source]["density"]
    cases = _cases(groups[partition])
    report = evaluate_cases(model, tokenizer, device, preset, cases,
                            manifest["output_token_ids"], density, temperature,
                            seed, repetitions)
    report.update({"partition": partition, "checkpoint": str(adapter),
                   "density_source": density_source or "explicit",
                   "prepared_dataset_sha256": manifest["prepared_dataset_sha256"],
                   "total_runtime_seconds": time.perf_counter()-started})
    suffix = density_source or str(density).replace(".", "p")
    path = Path(output_dir) / f"free_running_{partition}_{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if partition == "test":
        plot_test_distributions(output_dir)
    return report


def plot_test_distributions(output_dir):
    """Compare the four frozen test densities only when all reports match."""
    root = Path(output_dir)
    names = ("1p0", "mean", "median", "mae")
    paths = [root / f"free_running_test_{name}.json" for name in names]
    if not all(path.is_file() for path in paths):
        return None
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    identity = lambda item: (item["checkpoint"], item["prepared_dataset_sha256"],
                             item["seed"], item["repetitions"], item["temperature"])
    if any(identity(item) != identity(reports[0]) for item in reports[1:]):
        raise ValueError("test density reports use different checkpoints, data, seeds, or repetitions")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, report in zip(names, reports):
        hist = {int(key): value for key, value in report["generated_note_count_histogram"].items()}
        x = sorted(hist)
        ax.plot(x, [hist[count] for count in x], marker="o",
                label=f"{name} (density {report['density']:.3g})")
    ax.set_xlabel("Generated notes per track")
    ax.set_ylabel("Frequency across test generations")
    ax.legend()
    fig.tight_layout()
    path = root / "test_note_count_distributions.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def select_optima(sweep):
    """Aggregate targets break ties by lower MAE, then smaller density."""
    metrics = {
        "mean": lambda r: abs(r["generated_mean_note_count"]-r["reference_mean_note_count"]),
        "median": lambda r: abs(r["generated_median_note_count"]-r["reference_median_note_count"]),
        "mae": lambda r: r["per_composition_mean_absolute_error"],
        "median_ae": lambda r: r["per_composition_median_absolute_error"],
        "exact": lambda r: -r["exact_note_count_accuracy"]}
    return {name: min(sweep, key=lambda r: (score(r), r["mean_absolute_note_count_error"],
                                              r["density"])) for name, score in metrics.items()}


def calibrate_density(output_dir=OUTPUT, densities=DEFAULT_GRID, repetitions=20,
                      temperature=1.0, seed=415, cpu=False, checkpoint="best"):
    if len(set(densities)) < 2 or any(not math.isfinite(value) or value <= 0 for value in densities):
        raise ValueError("calibration grid needs at least two distinct positive finite densities")
    started = time.perf_counter()
    model, tokenizer, device, preset, adapter, manifest, groups = load_inference(output_dir, checkpoint, cpu)
    cases = _cases(calibration_rows(groups))  # Never inspect test during calibration.
    caches = [{} for _ in cases]
    results = {}
    def measure(value):
        if value not in results:
            result = evaluate_cases(model, tokenizer, device, preset, cases,
                                            manifest["output_token_ids"], value,
                                            temperature, seed, repetitions,
                                            native_export=False, logit_caches=caches)
            if result["failures"]:
                raise ValueError(f"density {value} had {len(result['failures'])} failed generations")
            results[value] = result
    for value in sorted(set(densities)):
        measure(float(value))
    for _ in range(2):
        ordered = sorted(results)
        optima = select_optima(list(results.values()))
        proposed = set()
        for report in optima.values():
            value = report["density"]
            index = ordered.index(value)
            if index == 0:
                proposed.add(value/2)
            else:
                proposed.add(math.sqrt(value*ordered[index-1]))
            if index == len(ordered)-1:
                proposed.add(value*2)
            else:
                proposed.add(math.sqrt(value*ordered[index+1]))
        for value in sorted(proposed):
            measure(value)
    sweep = [results[value] for value in sorted(results)]
    optimal = {name: {"density": result["density"],
                      "generated_mean_note_count": result["generated_mean_note_count"],
                      "generated_median_note_count": result["generated_median_note_count"],
                      "mean_absolute_note_count_error": result["mean_absolute_note_count_error"],
                      "per_composition_mean_absolute_error": result["per_composition_mean_absolute_error"],
                      "per_composition_median_absolute_error": result["per_composition_median_absolute_error"],
                      "exact_note_count_accuracy": result["exact_note_count_accuracy"]}
               for name, result in select_optima(sweep).items()}
    root = Path(output_dir)
    report = {"partition": "validation", "original_compositions": len(cases),
              "repetitions": repetitions, "seed": seed, "temperature": temperature,
              "checkpoint": str(adapter),
              "adapter_sha256": hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
              "prepared_dataset_sha256": manifest["prepared_dataset_sha256"],
              "tie_breaking": "lower mean absolute count error, then smaller density",
              "optimal": optimal, "tested_densities": sweep,
              "runtime_seconds": time.perf_counter()-started}
    (root / "density_calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    columns = ("density", "generated_mean_note_count", "generated_median_note_count",
               "reference_mean_note_count", "reference_median_note_count",
               "mean_absolute_note_count_error", "median_absolute_note_count_error",
               "exact_note_count_accuracy", "rhythmic_jaccard", "runtime_seconds")
    with (root / "density_sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: item[key] for key in columns} for item in sweep)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [item["density"] for item in sweep]
    def plot(name, series, reference=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, values in series.items():
            ax.plot(x, values, marker="o", label=label)
        if reference:
            for label, value in reference.items():
                ax.axhline(value, linestyle="--", label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Density multiplier")
        ax.set_ylabel(name)
        ax.legend()
        fig.tight_layout()
        fig.savefig(root / (name.lower().replace(" ", "_") + ".png"))
        plt.close(fig)
    plot("Note count", {"Generated mean": [r["generated_mean_note_count"] for r in sweep],
                        "Generated median": [r["generated_median_note_count"] for r in sweep]},
         {"Reference mean": sweep[0]["reference_mean_note_count"],
          "Reference median": sweep[0]["reference_median_note_count"]})
    plot("Mean absolute note count error",
         {"MAE": [r["mean_absolute_note_count_error"] for r in sweep]})
    plot("Rhythmic Jaccard", {"Jaccard": [r["rhythmic_jaccard"] for r in sweep]})
    report["runtime_seconds"] = time.perf_counter()-started
    (root / "density_calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"optimal": optimal, "densities_tested": len(sweep),
            "runtime_seconds": report["runtime_seconds"],
            "report": str(root / "density_calibration.json")}

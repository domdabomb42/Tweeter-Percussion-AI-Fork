"""V6 unit and tiny smoke tests; no tokenizer or full model training."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from percussion_generation_v4ea import VERSION
from percussion_generation_v4ea.music import encode_input
from percussion_generation_v4ea.one_note import (
    OUTPUT_TOKENS, adjusted_logits, generate_positions, output_token_ids,
    factorized_losses, prompt_for_composition, prompt_from_base, reveal_order, set_mass_loss,
    target_classes, validate_positions)
from percussion_generation_v4ea.evaluation import (calibration_rows, end_classification_metrics,
    evaluate_cases, plot_test_distributions, rank_metrics, select_optima, teacher_forced)
from percussion_generation_v4ea.trainer import (end_phases, full_sequence_loss,
    is_end_state, sample_partial, validation_loss)


class TinyTokenizer:
    def __init__(self):
        self.tokens = {token: index for index, token in enumerate(OUTPUT_TOKENS)}
    def encode(self, text, add_special_tokens=False):
        if text in self.tokens:
            return [self.tokens[text]]
        return [ord(character)+100 for character in text]


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.class_logits = torch.nn.Parameter(torch.zeros(65))
    def forward(self, input_ids, **_kwargs):
        logits = torch.full((1, input_ids.shape[-1], 300), -30.0)
        logits[:, :, :65] = self.class_logits
        return SimpleNamespace(logits=logits)


class OneNoteTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = TinyTokenizer()
        self.composition = SimpleNamespace(tracks=[])
        self.base = encode_input(self.composition)

    def test_exactly_65_single_token_outputs(self):
        ids = output_token_ids(self.tokenizer)
        self.assertEqual(len(ids), 65)
        self.assertEqual(len(set(ids)), 65)
        self.assertEqual(OUTPUT_TOKENS[0], "[POS_0]")
        self.assertEqual(OUTPUT_TOKENS[-1], "[END]")

    def test_set_mass_ignores_distribution_within_valid_set(self):
        first = torch.zeros(65)
        first[0], first[4] = math.log(.8), math.log(.2)
        second = torch.zeros(65)
        second[0], second[4] = math.log(.2), math.log(.8)
        self.assertAlmostEqual(float(set_mass_loss(first, [0, 4])),
                               float(set_mass_loss(second, [0, 4])), places=6)
        first[64] = 9
        self.assertGreater(float(set_mass_loss(first, [0, 4])),
                           float(set_mass_loss(second, [0, 4])))

    def test_completed_state_has_only_end_target(self):
        self.assertEqual(target_classes([0, 4], [4, 0]), [64])
        self.assertEqual(target_classes([0, 4], [4]), [0])
        logits = torch.zeros(65)
        logits[64] = 8
        self.assertLess(float(set_mass_loss(logits, [64])), 0.03)
        self.assertGreater(float(set_mass_loss(logits, [0])), 8)

    def test_prompt_contains_only_conditioning_and_revealed_notes(self):
        prompt = prompt_for_composition(self.composition, [4, 0])
        self.assertIn("PERCUSSION_SO_FAR=[0,4]", prompt)
        self.assertNotIn("RHYTHM_TARGET", prompt)
        self.assertNotIn("REMAINING", prompt)
        self.assertNotIn("[POS_", prompt)
        self.assertEqual(prompt_from_base(self.base, [0, 4]), prompt)
        self.assertNotIn("[0,4]", prompt_for_composition(self.composition, []))

    def test_reveal_order_is_reproducible_and_targets_stay_hidden(self):
        row = {"source": "example", "target_track_id": 2, "target_positions": [0, 4, 8, 12, 16]}
        first = reveal_order(row, 415)
        self.assertEqual(first, reveal_order(row, 415))
        self.assertEqual(sorted(first), row["target_positions"])
        self.assertNotEqual(first, reveal_order(row, 416))
        with self.assertRaises(ValueError):
            target_classes(row["target_positions"], [3])
        with self.assertRaises(ValueError):
            validate_positions([4, 4])

    def test_coverage_sampler_resumes_without_repeating_states(self):
        from percussion_generation_v4ea.coverage_sampler import draw, new_sampler
        import copy
        state = new_sampler(8, 415)
        first = draw(state, 3)
        restored = copy.deepcopy(state)
        remaining = draw(restored, 5)
        self.assertEqual(len(set(first + remaining)), 8)
        self.assertEqual(remaining, draw(state, 5))

    def test_random_incomplete_state_repeats_after_rng_restore(self):
        import random
        row = {"base_input": self.base, "target_positions": [0, 4, 8],
               "state_kind": "incomplete", "_tokenizer": self.tokenizer,
               "_output_ids": list(range(65))}
        revealed = []
        def fake_logits(_model, _tokenizer, _device, _base, partial, _ids):
            revealed.append(tuple(sorted(partial)))
            return torch.zeros(65)
        state = random.getstate()
        try:
            with patch("percussion_generation_v4ea.trainer.state_logits", side_effect=fake_logits):
                random.seed(984)
                before = random.getstate()
                full_sequence_loss(None, row, "cpu")
                random.setstate(before)
                full_sequence_loss(None, row, "cpu")
        finally:
            random.setstate(state)
        self.assertEqual(revealed[0], revealed[1])

    def test_training_plan_balances_end_and_incomplete_states(self):
        from percussion_generation_v4ea import MODEL_ID, MODEL_REVISION
        from percussion_generation_v4ea.one_note import SCHEMA_HASH
        from percussion_generation_v4ea.trainer import train
        rows = [{"source": "one", "target_track_id": 1, "target_positions": [0]},
                {"source": "two", "target_track_id": 2, "target_positions": [0, 4, 8]}]
        groups = {"train": rows, "validation": rows[:1], "validation20": rows[:1]}
        manifest = {"version": VERSION, "model_id": MODEL_ID, "revision": MODEL_REVISION,
                    "tokenizer_sha256": "x", "prepared_dataset_sha256": "y",
                    "codec_schema_sha256": SCHEMA_HASH,
                    "preset_catalog_sha256": "p", "fixed_preset_sha256": "f"}
        with TemporaryDirectory() as directory, \
             patch("percussion_generation_v4ea.trainer.verify_dataset", return_value=(manifest, groups)), \
             patch("percussion_generation_v4ea.trainer.fingerprints", return_value={}), \
             patch("percussion_generation_v4ea.trainer._validate_pool"):
            plan = train(directory, dataset_passes=1, examples_per_epoch=2,
                         dry_run=True)
        self.assertEqual(plan["conditioning_pairs"], 2)
        self.assertEqual(plan["train_pool"], 2)
        self.assertEqual(plan["end_fraction_per_complete_pass"], .125)
        self.assertEqual(plan["total_example_presentations"], 2)

    def test_default_end_schedule_is_exact_and_pair_balanced(self):
        phases = end_phases(2688, 415)
        self.assertEqual(len(phases), 2688)
        for pass_index in range(8):
            self.assertEqual(sum(is_end_state(index, pass_index, .125, phases)
                                 for index in range(2688)), 336)
        self.assertTrue(all(sum(is_end_state(index, pass_index, .125, phases)
                                for pass_index in range(8)) == 1 for index in range(2688)))

    def test_partial_states_change_without_repeating_until_exhaustion(self):
        import random
        original_state = random.getstate()
        try:
            random.seed(415)
            seen = set()
            states = [sample_partial([0, 4, 8], seen) for _ in range(7)]
            self.assertEqual(len(seen), 7)  # 2^3 - 1 incomplete subsets
            self.assertTrue(all(not repeated for _, repeated in states))
            self.assertTrue(sample_partial([0, 4, 8], seen)[1])
            random.seed(415)
            seen_again = set()
            self.assertEqual(states, [sample_partial([0, 4, 8], seen_again)
                                      for _ in range(7)])
        finally:
            random.setstate(original_state)

    def test_sampler_and_partial_history_restore_together(self):
        import copy
        import random
        from percussion_generation_v4ea.coverage_sampler import draw, new_sampler
        state = new_sampler(8, 415)
        first = draw(state, 3)
        seen = {first[0]: set()}
        random.seed(123)
        sample_partial([0, 4, 8], seen[first[0]])
        saved = (copy.deepcopy(state), copy.deepcopy(seen), random.getstate())
        expected_order = draw(state, 5)
        expected_partial = sample_partial([0, 4, 8], seen[first[0]])
        restored_state, restored_seen, restored_rng = saved
        random.setstate(restored_rng)
        self.assertEqual(draw(restored_state, 5), expected_order)
        self.assertEqual(sample_partial([0, 4, 8], restored_seen[first[0]]), expected_partial)

    def test_factorized_note_and_stop_targets(self):
        logits = torch.zeros(65)
        incomplete = factorized_losses(logits, [0, 4])
        complete = factorized_losses(logits, [64])
        self.assertAlmostEqual(float(incomplete["note"]), math.log(32), places=5)
        self.assertFalse(incomplete["complete"])
        self.assertTrue(complete["complete"])
        self.assertEqual(float(complete["note"]), 0.0)
        self.assertAlmostEqual(float(incomplete["total"]),
                               float(incomplete["note"] + incomplete["stop"]))
        high_end = logits.clone()
        high_end[64] = 10
        self.assertAlmostEqual(float(factorized_losses(high_end, [0, 4])["note"]),
                               float(incomplete["note"]))
        self.assertGreater(float(factorized_losses(high_end, [0, 4])["stop"]),
                           float(incomplete["stop"]))
        self.assertLess(float(factorized_losses(high_end, [64])["stop"]),
                        float(complete["stop"]))
        half = factorized_losses(logits, [0, 4], stop_loss_weight=.5)
        self.assertAlmostEqual(float(half["total"]),
                               float(half["note"] + .5*half["stop"]))

    def test_teacher_masks_separate_rhythm_from_end_and_occupied(self):
        logits = torch.zeros(65)
        logits[64], logits[0], logits[4] = 8, 7, 6
        original = rank_metrics(logits, [4])
        no_end = rank_metrics(logits, [4], [64])
        no_end_or_occupied = rank_metrics(logits, [4], [64, 0])
        self.assertFalse(original["top1"])
        self.assertFalse(no_end["top1"])
        self.assertTrue(no_end_or_occupied["top1"])
        self.assertGreater(no_end["mass"], original["mass"])
        self.assertGreater(no_end_or_occupied["mass"], no_end["mass"])
        metrics = end_classification_metrics([(.9, True), (.8, True),
                                              (.2, False), (.1, False)])
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)
        self.assertEqual(metrics["balanced_accuracy_at_0p5"], 1.0)

    def test_teacher_report_includes_three_prediction_views(self):
        row = {"source": "tiny", "target_track_id": 1,
               "target_positions": [0, 4], "base_input": self.base}
        groups = {"validation": [row]}
        manifest = {"output_token_ids": list(range(65)),
                    "prepared_dataset_sha256": "tiny"}
        model = TinyModel()
        with TemporaryDirectory() as directory, \
             patch("percussion_generation_v4ea.evaluation.load_inference",
                   return_value=(model, self.tokenizer, "cpu", None,
                                 Path(directory), manifest, groups)):
            report = teacher_forced(directory)
        self.assertEqual(report["states"], 3)
        self.assertEqual(set(report["incomplete_note_prediction"]),
                         {"all_65", "end_masked", "end_and_occupied_masked"})
        for view in report["incomplete_note_prediction"].values():
            self.assertEqual(view["all"]["states"], 2)
            self.assertIn("top10_valid_accuracy", view["all"])
            self.assertIn("one_remaining", view)
        self.assertIn("auroc", report["end_classification"])

    def test_same_repetition_seeds_are_used_across_densities(self):
        case = {"row": {"source": "tiny"}, "condition": self.composition,
                "reference": {0, 4}, "loop_ms": 1000}
        observed = []
        def fake_generate(_model, _tokenizer, _device, _composition,
                          density, _temperature, seed, _output_ids, _cache):
            observed.append((density, seed))
            return [0], [{"selected_class": 64}], .01
        with patch("percussion_generation_v4ea.evaluation.generate_positions",
                   side_effect=fake_generate):
            for density in (1.0, 2.0):
                evaluate_cases(None, None, "cpu", None, [case], list(range(65)),
                               density=density, repetitions=4, seed=415,
                               native_export=False)
        self.assertEqual([seed for density, seed in observed if density == 1],
                         [seed for density, seed in observed if density == 2])

    def test_four_matching_test_reports_produce_distribution_plot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index, name in enumerate(("1p0", "mean", "median", "mae")):
                report = {"checkpoint": "same", "prepared_dataset_sha256": "same",
                          "seed": 415, "repetitions": 100, "temperature": 1.0,
                          "density": index + 1,
                          "generated_note_count_histogram": {"0": 1, "4": 2}}
                (root / f"free_running_test_{name}.json").write_text(json.dumps(report))
            plot = plot_test_distributions(root)
            self.assertTrue(plot.is_file())
            report["seed"] = 416
            (root / "free_running_test_mae.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                plot_test_distributions(root)

    def test_calibration_cannot_read_test_or_augmented_validation(self):
        original = {"source": "validation", "augmentation": None}
        groups = {"validation": [original], "test": [{"source": "test"}]}
        self.assertEqual(calibration_rows(groups), [original])
        with self.assertRaises(ValueError):
            calibration_rows({"validation": [{"augmentation": {"file": "shift"}}]})

    def test_source_split_and_parent_grouping(self):
        from percussion_generation_v4ea.pipeline import pair_from_session, source_groups
        from percussion_generation_v3.lossless_dataset import _source_path
        from custom_extractor import extract_tweeter
        _, groups, sources, generated, _ = source_groups()
        self.assertFalse(set(sources["train"]) & set(sources["validation"]))
        self.assertFalse(set(sources["train"]) & set(sources["test"]))
        train_sources = {row["source"] for row in groups["train"]}
        for row in groups["train"]:
            if row.get("augmentation"):
                self.assertIn(row["source"], train_sources)
                self.assertEqual(generated[row["augmentation"]["file"]]["original_session"],
                                 row["source"])
        row = next(item for item in groups["train"] if not item.get("augmentation"))
        pair = pair_from_session(row, generated)
        original = extract_tweeter(_source_path(row, generated))
        encoded = json.loads(pair["base_input"])
        self.assertEqual(len(encoded), 2)  # No target-count field from V5.
        self.assertEqual(len(encoded[1]), len(original.tracks)-1)
        self.assertNotIn("RHYTHM_TARGET", pair["base_input"])

    def test_v5_tokenizer_and_adapter_identity_rejected(self):
        from percussion_generation_v4ea.pipeline import load_new_tokenizer
        from percussion_generation_v4ea.inference import selected_adapter
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokenizer_identity.json").write_text(json.dumps({
                "version": "v5-countdown-positions-v1", "model_id": "x",
                "revision": "x", "codec_schema_sha256": "x"}))
            with self.assertRaises(ValueError):
                load_new_tokenizer(root)
            adapter = root / "checkpoints/rhythm_coverage_v2/best_adapter"
            adapter.mkdir(parents=True)
            (adapter / "experiment_metadata.json").write_text(json.dumps({
                "version": "v5-countdown-positions-v1"}))
            manifest = {"tokenizer_sha256": "x", "prepared_dataset_sha256": "x",
                        "codec_schema_sha256": "x", "fixed_preset_sha256": "x",
                        "preset_catalog_sha256": "x"}
            with patch("percussion_generation_v4ea.inference.verify_dataset",
                       return_value=(manifest, {})):
                with self.assertRaisesRegex(ValueError, "version"):
                    selected_adapter(root)

    def test_density_changes_only_end_odds(self):
        logits = torch.arange(65, dtype=torch.float)
        base, p, same = adjusted_logits(logits, [2], 1.0)
        sparse, _, high_end = adjusted_logits(logits, [2], .5)
        dense, _, low_end = adjusted_logits(logits, [2], 2.0)
        self.assertAlmostEqual(p, same)
        self.assertLess(low_end, p)
        self.assertGreater(high_end, p)
        self.assertEqual(float(base[0]-base[1]), float(dense[0]-dense[1]))
        self.assertTrue(torch.isneginf(dense[2]))
        with self.assertRaises(ValueError):
            adjusted_logits(logits, density=0)

    def test_sampling_can_end_empty_and_cannot_repeat_positions(self):
        model = TinyModel()
        with torch.no_grad():
            model.class_logits[64] = 25
        positions, trace, _ = generate_positions(model, self.tokenizer, "cpu",
                                                 self.composition, seed=2)
        self.assertEqual(positions, [])
        self.assertEqual(trace[-1]["selected_class"], 64)
        with patch("percussion_generation_v4ea.one_note.state_logits",
                   return_value=torch.zeros(65)):
            positions, trace, _ = generate_positions(model, self.tokenizer, "cpu",
                                                     self.composition, density=1e12, seed=3)
        self.assertEqual(len(positions), len(set(positions)))
        self.assertLessEqual(len(positions), 64)
        self.assertEqual(trace[-1]["selected_class"], 64)

    def test_synthetic_calibration_selects_separate_optima(self):
        rows = []
        for density, mean, median, mae in ((.5, 8, 5, 3), (1, 9, 7, 2), (2, 10, 8, 4)):
            rows.append({"density": density, "generated_mean_note_count": mean,
                         "reference_mean_note_count": 10,
                         "generated_median_note_count": median,
                         "reference_median_note_count": 7,
                         "mean_absolute_note_count_error": mae,
                         "median_absolute_note_count_error": mae,
                         "per_composition_mean_absolute_error": mae,
                         "per_composition_median_absolute_error": mae,
                         "exact_note_count_accuracy": .2})
        best = select_optima(rows)
        self.assertEqual(best["mean"]["density"], 2)
        self.assertEqual(best["median"]["density"], 1)

    def test_tiny_train_and_free_evaluation_smoke(self):
        model = TinyModel()
        row = {"base_input": self.base, "target_positions": [0, 4],
               "state_kind": "incomplete", "_tokenizer": self.tokenizer,
               "_output_ids": list(range(65)), "target_loss_tokens": 1}
        optimizer = torch.optim.AdamW(model.parameters(), lr=.1)
        initial = float(full_sequence_loss(model, {**row, "revealed": []}, "cpu"))
        for _ in range(4):
            optimizer.zero_grad()
            loss = full_sequence_loss(model, {**row, "revealed": []}, "cpu")
            loss.backward()
            optimizer.step()
        self.assertLess(float(full_sequence_loss(model, {**row, "revealed": []}, "cpu")), initial)
        with torch.no_grad():
            model.class_logits[64] = 25
        case = {"row": {"source": "tiny"}, "condition": self.composition,
                "reference": {0, 4}, "loop_ms": 1000}
        report = evaluate_cases(model, self.tokenizer, "cpu", None, [case], list(range(65)),
                                repetitions=1, native_export=False)
        self.assertEqual(report["empty_track_rate"], 1)
        self.assertEqual(report["generated_mean_note_count"], 0)
        self.assertEqual(report["generated_note_count_histogram"], {0: 1})
        self.assertEqual(report["per_composition"][0]["empty_track_rate"], 1)
        self.assertEqual(report["percentage_notes_by_16_step_quarter"], [0.0]*4)
        self.assertGreaterEqual(report["runtime_seconds"], 0)

    def test_native_export_accepts_empty_generated_track(self):
        from percussion_generation_v4ea.inference import export_checked
        from percussion_generation_v4ea.pipeline import source_groups
        from percussion_generation_v3.evaluation import remove_target
        from percussion_generation_v3.lossless_dataset import _source_path
        from custom_extractor import extract_tweeter
        source, groups, _, generated, _ = source_groups()
        row = groups["test"][0]
        original = extract_tweeter(_source_path(row, generated))
        condition = remove_target(original, row["target_track_id"])
        from percussion_generation_v4ea import MODEL_ROOT
        preset = json.loads((MODEL_ROOT / "V3/output/fixed_preset.json").read_text())
        with TemporaryDirectory() as directory:
            track, _ = export_checked(condition, [], preset,
                                      original.track(row["target_track_id"])["timing"]["loop_ms"],
                                      Path(directory) / "empty.txt", row["target_track_id"])
        self.assertEqual(track["notes"], [])

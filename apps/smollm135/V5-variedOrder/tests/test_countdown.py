"""Small V5 countdown tests; no model weights or tokenizer training required."""
from types import SimpleNamespace
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from percussion_generation_v4ea.countdown_decode import CountdownStream, generate_countdown
from percussion_generation_v4ea.target_format import (
    COUNTDOWN_TOKENS, add_countdowns, countdown_token_ids, decode, encode,
    strip_countdowns)
from percussion_generation_v4ea.trainer import full_sequence_loss
from percussion_generation_v4ea.music import encode_target
from percussion_generation_v4ea.plugin_preference import completion_logprob
from percussion_generation_v4ea.plugin_generation import GenerationService, decode_sample


class TinyTokenizer:
    eos_token_id = 1

    def __init__(self):
        characters = "".join(chr(index) for index in range(32, 127)) + "\n"
        self.to_id = {char: index+2 for index, char in enumerate(dict.fromkeys(characters))}
        self.to_id.update({token: index+100 for index, token in enumerate(COUNTDOWN_TOKENS)})
        self.to_id["[END_RHYTHM]"] = 180
        self.to_id["[END_MUSIC]"] = 181
        self.from_id = {value: key for key, value in self.to_id.items()}
        self.from_id[self.eos_token_id] = "<eos>"
        self.special = sorted((token for token in self.to_id if token.startswith("[")),
                              key=len, reverse=True)

    def __len__(self):
        return max(self.from_id)+1

    def encode(self, text, add_special_tokens=False):
        result = []
        while text:
            special = next((token for token in self.special if text.startswith(token)), None)
            if special:
                result.append(self.to_id[special])
                text = text[len(special):]
            else:
                result.append(self.to_id[text[0]])
                text = text[1:]
        return result

    def decode(self, ids, **_kwargs):
        return "".join(self.from_id.get(index, "") for index in ids)


class PlannedModel:
    def __init__(self, tokenizer, text):
        self.tokens = tokenizer.encode(text) + [tokenizer.eos_token_id]
        self.vocabulary = len(tokenizer)
        self.calls = []

    def __call__(self, input_ids, past_key_values=None, **_kwargs):
        import torch
        self.calls.append((input_ids.shape[-1], past_key_values))
        index = len(self.calls)-1
        logits = torch.full((1, 1, self.vocabulary), -100.0)
        logits[0, 0, self.tokens[index]] = 10.0
        return SimpleNamespace(logits=logits,
                               past_key_values=(past_key_values or 0)+input_ids.shape[-1])


class CountdownTests(unittest.TestCase):
    def test_positions_round_trip_and_countdown_placement(self):
        track = {"notes": [{"step": 0}, {"step": 4}, {"step": 63}]}
        target = encode(track, "positions-v1")
        self.assertEqual(target,
                         "[REMAINING_3]0 [REMAINING_2]4 [REMAINING_1]63\n"
                         "[REMAINING_0][END_RHYTHM]")
        self.assertEqual(strip_countdowns(target), "0 4 63\n[END_RHYTHM]")
        self.assertEqual(decode(target, 3, "positions-v1"), [0, 4, 63])
        with self.assertRaises(ValueError):
            decode(target.replace("[REMAINING_2]", "[REMAINING_3]"), 3, "positions-v1")

    def test_musical_round_trip_and_note_boundaries(self):
        track = {"instrument": {"name": "Kick"}, "timing": {
            "loop_ms": 1000, "note_duration_ms": 200, "transposition_semitones": 0},
            "notes": [{"step": 0, "pitch": 55}, {"step": 12, "pitch": 55}]}
        target = encode(track, "musical-v2")
        original = encode_target(track) + "\n[END_MUSIC]"
        self.assertEqual(strip_countdowns(target), original)
        self.assertEqual([note["step"] for note in decode(target, 2, "musical-v2")["notes"]],
                         [0, 12])
        stream = CountdownStream(2, "musical-v2")
        rebuilt = ""
        for char in original:
            marker = stream.feed(char)
            rebuilt += char + (marker or "")
        self.assertEqual(rebuilt, target)

    def test_incremental_musical_note_boundaries(self):
        import torch
        tokenizer = TinyTokenizer()
        track = {"instrument": {"name": "Kick"}, "timing": {
            "loop_ms": 1000, "note_duration_ms": 200, "transposition_semitones": 0},
            "notes": [{"step": 0, "pitch": 55}, {"step": 12, "pitch": 55}]}
        original = encode_target(track) + "\n[END_MUSIC]"
        planned = PlannedModel(tokenizer, original)
        target, trace, _ = generate_countdown(
            SimpleNamespace(peft_model=planned), tokenizer, torch.device("cpu"),
            [2, 3], 2, target_format="musical-v2", constrained=True,
            max_new_tokens=len(original)+5)
        self.assertEqual(target, encode(track, "musical-v2"))
        self.assertEqual(trace["completed_notes"], 2)

    def test_token_ids_are_distinct_and_single(self):
        tokenizer = TinyTokenizer()
        ids = countdown_token_ids(tokenizer)
        self.assertEqual(len(ids), 65)
        self.assertEqual(len(set(ids)), 65)
        self.assertTrue(all(tokenizer.encode(token) == [ids[index]]
                            for index, token in enumerate(COUNTDOWN_TOKENS)))

    def test_teacher_forcing_masks_only_countdowns(self):
        import torch
        tokenizer = TinyTokenizer()
        target = tokenizer.encode("[REMAINING_2]0 [REMAINING_1]4\n"
                                  "[REMAINING_0][END_RHYTHM]") + [tokenizer.eos_token_id]
        marker_ids = set(countdown_token_ids(tokenizer))
        labels = [-100 if item in marker_ids else item for item in target]
        class Model:
            def __call__(self, input_ids, labels, **_kwargs):
                self.labels = labels[0].tolist()
                return SimpleNamespace(loss=torch.tensor(1.0))
        model = Model()
        row = {"prefix_ids": [2, 3], "target_ids": target,
               "target_label_ids": labels,
               "target_loss_tokens": sum(item != -100 for item in labels)}
        self.assertEqual(float(full_sequence_loss(model, row, "cpu")), 1.0)
        self.assertEqual(model.labels, [-100, -100] + labels)
        self.assertEqual(model.labels[-1], tokenizer.eos_token_id)

    def test_incremental_generation_inserts_markers_and_reuses_cache(self):
        import torch
        tokenizer = TinyTokenizer()
        planned = PlannedModel(tokenizer, "0 4\n[END_RHYTHM]")
        target, trace, _ = generate_countdown(
            SimpleNamespace(peft_model=planned), tokenizer, torch.device("cpu"),
            [2, 3], 2, constrained=True, max_new_tokens=50)
        self.assertEqual(decode(target, 2, "positions-v1"), [0, 4])
        self.assertEqual(trace["inserted_countdowns"], 3)
        self.assertFalse(trace["premature_termination"])
        self.assertIsNone(planned.calls[0][1])
        self.assertTrue(all(previous is not None for _, previous in planned.calls[1:]))
        self.assertTrue(all(length <= 2 for length, _ in planned.calls[1:]))

    def test_constrained_boundaries_reject_early_end_and_extra_note(self):
        early = CountdownStream(2, "positions-v1")
        with self.assertRaises(ValueError):
            early.feed("0\n", constrained=True)
        stream = CountdownStream(2, "positions-v1")
        self.assertEqual(stream.feed("0 ", constrained=True), "[REMAINING_1]")
        self.assertEqual(stream.feed("4\n", constrained=True), "[REMAINING_0]")
        self.assertIsNone(stream.feed("[END_RHYTHM]", constrained=True))
        self.assertTrue(stream.ended)
        excess = CountdownStream(1, "positions-v1")
        with self.assertRaises(ValueError):
            excess.feed("0 ", constrained=True)

    def test_greedy_allows_short_and_excess_counts(self):
        import torch
        tokenizer = TinyTokenizer()
        for requested, text, expected_count, premature, excess in (
                (3, "0\n[END_RHYTHM]", 1, True, False),
                (1, "0 4\n[END_RHYTHM]", 2, False, True)):
            model = SimpleNamespace(peft_model=PlannedModel(tokenizer, text))
            target, trace, _ = generate_countdown(
                model, tokenizer, torch.device("cpu"), [2, 3], requested,
                constrained=False, max_new_tokens=50)
            self.assertEqual(len(decode(target, requested, "positions-v1",
                                        enforce_count=False)), expected_count)
            self.assertEqual(trace["premature_termination"], premature)
            self.assertEqual(trace["excess_notes"], excess)

    def test_stochastic_feedback_uses_same_injected_format(self):
        import torch
        tokenizer = TinyTokenizer()
        planned = PlannedModel(tokenizer, "0 4\n[END_RHYTHM]")
        target, trace, _, completion = generate_countdown(
            SimpleNamespace(peft_model=planned), tokenizer, torch.device("cpu"),
            [2, 3], 2, constrained=True, do_sample=True, temperature=.8,
            top_p=.95, max_new_tokens=50, return_completion=True)
        self.assertEqual(decode(target, 2, "positions-v1"), [0, 4])
        self.assertEqual(tokenizer.decode(completion[:-1]), target)
        self.assertEqual(trace["inserted_countdowns"], 3)

    def test_feedback_decoder_uses_countdown_completion(self):
        import torch
        tokenizer = TinyTokenizer()
        model = SimpleNamespace(peft_model=PlannedModel(
            tokenizer, "0 4\n[END_RHYTHM]"))
        positions, completion, _ = decode_sample(
            model, tokenizer, torch.device("cpu"), [2, 3], 2, 415)
        self.assertEqual(positions, [0, 4])
        self.assertEqual(tokenizer.decode(completion[:-1]),
                         add_countdowns("0 4\n[END_RHYTHM]", 2, "positions-v1"))

    def test_feedback_decoder_uses_seeded_constrained_sampling(self):
        import torch
        tokenizer = TinyTokenizer()
        target = add_countdowns("0 4\n[END_RHYTHM]", 2, "positions-v1")
        completion = tokenizer.encode(target) + [tokenizer.eos_token_id]
        with patch("percussion_generation_v4ea.plugin_generation.generate_countdown",
                   return_value=(target, {}, .1, completion)) as generate:
            positions, ids, _ = decode_sample(None, tokenizer, torch.device("cpu"),
                                              [2, 3], 2, 17)
        self.assertEqual(positions, [0, 4])
        self.assertEqual(ids, completion)
        self.assertTrue(generate.call_args.args[5])  # constrained
        self.assertTrue(generate.call_args.kwargs["do_sample"])

    def test_feedback_group_keeps_five_distinct_seeded_candidates(self):
        row = {"source": "test-session-coll.txt", "target_track_id": 1,
               "augmentation": {"file": "shifted.txt"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.txt"
            source.write_text("source", encoding="utf-8")
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
            (adapter / "embedding.safetensors").write_bytes(b"embedding")
            service = GenerationService.__new__(GenerationService)
            service.rows = [row]
            service.rng = random.Random(1)
            service.generated = {}
            service.tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids))
            service.preset = {"example_pitch": 60}
            service.source_preset = {}
            service.adapter = adapter
            service.manifest = {"model_id": "test", "revision": "test",
                                "prepared_dataset_sha256": "dataset",
                                "codec_schema_sha256": "schema",
                                "tokenizer_sha256": "tokenizer",
                                "fixed_preset_sha256": "preset"}
            service.load = lambda: (None, None)
            service.store = SimpleNamespace(save_group=lambda group, sessions: group)
            composition = SimpleNamespace(to_dict=lambda: {})
            removed = {"id": 1, "notes": [{"step": 0}], "timing": {"loop_ms": 1000}}
            prompts = []
            def fake_decode(_model, _tokenizer, _device, ids, count, seed,
                            _temperature, _top_p, cancel_event=None):
                prompts.append((ids, count, seed))
                return [seed % 64], [seed], .01
            with patch("percussion_generation_v4ea.plugin_generation.prepare_feedback_pair",
                       return_value=(source, composition, composition, removed,
                                     "prompt", [2, 3])), \
                 patch("percussion_generation_v4ea.plugin_generation.decode_sample",
                       side_effect=fake_decode), \
                 patch("percussion_generation_v4ea.plugin_generation.render_candidate",
                       return_value=({}, "native")):
                group = service.generate_group(max_attempts=5, seeds=range(5),
                                               requested_note_count=1, source_row=row)
        self.assertEqual(len({tuple(c["positions"]) for c in group["candidates"]}), 5)
        self.assertEqual(prompts, [([2, 3], 1, seed) for seed in range(5)])
        self.assertEqual(group["sampling"]["decoder"], "constrained")
        self.assertEqual(group["prompt_ids"], [2, 3])

    def test_preference_logprob_ignores_injected_markers(self):
        import math
        import torch
        tokenizer = TinyTokenizer()
        class UniformModel:
            def __call__(self, input_ids, **_kwargs):
                return SimpleNamespace(logits=torch.zeros(
                    (1, input_ids.shape[-1], len(tokenizer))))
        marker = countdown_token_ids(tokenizer)[1]
        score = completion_logprob(UniformModel(), [2],
                                   [marker, tokenizer.to_id["0"], tokenizer.eos_token_id],
                                   "cpu", [marker])
        self.assertAlmostEqual(float(score), -2 * math.log(len(tokenizer)), places=5)


if __name__ == "__main__":
    unittest.main()

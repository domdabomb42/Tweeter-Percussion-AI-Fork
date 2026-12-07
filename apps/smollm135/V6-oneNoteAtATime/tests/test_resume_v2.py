"""Small real checkpoint/restart smoke test; no pretrained model is loaded."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from percussion_generation_v4ea import MODEL_ID, MODEL_REVISION, VERSION
from percussion_generation_v4ea.one_note import SCHEMA_HASH
from percussion_generation_v4ea.trainer import train


class TinyTrainModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 1)
        self.lora_scale = torch.nn.Parameter(torch.tensor(.2))
        self.config = SimpleNamespace(use_cache=False)

    def get_input_embeddings(self):
        return self.embedding

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True)
        torch.save(self.state_dict(), path / "tiny.pt")
        (path / "adapter_model.safetensors").write_bytes(b"tiny test adapter")


def test_interrupted_training_restores_exact_state_and_examples():
    rows = [{"source": f"source_{index}", "target_track_id": index,
             "target_positions": [0, 4, 8], "target_loss_tokens": 1,
             "augmentation": None} for index in range(16)]
    groups = {"train": rows, "validation": rows[:1], "validation20": rows[:1]}
    manifest = {"version": VERSION, "model_id": MODEL_ID, "revision": MODEL_REVISION,
                "tokenizer_sha256": "tokenizer", "prepared_dataset_sha256": "dataset",
                "codec_schema_sha256": SCHEMA_HASH, "preset_catalog_sha256": "preset",
                "fixed_preset_sha256": "fixed"}

    def model_loader(_output, adapter=None, cpu=False, trainable=True):
        model = TinyTrainModel()
        if adapter:
            model.load_state_dict(torch.load(Path(adapter) / "tiny.pt", weights_only=True))
        return model, torch.device("cpu")

    def validation_fn(_model, _rows, _device):
        return {"loss": 1.0, "note_loss": .5, "stop_loss": .5,
                "states": 4, "pairs": 1}

    with TemporaryDirectory() as directory, \
         patch("percussion_generation_v4ea.trainer.verify_dataset", return_value=(manifest, groups)), \
         patch("percussion_generation_v4ea.trainer.fingerprints", return_value={}), \
         patch("percussion_generation_v4ea.trainer._validate_pool"):
        def run(folder, seen, **options):
            def loss_fn(model, row, _device):
                seen.append((row["source"], tuple(row["revealed"])))
                note = (model.embedding.weight[0].sum() + model.lora_scale -
                        len(row["revealed"]) * .01).square()
                stop = (model.lora_scale - .1).square()
                return {"total": note + stop, "note": note, "stop": stop}
            return train(folder, dataset_passes=2, examples_per_epoch=16,
                         save_steps=1, patience=10, cpu=True, progress_seconds=0,
                         model_loader=model_loader, loss_fn=loss_fn,
                         validation_fn=validation_fn, **options)

        baseline_seen, interrupted_seen = [], []
        baseline = Path(directory) / "baseline"
        restarted = Path(directory) / "restarted"
        run(baseline, baseline_seen)
        with pytest.raises(InterruptedError):
            run(restarted, interrupted_seen, stop_after_steps=1)
        checkpoint_root = restarted / "checkpoints/rhythm_coverage_v2"
        saved = torch.load(checkpoint_root / "periodic/step_00000001/training_state.pt",
                           map_location="cpu", weights_only=False)
        assert saved["next_position"] == 8
        assert saved["global_step"] == 1
        assert saved["optimizer"]["state"]
        assert saved["scheduler"]["last_epoch"] == 1
        run(restarted, interrupted_seen, resume_checkpoint="latest")
        assert interrupted_seen == baseline_seen
        baseline_final = torch.load(baseline / "checkpoints/rhythm_coverage_v2/final/step_00000004/adapter/tiny.pt",
                                    weights_only=True)
        resumed_final = torch.load(restarted / "checkpoints/rhythm_coverage_v2/final/step_00000004/adapter/tiny.pt",
                                   weights_only=True)
        assert all(torch.equal(baseline_final[key], resumed_final[key]) for key in baseline_final)

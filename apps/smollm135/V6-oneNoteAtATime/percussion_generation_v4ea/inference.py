"""V6 adapter selection, density sampling, and native Tweeter export."""
from copy import deepcopy
import json
from pathlib import Path
import time

from . import MODEL_ID, MODEL_REVISION, OUTPUT, VERSION
from .model import load_model
from .one_note import generate_positions
from .pipeline import load_new_tokenizer, verify_dataset
from percussion_generation_v3.inference import build_track, choose_loop_ms
from custom_extractor import extract_tweeter, export_tweeter
from custom_extractor.validator import validate, ValidationError


def selected_adapter(output_dir=OUTPUT, checkpoint="best"):
    root = Path(output_dir)
    manifest, groups = verify_dataset(root)
    if checkpoint == "best":
        adapter = root / "checkpoints/rhythm_coverage_v1/best_adapter"
    else:
        candidate = Path(checkpoint).resolve()
        adapter = candidate / "adapter" if (candidate / "adapter").is_dir() else candidate
    metadata_path = adapter / "experiment_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    elif (adapter.parent / "metadata.json").is_file():
        metadata = json.loads((adapter.parent / "metadata.json").read_text(encoding="utf-8"))["config"]
    else:
        raise ValueError("selected V6 adapter lacks identity metadata")
    for key, expected in (("version", VERSION), ("model_id", MODEL_ID),
                          ("revision", MODEL_REVISION),
                          ("tokenizer_sha256", manifest["tokenizer_sha256"]),
                          ("prepared_dataset_sha256", manifest["prepared_dataset_sha256"]),
                          ("codec_schema_sha256", manifest["codec_schema_sha256"]),
                          ("preset_catalog_sha256", manifest["preset_catalog_sha256"]),
                          ("fixed_preset_sha256", manifest["fixed_preset_sha256"])):
        if metadata.get(key) != expected:
            raise ValueError(f"selected adapter has incompatible {key}")
    return adapter, manifest, groups


def export_checked(composition, positions, preset, loop_ms, output_path,
                   target_track_id=None):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    source_warnings = validate(composition)
    track = build_track(composition, positions, preset, loop_ms, target_track_id)
    candidate = deepcopy(composition)
    candidate.tracks.append(track)
    try:
        validate(candidate)
    except ValidationError as exc:
        raise ValueError(f"generated percussion validation failed: {exc}") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_tweeter(candidate, output_path)
    restored = extract_tweeter(output_path)
    if (restored.global_settings != composition.global_settings or
            restored.tracks[:-1] != composition.tracks or restored.tracks[-1] != track):
        output_path.unlink(missing_ok=True)
        raise ValueError("native export/reimport changed source or generated track")
    return track, [warning for warning in source_warnings if warning["code"] == "legacy_range"]


def loop_ms_for_export(composition):
    """Choose from accompaniment alone; ties use its longest available loop."""
    try:
        return choose_loop_ms(composition)
    except ValueError as exc:
        if "multiple equally common loop lengths" not in str(exc):
            raise
        lengths = [track["timing"]["loop_ms"] for track in composition.tracks
                   if track["timing"]["loop_ms"] is not None]
        if not lengths:
            raise
        return max(lengths)


def load_inference(output_dir=OUTPUT, checkpoint="best", cpu=False):
    adapter, manifest, groups = selected_adapter(output_dir, checkpoint)
    tokenizer, identity = load_new_tokenizer(output_dir)
    model, device = load_model(output_dir, adapter=adapter, cpu=cpu, trainable=False)
    model.eval()
    preset = json.loads((Path(output_dir) / "fixed_preset.json").read_text(encoding="utf-8"))
    return model, tokenizer, device, preset, adapter, manifest, groups


def generate(output_dir=OUTPUT, input_path=None, output_path=None, density=1.0,
             temperature=1.0, seed=415, cpu=False, checkpoint="best",
             loop_ms=None, reference_track_id=None):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    started = time.perf_counter()
    model, tokenizer, device, preset, adapter, _, _ = load_inference(output_dir, checkpoint, cpu)
    composition = extract_tweeter(input_path)
    positions, diagnostics, seconds = generate_positions(
        model, tokenizer, device, composition, density, temperature, seed)
    track, warnings = export_checked(composition, positions, preset,
                                     (choose_loop_ms(composition, reference_track_id, loop_ms)
                                      if loop_ms is not None or reference_track_id is not None
                                      else loop_ms_for_export(composition)), output_path)
    return {"output": str(output_path), "adapter": str(adapter),
            "positions": positions, "notes": len(positions), "density": density,
            "seed": seed, "generation_seconds": seconds,
            "runtime_seconds": time.perf_counter()-started,
            "end_probability_by_step": diagnostics,
            "preexisting_native_warnings": warnings,
            "track_id": track["id"]}

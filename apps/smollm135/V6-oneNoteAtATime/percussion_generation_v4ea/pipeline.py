"""Build isolated V6 tokenizer and compact pair records from native sessions."""
from collections import Counter, OrderedDict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

from . import MODEL_ID, MODEL_REVISION, MODEL_ROOT, OUTPUT, VERSION
from .music import encode_input
from .one_note import SCHEMA_HASH, OUTPUT_TOKENS, output_token_ids, prompt_from_base, validate_positions
from percussion_generation_v3.codec_v2 import dumps
from percussion_generation_v3.data import AUGMENTED_SESSIONS
from percussion_generation_v3.lossless_dataset import _row_groups, _source_output, _source_path
from percussion_generation_v3.roles import role
from custom_extractor import extract_tweeter
from custom_extractor.models import Composition


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_groups(source_output=None):
    root = Path(source_output) if source_output else _source_output()
    groups, sources = _row_groups(root)
    augmentation_path = AUGMENTED_SESSIONS / "manifest.json"
    augmentation_sha = sha256(augmentation_path)
    source_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest.get("augmentation", {}).get("manifest_sha256") != augmentation_sha:
        raise ValueError("source pool and augmentation manifest disagree")
    entries = json.loads(augmentation_path.read_text(encoding="utf-8"))["generated"]
    generated = {entry["augmented_filename"]: entry for entry in entries}
    if len(entries) != len(generated):
        raise ValueError("duplicate augmentation file")
    if (len([r for r in groups["train"] if not r.get("augmentation")]),
            len(groups["validation"]), len(groups["validation20"]), len(groups["test"])) != (67, 10, 20, 5):
        raise ValueError("unexpected source split sizes")
    if groups["validation20"][:10] != groups["validation"]:
        raise ValueError("fixed validation does not begin with the original ten")
    return root, groups, sources, generated, augmentation_sha


def pair_from_session(row, generated, composition=None):
    path = _source_path(row, generated)
    composition = composition if composition is not None else extract_tweeter(path)
    target = composition.track(row["target_track_id"])
    positions = validate_positions([note["step"] for note in target["notes"]])
    if not positions:
        raise ValueError(f"empty target track: {row['source']} / {row['target_track_id']}")
    if positions != sorted(row["target_positions"]) or role(target) != "percussion":
        raise ValueError("source target positions or percussion role changed")
    remaining = [track for track in composition.tracks if track["id"] != row["target_track_id"]]
    if len(remaining) + 1 != len(composition.tracks):
        raise ValueError("target track ID is ambiguous")
    condition = Composition(composition.global_settings, remaining)
    base = encode_input(condition)
    return {"source": row["source"], "source_sha256": row["source_sha256"],
            "target_track_id": row["target_track_id"], "target_name": row["target_name"],
            "augmentation": row.get("augmentation"), "target_positions": positions,
            "reference_loop_ms": target["timing"]["loop_ms"],
            "base_input": base,
            "target_track_sha256": hashlib.sha256(dumps(target).encode()).hexdigest()}


def prompt_for_composition(composition, revealed=()):
    return prompt_from_base(encode_input(composition), revealed)


def build_preset_catalog(groups, generated):
    catalog = {}
    for split in ("train", "validation", "test"):
        for row in groups[split]:
            if row.get("augmentation"):
                continue
            track = extract_tweeter(_source_path(row, generated)).track(row["target_track_id"])
            name = track["instrument"]["name"]
            if name not in catalog:
                template = deepcopy(track)
                template["id"] = 0
                template["notes"] = []
                template["playback"]["cursor"] = None
                catalog[name] = template
    return catalog


def train_tokenizer(output_dir=OUTPUT, source_output=None, vocab_size=16384,
                    progress_seconds=180, dry_run=False):
    from transformers import AutoTokenizer
    if not 4096 <= vocab_size <= 16384:
        raise ValueError("V6 tokenizer vocabulary maximum must be 4096..16384")
    output = Path(output_dir)
    if (output / "tokenizer").exists() or (output / "tokenizer_identity.json").exists():
        raise FileExistsError("V6 tokenizer already exists")
    source, groups, _, generated, augmentation_sha = source_groups(source_output)
    train_rows = groups["train"]
    plan = {"version": VERSION, "model_id": MODEL_ID, "revision": MODEL_REVISION,
            "source_dataset": str(source.resolve()), "train_pairs": len(train_rows),
            "vocab_size_requested": vocab_size,
            "augmentation_manifest_sha256": augmentation_sha,
            "heldout_sources_excluded": True}
    if dry_run:
        return plan
    old = AutoTokenizer.from_pretrained(MODEL_ROOT / "V3/output/tokenizer",
                                        use_fast=True, local_files_only=True)
    if not old.is_fast or old.eos_token_id is None:
        raise ValueError("pinned tokenizer template is invalid")
    old_sha = sha256(MODEL_ROOT / "V3/output/tokenizer/tokenizer.json")
    last = time.monotonic()
    def corpus():
        nonlocal last
        cache = OrderedDict()
        for index, row in enumerate(train_rows, 1):
            key = row.get("augmentation", {}).get("file") or row["source"]
            if key not in cache:
                cache[key] = extract_tweeter(_source_path(row, generated))
                if len(cache) > 16:
                    cache.popitem(last=False)
            pair = pair_from_session(row, generated, cache[key])
            yield [prompt_from_base(pair["base_input"]),
                   prompt_from_base(pair["base_input"], pair["target_positions"])]
            now = time.monotonic()
            if progress_seconds and now - last >= progress_seconds:
                print(f"V6 tokenizer corpus: {index}/{len(train_rows)} pairs", flush=True)
                last = now
    trained = old.train_new_from_iterator(corpus(), vocab_size=vocab_size,
                                          length=len(train_rows),
                                          new_special_tokens=list(OUTPUT_TOKENS))
    ids = output_token_ids(trained)
    if len(trained) > vocab_size or trained.eos_token != old.eos_token:
        raise ValueError("V6 tokenizer exceeds the limit or changed EOS")
    output.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".v6_tokenizer_", dir=output))
    try:
        trained.save_pretrained(temp)
        identity = {**plan, "tokenizer_kind": "fresh-bpe-from-pinned-pretokenizer",
                    "pretrained_tokenizer_sha256": old_sha,
                    "tokenizer_sha256": sha256(temp / "tokenizer.json"),
                    "vocab_size_actual": len(trained), "eos_token_id": trained.eos_token_id,
                    "output_token_ids": ids, "codec_schema_sha256": SCHEMA_HASH}
        temp.rename(output / "tokenizer")
        (output / "tokenizer_identity.json").write_text(dumps(identity) + "\n", encoding="utf-8")
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return identity


def load_new_tokenizer(output_dir=OUTPUT):
    from transformers import AutoTokenizer
    root = Path(output_dir)
    identity = json.loads((root / "tokenizer_identity.json").read_text(encoding="utf-8"))
    if (identity.get("version"), identity["model_id"], identity["revision"],
            identity["codec_schema_sha256"]) != (VERSION, MODEL_ID, MODEL_REVISION, SCHEMA_HASH):
        raise ValueError("tokenizer belongs to another experiment")
    if identity["tokenizer_sha256"] != sha256(root / "tokenizer/tokenizer.json"):
        raise ValueError("V6 tokenizer changed")
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    if (len(tokenizer) != identity["vocab_size_actual"] or len(tokenizer) > 16384 or
            tokenizer.eos_token_id != identity["eos_token_id"] or
            output_token_ids(tokenizer) != identity["output_token_ids"]):
        raise ValueError("V6 output token identity changed")
    return tokenizer, identity


def reuse_v1_tokenizer(output_dir=OUTPUT):
    """Copy the compatible 65-token tokenizer without touching V1 artifacts."""
    output = Path(output_dir)
    old = output.parent / "output_oneNoteAtATime_v1"
    old_identity = json.loads((old / "tokenizer_identity.json").read_text(encoding="utf-8"))
    if (old_identity.get("version") != "v6-one-note-set-v1" or
            old_identity.get("codec_schema_sha256") != SCHEMA_HASH or
            old_identity.get("model_id") != MODEL_ID or
            old_identity.get("revision") != MODEL_REVISION or
            old_identity.get("tokenizer_sha256") != sha256(old / "tokenizer/tokenizer.json")):
        raise ValueError("V1 tokenizer is not compatible with the unchanged V6 input/output schema")
    if (output / "tokenizer").exists() or (output / "tokenizer_identity.json").exists():
        raise FileExistsError("V2 tokenizer already exists")
    output.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".v2_tokenizer_", dir=output))
    try:
        shutil.copytree(old / "tokenizer", temporary / "tokenizer")
        identity = {**old_identity, "version": VERSION,
                    "source_experiment": "output_oneNoteAtATime_v1"}
        if sha256(temporary / "tokenizer/tokenizer.json") != identity["tokenizer_sha256"]:
            raise ValueError("copied tokenizer hash changed")
        (temporary / "tokenizer").rename(output / "tokenizer")
        (output / "tokenizer_identity.json").write_text(dumps(identity) + "\n", encoding="utf-8")
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    load_new_tokenizer(output)
    return identity


def prepare(output_dir=OUTPUT, source_output=None, progress_seconds=180, dry_run=False):
    output = Path(output_dir)
    if (output / "manifest.json").exists() or (output / "rhythm").exists():
        raise FileExistsError("V6 dataset already exists")
    if not dry_run and not (output / "tokenizer_identity.json").exists():
        reuse_v1_tokenizer(output)
    tokenizer, identity = load_new_tokenizer(output)
    source, groups, sources, generated, augmentation_sha = source_groups(source_output)
    plan = {"train_pairs": len(groups["train"]), "validation_pairs": len(groups["validation"]),
            "fixed_validation_pairs": len(groups["validation20"]),
            "test_pairs": len(groups["test"]), "tokenizer_sha256": identity["tokenizer_sha256"]}
    if dry_run:
        return plan
    cache = OrderedDict()
    converted, stats, failures = {}, {}, []
    last = time.monotonic()
    done, total = 0, sum(map(len, groups.values()))
    for split in ("train", "validation", "test", "validation20"):
        converted[split] = []
        sizes = Counter()
        for row in groups[split]:
            key = row.get("augmentation", {}).get("file") or row["source"]
            try:
                if key not in cache:
                    cache[key] = extract_tweeter(_source_path(row, generated))
                    if len(cache) > 16:
                        cache.popitem(last=False)
                pair = pair_from_session(row, generated, cache[key])
                prompt_ids = tokenizer.encode(prompt_from_base(pair["base_input"]),
                                              add_special_tokens=False)
                full_ids = tokenizer.encode(prompt_from_base(pair["base_input"],
                                                              pair["target_positions"]),
                                            add_special_tokens=False)
                if max(len(prompt_ids), len(full_ids)) > 8192:
                    raise ValueError("partial-track prompt exceeds 8192 tokens")
                pair["empty_prompt_ids"] = prompt_ids
                pair["tokens"] = max(len(prompt_ids), len(full_ids))
                pair["target_loss_tokens"] = 1
                converted[split].append(pair)
                for size in range(len(pair["target_positions"])+1):
                    sizes[size] += 1
            except (ValueError, KeyError) as exc:
                failures.append({"split": split, "source": row["source"],
                                 "target_track_id": row["target_track_id"], "error": str(exc)})
            done += 1
            now = time.monotonic()
            if progress_seconds and now - last >= progress_seconds:
                print(f"V6 preparation: {done}/{total} pairs", flush=True)
                last = now
        states = sum(sizes.values())
        stats[split] = {"pairs": len(converted[split]), "derived_states": states,
                        "incomplete_states": states-len(converted[split]),
                        "completed_end_states": len(converted[split]),
                        "partial_size_distribution": dict(sorted(sizes.items())),
                        "end_state_fraction_all_derived": len(converted[split])/states if states else None}
    if failures:
        raise ValueError(f"{len(failures)} incompatible source pairs; first: {failures[:5]}")
    by_source = Counter(row["source"] for row in converted["train"])
    by_length = Counter(len(row["target_positions"]) for row in converted["train"])
    stats["train"]["effective_sampling"] = {
        "policy": "one state per pair per pass; default one END and seven incomplete states per pair across eight passes",
        "default_end_fraction": 0.125,
        "incomplete_partial_size_probability_for_length_N": "1/N for sizes 0 through N-1",
        "default_state_probability_for_length_N": "END: 1/8; each incomplete size: 7/(8N), subject to no-repeat subset selection",
        "pair_presentations_per_pass": 1,
        "by_original_composition_pairs": dict(sorted(by_source.items())),
        "by_track_length_pairs": dict(sorted(by_length.items()))}
    catalog = build_preset_catalog(groups, generated)
    temp = Path(tempfile.mkdtemp(prefix=".v6_dataset_", dir=output))
    try:
        (temp / "rhythm").mkdir()
        digest = hashlib.sha256()
        for split, rows in converted.items():
            path = temp / "rhythm" / f"{split}.jsonl"
            path.write_text("".join(dumps(row) + "\n" for row in rows), encoding="utf-8")
            digest.update(split.encode() + b"\0" + path.read_bytes())
        (temp / "preset_catalog.json").write_text(dumps(catalog) + "\n", encoding="utf-8")
        shutil.copy2(MODEL_ROOT / "V3/output/fixed_preset.json", temp / "fixed_preset.json")
        manifest = {"version": VERSION, "model_id": MODEL_ID, "revision": MODEL_REVISION,
                    "codec_schema_sha256": SCHEMA_HASH,
                    "tokenizer_sha256": identity["tokenizer_sha256"],
                    "output_token_ids": identity["output_token_ids"],
                    "tokenizer_kind": identity["tokenizer_kind"],
                    "source_dataset": str(source.resolve()),
                    "source_augmentation_manifest_sha256": augmentation_sha,
                    "source_partitions": {name: sorted(members) for name, members in sources.items()},
                    "splits": stats, "max_length": 8192,
                    "prepared_dataset_sha256": digest.hexdigest(),
                    "preset_catalog_sha256": sha256(temp / "preset_catalog.json"),
                    "fixed_preset_sha256": sha256(temp / "fixed_preset.json")}
        (temp / "manifest.json").write_text(dumps(manifest) + "\n", encoding="utf-8")
        (temp / "rhythm").rename(output / "rhythm")
        for name in ("preset_catalog.json", "fixed_preset.json", "manifest.json"):
            (temp / name).replace(output / name)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return {**plan, "splits": stats, "prepared_dataset_sha256": digest.hexdigest()}


def verify_dataset(output_dir=OUTPUT):
    output = Path(output_dir)
    tokenizer, identity = load_new_tokenizer(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for key, expected in (("version", VERSION), ("model_id", MODEL_ID),
                          ("revision", MODEL_REVISION), ("codec_schema_sha256", SCHEMA_HASH),
                          ("tokenizer_sha256", identity["tokenizer_sha256"]),
                          ("output_token_ids", identity["output_token_ids"])):
        if manifest.get(key) != expected:
            raise ValueError(f"V6 dataset has incompatible {key}")
    if sha256(AUGMENTED_SESSIONS / "manifest.json") != manifest["source_augmentation_manifest_sha256"]:
        raise ValueError("augmentation source changed")
    digest = hashlib.sha256()
    groups = {}
    for split in ("train", "validation", "test", "validation20"):
        path = output / "rhythm" / f"{split}.jsonl"
        raw = path.read_bytes()
        digest.update(split.encode() + b"\0" + raw)
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        for row in rows:
            if (not row["base_input"].startswith('["V6-ONE-NOTE-INPUT-1",') or
                    "RHYTHM_TARGET" in row["base_input"] or "PERCUSSION_SO_FAR" in row["base_input"] or
                    row["empty_prompt_ids"] != tokenizer.encode(
                        prompt_from_base(row["base_input"]), add_special_tokens=False)):
                raise ValueError("V6 pair contains a leaked count or changed prompt")
            validate_positions(row["target_positions"])
            if row["target_loss_tokens"] != 1:
                raise ValueError("V6 state loss weight changed")
            row["_tokenizer"] = tokenizer
            row["_output_ids"] = identity["output_token_ids"]
        groups[split] = rows
    if digest.hexdigest() != manifest["prepared_dataset_sha256"]:
        raise ValueError("V6 prepared dataset changed")
    if (sha256(output / "preset_catalog.json") != manifest["preset_catalog_sha256"] or
            sha256(output / "fixed_preset.json") != manifest["fixed_preset_sha256"]):
        raise ValueError("V6 preset changed")
    if groups["validation20"][:10] != groups["validation"]:
        raise ValueError("fixed validation examples changed")
    if any(len(groups[split]) != manifest["splits"][split]["pairs"]
           for split in groups):
        raise ValueError("V6 split size changed")
    sources = {split: {row["source"] for row in groups[split]}
               for split in ("train", "validation", "test")}
    if any(sources[a] & sources[b] for a, b in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("cross-split source leakage")
    return manifest, groups

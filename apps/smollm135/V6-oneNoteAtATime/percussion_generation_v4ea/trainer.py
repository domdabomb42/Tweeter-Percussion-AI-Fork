"""V6 factorized training with pair-balanced coverage and resumable checkpoints."""
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

from . import MODEL_ID, MODEL_REVISION, OUTPUT, VERSION
from .model import load_model
from .pipeline import verify_dataset
from percussion_generation_v3.checkpoints import (atomic_json, fingerprints,
    load_checkpoint_state, resolve_checkpoint, save_best_adapter, save_checkpoint)
from percussion_generation_v3.model import consume_loss_group, move_adam_statistics
from percussion_generation_v3.rotation import validate_pool
from percussion_generation_v3.data import AUGMENTED_SESSIONS
from .coverage_sampler import SAMPLER_VERSION, draw, new_sampler, validate_sampler
from .one_note import factorized_losses, reveal_order, state_logits, target_classes


def state_losses(model, row, device, stop_loss_weight=1.0):
    """Only the next output class receives loss; the prompt receives none."""
    positions = row["target_positions"]
    if "revealed" in row:
        revealed = row["revealed"]
    elif row.get("state_kind") == "complete":
        revealed = positions
    elif row.get("state_kind") == "incomplete":
        order = positions.copy()
        random.shuffle(order)
        revealed = order[:random.randrange(len(order))]
    else:
        raise ValueError("V6 training state kind is missing")
    logits = state_logits(model, row["_tokenizer"], device, row["base_input"],
                          revealed, row["_output_ids"])
    return factorized_losses(logits, target_classes(positions, revealed), stop_loss_weight)


def full_sequence_loss(model, row, device, stop_loss_weight=1.0):
    return state_losses(model, row, device, stop_loss_weight)["total"]


def end_phases(pool_size, seed):
    ranks = list(range(pool_size))
    random.Random(seed).shuffle(ranks)
    return [(rank + .5) / pool_size for rank in ranks]


def is_end_state(pair_index, pass_index, fraction, phases):
    phase = phases[pair_index]
    return math.floor((pass_index + 1) * fraction + phase) > math.floor(pass_index * fraction + phase)


def sample_partial(positions, previously_seen):
    """Draw a random reveal order and size, avoiding repeats while possible."""
    notes = list(positions)
    if len(previously_seen) >= (1 << len(notes)) - 1:
        random.shuffle(notes)
        return sorted(notes[:random.randrange(len(notes))]), True
    for _ in range(128):
        random.shuffle(notes)
        size = random.randrange(len(notes))
        partial = tuple(sorted(notes[:size]))
        if partial not in previously_seen:
            previously_seen.add(partial)
            return list(partial), False
    sizes = list(range(len(notes)))
    random.shuffle(sizes)
    for size in sizes:
        for partial in combinations(sorted(notes), size):
            if partial not in previously_seen:
                previously_seen.add(partial)
                return list(partial), False
    random.shuffle(notes)
    return sorted(notes[:random.randrange(len(notes))]), True


def optimizer_groups(model, lora_lr, embedding_lr):
    import torch
    underlying = getattr(model, "peft_model", model)
    embedding = underlying.get_input_embeddings().weight
    if not embedding.requires_grad:
        raise ValueError("remapped embeddings are frozen")
    lora = [parameter for name, parameter in underlying.named_parameters()
            if "lora_" in name and parameter.requires_grad]
    other = [name for name, parameter in underlying.named_parameters()
             if parameter.requires_grad and id(parameter) != id(embedding) and "lora_" not in name]
    if not lora or other:
        raise ValueError(f"unexpected trainable parameter groups: {other[:5]}")
    return torch.optim.AdamW([
        {"params": lora, "lr": lora_lr, "initial_lr": lora_lr, "weight_decay": 0.01,
         "name": "lora"},
        {"params": [embedding], "lr": embedding_lr, "initial_lr": embedding_lr,
         "weight_decay": 0.0, "name": "embedding"}], foreach=False)


def warmup_cosine_scheduler(optimizer, total_updates, warmup_fraction=0.1):
    import torch
    warmup = max(1, math.ceil(total_updates * warmup_fraction))
    def scale(step):
        if step < warmup:
            return (step + 1) / warmup
        span = max(1, total_updates - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(step - warmup, span) / span))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale), warmup


def validation_loss(model, rows, device, stop_loss_weight=1.0):
    import torch
    model.eval()
    weighted = Counter()
    tokens = 0
    with torch.inference_mode():
        for row in rows:
            order = reveal_order(row)
            values = [state_losses(model, {**row, "revealed": order[:size]},
                                   device, stop_loss_weight)
                      for size in range(len(order)+1)]
            for key in ("total", "note", "stop"):
                weighted[key] += sum(float(item[key]) for item in values) / len(values)
            tokens += len(values)
    return {"loss": weighted["total"] / len(rows),
            "note_loss": weighted["note"] / len(rows),
            "stop_loss": weighted["stop"] / len(rows),
            "states": tokens, "pairs": len(rows)}


def _validate_pool(rows, manifest):
    augmentation = json.loads((AUGMENTED_SESSIONS / "manifest.json").read_text(encoding="utf-8"))
    generated = {row["augmented_filename"]: row for row in augmentation["generated"]}
    parents = {source: split for split, sources in manifest["source_partitions"].items()
               for source in sources}
    validate_pool(rows, {"source_partitions": parents, "generated_lookup": generated},
                  expected_originals=67)


def train(output_dir=OUTPUT, resume_checkpoint=None, epochs=None,
          examples_per_epoch=None, dataset_passes=8, sampler="coverage",
          lora_learning_rate=None, embedding_learning_rate=None,
          warmup_fraction=0.1, accumulation=8,
          save_steps=10, patience=10, end_state_fraction=.125,
          stop_loss_weight=1.0, seed=415, cpu=False, dry_run=False,
          progress_seconds=180, stop_after_steps=None, model_loader=None,
          loss_fn=None, validation_fn=None):
    import torch
    output = Path(output_dir)
    manifest, groups = verify_dataset(output)
    base_rows = groups["train"]
    rows = base_rows
    if lora_learning_rate is None:
        lora_learning_rate = 5e-5 if "1.7B" in MODEL_ID else 1e-4
    if embedding_learning_rate is None:
        embedding_learning_rate = 1e-4 if "135M" in MODEL_ID else 5e-5
    validation20 = groups["validation20"]
    validation10 = groups["validation"]
    _validate_pool(base_rows, manifest)
    if sampler != "coverage":
        raise ValueError("V6 requires pair-balanced coverage sampling")
    if type(dataset_passes) is not int or not 1 <= dataset_passes <= 20:
        raise ValueError("dataset passes must be 1..20")
    if not math.isfinite(end_state_fraction) or not 0 <= end_state_fraction <= 1:
        raise ValueError("END state fraction must be between 0 and 1")
    if not math.isfinite(stop_loss_weight) or stop_loss_weight < 0:
        raise ValueError("stop loss weight must be finite and nonnegative")
    examples_per_epoch = 536 if examples_per_epoch is None else examples_per_epoch
    if type(examples_per_epoch) is not int or not 1 <= examples_per_epoch <= len(rows):
        raise ValueError("examples per epoch must be within the training pool")
    total_examples = dataset_passes * len(rows)
    expected_epochs = math.ceil(total_examples / examples_per_epoch)
    if epochs is not None and epochs != expected_epochs:
        raise ValueError("coverage epochs are derived from pool size, passes, and examples per epoch")
    epochs = expected_epochs
    checkpoint_root = output / "checkpoints/rhythm_coverage_v2"
    checksums = fingerprints(output)
    current_device = "cpu" if cpu or not torch.cuda.is_available() else "cuda"
    if resume_checkpoint:
        checkpoint = resolve_checkpoint(checkpoint_root, resume_checkpoint)
        metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
        saved_config = metadata["config"]
        expected = {"epochs": epochs, "examples_per_epoch": examples_per_epoch,
                    "lora_learning_rate": lora_learning_rate,
                    "embedding_learning_rate": embedding_learning_rate,
                    "warmup_fraction": warmup_fraction, "accumulation": accumulation,
                    "seed": seed, "end_state_fraction": end_state_fraction,
                    "stop_loss_weight": stop_loss_weight,
                    "device_type": current_device,
                    "cuda_device_count": torch.cuda.device_count() if current_device == "cuda" else 0,
                    "torch_version": torch.__version__}
        expected.update({"sampler_version": SAMPLER_VERSION,
                         "dataset_passes": dataset_passes,
                         "total_examples": total_examples})
        if any(saved_config.get(key) != value for key, value in expected.items()):
            raise ValueError("resume options, device, or PyTorch version differ from checkpoint")
        saved = load_checkpoint_state(checkpoint, saved_config, checksums)
        # Save cadence and early-stopping patience do not affect the optimizer
        # or scheduler. Permit a running step-checkpoint experiment to adopt
        # the epoch-only policy without restarting its training state.
        config = {**saved_config, "save_steps": save_steps, "patience": patience}
        adapter = checkpoint / "adapter"
    else:
        if (checkpoint_root / "latest.json").exists():
            raise FileExistsError("new V6 run already has checkpoints; use --resume-checkpoint latest")
        config = {"version": manifest["version"], "model_id": MODEL_ID, "revision": MODEL_REVISION,
                  "tokenizer_sha256": manifest["tokenizer_sha256"],
                  "prepared_dataset_sha256": manifest["prepared_dataset_sha256"],
                  "codec_schema_sha256": manifest["codec_schema_sha256"],
                  "preset_catalog_sha256": manifest["preset_catalog_sha256"],
                  "fixed_preset_sha256": manifest.get("fixed_preset_sha256"),
                  "initialization": "pretrained transformer, remapped fresh vocabulary, new LoRA",
                  "epochs": epochs, "examples_per_epoch": examples_per_epoch,
                  "lora_learning_rate": lora_learning_rate,
                  "embedding_learning_rate": embedding_learning_rate,
                  "warmup_fraction": warmup_fraction, "accumulation": accumulation,
                  "save_steps": save_steps, "patience": patience, "seed": seed,
                  "end_state_fraction": end_state_fraction,
                  "stop_loss_weight": stop_loss_weight,
                  "device_type": current_device,
                  "cuda_device_count": torch.cuda.device_count() if current_device == "cuda" else 0,
                  "torch_version": torch.__version__}
        config.update({"sampler_version": SAMPLER_VERSION,
                       "dataset_passes": dataset_passes,
                       "total_examples": total_examples})
        saved = None
        adapter = None
    if (config["version"] != manifest["version"] or config["model_id"] != MODEL_ID or
            config["revision"] != MODEL_REVISION or
            config["tokenizer_sha256"] != manifest["tokenizer_sha256"] or
            config["prepared_dataset_sha256"] != manifest["prepared_dataset_sha256"] or
            config["codec_schema_sha256"] != manifest["codec_schema_sha256"] or
            config["preset_catalog_sha256"] != manifest["preset_catalog_sha256"] or
            config.get("fixed_preset_sha256") != manifest.get("fixed_preset_sha256")):
        raise ValueError("checkpoint belongs to another tokenizer, dataset, or model")
    if (not 1 <= epochs <= 100 or not 1 <= examples_per_epoch <= len(rows) or
            accumulation != 8 or save_steps < 0 or patience < 1 or
            not 0 < lora_learning_rate <= 0.001 or
            not 0 < embedding_learning_rate <= 0.001 or
            not 0 < warmup_fraction < 1):
        raise ValueError("invalid V6 training configuration")
    updates_per_epoch = math.ceil(examples_per_epoch / accumulation)
    full_epochs, final_examples = divmod(total_examples, examples_per_epoch)
    total_updates = (full_epochs * updates_per_epoch +
                     (math.ceil(final_examples / accumulation) if final_examples else 0))
    plan = {**config, "train_pool": len(rows), "conditioning_pairs": len(base_rows),
            "training_state_policy": "one state per pair per pass; END phased across pairs, other states sampled without repeat when possible",
            "end_fraction_per_complete_pass": end_state_fraction,
            "minimum_passes_before_early_stop": 2,
            "validation20_pairs": len(validation20),
            "original_training_pairs": 67,
            "optimizer_updates_per_epoch": updates_per_epoch,
            "total_optimizer_updates": total_updates,
            "warmup_updates": math.ceil(total_updates * warmup_fraction),
            "total_example_presentations": total_examples,
            "validation_interval_examples": examples_per_epoch,
            "checkpoint_directory": str(checkpoint_root),
            "resume_from": str(checkpoint) if resume_checkpoint else None}
    if dry_run:
        return plan
    model_loader = model_loader or load_model
    loss_fn = loss_fn or (lambda model, row, device: state_losses(
        model, row, device, stop_loss_weight))
    validation_fn = validation_fn or (lambda model, rows, device: validation_loss(
        model, rows, device, stop_loss_weight))
    if saved is None:
        torch.manual_seed(seed)
        random.seed(seed)
        if current_device == "cuda":
            torch.cuda.manual_seed_all(seed)
    model, device = model_loader(output, adapter=adapter, cpu=cpu, trainable=True)
    model.config.use_cache = False
    underlying = getattr(model, "peft_model", model)
    if hasattr(underlying, "gradient_checkpointing_enable"):
        underlying.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = optimizer_groups(model, lora_learning_rate, embedding_learning_rate)
    scheduler, _ = warmup_cosine_scheduler(optimizer, plan["total_optimizer_updates"], warmup_fraction)
    embedding_dtype = underlying.get_input_embeddings().weight.dtype
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and embedding_dtype == torch.float16)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if saved.get("scaler") is not None:
            scaler.load_state_dict(saved["scaler"])
        move_adam_statistics(optimizer, torch.device("cpu"))
        epoch_index, position = saved["epoch_index"], saved["next_position"]
        order, global_step = saved["selected_order"], saved["global_step"]
        history = saved["history"]
        if (saved_config.get("save_steps"), saved_config.get("patience")) != (save_steps, patience):
            history.setdefault("checkpoint_policy_changes", []).append({
                "at_optimizer_step": global_step,
                "old_save_steps": saved_config.get("save_steps"),
                "new_save_steps": save_steps,
                "old_patience": saved_config.get("patience"),
                "new_patience": patience})
            history["plan"]["save_steps"] = save_steps
            history["plan"]["patience"] = patience
        weighted, target_tokens = saved["weighted_loss"], saved["target_tokens"]
        note_weighted = saved["note_weighted"]
        stop_weighted = saved["stop_weighted"]
        seen_partial = saved["seen_partial"]
        repeat_partial = saved["repeat_partial"]
        partial_sizes = Counter(saved["partial_sizes"])
        complete_presentations = saved["complete_presentations"]
        incomplete_presentations = saved["incomplete_presentations"]
        processed = saved["examples_processed"]
        elapsed = saved["cumulative_elapsed_seconds"]
        epoch_elapsed = saved["epoch_elapsed_seconds"]
        total_presentations = saved.get("total_presentations", epoch_index * examples_per_epoch + position)
        sampler_state = saved.get("sampler_state")
        epoch_original = saved.get("epoch_original", 0)
        epoch_augmented = saved.get("epoch_augmented", 0)
        cumulative_original = saved.get("cumulative_original", 0)
        cumulative_augmented = saved.get("cumulative_augmented", 0)
        expected_order_length = (min(examples_per_epoch, total_examples - epoch_index * examples_per_epoch)
                                 if epoch_index < epochs else 0)
        if (not 0 <= epoch_index <= epochs or not 0 <= position <= len(order) or
                (order and (len(order) != expected_order_length or
                            len(set(order)) != len(order))) or
                (position and not order) or
                (position % accumulation and position != len(order)) or
                total_presentations != epoch_index * examples_per_epoch + position):
            raise ValueError("checkpoint example order or position is invalid")
        validate_sampler(sampler_state, len(rows), seed)
        if (epoch_original + epoch_augmented != position or
                cumulative_original + cumulative_augmented != total_presentations or
                complete_presentations + incomplete_presentations != total_presentations or
                any(type(key) is not int or not 0 <= key < len(rows) for key in seen_partial)):
            raise ValueError("checkpoint coverage counts are inconsistent")
    else:
        epoch_index = position = global_step = 0
        order = []
        history = {"plan": plan, "epochs": [], "stale_epochs": 0}
        weighted = target_tokens = processed = 0
        note_weighted = stop_weighted = 0.0
        seen_partial = {}
        repeat_partial = 0
        partial_sizes = Counter()
        complete_presentations = incomplete_presentations = 0
        elapsed = epoch_elapsed = 0.0
        total_presentations = epoch_original = epoch_augmented = 0
        cumulative_original = cumulative_augmented = 0
        sampler_state = new_sampler(len(rows), seed)
    phases = end_phases(len(rows), seed)
    if saved:
        # Model construction and optimizer setup may consume RNG. Restore at
        # the point where the next training state is actually sampled.
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    history["plan"]["trainable_parameters"] = sum(parameter.numel() for parameter in model.parameters()
                                                  if parameter.requires_grad)
    run_started = epoch_started = last_report = time.perf_counter()
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    def state_for(next_epoch, next_position, current_order):
        now = time.perf_counter()
        return {"config": config, "fingerprints": checksums,
                "epoch_index": next_epoch, "next_position": next_position,
                "selected_order": current_order, "global_step": global_step,
                "history": history, "weighted_loss": weighted,
                "note_weighted": note_weighted, "stop_weighted": stop_weighted,
                "seen_partial": seen_partial, "repeat_partial": repeat_partial,
                "partial_sizes": dict(partial_sizes),
                "complete_presentations": complete_presentations,
                "incomplete_presentations": incomplete_presentations,
                "target_tokens": target_tokens, "examples_processed": processed,
                "sampler_state": sampler_state,
                "total_presentations": total_presentations,
                "epoch_original": epoch_original,
                "epoch_augmented": epoch_augmented,
                "cumulative_original": cumulative_original,
                "cumulative_augmented": cumulative_augmented,
                "cumulative_elapsed_seconds": elapsed + now - run_started,
                "epoch_elapsed_seconds": epoch_elapsed + now - epoch_started,
                "scaler": scaler.state_dict()}

    if saved and (epoch_index >= epochs or history.get("early_stopped")):
        return history
    while epoch_index < epochs:
        if not order:
            order = draw(sampler_state, min(examples_per_epoch, total_examples - total_presentations))
            atomic_json(checkpoint_root / "selection" / f"epoch_{epoch_index+1:03d}.json", {
                "epoch": epoch_index+1,
                "examples": [{"index": index, "source": rows[index]["source"],
                              "target_track_id": rows[index]["target_track_id"],
                              "augmentation": rows[index].get("augmentation")}
                             for index in order]})
            originals = sum(not rows[index].get("augmentation") for index in order)
            print(f"V6 epoch {epoch_index+1}: selected {len(order)} examples "
                  f"({originals} original, {len(order)-originals} augmented)", flush=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pending = []
        for index in range(position, len(order)):
            pair_index = order[index]
            row = rows[pair_index]
            pass_index = total_presentations // len(rows)
            complete = is_end_state(pair_index, pass_index, end_state_fraction, phases)
            if complete:
                revealed, repeated = row["target_positions"], False
            else:
                seen = seen_partial.setdefault(pair_index, set())
                revealed, repeated = sample_partial(row["target_positions"], seen)
            state_row = {**row, "revealed": revealed}
            group_start = (index // accumulation) * accumulation
            group_size = min(accumulation, len(order) - group_start)
            try:
                components = loss_fn(model, state_row, device)
                if isinstance(components, dict):
                    loss = components["total"]
                    note_value = float(components["note"].detach())
                    stop_value = float(components["stop"].detach())
                else:
                    loss = components
                    note_value = stop_value = 0.0
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    f"full-gradient example needs more GPU memory: {row['source']} "
                    f"track {row['target_track_id']}, {row['tokens']} tokens; "
                    "use a larger-memory GPU or --cpu (slow), without truncating context") from exc
            scaler.scale(loss / group_size).backward()
            pending.append((loss.detach(), row["target_loss_tokens"], row,
                            note_value, stop_value))
            processed += 1
            total_presentations += 1
            complete_presentations += complete
            incomplete_presentations += not complete
            repeat_partial += repeated
            if not complete:
                partial_sizes[len(revealed)] += 1
            if row.get("augmentation"):
                epoch_augmented += 1
                cumulative_augmented += 1
            else:
                epoch_original += 1
                cumulative_original += 1
            if (index + 1) % accumulation == 0 or index + 1 == len(order):
                group_weighted, group_tokens = consume_loss_group(
                    [(item[0], item[1], item[2]) for item in pending])
                weighted += group_weighted
                target_tokens += group_tokens
                note_weighted += sum(item[3] for item in pending)
                stop_weighted += sum(item[4] for item in pending)
                pending.clear()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                               1.0, foreach=False)
                if device.type == "cuda":
                    move_adam_statistics(optimizer, device)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    raise FloatingPointError("FP16 gradient overflow; optimizer step skipped")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    move_adam_statistics(optimizer, torch.device("cpu"))
                global_step += 1
                position = index + 1
                if save_steps and global_step % save_steps == 0:
                    path = save_checkpoint(checkpoint_root, "periodic",
                        f"step_{global_step:08d}", model, optimizer, scheduler,
                        state_for(epoch_index, position, order))
                    print(f"saved V6 checkpoint: {path}", flush=True)
                if stop_after_steps is not None and global_step >= stop_after_steps:
                    if not save_steps or global_step % save_steps:
                        save_checkpoint(checkpoint_root, "periodic",
                            f"step_{global_step:08d}", model, optimizer, scheduler,
                            state_for(epoch_index, position, order))
                    raise InterruptedError("V6 smoke-test stop")
            now = time.perf_counter()
            if progress_seconds and now - last_report >= progress_seconds:
                coverage_text = f"coverage {min(total_presentations, len(rows))}/{len(rows)}"
                print(f"V6 epoch {epoch_index+1}: {index+1}/{len(order)} examples, "
                      f"step {global_step}, target loss "
                      f"{weighted/target_tokens if target_tokens else float('nan'):.4f}, "
                      f"{coverage_text}", flush=True)
                last_report = now
        val20 = validation_fn(model, validation20, device)
        val10 = validation_fn(model, validation10, device)
        now = time.perf_counter()
        epoch_complete = complete_presentations - sum(
            item["completed_states"] for item in history["epochs"])
        epoch_incomplete = incomplete_presentations - sum(
            item["incomplete_states"] for item in history["epochs"])
        entry = {"epoch": epoch_index+1, "training_loss": weighted/target_tokens,
                 "training_note_loss": note_weighted/target_tokens,
                 "training_stop_loss": stop_weighted/target_tokens,
                 "validation20": val20, "validation_original10": val10,
                 "optimizer_updates": global_step, "training_examples": processed,
                 "dataset_coverage": min(total_presentations, len(rows)) / len(rows),
                 "unique_examples_seen": min(total_presentations, len(rows)),
                 "completed_passes": total_presentations // len(rows),
                 "unique_partial_states": sum(map(len, seen_partial.values())),
                 "repeated_partial_states": repeat_partial,
                 "repeated_partial_percentage": (100 * repeat_partial / incomplete_presentations
                                                 if incomplete_presentations else 0.0),
                 "revealed_note_count_distribution": dict(sorted(partial_sizes.items())),
                 "completed_states": epoch_complete,
                 "incomplete_states": epoch_incomplete,
                 "completed_state_fraction": epoch_complete / len(order),
                 "cumulative_completed_states": complete_presentations,
                 "cumulative_incomplete_states": incomplete_presentations,
                 "example_presentations": total_presentations,
                 "original_examples": epoch_original,
                 "augmented_examples": epoch_augmented,
                 "cumulative_original_examples": cumulative_original,
                 "cumulative_augmented_examples": cumulative_augmented,
                 "target_tokens": target_tokens,
                 "epoch_seconds": epoch_elapsed + now - epoch_started,
                 "cumulative_seconds": elapsed + now - run_started,
                 "lora_learning_rate": optimizer.param_groups[0]["lr"],
                 "embedding_learning_rate": optimizer.param_groups[1]["lr"],
                 "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
        history["epochs"].append(entry)
        if val20["loss"] < history.get("best_validation_loss", float("inf")):
            history["best_epoch"] = epoch_index + 1
            history["best_validation_loss"] = val20["loss"]
            history["stale_epochs"] = 0
            save_best_adapter(checkpoint_root, model, {
                "version": manifest["version"], "model_id": MODEL_ID, "revision": MODEL_REVISION,
                "sampler_version": SAMPLER_VERSION,
                "end_state_fraction": end_state_fraction,
                "stop_loss_weight": stop_loss_weight,
                "tokenizer_sha256": manifest["tokenizer_sha256"],
                "prepared_dataset_sha256": manifest["prepared_dataset_sha256"],
                "codec_schema_sha256": manifest["codec_schema_sha256"],
                "preset_catalog_sha256": manifest["preset_catalog_sha256"],
                "fixed_preset_sha256": manifest.get("fixed_preset_sha256"),
                "best_epoch": epoch_index+1, "validation20_loss": val20["loss"]})
        else:
            history["stale_epochs"] += 1
        coverage_text = (f"coverage {entry['unique_examples_seen']}/{len(rows)}, "
                         f"passes {entry['completed_passes']}")
        print(f"V6 epoch {epoch_index+1}: train {entry['training_loss']:.4f}, "
              f"note {entry['training_note_loss']:.4f}, stop {entry['training_stop_loss']:.4f}, "
              f"validation20 {val20['loss']:.4f}, original10 {val10['loss']:.4f}; "
              f"step {global_step}; {coverage_text}, "
              f"original {epoch_original}, augmented {epoch_augmented}, "
              f"END {epoch_complete}/{len(order)}", flush=True)
        epoch_index += 1
        position = 0
        order = []
        weighted = target_tokens = processed = 0
        note_weighted = stop_weighted = 0.0
        epoch_original = epoch_augmented = 0
        epoch_elapsed = 0.0
        epoch_started = time.perf_counter()
        stopping = history["stale_epochs"] >= patience and total_presentations >= 2 * len(rows)
        if stopping:
            history["early_stopped"] = True
        atomic_json(checkpoint_root / "history.json", history)
        save_checkpoint(checkpoint_root, "epoch_boundaries",
                        f"epoch_{epoch_index:03d}_step_{global_step:08d}",
                        model, optimizer, scheduler, state_for(epoch_index, 0, []))
        if stopping:
            break
    atomic_json(checkpoint_root / "history.json", history)
    save_checkpoint(checkpoint_root, "final", f"step_{global_step:08d}",
                    model, optimizer, scheduler, state_for(epoch_index, position, order))
    return history

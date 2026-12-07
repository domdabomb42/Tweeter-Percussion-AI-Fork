"""65-class V6 set prediction and density-controlled autoregressive sampling."""
import hashlib
import math
import random
import time

from .music import SCHEMA_SHA256, compact, encode_input

POSITION_TOKENS = tuple(f"[POS_{step}]" for step in range(64))
END_TOKEN = "[END]"
OUTPUT_TOKENS = POSITION_TOKENS + (END_TOKEN,)
PROMPT_MARKER = "\nPERCUSSION_SO_FAR="
PREDICTION_MARKER = "\nNEXT_PERCUSSION="
SCHEMA_HASH = hashlib.sha256((SCHEMA_SHA256 + repr((PROMPT_MARKER, PREDICTION_MARKER,
                                                    OUTPUT_TOKENS))).encode()).hexdigest()


def output_token_ids(tokenizer):
    ids = [tokenizer.encode(token, add_special_tokens=False) for token in OUTPUT_TOKENS]
    if any(len(item) != 1 for item in ids) or len({item[0] for item in ids}) != 65:
        raise ValueError("V6 requires 65 distinct single-ID output tokens")
    return [item[0] for item in ids]


def validate_positions(positions):
    if (not isinstance(positions, list) or len(positions) > 64 or
            any(type(step) is not int or not 0 <= step < 64 for step in positions) or
            len(set(positions)) != len(positions)):
        raise ValueError("target positions must be distinct integers from 0 to 63")
    return sorted(positions)


def prompt_from_base(base, revealed=()):
    return base + PROMPT_MARKER + compact(validate_positions(list(revealed))) + PREDICTION_MARKER


def prompt_for_composition(composition, revealed=()):
    return prompt_from_base(encode_input(composition), revealed)


def target_classes(reference, revealed):
    reference = set(validate_positions(list(reference)))
    revealed = set(validate_positions(list(revealed)))
    if not revealed <= reference:
        raise ValueError("partial track contains a non-reference position")
    remaining = sorted(reference - revealed)
    return remaining if remaining else [64]


def set_mass_loss(logits65, valid_classes):
    import torch
    if logits65.shape[-1] != 65 or not valid_classes or any(
            type(index) is not int or not 0 <= index < 65 for index in valid_classes):
        raise ValueError("invalid 65-class target set")
    return torch.logsumexp(logits65.float(), dim=-1) - torch.logsumexp(
        logits65.float()[..., valid_classes], dim=-1)


def factorized_losses(logits65, valid_classes, stop_loss_weight=1.0):
    """Set-mass note loss and binary stop loss, both from the same 65 logits."""
    import torch
    import torch.nn.functional as F
    if logits65.shape[-1] != 65 or not math.isfinite(stop_loss_weight) or stop_loss_weight < 0:
        raise ValueError("invalid factorized loss inputs")
    logits = logits65.float()
    complete = valid_classes == [64]
    if not complete and (not valid_classes or any(type(i) is not int or not 0 <= i < 64
                                                  for i in valid_classes)):
        raise ValueError("incomplete state requires valid note classes")
    note_logits = logits[..., :64]
    stop_logit = logits[..., 64] - torch.logsumexp(note_logits, dim=-1)
    stop_target = torch.ones_like(stop_logit) if complete else torch.zeros_like(stop_logit)
    stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stop_target)
    note_loss = (torch.zeros_like(stop_loss) if complete else
                 torch.logsumexp(note_logits, dim=-1) -
                 torch.logsumexp(note_logits[..., valid_classes], dim=-1))
    return {"total": note_loss + stop_loss_weight * stop_loss,
            "note": note_loss, "stop": stop_loss, "complete": complete}


def state_logits(model, tokenizer, device, base, revealed, output_ids):
    import torch
    ids = tokenizer.encode(prompt_from_base(base, revealed), add_special_tokens=False)
    if not ids or len(ids) > 8192:
        raise ValueError("V6 prompt is empty or exceeds context")
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    result = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    return result.logits[0, -1, output_ids]


def adjusted_logits(logits65, occupied=(), density=1.0, temperature=1.0):
    import torch
    if not math.isfinite(density) or density <= 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("density and temperature must be finite positive numbers")
    occupied = validate_positions(list(occupied))
    logits = logits65.float().clone() / temperature
    if logits.numel() != 65:
        raise ValueError("prediction logits must contain exactly 65 classes")
    logits[occupied] = -torch.inf
    original_end = torch.softmax(logits, dim=-1)[64].item()
    logits[64] -= math.log(density)
    adjusted_end = torch.softmax(logits, dim=-1)[64].item()
    return logits, original_end, adjusted_end


def generate_positions(model, tokenizer, device, composition, density=1.0,
                       temperature=1.0, seed=415, output_ids=None, logit_cache=None):
    import torch
    output_ids = output_ids or output_token_ids(tokenizer)
    base = encode_input(composition)
    occupied, diagnostics = set(), []
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(65):
            key = tuple(sorted(occupied))
            if logit_cache is not None and key in logit_cache:
                raw = logit_cache[key].to(device)
            else:
                raw = state_logits(model, tokenizer, device, base, occupied, output_ids)
                if logit_cache is not None:
                    logit_cache[key] = raw.detach().cpu()
            logits, original_end, adjusted_end = adjusted_logits(raw, occupied, density, temperature)
            choice = int(torch.multinomial(torch.softmax(logits, dim=-1), 1,
                                           generator=generator).item())
            diagnostics.append({"original_end_probability": original_end,
                                "adjusted_end_probability": adjusted_end,
                                "selected_class": choice})
            if choice == 64:
                return sorted(occupied), diagnostics, time.perf_counter() - started
            occupied.add(choice)
    raise RuntimeError("V6 sampling did not select END after all positions were occupied")


def reveal_order(row, seed=415):
    key = f"{seed}:{row['source']}:{row['target_track_id']}:{row.get('augmentation')}"
    rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest(), 16))
    order = validate_positions(list(row["target_positions"]))
    rng.shuffle(order)
    return order

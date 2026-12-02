"""Incremental V5 decoding with externally inserted countdown tokens."""
from copy import deepcopy
import json
import math
import time

from .target_format import COUNTDOWN_TOKENS, countdown, countdown_token_ids, end_marker_for


class CountdownGenerationError(ValueError):
    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


class CountdownStream:
    def __init__(self, requested, target_format):
        if type(requested) is not int or not 1 <= requested <= 64:
            raise ValueError("requested note count must be 1..64")
        if target_format not in ("positions-v1", "musical-v2"):
            raise ValueError("unsupported countdown target format")
        self.requested = requested
        self.target_format = target_format
        self.completed = 0
        self.raw = ""
        self.number = ""
        self.previous = -1
        self.phase = "number" if target_format == "positions-v1" else "header"
        self.depth = 0
        self.in_string = False
        self.escaped = False
        self.notes_open = False
        self.note_start = None
        self.note_done = False

    @property
    def ended(self):
        return self.raw.endswith("\n" + end_marker_for(self.target_format))

    def _position_allowed(self, piece):
        if self.phase == "end":
            ending = end_marker_for(self.target_format)
            return ending.startswith(self.raw.split("\n", 1)[-1] + piece)
        if self.phase != "number":
            return False
        candidate = self.number + piece
        steps = [str(step) for step in range(self.previous + 1, 64)]
        if piece.endswith((" ", "\n")):
            number, separator = candidate[:-1], piece[-1]
            if number not in steps:
                return False
            next_count = self.completed + 1
            return (separator == " " and next_count < self.requested or
                    separator == "\n" and next_count == self.requested)
        return candidate.isascii() and candidate.isdecimal() and any(
            step.startswith(candidate) for step in steps)

    def feed(self, piece, constrained=False):
        """Return a countdown after a complete note boundary, if one occurs."""
        if not piece or (constrained and self.target_format == "positions-v1" and
                         not self._position_allowed(piece)):
            raise ValueError("token is outside the countdown grammar")
        insertion = None
        for index, char in enumerate(piece):
            self.raw += char
            if self.target_format == "positions-v1":
                if self.phase == "number":
                    if char in " \n":
                        if self.number.isascii() and self.number.isdecimal() and \
                                0 <= int(self.number) <= 63:
                            self.previous = int(self.number)
                            self.completed += 1
                        self.number = ""
                        self.phase = "end" if char == "\n" else "number"
                        insertion = countdown(max(self.requested-self.completed, 0))
                    else:
                        self.number += char
            else:
                if self.in_string:
                    if self.escaped:
                        self.escaped = False
                    elif char == "\\":
                        self.escaped = True
                    elif char == '"':
                        self.in_string = False
                elif char == '"':
                    self.in_string = True
                elif char == "[":
                    if self.depth == 1 and not self.notes_open:
                        self.notes_open = True
                        insertion = countdown(max(self.requested-self.completed, 0))
                    elif self.depth == 2 and self.notes_open:
                        self.note_start = len(self.raw)-1
                    self.depth += 1
                elif char == "]":
                    if self.depth == 3 and self.notes_open:
                        try:
                            note = json.loads(self.raw[self.note_start:])
                            if (isinstance(note, list) and len(note) == 2 and
                                    type(note[0]) is int and 0 <= note[0] <= 63 and
                                    type(note[1]) in (int, float) and math.isfinite(note[1])):
                                self.completed += 1
                        except (TypeError, ValueError):
                            pass
                        self.note_done = True
                    elif self.depth == 2 and self.notes_open:
                        if constrained and self.completed != self.requested:
                            raise ValueError("constrained generation cannot close the note list early")
                        self.notes_open = False
                        insertion = countdown(max(self.requested-self.completed, 0))
                    self.depth -= 1
                elif char == "," and self.depth == 2 and self.notes_open and self.note_done:
                    if constrained and self.completed >= self.requested:
                        raise ValueError("constrained generation cannot add excess notes")
                    self.note_done = False
                    insertion = countdown(max(self.requested-self.completed, 0))
            if insertion is not None and index != len(piece)-1:
                raise ValueError("token crosses a note boundary before countdown insertion")
        return insertion


def generate_countdown(model, tokenizer, device, prefix_ids, requested,
                       target_format="positions-v1", constrained=False,
                       max_new_tokens=512, do_sample=False, temperature=.8,
                       top_p=.95, cancel_event=None, return_completion=False):
    """Generate one token at a time while retaining the model's KV cache."""
    import torch
    if do_sample and (not 0 < temperature <= 2 or not 0 < top_p <= 1):
        raise ValueError("temperature must be 0..2 and top-p must be 0..1")
    stream = CountdownStream(requested, target_format)
    marker_ids = countdown_token_ids(tokenizer)
    marker_by_text = dict(zip(COUNTDOWN_TOKENS, marker_ids))
    forbidden = set(marker_by_text.values())
    pieces = [tokenizer.decode([index], skip_special_tokens=False,
                               clean_up_tokenization_spaces=False)
              for index in range(len(tokenizer))]
    completion = []
    if target_format == "positions-v1":
        completion.append(marker_by_text[countdown(requested)])
    pending = list(prefix_ids) + completion
    past = None
    consumed = 0
    started = time.perf_counter()
    eos = False
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if cancel_event is not None and cancel_event.is_set():
                raise CountdownGenerationError("generation cancelled", {
                    "completed_notes": stream.completed, "eos": False})
            if consumed + len(pending) > 8192:
                break
            inputs = torch.tensor([pending], dtype=torch.long, device=device)
            output = model.peft_model(input_ids=inputs, past_key_values=past,
                                      attention_mask=torch.ones((1, consumed+len(pending)),
                                                                 dtype=torch.long, device=device),
                                      use_cache=True)
            consumed += len(pending)
            past = output.past_key_values
            pending = []
            choices = []
            for token in torch.argsort(output.logits[0, -1], descending=True).tolist():
                if token in forbidden:
                    continue
                if token == tokenizer.eos_token_id:
                    if not constrained or stream.ended:
                        choices.append((token, None, None))
                        if not do_sample:
                            break
                    continue
                candidate = deepcopy(stream)
                try:
                    extra = candidate.feed(pieces[token], constrained)
                except (ValueError, IndexError, TypeError):
                    continue
                choices.append((token, candidate, extra))
                if not do_sample:
                    break
            if not choices:
                raise CountdownGenerationError("no legal next token", {
                    "completed_notes": stream.completed, "eos": False})
            if do_sample:
                allowed_logits = torch.stack([output.logits[0, -1, token]
                                              for token, _, _ in choices]) / temperature
                probabilities = torch.softmax(allowed_logits, dim=0)
                cumulative = torch.cumsum(probabilities, dim=0)
                keep = int((cumulative - probabilities < top_p).sum().item())
                probabilities = probabilities[:keep]
                probabilities = probabilities / probabilities.sum()
                selected = int(torch.multinomial(probabilities, 1).item())
            else:
                selected = 0
            chosen, trial, insertion = choices[selected]
            completion.append(chosen)
            if chosen == tokenizer.eos_token_id:
                eos = True
                break
            stream = trial
            pending.append(chosen)
            if insertion is not None:
                inserted_id = marker_by_text[insertion]
                completion.append(inserted_id)
                pending.append(inserted_id)
            if len(prefix_ids) + len(completion) >= 8192:
                break
    trace = {"completed_notes": stream.completed, "requested_notes": requested,
             "eos": eos, "end_marker": stream.ended,
             "premature_termination": bool((eos or stream.ended) and
                                            stream.completed < requested),
             "excess_notes": stream.completed > requested,
             "generated_token_count": len(completion) - sum(t in forbidden for t in completion),
             "inserted_countdowns": sum(t in forbidden for t in completion)}
    if not eos or not stream.ended:
        raise CountdownGenerationError("model did not complete percussion target", trace)
    target = tokenizer.decode(completion[:-1], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
    result = (target, trace, time.perf_counter()-started)
    return result + (completion,) if return_completion else result

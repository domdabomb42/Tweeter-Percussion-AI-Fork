"""V5 targets: V4EA content with programmatically supplied note countdowns."""
import hashlib
import json
import re

from . import (END_MARKER, POSITIONS_END_MARKER, POSITIONS_MARKER,
               POSITIONS_VERSION, TARGET_MARKER, VERSION)
from .music import SCHEMA_SHA256, compact, encode_input, encode_target, decode_target
from percussion_generation_v3.data import parse_positions, serialize_positions

COUNTDOWN_TOKENS = tuple(f"[REMAINING_{n}]" for n in range(65))
_COUNTDOWN = re.compile(r"\[REMAINING_(?:[0-9]|[1-5][0-9]|6[0-4])\]")


def countdown(remaining):
    if type(remaining) is not int or not 0 <= remaining <= 64:
        raise ValueError("remaining note count must be 0..64")
    return COUNTDOWN_TOKENS[remaining]


def countdown_token_ids(tokenizer):
    ids = [tokenizer.encode(token, add_special_tokens=False) for token in COUNTDOWN_TOKENS]
    if any(len(item) != 1 for item in ids) or len({item[0] for item in ids}) != 65:
        raise ValueError("countdown tokens must be 65 distinct single token IDs")
    return [item[0] for item in ids]


def strip_countdowns(text):
    return _COUNTDOWN.sub("", text)


def add_countdowns(text, count, target_format):
    """Insert markers after note separators; removing them restores V4EA exactly."""
    if type(count) is not int or not 1 <= count <= 64:
        raise ValueError("requested note count must be 1..64")
    if target_format == "positions-v1":
        positions = parse_positions(text, allow_unordered=False)
        body = " ".join(countdown(max(count-index, 0)) + str(step)
                        for index, step in enumerate(positions))
        return body + "\n" + countdown(max(count-len(positions), 0)) + POSITIONS_END_MARKER
    if target_format == "musical-v2":
        if not text.endswith("\n" + END_MARKER):
            raise ValueError("musical target has no end marker")
        value = json.loads(text[:-(len(END_MARKER)+1)])
        if not isinstance(value, list) or len(value) != 6 or not isinstance(value[5], list):
            raise ValueError("invalid musical target structure")
        opening = compact(value[:5])[:-1] + ",["
        notes = ",".join(countdown(max(count-index, 0)) + compact(note)
                         for index, note in enumerate(value[5]))
        result = opening + notes + "]" + countdown(max(count-len(value[5]), 0)) + "]\n" + END_MARKER
        if strip_countdowns(result) != text:
            raise ValueError("musical countdown changed the original target")
        return result
    raise ValueError("unsupported V5 target format")


POSITIONS_SCHEMA_SHA256 = hashlib.sha256(
    (SCHEMA_SHA256 + ":v5-countdown-positions-v1:V4EA-MUSIC-INPUT-3+"
     "RHYTHM_TARGET=count+ascending decimal steps 0..63+remaining tokens 0..64+"
     "END_RHYTHM").encode("utf-8")
).hexdigest()
MUSICAL_SCHEMA_SHA256 = hashlib.sha256(
    (SCHEMA_SHA256 + ":v5-countdown-music-v1:remaining tokens 0..64").encode("utf-8")
).hexdigest()


def version_for(target_format):
    if target_format == "positions-v1":
        return POSITIONS_VERSION
    if target_format == "musical-v2":
        return VERSION
    raise ValueError("unsupported V4EA target format")


def format_for_version(version):
    if version == POSITIONS_VERSION:
        return "positions-v1"
    if version == VERSION:
        return "musical-v2"
    raise ValueError("unsupported V4EA target version")


def schema_for(target_format):
    if target_format == "positions-v1":
        return POSITIONS_SCHEMA_SHA256
    if target_format == "musical-v2":
        return MUSICAL_SCHEMA_SHA256
    raise ValueError("unsupported V4EA target format")


def end_marker_for(target_format):
    if target_format == "positions-v1":
        return POSITIONS_END_MARKER
    if target_format == "musical-v2":
        return END_MARKER
    raise ValueError("unsupported V4EA target format")


def prompt(composition, count, target_format="positions-v1"):
    if type(count) is not int or not 1 <= count <= 64:
        raise ValueError("target note count must be 1..64")
    prefix = encode_input(composition, count)
    if target_format == "positions-v1":
        return prefix + POSITIONS_MARKER + str(count) + "\n"
    if target_format == "musical-v2":
        return prefix + TARGET_MARKER
    raise ValueError("unsupported V4EA target format")


def encode(track, target_format):
    if target_format == "positions-v1":
        original = serialize_positions([note["step"] for note in track["notes"]])
        return add_countdowns(original, len(track["notes"]), target_format)
    if target_format == "musical-v2":
        original = encode_target(track) + "\n" + END_MARKER
        return add_countdowns(original, len(track["notes"]), target_format)
    raise ValueError("unsupported V4EA target format")


def decode(text, count, target_format, allowed_instruments=None, enforce_count=True):
    original = strip_countdowns(text)
    if add_countdowns(original, count, target_format) != text:
        raise ValueError("countdown sequence or placement is invalid")
    if target_format == "positions-v1":
        return parse_positions(original, requested_count=count if enforce_count else None)
    if target_format == "musical-v2":
        return decode_target(original.removesuffix("\n" + END_MARKER),
                             count if enforce_count else None,
                             allowed_instruments)
    raise ValueError("unsupported V4EA target format")

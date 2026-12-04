"""V6 conditioning schema: [tag, [[role, instrument, loop_ms, notes], ...]].

Tracks retain source order. The target track is removed before encoding.
Neither its count nor any target note appears in this structure.
"""
import hashlib
import json
from percussion_generation_v3.roles import role

INPUT_TAG = "V6-ONE-NOTE-INPUT-1"
SCHEMA_SHA256 = hashlib.sha256(__doc__.encode("utf-8")).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def encode_input(composition):
    tracks = []
    for track in composition.tracks:
        tracks.append([role(track), track["instrument"]["name"], track["timing"]["loop_ms"],
                       [[note["step"], note["pitch"]] for note in track["notes"]]])
    return compact([INPUT_TAG, tracks])

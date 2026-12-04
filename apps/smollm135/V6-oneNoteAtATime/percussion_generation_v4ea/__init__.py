"""Independent SmolLM2-135M one-note-at-a-time percussion experiment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT.parent
OUTPUT = ROOT / "output_oneNoteAtATime_v1"
V3_ROOT = MODEL_ROOT / "V3"
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))
from percussion_generation_v3 import data as _v3_data  # noqa: E402
from custom_training import MODEL_ID, MODEL_REVISION  # noqa: E402

VERSION = "v6-one-note-set-v1"

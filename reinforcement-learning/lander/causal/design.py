"""Common settings and archive helpers."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = tuple(range(41, 47))
ARMS = (
    "scratch",
    "effect",
    "plain_plain",
    "effect_effect",
    "plain_effect",
    "effect_plain",
)
CAP = 120
CHECK = 8
BLOCK = 4096
PRACTICE = 24
SHORT = 2048
LEARNERS = ("plain", "effect")


def baseline(root):
    """Use a fresh, local comparison when the reproducer trained one."""
    source = root / "baseline"
    return source if source.is_dir() else ROOT.parent / "return"


def read(file):
    return json.loads(file.read_text())


def write(file, data):
    tmp = file.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

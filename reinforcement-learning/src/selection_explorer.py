"""Embed actual gameplay notebooks and their measured endpoints for offline inspection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from selection_results import read


def notes(path):
    data = path.read_bytes()
    offset = 8 + int.from_bytes(data[:8], "little")
    tensor = json.loads(data[8:offset])["notes"]
    assert tensor["dtype"] == "F16" and tensor["data_offsets"][0] == 0
    return np.frombuffer(data, dtype="<f2", offset=offset).reshape(tensor["shape"])


def make(root, split="confirm"):
    states = {}
    for f in sorted((root / split).glob("*/real.json")):
        pool = notes(f.with_suffix(".safetensors"))
        seed = f.parent.name
        entry = read(f)
        study = {}
        for sel in entry["entries"]:
            method = sel["method"]
            if method not in ("uniform", "coverage", "weighted"):
                continue
            block = pool[sel["index"], :64]
            study[f"{method}-{sel['draw']}"] = {
                "x": block.astype(float).round(5).tolist(),
                "flip": sel["vulnerability"][:64],
                "scores": {},
            }
        states[seed] = {"sets": study, "counts": entry["pool_action_counts"]}
    with (root / "scores.csv").open() as f:
        for row in csv.DictReader(f):
            if (
                row["split"] != split
                or row["source"] != "real"
                or row["history"] != "former"
                or row["steps"] != "512"
            ):
                continue
            key = row["method"] + "-" + row["draw"]
            if key not in states[row["seed"]]["sets"] or row["notes"] not in (
                "16",
                "64",
            ):
                continue
            states[row["seed"]]["sets"][key]["scores"][row["notes"]] = [
                int(row["landing_count"]),
                int(row["course_count"]),
            ]
    for s in states.values():
        assert len(s["sets"]) == 7
        assert all(set(v["scores"]) == {"16", "64"} for v in s["sets"].values())
    data = json.dumps(states, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("selection_explorer.html").read_text()
    (root / "explorer.html").write_text(template.replace("/*NOTES*/{}", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    make(p.parse_args().folder)

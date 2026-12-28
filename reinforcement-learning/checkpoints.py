"""Verify and import optional rl-v1 ZIPs from GitHub Releases, without network access."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def unpack(path):
    catalog = json.loads((ROOT / "checkpoints.json").read_text())
    if path.name not in catalog:
        raise ValueError("Expected one of " + ", ".join(catalog))
    entry = catalog[path.name]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            if source.namelist() != entry["checkpoints"]:
                raise ValueError("Unexpected archive contents")
            for name in source.namelist():
                output = ROOT / name
                if (
                    not output.resolve().is_relative_to(ROOT)
                    or output.suffix != ".safetensors"
                ):
                    raise ValueError(name)
                if output.exists():
                    print("Already present", name)
                    continue
                output.parent.mkdir(exist_ok=True, parents=True)
                with source.open(name) as src, output.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                print("Restored", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, nargs="+")
    for archive in p.parse_args().archives:
        unpack(archive)

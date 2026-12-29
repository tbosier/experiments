"""Package recorded results and optional checkpoints, or restore verified archives offline."""

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
FOLDERS = ("pilot", "main", "confirmation", "sleep", "maps", "probe")


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive_for(path):
    if path.suffix == ".msgpack":
        return (
            "unlock-"
            + ("confirmation" if path.parts[0] == "confirmation" else "study")
            + ".zip"
        )
    if (
        path.name.startswith("policy-")
        and path.suffix == ".safetensors"
        and not (path.parts[0] == "main" and path.parts[1].startswith("full-"))
    ):
        return "unlock-policies.zip"
    return ""


def pack():
    source = ROOT / "runs"
    DATA.mkdir(exist_ok=False)
    records = []
    bundles = {}
    for top in FOLDERS:
        for file in sorted((source / top).rglob("*")):
            if not file.is_file():
                continue
            rel = file.relative_to(source)
            arc = archive_for(rel)
            if arc:
                bundles.setdefault(arc, []).append(rel)
                target = file
            else:
                target = DATA / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if (
                    file.suffix == ".npz"
                    and file.name != "maps.npz"
                    and file.name != "held-out.npz"
                ):
                    with np.load(file, allow_pickle=False) as a:
                        original = dict(a)
                    np.savez_compressed(target, **original)
                    with np.load(target, allow_pickle=False) as b:
                        assert all(np.array_equal(x, b[k]) for k, x in original.items())
                else:
                    shutil.copyfile(file, target)
            records.append((str(rel), target.stat().st_size, sha(target), arc))
    with (DATA / "files.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(("path", "bytes", "sha256", "archive"))
        out.writerows(records)
    archives = {}
    for name, paths in bundles.items():
        zip_path = source / name
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as z:
            for path in paths:
                z.write(source / path, str(path))
        archives[name] = {
            "sha256": sha(zip_path),
            "bytes": zip_path.stat().st_size,
            "count": len(paths),
        }
        print(name, archives[name])
    (DATA / "archives.json").write_text(json.dumps(archives, indent=2) + "\n")


def inventory():
    with (DATA / "files.csv").open() as f:
        return list(csv.DictReader(f))


def verify():
    count = 0
    for r in inventory():
        file = DATA / r["path"]
        if not file.exists() and r["archive"]:
            continue
        if file.stat().st_size != int(r["bytes"]) or sha(file) != r["sha256"]:
            raise ValueError(f"Changed file {file}")
        count += 1
    print("Verified", count, "files")


def restore(archive):
    summary = json.loads((DATA / "archives.json").read_text())[archive.name]
    if sha(archive) != summary["sha256"]:
        raise ValueError("Archive checksum differs")
    records = {r["path"]: r for r in inventory() if r["archive"] == archive.name}
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != list(records):
            raise ValueError("Unexpected files")
        for name, row in records.items():
            path = DATA / name
            if (
                not path.resolve().is_relative_to(DATA)
                or archive_for(Path(name)) != archive.name
            ):
                raise ValueError(name)
            if not path.exists():
                data = z.read(name)
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError(name)
                with path.open("xb") as out:
                    out.write(data)
            if sha(path) != row["sha256"]:
                raise ValueError(name)
    print("Verified and restored", len(records), "files from", archive.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", action="store_true")
    p.add_argument("downloads", type=Path, nargs="*")
    args = p.parse_args()
    if args.pack:
        pack()
    for file in args.downloads:
        restore(file)
    verify()

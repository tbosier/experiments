"""Reproduce the SmolLM2 experiments without overwriting the published results."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "experiment", choices=["chain", "sizes", "book", "all", "reports", "test"]
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
        TOKENIZERS_PARALLELISM="false",
    )
    if args.experiment == "test":
        subprocess.run([sys.executable, "-m", "unittest", "-v"], cwd=ROOT, check=True)
        return
    from book_report import report as book_report
    from chain_report import report as chain_report
    from report import report as sizes_report

    out = (
        args.out.resolve()
        if args.out
        else ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    if any(
        out.is_relative_to(ROOT / n) for n in ("smol135", "smol360", "chain", "book")
    ):
        p.error("Choose a new folder outside the archived data.")
    out.mkdir(exist_ok=False, parents=True)
    print("Output", out, flush=True)
    shutil.copyfile(ROOT / "README.md", out / "README.md")
    if args.experiment == "reports":
        for name in ("smol135", "smol360", "chain", "book"):
            dest = out / name
            dest.mkdir()
            for f in (ROOT / name).glob("*"):
                if f.suffix in (".npz", ".json"):
                    shutil.copyfile(f, dest / f.name)

    def launch(script, data, work, *extra):
        cmd = [sys.executable, script, data, work, "--device", args.device, *extra]
        subprocess.run(cmd, cwd=ROOT, check=True)

    if args.experiment in ("chain", "all"):
        path = out / "chain"
        work = out / "weights" / "chain"
        launch("chain.py", path, work)
        launch("ablate.py", path, work)
        launch("controls.py", path, work, "--stage", "stream")
    if args.experiment in ("chain", "all", "reports"):
        shutil.copyfile(ROOT / "chain/README.md", out / "chain/README.md")
        chain_report(out / "chain")
    if args.experiment in ("book", "all"):
        path = out / "book"
        work = out / "weights" / "book"
        prior = out / "weights" / "chain"
        extra = ["--stream", out / "chain"] if args.experiment == "all" else []
        launch("book_source.py", work, prior, *extra)
        launch("book.py", path, work, prior)
        shutil.copyfile(work / "sources.npz", path / "sources.npz")
        launch("book.py", path, work, prior, "--controls")
        launch("book_steps.py", path, work, prior)
        launch("book_export.py", path, work, prior)
    if args.experiment in ("book", "all", "reports"):
        shutil.copyfile(ROOT / "book/README.md", out / "book/README.md")
        book_report(out / "book")
    if args.experiment in ("sizes", "all"):
        for size in ("135", "360"):
            path = out / ("smol" + size)
            work = out / "weights" / size
            extra = ["--seeds", "73"] if size == "360" else []
            launch("wiki.py", path, work, "--size", size + "M", *extra)
            launch("compress.py", path, work)
            launch("controls.py", path, work)
    if args.experiment in ("sizes", "all", "reports"):
        sizes_report(out)
    print("Done", out)


if __name__ == "__main__":
    main()

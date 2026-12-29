"""Run a study using the bundled starting state and offline planner responses."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = (
    "mazes",
    "curricula",
    "sleep",
    "compiler",
    "lander",
    "relay",
    "connections",
    "timing",
    "lifetime",
    "childhood",
)
REPORTS = (
    "analyze",
    "curriculum_report",
    "sleep_report",
    "compiler_report",
    "lander_report",
    "relay_report",
    "connections_report",
    "timing_report",
    "lifetime_report",
    "child_report",
)


def execute(*args):
    print("→ python", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def script(name, *args):
    execute(f"src/{name}.py", *args)


def report_copy(out):
    execute("inventory-transfer/report.py", "--out", out / "inventory-transfer")
    execute("dispatch-maze/report.py", "--out", out / "dispatch-maze")
    execute("delayed-recall/report.py", "--out", out / "delayed-recall")
    execute("skill-growth/report.py", "--out", out / "skill-growth")
    execute("unlock-pickup/report.py", "--out", out / "unlock-pickup")
    for name, program in zip(STUDIES, REPORTS, strict=True):
        folder = out / name
        shutil.copytree(
            ROOT / name,
            folder,
            ignore=shutil.ignore_patterns("runs", ".venv", "__pycache__"),
        )
        for old in ("REPORT.md", "comparison.png", "learning.png", "sleep.png"):
            (folder / old).unlink(missing_ok=True)
        if name == "childhood":
            for old in ("REPORT.md", "scores.csv", "stop/scores.csv"):
                (folder / "mixed" / old).unlink(missing_ok=True)
            for old in ("REPORT.md", "scores.csv", "checkpoints.csv"):
                (folder / "eleven" / old).unlink(missing_ok=True)
            script("eleven_report", folder / "eleven")
        if name == "lander":
            for old in (
                "REPORT.md",
                "curves.csv",
                "differences.csv",
                "trials.csv",
                "sleep.csv",
                "retention.csv",
                "inflight.csv",
                "wiring.csv",
                "dreams.csv",
                "comparison.svg",
                "order.csv",
            ):
                (folder / "adaptation" / old).unlink(missing_ok=True)
            execute(
                "lander/adaptation/report.py",
                "--out",
                folder / "adaptation",
                "--interactive",
            )
            for old in (
                "REPORT.md",
                "comparison.svg",
                "trials.csv",
                "curves.csv",
                "drills.csv",
                "drill_curves.csv",
                "responses.csv",
                "differences.csv",
                "holdout.csv",
                "holdout_differences.csv",
            ):
                (folder / "causal" / old).unlink(missing_ok=True)
            execute("lander/causal/report.py", "--out", folder / "causal")
            for old in ("REPORT.md", "scores.csv", "checkpoints.csv", "comparison.svg"):
                (folder / "return" / old).unlink(missing_ok=True)
            script("return_report", folder / "return")
            for old in (
                "REPORT.md",
                "scores.csv",
                "differences.csv",
                "contents.csv",
                "comparison.svg",
                "explorer.html",
            ):
                (folder / "selection" / old).unlink(missing_ok=True)
            script("selection_report", folder / "selection")
        script(program, folder)
        if not (folder / "REPORT.md").is_file():
            raise RuntimeError(f"Report missing for {name}")


def town_eleven(out, device):
    published = ROOT / "childhood/eleven"
    shutil.copytree(published / "bases", out / "bases")
    common = ("--device", device or "cuda", "--bases", out / "bases")
    script("eleven", out / "wake", *common)
    script("eleven_local", out / "local", *common)
    script("eleven_sleep", out / "tune16", *common, "--wake", out / "wake")
    for steps in (16, 64, 128, 256):
        script(
            "eleven_sleep",
            out / f"cue{steps}",
            *common,
            "--wake",
            out / "local",
            "--steps",
            steps,
        )
    script("eleven_verify", out, "--device", device or "cuda")
    script("eleven_report", out)
    shutil.copyfile(published / "README.md", out / "README.md")


def revisit(out, device):
    for program in ("lander_return", "return_sleep", "return_flight", "return_drills"):
        script(program, out, "--device", device or "cuda")
    script("return_report", out)
    for file in ("README.md", "DESIGN.md"):
        shutil.copyfile(ROOT / "lander/return" / file, out / file)


def notebooks(out):
    """Repeat the selection study with CUDA and one serial Box2D driver."""
    template = ROOT / "lander/selection"
    (out / "confirm").mkdir(parents=True)
    shutil.copyfile(template / "protocol.json", out / "confirm/protocol.json")
    script("selection_replay", out)
    script("selection_eval", out / "archived")
    script("selection_pick", out)
    script("selection_train", out, "screen")
    script("selection_eval", out / "screen")
    script("selection_prepare", out)
    script("selection_train", out, "confirm")
    script("selection_reference", out)
    for split in ("confirm", "reference"):
        script("selection_eval", out / split)
    script("selection_curve", out)
    for split in ("archived_mid", "confirm_mid"):
        script("selection_eval", out / split)
    script("selection_report", out)
    for name in ("PLAN.md", "DESIGN.md", "FOLLOWUP.md", "protocol.json"):
        shutil.copyfile(template / name, out / name)


def study(name, out, opts):
    preferred = opts.device
    if name == "childhood" and preferred is None:
        import torch

        preferred = "cuda" if torch.cuda.is_available() else "cpu"
    device = ("--device", preferred or "cpu")
    if name == "mazes":
        script("experiment", "--out", out, *device)
        script("sequence", out, *device)
        script("holdout", out, *device)
        script("recall", out, "--verify")
    elif name == "curricula":
        script("curriculum", "--out", out, *device)
        for program in ("transfer", "rehearse", "revisit", "compose"):
            script(program, out, *device)
        script("memory", out)
        script("verify_curriculum", out)
    elif name == "sleep":
        script("sleep_logic", "curricula", out, *device)
        script("sleep_policy", out, *device)
        script("verify_sleep", "curricula", out)
    elif name == "compiler":
        options = ["--native"] if opts.native else []
        script("sleep_experiment", out, *device, *options)
        script("sleep_protect", out, *device)
    elif name == "lander":
        for arm in ("scratch", "skills"):
            script(
                "lander_ppo",
                out / arm,
                "--arms",
                arm,
                "--seeds",
                *range(41, 53),
                "--workers",
                opts.workers,
            )
        script("lander_verify", out, "--workers", opts.workers)
    elif name == "relay":
        for folder, radius in ((out, "0.20"), (out / "precision", "0.10")):
            script("relay_ppo", folder, "--radius", radius, *device)
            script("relay_sleep", folder, *device)
            script("relay_landings", folder, "--workers", opts.workers)
        script("relay_compact", out, *device)
        script("relay_verify", out)
    elif name == "connections":
        for program in (
            "connections",
            "connections_probe",
            "connections_extra",
            "connections_pairs",
        ):
            script(program, out, "--workers", opts.workers)
        script("connections_clock", out)
    elif name == "childhood":
        script("childhood", out, *device)
        script("child_practice", out / "repetition", *device)
        script("child_budget", out / "budget", *device)
        script("child_confirm", out / "confirm", *device)
        script("child_joint", out / "combined", *device)
        script("child_mixed", out / "mixed", *device)
        script("child_mixed", out / "mixed/stop", *device, "--first-pass")
        shutil.copyfile(ROOT / name / "mixed/README.md", out / "mixed/README.md")
        shutil.copyfile(ROOT / name / "README.md", out / "README.md")
    elif name == "lifetime":
        script("lifetime", out, "--workers", opts.workers)
    elif name == "timing":
        script("timing", out, *device)
        script("timing_landings", out, "--workers", opts.workers)
    script(REPORTS[STUDIES.index(name)], out)
    shutil.copyfile(ROOT / name / "DESIGN.md", out / "DESIGN.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "test",
            "smoke",
            "reports",
            "bench",
            "eleven",
            "revisit",
            "notebooks",
            *STUDIES,
            "all",
        ],
    )
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Notebooks requires CUDA. Eleven and revisit default to CUDA. Childhood uses CUDA when available. Other studies default to CPU.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 4),
        help="CPU simulation processes",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New output directory. Defaults to a dated directory under runs/.",
    )
    p.add_argument(
        "--native",
        action="store_true",
        help="Also build and run the optional Martin backend.",
    )
    opts = p.parse_args()
    if opts.workers < 1:
        p.error("Need at least one simulation worker.")
    if opts.action == "notebooks" and opts.device == "cpu":
        p.error("Notebooks uses CUDA graphs. Use reports for CPU-only analysis.")
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    if opts.action == "test":
        execute("-m", "unittest", "discover", "-s", "src", "-v")
        return
    out = (
        opts.out.resolve()
        if opts.out
        else ROOT / "runs" / f"{opts.action}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    if out.exists() or any(out.is_relative_to(ROOT / n) for n in (*STUDIES, "src")):
        p.error("Choose a new folder outside the published studies and source tree.")
    out.parent.mkdir(exist_ok=True, parents=True)
    print("Output", out, flush=True)
    if opts.action == "smoke":
        script(
            "experiment",
            "--out",
            out / "mazes",
            "--device",
            "cpu",
            "--seeds",
            4,
            "--steps",
            40,
            "--pre-steps",
            30,
        )
        script("recall", out / "mazes", "--verify")
        script("smoke", out)
    elif opts.action == "reports":
        report_copy(out)
    elif opts.action == "bench":
        script("sleep_bench", out)
    elif opts.action == "eleven":
        town_eleven(out, opts.device)
    elif opts.action == "revisit":
        revisit(out, opts.device)
    elif opts.action == "notebooks":
        notebooks(out)
    elif opts.action == "all":
        for name in STUDIES:
            study(name, out / name, opts)
        town_eleven(out / "childhood/eleven", opts.device)
        revisit(out / "lander/return", opts.device)
        if opts.device == "cuda":
            notebooks(out / "lander/selection")
    else:
        study(opts.action, out, opts)
    print("Done", out)


if __name__ == "__main__":
    main()

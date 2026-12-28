"""Tiny training run with real saved inputs. No external services required."""

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from lander_ppo import envs, evaluate, model
from relay_plan import ROOT, source_path
from relay_ppo import STRIDE, run
from sleep_compiler import compile_rules, parse, run_graph


def smoke(out):
    torch.set_num_threads(1)
    graph, _ = compile_rules(parse((ROOT / "compiler/library.rules").read_text()))
    np.testing.assert_array_equal(run_graph(graph, "f0", np.arange(4)), [0, 1, 1, 0])
    agent = model(64, 4)
    agent.load_state_dict(load_file(source_path("graduate", 41)))
    worlds = envs(2)
    try:
        land = evaluate(agent, worlds, [912345, 912346])
        if not np.isfinite(land).all():
            raise RuntimeError("Non-finite lander score")
        print("Two Box2D scores", land[:, 0].round(1))
    finally:
        for world in worlds:
            world.close()
    run(
        out / "relay",
        ROOT / "relay/wiring.json",
        [41],
        ["scratch", "000", "111"],
        STRIDE,
        torch.device("cpu"),
        n_eval=16,
        n_test=32,
    )
    with np.load(out / "relay/measurements.npz") as z:
        assert z["initial"].shape == (3, 1, 32)
        print(
            "Check only. Captures before flight training",
            z["initial"].mean((1, 2)).round(2),
        )


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))

"""Change both goal and walls repeatedly, transferring only the first qualifying checkpoint."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from learner import World, concatenate, evaluate, initial, sync, test_policy, train_maze
from tasks import CELLS, generate, move_goal, pack_actions, unpack_actions

CONDITIONS = ("fresh", "continual", "logic_then_continual", "symbols_then_continual")
COUNT = len(CONDITIONS)


class FirstPass:
    """The GPU keeps the batch full. Later updates to completed rows are discarded."""

    def __init__(self, state):
        self.saved = {key: torch.empty_like(t) for key, t in state.items()}
        self.streak = torch.zeros_like(state["b2"][:, 0, 0], dtype=torch.long)
        self.at = torch.full_like(self.streak, -1)
        self.hit = torch.zeros_like(self.streak, dtype=torch.bool)
        self.score = torch.empty_like(state["b2"][:, 0, 0])

    @torch.no_grad()
    def __call__(self, step, success, net, last):
        self.streak = (self.streak + 1) * (success >= 0.9)
        take = (self.at == -1) & ((self.streak >= 3) | last)
        self.hit |= take & (self.streak >= 3)
        self.at.masked_fill_(take, step)
        self.score = torch.where(take, success, self.score)
        for name, t in self.saved.items():
            torch.where(take[:, None, None], net.params[name], t, out=t)


@torch.no_grad()
def archive(folder, stage, tracker, world, cfg):
    state = tracker.saved
    scores = test_policy(state, world, copies=COUNT)
    np.testing.assert_array_equal(scores, tracker.score.cpu().numpy())
    # Archive every table plus a full neural example per condition for the first seed.
    q = evaluate(state, world.groups(COUNT)[0])
    actions = q.view(COUNT * cfg.seeds, CELLS, 4).argmax(2).cpu().numpy()
    path = folder / f"maze_{stage:02}.bin"
    path.write_bytes(pack_actions(actions))
    np.testing.assert_array_equal(unpack_actions(path.read_bytes()), actions.ravel())
    model = {k: t[:: cfg.seeds].cpu().contiguous() for k, t in state.items()}
    save_file(model, folder / f"maze_{stage:02}.safetensors")
    return scores.reshape(COUNT, cfg.seeds)


def sequence(run, length, device):
    meta = json.loads((run / "run.json").read_text())
    cfg = SimpleNamespace(**meta["config"])
    n = cfg.seeds
    folder = run / "sequence"
    folder.mkdir()
    seeds = range(cfg.first, cfg.first + n)
    started = sync(device)
    base = initial(seeds, device)
    logic = load_file(
        run / "skills" / "bandit" / "logic.safetensors", device=str(device)
    )
    symbols = load_file(
        run / "skills" / "bandit" / "symbols.safetensors", device=str(device)
    )
    previous = concatenate(base, logic, symbols)
    old_goals = None
    data = {k: [] for k in ("edges", "goals", "at", "hit", "zero", "saved", "elapsed")}
    for stage in range(1, length + 1):
        mazes = [generate(s, stage) for s in seeds]
        if old_goals is not None:
            # Stage 2 matches the moved-goal branch of the full-budget test.
            offset = 0 if stage == 2 else stage * 10_000_000
            mazes = [
                move_goal(replace(m, goal=g), s + offset)
                for m, g, s in zip(mazes, old_goals, seeds)
            ]
        old_goals = [m.goal for m in mazes]
        world = World(mazes, device)
        if stage == 1:
            first = world
        state = concatenate(base, previous)
        tracker = FirstPass(state)
        _, curve, seconds = train_maze(
            state, world, cfg, stage, COUNT, on_check=tracker
        )
        previous = {k: t[n:] for k, t in tracker.saved.items()}
        data["edges"].append(np.stack([m.edges for m in mazes]))
        data["goals"].append(old_goals)
        data["at"].append(tracker.at.cpu().numpy().reshape(COUNT, n) * cfg.batch)
        data["hit"].append(tracker.hit.cpu().numpy().reshape(COUNT, n))
        data["zero"].append(curve[:, 0].reshape(COUNT, n))
        data["saved"].append(archive(folder, stage, tracker, world, cfg))
        data["elapsed"].append(seconds[-1])
        print(
            f"Maze {stage:2} | interactions {np.mean(data['at'][-1], 1)} "
            f"| reached {np.sum(data['hit'][-1], 1)}",
            flush=True,
        )
    data["return_to_first"] = test_policy(tracker.saved, first, COUNT).reshape(COUNT, n)
    data["seconds"] = sync(device) - started
    data["conditions"] = CONDITIONS
    data["seeds"] = list(seeds)
    np.savez_compressed(folder / "sequence.npz", **data)
    print(
        f"Final agent on maze 1 {data['return_to_first'].mean(1).round(3)} "
        f"| {data['seconds']:.2f}s"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--length", type=int, default=10)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    if args.length < 2:
        p.error("Use at least two mazes")
    if args.device == "cpu":
        torch.set_num_threads(4)
    sequence(args.run, args.length, torch.device(args.device))

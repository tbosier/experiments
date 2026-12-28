"""Use the archived Q function or the 16-byte policy with no further training."""

import argparse
import json
from pathlib import Path

import numpy as np

from tasks import CELLS, DIM, NAMES, OPEN, SIDE, Maze, rollout, unpack_actions


class Library:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / "run.json").read_text())
        self.data = dict(np.load(self.root / "data.npz"))
        self.seeds = list(self.data["seeds"])
        self.cases = self.meta["cases"]
        self.skills = self.root / "skills"
        self.reader = np.unpackbits(
            np.fromfile(self.skills / "bandit" / "reader.bin", dtype=np.uint8),
            bitorder="little",
        ).reshape(len(self.seeds), 64)

    def maps(self, stage):
        layout = "B" if stage == "moved" else stage
        fields = [
            self.data[stage + "_goals"],
            self.data[layout + "_edges"],
            self.data[layout + "_codes"],
        ]
        return [Maze(int(goal), edge, code) for goal, edge, code in zip(*fields)]

    def table(self, stage, case):
        """Returns all seeds. No PyTorch or original observation encoder needed."""
        raw = (self.skills / stage / "actions.bin").read_bytes()
        all_actions = unpack_actions(raw).reshape(
            len(self.cases), len(self.seeds), CELLS
        )
        return all_actions[self.cases.index(case)]

    def network(self, stage, case, mazes):
        """Load frozen networks and run inference on CPU, including on other layouts."""
        import torch
        from safetensors.torch import load_file

        from learner import evaluate

        weights = load_file(self.skills / stage / f"{case}.safetensors")
        decoded = case == "gates_reader"
        view = "plain" if decoded else case.split("_")[0]
        features = np.stack([m.features(view) for m in mazes])
        if decoded:
            for i, m in enumerate(mazes):
                features[i, :, :, OPEN] = np.where(self.reader[i, m.codes], 1, -1)
        x = torch.from_numpy(features).reshape(len(mazes), -1, DIM)
        return evaluate(weights, x).view(len(mazes), CELLS, 4).argmax(2).numpy()


class SequenceLibrary:
    def __init__(self, root):
        self.folder = Path(root) / "sequence"
        self.data = dict(np.load(self.folder / "sequence.npz"))
        self.cases = list(self.data["conditions"])
        self.count, self.seeds = len(self.data["at"]), list(self.data["seeds"])

    def maps(self, stage):
        return [
            Maze(int(g), e, None)
            for g, e in zip(
                self.data["goals"][stage - 1],
                self.data["edges"][stage - 1],
                strict=True,
            )
        ]

    def tables(self, stage):
        raw = (self.folder / f"maze_{stage:02}.bin").read_bytes()
        return unpack_actions(raw).reshape(len(self.cases), len(self.seeds), CELLS)

    def networks(self, stage, maze):
        import torch
        from safetensors.torch import load_file

        from learner import evaluate

        weights = load_file(self.folder / f"maze_{stage:02}.safetensors")
        x = torch.from_numpy(maze.features("plain")).reshape(1, -1, DIM)
        return (
            evaluate(weights, x.expand(len(self.cases), -1, -1))
            .view(-1, CELLS, 4)
            .argmax(2)
            .numpy()
        )

    def verify(self):
        for stage in range(1, self.count + 1):
            mazes = self.maps(stage)
            tables = self.tables(stage)
            for i, group in enumerate(tables):
                np.testing.assert_allclose(
                    score(mazes, group), self.data["saved"][stage - 1, i], atol=1e-6
                )
            net_scores = score(
                [mazes[0]] * len(self.cases), self.networks(stage, mazes[0])
            )
            np.testing.assert_allclose(
                net_scores, self.data["saved"][stage - 1, :, 0], atol=1e-6
            )
        print(
            f"Verified {self.count * len(self.seeds) * len(self.cases):,} sequence tables "
            f"and {self.count * len(self.cases)} example networks."
        )


def score(mazes, policies):
    # Independent of the GPU's repeated squaring evaluator.
    values = []
    for maze, policy in zip(mazes, policies, strict=True):
        count = sum(
            rollout(maze, policy, start)[1]
            for start in range(CELLS)
            if start != maze.goal
        )
        values.append(count / (CELLS - 1))
    return np.array(values)


def verify(lib):
    import torch
    from safetensors.torch import load_file

    from learner import extract_reader

    torch.set_num_threads(4)
    reader = extract_reader(
        load_file(lib.skills / "bandit" / "logic.safetensors"), torch.device("cpu")
    )
    np.testing.assert_array_equal(lib.reader, reader)
    metrics = {}
    a, b = lib.maps("A"), lib.maps("B")
    for case_id, case in enumerate(lib.cases):
        for stage, mazes, key in (("A", a, "A"), ("B", b, "B_warm")):
            expected = lib.data[key][case_id, :, -1]
            table = lib.table(stage, case)
            as_network = lib.network(stage, case, mazes)
            np.testing.assert_allclose(score(mazes, table), expected, atol=1e-6)
            np.testing.assert_allclose(score(mazes, as_network), expected, atol=1e-6)
        on_b = score(b, lib.network("A", case, b))
        back = score(a, lib.network("B", case, a))
        np.testing.assert_allclose(on_b, lib.data["B_warm"][case_id, :, 0], atol=1e-6)
        np.testing.assert_allclose(back, lib.data["A_after_B"][case_id], atol=1e-6)
        metrics[case] = {
            "A_table_on_B": score(b, lib.table("A", case)).tolist(),
            "A_net_on_B": on_b.tolist(),
            "B_net_on_A": back.tolist(),
        }
        print(
            f"{case:16} A table on B {np.mean(metrics[case]['A_table_on_B']):.1%}  "
            f"A net on B {on_b.mean():.1%}  B net on A {back.mean():.1%}"
        )
    print(
        f"Verified {2 * len(lib.cases) * len(lib.seeds):,} saved policies in both forms."
    )
    (lib.root / "recall.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if (lib.root / "sequence" / "sequence.npz").exists():
        SequenceLibrary(lib.root).verify()


def draw(maze, path):
    print("+" + "---+" * SIDE)
    for row in range(SIDE):
        line, bottom = "|", "+"
        for col in range(SIDE):
            u = row * SIDE + col
            mark = (
                "G"
                if u == maze.goal
                else "S"
                if u == path[0]
                else "*"
                if u in path
                else " "
            )
            line += f" {mark} " + ("|" if maze.edges[u, 1] == u else " ")
            bottom += ("---" if maze.edges[u, 2] == u else "   ") + "+"
        print(line)
        print(bottom)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--case")
    origin = p.add_mutually_exclusive_group()
    origin.add_argument("--skill", choices=["A", "B"], default="A")
    origin.add_argument("--sequence", type=int, metavar="NUMBER")
    p.add_argument("--on", choices=["A", "B", "moved"])
    p.add_argument("--use", choices=["network", "table"], default="table")
    p.add_argument("--start", type=int, choices=range(CELLS), metavar="CELL")
    args = p.parse_args()
    if args.verify:
        verify(Library(args.run))
        return
    seq = args.sequence
    lib = Library(args.run) if seq is None else SequenceLibrary(args.run)
    if not args.case:
        args.case = "plain_scratch" if seq is None else "continual"
    if args.case not in lib.cases:
        p.error(f"Choose one of {lib.cases}")
    if args.seed is not None and args.seed not in lib.seeds:
        p.error(f"Choose a seed in {lib.seeds[0]}..{lib.seeds[-1]}")
    i = 0 if args.seed is None else lib.seeds.index(args.seed)
    if seq is not None:
        if args.on is not None or not 1 <= seq <= lib.count:
            p.error(f"Use --sequence 1..{lib.count} without --on")
        if i and args.use == "network":
            p.error(
                f"Sequence networks are archived for seed {lib.seeds[0]}. Every seed has a table."
            )
        maze = lib.maps(seq)[i]
        case_id = lib.cases.index(args.case)
        policy = (
            lib.networks(seq, maze)[case_id]
            if args.use == "network"
            else lib.tables(seq)[case_id, i]
        )
        label = f"Sequence maze {seq}"
    else:
        mazes = lib.maps(args.on or args.skill)
        maze = mazes[i]
        if args.use == "network":
            policy = lib.network(args.skill, args.case, mazes)[i]
        else:
            policy = lib.table(args.skill, args.case)[i]
        label = f"Skill {args.skill} on {args.on or args.skill}"
    start = args.start if args.start is not None else int(maze.distances().argmax())
    path, success = rollout(maze, policy, start)
    draw(maze, path)
    directions = "".join(NAMES[policy[s]] for s in path[:-1])
    print(f"{label}, {args.case}, seed {lib.seeds[i]}, {args.use}")
    print(
        f"{directions} | {'goal reached' if success else 'cycle'} in {len(path) - 1} steps | "
        f"shortest {maze.distances()[start]} | all starts {score([maze], [policy])[0]:.1%}"
    )


if __name__ == "__main__":
    main()

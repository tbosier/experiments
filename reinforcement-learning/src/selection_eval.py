"""Score saved policies in Gymnasium and on paired, previously unseen relay courses."""

import argparse
from pathlib import Path

import numpy as np
import torch

import lander_return as back
import relay_fuse
import relay_world as rw
from selection_replay import (
    GPU,
    clock,
    digest,
    init,
    load,
    output,
    read,
    rng,
    save,
    tagged,
)


def starts(split):
    split = split.removesuffix("_mid")
    if split == "reference":
        split = "confirm"
    origin = {"archived": 9120000, "screen": 9130000, "confirm": 9140000}[split]
    return list(range(origin, origin + 100)), list(range(origin + 501, origin + 533))


def courses(out, split):
    if split.endswith("_mid"):
        source = split.removesuffix("_mid")
        return courses(out.parent / source, source)
    if split == "reference":
        # Reuse the same held-out starts used for the students.
        return courses(out.parent / "confirm", "confirm")
    key = {"archived": 8541001, "screen": 8541002, "confirm": 8541003}[split]
    path = out / "routes.safetensors"
    if not path.exists():
        x = torch.rand((512, 2 + 3 * rw.LEGS), generator=rng(key), device=GPU) * 2 - 1
        x[:, 0] *= 0.25
        x[:, 1] *= 0.5
        x[:, 2::3] *= 0.46
        save(path, {"x": x})
    return load(path)["x"]


def export(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def scheduled(split, row):
    if split == "screen":
        return row["steps"] in (0, 512)
    if split == "confirm" and row["source"] == "real":
        return row["steps"] == 512
    return True


@torch.no_grad()
def score(out, stages=None):
    split = out.name
    tests, validation = starts(split)
    routes = courses(out, split)
    worlds = back.ll.envs(len(tests) + len(validation))
    actor = back.ll.model(64, 4).to(GPU)
    files = sorted(out.glob("*/index.json"))
    assert files, out
    for file in files:
        folder = file.parent
        data = read(file)
        path = folder / "actors.safetensors"
        sha = digest(path)
        assert data["actors_sha"] == sha
        nets = load(path)
        n = len(data["rows"])
        result = folder / "scores.npz"
        if result.exists():
            with np.load(result) as f:
                assert str(f["sha"]) == sha and list(f["starts"]) == tests + validation
                land, flight, times = f["land"], f["flight"], f["times"]
        else:
            land = np.full((n, len(tests) + len(validation), 3), np.nan)
            times = np.zeros(n)
            tick = clock()
            flight = (
                rw.evaluate(
                    lambda x, net=nets: output(net, tagged(x, True))[..., 4],
                    n,
                    routes,
                    0.10,
                )
                .cpu()
                .numpy()
            )
            route_path = out / "routes.safetensors"
            if split.endswith("_mid"):
                route_path = (
                    out.parent / split.removesuffix("_mid") / "routes.safetensors"
                )
            if split == "reference":
                index = read(out.parent / "prep/transfer.json")["seeds"].index(
                    int(folder.name)
                )
                tiny = {
                    k: v[index : index + 1]
                    for k, v in load(out.parent / "prep/tiny.safetensors").items()
                }
                assert data["rows"][0]["source"] == "separate"
                assert sum(v.nbytes for v in tiny.values()) == 412
                flight[0] = (
                    rw.evaluate(
                        lambda x, w=tiny: relay_fuse.forward(w, x), 1, routes, 0.10
                    )
                    .cpu()
                    .numpy()[0]
                )
                route_path = out.parent / "confirm/routes.safetensors"
            back.write(
                folder / "flight.json",
                {
                    "routes_sha": digest(route_path),
                    "seconds": clock() - tick,
                },
            )

        def order(row):
            if split == "archived":
                return row["source"] not in ("exact", "start"), row["steps"] != 512
            return row["steps"] != 512, row["source"] != "real", row.get("k") != 64

        for row in sorted(data["rows"], key=order):
            i = row["index"]
            if stages is None and not scheduled(split, row):
                continue
            if stages is not None and row["steps"] not in stages:
                continue
            if np.isfinite(land[i, 0, 0]):
                continue
            actor.load_state_dict(
                back.projected({k: v[i : i + 1] for k, v in nets.items()})
            )
            tick = clock()
            land[i] = back.evaluate(actor, worlds, tests + validation, GPU)
            times[i] = clock() - tick
            print(
                split,
                folder.name,
                i,
                row["history"],
                row["source"],
                row["steps"],
                round(land[i, :100, 2].mean(), 2),
                round((flight[i] == 12).mean(), 3),
                round(times[i], 3),
                flush=True,
            )
            export(
                result,
                sha=sha,
                starts=tests + validation,
                land=land,
                flight=flight,
                times=times,
            )
    for item in worlds:
        item.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--stages", nargs="+", type=int)
    args = p.parse_args()
    init()
    score(args.out, args.stages)

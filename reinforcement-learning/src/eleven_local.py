"""Exploratory control. Leave familiar observations alone and learn the ten new ones."""

import argparse

import torch

import child_agent as ca
import eleven
import eleven_cache as cache
from childhood import clock


class Local(ca.Learner):
    """One initially neutral binary decision per new observation, trained by PPO."""

    def __init__(self, frozen, world):
        self.frozen = frozen
        k = len(world.x) - world.old_rows
        super().__init__({"cue": torch.zeros(1, k, 1, device=world.device)}, world)

    def policy_logits(self):
        old = ca.logits(self.frozen, self.world)[:, : self.world.old_rows]
        v = ca.BOUND * (self.w["cue"] / ca.BOUND).tanh()
        mask = self.world.mask[self.world.old_rows :, 2:][None]
        return torch.cat((old, torch.cat((v, -v, mask), -1)), 1)

    @torch.no_grad()
    def teacher(self):
        # Distill greedy choices only on new cues encountered during training.
        # The actor learned these choices from rewards. No answer key enters replay.
        actions = self.policy_logits().argmax(-1, keepdim=True)
        weights = self.count.clone()
        weights[:, : self.world.old_rows] = 0
        weights /= weights.sum(1, keepdim=True)
        out = torch.zeros(1, len(self.world.x), 4, device=self.world.device)
        return out.scatter_(2, actions, weights[:, :, None])


def train(folder, bases, device, widths, seeds, variants, cap):
    if cap <= 0:
        raise ValueError("Need a positive update limit")
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    base_index = eleven.read_index(bases)
    index = eleven.read_index(folder) if (folder / "index.json").exists() else {}
    world = eleven.Eleven(device)
    warmed = set()
    for seed in seeds:
        for variant in variants:
            data = eleven.Practice(world, seed, variant, cap)
            for width in widths:
                ident = eleven.tag(width, seed, variant)
                entry = base_index[cache.key(width, seed)]
                eleven.check_base(entry, width, seed)
                spec = {
                    "protocol": eleven.PROTOCOL,
                    "source": "local",
                    "seed": seed,
                    "width": width,
                    "variant": variant,
                    "base_sha256": entry["sha256"],
                    "cap": cap,
                    "target": ca.TARGET,
                    "lanes": ca.LANES,
                    "epochs": ca.EPOCHS,
                    "lr": ca.LR,
                }
                if ident in index:
                    prev = index[ident]
                    if any(prev[k] != v for k, v in spec.items()):
                        raise ValueError(
                            f"Different settings in {folder}. Choose a new folder."
                        )
                    cache.checked_load(folder, prev, device)
                    continue
                tick = clock(device)
                base, _ = cache.restore(bases, entry, device)
                load_s = clock(device) - tick
                if width not in warmed:
                    eleven.practice(world, base, data, 2, Local)
                    warmed.add(width)
                agent, metrics = eleven.practice(world, base, data, cap, Local)
                tick = clock(device)
                teacher = agent.teacher()
                teacher_s = clock(device) - tick
                patch_bytes = agent.w["cue"].nbytes
                record = {
                    **spec,
                    **cache.environment(device),
                    **metrics,
                    "base_load_s": load_s,
                    "weight_bytes": entry["weight_bytes"] + patch_bytes,
                    "patch_bytes": patch_bytes,
                    "teacher_bytes": teacher.nbytes,
                    "teacher_s": teacher_s,
                    **cache.store(
                        folder / f"{ident}.safetensors",
                        {**agent.w, "teacher": teacher},
                        device,
                    ),
                }
                saved = cache.checked_load(folder, record, device)
                with torch.no_grad():
                    restored = Local(base, world)
                    restored.w["cue"].copy_(saved["cue"])
                    actions = restored.policy_logits().argmax(-1)
                record["score"] = eleven.Exam(world, seed, variant).choices(actions)
                index[ident] = record
                cache.write_json(folder / "index.json", index)
        print(seed, "local complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    eleven.common_args(p)
    p.add_argument("--cap", type=int, default=ca.CAP)
    args = p.parse_args()
    train(
        args.folder,
        args.bases,
        torch.device(args.device),
        args.widths,
        args.seeds,
        args.variants,
        args.cap,
    )

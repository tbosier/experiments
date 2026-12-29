"""Check the CUDA training update, altered physics and action inference."""

import effects
import numpy as np
import torch
from inflight import match, retrieve, wiring
from worlds import BLOCK, GPU, NORMAL, TASKS, active, engine, make, starts

import lander_ppo as ll
import lander_return as old
from learner import Learner


def update(adjusted):
    train = Learner(adjusted)
    a, c = old.initial("scratch", 41, GPU)
    other = old.Pilot(a, c, 41, GPU)
    train.reset(41)
    for k in range(2):
        with torch.no_grad():
            x = torch.rand((BLOCK, 8), device=GPU)
            x[:, 6:] = 0
            act = torch.randint(4, (BLOCK,), device=GPU)
            lp = a(x).log_softmax(1).gather(1, act[:, None]).flatten()
            adv = torch.randn(BLOCK, device=GPU)
            ret = torch.randn(BLOCK, device=GPU)
            batch = [x, act, lp, adv, ret]
            after = x + 0.01 * torch.randn_like(x)
        if adjusted:
            expected = effects.optimize(other, batch, k * BLOCK, after, True)
        else:
            other.update(batch, k * BLOCK)
        result = train.update(batch, after, k)
        if adjusted:
            torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-5)
        for p, q in zip(other.params, train.pilot.params, strict=True):
            torch.testing.assert_close(p, q, atol=2.0e-5, rtol=1.0e-4)
    print("CUDA vs eager passed", adjusted)


def physics():
    assert engine.MAIN_ENGINE_POWER == NORMAL
    results = {}
    for task in TASKS:
        with active(task):
            env = make(task)
            obs, _ = env.reset(seed=24809)
            results[task] = env.step(2)[0] - obs
            env.close()
    assert engine.MAIN_ENGINE_POWER == NORMAL
    assert results["gravity"][3] < results["home"][3]
    assert results["weak"][3] < results["home"][3]
    assert results["wind"][2] != results["home"][2]
    assert results["both"][3] < results["wind"][3]
    all_ids = [
        s
        for task in TASKS
        for split in ("val", "test", "probe", "calibrate")
        for s in starts(task, split, 36)
    ]
    assert len(set(all_ids)) == len(all_ids)
    print("Gravity, wind and thrust isolated, episode partitions disjoint")


def permutation():
    ref = {
        "engines": torch.eye(3, device=GPU),
        "keys": torch.randn(4, 16, 3, device=GPU),
    }
    mapping = torch.as_tensor(wiring("shuffle", 6), device=GPU)
    delta = torch.zeros(6, 4, 3, device=GPU)
    delta[:, 1:] = ref["engines"][mapping[:, 1:] - 1]
    delta += ref["keys"][torch.arange(6) % 4, :1]
    torch.testing.assert_close(match(ref, delta), mapping)
    np.testing.assert_array_equal(retrieve(ref, delta).cpu().numpy(), np.arange(6) % 4)
    print("All action permutations and synthetic routes passed")


if __name__ == "__main__":
    ll.configure()
    assert torch.cuda.is_available()
    physics()
    permutation()
    update(False)
    update(True)

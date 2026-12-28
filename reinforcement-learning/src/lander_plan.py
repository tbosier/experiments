"""Request two small control problems as a bounded numerical program."""

import argparse
from pathlib import Path

from sleep_propose import ask

PROMPT = """You are designing a reinforcement learning curriculum for a paired experiment. No tools, files, network or delegating. Reply in the supplied JSON. The full task is standard discrete Gymnasium LunarLander-v3. Before full PPO training, teach two separate small neural agents using PPO in simplified physical simulations, then combine their weights. Decide what precursor skills are most useful, in particular how to use changes caused by actions to achieve stable motion. We supply an approximate dynamics engine and the two action partitions to make the experiment reproducible. You design the actual lesson goals, shaping, starting distributions and how confident each agent should be at handoff. No oracle/demonstration actions. Supply a concise explanation, not a reasoning transcript.

Observation variables x (horizontal position), y (height), vx, vy, a (angle), w (angular rate), l and r (leg contacts). x right and y up. Positive tilt a directs main thrust LEFT. At a step near upright, passive gravity changes vy by -0.026. Main changes vy by +0.047 relative to passive. Left engine increases w by .04, reduces vx by .01. Right does the opposite. x += .01*vx, y += .0225*vy, a += .05*w. Full actions 0 idle, 1 left orientation, 2 main, 3 right orientation. Goal land near x=0 on both legs softly, with little tilt and economical fuel. Landing or crashing gives +100 or -100.

Both specialists are 2x32 tanh actors trained separately from sampled rewards for 49,152 simplified steps each. Each gets a separate critic. Each roll lasts 64 steps or until touchdown y<=0. Each world resets independently. The steering agent actions are idle, left and right. Its simulated vertical speed stays fixed, and the updated signed side action s (left +1, right -1) affects w and vx. It experiences an average main-engine effect vx -= .037*a, allowing a causal chain from steering to horizontal drift. The throttle agent actions are idle and main. It experiences gravity and main vertical acceleration, with x,vx,a,w held constant for context throughout the drill. Both use grounded flag contact=1 when y<=0 after step. Initial l and r are zero. A separate random 5% of initial states have both l and r set and y near zero.\x20
For each specialist specify:
- title and goal
- input variables from [x,y,vx,vy,a,w,l,r] as a subset. Unlisted features are zeroed and their input weights removed at handoff.
- halfwidths at reset x,vx,a,w sampled uniformly about zero, and y_min,y_max,vy_min,vy_max. Bounds absolute maximum for x, vx, a, w is 1.5, y in [.02,1.5], vy in [-1.2,1].
- A per-step reward arithmetic expression using variables x,y,vx,vy,a,w,l,r for pre-step and nx,ny,nvx,nvy,na,nw for next state. Also firing (0 or 1), contact (next y<=0), side (-1,0,1). Only finite constants and + - * / parentheses and functions abs(z), min(z,u), max(z,u), clip(z,lo,hi). No use of comparisons, powers, indexing, no conditional code or undeclared features. Reward will be clipped to [-10,10]. Aim for a manageable scale and learnable dense feedback. Use physical consequences, do not encode a desired action classifier.
- A logit_scale in [.05,1.5]. To combine networks at transfer, I concatenate specialist hidden layers and set the four logits to 0, scale_steer*(left-idle), scale_throttle*(main-idle), scale_steer*(right-idle). All subsequent PPO training is on the original fully coupled task, with a newly initialized critic. Avoid an overconfident policy at transfer."""


def obj(cols):
    return {
        "type": "object",
        "properties": cols,
        "additionalProperties": False,
        "required": list(cols),
    }


fields = {
    "title": {"type": "string"},
    "goal": {"type": "string"},
    "inputs": {"type": "array", "items": {"type": "string"}},
    "reward": {"type": "string"},
    **{
        k: {"type": "number"}
        for k in (
            "x",
            "vx",
            "a",
            "w",
            "y_min",
            "y_max",
            "vy_min",
            "vy_max",
            "logit_scale",
        )
    },
}
SCHEMA = obj(
    {"steering": obj(fields), "throttle": obj(fields), "summary": {"type": "string"}}
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "prompt.txt").write_text(PROMPT)
    ask(PROMPT, SCHEMA, args.out / "curriculum.json")

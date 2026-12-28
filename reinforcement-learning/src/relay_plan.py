"""Ask the offline planner for one wiring recipe before learning Drift Relay."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from lander_plan import obj
from sleep_propose import ask

ROOT = Path(__file__).resolve().parent.parent
SOURCES = tuple(range(41, 53))
LANDERS = ["lander", "graduate"]
EXTRAS = ["throttle", "steering", "logic", "alarm"]
NAMES = LANDERS + EXTRAS
FEATURES = ("h", "v", "c", "d", "e", "t", "g", "p")
OUTPUTS = (4, 4, 2, 3, 1, 1)
PROMPT = """You are the offline skill selector for a controlled RL experiment. No tools, files, network or delegating. Reply in the supplied JSON with a concise design summary. Use exactly three existing neural nets from a library. No pilot data or retries. Optimize for good early performance and fast PPO learning on a new task, while preserving exploration.

Drift Relay is a new vertical flight control problem. A courier must intercept 12 drifting radio beacons in sequence. At every tick choose coast (0) or pulse (1). Positive is UP. Pulse SETS next velocity to +1 regardless of prior velocity. Coast sets next velocity to max(-1.5,v-(0.26+0.04*g)). Next height = h + 0.05 * next velocity. Going beyond +/-1 ends the episode. A beacon is checked every 24 ticks, then replaced. Its center moves 0.0075*d per tick until check. At check, miss by more than 0.20 and episode ends. Each beacon's final height is independent uniform [-0.46,0.46], d and g uniform [-1,1] constant for the leg. Start h uniform [-.25,.25], v uniform [-.5,.5]. +0.01 per surviving step, +1 per capture, -1 for a fatal step. Greedy evaluation counts captures. No further shaping.

All policies get the same 8 observations named h (height), v (velocity), c (current center), d (normalized drift), e (c-h), t (ticks remaining divided by 24, including this one), g (gravity variation), p (following beacon's final height or 0 at end). Only these 8 variables plus constants are available. No products between variables.

Choose exactly ONE of these two full LunarLander-v3 PPO policies trained in a past experiment:
lander = trained from scratch, graduate = previously assembled from throttle and steering then fully fine-tuned. Each takes [x,y,vx,vy,a,w,l,r] horizontal error, height above pad, horizontal velocity, upward velocity, tilt, angular velocity, two leg contacts. Near vertical, vy changes by roughly -0.026 per idle step or +0.021 per main burn, y changes by 0.0225*vy. Goal reach y=0 slowly. Outputs are [idle,left,main,right] logits. Each has two 64-unit tanh layers.
Choose exactly TWO DIFFERENT additional networks from these four:
throttle = vertical braking specialist, same 8 inputs, ignores everything except y,vy,l,r, logits [idle,main]. Learned to track vy near -clip(0.075+0.6*y,0.075,0.7) in simplified lander physics. 32x32 tanh.
steering = angular stabilization and lateral braking specialist, same 8 inputs, ignores vy. Left increases w and a, right decreases them, seeks a+1.2*w near clip(0.85*(vx+0.6*x),-0.36,0.36)*clip(4*y,0,1). Logits [idle,left,right]. 32x32 tanh.
logic = binary reasoning, inputs [u,z,and,or,xor,implies] where u,z are -1 or +1 and last 4 are a one-hot selector. Single output 0..1. 16x16 ReLU.
alarm = old warehouse incident detector. Eight signed bits, semantics differ per warehouse, single output logit for pause. 24x16 ReLU.

Specify per skill a list of affine expressions, one per source input IN ORDER, e.g. ["h-c","0.2+0.3*e","0","0.25*v","0","0","0","0"]. Use only decimal numbers, + - * and parentheses. All coefficients including constants must be in [-4,4]. Map every output logit to a coefficient in [-2,2], in source order. For each physics net coefficients must sum to 0 so only contrasts matter. Use a nonzero contribution from each net. The new logit for pulse relative to coast is your global bias ([-3,3]) plus sum of the 3 dot products of coefficients with the old outputs. No raw observation shortcut. We fold the affine input maps, the old weights and this readout into one fully trainable policy. No further runtime planner. PPO samples from sigmoid(logit) so avoid saturated outputs. Greedy evaluation pulses for positive logit. Rank your top single choice via best_single for an ablation.

The following calibration data are medians over the 12 saved source replicas, entirely on old problems. Each vertical row gives [y,vy,lander main-idle,graduate main-idle,throttle main-idle] with x,vx,a,w,l,r zero. Steering rows give [a,w,left-idle,right-idle] with y=.6 and others zero.
"""


def source_path(name, seed):
    if name in ("logic", "alarm"):
        filename = "consolidated" if name == "logic" else "warehouse"
        return ROOT / f"sleep/{filename}.safetensors"
    arm = "scratch" if name == "lander" else "skills"
    file = "policy" if name in LANDERS else name
    return ROOT / f"lander/{arm}/{arm}-{seed}/{file}.safetensors"


def old_probes():
    def logits(name, row):
        results = []
        for seed in SOURCES:
            w = load_file(str(source_path(name, seed)))
            x = np.asarray(row, dtype=np.float32)
            for i in (0, 2, 4):
                x = w[f"{i}.weight"] @ x + w[f"{i}.bias"]
                if i < 4:
                    x = np.tanh(x)
            results.append(x - x[0])
        return np.round(np.median(results, 0).astype(float), 2).tolist()

    vertical, steering = [], []
    for y in (0.05, 0.4, 0.8):
        for vy in (-0.8, -0.45, -0.25, -0.1, 0.0, 0.25):
            row = [0, y, 0, vy, 0, 0, 0, 0]
            vertical.append(
                [
                    y,
                    vy,
                    *[logits(n, row)[2] for n in LANDERS],
                    logits("throttle", row)[1],
                ]
            )
    for a in (-0.3, 0, 0.3):
        for w in (-0.25, 0, 0.25):
            steering.append([a, w, *logits("steering", [0, 0.6, 0, 0, a, w, 0, 0])[1:]])
    return json.dumps({"vertical": vertical, "steering": steering}) + "\n"


def wiring(names):
    return obj(
        {
            "skill": {"type": "string", "enum": names},
            "inputs": {"type": "array", "items": {"type": "string"}},
            "coefficients": {"type": "array", "items": {"type": "number"}},
        }
    )


SCHEMA = obj(
    {
        "full": wiring(LANDERS),
        "second": wiring(EXTRAS),
        "third": wiring(EXTRAS),
        "bias": {"type": "number"},
        "best_single": {"type": "string", "enum": NAMES},
        "summary": {"type": "string"},
    }
)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ask", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prompt = PROMPT + old_probes()
    for filename, data in [
        ("prompt.txt", prompt),
        ("schema.json", json.dumps(SCHEMA, indent=2) + "\n"),
    ]:
        path = args.out / filename
        if path.exists() and path.read_text() != data:
            raise ValueError("Use an empty folder to preserve the prior proposal")
        path.write_text(data)
    if args.ask:
        ask(prompt, SCHEMA, args.out / "wiring.json")

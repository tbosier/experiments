"""Prepare anonymized past experience, or explicitly query Astra for a rule library."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from sleep_world import SIGNALS, generate, summarize

ROOT = Path(__file__).resolve().parent.parent
MODEL, EFFORT = "gpt-6.3-astra", "max"
ORDER = [2, 0, 3, 1]
N_DEMOS = 3
DEV_SEED = 492164
SCHEMA = {
    "type": "object",
    "properties": {
        "source": {"type": "string"},
        "memory": {
            "type": "object",
            "properties": {
                "min_incidents": {"type": "integer"},
                "min_days": {"type": "integer"},
                "max_clear_percent": {"type": "integer"},
                "rank_by": {
                    "type": "string",
                    "enum": ["incidents", "days", "net_cost"],
                },
            },
            "required": ["min_incidents", "min_days", "max_clear_percent", "rank_by"],
            "additionalProperties": False,
        },
        "summary": {"type": "string"},
    },
    "required": ["source", "memory", "summary"],
    "additionalProperties": False,
}


def text_bits(q):
    return "".join(str(int(x)) for x in SIGNALS[q])


def observations():
    # Old RL decisions from the discovery half only, no truth tables or operation labels.
    with np.load(ROOT / "curricula/composition/memory.npz") as z:
        counts = z["counts"][0, :64].sum(0)[ORDER]
    result = {"bandits": counts.tolist(), "warehouses": []}
    logs, _ = generate(N_DEMOS, DEV_SEED)
    days = logs.visits[:3].astype(np.int64)
    stats, _, _ = summarize(logs.pattern, days.sum(0))
    for i, rows in enumerate(stats.astype(int)):
        # Include all observed patterns. Omitted rows have no evidence either way.
        record = {
            "ordinary": [],
            "incidents": [],
            "clear_only": [],
            "local_history": [],
        }
        for key, (clear, ordinary, high, sites, _, incident_sites, _) in enumerate(
            rows
        ):
            bits = text_bits(key)
            if ordinary:
                record["ordinary"].append(bits)
            elif high:
                record["incidents"].append(
                    [bits, int(clear), int(high), int(sites), int(incident_sites)]
                )
            elif clear:
                record["clear_only"].append(bits)
        clear, _, high = days[:, i].sum(0).T
        ndays = (days[:, i, :, 2] > 0).sum(0)
        for key in np.flatnonzero(high):
            record["local_history"].append(
                [
                    text_bits(logs.pattern[i, key]),
                    int(clear[key]),
                    int(high[key]),
                    int(ndays[key]),
                ]
            )
        result["warehouses"].append(record)
    return result


PREAMBLE = """You are the offline proposal model in a controlled synthetic experiment. Use only these data. No tools, no files, no network, no delegating. Emit the specified JSON object, no discussion outside it."""
GRAMMAR = """source must be plain text, one definition per line in the exact form name(arg1,arg2) = expression. Lowercase ASCII names with digits or underscores, starting with a letter. Boolean values only. Use variables, constants 0 or 1, parentheses, unary ~ (NOT), binary & (AND), ^ (XOR), | (OR) in that precedence, or calls to earlier definitions. No other syntax, no comments, no assignments inside formulas. Optional helper definitions are allowed. Use previously learned skills in later ones where helpful."""
INSTRUCTIONS = f"""{PREAMBLE}
Infer a small executable library of reusable Boolean rules from past experience. No further data is available. Find what is worth integrating and which incidents should stay as exact exceptions. Your candidate will be compiled, evaluated on unseen cases, and reused on worlds where sensors are permuted and can be inverted.

{GRAMMAR}

Part 1. Supply four functions f0(a,b), f1(a,b), f2(a,b), f3(a,b) in order. The four anonymous bandit logs each list [successes,visits] from a prior agent for a,b in order 00,01,10,11. Return true if the option is worth choosing. Sensors can be imperfect.
Part 2. Supply functions w0(x0,x1,x2,x3,x4,x5,x6,x7), w1 and w2 (same arguments) for the three warehouse logs in order. Return true to pause, false to go. The LEFTMOST digit of each string is x0. All three sites' worlds share the same underlying rule up to sensor permutations and flips. Prefer compact formulas that transfer to never-observed combinations. No hardcoded location IDs. Each log covers the first three days:
ordinary lists patterns with routine pause outcomes. clear_only lists patterns where all outcomes were go. incidents rows are [pattern,clear visits,high-cost pause visits,distinct locations,distinct locations with a high-cost incident]. New combinations are deliberately omitted from all lists. Some incidents are specific to one recurring location or transient noise. Missed high-cost pauses cost 20, unnecessary pauses or missed routine pauses cost 1. In local_history each anonymous row is one location with at least one incident, [pattern,clear visits,incident visits,distinct days with an incident]. New places can share the same pattern.
Part 3. Choose memory settings for the compiler to keep at most 8 location overrides where the general policy would go. For a history of 3 days, a location is eligible if it has at least min_incidents (1..30), at least min_days (1..3) incident days, and clear visits / total visits at most max_clear_percent (0..100 percent). Rank descending by incidents, days or net_cost (20*incidents-clear). Include one short summary of the proposed rules and exception policy.
The input data follow as JSON.
"""


def make_prompt():
    return INSTRUCTIONS + json.dumps(observations(), separators=(",", ":")) + "\n"


def ask(prompt, schema, output):
    """One explicit read-only, structured model call. Offline builds never call this."""
    if output.exists():
        raise FileExistsError(f"Choose a new output file to preserve {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sleep-proposal-") as d:
        root = Path(d)
        fmt = root / "format.json"
        fmt.write_text(json.dumps(schema))
        answer = root / "answer.json"
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "-m",
            MODEL,
            "-c",
            f'model_reasoning_effort="{EFFORT}"',
            "--output-schema",
            str(fmt),
            "--output-last-message",
            str(answer),
            "--color",
            "never",
            "-",
        ]
        start = time.monotonic()
        # Isolate the invocation from the repository and its test cases.
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"CODEX_THREAD_ID", "CODEX_SESSION_ID"}
        }
        p = subprocess.run(
            cmd,
            check=False,
            input=prompt,
            text=True,
            cwd=root,
            capture_output=True,
            timeout=900,
            env=env,
        )
        if p.returncode or not answer.exists():
            raise RuntimeError("Astra returned no proposal. " + p.stderr[-800:])
        meta = {
            "model": MODEL,
            "reasoning_effort": EFFORT,
            "seconds": round(time.monotonic() - start, 2),
        }
        for line in p.stderr.splitlines():
            if line.startswith(("model: ", "reasoning effort: ")):
                k, v = line.split(": ", 1)
                if v.strip() != meta[k.replace(" ", "_")]:
                    raise RuntimeError(f"Model configuration mismatch: {line}")
        proposal = json.loads(answer.read_text())
        output.write_text(
            json.dumps({"invocation": meta, "proposal": proposal}, indent=2) + "\n"
        )
        print(meta)
        print(proposal.get("source", proposal.get("summary", "")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--ask",
        action="store_true",
        help="Send only the synthetic log to the configured Codex model",
    )
    cfg = p.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    prompt = make_prompt()
    path = cfg.out / "experience.txt"
    if path.exists() and path.read_text() != prompt:
        raise ValueError("The prompt has changed. Use another output folder.")
    path.write_text(prompt)
    (cfg.out / "schema.json").write_text(json.dumps(SCHEMA, indent=2) + "\n")
    print(len(prompt), "prompt bytes", flush=True)
    if cfg.ask:
        ask(prompt, SCHEMA, cfg.out / "astra.json")

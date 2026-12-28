# Can a lander learn another kind of flight?

A courier pulses upward or coasts. It must intercept 12 drifting beacons. I asked an LLM to select a full LunarLander policy and two other skills, then connect them once before PPO training.

On the tighter course the combination took **9,557 new training moves versus 46,421 from scratch** to confirm the target. Throttle alone was competitive. Given the full budget, scratch agents finished more courses.

I then taught a shared policy both jobs. Practicing flight alone almost erased landing. Replaying both kept 95.83% landings and 95.62% flight completion. A separate 412-byte flight network was competitive and left the old pilot untouched.

Open the [flight recorder](explorer.html) from your local copy to compare real paths. From the [RL folder](../#quick-start), try the same two-task network on both observation types or run the study.

```sh
python src/relay_agent.py land 0 0.4 0 -0.7 0 0 0 0
python src/relay_agent.py fly 0 0 0.3 0 0.3 1 0 0
python run.py relay --workers 4
```

The example uses the standard course model. Add `--agent relay/precision/sleep/agent.safetensors` for the tighter course. After importing the optional [rl-relay.zip](https://github.com/tbosier/experiments/releases/download/rl-v1/rl-relay.zip), `python src/relay_verify.py relay` independently replays saved checkpoints.

[Design](DESIGN.md) · [Results](REPORT.md) · [Wiring](wiring.json) · [Simulator](../src/relay_world.py) · [PPO](../src/relay_ppo.py) · [Consolidation](../src/relay_sleep.py)

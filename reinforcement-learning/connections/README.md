# Can we freeze both specialists and train only the links?

**Yes, on LunarLander.** I started with the [steering and throttle pilots](../lander/). Their first attempt together landed 84.83% of the time. Then I tried three ways to train on actual landings.

![Learning between the two halves of a LunarLander policy](comparison.png)

| What PPO could change | Adjustable actor parameters | Actions to qualify | Training time to qualify | Landed at the full budget |
|---|---:|---:|---:|---:|
| A fresh actor | 4,996 | 270,336 | 23.70 s | 96.58% |
| Everything in the combined actor | 4,996 | 150,187 | 13.04 s | 96.08% |
| Only the links between specialists | 2,048 | 136,533 | 11.77 s | 97.25% |
| Everything except those links | 2,948 | 144,725 | 12.84 s | 95.92% |

Training actions and seconds include both lessons when used. The clock measures one CPU pilot at a time and excludes score checks and the one-time lesson design. The original experiment timed 12 CPU pilots running at once.

The final differences are small compared with variation between seeds. All four rows use 12 seeds and the same 100 fresh landing starts per seed. The [report](REPORT.md) includes single-pilot training times and paired uncertainty intervals. All 12 unrestricted runs reproduced the earlier trained weights exactly.

**The surprising part is how many ways the pilot can solve this.** When I cut both sets of links after full training, landings went from 96.08% to 95.83%. When I froze the specialists at the outset, those links alone carried the new learning. Compressing each learned block to one outer product gave 95.58% landings and required only **512 extra bytes** on top of the saved base.

The frozen weights give us a way back. With the links active, the pilot made just 40% of the old steering choices on its original drill. Removing the update restored both original weights and behavior. Picking each specialist by its own drill score was also unreliable here. The resulting combination ranked 102nd out of [144 pairings](pairs.csv) on 32 new starts.

Run the full study after [setting up Python](../#quick-start). The clock comparison runs sequentially even when the other simulations use several workers.

```sh
python run.py connections --workers 4
```

[Design](DESIGN.md) · [Measurements](REPORT.md) · [Training](../src/connections.py) · [Cuts](../src/connections_probe.py) · [Compression](../src/connections_extra.py) · [Pairing](../src/connections_pairs.py) · [Timing](../src/connections_clock.py)

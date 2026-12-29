# Can a pilot cope on its first flight?

Six matched training seeds on discrete LunarLander-v3. Each pilot gets 32 new game starts per world. The first-flight column asks how often the pilot lands with no weight updates in that world. Every episode starts from a reset with no information carried from other test flights.

[How it works](README.md) · [Protocol](PLAN.md) · [Memory](MEMORY.md) · [In-flight tests](PROBES.md) · [Reproduce](REPRODUCE.md)

![Landing rates and training clocks](comparison.svg)

## Switching to weaker thrust

The main engine loses 18% of its impulse. Gravity returns to normal and the wind stops. Home pilots took steering and throttle lessons followed by the original game. Sequence pilots then practiced high gravity, wind, and both, in that order. Mixed pilots got the same number of actions interleaved. Effect means PPO with the fitted engine-effect adjustment. The arrows exchange learning methods at the switch.

| Method | First flight | After 8 | Passed at 0 | Ever passed | Test at first pass or cap | Mean return then |
|---|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 0.0% | 0.0% | 0/6 | 4/6 | 66.7% | 130.9 |
| Scratch effect PPO | 0.0% | 0.0% | 0/6 | 5/6 | 75.5% | 133.2 |
| Home PPO | 62.0% | 62.5% | 0/6 | 6/6 | 87.5% | 220.5 |
| Home effect PPO | 52.1% | 66.7% | 0/6 | 6/6 | 89.6% | 226.5 |
| Home PPO → effect | 62.0% | 71.9% | 0/6 | 6/6 | 88.0% | 223.1 |
| Home effect → PPO | 52.1% | 67.2% | 0/6 | 6/6 | 89.1% | 230.0 |
| Sequence PPO | 89.6% | 88.5% | 3/6 | 6/6 | 93.8% | 239.1 |
| Sequence effect | 80.2% | 85.9% | 1/6 | 6/6 | 90.1% | 227.7 |
| Sequence PPO + sleep | 77.1% | 71.4% | 1/6 | 6/6 | 87.5% | 210.6 |
| Sequence effect + sleep | 71.4% | 74.0% | 0/6 | 6/6 | 94.8% | 235.8 |
| Mixed PPO | 78.6% | 79.7% | 2/6 | 6/6 | 88.0% | 220.1 |

After 8 means 32,768 new game actions for everyone. Competence requires at least 16 successful landings on 20 separate validation starts. Checks occur at 0, 4, 8, 12, 16 and every 8 updates through 96 if needed. The endpoint is the first pass or the cap for a miss. Testing continues through update 8 even after an earlier pass so we can compare equal practice budgets. Test scores never determine the checkpoint.

### How much training did it take?

Warm learning time on one NVIDIA GeForce RTX 5090, including the serial Box2D driver, action sampling, optimization and any sleep. New time starts at the switch. Total time adds earlier lessons and full-game practice. Speed ratios divide the mean capped scratch PPO time by each method’s mean. When pass counts differ, the ratios describe spending through the check or limit and cannot establish equal-quality speedups.

| Method | New PPO updates | Fewer vs scratch | New actions | New s | New speed | Prior s | Total s | Total speed | Total actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 69.33 | 0.00 | 283,989 | 13.886 | 1.00× | 0.000 | 13.886 | 1.00× | 283,989 |
| Scratch effect PPO | 66.67 | 2.67 | 273,067 | 13.461 | 1.03× | 0.000 | 13.461 | 1.03× | 273,067 |
| Home PPO | 32.00 | 37.33 | 131,072 | 6.392 | 2.17× | 2.277 | 8.669 | 1.60× | 240,299 |
| Home effect PPO | 36.00 | 33.33 | 147,456 | 7.370 | 1.88× | 2.964 | 10.334 | 1.34× | 262,144 |
| Home PPO → effect | 20.67 | 48.67 | 84,651 | 4.200 | 3.31× | 2.277 | 6.477 | 2.14× | 193,877 |
| Home effect → PPO | 28.00 | 41.33 | 114,688 | 5.590 | 2.48× | 2.964 | 8.554 | 1.62× | 229,376 |
| Sequence PPO | 8.67 | 60.67 | 35,499 | 1.727 | 8.04× | 7.327 | 9.055 | 1.53× | 243,029 |
| Sequence effect | 20.67 | 48.67 | 84,651 | 4.146 | 3.35× | 8.125 | 12.271 | 1.13× | 297,643 |
| Sequence PPO + sleep | 20.67 | 48.67 | 84,651 | 4.238 | 3.28× | 7.574 | 11.812 | 1.18× | 292,181 |
| Sequence effect + sleep | 24.00 | 45.33 | 98,304 | 4.913 | 2.83× | 8.364 | 13.276 | 1.05× | 311,296 |
| Mixed PPO | 14.00 | 55.33 | 57,344 | 2.823 | 4.92× | 7.362 | 10.185 | 1.36× | 264,875 |

### Pairs where scratch PPO passed

Conditioning on passing can bias the comparison. This check shows how much the headline time savings depend on the runs that stopped at the cap.

| Method | Pairs passing both | New PPO updates | Scratch updates | Total s | Scratch s | Test at pass | Scratch test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Home PPO | 4 | 30.00 | 56.00 | 8.693 | 11.084 | 89.1% | 90.6% |
| Home PPO → effect | 4 | 19.00 | 56.00 | 6.645 | 11.084 | 88.3% | 90.6% |
| Sequence PPO | 4 | 7.00 | 56.00 | 9.264 | 11.084 | 92.2% | 90.6% |
| Sequence PPO + sleep | 4 | 23.00 | 56.00 | 12.794 | 11.084 | 89.1% | 90.6% |
| Mixed PPO | 4 | 16.00 | 56.00 | 11.120 | 11.084 | 89.1% | 90.6% |

Each new PPO update uses 4,096 steps. The original 48 control updates took 2,048 steps each. A sequence adds 24 real-game updates to the home pilot. Old wall times are charged from [the original GPU trials](../causal/trials.csv). Those used an earlier execution path. The new study captures PPO optimization in CUDA graphs. Validation, testing, I/O, graph construction and a one-time 261.64 s curriculum design call are excluded. See [per-seed clocks and actions](trials.csv) for separate counters. All policies have 4,996 FP32 weights, or 19,984 bytes.

### Was the advantage consistent?

Each difference is the first method minus the second. Landing differences are percentage points. Intervals are paired 95% bootstrap intervals over six training seeds, using 20,000 resamples. Flight starts are shared. Small samples and multiple comparisons make these estimates exploratory.

| Comparison | First-flight gap [95%] | After 8 gap [95%] | New updates [95%] |
|---|---:|---:|---:|
| Home PPO vs Scratch PPO | +62.0 [+58.9, +64.6] | +62.5 [+53.1, +70.3] | -37.3 [-54.7, -20.0] |
| Home effect PPO vs Home PPO | -9.9 [-20.3, +1.6] | +4.2 [-2.6, +11.5] | +4.0 [-5.3, +12.0] |
| Home PPO → effect vs Home PPO | +0.0 [+0.0, +0.0] | +9.4 [+5.2, +14.6] | -11.3 [-15.3, -6.7] |
| Sequence PPO vs Home PPO | +27.6 [+21.9, +32.3] | +26.0 [+18.2, +32.8] | -23.3 [-32.7, -14.7] |
| Sequence effect vs Sequence PPO | -9.4 [-13.0, -5.7] | -2.6 [-5.7, +0.5] | +12.0 [+6.7, +16.7] |
| Sequence PPO + sleep vs Sequence PPO | -12.5 [-17.2, -6.8] | -17.2 [-25.0, -9.4] | +12.0 [+6.7, +16.7] |
| Sequence effect + sleep vs Sequence effect | -8.9 [-19.3, +0.5] | -12.0 [-21.9, -2.6] | +3.3 [-6.7, +14.0] |
| Mixed PPO vs Sequence PPO | -10.9 [-18.2, -3.6] | -8.9 [-15.1, -2.6] | +5.3 [-2.0, +14.0] |

## What happened on the three practice worlds?

Each cell shows first flight → after eight PPO updates. Scratch pilots restart in each column. Home pilots restart from their original normal-flight weights. The other four rows carry forward the weights from the preceding column. The first stage is shared by the matching home and sequence controls. No arm gets extra online practice to reach a target in these three worlds.

| Method | Gravity 11.75 | Wind 15, turbulence 1.5 | Gravity and wind |
|---|---:|---:|---:|
| Scratch PPO | 0.0% → 1.0% | 0.0% → 5.7% | 0.0% → 6.2% |
| Scratch effect PPO | 0.0% → 0.5% | 0.0% → 3.1% | 0.0% → 7.3% |
| Home PPO | 67.2% → 79.7% | 37.5% → 37.5% | 14.1% → 15.1% |
| Home effect PPO | 60.4% → 67.7% | 35.9% → 40.6% | 14.1% → 10.9% |
| Sequence PPO | 67.2% → 79.7% | 37.5% → 39.1% | 19.3% → 23.4% |
| Sequence effect | 60.4% → 67.7% | 42.2% → 44.3% | 18.8% → 24.0% |
| Sequence PPO + sleep | 67.2% → 77.6% | 41.7% → 39.1% | 16.7% → 15.6% |
| Sequence effect + sleep | 60.4% → 71.9% | 35.4% → 42.2% | 16.1% → 19.3% |

## Did the kind of practice matter?

An [exploratory control](ORDER.md) after seeing the first transfer results. Each method uses the same ordinary home pilot. All except the first get exactly 24 more PPO updates, or 98,304 actions. Each faces another 32 fresh starts, with either 82% main thrust or 75% steering thrust. The latter condition was never practiced. No learning during these tests.

| Practice | Additional s | Total s | Weak main | Weak side jets |
|---|---:|---:|---:|---:|
| None | 0.000 | 2.277 | 54.2% | 91.7% |
| More ordinary flight | 4.845 | 7.122 | 65.6% | 97.9% |
| Gravity → wind → both | 5.051 | 7.327 | 78.6% | 96.4% |
| Both → wind → gravity | 5.189 | 7.466 | 63.0% | 83.3% |
| Gravity → wind → both + sleep | 5.297 | 7.574 | 64.1% | 96.9% |
| All three interleaved | 5.085 | 7.362 | 62.5% | 88.5% |

Original sequence minus more home practice gave +13.0 [+6.8, +20.8] percentage points for weak main thrust and -1.6 [-5.2, +2.1] for weak steering. These are new episode starts with the same six training seeds. [Per-pilot controls](order.csv).

## What survived practice and sleep?

After the three environments we tested all four familiar worlds, then repeated the tests after eight weak-engine updates. Each world has equal weight. The library keeps each stage's policy and is told which one to use. All other rows use a single policy with no world label.

| Method | Before weak practice | After 8 | Home after 8 | Gravity after 8 | Wind after 8 | Both after 8 |
|---|---:|---:|---:|---:|---:|---:|
| Sequence PPO | 64.8% | 66.1% | 95.8% | 93.8% | 47.9% | 27.1% |
| Sequence effect | 65.9% | 62.6% | 99.0% | 85.4% | 44.3% | 21.9% |
| Sequence PPO + sleep | 59.8% | 58.1% | 92.2% | 80.2% | 41.7% | 18.2% |
| Sequence effect + sleep | 59.4% | 58.9% | 99.5% | 80.7% | 41.7% | 13.5% |
| Mixed PPO | 54.7% | 58.5% | 87.5% | 82.8% | 45.8% | 17.7% |
| Four policies, given the world | 58.9% | 58.9% | 93.2% | 79.7% | 39.1% | 23.4% |

Sleep distills 256 stored decisions per world into the active policy, 64 imitation updates after practice update 4 and another 64 after update 8. This table isolates the immediate change on the same 32 flights during the second sleep. The full sequence comparison above includes earlier sleeps too.

| Task | PPO before → after sleep | Effect PPO before → after sleep | Mean s for both sleeps per pilot |
|---|---:|---:|---:|
| Gravity | 77.1% → 77.6% | 79.2% → 71.9% | 0.080 |
| Wind | 36.5% → 39.1% | 40.6% → 42.2% | 0.080 |
| Both | 15.1% → 15.6% | 20.3% → 19.3% | 0.080 |
| Weak thrust | 78.1% → 71.4% | 78.6% → 74.0% | 0.081 |

Notes cost 6,144 bytes per world for continued rehearsal. The active pilot can fly without the notes. Four stored policies occupy 79,936 weight bytes. A four-world index uses another 768 bytes. The size figures exclude headers, optimizer state and temporary inference memory.

## Can it work out what changed in a single flight?

Braking uses the home pilot, estimates free fall and braking from its own actions, and adjusts the apparent descent speed using a stopping-distance rule. The library matches the first coast response to a known world, then uses that stored pilot after four probes. For comparison the same final sequence pilot flies with and without those probes. We gave the agents these inference rules. No agent sees gravity, weather or thrust settings.

| World | Home | Home + braking | Last pilot | Last + probes | Library + probes | Recognized world |
|---|---:|---:|---:|---:|---:|---:|
| Home | 93.2% | 93.2% | 94.3% | 90.6% | 93.2% | 100.0% |
| Gravity | 67.2% | 65.6% | 92.2% | 93.8% | 79.7% | 100.0% |
| Wind | 37.5% | 34.9% | 49.5% | 44.8% | 37.5% | 96.9% |
| Both | 14.1% | 12.5% | 23.4% | 19.3% | 18.2% | 78.1% |
| Weak thrust | 62.0% | 47.9% | 89.6% | 88.0% | 58.9% | Unseen |

Calibration used 16 short starts in each familiar world for 256 actions in 0.196 s total. Only the 64 home actions are needed for braking or for button matching. Each diagnostic flight includes its own probes and their consequences. On weak thrust the braking adjustment changed first-flight landings by -14.1 [-17.7, -9.4] percentage points.

### Hidden controls on two kinds of flight

The pilot uses coast and each of three buttons once. It compares the speed and spin changes against its stored 36-byte home response table and picks the closest of six possible assignments. The engine positions can change, but coast stays fixed. We provided that constraint. The first three rows use the same 36 starts per pilot in gravity plus wind. Shuffle contains each possible mapping six times, including normal wiring.

| Wiring | Unchanged | Same probes only | Infer and remap | Correctly identified | Given the wiring, no probes |
|---|---:|---:|---:|---:|---:|
| Normal | 29.6% | 28.7% | 28.7% | 100.0% | 29.6% |
| Swap | 0.0% | 0.0% | 27.8% | 100.0% | 29.6% |
| Shuffle | 6.5% | 7.4% | 25.0% | 100.0% | 29.6% |
| Combination | 12.5% | 13.9% | 81.9% | 100.0% | 82.9% |

The [combination follow-up](COMBINATION.md) repeats the test on fresh starts with the shuffled buttons **and** weak main thrust in calm, normal gravity. The pilot, reference and decision rule are unchanged. Landings rose from 13.9% with probes to 81.9% with remapping. The paired change was +68.1 [+61.6, +75.0] percentage points. Each layout test uses 36 physical starts shared across the six pilots. The four initial actions are fixed, so their responses repeat across pilots.

On shuffled controls the change from using the match, compared with the identical probe sequence alone, was +17.6 [+11.6, +22.7] percentage points. Recognizing the controls and landing in the wind are separate outcomes.

## Exploratory test of imagined flights

We reserved another 32 real starts per world for [this follow-up](DREAMS.md) after seeing early difficulties with the combined conditions. Each ordinary home pilot tried a small affine adjustment in a simplified GPU simulator. The fixed and varied simulations have the same search budget. Both keep nominal engine strength. The adjustment folds into the existing weights. The final row also uses the in-flight braking rule.

| Practice | Home | Gravity | Wind | Both | Weak thrust | Extra s | Simulated actions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Home pilot | 92.2% | 74.5% | 42.7% | 28.1% | 54.7% | 0.000 | 0 |
| Fixed | 92.7% | 83.9% | 47.4% | 31.8% | 67.7% | 0.550 | 6,411,440 |
| Varied | 72.4% | 84.4% | 41.1% | 22.9% | 83.3% | 0.546 | 5,637,702 |
| Varied + braking | 77.1% | 95.3% | 49.0% | 31.8% | 86.5% | 0.546 | 5,637,702 |

Varied minus fixed on both changes was -8.9 [-16.1, -0.5] percentage points. On the weak engine it was +15.6 [+7.3, +22.9]. Extra seconds cover 16 search rounds and folding the result into the policy, excluding setup, diagnostic flights and calibration. The varied weights are reused for the last row. Simulated actions are active steps before termination and use a cheaper physics model.

[Trial data](trials.csv) · [Validation histories](curves.csv) · [Sleep](sleep.csv) · [Retention](retention.csv) · [In-flight estimates](inflight.csv) · [Wiring](wiring.csv) · [Simulated practice](dreams.csv) · [Paired differences](differences.csv)

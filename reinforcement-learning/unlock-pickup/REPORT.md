# Learning to make room for the next object

[Overview](README.md) · [Plan](PLAN.md) · [Follow-up](FOLLOWUP.md) · [Individual runs](trials.csv) · [Learning curves](curve.csv) · [Differences](differences.csv) · [Reproduce](REPRODUCE.md)

![Two comparisons with the preparation period shaded](learning.svg)

A pass requires at least 80% success at two successive 128-map validation checks. We test every 32 PPO updates, recording the second check as the pass. Each update uses 8,192 actions. For the cost columns a miss is charged the full 512 updates. Everyone continues to the end for a separate 512-map test. Time is measured training wall time on the RTX 5090, with three policies training simultaneously. Each policy is charged the whole batch time to its check.

The main comparison replaces 32 updates’ worth of empty-handed pickup practice with the same number of actions starting with an occupied pocket. Both groups spend 128 updates on lessons. Curve means integrate validation success from update 128 through 512 by the trapezoidal rule, including the score just before the switch. The other groups provide context over the same update range.

## Initial study · 6 training seeds

| Preparation | Passed | Charged updates | Total actions | Target actions | Training s | Curve mean | Final test | Greedy test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0/6 | 512.0 | 4,194,304 | 4,194,304 | 8.14 | 0.55% | 0.10% | 0.00% |
| Movement | 0/6 | 512.0 | 4,194,304 | 3,145,728 | 8.16 | 0.23% | 0.46% | 0.00% |
| Unlock only | 0/6 | 512.0 | 4,194,304 | 3,145,728 | 7.91 | 0.08% | 0.03% | 0.00% |
| Empty hand | 5/6 | 384.0 | 3,145,728 | 2,097,152 | 6.11 | 48.68% | 83.20% | 80.24% |
| Full hand | 5/6 | 250.7 | 2,053,461 | 1,004,885 | 4.01 | 79.43% | 83.33% | 83.33% |
| Joint | 3/6 | 346.7 | 2,839,893 | 2,129,920 | 5.58 | 49.39% | 50.00% | 50.00% |
| Reset action layer | 4/6 | 394.7 | 3,233,109 | 2,184,533 | 6.24 | 43.96% | 68.78% | 52.67% |

The final test samples the policy. The greedy test always chooses the top action. Both use the same reserved starts. Shared preparation is charged again for the reset branch. Joint devotes three quarters of each update to the target.

| Full hand minus Empty hand | Mean difference in percentage points | Paired 95% interval | Wins / losses / ties |
|---|---:|---:|---:|
| Before target training | +20.05 | [+9.11, +30.08] | 5 / 0 / 1 |
| Average over the learning curve | +30.75 | [+14.40, +47.23] | 5 / 0 / 1 |
| Final test | +0.13 | [+0.00, +0.39] | 1 / 0 / 5 |

Intervals resample paired training seeds 10,000 times. They are conditional on the fixed layouts and sampled action noise. A comparison against scratch has no observed time ratio if scratch never passes.

| Seed | Pass update, empty | Pass update, full | Test, empty | Test, full |
|---:|---:|---:|---:|---:|
| 301 | 384 | 224 | 100.0% | 100.0% |
| 302 | 480 | 192 | 99.2% | 100.0% |
| 303 | 320 | 192 | 100.0% | 100.0% |
| 304 | 352 | 192 | 100.0% | 100.0% |
| 305 | miss | miss | 0.0% | 0.0% |
| 306 | 256 | 192 | 100.0% | 100.0% |

### How far did the agents get?

These are percentages of final test episodes that reached each event. A pilot can drop the key on either side and can sometimes pick up the object from the doorway. The door stays unlocked after a successful opening.

| Preparation | Got key | Opened door | Put key down after opening | Entered doorway | Reached far room | Got object |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 33.9% | 2.7% | 2.3% | 2.0% | 1.8% | 0.1% |
| Movement | 40.2% | 6.0% | 5.3% | 4.3% | 3.0% | 0.5% |
| Unlock only | 68.2% | 12.7% | 9.0% | 3.8% | 3.0% | 0.0% |
| Empty hand | 91.0% | 83.5% | 83.4% | 83.3% | 76.9% | 83.2% |
| Full hand | 84.9% | 83.3% | 83.3% | 83.3% | 77.0% | 83.3% |
| Joint | 66.9% | 50.2% | 50.1% | 50.2% | 46.2% | 50.0% |
| Reset action layer | 84.7% | 72.9% | 72.4% | 71.2% | 65.4% | 68.8% |

## Independent follow-up · 12 training seeds

| Preparation | Passed | Charged updates | Total actions | Target actions | Training s | Curve mean | Final test | Greedy test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0/12 | 512.0 | 4,194,304 | 4,194,304 | 8.03 | 0.43% | 0.07% | 0.00% |
| Empty hand | 7/12 | 413.3 | 3,386,027 | 2,337,451 | 6.55 | 35.79% | 58.50% | 57.41% |
| Full hand | 9/12 | 304.0 | 2,490,368 | 1,441,792 | 4.82 | 66.87% | 74.98% | 74.92% |
| Restart scratch | 0/12 | 512.0 | 4,194,304 | 4,194,304 | 8.15 | 0.61% | 0.42% | 0.00% |

The final test samples the policy. The greedy test always chooses the top action. Both use the same reserved starts. Shared preparation is charged again for the reset branch. Joint devotes three quarters of each update to the target.

| Full hand minus Empty hand | Mean difference in percentage points | Paired 95% interval | Wins / losses / ties |
|---|---:|---:|---:|
| Before target training | +10.42 | [+4.95, +16.41] | 9 / 0 / 3 |
| Average over the learning curve | +31.07 | [+4.86, +54.83] | 10 / 1 / 1 |
| Final test | +16.49 | [-16.44, +49.45] | 6 / 2 / 4 |

Intervals resample paired training seeds 10,000 times. They are conditional on the fixed layouts and sampled action noise. A comparison against scratch has no observed time ratio if scratch never passes.

| Seed | Pass update, empty | Pass update, full | Test, empty | Test, full |
|---:|---:|---:|---:|---:|
| 401 | 320 | 192 | 100.0% | 100.0% |
| 402 | miss | miss | 0.0% | 0.0% |
| 403 | miss | miss | 0.0% | 0.0% |
| 404 | miss | 224 | 0.0% | 100.0% |
| 405 | 384 | 192 | 100.0% | 100.0% |
| 406 | 448 | 224 | 99.6% | 100.0% |
| 407 | 256 | miss | 100.0% | 0.0% |
| 408 | miss | 288 | 3.7% | 100.0% |
| 409 | 448 | 224 | 99.6% | 100.0% |
| 410 | miss | 384 | 0.0% | 100.0% |
| 411 | 256 | 192 | 100.0% | 99.8% |
| 412 | 288 | 192 | 99.0% | 100.0% |

### How far did the agents get?

These are percentages of final test episodes that reached each event. A pilot can drop the key on either side and can sometimes pick up the object from the doorway. The door stays unlocked after a successful opening.

| Preparation | Got key | Opened door | Put key down after opening | Entered doorway | Reached far room | Got object |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 26.2% | 0.4% | 0.4% | 0.2% | 0.1% | 0.1% |
| Empty hand | 71.4% | 60.2% | 60.0% | 59.2% | 56.7% | 58.5% |
| Full hand | 83.3% | 75.1% | 75.0% | 75.0% | 72.1% | 75.0% |
| Restart scratch | 32.6% | 1.6% | 1.5% | 1.2% | 0.9% | 0.4% |

## What did the pilots remember during play?

We reloaded every final Full hand policy and verified intact success and episode length on the same layouts. We then cleared the GRU state each step, first retaining the last action input and then masking that too. The previous reward is already zero at all live decisions. This [exploratory intervention](history.csv) changes the network's inputs. A drop establishes reliance on history without identifying what the hidden state encodes.

| Group | Intact | Clear hidden state | Also remove last action | Tried picking up with full pocket before dropping key, among wins |
|---|---:|---:|---:|---:|
| main | 83.33% | 0.91% | 0.00% | 76.60% |
| confirmation | 74.98% | 5.97% | 1.01% | 54.70% |

## Retaining old lessons

The three old tasks are Unlock, Collect and Exchange. For comparison the table also includes unschooled groups. Each cell reports success at update 128 and at 512 on the same 512 test layouts per drill. Movement has a separate 16-pose test in [the raw table](trials.csv).

| Initial study | Unlock | Collect | Exchange |
|---|---:|---:|---:|
| Scratch | 4.7% → 2.0% | 59.2% → 28.2% | 28.8% → 5.3% |
| Movement | 0.1% → 6.4% | 3.7% → 32.2% | 0.0% → 13.2% |
| Unlock only | 100.0% → 14.2% | 83.4% → 54.3% | 0.9% → 10.6% |
| Empty hand | 66.7% → 83.4% | 100.0% → 91.8% | 0.0% → 82.6% |
| Full hand | 83.3% → 83.3% | 100.0% → 86.7% | 100.0% → 84.0% |
| Joint | 41.8% → 50.2% | 100.0% → 100.0% | 85.2% → 100.0% |
| Reset action layer | 5.6% → 72.9% | 56.2% → 82.5% | 44.2% → 81.4% |

## Offline sleep

All six Full hand models count, including unsuccessful teachers. The old teachers are their preparation checkpoints. The target teachers are their final checkpoints. These teachers produced the stored answers before rehearsal. The student gets 32-step sequences, with 62 bytes per recorded decision. Each update uses 32 sequences. Smaller books are repeated more often. Times are per three-student GPU batch, excluding setup, note collection and tests. [Individual sleep runs](sleep.csv) include every checkpoint.

| Starting point | Stored decisions | Note bytes | Offline updates | Prior lessons | Target test | Training s |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 0 | 0 | 0 | 84.69% | 83.33% | 0 |
| Return | 256 | 15,872 | 64 | 94.42% | 83.17% | 0.065 |
| Fresh | 256 | 15,872 | 64 | 50.60% | 4.04% | 0.065 |
| Return | 256 | 15,872 | 256 | 94.44% | 83.27% | 0.261 |
| Fresh | 256 | 15,872 | 256 | 89.76% | 44.63% | 0.260 |
| Return | 256 | 15,872 | 512 | 94.44% | 83.27% | 0.522 |
| Fresh | 256 | 15,872 | 512 | 90.29% | 44.27% | 0.521 |
| Return | 2,048 | 126,976 | 64 | 94.13% | 83.30% | 0.066 |
| Fresh | 2,048 | 126,976 | 64 | 49.10% | 2.60% | 0.065 |
| Return | 2,048 | 126,976 | 256 | 94.27% | 82.91% | 0.261 |
| Fresh | 2,048 | 126,976 | 256 | 93.89% | 74.71% | 0.260 |
| Return | 2,048 | 126,976 | 512 | 94.31% | 82.71% | 0.521 |
| Fresh | 2,048 | 126,976 | 512 | 94.01% | 76.27% | 0.521 |
| Return | 8,192 | 507,904 | 64 | 94.26% | 83.33% | 0.065 |
| Fresh | 8,192 | 507,904 | 64 | 47.91% | 2.60% | 0.065 |
| Return | 8,192 | 507,904 | 256 | 94.26% | 83.33% | 0.261 |
| Fresh | 8,192 | 507,904 | 256 | 93.90% | 76.04% | 0.261 |
| Return | 8,192 | 507,904 | 512 | 94.33% | 83.27% | 0.522 |
| Fresh | 8,192 | 507,904 | 512 | 94.31% | 80.92% | 0.522 |

### Where did the retention change come from?

Old lesson mean on each training seed. The sleep column uses 256 saved decisions and 512 offline updates. The last two columns show performance on the combined game.

| Pilot | Before target | After target | After sleep | Target before sleep | Target after sleep |
|---|---:|---:|---:|---:|---:|
| 301 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 302 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 303 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 304 | 100.00% | 100.00% | 100.00% | 100.00% | 99.80% |
| 305 | 66.67% | 8.14% | 66.67% | 0.00% | 0.00% |
| 306 | 100.00% | 100.00% | 100.00% | 100.00% | 99.80% |

## Resource accounting

The convolutional encoder, GRU, actor and critic have 44,695 FP32 parameters (178,780 bytes). Removing the 65-parameter value output leaves 178,520 bytes for acting. File headers, optimizer state, live recurrent state and the training process add overhead. One hidden state uses 256 bytes. Storing both teachers separately would take 357,560 raw bytes including both value heads.

The training table below counts each actual batch once. The reset branch reuses preparation. Timed optimizer updates include on-device simulation during PPO. The separate wall time for starting processes, building maps and setup is excluded. Timers use synchronized GPU results.

| Phase | Training actions | PPO s | Scoring s | Checkpoint and score writes s | Setup or cache load s | Warmup s |
|---|---:|---:|---:|---:|---:|---:|
| pilot | 12,582,912 | 8.03 | 0.24 | 0.13 | 2.01 | 0.57 |
| main | 169,869,312 | 109.44 | 3.65 | 1.71 | 9.65 | 0.58 |
| confirmation | 201,326,592 | 129.37 | 4.32 | 2.30 | 2.35 | 0.59 |

Generating all sleep notes used 8,192 additional training-map actions per pilot and 0.013 seconds for six. The 256-note result takes its prefix from this larger pool. Offline updates use zero new simulator actions. No test example enters training or the notebooks.

The [cold benchmark](results/pilot/throughput.json) records the first PPO compilation separately. Subsequent runs used a compilation cache. All validation and final test scores are in [the saved results](results/).

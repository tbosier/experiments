# Does walking practice help when a knee motor fails?

**Yes, when the lesson was short.** On six fresh seeds, 32 updates of practice on varied ground followed by 37.3 updates with a failed knee took **2.90 seconds total**. Learning with the failure from scratch took **4.87 seconds**. The robot trained from scratch retained a higher success rate when all its motors worked.

[Download the offline replay](https://github.com/tbosier/experiments/releases/download/rl-walking-v1/walk.html) · [Full results](REPORT.md) · [Protocol](PLAN.md) · [Reproduce](REPRODUCE.md) · [Standalone archive](https://github.com/tbosier/experiments/releases/download/rl-walking-v1/walking.zip)

## How fast did it learn?

We built a simulated four-legged robot with 12 motors. First it practiced on slopes from −5° to +7° with different ground friction and motor strengths. Then we turned off the front left knee motor. We kept just the actor weights and reset the critic and optimizer. The robot had never practiced a full motor failure.

| Six fresh paired seeds | PPO from scratch | Short lesson first |
|---|---:|---:|
| Prior updates | 0 | 32 |
| New updates | 117.3 | 37.3 |
| All training decisions | 7.69 million | 4.54 million |
| New training | 4.87 s | 1.55 s |
| Total training | 4.87 s | 2.90 s |
| Total training plus validation | 6.66 s | 4.26 s |
| Disabled knee, new starts | 97.92% | 98.73% |
| Falls with disabled knee | 0.07% | 0.91% |
| Healthy legs at the same checkpoint | 99.87% | 92.55% |
| Actor weight bytes | 98,864 | 98,864 |

The short lesson saved **80 new updates and 48 total**. That is 3.15× faster after the failure and 1.68× faster including practice. The 95% paired bootstrap interval for time saved was 1.18 to 2.87 seconds. All six pairs reached the check. Prior practice helped with speed, with a trade-off in retention and falls. A robot can also fail by drifting out of the lane, covering too little ground or shuffling its feet.

The earlier experiment spent 96 updates on practice. Across its six seeds the varied lesson brought adaptation from 4.76 to 1.33 s but cost another 4.00 s. Once we saw that all six had passed the healthy walking test by update 32, we tested the short version on **different seeds**, including new scratch controls. The two studies estimate savings against their own controls. They do not establish an optimal lesson length.

These are warm RTX 5090 measurements with 2,048 simulations in parallel. Each PPO update uses 32 steps per simulation. Every 16 updates we check for 90% success on 256 validation starts. Each selected actor then faces 512 independent test starts. See [all runs](trials.csv) and [every validation check](curves.csv). The original and short studies each also run past the first pass to measure retention and stability at a fixed budget.

## Can one policy handle the opposite knee?

[![A synchronized replay of the first right-knee trial with and without using the test response](preview.png)](https://github.com/tbosier/experiments/releases/download/rl-walking-v1/walk.html)

This separate experiment uses the **longer** varied lesson and all 160 left-knee updates. When the right knee failed instead, the unchanged policy passed just 0.39% of starts in the fixed-budget test. With the fault side supplied, reflecting the policy brought it to 99.97%. Mirroring exchanges leg channels, signs and diagonal gait phase. We verified that applying these changes at the boundaries matches folding them into the first and last weight matrices.

We then hid the side. At a scheduled check the robot flexes both front knees and measures their velocity changes. From rest that single command gave 99.84% walking success with a failed right knee. A leg already in motion was harder to diagnose, so we tried two opposite commands.

| Front right motor fails at 1.2 s | Walking success | Falls |
|---|---:|---:|
| No check | 1.69% | 90.92% |
| Two commands, ignore response | 2.25% | 89.88% |
| One command, use response | 48.24% | 45.15% |
| Two commands, use response | **91.02%** | **7.06%** |
| Two commands, supplied side | 90.98% | 7.06% |

Each row uses the same 3,072 fresh starts across six seeds. Both commands fit inside the five-second budget. The comparison robot in the replay falls at 1.43 m. The robot that uses the response walks 4.69 m. [Inspect the results for healthy, left and right knees](diagnosis.csv).

**[Follow-up with no scheduled alarm](unscheduled/)** used recent motion to detect a surprise failure. A passive detector raised right-side walking success from 7.16% to 88.90%.

**The check time and the reflection rule were supplied by us in the original experiment.** The controller gets no fault flag. We know the robot is symmetric and scheduled a check precisely when the failure could occur. The follow-up retains the reflection rule and removes the scheduled test time. This is a simplified game with collision at the feet and trunk. The leg links can pass through terrain. These scores say nothing about hardware reliability.

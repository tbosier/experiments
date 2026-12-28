# What survived compilation?

[Interactive policy explorer](explorer.html) · [Experiment design](DESIGN.md) · [Run configuration](run.json)

## Recovering a rule with few observations

Each entry counts worlds where all 256 general decisions were correct. A unique fit has one highest-scoring behavior among the signed sensor permutations. Ties in the first two columns use the first candidate. These are measurements before the day-four check.

| Visits | Previous worlds | Fresh worlds | Unique and correct across both | General accuracy | Exact-pattern vote accuracy |
|---:|---:|---:|---:|---:|---:|
| 32 | 19/128 | 27/128 | 27/256 | 96.86% | 75.58% |
| 64 | 49/128 | 57/128 | 71/256 | 98.00% | 77.97% |
| 128 | 92/128 | 100/128 | 165/256 | 99.26% | 81.43% |
| 256 | 121/128 | 125/128 | 236/256 | 99.91% | 85.82% |
| 512 | 127/128 | 128/128 | 254/256 | 99.99% | 89.79% |
| 1024 | 128/128 | 128/128 | 256/256 | 100.00% | 92.32% |
| Day 1 | 128/128 | 128/128 | 256/256 | 100.00% | 93.27% |
| Day 3 | 128/128 | 128/128 | 256/256 | 100.00% | 93.36% |

The non-LLM search matched Astra on 768/768 development decisions including unobserved cases. With identical starting functions and a deterministic search, the first warehouse template gives identical transfer. The search considered 21,504 distinct mappings per world. We supplied the family of allowed sensor changes.

## When the sensor board changes

| Measurement | Previous worlds | Fresh worlds |
|---|---:|---:|
| Original boards passing validation | 128/128 | 128/128 |
| Validation with identical candidate and majority choices | 128/128 | 128/128 |
| Original boards with correct general policy | 128/128 | 128/128 |
| Changed boards with a unique best permutation | 122/128 | 118/128 |
| Changed boards correct before repair | 0/128 | 0/128 |
| Changed boards accepted before repair | 0/128 | 0/128 |
| Changed boards correct after repair | 128/128 | 128/128 |

On original boards, the two methods disagreed on 17 withheld patterns per archived world. Those patterns never occur in the day-four checks. Ties pass the validation rule. The exhaustive simulator probe supplies the evidence for behavior on unseen inputs.

The new board experiment gave Astra 16 calibration pairs and checked 176 other observed pairs before acceptance. The adapter reconstructed 256/256 old readings. A parity search using the same pairs recovered 256/256. Both counts include the 16 examples.

## Integrating the rule into the saved networks

| Checkpoint | Networks correct everywhere | Withheld warning handled | All held-out patterns correct, fraction |
|---:|---:|---:|---:|
| 0 updates | 39/128 | 99/128 | 97.86% |
| 4 updates | 111/128 | 113/128 | 99.82% |
| 16 updates | 128/128 | 128/128 | 100.00% |
| 64 updates | 128/128 | 128/128 | 100.00% |
| 128 updates | 128/128 | 128/128 | 100.00% |
| 256 updates | 128/128 | 128/128 | 100.00% |
| 512 updates | 128/128 | 128/128 | 100.00% |

The saved checkpoint is the first tested one matching the compiled decision on every input. The model falls back to its original weights on a rejected or incomplete update. 0 agents needed fallback.

## Day-seven cost with noisy and location-specific incidents

Lower cost per 1,000 visits is better. These visits exclude all deliberately withheld patterns. A perfect general policy can still miss random incidents and site-specific events. The eight-slot strategies use different histories as detailed in the design.

| Policy | Previous worlds | Fresh worlds |
|---|---:|---:|
| Changed board, accept best permutation unconditionally | 919.70 | 899.57 |
| Changed board, apply validation fallback | 548.34 | 560.57 |
| Changed board, repair with XOR | 548.34 | 560.57 |
| Compiled policy, no exceptions | 548.34 | 560.57 |
| Compiled policy + proposed exceptions | 188.43 | 192.16 |
| Majority + proposed exceptions | 188.43 | 192.16 |
| Compiled policy + highest net costs | 188.43 | 191.88 |
| Prior network, no exceptions | 541.52 | — |
| Prior network + original memory | 204.74 | — |
| Prior network + proposed exceptions | 186.72 | — |
| Updated network, no exceptions | 548.34 | — |
| Updated network + proposed exceptions | 188.43 | — |

With the same proposed exception policy, the cost saved by updating the network was **-1.71 [-3.01, -0.63]**. Positive values favor the update. The interval uses 10,000 paired bootstrap draws over archived worlds. It conditions on the two saved proposals.

The eight-slot policy retained 7.98 records per archived agent and 7.98 per fresh world. Of 2043 retained records, 2043 corresponded to permanent local exceptions.

## Should the update replace the old network?

The archived agents avoided 227 unnecessary pauses after integration but missed 31 additional persistent local incidents. The earlier network had learned a few broad pauses that happened to protect specific sites.

After observing this tradeoff I added an optional cost check. Both policies get the same eight-slot allowance and the same exception selector. The check accepts a candidate only if replaying days four through six costs no more than replaying them with its predecessor. The replication uses 128 additional agents trained in new worlds after the check was specified. All comparisons below use day seven except the separate warning probe.

| Cohort | Policy | Mean cost | Correct on held-out warning | Lower cost than unconditional integration, paired 95% interval |
|---|---|---:|---:|---:|
| Archive | Before | 186.72 | 99/128 | +1.71 [+0.63, +3.01] |
| Archive | Always update | 188.43 | 128/128 | — |
| Archive | Check recent cost | 186.52 | 122/128 | +1.91 [+0.85, +3.18] |
| Replication | Before | 190.90 | 95/128 | +1.06 [-0.06, +2.40] |
| Replication | Always update | 191.96 | 128/128 | — |
| Replication | Check recent cost | 190.76 | 124/128 | +1.20 [+0.13, +2.53] |

The check kept the updated policy for 109 archived agents and 114 replication agents, including cases where no weights needed to change. In replication the cost difference from leaving all agents alone was only 0.14 units per 1,000. The largest gain was in coverage of withheld warnings.

## Four-choice logic and ties

| Method | Original confirmation questions | Fresh draw from same split |
|---|---:|---:|
| Before the earlier sleep study | 69.685% | — |
| Earlier neural replay | 93.489% | — |
| Boolean output alone | 91.061% | 91.135% |
| Boolean output + within-class order | 93.491% | 93.423% |
| Original reward estimates | 93.491% | 93.423% |

Each draw has 65,536 questions across 64 agents. The compact preferences preserve all 131,072 possible ordered menus of predicted bit pairs over the 128 agents and four operations, so the original estimates and the compact version agree on any draw with the same reader. The 2 bytes per agent replace 64 bytes of counters for greedy selection only. This excludes the shared program and frozen reader, and loses the ability to update the old empirical means.

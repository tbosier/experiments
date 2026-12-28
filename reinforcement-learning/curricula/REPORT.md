# Reusing logic across tasks

128 trained agents began with their own saved weights from the earlier quiz and two mazes. Agents 0–63 selected curricula. All results below use agents 64–127 on a separate set of input patterns. Each practice condition received 76,800 new decisions unless stated otherwise. Intervals are 95% percentile intervals from 10,000 bootstrap draws of whole agents, paired across conditions. They describe variability across agents and sampled questions conditional on this input split. The comparisons are exploratory.

![Curriculum, composition, retention and transfer](comparison.png)

## Which lessons transfer?

Each new menu has four options with two different predicates per option. Only one satisfies both. Chance is 25%. The direct network sees both statements together. The split test uses the same weights twice and adds the two scores by hand. The direct pair control practices that target format on separate inputs. Other logic curricula have seen only one statement per option.

| Practice | Direct, % [95% interval] | Split | Direct after 12,288 more decisions | Old maze retained |
|---|---:|---:|---:|---:|
| Existing agent | 24.80 [24.06, 25.55] | 24.9% | 61.2% | 100.0% |
| Symbol practice | 23.83 [23.33, 24.30] | 24.0% | 44.3% | 33.1% |
| All required | 33.94 [33.29, 34.57] | 35.0% | 56.1% | 28.9% |
| Any match | 28.03 [27.38, 28.66] | 28.7% | 59.8% | 25.5% |
| No overlap | 21.19 [20.70, 21.69] | 19.2% | 58.8% | 23.0% |
| Exactly one | 27.23 [26.58, 27.88] | 30.3% | 58.9% | 12.2% |
| Numeric order | 33.58 [32.95, 34.23] | 35.4% | 51.5% | 25.2% |
| Reachability | 27.26 [26.72, 27.82] | 28.2% | 53.7% | 26.9% |
| All six | 59.00 [58.25, 59.72] | 98.5% | 73.3% | 29.6% |
| Direct pair practice | 79.62 [78.99, 80.26] | 79.7% | 81.4% | 31.5% |

All six minus the selected single rule gives **25.06 [24.07, 26.05] percentage points**. All required minus numeric order gives 0.36 [-0.47, 1.14] points. Their ranking is uncertain.

| Rule count | All subsets, mean | Discovery selection | Confirmation, direct |
|---:|---:|---|---:|
| 1 | 28.5% | All required | 33.9% |
| 2 | 34.7% | Numeric order + Reachability | 39.6% |
| 3 | 41.1% | Any match + No overlap + Numeric order | 45.9% |
| 4 | 47.1% | Any match + No overlap + Numeric order + Reachability | 50.8% |
| 5 | 53.4% | Any match + No overlap + Exactly one + Numeric order + Reachability | 55.7% |
| 6 | 59.0% | All six | 59.0% |

A broader mix covers more of the six tested rules. To estimate the contribution of one family, add it to each of the 31 nonempty subsets that omit it and average within agent. That redistributes the same practice budget. Removing a rule from the full mix measures its contribution only in that particular context.

| Family | Mean contribution, points | Full mix minus mix without it, points |
|---|---:|---:|
| All required | 6.65 [6.38, 6.91] | 3.28 [2.51, 4.05] |
| Any match | 5.74 [5.45, 6.04] | 4.80 [3.89, 5.69] |
| No overlap | 6.78 [6.42, 7.14] | 9.26 [8.43, 10.13] |
| Exactly one | 4.20 [3.98, 4.43] | 4.44 [3.72, 5.16] |
| Numeric order | 7.91 [7.62, 8.19] | 6.23 [5.32, 7.11] |
| Reachability | 5.87 [5.52, 6.22] | 5.85 [4.74, 6.93] |

## Learning the combination from reward

The agent now has to learn four different relationships in sequence. Each task has its own input cue. Training sees nine unordered predicate pairs, evaluation sees the other six and new raw inputs. Scores average four tasks, each evaluated as it was being learned. The fresh controller is initialized once per agent and continues across all four. The direct model sees raw clauses. The two smaller models get two thresholded predictions and the cue. There is no hand-coded combination rule in this experiment.

| Method | 0 | 64 | 256 | 1,024 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Full network, existing agent | 29.5% | 30.2% | 32.6% | 37.7% | 41.8% | 46.8% |
| Full network, all six | 37.8% | 38.3% | 40.8% | 46.3% | 49.6% | 52.6% |
| Controller, existing agent | 25.2% | 25.3% | 25.5% | 25.7% | 26.0% | 25.8% |
| Controller, All required | 28.4% | 29.2% | 32.3% | 35.6% | 35.7% | 35.9% |
| Controller, Any match | 29.6% | 30.1% | 32.5% | 34.2% | 34.5% | 34.4% |
| Controller, No overlap | 28.9% | 28.9% | 29.4% | 29.8% | 30.2% | 30.2% |
| Controller, Exactly one | 27.6% | 28.0% | 29.8% | 31.5% | 31.5% | 31.9% |
| Controller, Numeric order | 27.5% | 28.5% | 31.7% | 34.2% | 34.6% | 34.6% |
| Controller, Reachability | 28.4% | 28.9% | 30.3% | 31.7% | 32.0% | 32.2% |
| Controller, all six | 34.0% | 45.8% | 80.2% | 93.2% | 93.3% | 93.4% |
| Controller, rehearsed maze | 34.7% | 46.0% | 80.4% | 93.2% | 93.3% | 93.4% |
| Controller, equal specialists | 35.4% | 44.9% | 77.9% | 89.2% | 89.5% | 89.6% |
| Controller, 6× specialists | 36.1% | 48.8% | 86.9% | 99.6% | 99.6% | 99.6% |
| Table, all six | 25.0% | 93.0% | 93.5% | 93.7% | 93.6% | 93.7% |

At 1,024 decisions per task the small controller gains **46.85 [46.06, 47.63] points** over full-network adaptation. The 64-byte table scores 93.00 [92.50, 93.48]% after 64 decisions per task. Those decisions come after rule practice. The cue and two binary predictions give the table only 16 entries. The table and controller both rely on the manual separation of the statement slots.

| Relationship | Direct at 1,024 | Controller at 1,024 | Table at 64 |
|---|---:|---:|---:|
| both | 55.7% | 95.0% | 94.9% |
| either | 59.6% | 92.4% | 91.9% |
| exclusive | 24.6% | 90.2% | 90.3% |
| implies | 45.4% | 95.0% | 94.9% |

On the first combination task the small controller averaged 93.8% immediately after training and 50.3% after all four lessons. Reloading each saved controller restored its score. The table addresses each task separately and retained its scores exactly.

## Retaining earlier lessons

Each condition sees the same number of new decisions. Blocks teach one rule at a time in random order. Interleaving mixes rules within batches. Quiz replay adds 16 previously chosen options with their observed rewards per update after the first block. Maze rehearsal adds a margin loss on four archived actions per update using the old observations. Both cost additional computation.

| Schedule | Six quizzes at end | Maze B at end | New plain maze, moves |
|---|---:|---:|---:|
| Six blocks | 43.82% | 7.64% | 10,820 |
| Blocks + quiz replay | 99.09% | 10.17% | 10,645 |
| Blocks + both replays | 99.15% | 99.95% | 12,390 |
| Mixed + maze rehearsal | 99.20% | 99.95% | 14,090 |
| Interleaved | 99.20% | 29.61% | 12,470 |

Replaying older quizzes adds 55.28 [53.48, 57.07] points after blocked lessons. Rehearsing maze B during interleaved practice adds 70.34 [64.51, 75.87] points on B. That rehearsed agent used 4,625 [3,715, 5,590] extra moves on a different maze compared with the existing agent.

## DQN navigation

Plain navigation and the locked sequence are independent branches from the same checkpoints. Locked rooms require fetching a key, crossing a bridge and reaching the goal. Each direction has two statements whose conjunction signals passability. Direct models receive raw statements. Frozen readers predict the passage bit and supply it to a copy of the existing navigator. The benchmark specifies how to combine the bits for this task. Redrawing uses disjoint statements for exactly the same physical moves. The 6× bank spends six times as many practice decisions as the other trained readers.

Moves count through the third consecutive check solving at least 90% of starts. Tests occur every 320 moves. We cap misses at 28,800 moves on plain mazes and 57,600 on locked rooms. All locked stages use the full training budget before carrying weights forward. The last two columns average over all stages.

| Approach | Ordinary moves | Locked 1 moves | Misses on 1 | Last locked moves | Original statements | Redrawn |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 12,195 | 24,245 | 0 | 19,235 | 97.93% | 0.00% |
| Existing agent | 9,465 | 23,970 | 2 | 17,380 | 95.98% | 0.00% |
| All required | 14,165 | 33,920 | 6 | 17,400 | 94.29% | 0.00% |
| Any match | 11,290 | 29,400 | 3 | 17,870 | 94.39% | 0.00% |
| No overlap | 14,370 | 34,980 | 5 | 17,170 | 91.85% | 0.10% |
| Exactly one | 12,145 | 40,140 | 13 | 18,370 | 89.24% | 0.00% |
| Numeric order | 12,575 | 38,490 | 11 | 18,410 | 91.33% | 0.04% |
| Any match + No overlap + Numeric order | 12,210 | 39,710 | 13 | 17,800 | 92.09% | 0.01% |
| Reachability | 11,990 | 34,130 | 6 | 19,020 | 92.70% | 0.01% |
| Numeric order + Reachability | 12,695 | 38,850 | 8 | 17,830 | 91.48% | 0.05% |
| Any match + No overlap + Numeric order + Reachability | 12,525 | 39,280 | 12 | 16,905 | 88.96% | 0.00% |
| Any match + No overlap + Exactly one + Numeric order + Reachability | 12,415 | 36,620 | 6 | 18,225 | 93.25% | 0.00% |
| All six | 12,470 | 38,330 | 10 | 17,555 | 92.34% | 0.00% |
| Symbol practice | 14,710 | 39,230 | 10 | 17,520 | 91.14% | 0.00% |
| Direct pair practice | 10,425 | 25,505 | 1 | 17,230 | 94.49% | 0.00% |
| Frozen mixed reader | — | 16,595 | 0 | 15,530 | 99.16% | 67.93% |
| Six specialists, equal budget | — | 16,380 | 0 | 15,145 | 99.56% | 37.47% |
| Six specialists, 6× budget | — | 16,380 | 0 | 14,140 | 99.97% | 98.45% |
| Frozen pair reader | — | 19,535 | 0 | 16,285 | 99.89% | 12.54% |
| True passage bit | — | 16,060 | 0 | 13,510 | 99.97% | 99.97% |

With the frozen mixed reader the first locked maze takes 7,375 [5,405, 9,445] fewer moves to criterion than the existing agent with raw statements. Summing capped times across four layouts saves 13,450 [9,605, 17,240] moves against 76,800 practice decisions. These sums describe learning speed. Actual training continued to the cap. A quiz choice and a maze move can also have different costs.

The new passage classification accuracies cover every cell, possession flag and direction, including unreachable states.

| Reader | Passage accuracy on redrawn statements | Starts solved |
|---|---:|---:|
| Frozen mixed reader | 97.92% | 67.93% |
| Six specialists, equal budget | 94.93% | 37.47% |
| Six specialists, 6× budget | 99.91% | 98.45% |
| Frozen pair reader | 82.77% | 12.54% |
| True passage bit | 100.00% | 99.97% |

After the final stage the frozen mixed reader's navigator solved 0.00% of first-layout starts. Its saved first-stage policy solved 100.00%. The exact action tables need 32 bytes per layout, plus the map identity and state encoding.

See the [experiment guide](DESIGN.md) for the inputs, controls and commands. The [CSV](subsets.csv) includes separate scores for every seed and curriculum.

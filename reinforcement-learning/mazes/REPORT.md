# Measured transfer

We ran 128 paired seeds on NVIDIA GeForce RTX 5090. Each maze allowed 28,800 training moves. We tested the greedy policy every 320 moves. The clock stops at the third consecutive check with at least 57 of 63 starts solved. We count misses at the cap and report them separately. Late failures after a crossing are possible.

![Learning and retention](learning.png)

## Interactions saved

Positive savings mean the second method reached the criterion sooner. The 95% percentile intervals use 10,000 paired bootstrap samples over seeds. These are exploratory comparisons with no multiplicity adjustment. A tie includes two capped misses.

| Baseline → alternative | Mean moves saved | 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| A, plain · scratch → logic | +550.0 | -122.6 to +1,252.5 | 68 / 9 / 51 |
| A, plain · symbols → logic | -207.5 | -745.0 to +377.5 | 55 / 7 / 66 |
| A, gates · scratch → logic | -3,172.5 | -4,115.0 to -2,282.5 | 37 / 4 / 87 |
| A, gates · scratch → frozen reader | +1,802.5 | +1,000.0 to +2,565.0 | 86 / 6 / 36 |
| A, gates · logic → frozen reader | +4,975.0 | +3,957.4 to +5,990.1 | 105 / 0 / 23 |
| B, fixed goal · scratch → scratch plus A | +5,810.0 | +5,155.0 to +6,500.0 | 120 / 1 / 7 |
| B, fixed goal · symbols → symbols plus A | +4,950.0 | +4,397.5 to +5,525.0 | 117 / 4 / 7 |
| B, fixed goal · logic → logic plus A | +5,165.0 | +4,665.0 to +5,657.5 | 123 / 0 / 5 |
| B, changed goal · scratch → scratch plus A | +2,445.0 | +1,787.4 to +3,122.5 | 93 / 2 / 33 |
| B, changed goal · symbols → symbols plus A | +1,690.0 | +1,055.0 to +2,300.1 | 94 / 2 / 32 |
| B, changed goal · logic → logic plus A | +2,260.0 | +1,670.0 to +2,830.0 | 101 / 2 / 25 |
| B, fixed goal · A → logic plus A | +70.0 | -295.0 to +432.6 | 59 / 15 / 54 |
| B, gates · trained directly → used reader throughout | +3,830.0 | +3,327.5 to +4,322.5 | 116 / 2 / 10 |
| A helped more with the same goal than with a new one | +3,365.0 | +2,445.0 to +4,315.0 | 92 / 0 / 36 |

## Sequential training

Each of the 10 mazes has new walls and a different goal from its predecessor. We carry forward only the first qualifying checkpoint, or the final checkpoint on a miss. Counting each bandit decision and maze move once adds 19,200 decisions to each pretrained condition. This accounting does not assume equal computational cost or difficulty.

| Method | Maze moves | All decisions | Misses | Maze 1 when saved | Maze 1 at end |
|---|---:|---:|---:|---:|---:|
| fresh | 111,077.5 | 111,077.5 | 3 / 1280 | 97.0% | 7.0% |
| continual | 95,052.5 | 95,052.5 | 2 / 1280 | 97.0% | 8.9% |
| logic_then_continual | 92,702.5 | 111,902.5 | 1 / 1280 | 98.0% | 8.2% |
| symbols_then_continual | 93,685.0 | 112,885.0 | 1 / 1280 | 97.8% | 6.7% |

| Baseline → alternative | Mean saved | 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| Maze moves · fresh each time → continual | +16,025.0 | +14,024.9 to +18,095.1 | 114 / 0 / 14 |
| Maze moves · continual → logic | +2,350.0 | +719.9 to +3,950.1 | 82 / 1 / 45 |
| Maze moves · symbols → logic | +982.5 | -630.1 to +2,592.6 | 66 / 0 / 62 |
| All decisions · continual → logic | -16,850.0 | -18,480.1 to -15,249.9 | 3 / 1 / 124 |
| All decisions · fresh each time → logic | -825.0 | -2,970.1 to +1,350.0 | 60 / 0 / 68 |
| Continual · maze 2 → maze 10 | -302.5 | -1,137.5 to +552.6 | 58 / 3 / 67 |

| Maze | Fresh | Continual | Logic first | Symbols first |
|---:|---:|---:|---:|---:|
| 1 | 11,410.0 | 11,410.0 | 10,860.0 | 10,652.5 |
| 2 | 10,985.0 | 9,055.0 | 8,825.0 | 8,982.5 |
| 3 | 11,412.5 | 9,250.0 | 8,910.0 | 8,980.0 |
| 4 | 10,945.0 | 8,647.5 | 8,555.0 | 8,387.5 |
| 5 | 11,592.5 | 9,075.0 | 8,847.5 | 9,090.0 |
| 6 | 10,235.0 | 9,200.0 | 9,037.5 | 8,995.0 |
| 7 | 11,235.0 | 9,672.5 | 9,217.5 | 9,650.0 |
| 8 | 10,912.5 | 9,980.0 | 10,000.0 | 10,030.0 |
| 9 | 11,017.5 | 9,405.0 | 9,322.5 | 9,505.0 |
| 10 | 11,332.5 | 9,357.5 | 9,127.5 | 9,412.5 |

## What survived training on B

A and B each used the full training budget here. Rewording B resamples the Boolean expression independently for every directional passage while preserving its truth and all walls. The frozen reader runs separately. The quiz columns test the navigation network itself, so the reader row omits that score.

| Case | A saved | A after B | A restored | B after rewording | Logic quiz after A | Logic quiz after B |
|---|---:|---:|---:|---:|---:|---:|
| plain_scratch | 99.2% | 40.1% | 99.2% | 100.0% | 24.6% | 25.1% |
| plain_symbols | 99.7% | 38.7% | 99.7% | 100.0% | 24.9% | 25.0% |
| plain_logic | 100.0% | 36.7% | 100.0% | 100.0% | 88.8% | 73.5% |
| gates_scratch | 99.5% | 14.0% | 99.5% | 5.2% | 36.9% | 40.5% |
| gates_symbols | 100.0% | 13.8% | 100.0% | 7.0% | 26.2% | 29.6% |
| gates_logic | 95.9% | 11.3% | 95.9% | 3.8% | 98.7% | 95.8% |
| gates_reader | 99.2% | 40.1% | 99.2% | 100.0% | — | — |

Initial quiz accuracy was 100.00% for logic and 100.00% for symbols. Each seed saw 1,024 new menus from the same finite vocabulary. The extracted reader classified 100.00% of truth table entries correctly.

Independent CPU replay of both saved formats matched the corresponding GPU solve rates. On B before adaptation, A’s ordinary action table solved 9.6% of starts. A’s network solved 23.1%.

## Does the Boolean rule generalize?

We retrained from scratch in four folds. Each excludes all 16 entries for one combination of the two NOT flags. Each operator and each individual flag value still occurs in training. The same 128 seeds appear in every fold. We averaged folds within seed before resampling. This diagnostic used separate networks from the maze runs.

Four-choice accuracy averaged 100.00% on new menus of trained entries and 36.31% on menus made entirely of withheld entries (95% interval 35.18% to 37.44%, chance 25%). The extracted bits classified 55.57% of withheld entries correctly. Always predicting true would score 56.25% on the individual entries. The two measures use different tasks and baselines.

| Omitted negations | Familiar choices | Withheld choices | Withheld truth bits |
|---|---:|---:|---:|
| Neither | 100.00% | 35.27% | 54.30% |
| P only | 100.00% | 37.15% | 55.96% |
| Q only | 100.00% | 37.33% | 56.35% |
| Both | 100.00% | 35.48% | 55.66% |

## Full-budget runs

The first maze always received the entire budget before transfer. “Fresh” skips A but keeps any indicated pretraining. “From A” loads A’s saved weights. Both use a new optimizer and replay buffer. Times below are elapsed times to the recorded checks in a shared GPU batch. They include evaluation and exclude model loading, setup and pretraining. They are throughput measurements for this run, with all cases and seeds running concurrently.

The paired experiment took 16.50 s, including 3.98 s in bandit training. Full B training with both branches lasted 2.79 s. The separate sequence took 32.02 s, including discarded updates to keep batches full.

### First maze

| Case | Mean moves | Median | Misses | Before | At cap | Mean elapsed at check |
|---|---:|---:|---:|---:|---:|---:|
| plain_scratch | 11,410.0 | 11,200 | 1 | 1.9% | 99.2% | 1.56 s |
| plain_symbols | 10,652.5 | 10,560 | 1 | 2.1% | 99.7% | 1.51 s |
| plain_logic | 10,860.0 | 11,040 | 0 | 1.7% | 100.0% | 1.52 s |
| gates_scratch | 13,212.5 | 12,160 | 1 | 1.9% | 99.5% | 1.67 s |
| gates_symbols | 12,157.5 | 11,200 | 0 | 1.3% | 100.0% | 1.61 s |
| gates_logic | 16,385.0 | 14,400 | 12 | 3.7% | 95.9% | 1.88 s |
| gates_reader | 11,410.0 | 11,200 | 1 | 1.9% | 99.2% | 1.56 s |

### New walls, fresh

| Case | Mean moves | Median | Misses | Before | At cap | Mean elapsed at check |
|---|---:|---:|---:|---:|---:|---:|
| plain_scratch | 11,530.0 | 11,520 | 1 | 2.1% | 99.8% | 1.12 s |
| plain_symbols | 10,517.5 | 10,560 | 1 | 2.5% | 99.2% | 1.03 s |
| plain_logic | 10,815.0 | 10,880 | 0 | 1.8% | 100.0% | 1.05 s |
| gates_scratch | 13,290.0 | 12,480 | 1 | 1.8% | 99.0% | 1.29 s |
| gates_symbols | 12,347.5 | 11,520 | 0 | 1.7% | 99.5% | 1.20 s |
| gates_logic | 16,360.0 | 15,040 | 11 | 4.0% | 91.9% | 1.59 s |
| gates_reader | 11,530.0 | 11,520 | 1 | 2.1% | 99.8% | 1.12 s |

### New walls, from A

| Case | Mean moves | Median | Misses | Before | At cap | Mean elapsed at check |
|---|---:|---:|---:|---:|---:|---:|
| plain_scratch | 5,720.0 | 5,120 | 0 | 23.1% | 100.0% | 0.56 s |
| plain_symbols | 5,567.5 | 4,800 | 0 | 25.1% | 100.0% | 0.54 s |
| plain_logic | 5,650.0 | 5,120 | 0 | 21.8% | 100.0% | 0.55 s |
| gates_scratch | 9,550.0 | 9,760 | 0 | 3.3% | 99.7% | 0.93 s |
| gates_symbols | 9,585.0 | 9,920 | 0 | 4.6% | 99.8% | 0.93 s |
| gates_logic | 9,185.0 | 8,640 | 0 | 4.7% | 99.0% | 0.89 s |
| gates_reader | 5,720.0 | 5,120 | 0 | 23.1% | 100.0% | 0.56 s |

### New walls and goal, fresh

| Case | Mean moves | Median | Misses | Before | At cap | Mean elapsed at check |
|---|---:|---:|---:|---:|---:|---:|
| plain_scratch | 10,985.0 | 10,880 | 0 | 2.0% | 100.0% | 1.13 s |
| plain_symbols | 10,467.5 | 10,880 | 0 | 2.0% | 100.0% | 1.08 s |
| plain_logic | 10,980.0 | 10,720 | 0 | 1.6% | 100.0% | 1.13 s |
| gates_scratch | 13,572.5 | 12,960 | 0 | 1.9% | 99.6% | 1.39 s |
| gates_symbols | 11,925.0 | 11,520 | 0 | 2.0% | 100.0% | 1.23 s |
| gates_logic | 16,122.5 | 14,560 | 6 | 3.6% | 93.0% | 1.65 s |
| gates_reader | 10,985.0 | 10,880 | 0 | 2.0% | 100.0% | 1.13 s |

### New walls and goal, from A

| Case | Mean moves | Median | Misses | Before | At cap | Mean elapsed at check |
|---|---:|---:|---:|---:|---:|---:|
| plain_scratch | 8,540.0 | 8,000 | 0 | 9.7% | 100.0% | 0.88 s |
| plain_symbols | 8,777.5 | 8,480 | 0 | 8.7% | 100.0% | 0.91 s |
| plain_logic | 8,720.0 | 8,960 | 0 | 8.1% | 100.0% | 0.90 s |
| gates_scratch | 10,910.0 | 10,560 | 0 | 3.7% | 99.9% | 1.12 s |
| gates_symbols | 11,330.0 | 10,560 | 0 | 2.9% | 99.9% | 1.17 s |
| gates_logic | 11,057.5 | 10,240 | 1 | 3.7% | 98.7% | 1.14 s |
| gates_reader | 8,540.0 | 8,000 | 0 | 9.7% | 100.0% | 0.88 s |

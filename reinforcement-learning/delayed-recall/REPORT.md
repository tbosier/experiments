# Four notes and a hundred moves

We compared four policies over 16 paired seeds. Each agent received rewards for choosing the correct road action and the correct delivery code. Neither the customer nor the code was predictable from the road. The main outcome was delivery success on a balanced set of 4,096 cases per seed after training directly at 100 moves. Chance is 25%.

![Delivery accuracy and four-slot memory writing](comparison.svg)

## Direct training at 100 moves

| Model | Road signs | Delivery | All four edits correct | All codes distinct | At confirmation or cap | Passes |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 98.54% | 34.848% | 0.00% | 27.29% | 34.85% | 0/16 |
| GRU, longer initial retention | 99.28% | 50.417% | 5.27% | 34.83% | 50.42% | 0/16 |
| Full Transformer | 99.95% | 97.655% | 93.74% | 97.66% | 96.55% | 15/16 |
| Four-note Transformer | 99.99% | 99.997% | 99.99% | 100.00% | 98.33% | 16/16 |

The first four accuracy columns use final weights. The confirmation column uses the validation-selected checkpoint on the same separate test bank. Each set of four edits holds the other notes, question, order, road and action noise fixed while the requested code takes all possible values. The distinct subset includes 384 tests per seed where all four codes differ. Road scores use 256 fresh journeys per seed.

### Paired uncertainty

| Difference in final delivery success | Percentage points | 95% interval | First higher |
|---|---:|---:|---:|
| Full Transformer minus GRU | +62.81 | +58.97 to +66.30 | 16/16 |
| Full Transformer minus GRU, longer initial retention | +47.24 | +44.03 to +50.40 | 16/16 |
| Four-note Transformer minus Full Transformer | +2.34 | +0.39 to +5.07 | 5/16 |

A paired percentile bootstrap resamples the 16 complete seed histories 20,000 times. Intervals condition on this task and these tests. A seed pairing matches games and random draws. The two Transformer models also share initialization. [All contrasts](differences.csv).

### Cost of direct training

| Model | Updates charged | Decisions charged | Training time charged | Full 256 updates | Mean during learning |
|---|---:|---:|---:|---:|---:|
| GRU | 256.00 | 3,309,568 | 3.3372 s | 3.337 s | 29.35% |
| GRU, longer initial retention | 256.00 | 3,309,568 | 3.3356 s | 3.336 s | 44.02% |
| Full Transformer | 54.00 | 698,112 | 0.2988 s | 1.416 s | 92.49% |
| Four-note Transformer | 15.75 | 203,616 | 0.0514 s | 0.844 s | 97.87% |

Passing requires at least 90% delivery success at two consecutive validation checks on 1,024 games, starting at zero and spaced four updates apart. We charge through the second check. A miss costs the full 256 updates. The learning average is trapezoidal area over the entire validation curve divided by 256. A capped cost cannot tell us when an unsuccessful student would pass.

An update is 128 episodes with four observation-only notes, 100 road actions and one delivery per episode. All direct runs continued for 3,309,568 decisions. Training time is synchronized wall time on one RTX 5090 with four policies in parallel, excluding compilation, warm-up, testing and disk access. Each seed is charged through its own stopping block using the shared clock. These are throughput measurements. They do not estimate single-request latency.

## Can we start small?

The same four models trained from scratch at eight moves, then answered longer games before any further practice. The last column shows what happened after another 256 updates on 100 moves. The repeated policy starts from the eight-move endpoint and a fresh optimizer.

| Eight-move education | 8 moves | 50 | 100 | 200 | 100 after practice |
|---|---:|---:|---:|---:|---:|
| GRU | 53.271% | 50.055% | 44.292% | 37.315% | 55.992% |
| GRU, longer initial retention | 54.475% | 50.278% | 46.211% | 40.654% | 60.439% |
| Full Transformer | 99.788% | 99.750% | 99.738% | 99.683% | 99.608% |
| Four-note Transformer | 99.609% | 99.609% | 99.609% | 99.609% | 99.219% |

### Pay for the short games too

| Model | Short training | New updates charged | Total decisions to confirmation or cap | Total time | Passes after transfer |
|---|---:|---:|---:|---:|---:|
| GRU | 0.4962 s | 256.00 | 3,604,480 | 3.8332 s | 0/16 |
| GRU, longer initial retention | 0.4970 s | 256.00 | 3,604,480 | 3.8322 s | 0/16 |
| Full Transformer | 0.2187 s | 4.75 | 356,320 | 0.2450 s | 16/16 |
| Four-note Transformer | 0.2370 s | 4.00 | 346,624 | 0.2500 s | 16/16 |

The short stage costs 294,912 decisions across 32,768 trials. Each backpropagation covers the entire episode. At fixed updates, each model sees equally many questions regardless of road length. A shorter road reduces work per question. The eight-move and 100-move action sampling rules, actions and input alphabet are identical. There is no new game mechanic to discover.

## Which observation changed the decision?

The next two tests use direct-training endpoints. First change one code by one step modulo four while keeping all other observations and the action noise fixed. Then restart with four bytes from disk plus the final question. The recent-only control restores the last four road signs, with the same storage budget.

| Model | Changed answer on relevant edit | Changed answer on irrelevant edit | Restore four notes | Restore last four signs |
|---|---:|---:|---:|---:|
| GRU | 20.294% | 17.503% | 25.081% | 25.000% |
| GRU, longer initial retention | 44.363% | 34.462% | 41.609% | 25.000% |
| Full Transformer | 97.655% | 0.000% | 95.836% | 25.000% |
| Four-note Transformer | 99.997% | 0.000% | 99.997% | 25.000% |

A change alone need not be correct. The all-four test above checks whether the answer followed each possible code. Removing the notes always leaves exactly 25% because the four otherwise identical tests have all four possible correct answers. Under the four-note mask, road tokens never reach the delivery decision. Its invariance to longer delays is built into that mask.

## Who decides what to store?

Two exploratory comparisons used the same frozen full-history Transformer as reader. We shuffled the four notes among 100 road signs and hid the query during storage. Each writer kept four observation bytes. A new process loaded those bytes and the question. No other observations were available to the reader.

| Writer | Mean notes kept | Distinct bytes | Requested note kept | All four notes kept | Delivery |
|---|---:|---:|---:|---:|---:|
| Last four arrivals | 0.158 | 2.855 | 4.20% | 0.00% | 28.11% |
| Attention before training | 0.312 | 1.310 | 7.81% | 0.29% | 30.67% |
| Attention after training | 1.281 | 2.172 | 32.03% | 10.89% | 48.06% |
| Attention, skip repeats | 2.717 | 4.000 | 67.92% | 10.89% | 77.00% |
| Shuffled rewards | 0.438 | 1.436 | 10.94% | 0.15% | 31.42% |
| Learned from reward | 3.953 | 3.989 | 98.83% | 96.39% | 96.26% |
| Keep rare symbols | 4.000 | 4.000 | 100.00% | 100.00% | 95.84% |
| Keep marked notes | 4.000 | 4.000 | 100.00% | 100.00% | 95.84% |

[The first rule](WRITE-TEST.md) ranks token types by their maximum attention across heads and possible questions. It has no access to the actual question. Repeated signs can fill the buffer. We then tried [four additional rules](WRITER.md), including suppressing duplicates and training a separate writer with a policy gradient. The frequency rule is a particularly important control because each customer appears only once and the same four road symbols recur.

The reward writer fit 20 logits in 128 updates of 256 fresh trips. This used 32,768 extra simulated trips per writer with no new reader training. The reward and shuffled-reward writers ran together. They took 0.0788 seconds on average for four pairs in parallel after warm-up. A byte rank per token is enough at deployment. A comparison with each control appears in [differences.csv](differences.csv).

## Size and scope

| Policy | FP32 weights including value prediction | Working memory for one ongoing trip |
|---|---:|---|
| Both GRUs | 26,117 parameters · 104,468 B | 256 B hidden state |
| Full Transformer | 26,309 parameters · 105,236 B | 104 raw bytes or 53,248 B as cached keys and values |
| Four-note Transformer | 26,309 parameters · 105,236 B | 4 raw bytes or 2,048 B as cached keys and values |

Memory figures are payloads before the final question. Each symbol fits in one byte here. One layer uses two 64-element vectors per token in a conventional FP32 cache. We persisted raw bytes and recomputed projections. The cache counts are calculated alternatives. A separate compiled priority table costs 20 B per reader, shared across trips. File headers, optimizer tensors and temporary activations are excluded.

The main PPO runs used 442,499,072 decisions in 77.20 seconds of measured training. Four separate pilot seeds were excluded. The road is independent of what the agent does. This measures remembering and using a random association while making other decisions. It leaves open long-horizon navigation, unfamiliar vocabularies and the management of a growing library of skills.

[Training plan](PLAN.md) · [Reproduction](REPRODUCE.md) · [Seed results](trials.csv) · [Learning curves](curve.csv) · [Storage outcomes](writers.csv)

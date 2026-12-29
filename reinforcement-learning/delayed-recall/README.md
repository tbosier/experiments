# Can a Transformer act as a memory bank?

**Our Transformer learned to recall the right customer code after 100 other decisions. Deciding which observations to save was a separate problem.**

Imagine you get four delivery instructions. You follow a hundred road signs. Only then do you find out which customer needs a delivery. Each customer gets a new random code every trip, so the same customer can require a different answer next time. There are four possible codes. Guessing succeeds 25% of the time.

![Delivery after 100 decisions and results of four storage rules](comparison.svg)

[Download the offline viewer](https://github.com/tbosier/experiments/releases/download/rl-recall-v1/explorer.html) or open [explorer.html](explorer.html) locally. Change a customer's code to see the actual saved bytes and answers from matched tests.

## Can it remember?

We trained four small policies from scratch using PPO on an RTX 5090. We gave each 16 random seeds and tested each trained policy on 4,096 cases. The networks have very similar weight counts. Every policy had access to the entire episode during backpropagation.

| Model | Delivery after 100 moves | Passes | Mean updates charged | Training time charged |
|---|---:|---:|---:|---:|
| GRU | 34.85% | 0/16 | 256 | 3.34 s |
| GRU initialized to retain information longer | 50.42% | 0/16 | 256 | 3.34 s |
| Full-history Transformer | 97.65% | 15/16 | 54 | 0.30 s |
| Transformer restricted to four notes and the current observation | 99.997% | 16/16 | 15.75 | 0.05 s |

The GRUs followed more than 98% of road signs correctly. Remembering which customer had which code was the hard part. When we changed the requested code alone, the full Transformer's answer changed 97.65% of the time. Changing another customer's code left its answer unchanged in every matched test.

We checked for 90% validation success twice in a row, every four updates. Misses cost the entire 256-update budget. Each update included 12,928 action decisions. All models trained to the cap for the final delivery scores. Times are synchronized training with four students in parallel. Setup, evaluation and saves are excluded. Neither GRU passed in the time available, so we cannot give a speed ratio for reaching the same standard.

## Can a short education transfer?

We gave the full Transformer just **eight** road decisions per trip during its initial education. With no more practice, it achieved 99.75% at 50 moves, 99.74% at 100 and 99.68% at 200. The task and symbols stayed the same.

Counting all of that short training and confirmation on 100 moves, this version used **356,320 decisions** and **0.245 seconds** on average. Direct long training used 698,112 decisions and 0.299 seconds. The four-note Transformer was cheap enough to learn directly that adding the short stage cost more.

## Can it put the right things in a notebook?

For a second experiment we mixed the four customer messages among the road signs. We let a storage rule save four bytes before revealing the customer. A new process then loaded only those bytes and the question into the same frozen full Transformer.

| How the four bytes were chosen | Mean useful notes kept | Delivery |
|---|---:|---:|
| Most recent observations | 0.16 | 28.11% |
| Prioritize high attention scores | 1.28 | 48.06% |
| Same scores, skip duplicates | 2.72 | 77.00% |
| Learn priorities using shuffled rewards | 0.44 | 31.42% |
| Learn priorities using delivery rewards | 3.95 | 96.26% |
| Favor infrequent symbols | 4.00 | 95.84% |
| Explicitly keep the four messages | 4.00 | 95.84% |

One frozen reader and several different notebooks explain the second chart. The **99.997%** result above comes from a different model trained from the start to see only the notes and the current observation.

We trained a separate memory writer on 32,768 extra simulated trips. Its learned priorities fit into **20 bytes shared across trips**. This gave almost the same performance as explicitly telling it what to keep. A frequency table worked about as well because customer notes happen to be rare here. The small difference between the two came from just one seed.

The Transformer uses **105,236 bytes** of FP32 weights including the value estimate. Each observation is one small symbol. A full trip needs 104 prior observation bytes if stored raw, versus four bytes for the notes. A conventional precomputed key and value cache would take 53,248 versus 2,048 bytes. We saved raw observations in this experiment.

## What this tells us

Attention can learn to find the right fact in a collection. The saved bytes provide persistence across restarts. A separate rule can decide which facts earn a place in the collection. High attention during reading was a weak basis for deciding what to save ahead of time.

This is a controlled association task. Actions earn rewards while the road advances on a fixed schedule. The observation alphabet is tiny, the possible customers are known and the same four note types matter throughout. The Transformer has no position embeddings. The study leaves open longer navigation tasks, remembering procedures across games and recognizing when the storage rule itself has stopped working.

[Full report](REPORT.md) · [Reproduction guide](REPRODUCE.md) · [Initial plan](PLAN.md) · [Storage follow-ups](WRITE-TEST.md) · [Reward training](WRITER.md) · [Download checkpoints](https://github.com/tbosier/experiments/releases/tag/rl-recall-v1)

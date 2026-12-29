# Artificial Childhood

Why should a reinforcement learning agent relearn how to move every time it enters a new town?

I built ten little ferry towns. An agent needs to walk to the landing, handle three challenges and work out which boat runs at each tide. Every town has new rules. Six short childhood lessons let the agent practice the familiar parts before its first trip.

**When towns arrive one at a time**, a short childhood with replay used 15,050 training actions, including the lessons. Starting a fresh network in each town used 106,396. The final shared policy still completed 98.26% of trips across all ten towns.

**When all ten are available from day one**, [one jointly trained network](mixed/) reached 98.55% in 0.344 seconds with 19,200 training actions. Its weights took exactly the same 30,224 bytes as the childhood policy. A larger network reached the 80% target sooner. The comparison includes both time to target and scores after equal practice.

**What happens in [town eleven](eleven/)?** The small network learned a new ferry rule about seven times faster than scratch. One reversed permit rule broke ordinary fine-tuning. We saved the models before and after each experiment so you can try another sleep length without playing again.

[Design](DESIGN.md) · [Full results](REPORT.md) · [Practice and sleep](PRACTICE.md) · [Results by position](scores.csv) · [Run it](#reproduce)

![Learning speed and retention over ten towns](comparison.png)

## Which part helped?

**Childhood made the first town much easier.** A fresh agent needed 14.56 PPO updates on average. The prepared agent needed 1.53. Practicing only walking for the same number of actions took 8.92. The other lessons mattered.

**Living through the towns teaches many of the same skills.** The agent that simply continued from yesterday’s weights went from 14.56 updates in town one to 2.63 in town ten. Childhood plus replay started close to the one-update minimum and finished at 1.36. These curves give little reason to expect unlimited acceleration.

**Sleep kept old abilities available together.** After the short curriculum, the last network completed 77.90% of trips across the ten towns without sleep and 98.26% with sleep. The paired gain was 20.36 percentage points, with a 95% interval of 17.51 to 23.06. Each night added 16 offline optimizer steps. The memory buffer guided training and could be discarded for evaluation.

**More childhood was expensive.** The original 128-update curriculum spent 36,864 actions before the first town. In the [timing sweep](REPORT.md#single-agent-time-and-curriculum-length) a 16-update curriculum spent 4,608. It took 0.30 seconds across all ten towns without sleep and 0.45 seconds with sleep. Starting over took 1.52 seconds. These are separate exploratory single-agent GPU timings, excluding evaluation. We then tested the short curriculum on new agents with a stricter stopping rule.

## How often should it sleep?

Give an agent that knows X a temporary copy that practices Y. Freeze that copy. How much can the original absorb from it? In the [two-town experiment](PRACTICE.md), average Y success reached 80% after 6 offline optimizer steps for a student with childhood and X, 17 for a student with X alone and 49 for a fresh student. The teachers had already done 16 Y practice sessions and differed in proficiency.

![The effect of offline steps and repeated practice on old and new tasks](practice.png)

One long sleep and 16 shorter sleeps with the same total of 64 replay steps gave similar results. After childhood, the difference in Y success was 1.05 points in favor of sleeping at the end, with a 95% interval from −1.50 to +3.33. We found no clear advantage to spacing those steps here.

## Where does it fail?

The simulator supplies clear cues. The longer trip puts familiar skills in sequence. To test actual combinations, we put a permit statement and a budget in the **same decision**. The agent had to learn whether it should accept when both tests pass, or when exactly one passes.

- **Both.** After four updates the short curriculum scored 91.54%. Scratch scored 75%, which always declining would also achieve.
- **Exactly one.** After 64 updates the short curriculum scored 74.71%. Scratch reached 98.40%. The earlier advantage had reversed.

[See both learning curves as data](combined/scores.csv). The test pairs were withheld. This result makes the case for testing transfer against a fresh start even when the new problem looks familiar.

## Reproduce

Use [the project environment](../#quick-start) with a CUDA wheel for training. From the reinforcement-learning directory run

```sh
python -m pip install --upgrade --force-reinstall torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python run.py childhood --device cuda
```

Rebuild the text, CSVs and figures without training with `python run.py reports`. Results go into a new directory under `runs/`. The [saved students](confirm/integrated.safetensors) contain one complete final policy per seed, for the first rotation of the order. [Tests](../src/test_childhood.py) show how to load and score them.

[Back to the reinforcement learning studies](../)

# Which moments should a pilot remember?

**Original pre-experiment proposal.** The measurements below come from the [six-pilot study](../return/REPORT.md). For the follow-up see [what ran](DESIGN.md), [fixed settings](protocol.json), [the exploratory 16-note extension](FOLLOWUP.md) and [results](REPORT.md).

Two riders receive the same illustrated cycling lesson. One used to ride and now falls over. The other has never ridden. If the first rider recovers with fewer examples or less practice, we have evidence that past experience still helps. If they learn equally well, the lesson itself may explain the result.

I would run that comparison first. Then I would ask whether a pilot can pick its own reminders **before it knows the next task**.

| Decision | Evidence to look for |
|---|---|
| Does the rider remember anything useful? | With the same notes and practice, a former lander outperforms a flight pilot that never learned to land. |
| Is selection worth the effort? | At the same byte budget, chosen notes outperform random ones without sacrificing flight. We also measure the time it takes to choose them. |
| Should we store a whole network instead? | Compare the combined cost of notes, rehearsal and the final student against simply keeping two pilots. |

## What the old experiment established

We started with a LunarLander-v3 policy trained with PPO. We added a task cue and a flight output, then trained this shared network to imitate a separate Drift Relay pilot. Distilling flight alone drove successful landings from 96.7% to 0% across six pilots, using the same 50 held-out starts per pilot. Joint rehearsal preserved 94.3% landing success.

The earlier description of complete forgetting was too strong. I compared the original landing weights with the flight-only weights before any recovery. All 260 numbers in the landing output layer were bit-for-bit unchanged in each pilot. All 4,736 original parameters feeding it changed. Flight training used a separate output, so this is expected from the architecture. The comparison establishes a loss of behavior. It cannot tell us how much useful information survived.

For recovery we reconstructed 256 synthetic situations with the archived pilot's scores for all four actions. Each note used 24 bytes for eight observations and four scores in FP16. We repeatedly fitted the damaged pilot to these answers while matching a frozen copy of its flight behavior on new synthetic inputs. After 3,072 optimizer updates, landing and course completion both averaged about 96%. This required no simulator interactions during recovery training. Scoring used both games.

The 6 KiB figure measures the landing notes alone. The student already had 20,500 bytes of weights. The flight teacher, generated batches and optimizer also consumed working memory. The student could subsequently act without the notes. A separate pair of callable pilots using a known task label worked immediately in 20,396 bytes.

## 1. Did prior experience make the notes more useful?

First reuse the six archived notebooks. Hold the inputs, targets, task cue, architecture, flight teacher, optimizer settings and update schedule fixed within each seed. Change only the student's starting point.

| Student | What this tests |
|---|---|
| Former lander after flight-only training | Reproduce recovery |
| Same student with only the four landing outputs reinitialized | How much the intact readout contributes |
| Fresh student | How much the notes and flight targets can teach by themselves |
| Student previously trained only on flight | Whether equal prior flight practice explains a head start |

The old flight teacher itself descended from landing skills. Treat these runs as exploratory. For confirmation, train a flight teacher from scratch with PPO. Give the former lander and the student with no landing experience identical flight distillation from that teacher. Check their flight proficiency before recovery and show any mismatch. Keep every seed, including those that still land.

Measure at 0, 64, 512 and 3,072 offline updates. Include no landing notes and shuffled state–answer pairings as controls. A fresh student that catches up by 3,072 updates could still have needed more practice. Compare the full curves. Report landing alone as well as success on both games to distinguish learning to fly from relearning to land. For the history comparison, preselect the difference in landing success at 512 updates with 64 uniformly drawn notes, and show the gap at zero updates alongside it. An advantage already present at zero is evidence of retention. An advantage that emerges during practice suggests faster relearning.

## 2. Can the pilot choose better reminders than random sampling?

**Primary comparison.** At 64 notes (1,536 bytes), does automatic selection improve landing success after 512 offline updates over a uniform random sample while preserving flight?

1. Collect 4,096 consecutive observations during ordinary play by the trained lander on fresh training starts. Charge all 4,096 actions to collection. Give every selector the same observations and original action scores. Include failed approaches. Separately repeat with the earlier [synthetic generator](../../src/relay_sleep.py) to measure how much its hand-designed near-touchdown distribution helps.
2. Select and serialize the notes before exposing the selector to the flight task. Record their hashes. Keep the full pool and teacher outside the recovery process. Allow only the notes, flight-trained student and frozen flight copy as learned inputs at recovery. Use separate random streams for collection, selection, training, validation and testing.
3. Apply the same flight-only training across selectors. Branch from one identical resulting checkpoint per seed. Rehearse both behaviors with the [existing training loop](../../src/return_sleep.py) and [distillation loss](../../src/relay_sleep.py). Reuse each note equally to fill batches of 256 landing examples, alongside 256 synthetic flight examples. Keep the learning rate schedule identical through step 3,072. Evaluate after removing the notes.

### The math I would try

Prefer examples that represent many similar situations. Give extra weight to decisions that change easily when the network changes. After saving one useful example of a situation, a near duplicate should have little value.

For candidate $i$, record its last hidden layer $h_i$ and preferred action $a_i$. Make 16 temporary copies of the old policy. Add independent Gaussian noise to each hidden weight matrix with standard deviation 5% of that matrix's root mean square weight. Keep biases and the action layer fixed. Use the same copies for every example.

$$
u_i=\frac{1}{16}\sum_{r=1}^{16}\mathbf{1}[a_i^{(r)}\ne a_i]
$$

This estimates how easily a decision changes under small disturbances. It says nothing directly about the cost of a mistake. A wrong move near touchdown may be catastrophic even when the pilot is confident.

For two situations let $k_{ij}$ measure how well one can represent the other. Use the median positive pairwise hidden-state distance for $\sigma$, falling back to 1 if all distances vanish.

$$
k_{ij}=\mathbf{1}[a_i=a_j]\exp\left(-\frac{\lVert h_i-h_j\rVert^2}{2\sigma^2}\right)
$$

Select a set $S$ of at most $K$ notes by maximizing weighted coverage, a facility location objective.

$$
F(S)=\frac{1}{N}\sum_{i=1}^{N}(1+u_i)\max_{j\in S}k_{ij}
$$

Start with zero coverage. Repeatedly add the candidate with the greatest increase in $F$, breaking ties by collection order. A sample that switches actions on 8 of 16 perturbations receives weight 1.5. A thousand similar frames can still dominate a single rare event, so we should examine which situations the rule misses.

This is a programmed selection rule using the agent's own responses. We supply the task boundary, budget and rehearsal schedule. Learning when to save, sleep or retrieve would be a separate experiment.

### Comparisons and limits

- Test **16, 64 and 256** notes (384, 1,536 and 6,144 bytes). Compare uniform sampling without replacement, balanced sampling across available actions, the most unstable decisions alone, coverage alone and weighted coverage. Use five draws for randomized selection and average within each pilot. Run the full teacher and separate pilots as references with their actual storage costs.
- Use the six archived pilots to debug. Lock the protocol before fresh confirmation. Plan for 32 fresh paired training seeds if the paired standard deviation is around 10 percentage points. This is a rough 80% power calculation for a five-point effect with a two-sided 5% test. Revisit that estimate using pilot variation before fixing the fresh sample size. Keep secondary comparisons exploratory.
- Use 100 fresh landing starts and 512 fresh relay courses per pilot, paired across methods. Report per-pilot differences and 95% paired bootstrap intervals over pilots. Keep mean reward, landing rate, course completion and the original two-set reward check separate. Do not count repeated starts or notebook draws as independent training runs.
- Keep the old [PPO results](../return/REPORT.md) alongside the pilot comparison. For a claim about online relearning, rerun scratch PPO, returning PPO and returning PPO with the four landing outputs reset on the same fresh seeds. Report failures at the action limit and separate the cost of collecting demonstrations from recovery time. PPO sees game rewards. Rehearsal has the additional information in expert answers.
- Call it a useful win if the primary mean gain is at least five percentage points, the interval excludes zero, and the lower confidence bound on flight change exceeds −2 points versus uniform selection. Report flight loss from before sleep too. If random selection ties, prefer the cheaper option. Compare against coverage alone before attributing any advantage to the perturbations.
- Save checkpoints, selected notes, parent identifiers, raw scores, interaction counts, optimizer steps, time per stage, peak working memory, persistent bytes and deployment bytes. Use the 5090 for selection and learning, with a single low-priority CPU process for Box2D. Report collection and selection costs even when recovery uses zero new actions.

## What would support a paper?

The current data make a reproducible case study. The most interesting question is whether **past skill reduces the number of examples needed to recover compared with an equally practiced newcomer**. A second question is whether selection improves that tradeoff. Either answer could be useful. Before claiming generality, repeat on a different task family and in a sequence of at least three tasks sharing one fixed memory budget. Compare direct PPO on the second task with the current imitation protocol.

Relevant precedents include [policy distillation](https://arxiv.org/abs/1511.06295), [selective experience replay](https://arxiv.org/abs/1802.10269), [synthetic rehearsal in RL](https://arxiv.org/abs/1812.02464), [small synthetic teaching sets](https://arxiv.org/abs/2406.15042) and a [2026 preprint on recovery using a world model](https://arxiv.org/abs/2607.19749). The selection idea draws on [representative subset selection](https://proceedings.mlr.press/v119/mirzasoleiman20a.html). No priority claim is implied.

**Audit trail.** To check the output layer, compare the final four rows of the original actor's output matrix and its biases with the transposed first four output columns and matching biases in the shared actor. The [projection code](../../src/lander_return.py) shows the layout. The [checkpoint inventory](../return/checkpoints.csv) lists the original and flight-only files under the external and new_only folders for seeds 41–46, at action zero.

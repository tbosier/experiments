# How the ferry towns work

[Results](REPORT.md) · [Repeated practice](PRACTICE.md) · [World](../src/child_world.py) · [PPO and replay](../src/child_agent.py)

## What the agent sees

The experiment isolates what experience transfers when the interface is familiar. A feed-forward network sees a 48-number observation containing a scene indicator and the relevant fields below. The simulator supplies a small history buffer. The agent must learn how to use it. Every network uses the same observations and action mask. There are four moves on a walk and two choices elsewhere.

| Lesson | Observation and decision | Consequence |
|---|---|---|
| Walk | Relative x and y displacement to a destination on a 5 × 5 grid. Choose a compass direction three times. | Each move earns 0.25 times the decrease in Manhattan distance. Arriving earns 0.25 more. Stepping outside the board keeps the coordinate at its edge. |
| Pack | A sign indicates whether the gate needs a key. Take the key or a travel voucher. | The voucher earns 0.15 immediately. Carrying the required item earns 1 after the walk. The isolated lesson resolves immediately. |
| Permit | Two facts and an AND or implication symbol. Choose true or false. | 1 for the correct decision. |
| Market | See the price, toll and wallet. Decide whether the wallet can cover both. | 1 for a correct comparison. |
| Cache | Two signs from departure are available in the history buffer. A later prompt identifies which one is relevant. | 1 for choosing the indicated cache. |
| Circuit | Probe one of two switches. Wiring reverses at random each trip. Later see the probe action, its observed result and a requested light state. | 1 for selecting the switch that will produce the requested state. |
| Local ferry | A new town-and-tide symbol. Choose one of two boats. | 1 for the locally correct boat. The independent hidden bits for each tide can agree. There is no ferry lesson. |

All ten triples of the five non-walking lessons form different towns. A trip includes any probe and packing decisions, the walk, the remaining challenges and the ferry. There are seven active actions, or eight for a trip with a circuit. A trip succeeds only if all decisions that have a required outcome succeed. Either probe is valid. A wrong choice still lets the agent practice later decisions. No optimal actions enter the PPO loss.

The training sampler draws from 88 ordered start and goal pairs. Validation and test each reserve 24 disjoint pairs, stratified by displacement. Many pairs look identical to the policy because it sees only relative displacement. The held-out longer trip uses 308 six-move pairs on a 7 × 7 board, all five challenges and no local ferry. It tests sequencing and longer distances. The agent receives prompt boundaries, cue history and shaped rewards. It does not see pixels, learn where the history comes from, choose its own subgoals, or explore a large map.

## Learning and sleep

Each independent actor has two 64-unit ReLU layers and four bounded action logits. The 7,556 FP32 parameters take 30,224 bytes. PPO uses three full-batch optimizer steps, Adam with learning rate 0.004, a clip of 0.2, entropy coefficient 0.15 and per-agent gradient norm clipping at 0.75. Each advantage uses the undiscounted sampled reward to go minus the mean of the other active trips at that decision, scaled by the actor’s root mean square advantage. Inactive padding contributes no actions, rewards or loss. The learning rate and activation were chosen in pilots on separate agents.

A childhood update uses 32 examples of each lesson, for 192 short episodes and 288 actions. Walking-only uses 96 walks for the same action budget. A town update uses 96 new trips, for 672 or 768 actions. Validation uses 256 trips. The first greedy score reaching 80% qualifies, subject to the minimum update count. Misses are charged at 32 updates. Every test uses 512 independently generated trips per town. No test scores drive the optimizer or the stopping decision.

During sleep, keep visit counts from training. At each visited observation, ask the current teacher for probabilities of each action. Normalize each task's counts to sum to one and add its probability-weighted counts into a common table. The six childhood lessons together contribute one table if used. Each night a student minimizes cross-entropy against that accumulated mixture with Adam at 0.002. There are no new rewards, test examples or simulator actions in those updates. The table holds 491 observations × 4 actions × 4 bytes = 7,856 bytes. The final policy needs none of those bytes for inference. This approach depends on a small discrete observation space.

## What gets compared

1. [Initial comparison](../src/childhood.py). Twelve seeds (601–612) and all ten cyclic rotations of a random order per seed. Agents start fresh, carry weights, carry after 128 childhood updates, retrieve a specialist after childhood, or retrieve and sleep. Two controls reset to the childhood network at every town or practice only navigation before carrying weights. Retrieval uses the number of shared challenge types, with recency breaking ties. This is a hand-written similarity rule. The library saves every town endpoint. We tested stopping at the first pass including zero, and using the entire 32-update budget. A fresh optimizer starts each town.
2. [Curriculum cost sweep](../src/child_budget.py). Twelve new seeds (801–812), one randomized order per seed. The same starting weights, town draws and action coins are used across conditions. Six childhood lengths from zero through 128, each with and without rehearsal, plus a fresh-start control. Replay uses one actor and a table. It skips nights without new practice or an older teacher. Time one actor at a time on the RTX 5090, warming up before timing. Lesson times come from checkpoints of one continuous run per seed. Method order is shuffled. GPU synchronization brackets training, validation and replay separately. Checkpoint overhead, system load and short run times affect precision.
3. [Confirmation](../src/child_confirm.py). After inspecting costs we chose 16 childhood updates, omitted the specialist archive and required at least one PPO update per town. Twenty-four fresh seeds (1001–1024) each use ten rotations. Every local rule, route stream and sampled action stream is indexed by seed block and town within this comparison. After each town, the shared student does 16 offline steps. A dedicated walking-only control uses the same preparation cost. The final standalone student is saved for rotation zero, read back and scored again. Each seed gives one unit for paired resampling.
4. [Repeated practice](../src/child_practice.py). Twenty-four other seeds (701–724), each with ten assignments of two adjacent towns X and Y in randomized orders. The [practice report](PRACTICE.md) separates integration from a frozen teacher and the effects of alternating practice with sleep. During interleaving, the X teacher stays fixed and the Y target is recomputed from the latest waking policy on all Y observations visited so far. Identical starting states and random draws do not force identical actions after the policies diverge. Offline steps and practice sessions are separate units.
5. [Combined decision](../src/child_joint.py). Add the market and permit observations together and request one action. Reward acceptance for AND or exclusive OR in separate runs. Both rules are new. A fixed pair split holds back one quarter of the feasible input pairs within each of the four truth combinations. Sampling and evaluation give all four combinations equal mass. We tried 32 initializations (910–941). This exploratory test uses a different reward structure, with a single decision in every episode.

## Accounting and caveats

The parallel runs record the entire learning curve for all replicas. For early stopping they restore the actor and visit counts from the chosen checkpoint and discard all later practice before starting another town. The reported interactions describe the experience the agent used. Table generation, work beyond those checkpoints, evaluation and diagnostic projections consume additional compute. The timing sweep actually stops each agent and is the source of wall-clock comparisons.

The ten rotations share each seed’s weights, town difficulty and training streams. They balance positions, and are kept together for uncertainty estimates. The timing sweep has no rotations. The main score is whole-trip success on a fixed family of short, signposted tasks. Reusing components works particularly well when the new information consists of just two local bits. The separate combined-decision test shows one way this assumption can fail.

[Back to the overview](README.md)

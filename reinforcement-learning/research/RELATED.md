# What would be new?

Research snapshot, 29 December 2026. This is a targeted review of transferable control and robot learning. The new preprints and company demonstrations below carry different levels of evidence from peer-reviewed experiments. There is no single best algorithm across these settings.

## Three especially close precedents

1. **The cup task exists.** [RUABench F-DEV-01](https://ruabench.github.io/docs/fill-cup.html) evaluates a single gripper filling a cup to about 80%, handling residual flow, and placing it upright on a tray. It awards milestones for partial progress. The [benchmark and code](https://github.com/RLinf/RUABench) use Isaac Sim and Isaac Lab. We should report its standard score, separately track complete deliveries and explicitly label our modified dispenser stream. The tray is only one part of the requested kitchen journey.
2. **Active diagnosis exists.** [Rapid Motor Adaptation](https://arxiv.org/abs/2107.04034) trains a locomotion policy and a history-based adaptation module in simulation. [SPI-Active](https://proceedings.mlr.press/v305/sobanbabu25a.html) explores actions for identifying robot parameters. The 2026 [active self-diagnosis preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7345456) describes probing and routing quadruped recovery by fault diagnosis. The [fault-tolerant mixture-of-experts paper](https://arxiv.org/abs/2606.25965) evaluates specialist policies selected using explicit fault information. Our two-pulse result is a local demonstration of this family of ideas.
3. **Robot sleep exists.** [When Robots Sleep](https://arxiv.org/abs/2606.17493) studies offline consolidation into a shared robot policy using compact skill memories. [ACCRUE](https://changyeon.site/accrue/assets/paper.pdf) carries a small actor and critic between tasks and retains prior experience to protect behavior. [Retrieve-then-Steer](https://arxiv.org/abs/2605.10094) uses successful deployment episodes to guide a frozen policy. Test all three mechanisms separately. A retained teacher and a memory index both count toward storage.

## Which frontiers matter here?

| Research direction | What to borrow |
|---|---|
| Generalist actions and shared motor skills | [BFM-Zero](https://arxiv.org/abs/2511.04131) uses a common representation for different kinds of humanoid commands. [Physical Intelligence's π1 report](https://www.pi.website/blog/pi1) explores combining action, vision and language training. Some long tasks used additional data. Track which skills, examples and full sequences each agent saw. |
| Learning during deployment | [World-model feedback](https://arxiv.org/abs/2603.04029) uses prediction errors to trigger adaptation. [Learning While Deploying](https://arxiv.org/abs/2605.00416) feeds deployed experience into continued training. [RL Tokens](https://www.pi.website/research/rlt) trains a small actor and critic on compact representations for a hard portion of a task. Compare temporary state, retrieval and real parameter updates. Measure reset and verification time. |
| How to join independent policies | [Adversarial Skill Chaining](https://proceedings.mlr.press/v164/lee22a.html) shapes where one skill ends to suit the next. [Whole-body biped manipulation](https://arxiv.org/abs/2609.18930) uses a controller that can coordinate steps with reaching. Predict whether the grasp leaves the nozzle reachable and the cup stable for walking. |
| Learning the learning rule | [DiscoRL in Nature](https://www.nature.com/articles/s41586-025-09761-x) searches for an RL update rule across tasks. Start with a much smaller search over uncertainty updates, forgetting rates and probe choices. Compare with a fixed hand-derived rule on a withheld environment family. |
| Continual control and its limits | The [Banyan preprint](https://arxiv.org/abs/2606.00880) finds that diverse training can help initial transfer while hindering further adaptation. The [BEHAVIOR Humanoid preprint](https://arxiv.org/abs/2612.44088) reports 50 multistage tasks with its best evaluated policy completing about a third of trials. Measure long sequences and continued learning independently. |
| Decision theory and physical control | [Task-driven tactile exploration](https://people.csail.mit.edu/lpk/papers/p29.pdf) links sensing decisions to the manipulation objective. [Learning What Matters](https://arxiv.org/abs/2605.12084) addresses which physical parameters exploration can identify. [Liquid transport optimal control](https://arxiv.org/abs/2510.25255) explicitly models sloshing. Use analytic baselines wherever the physics permit them. |

## The narrower claim to investigate

Can we **learn which future checks to skip** by estimating the cost of losing a memory, and then preserve that benefit under a fixed storage budget when moving to a different robot or appliance?

For each candidate memory, estimate the difference in downstream performance with and without access to that memory. Measure how much of that difference persists after compressing it into shared weights and removing lookup. Test whether the same selection rule improves first encounters in two mechanically different settings, while separating the costs of extra simulator branches and prior training.

We should make a novelty claim only after a dedicated review of decision-focused experimental design, dual control, active system identification, metareasoning, decision-aware compression and continual robot learning. The existing evidence already rules out broad claims about inventing probing, skill libraries, zero-shot control or sleep.

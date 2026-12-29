# Can attention retrieve a fact after 100 other decisions?

This plan precedes the main training seeds. Four pilot seeds (1701–1704) checked feasibility. The pilot attention policies learned early, so the main runs check every four updates instead of every 16.

## Game

Four randomly ordered notes each pair a customer with one of four independently sampled codes. Customers are unique, codes may repeat. A fresh road shows one of four arrows per move. Choose the indicated action for 0.04 reward. The final customer is revealed only after the road. Choosing that customer's code pays 1. No instruction reveals the right action on the final screen. The four observation-only notes precede the first decision. Fixed-length roads and questions are independent of actions. No inventory, prior actions, prior rewards or mutable paths let the policy use the environment as extra memory. This is a controlled delayed-recall task.

## Training

- Compare a 64-unit GRU, the same GRU with update gate biases spread from zero to log(100), a single causal Transformer layer with four heads, and a copy of that Transformer with attention restricted to the four notes and the current token. Only the storage rule is supplied. There is no programmed lookup by customer or programmed answer. The Transformer has no positional embeddings. This task asks for an unordered association.
- Use 16 paired seeds 801–816, the same generated games and random draws within each training stage. Use complete histories for both rollout and optimization. Apply PPO with four passes, clipping 0.2, GAE (0.99, 0.95), entropy coefficient 0.01, equal weight for road and delivery losses, and per-step batch advantage standardization. Every stage gets 256 updates of 128 episodes. Sampling is online, with feedback from the chosen actions only.
- Each seed trains directly on 100 moves and separately on eight. Test the eight-move model at longer delays before learning there. Then continue its weights for 256 updates on the same 100-move games as direct training, with a new optimizer. Include eight-move training in the total cost of transfer.
- Check success on 1,024 fixed validation episodes every four updates including zero. Charge through the second consecutive check at or above 90% or 256 updates on misses. Train all the way to the cap regardless. Report steps, wall time for four students trained in parallel excluding setup and testing, and weight and memory sizes.

## Evaluation

Primary outcome is sampled delivery success at 100 moves after direct training. Compare the Transformer against each GRU, and the four-note policy against the full Transformer. Also examine 8, 50 and 200 moves, short-to-long transfer, the success curve, road accuracy and costs. Compute paired 95% bootstrap intervals by resampling whole seeds. Intervals describe the tested seeds and fixed evaluation games.

Use 4,096 cases covering all 256 assignments, four questions and four locations of the requested note. For each set of four possible answers, hold the other notes, road, question, order and final action noise fixed. Measure the fraction of sets where the policy answers all four correctly. Match roads and queries across models.

Check the mechanism at 100 moves by changing one item at a time. After a reset, present only the four saved notes and question, or an equal-size buffer of the last four road tokens and question. Change the requested customer's code and compare with editing a different customer's code. Test whether deleting all notes reduces success to chance. Log attention weights as a descriptive diagnostic. These tests change the policy input without retraining. The task does not test automatic discovery of what to store, a long-term skill library, or a return-conditioned Decision Transformer.

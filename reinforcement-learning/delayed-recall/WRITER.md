# Follow-up after the attention ranking

The first attempt to rank tokens from attention saved 1.28 useful notes out of four on average. This is an exploratory follow-up after seeing that outcome. We will keep each of the 16 trained 100-move Transformer readers frozen.

1. Apply the same attention ranking after eliminating duplicate arrivals from the four slots.
2. Learn what to keep from reward. Start with one zero logit per possible arriving symbol, with no note or road label passed to the writer. Use the REINFORCE policy gradient to reward four-item samples that let the frozen reader make a correct delivery. Use 128 batches of 256 new trips, Adam with a learning rate of 0.1, and a batch baseline. Compile the final logits to a 20-byte rank table and keep the best four arrivals deterministically at test time.
3. Train another writer with the same random draws but each trip credited for a different trip's reward.
4. Since the four important observations are rare by construction, try a frequency table learned from the exact same training streams. Give rare observations higher priority. A simple solution here is a reason to be cautious about generalization.

Run all four on the same interleaved streams as the first retention experiment, persist four bytes per game and read after a process restart. Measure how often they preserve the facts and the final success rate. The learned ranking is specific to this vocabulary and reward distribution.

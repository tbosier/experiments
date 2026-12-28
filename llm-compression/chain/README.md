# Can each block of text become a compressed skill?

**Yes, a small chain can keep learning.** I divided WikiText-2 into eight chunks. Each new chunk starts from the weights reconstructed from the earlier compressed updates. After the eighth chunk I reloaded the original model, applied the eight files in order and verified that the resulting weights matched the training endpoint exactly.

[Measured results](REPORT.md) · [Training and compression](../chain.py) · [Remove one update](../ablate.py) · [Run instructions](../#reproduce)

![Predictions on earlier passages and effects of removing changes](comparison.png)

## What worked

- **With all the text available**, uninterrupted training was faster and gave a lower test perplexity. At 19.54 MB of extra storage, compressing once at the end scored 17.53. The eight-piece chain scored 18.02.
- **At 2.44 MB**, repeated compression helped relative to truncating a fully trained model’s update once. Overwriting one small change as the stream arrived scored 18.08, merging the chain down to that size scored 18.15 and compressing once scored 18.64. Training the small factors directly from the outset gave the best prediction quality at this size, with perplexity 17.40. It kept 98.3% of the improvement in test log loss and took 92.2 seconds on this implementation. Uninterrupted dense training took 46.2 seconds.
- **Earlier text benefited from later text.** On the reserved part of chunk one the chain scored 19.96 after one chunk and 17.32 after all eight. Every earlier chunk's reserved text improved by the end.
- **The skills overlapped.** Removing the first change impaired prediction across every group. Across all eight removals the average effect on each change’s own group was almost identical to the effect on other groups. The update files are separable. Individual topics or facts need not be.

Lower perplexity is better. All options still need the original 269.03 MB model. The extra storage figures omit headers and optimizer state.

## How the chain works

For each trained matrix let the starting weights be W₀. Learn on chunk 1 and store two small matrices A₁ and B₁ whose product approximates the change. Replace the working matrix with W₀ + A₁B₁ before learning chunk 2. Compute the next difference against that reconstruction. Continue until the assembled weight is

```text
W₈ = W₀ + A₁B₁ + A₂B₂ + … + A₈B₈
```

Each product has rank at most four. Together the changes have rank at most 32 in exact arithmetic. Concatenating the eight left and right factors represents that sum directly. A one-time merge into dense weights allows ordinary inference. The order of **learning** matters because each new update was fit in the presence of all its predecessors. Dropping an intermediate update does not undo its influence on later training.

For the rolling version, calculate the cumulative difference against W₀ every time and keep the leading four directions. Only the latest file is needed for deployment. The reproduction keeps intermediate copies for inspection.

## Controls

All arms use the same SmolLM2-135M start, 605 batches in corpus order and a single global learning-rate schedule. Each batch covers up to 16 nonoverlapping windows of 256 tokens. Reserve the last 32 complete windows of each chunk. The total of 2,467,890 training predictions excludes the reserved text. All 256 reserved windows are scored after every chunk for the four main trajectories. The separate official test split measures generalization. Splitting by position can put neighboring parts of a single article on both sides of a boundary.

1. Continuous training carries the full weights and optimizer state through all eight chunks.
2. Reset training keeps the full weights but restarts AdamW at every boundary. The chain and rolling versions also reset AdamW. All arms keep the global learning-rate schedule.
3. Post-training compression takes rank 4 or 32 from the final difference. The chain can also be recompressed to rank four relative to W₀.
4. The direct rank-four baseline freezes the original weights, learns two factors for each trained matrix and keeps its optimizer throughout. As in the [separate shuffled experiment](../), it uses ten times the dense learning rate. The implementation uses extra low-rank operations in each forward pass and its clock is implementation dependent.

[Back to the language-model experiments](../)

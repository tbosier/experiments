# Does Wikipedia practice make a novel easier?

The rolling WikiText model needed **78 book updates** to reach a common validation target with ordinary fine-tuning. The original pretrained model needed **83** and the continuous WikiText model needed **75**. Training on WikiText first took 605 updates. If the only goal was to predict this novel, the original model got there in 5.35 seconds. Including the earlier training brought the rolling route to 73.87 seconds.

[Full results and uncertainty](REPORT.md) · [Training code](../book.py) · [Individual steps](steps.csv) · [Reproduce](../#reproduce)

![Validation perplexity on Book 11 and final test scores](comparison.png)

## What did the extra practice buy?

Initially both WikiText models predicted the novel **worse**. After one ordinary pass through the training chapters, the three models had almost the same test perplexity on later chapters, between 22.60 and 22.66. Their top guesses were right about 39.1% of the time. The clear benefit was on the earlier task. After the book the rolling start still scored 19.16 on WikiText, compared with 27.48 for the model trained on the book alone.

Recompressing the combined change every 16 book updates gave a different result. With the rolling start, 19.14 of the 28.18 book seconds went into compression and reloads. This run missed the validation target. Its book test perplexity was 25.33, worse than the 23.85 achieved by following the same compression schedule from the original model. At the first boundary the validation score went from 25.32 before compression to 26.92 after it.

Three follow-ups narrow down the tradeoff.

- **Reset AdamW alone.** Starting from the rolling WikiText weights, restarting the optimizer every 16 steps gave 22.70 book perplexity. Resetting explains little of the gap to 25.33.
- **Keep two patches.** Hold the first 2.44 MB patch fixed and compress only the book change on top of it. Book perplexity improved to 23.83, with WikiText at 18.88. This costs another 2.44 MB. Both patches are active together.
- **Train one patch directly.** Resume the two factors of the stored WikiText change. That took 14.66 seconds and gave 23.85 on the book, but WikiText rose to 20.85. Starting a fresh patch for the book gave 23.60 and 27.71 respectively.

## What fits on disk?

A single reusable rank-four change holds 2,442,240 bytes of FP16 weights. The original model plus this change takes 271.47 MB before headers. The latest patch replaces older ones during rolling deployment. Keeping a separate version for each stage increases storage linearly. Saving all trained differences in FP16 would cost 212.34 MB per version in addition to the shared base.

If only the newest model matters, [merging and saving](../book_export.py) gave **269,060,568 bytes** for the whole BF16 weight file under either training method. Rereading these files preserved both reported perplexities to three decimals. The model shape stays the same. A standalone version gives up the ability to remove a change without keeping another copy. These figures exclude training memory, tokenizer and inference caches.

For scale, an illustrative eight-billion-parameter model has 16 GB of 16-bit weights. A rank-four patch for a matrix with m rows and n columns costs 8(m + n) bytes. For 32 layers with width 4,096, two 1,024-wide key/value projections, full-width query/output projections and three 14,336-wide feed-forward matrices per layer, that comes to 20,971,520 bytes on top of the base. This is storage arithmetic. The prediction experiments here used 135 million parameters.

## How to check it

Run `python run.py book` from [llm-compression](../#reproduce). The code downloads [Project Gutenberg’s English edition of War and Peace](https://www.gutenberg.org/ebooks/2600) and checks the digest of the part used. It excludes the contents and epilogues, normalizes whitespace inside paragraphs and tokenizes each split separately. Books 1–10 train the model, Book 11 tracks progress and Books 12–15 test it. Each full 256-token window contributes 255 predictions. The order and 128 batches are identical across all book runs. The final batch contains nine windows.

1. [Prepare the starting points](../book_source.py) with the [eight-piece WikiText protocol](../chain/). The continuous starting point retains FP32 master weights. Its separate 48.32-second run repeated the earlier 46.17-second training trajectory with identical batch losses. The earlier report evaluates FP16 differences. The rolling starting point uses the stored rank-four factors from the eighth piece.
2. [Run the six comparisons and four exploratory controls](../book.py). Ordinary training updates all 210 attention and feed-forward matrices with AdamW. Recompression projects each cumulative change relative to the **original** model down to rank four, writes it to disk and continues from the reload. All runs start a new optimizer at the book boundary. The other hyperparameters match the WikiText stream protocol. Direct factor training uses the same tenfold learning rate as the earlier direct control.
3. [Replay steps 64–96](../book_steps.py) for the ordinary runs. The common target of 22.782 validation perplexity corresponds to 90% of the book-only reference model’s improvement in mean log loss. This is a descriptive comparison chosen for this run. The reference model and passage order affect the result. Intermediate steps outside the replay interval were sampled more sparsely.
4. [Rebuild the report](../book_report.py) from saved measurements with `python run.py reports`. The training clock includes optimizer steps and any repeated compression and reloading. It excludes data preparation, validation, testing, separate diagnostic reruns and standalone export. The training scripts retain intermediate files under `runs/` for inspection.

This is one novel, one text order, one small pretrained model and one hardware setup. It is unknown how much of the text the base model saw during pretraining. These measurements cannot establish whether later tasks generally get cheaper or whether reasoning improved.

[Back to language-model compression](../)

# How much of a new skill fits in a small language-model update?

I fine-tuned two pretrained language models on WikiText-2. I kept the starting models, subtracted their original weights and compressed each matrix of changes. The question is how much of the improved prediction survives when the extra file gets smaller.

**On SmolLM2-135M a 9.77 MB change kept 94.0% of the improvement in test log loss.** On the 360M model a 17.37 MB change kept 94.6%. Each requires the original model. Trying to shrink the pretrained attention and feed-forward weights themselves by this method destroyed prediction quality.

![Cost and accuracy of storing changes](comparison.png)

[Results by model and rank](REPORT.md) · [Eight consecutive chunks](chain/) · [From WikiText to a novel](book/) · [Compact CSV](scores.csv)

## What would I store?

For the 135M model the original weights take 269.03 MB. All 210 trained differences take another 212.34 MB at 16 bits each. Rank four adds 2.44 MB per adaptation. At inference I can add the change to the original weights once. A single 2.44 MB change plus the original requires 271.47 MB of 16-bit weights. A self-contained tuned model can also simply replace the old weights if only one version is needed. That keeps the normal forward pass and gives up the ability to remove the change unless the original or a reversible copy is preserved.

There is also a reason to keep changes separate. Training on WikiText improved test perplexity from 26.15 to 17.12, but Python source perplexity rose from 8.41 to 9.15. A directly trained rank-four adapter scored 17.22 on WikiText and 9.75 on Python. When I removed the update the original model predictions returned. This small check covers one other kind of text. It cannot tell us which facts or reasoning abilities changed.

## Three experiments

1. **[Compress a change after training](REPORT.md).** One pass through the shuffled training windows. Compare rank 1, 4, 16, 64 and 128 with the full change. Permute a rank-four update’s input and output coordinates, try training rank four directly, and apply SVD to the original matrices as a separate control.
2. **[Learn a stream in pieces](chain/).** Keep corpus order. Reserve the end of each piece, train on the rest, compress, then continue. Compare the saved chain to uninterrupted training, optimizer resets, one repeatedly rewritten update, and the same byte budget spent only at the end.
3. **[Switch to War and Peace](book/).** Ordinary fine-tuning needed 78 book updates from a rolling WikiText start and 83 from the original model to reach the same validation threshold. Recompressing every 16 book updates missed the threshold. Two separately saved changes worked better on the novel than repeatedly squeezing both tasks into one.

The shuffled and streaming protocols use different training windows and orders. Compare numbers within the same experiment.

## Reproduce

The archived measurements, tests and charts work without downloading weights or articles. These commands assume Linux with Python 3.12 in the `llm-compression` folder.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.4 safetensors==0.8.0 matplotlib==3.11.1
python run.py test
python run.py reports
```

For training I used a GeForce RTX 5090 with CUDA 13.0. The next commands install the GPU wheel and training dependencies, download pinned public models and data if missing, and write the weights, raw scores and reports under a new folder in `runs/`. To run on CPU, keep the CPU wheel, install the requirements, and add `--device cpu` to the training command. CPU uses FP32 and can produce different results.

```sh
python -m pip install --upgrade --force-reinstall torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python run.py chain
python run.py book
python run.py sizes
```

Use `python run.py all` for all three. Pick a fresh destination with `--out`. No API key or planner is used. The scripts save local model differences in safetensors format. The repository contains aggregate measurements and per-window scores. It does not distribute the models or the text.

## Measurement details

- Inputs are [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) and [WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext). [The loader](wiki.py) pins the revisions. Within each official split, concatenate the text fields as provided. Use the model tokenizer without extra special tokens, then nonoverlapping 256-token windows. Drop the incomplete tail. Each window predicts 255 next tokens. These scores depend on tokenization and context length. Pretraining exposure to this text is unknown.
- AdamW uses FP32 master parameters, BF16 autocast on GPU, 16 windows per batch, a warmup over about 5% of the steps and cosine decay from 0.00002 to roughly one tenth of that value. There are 621 updates in the shuffled experiment. Train all attention and feed-forward matrices. Embeddings, tied output weights and normalization parameters stay fixed. Validation is recorded without checkpoint selection. The 135M experiment uses three training permutations, and 360M is a single replication.
- [The compressor](compress.py) takes the FP16 difference in each matrix. It computes the leading singular vectors via the smaller Gram matrix in float64, splits singular values between two factors and stores both in FP16. Every score uses factors read back from disk. Directions can be permuted without changing rank or singular values. The direct rank-four [control](controls.py) learns two factors from the start with scale 2 and a peak learning rate of 0.0002. It uses one training permutation. Its Python comparison uses the same four modules as the other methods.
- The Python diagnostic tokenizes CPython 3.12.14 source for `typing`, `statistics`, `functools` and `pprint` in that order. The local Python version affects these inputs. The original digests are in the archived NPZ files. Timings depend on system load. Other experiments used the same machine. No inference speed claim follows from the file sizes.

[Back to experiments](../)

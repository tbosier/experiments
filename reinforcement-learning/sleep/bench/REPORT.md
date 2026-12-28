# What did it cost to put the notes away?

With this particular 16-entry memory, **direct lookup was both smaller and faster.** The sleeping agent rewrote 401 existing parameters. If that network is already needed elsewhere, the update adds zero parameters, and throwing out the notes frees 64 bytes. If the network is only there for this quiz, replacing that entire layer with the table saves 1,540 bytes.

The [benchmark](../../src/sleep_bench.py) tested the [exported agent](../logic_agent.safetensors) and [the same reader with an empirical score table](lookup.safetensors). Both take four options and pick the highest score. The lookup agent directly addresses one of 16 cells with the operator and the two reader bits. There is no similarity search or disk access per question.

| Deployment | Shared reader | Decision stage | Total data | Actual file | Median µs per question | µs per question, batches of 256 |
|---|---:|---:|---:|---:|---:|---:|
| Reader + direct lookup | 54,020 B | 64 B | 54,084 B | 54,572 B | 54.50 | 4.85 |
| Reader + neural controller after sleep | 54,020 B | 1,604 B | 55,624 B | 56,496 B | 65.71 | 5.22 |
| Precompute the reader as well | 6,144 B | 64 B | 6,208 B | 6,208 B | 16.10 | 0.13 |

The first two rows hold the neural reader constant. It has 13,505 float32 parameters. A table of 16 float32 expected rewards occupies exactly as much space as the original 16 pairs of uint16 counts. Storing just the means discards the evidence counts. The neural controller has 401 float32 parameters before and after replay. Safetensors adds file headers. The [third deployment](../../curricula/composition/skill.bin) packs every possible reader prediction into bits, exploiting the finite input space. Its existing NumPy implementation expands those bits and probabilities to 49,280 bytes in memory after loading. The totals above exclude code, framework objects, training state and working buffers.

On already-read clauses, the medians were **4.55 µs** for a direct lookup and **21.16 µs** for the controller. Both paths include converting the two bit arrays to the required inputs and picking the best of four. The reader dominates the full quiz. [Raw measurements](timing.json) are from agent 64 on a Ryzen 9 5900X, NumPy with one BLAS thread, two warmups and 21 rounds in shuffled order, using the same 1,024 archived confirmation menus. Each batch timing round cycles over the four operations eight times. These are implementation measurements, sensitive to Python overhead and hardware. They do not predict latency for a large database or a shared multitask network.

The saved decisions match the earlier [accuracy checks](../REPORT.md) for that agent. At the population level, the two approaches were one correct answer apart in 65,536. These rewards came from a separate bandit teacher. The comparison isolates two ways to deploy its knowledge.

From the reinforcement-learning folder, run `python run.py bench`.

# Compiling a lesson during sleep

[Explore the 128 saved agents](explorer.html) · [Results and uncertainty](REPORT.md) · [Run settings](run.json) · [Earlier sleep experiment](../sleep/DESIGN.md)

Open the explorer in a browser and select **Missed warning**. Compare the old network, the compiled rule and the network trained on that rule. Then try **Local exception** and change the location to **Unknown location**. The sensor bits stay fixed while the remembered site changes the decision. **Changed wiring** lets you switch the sensor adapter on and off. The page runs locally and shows the candidate update even when the optional cost check kept the old policy.

**All 128 saved networks reproduced the general rule after at most 16 offline updates.** Applying every update raised the average cost of the next day. A few old false alarms had also protected the agent at locations it lacked room to remember. The experiment measures both rule accuracy and the cost of acting on that rule.

## Try the compiler on its own

Run from the reinforcement-learning folder. This example needs Python and NumPy. It has no dependency on the training archives or a model service.

```sh
demo=$(mktemp -d)
cat > "$demo/example.rules" <<'EOF'
is_open(a,b) = (a & b) | (a & ~b)
action(a,b,c) = is_open(a,b) ^ c
EOF
python src/sleep_compiler.py "$demo/example.rules" "$demo/example" \
  --export action --bits 000 100 110 111
cat "$demo/example.audit.json"
```

The outputs are **0, 1, 1, 0**. Flipping `b` can never change the result, so the audit lists `b` under `dead`. Add `--native` to the compiler command to build and check a Martin executable. The first argument is the leftmost digit of a word and bit zero of an integer key.

Each line defines one function of one to eight Boolean arguments. Expressions can use `0`, `1`, variables, parentheses, earlier functions and the operators `~`, `&`, `^`, `|` in descending precedence. They mean NOT, AND, XOR and OR. Names start with a lowercase letter. Recursion and arbitrary Python calls are rejected.

The [Python front end](../src/sleep_compiler.py) evaluates every possible input, builds a reduced ordered decision graph, merges identical branches and shares computations across exports. It emits [Martin source](library.martin) for batches of bits. Each node selects a branch with `low + bit .* (high - low)`. Martin builds the executable with no changes to its compiler or runtime. The front end checks the [portable graph](library.graph.json) and, in native mode, the executable against the original rules on every input. This verifies translation. Separate experiments check whether the proposed rules are useful.

## What the agent learned

1. **Propose.** [GPT-6.3 Astra at max effort](astra.json) received [anonymous reward counts and three days of logs](experience.txt) from 64 discovery agents and three development warehouses. Its [library](library.rules) reused AND and OR to combine a two-sensor routine condition with a five-sensor warning. A [simple search for short conjunctions](../src/sleep_baseline.py) matched all 768 development decisions, yielding identical transfer with the same search procedure.
2. **Adapt.** We specified that sensors could be reordered and flipped. The [search](../src/sleep_transfer.py) considered 21,504 distinct behaviors per world. Each location casts one vote based on its majority outcome, with ties abstaining. Days one through three determine the best mapping. On day four it must be unique and cost no more than voting by exact sensor pattern at newly visited locations. Both policies agreed on every such visit on the original boards. Only the separate simulator probe on all 256 inputs tests the withheld patterns. The study covers 128 archived and 128 fresh worlds.
3. **Repair.** Mixing neighboring bits with XOR defeated the original search. A [second Astra call](adapter.json) saw the library and [16 paired readings](calibration.txt) with no action labels. Its decoder reused XOR. Acceptance required a one-to-one mapping and agreement on those pairs and 176 additional pairs. Both the decoder and a search over XOR combinations recovered all 256 original readings.
4. **Integrate.** The [experiment](../src/sleep_experiment.py) trains copies of the archived six-night neural policies on all 256 synthetic inputs labeled by each accepted rule. It saves the first tested [weights](integrated.safetensors) matching every decision, keeping the prior weights if verification fails. Inference then works without consulting the rule.

The [logic comparison](../src/sleep_preferences.py) exposed a different loss. Boolean answers discard preferences among options with the same truth value. Retaining [two bytes of rankings per agent](preferences.bin) preserved every greedy choice previously made with 64 bytes of reward counters. This excludes the shared program and frozen reader. The rankings cannot update the original reward means.

## Choosing what to deploy

The proposed memory policy keeps up to eight sites where the network would go, with at least three incidents across at least two days and no clear visits during days four through six. It ranks them by avoided cost. Missing a high-cost pause costs 20 units. An unnecessary pause or missed routine pause costs one.

The [cost check](../src/sleep_protect.py) was added **after** seeing the archive tradeoff. It replays days four through six with each policy's own exceptions under the same selection rule, keeping the candidate if cost does not increase. Day seven scores the frozen decisions. In [128 additional replication worlds](replication/deployment.npz), the check raised coverage of the withheld warning from 95 to 124 agents. Mean cost changed little, from 190.90 to 190.76 per 1,000 visits. The warning probe is separate from day-seven traffic, which excludes withheld patterns.

[Back to the question and run commands](README.md) · [Environment setup](../README.md)

# Can a compiler shrink a memory?

A planner proposed small Boolean functions from synthetic reward histories. A compiler removed unused inputs and merged repeated decisions. I then tested whether old rules could work after swapping or inverting sensors.

**Two bytes per agent plus shared logic preserved every greedy quiz choice.** That compression discards the counts needed to update the old reward estimates. And perfect rule accuracy could still increase the cost of warehouse mistakes. A simpler search also found the rules.

From the [RL folder](../#quick-start), run the portable study with the saved planner responses.

```sh
python src/sleep_compiler.py compiler/library.rules runs/example --export f0 --bits 00 01 10 11
python run.py compiler
```

The optional [Martin](https://github.com/tbosier/martinLang) backend compiles the emitted source. Put its executable on your path or set `MARTIN_BIN`, then add `--native` to the second command. Native binaries are built locally.

[Design](DESIGN.md) · [Results](REPORT.md) · [Open locally](explorer.html) · [Compiler](../src/sleep_compiler.py) · [Challenge cases](../src/sleep_experiment.py) · [Rules](library.rules)

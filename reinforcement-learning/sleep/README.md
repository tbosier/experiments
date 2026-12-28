# Can an agent put its notes away?

An old quiz controller had forgotten some lessons. A separate bandit still had the score estimates. Could the controller absorb them offline?

**Accuracy without lookup went from 69.69% to 93.49%.** The controller and the table ended up one correct answer apart over 65,536 questions. Sleep changed the values of existing weights. For these 16 entries, directly reading the table was still faster and smaller.

A second experiment asks which warnings generalize across warehouses and which exceptions the agent should remember by location. Try the same observation at a familiar site from the [RL folder](../#quick-start).

```sh
python src/sleep_agent.py warehouse 25 --location 533
python run.py sleep
python run.py bench
```

[Design](DESIGN.md) · [Results](REPORT.md) · [Lookup speed and memory](bench/REPORT.md) · [Logic replay](../src/sleep_logic.py) · [Warehouse policy](../src/sleep_policy.py)

# Can practice on small businesses help an agent run 30 warehouses?

**Yes, for adaptation.** Reusing the lesson saved 33 updates and made new training 2.37× as fast. Counting the original lesson left only one update saved. The total timing difference was too small to distinguish from a tie reliably.

| Start | Prior seconds | New seconds | New updates | All seconds | All updates |
|---|---:|---:|---:|---:|---:|
| Scratch | 0 | 0.15231 | 56.25 | 0.15231 | 56.25 |
| One warehouse | 0.06062 | 0.07764 | 28.25 | 0.13825 | 60.25 |
| Two, four or six warehouses | 0.07209 | 0.06422 | 23.25 | 0.13631 | 55.25 |

These are means over 16 paired seeds on one warm RTX 5090, including progress checks. All 48 runs passed. The mixed lesson saved time on the new task in all 16 pairs. After paying for the lesson, it saved time in 10. The 95% paired interval for the total saving runs from a 1.3 ms loss to a 32.8 ms saving. Without validation, training including the mixed lesson took 0.12251 s versus 0.12188 s from scratch. Initial compilation can take seconds.

[Interactive results](https://github.com/tbosier/experiments/releases/download/rl-inventory-v1/explorer.html) · [Measurements](REPORT.md) · [Run it](REPRODUCE.md) · [Main plan](PLAN.md)

![Warm training time and the fraction of businesses clearing two service floors](comparison.svg)

## What did the agent practice?

The agent runs a hub that buys three products and ships them to regional warehouses. Orders arrive after uncertain delays. Customer demand varies weekly and sometimes spikes. A backup warehouse can fulfill a shortage but may miss the delivery promise. Every supplier offers a discount one day a week. Buying extra on sale ties up space and incurs storage costs.

The mixed lesson gives a small network 32 updates on 2,048 randomized businesses with two, four or six warehouses. Each business runs for 42 days. The network learns how much extra stock to keep at each site and how much to buy on sale. We differentiate the simulated expense and service penalties through the daily inventory flows to update its weights. The physical rules are supplied. Learning uses analytic policy gradients.

Next we keep the weights, restart the optimizer and give the policy 30 warehouses. One copy of the network serves all locations. Its 1,730 parameters take 6,920 bytes in FP32. The scratch agent gets the same architecture, forecasts, stock arithmetic and knowledge of the delivery network with fresh weights. This isolates the effect of previous practice within an engineered replenishment policy.

The mixed agent already cleared the service floors before updating on 30 warehouses. It spent 4.387 units of synthetic currency per unit delivered, against 4.265 for the conventional rule. Practice was still needed to reduce expense. At the first combined pass, it filled 99.29% of units and delivered 98.36% on time for 4.242 per delivered unit. Scratch reached almost the same outcome. The conventional rule and both learned policies spent about 2.43 per delivered unit on purchases.

## Who gets left short?

Averages can hide poor performance in individual businesses. In a [separate follow-up](SERVICE.md), we used the full training histories to choose policies that cleared both service floors for as many businesses as possible. We held the validation spending ceiling fixed and evaluated on 2,048 additional networks.

| Method | Businesses meeting both floors | Expense per delivered unit |
|---|---:|---:|
| Conventional safety stock | 52.9% | 4.269 |
| Rule accounting for backup warehouses | 72.7% | 4.264 |
| Learned from scratch | 92.1% | 4.260 |
| Learned after mixed practice | 93.2% | 4.261 |

Most of this improvement also appeared with scratch training. Increasing the validation budget by 5% let the backup-aware rule cover almost every business. A network passing the test can still leave particular customers short.

## Scope

This synthetic study tests a single family of hub-and-spoke networks. It assumes known demand forecasts, known delay risks, fractional stock, automatic backup fulfillment and the same supplier discount pattern across sizes. Each test business has one realization of demand and delays. There is no observed customer churn. Service is a proxy. The money amounts have no real-world calibration.

The method uses known simulator mechanics, a size-independent policy and ordinary transfer. We did not run a causal discovery comparison. Relevant prior work includes [differentiable inventory policy optimization](https://arxiv.org/abs/2306.11246) and [zero-shot inventory generalization](https://arxiv.org/abs/2411.00515). A useful next test would reuse one fixed lesson across distinct supply structures and compare total cost against direct training and pooled training under identical budgets.

# Transfer to 30 warehouses

## Question

Will a safety-stock policy trained on businesses with two, four or six regional warehouses learn a 30-warehouse operation faster than a new copy? Compare one-warehouse lessons too. The central supply hub is additional in every business. All data are synthetic.

Pilot seed 99 informed the masks, price schedule, model and loss. The initial fixed-price pilot made procurement per unit almost constant. A second added a known weekly sale. Neither pilot enters the measurements. Before the 16 paired trials we set the following rules.

## Primary test

Use training seeds 3101–3116. Compare mixed-size preparation with scratch. The single-warehouse lesson is secondary. Both lessons get 32 optimizer updates and every path gets 128 updates on 30-warehouse networks. Sample 64 fresh businesses per update, 42 daily decisions each. Use the same initial weights and the same large-network training draws within each pair. Reset Adam between phases. Use the simulator's gradients for every learned policy. Count updates, network-days and elapsed time both with and without the lesson.

The decision rule must fill at least **99% of units** and deliver at least **98% of requested units on time** on each of two fixed 256-business validation panels. Each business operates for 84 days. Discard the first 14 days for scoring in both training and evaluation. Also require pooled operating cost per delivered unit no higher than a calibrated conventional policy. Include actual purchasing, storage and transport expenditures. Lost sales and late deliveries carry additional incentives during training only.

Select the cheapest qualifying conventional order-up-to rule on validation. Search separately over hub and regional stock buffers and how much extra to buy during sales. Use this as the cost threshold. Also test a rule that adjusts stocks for whether a backup warehouse can fulfill on time. Include zero updates and check every four. Take the first qualifying checkpoint, charge misses 128 and report attainment separately. Report time to the service floors alone too. Time one policy at once with GPU synchronization, recording training alone and training with validation. Exclude compilation, warmup, setup, test evaluation and writes. Rotate run order.

## Secondary checks

Test before adaptation, at the selected checkpoint, with equal total updates (128 including preparation), and at the full adaptation budget on 2,048 unseen businesses. Include a validation-selected low-cost feasible checkpoint to distinguish speed from best achieved cost. Measure retention on 512 earlier-size businesses. Compare stockouts, partial lines, late service, spend components, per-business variation and speed. Resample paired training seeds for mean difference intervals. Shared test businesses and simulation families limit the interpretation. Results conditional on selection or success are descriptive.

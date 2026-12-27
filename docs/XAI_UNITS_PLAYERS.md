# XAI-Units player partitions

The benchmark now has three explicit levels.

- **Time players** are individual observations under the interventional baseline game.
- **Interval players** are disjoint declared event windows. Overlap is rejected rather than silently double-counted.
- **Mechanism players** are full hidden component paths. Mechanism Shapley values are computed by toggling complete component paths while keeping the same baseline and fixed model.

The player partition is part of the estimand. Results from different partitions should not be pooled into one ranking without a declared aggregation rule.

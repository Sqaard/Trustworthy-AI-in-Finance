# Consolidated XAI evaluation

`run_full_evaluation.py` aggregates the benchmark across linear and bilinear handcrafted models.

The report contains

- method-level MAE, RMSE, rank correlation, completeness, and evaluation cost,
- a separate interaction-model section,
- boundary IoU and representation-error summaries,
- explicit claim limits.

Exact Shapley is used as an oracle control for small units. It is not treated as a universally preferred explanation. The declared player partition and interventional baseline remain part of every result.

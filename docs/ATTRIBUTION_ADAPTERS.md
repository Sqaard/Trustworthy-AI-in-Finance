# Part 6 attribution adapters

Every adapter returns the same `AttributionResult` fields: method name, player values, baseline, model and baseline outputs, evaluation count, and game metadata. This makes computational cost and completeness visible in the benchmark tables.

## Implemented methods

- **Exact Shapley** enumerates the interventional baseline game for small windows. It is the reference adapter for nonlinear unit tests.
- **Permutation attribution** averages marginal contributions over declared random orders. The seed and number of permutations are recorded.
- **Integrated Gradients** follows the straight-line path from baseline to input. The first implementation uses central finite differences for arbitrary black-box predictors. It is a numerical adapter, not a claim that a financial path should be linear in input space.
- **Occlusion** supports explicit temporal groups. A group contribution is distributed uniformly across members, which is recorded as part of the method metadata.

## Evaluation metrics

For a reference vector (\phi^*\), the adapter records MAE, RMSE, relative (L_2) error, rank correlation, absolute completeness residual, and model evaluations. Completeness is checked against (f(x)-f(b)) under the same baseline.

## Interpretation discipline

Different adapters answer different questions when their baselines, replacement laws, or player groups differ. The benchmark compares methods within a frozen unit and reports the game metadata. A ranking across incompatible games is not a scientific conclusion.

# E13 consolidated Financial XAI-Units evaluation

The consolidated evaluator reports five method/model groups across 42 units.

| Model | Method | Mean MAE | Mean evaluations |
|---|---|---:|---:|
| linear | exact Shapley | 3.57e-18 | 256 |
| linear | Integrated Gradients | 5.19e-16 | 512 |
| linear | permutation | 4.52e-18 | 1,025 |
| bilinear | exact Shapley | 0 | 256 |
| bilinear | permutation | 7.22e-07 | 1,025 |

The mean shifted-boundary IoU is 0.880. Mean representation-error (L_2) is 0.00257 and the maximum in the controlled sweep is 0.00445. These are controlled oracle results under the declared interventional game. They do not establish a universal ranking of attribution methods.

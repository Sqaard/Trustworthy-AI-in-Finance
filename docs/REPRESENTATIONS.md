# Mathematical representations

The representation layer now contains explicit baselines for the main views in the protocol.

| Representation | Implemented object | Available information | Limitation |
|---|---|---|---|
| Log-return | `LogReturnSeries` | price/return transformation and reconstruction | depends on adjustment policy |
| Haar MODWT-style | `modwt_haar` | redundant scale contrasts with circular boundary | finite Haar baseline, not a full production MODWT implementation |
| Scattering-style | `scattering_features` | first and second modulus statistics across scales | compact Haar descriptor, not the full Mallat scattering stack |
| Dictionary learning | `learn_dictionary` | recurring local atoms and sparse reconstructions | small alternating baseline, requires stability and economic interpretation |
| Matrix Profile | `matrix_profile` | motifs, nearest subsequences and discords | naive (O(n^2)) implementation |
| Econometric baselines | `estimate_ar1`, `estimate_garch_moments`, factor module | persistence, variance and common-factor residual diagnostics | moment estimates are not structural identification |

These objects produce representations. Primitive labels remain a separate step with detector agreement, specificity, stability, null, and falsification gates.

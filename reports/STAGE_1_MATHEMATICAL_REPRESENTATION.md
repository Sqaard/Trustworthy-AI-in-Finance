# Stage 1 — Mathematical Representation

## Mathematical result

For positive prices (P_t), the base representation is

\[
r_t=\log(P_t)-\log(P_{t-1}).
\]

The repository implements six representation families.

| Representation | Implemented result |
|---|---|
| Log-return and stylized facts | mean, dispersion, skew, excess kurtosis, return/absolute/squared ACF, semivariances |
| Haar MODWT-style | redundant circular-boundary detail coefficients without decimation |
| Scattering-style | first and second modulus statistics by scale |
| Dictionary learning | alternating normalized atoms and sparse local codes |
| Matrix Profile | naive z-normalized motif/discord distances |
| Econometric baselines | AR(1), GARCH moment diagnostics and factor residuals |

## Visualization

![Representation pipeline](figures/stage1_representation_pipeline.svg)

## Reproducible artifacts

- Code `src/financial_xai/representation.py` and `src/financial_xai/representations.py`
- Documentation `docs/REPRESENTATIONS.md`
- Tests `tests/test_representation.py` and `tests/test_representations.py`
- Visualization source `scripts/build_stage_visuals.py`

## Limitations

- The Haar implementation is explicitly a finite MODWT-style baseline, not a complete production MODWT library.
- The scattering implementation is a compact Haar descriptor, not the full Mallat scattering cascade.
- Dictionary learning is a small alternating baseline and requires stability analysis across seeds.
- Matrix Profile is (O(n^2)) and intended for validation windows.
- A representation is descriptive. It does not identify an economic mechanism.

## Negative result

No representation is promoted directly to a primitive label. The project keeps representation and mechanism discovery separate.

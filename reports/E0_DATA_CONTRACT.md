# E0 observation-design audit

The current local source directory contains 44 assets. The audit found 2,811 union return dates from 2016-02-02 through 2026-11-30 and only 274 dates in the strict 44-asset intersection. The strict intersection is therefore unsuitable as the sole research panel because several assets begin in 2022 and several source histories end in 2023.

Thirty-six assets have histories reaching 2020-12-31. Twenty assets cover the full 2022–2023 interval. The earlier 44-ETF report used a 2016–2023 calendar window. This audit shows why the next experiment must freeze a date cutoff and a missingness policy before detector calibration.

## Protocol decision

For the main discovery experiment, use a **2016-02-02 through 2023-12-29 development panel** with assetwise finite-return windows and an explicit coverage table. Do not impute returns. Require at least 80% observed coverage per asset in the chosen window. Keep the strict intersection as a sensitivity control.

The source directory is not a public data lock. Its histories extend into 2026 for some assets and stop in 2023 for others. The release experiment must store source hashes and a fixed end date before economic claims are made.

# Part 8 known-world validation

Before interpreting a detector on market data, the detector is evaluated on a controlled path with known event masks. The world contains three isolated jumps and a 31-session negative-return drawdown episode under a fixed background seed.

The report contains sensitivity metrics for `SHOCK` and `DRAWDOWN_DEPTH`, plus a permutation negative control. A detector can have perfect sensitivity and poor precision. That outcome is retained because it means thresholds are not yet specific enough for grammar discovery.

The negative control shuffles the return path while keeping an all-false oracle. It measures how often the operational detector fires on a path with no labelled event. This does not prove that a market detector is invalid. It quantifies the false-positive pressure that later calibration and surrogate tests must address.

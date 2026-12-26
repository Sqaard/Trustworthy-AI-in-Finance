# E4 ordered composition discovery

The development panel contains 752 detected events across 36 assets. Ordered pairs and triples were mined with a maximum gap of 21 trading observations. The primary null preserves each asset's event positions and shuffles primitive labels in blocks of five events. An iid label permutation is retained as a sensitivity control.

## Main result

With the block-preserving null, **zero** candidate sequences survive Benjamini–Hochberg FDR at (q=0.05). The smallest empirical p-values are 0.005, but the corresponding null distribution remains high after preserving local event-label dependence. No sequence enters the accepted grammar.

With the iid label null, **14** sequences are FDR-rejected. This is exactly the failure mode anticipated by the protocol. iid permutation destroys persistence and local label dependence, making self-transitions and mixed sequences appear artificially significant.

## Interpretation

The current data support a detector-level event table, but they do not support a validated universal temporal grammar. Self-transitions such as `SHOCK → SHOCK` and `DRAWDOWN_DEPTH → DRAWDOWN_DEPTH` are especially sensitive to the null. The next grammar experiment requires circular shifts, asset-group stability, and explicit comparison with unordered co-occurrence before any composition can be used for generation.

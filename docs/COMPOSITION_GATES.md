# Composition acceptance gates

Typed grammar validity is necessary but insufficient. `assess_composition` adds four explicit gates.

- **Mathematical validity** checks node types, units, operator metadata, and expression recursion.
- **Economic interpretation** requires a declared claim with the allowed level of interpretation.
- **Statistical realism** compares declared summary statistics against a reference distribution under a tolerance.
- **Identifiability** requires a fixed-background counterfactual toggle to change the generated output.

The expression is accepted only when all four gates pass. The assessment stores failed checks and relative statistic errors, so a negative result remains reproducible.

# Part 4 Financial Composition Grammar

The grammar is a typed expression language over mechanism outputs and state variables. It separates mathematical admissibility from empirical financial validity.

## Types

| Type | Meaning | Typical unit |
|---|---|---|
| `RETURN` | contribution to an observed return | log-return |
| `STATE` | continuous latent or observed state | dimensionless or declared state unit |
| `MASK` | binary intervention or event indicator | dimensionless |
| `FACTOR` | common or external factor signal | factor unit |
| `SCALAR` | coefficient or threshold | dimensionless |

## Operators

| Operator | Typed rule | Interpretation |
|---|---|---|
| `ADD(a,b)` | same type and units | additive composition |
| `SCALE(a,c)` | one signal and one scalar | amplitude or exposure scaling |
| `GATE(a,m)` | signal plus mask/state | activate only in a declared state |
| `LAG(a,k)` | signal plus non-negative integer lag | delayed response |
| `THEN(a,b)` | same type | ordered sequence with explicit delay |
| `TRIGGER(a,s)` | signal plus state/mask | conditional activation above threshold |
| `SWITCH(a,b)` | matching types and a declared selector | regime-dependent branch |
| `FACTOR(f,β)` | factor plus scalar | factor exposure producing a return |
| `OBSERVE(s)` | state or mask | retain an observable diagnostic |

The implementation rejects invalid units before evaluation. `THEN` and `SWITCH` require metadata that declares timing or selector semantics. These choices are visible in the serialized expression and cannot be inferred silently from an array.

## Example

\[
r_t = \text{DRIFT}_t + \text{GATE}(\text{SHOCK}_t,\text{STRESS}_t)
\]

This is a valid return composition when `DRIFT` and `SHOCK` are return signals and `STRESS` is a mask or state. The expression is mathematically valid. It becomes an accepted financial composition only after the validation gates in the research protocol.

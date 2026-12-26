# Part 10 representation versus attribution error

The benchmark distinguishes two sources of disagreement under a common model and attribution game.

Let (A(v_1)) be the estimated attribution when the event representation has recovered boundaries (v_1). Let (\phi^*(v_1)) be the exact oracle for that recovered representation and (\phi^*(v_0)) the exact oracle under the original event boundaries. Then

\[
A(v_1)-\phi^*(v_0) =
\underbrace{A(v_1)-\phi^*(v_1)}_{\text{attribution error}} +
\underbrace{\phi^*(v_1)-\phi^*(v_0)}_{\text{representation error}}.
\]

The implementation stores all three vectors and checks the identity at machine precision. It reports both vector norms and the identity residual. Norms do not add in general because the two vectors can cancel. Any empirical comparison must use the same model, baseline, player partition, and replacement law for both reference values.

This decomposition is a diagnostic. It does not prove that an estimated boundary is the true economic event boundary. That claim still requires the detector and market validation gates.

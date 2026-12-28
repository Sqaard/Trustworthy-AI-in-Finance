"""Check how event alignment changes attribution rankings on synthetic events.

Run python scripts/check_vd_alignment.py from the repository root.
Players are early volatility, early drawdown, late volatility, late drawdown
and a dummy. Missing inputs are zero. Only early volatility and late
drawdown interact. Compare L2 errors against exact Shapley values at both
the observed (shifted) input and the original input.
"""

import itertools

import numpy as np


def f(x, p):
    a, b, c, d, _ = x
    return 0.4 * (a + c) + 0.6 * (b + d) + a**p * d


def analytic(x, p, v_share=0.5):
    a, b, c, d, _ = x
    z = a**p * d
    return np.array(
        [0.4 * a + v_share * z, 0.6 * b, 0.4 * c, 0.6 * d + (1 - v_share) * z, 0.0]
    )


def marginal(x, p, order):
    y = np.zeros(5)
    r = np.zeros(5)
    for i in order:
        before = f(y, p)
        y[i] = x[i]
        r[i] = f(y, p) - before
    return r


def omission(x, p):
    return np.array([f(x, p) - f(x * (1 - z), p) for z in np.eye(5)])


def verify_analytic():
    """Exhaust all 5! orderings and their reversals, both event orders and both powers."""
    for p in (1, 2):
        for x in (np.array([1.8, 0, 0, 1.3, 1]), np.array([0, 1.3, 1.8, 0, 1])):
            ref = analytic(x, p)
            values = []
            for order in itertools.permutations(range(5)):
                one = marginal(x, p, order)
                other = marginal(x, p, order[::-1])
                np.testing.assert_allclose(0.5 * (one + other), ref, atol=1e-12, rtol=0)
                values.append(one)
            np.testing.assert_allclose(np.mean(values, axis=0), ref, atol=1e-12, rtol=0)
            # Straight-line IG with analytic gradients and two Gauss-Legendre nodes.
            nodes, weights = np.polynomial.legendre.leggauss(2)
            ig = np.zeros(5)
            for t, w in zip((nodes + 1) / 2, weights / 2):
                a, _, _, d, _ = x * t
                ig += (
                    w
                    * x
                    * np.array([0.4 + p * a ** (p - 1) * d, 0.6, 0.4, 0.6 + a**p, 0.0])
                )
            np.testing.assert_allclose(
                ig, analytic(x, p, p / (p + 1)), atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                [ref.sum(), ig.sum()], f(x, p), atol=1e-12, rtol=0
            )


def shift_rows():
    """The report's overlap proxy with L_V=L_D=10, V=1.5, D=2 and p=1."""
    x = np.array([1.5, 0.0, 0.0, 2.0, 1.0])
    target = analytic(x, 1)
    rows = []
    for s in range(6):
        y = x.copy()
        y[[0, 3]] *= max(0.0, 1 - s / 10)
        a = analytic(y, 1)
        exact = np.mean(
            [marginal(y, 1, order) for order in itertools.permutations(range(5))],
            axis=0,
        )
        np.testing.assert_allclose(exact, a, atol=1e-12, rtol=0)
        b = omission(y, 1)
        method = b - a
        representation = a - target
        total = b - target
        np.testing.assert_allclose(
            total @ total,
            method @ method
            + representation @ representation
            + 2 * method @ representation,
        )
        rows.append(
            [
                s,
                np.linalg.norm(exact - a),
                np.linalg.norm(method),
                np.linalg.norm(exact - target),
                np.linalg.norm(total),
            ]
        )
    rows = np.array(rows)
    assert rows[3, 1] < rows[3, 2] and rows[3, 3] > rows[3, 4]
    return rows


if __name__ == "__main__":
    verify_analytic()
    print("shift_days,shapley_shifted,omission_shifted,shapley_original,omission_original")
    for shift, *errors in shift_rows():
        print(int(shift), *(f"{error:.6f}" for error in errors), sep=",")

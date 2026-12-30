"""Recompute profile errors from local arrays or summarize the published CSV."""
import argparse
import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "reports/profile_attribution/scores.csv"
FIELDS = "model method profile cases templates error_pct lower95 upper95".split()
MODELS = {"H": "Handcrafted", "M": "Trained"}
METHODS = ("DeepLIFT", "Input × Gradient", "Integrated Gradients", "KernelSHAP",
           "SV Sampling", "LIME Linear", "LIME Lasso")


def compute(folder):
    rng = np.random.default_rng(1580)
    for label, name in MODELS.items():
        with np.load(folder / f"profile_{label}.npz", allow_pickle=False) as data:
            pat, phi, est = data["pat"], data["phi"], data["est"]
            if tuple(data["method"]) != METHODS or pat.shape != (166, 3):
                raise ValueError("Unexpected method order or panel size")
            if phi.shape != (5, 166, 3) or est.shape != (5, 7, 166, 3):
                raise ValueError("Expected five runs with three source slots")
        ordered = np.sort(pat, axis=1)
        if np.any(np.diff(ordered, axis=1) <= 0) or set(pat.flat) != set(range(6)):
            raise ValueError("Each template must have three distinct profiles P0–P5")
        for p in range(6):
            mask = pat == p
            power = phi[:, mask] ** 2
            errors = (est[:, :, mask] - phi[:, None, mask]) ** 2
            groups, index = np.unique(ordered[mask.any(axis=1)], axis=0,
                                      return_inverse=True)
            k = len(groups)
            # All paths of one unordered triple travel together. Pair methods.
            weights = rng.multinomial(k, np.ones(k) / k, 4999)[:, index.ravel()]
            runs = rng.multinomial(5, np.ones(5) / 5, 4999)
            num = np.einsum("bs,bn,smn->bm", runs, weights, errors, optimize=True)
            den = np.einsum("bs,bn,sn->b", runs, weights, power, optimize=True)
            if np.any(den <= 0) or not np.isfinite(num).all() or not np.isfinite(den).all():
                raise ValueError("Undefined relative error")
            ci = np.quantile(100 * np.sqrt(num / den[:, None]), [.025, .975], axis=0)
            scores = 100 * np.sqrt(errors.mean(axis=(0, 2)) / power.mean())
            for i, method in enumerate(METHODS):
                values = (scores[i], *ci[:, i])
                yield [name, method, f"P{p}", int(mask.sum()), k,
                       *(f"{v:.6f}" for v in values)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrays", type=Path, help="Local directory with profile_H/M.npz")
    args = parser.parse_args()
    if args.arrays:
        rows = list(compute(args.arrays))
        with RESULTS.open("w", newline="", encoding="utf-8") as out:
            csv.writer(out, lineterminator="\n").writerows([FIELDS, *rows])
    with RESULTS.open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    scores = {(r["model"], r["method"], r["profile"]): float(r["error_pct"]) for r in rows}
    if len(rows) != 84 or len(scores) != 84:
        raise ValueError("Expected 84 distinct scores")
    for model in MODELS.values():
        print(model, "(relative error, %)")
        print("Method".ljust(22), *(f"P{p}".rjust(8) for p in range(6)))
        for method in METHODS:
            print(method.ljust(22), *(f"{scores[model, method, f'P{p}']:8.2f}"
                                     for p in range(6)))


if __name__ == "__main__":
    main()

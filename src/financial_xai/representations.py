"""Additional mathematical representations for the financial alphabet.

The implementations are intentionally transparent baselines. They expose
finite-sample boundary rules and return numerical descriptors. None of the
descriptors assigns an economic cause by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _vector(values: Any) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < 4 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite one-dimensional vector")
    return x


def modwt_haar(values: Any, *, levels: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return a redundant circular-boundary Haar MODWT-style representation.

    Each detail has the original sample length. The level-j Haar contrast is
    computed at lag ``2**(j-1)`` and the smooth term is the corresponding
    circular two-point average. This is a finite-sample Haar MODWT baseline,
    with no decimation and an explicit circular boundary.
    """

    x = _vector(values)
    if levels < 1 or levels > int(np.floor(np.log2(x.size))):
        raise ValueError("levels must be between 1 and floor(log2(n))")
    details = []
    smooth = x.copy()
    for level in range(levels):
        lag = 2**level
        delayed = np.roll(smooth, lag)
        details.append((smooth - delayed) / np.sqrt(2.0))
        smooth = (smooth + delayed) / np.sqrt(2.0)
    return np.asarray(details), smooth


def scattering_features(values: Any, *, scales: int = 4) -> dict[str, float]:
    """Compute a compact first/second-order Haar scattering descriptor."""

    x = _vector(values)
    details, _ = modwt_haar(x, levels=min(scales, int(np.floor(np.log2(x.size)))))
    features: dict[str, float] = {}
    for index, detail in enumerate(details, start=1):
        modulus = np.abs(detail)
        features[f"S1_scale_{index}_mean"] = float(np.mean(modulus))
        features[f"S1_scale_{index}_std"] = float(np.std(modulus))
        second = np.abs(modwt_haar(modulus, levels=1)[0][0])
        features[f"S2_scale_{index}_mean"] = float(np.mean(second))
    return features


@dataclass(frozen=True)
class DictionaryModel:
    atoms: np.ndarray
    sparsity: int

    def transform(self, windows: Any) -> np.ndarray:
        x = np.asarray(windows, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.atoms.shape[1]:
            raise ValueError("windows have incompatible shape")
        correlations = x @ self.atoms.T
        codes = np.zeros_like(correlations)
        for row in range(correlations.shape[0]):
            keep = np.argsort(np.abs(correlations[row]))[-self.sparsity :]
            codes[row, keep] = correlations[row, keep]
        return codes

    def reconstruct(self, windows: Any) -> np.ndarray:
        return self.transform(windows) @ self.atoms


def learn_dictionary(windows: Any, *, n_atoms: int = 8, sparsity: int = 2, n_iter: int = 8, seed: int = 7) -> DictionaryModel:
    """Learn a small normalized sparse dictionary by alternating updates."""

    x = np.asarray(windows, dtype=float)
    if x.ndim != 2 or x.shape[0] < n_atoms or x.shape[1] < 2:
        raise ValueError("windows must be a two-dimensional matrix with enough rows")
    if not 1 <= sparsity <= n_atoms or n_iter < 1:
        raise ValueError("invalid sparsity or iteration count")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(x.shape[0], size=n_atoms, replace=False)
    atoms = x[chosen].copy()
    atoms -= atoms.mean(axis=1, keepdims=True)
    atoms /= np.maximum(np.linalg.norm(atoms, axis=1, keepdims=True), 1e-12)
    for _ in range(n_iter):
        correlations = x @ atoms.T
        codes = np.zeros_like(correlations)
        for row in range(correlations.shape[0]):
            keep = np.argsort(np.abs(correlations[row]))[-sparsity:]
            codes[row, keep] = correlations[row, keep]
        for atom_index in range(n_atoms):
            assigned = np.flatnonzero(np.abs(codes[:, atom_index]) > 0)
            if assigned.size == 0:
                continue
            residual = x[assigned] - (codes[assigned] @ atoms) + np.outer(codes[assigned, atom_index], atoms[atom_index])
            update = np.sum(codes[assigned, atom_index, None] * residual, axis=0)
            norm = np.linalg.norm(update)
            if norm > 1e-12:
                atoms[atom_index] = update / norm
    return DictionaryModel(atoms, sparsity)


def matrix_profile(values: Any, *, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute a naive z-normalized matrix profile and nearest-neighbour index."""

    x = _vector(values)
    if window < 2 or window > x.size // 2:
        raise ValueError("window must be between 2 and n//2")
    n = x.size - window + 1
    profile = np.full(n, np.inf)
    indices = np.full(n, -1, dtype=int)
    subsequences = []
    for i in range(n):
        chunk = x[i : i + window]
        scale = np.std(chunk)
        subsequences.append((chunk - np.mean(chunk)) / max(scale, 1e-12))
    for i in range(n):
        for j in range(n):
            if abs(i - j) < window:
                continue
            distance = float(np.linalg.norm(subsequences[i] - subsequences[j]) / np.sqrt(window))
            if distance < profile[i]:
                profile[i] = distance
                indices[i] = j
    return profile, indices


@dataclass(frozen=True)
class AR1Estimate:
    intercept: float
    coefficient: float
    innovation_std: float


def estimate_ar1(values: Any) -> AR1Estimate:
    """Estimate an AR(1) model by ordinary least squares."""

    x = _vector(values)
    design = np.column_stack([np.ones(x.size - 1), x[:-1]])
    coefficients, *_ = np.linalg.lstsq(design, x[1:], rcond=None)
    residual = x[1:] - design @ coefficients
    return AR1Estimate(float(coefficients[0]), float(coefficients[1]), float(np.std(residual, ddof=1)))


def estimate_garch_moments(values: Any) -> dict[str, float]:
    """Return moment-based diagnostics for a GARCH(1,1) candidate."""

    x = _vector(values)
    squared = x**2
    acf1 = float(np.corrcoef(squared[:-1], squared[1:])[0, 1]) if np.std(squared) else 0.0
    return {
        "omega_proxy": float(np.var(x) * max(1.0 - acf1, 1e-6)),
        "persistence_proxy": float(np.clip(acf1, 0.0, 0.999)),
        "innovation_variance": float(np.var(x)),
    }

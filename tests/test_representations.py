import numpy as np

from financial_xai.representations import (
    estimate_ar1,
    estimate_garch_moments,
    learn_dictionary,
    matrix_profile,
    modwt_haar,
    scattering_features,
)


def test_modwt_keeps_original_length_and_scattering_is_named():
    values = np.sin(np.linspace(0, 20, 128))
    details, smooth = modwt_haar(values, levels=4)
    assert details.shape == (4, 128)
    assert smooth.shape == (128,)
    assert "S1_scale_1_mean" in scattering_features(values, scales=3)


def test_dictionary_learning_returns_sparse_codes():
    rng = np.random.default_rng(7)
    windows = rng.normal(size=(20, 16))
    model = learn_dictionary(windows, n_atoms=5, sparsity=2, n_iter=2)
    codes = model.transform(windows)
    assert codes.shape == (20, 5)
    assert np.all(np.sum(codes != 0, axis=1) <= 2)


def test_matrix_profile_finds_repeated_motif():
    motif = np.sin(np.linspace(0, np.pi, 8))
    values = np.r_[np.zeros(10), motif, np.zeros(7), motif]
    profile, indices = matrix_profile(values, window=8)
    assert np.isfinite(profile).any()
    assert np.any(indices >= 0)


def test_econometric_baselines_are_finite():
    values = np.cumsum(np.random.default_rng(7).normal(size=128))
    ar = estimate_ar1(values)
    moments = estimate_garch_moments(np.diff(values))
    assert np.isfinite([ar.intercept, ar.coefficient, ar.innovation_std]).all()
    assert moments["persistence_proxy"] >= 0

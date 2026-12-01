import numpy as np
import pytest

from registration_algorithms.gls import (
    build_gls_system, diagnostics, solve_gls_system, solve_regularized_rbf,
    whitened_design,
)


def _data(seed=0, count=7):
    rng = np.random.default_rng(seed)
    centers = np.column_stack([np.arange(count) * 3.0,
                               np.arange(count) * 2.0])
    kernel = np.exp(-0.5 * (
        (centers[:, None, 0] - centers[None, :, 0]) ** 2
        + (centers[:, None, 1] - centers[None, :, 1]) ** 2) / 100.0)
    residual = rng.normal(0.0, 0.1, (count, 2))
    a = rng.uniform(0.5, 2.0, count)
    b = rng.uniform(-0.2, 0.2, count)
    d = rng.uniform(0.5, 2.0, count)
    return kernel, residual, (a, b, d)


def test_normal_equations_match_explicit_blocks():
    kernel, residual, (a, b, d) = _data()
    ridge = 0.1
    system = build_gls_system(kernel, residual, (a, b, d), ridge)
    penalty = ridge * np.eye(kernel.shape[1])
    m_ee = kernel.T @ (a[:, None] * kernel) + penalty
    m_en = kernel.T @ (b[:, None] * kernel)
    m_nn = kernel.T @ (d[:, None] * kernel) + penalty
    expected = np.block([[m_ee, m_en], [m_en, m_nn]])
    np.testing.assert_allclose(system.normal, expected, rtol=0, atol=0)
    expected_rhs = np.concatenate([
        kernel.T @ (a * residual[:, 0] + b * residual[:, 1]),
        kernel.T @ (b * residual[:, 0] + d * residual[:, 1])])
    np.testing.assert_allclose(system.rhs, expected_rhs, rtol=0, atol=0)


def test_solution_matches_augmented_least_squares():
    kernel, residual, precision = _data()
    ridge = 0.1
    out = {}
    coefficients, system, info = solve_regularized_rbf(
        kernel, residual, precision, ridge, diagnostics_out=out)
    assert info["solve_status"] == "ok"
    design, target = whitened_design(system)
    augmented = np.vstack([design, np.sqrt(ridge) * np.eye(design.shape[1])])
    reference = np.linalg.lstsq(
        augmented, np.concatenate([target, np.zeros(design.shape[1])]),
        rcond=None)[0]
    expected = np.column_stack([reference[:len(kernel)],
                                reference[len(kernel):]])
    np.testing.assert_allclose(coefficients, expected, rtol=1e-10, atol=1e-12)
    assert out["normal_matrix_dimension"] == 2 * len(kernel)
    assert out["observations"] == len(kernel)
    assert out["solve_fallback"] is False
    assert out["precision"]["positive_definite"] is True


def test_whitened_design_rebuilds_the_same_normal_equations():
    kernel, residual, precision = _data()
    ridge = 0.1
    system = build_gls_system(kernel, residual, precision, ridge)
    design, target = whitened_design(system)
    rebuilt = design.T @ design + ridge * np.eye(design.shape[1])
    np.testing.assert_allclose(rebuilt, system.normal, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(design.T @ target, system.rhs,
                               rtol=1e-12, atol=1e-12)


def test_extended_effective_dof_uses_singular_spectrum():
    kernel, residual, precision = _data()
    ridge = 0.1
    out = {}
    solve_regularized_rbf(kernel, residual, precision, ridge,
                          diagnostics_out=out, extended=True)
    system = build_gls_system(kernel, residual, precision, ridge)
    design, _ = whitened_design(system)
    singular = np.linalg.svd(design, compute_uv=False)
    expected = float(np.sum(singular ** 2 / (singular ** 2 + ridge)))
    assert out["extended"] is True
    assert out["rbf_effective_dof"] == pytest.approx(expected)
    assert out["rbf_effective_dof_fraction"] == pytest.approx(
        expected / (2 * len(kernel)))
    assert out["normal_eigenvalue_min"] <= out["normal_eigenvalue_max"]
    assert out["whitened_design_numerical_rank"] >= 1
    assert out["noise_gain"]["conditional_rbf_noise_gain_p50"] > 0.0


def test_singular_system_reports_fallback(monkeypatch):
    kernel, residual, precision = _data()
    original = np.linalg.solve

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(np.linalg, "solve", fail)
    out = {}
    coefficients, system, info = solve_regularized_rbf(
        kernel, residual, precision, 0.1, diagnostics_out=out)
    assert info["solve_fallback"] is True
    assert info["solve_status"] == "singular_fallback"
    assert out["solve_fallback"] is True
    assert coefficients.shape == (len(kernel), 2)
    # Restore for other tests in the same process; monkeypatch normally does
    # this automatically, but np.linalg is a module-level function.
    np.linalg.solve = original


def test_non_positive_precision_is_reported():
    kernel, residual, (a, b, d) = _data()
    broken = (a, b, d)
    broken[0][0] = -1.0
    system = build_gls_system(kernel, residual, broken, 0.1)
    report = diagnostics(system, np.zeros((len(kernel), 2)))
    assert report["precision"]["positive_definite"] is False

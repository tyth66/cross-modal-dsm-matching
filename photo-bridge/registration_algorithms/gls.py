"""Reusable GLS-RBF normal equations, solver and numerical diagnostics.

The production field solves one weighted generalized least-squares system
per station.  This module keeps the matrix construction, the 2x2 direction
precision and the linear solve in one place so the fitted coefficients and
the numerical audit evaluate exactly the same operator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


def _as_precision(precision):
    if len(precision) != 3:
        raise ValueError("precision must be a 3-tuple (a, b, d)")
    a, b, d = (np.asarray(value, float) for value in precision)
    if a.shape != b.shape or a.shape != d.shape:
        raise ValueError("precision arrays must share one shape")
    if a.ndim != 1:
        raise ValueError("precision arrays must be one-dimensional")
    return a, b, d


@dataclass(frozen=True)
class GLSSystem:
    """Normal equations for the two-axis regularized RBF system.

    ``kernel`` is N x N, ``residual`` is N x 2 and ``precision`` holds the
    already weighted (a, b, d) entries of each 2x2 inverse covariance.
    """

    kernel: np.ndarray
    residual: np.ndarray
    precision: tuple[np.ndarray, np.ndarray, np.ndarray]
    ridge: float
    normal: np.ndarray
    rhs: np.ndarray

    @property
    def n_observations(self) -> int:
        return int(self.kernel.shape[0])

    @property
    def n_centers(self) -> int:
        return int(self.kernel.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.normal.shape[0])

    def precision_trace(self) -> float:
        a, b, d = self.precision
        return float(np.sum(a + d))

    def precision_checks(self) -> dict:
        """Finite/symmetric/positive-definite checks of each 2x2 precision.

        Symmetry holds by construction (off-diagonal b is stored once); the
        check is still reported so an accidental reshaped input is visible.
        A 2x2 matrix [[a, b], [b, d]] is positive definite iff a > 0 and
        a*d - b*b > 0.
        """
        a, b, d = self.precision
        determinant = a * d - b * b
        finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b))
                      and np.all(np.isfinite(d)))
        symmetric = bool(np.all(np.isfinite(b)))
        positive = bool(finite and np.all(a > 0.0)
                        and np.all(determinant > 0.0))
        return {
            "finite": finite,
            "symmetric": symmetric,
            "positive_definite": positive,
            "determinant_min": None if not finite else float(np.min(determinant)),
            "determinant_median": None if not finite else float(np.median(determinant)),
        }


def build_gls_system(kernel, residual, precision, ridge: float) -> GLSSystem:
    """Build the production two-axis GLS normal equations.

    The residual is ``r_i = d_i - (B(p_i - p_c) + t_0)`` and ``precision``
    is the per-observation 2x2 direction precision already multiplied by the
    observation fit weight.  The returned operator is exactly the one the
    production fit solves; no approximation or extra weighting is applied.
    """
    kernel = np.asarray(kernel, float)
    residual = np.asarray(residual, float)
    a, b, d = _as_precision(precision)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("kernel must be square")
    count = int(kernel.shape[0])
    if residual.shape != (count, 2):
        raise ValueError("residual must be N x 2")
    if a.shape[0] != count:
        raise ValueError("precision must have one entry per residual row")
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError("ridge must be a finite non-negative number")
    penalty = float(ridge) * np.eye(count)
    m_ee = kernel.T @ (a[:, None] * kernel) + penalty
    m_en = kernel.T @ (b[:, None] * kernel)
    m_nn = kernel.T @ (d[:, None] * kernel) + penalty
    rhs_e = kernel.T @ (a * residual[:, 0] + b * residual[:, 1])
    rhs_n = kernel.T @ (b * residual[:, 0] + d * residual[:, 1])
    normal = np.block([[m_ee, m_en], [m_en, m_nn]])
    rhs = np.concatenate([rhs_e, rhs_n])
    return GLSSystem(kernel=kernel, residual=residual,
                     precision=(a, b, d), ridge=float(ridge),
                     normal=normal, rhs=rhs)


def solve_gls_system(system: GLSSystem):
    """Solve the normal equations and return coefficients plus solve state.

    ``np.linalg.solve`` is the production path.  A singular system is a real
    failure: it falls back to the deterministic minimum-norm least-squares
    solution and marks the state, rather than hiding the condition.
    """
    fallback = False
    method = "solve"
    try:
        solution = np.linalg.solve(system.normal, system.rhs)
        status = "ok"
    except np.linalg.LinAlgError as exc:
        solution = np.linalg.lstsq(system.normal, system.rhs, rcond=None)[0]
        fallback = True
        method = "lstsq"
        status = "singular_fallback"
        last_error = str(exc)
    else:
        last_error = None
    count = system.n_centers
    coefficients = np.column_stack([solution[:count], solution[count:]])
    info = {
        "solve_status": status,
        "solve_method": method,
        "solve_fallback": bool(fallback),
        "solve_error": last_error,
    }
    return coefficients, info


def _backward_error(system: GLSSystem, coefficients: np.ndarray) -> tuple[float, float]:
    solution = np.concatenate([coefficients[:, 0], coefficients[:, 1]])
    error = np.linalg.norm(system.normal @ solution - system.rhs, ord=np.inf)
    scale = (np.linalg.norm(system.normal, ord=np.inf)
             * np.linalg.norm(solution, ord=np.inf)
             + np.linalg.norm(system.rhs, ord=np.inf))
    return float(error), float(error / scale) if scale > 0 else 0.0


def whitened_design(system: GLSSystem):
    """Return the 2N x 2N whitened design and target for the GLS system.

    Cholesky factorization of each observation precision gives two rows;
    the normal equations of this design plus the ridge penalty are exactly
    ``system.normal`` and ``system.rhs``.
    """
    kernel = system.kernel
    residual = system.residual
    a, b, d = system.precision
    count = system.n_observations
    dimension = 2 * count
    design = np.zeros((dimension, dimension))
    target = np.zeros(dimension)
    for index in range(count):
        precision = np.array([[a[index], b[index]], [b[index], d[index]]],
                             float)
        lower = np.linalg.cholesky(precision).T
        design[2 * index, :count] = lower[0, 0] * kernel[index]
        design[2 * index, count:] = lower[0, 1] * kernel[index]
        design[2 * index + 1, :count] = lower[1, 0] * kernel[index]
        design[2 * index + 1, count:] = lower[1, 1] * kernel[index]
        target[2 * index] = (lower[0, 0] * residual[index, 0]
                             + lower[0, 1] * residual[index, 1])
        target[2 * index + 1] = (lower[1, 0] * residual[index, 0]
                                 + lower[1, 1] * residual[index, 1])
    return design, target


def _noise_gain(system: GLSSystem, design: np.ndarray) -> dict:
    """Conditional RBF noise gain at the observation centres.

    For unit white noise in the whitened observations, the ridge coefficient
    covariance is V diag(s^2 / (s^2 + ridge)^2) V^T.  Applying the kernel to
    the centres gives the per-centre amplification; this is a conditional
    RBF response with the fitted weights and similarity held fixed, not a
    total model uncertainty.
    """
    _, singular, vt = np.linalg.svd(design, full_matrices=False)
    keep = singular > 0.0
    singular = singular[keep]
    vt = vt[keep]
    scale = singular ** 2 / (singular ** 2 + system.ridge) ** 2
    coefficient_covariance = (vt.T * scale) @ vt
    count = system.n_centers
    kernel = system.kernel
    east = kernel @ coefficient_covariance[:count, :count] @ kernel.T
    north = kernel @ coefficient_covariance[count:, count:] @ kernel.T
    gain = np.sqrt(np.maximum(np.diag(east) + np.diag(north), 0.0))
    return {
        "conditional_rbf_noise_gain_p50": float(np.median(gain)),
        "conditional_rbf_noise_gain_p95": float(np.percentile(gain, 95)),
        "conditional_rbf_noise_gain_max": float(np.max(gain)),
        "conditional_rbf_noise_gain_scope": (
            "unit whitened observation noise to RBF response at fitted "
            "centres, fixed weights and similarity"),
    }


def diagnostics(system: GLSSystem, coefficients: np.ndarray, *,
                extended: bool = False, info: dict | None = None) -> dict:
    """Numerical diagnostics for one solved GLS system.

    Base diagnostics are cheap and always available.  ``extended`` adds the
    normal spectrum, whitened-design singular values, effective degrees of
    freedom and conditional noise gain.  Nothing here changes the solve.
    """
    coefficients = np.asarray(coefficients, float)
    error, backward = _backward_error(system, coefficients)
    a, b, d = system.precision
    result = {
        "observations": int(system.n_observations),
        "rbf_centers": int(system.n_centers),
        "normal_matrix_dimension": int(system.dimension),
        "ridge": float(system.ridge),
        "precision_trace": float(np.sum(a + d)),
        "normal_residual_norm": error,
        "normal_backward_error": backward,
        "precision": system.precision_checks(),
    }
    if info:
        result.update(info)
    else:
        result.update({"solve_status": "unknown", "solve_method": "unknown",
                       "solve_fallback": False, "solve_error": None})
    # Compatibility aliases used by the existing production summary.
    result["gls_precision_trace"] = result["precision_trace"]
    if not extended:
        result["extended"] = False
        return result
    normal = system.normal
    eigenvalues = np.linalg.eigvalsh(normal)
    design, _ = whitened_design(system)
    singular = np.linalg.svd(design, compute_uv=False)
    dof = float(np.sum(singular ** 2 / (singular ** 2 + system.ridge)))
    denominator = int(singular.size)
    tolerance = (float(singular[0]) * max(design.shape)
                 * np.finfo(float).eps) if singular.size else 0.0
    rank = int(np.count_nonzero(singular > tolerance))
    retained_condition = (float(singular[0] / singular[rank - 1])
                          if rank else None)
    result.update({
        "extended": True,
        "normal_condition_number": float(np.linalg.cond(normal)),
        "normal_eigenvalue_min": float(eigenvalues[0]),
        "normal_eigenvalue_max": float(eigenvalues[-1]),
        "normal_eigenvalues": [float(value) for value in eigenvalues],
        "whitened_design_singular_values": [float(value) for value in singular],
        "whitened_design_condition_number": (float(singular[0] / singular[-1])
                                             if singular[-1] > 0 else None),
        "rbf_effective_dof": dof,
        "rbf_effective_dof_denominator": denominator,
        "rbf_effective_dof_fraction": dof / denominator if denominator else 0.0,
        "rbf_effective_dof_definition": (
            "sum(sigma^2 / (sigma^2 + ridge)) over the whitened design; "
            "conditional on fixed observation weights and fitted similarity"),
        "noise_gain": _noise_gain(system, design),
        "whitened_design_numerical_rank": rank,
        "whitened_design_rank_tolerance": tolerance,
        "whitened_design_condition_number_retained": retained_condition,
    })
    return result


def solve_regularized_rbf(kernel, residual, precision, ridge: float, *,
                          diagnostics_out: dict | None = None,
                          extended: bool = False):
    """Build, solve and optionally diagnose one regularized RBF system."""
    system = build_gls_system(kernel, residual, precision, ridge)
    coefficients, info = solve_gls_system(system)
    if diagnostics_out is not None:
        diagnostics_out.update(diagnostics(system, coefficients,
                                           extended=extended, info=info))
    return coefficients, system, info

import numpy as np
import pytest

from registration_algorithms.dsm_registration import observation_covariance
from registration_algorithms.application.planimetric import a2x_observations
from registration_algorithms.masked_ecc import SIGMA0_M


def candidate(sx, sy, cc, covariance=None):
    return {"sx": sx, "sy": sy, "cc": cc,
            "covariance_px": (np.eye(2) if covariance is None
                               else np.asarray(covariance, float)).tolist()}


def test_local_risk_uses_the_selected_peak_covariance():
    candidates = [candidate(0.0, 0.0, 0.9, np.diag([2.0, 0.5])),
                  candidate(10.0, 0.0, 0.8)]
    covariance = observation_covariance(candidates, 0.1, "local")
    expected = np.diag([0.02, 0.005]) + SIGMA0_M ** 2 * np.eye(2)
    assert np.allclose(covariance, expected)


def test_mixture_risk_adds_the_candidate_scatter():
    candidates = [candidate(0.0, 0.0, 0.9), candidate(10.0, 0.0, 0.8)]
    covariance = observation_covariance(candidates, 0.1, "mixture")
    # pi = softmax(0, -5); scatter_xx = 0.665 px^2 -> 0.00665 m^2.
    assert covariance[0, 0] == pytest.approx(0.00915, abs=5e-4)
    assert covariance[1, 1] == pytest.approx(SIGMA0_M ** 2)
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_unknown_risk_model_is_rejected():
    with pytest.raises(ValueError, match="risk model"):
        observation_covariance([candidate(0.0, 0.0, 0.9)], 0.1, "blend")


def test_a2x_uses_final_peak_and_east_north_covariance():
    peaks = [
        dict(dx_m=0.0, dy_m=0.0, rho=0.9, covariance_px=np.eye(2).tolist()),
        dict(dx_m=0.2, dy_m=-0.2, rho=0.9, covariance_px=np.eye(2).tolist()),
    ]
    row = dict(dx_m=0.0, dy_m=-0.2, sigma_en=0.0, risk_candidates=peaks)
    updated, = a2x_observations([row], 0.1)
    # Scatter about the final displacement is diagonal. Covariance about the
    # first peak would instead have a nonzero E/ N cross term.
    assert updated["sigma_en"] == pytest.approx(0.0)
    assert updated["sigma_e"] ** 2 == pytest.approx(0.03 + SIGMA0_M ** 2)
    assert updated["sigma_n"] ** 2 == pytest.approx(0.03 + SIGMA0_M ** 2)
    assert (updated["dx_m"], updated["dy_m"]) == (0.0, -0.2)
    assert row["sigma_en"] == 0.0 and "sigma_e" not in row

    # Every A2-X risk term lives in the search frame and shares one
    # pixel-to-EN transform: scatter [[2, 2], [2, 2]] px^2 becomes
    # B M B^T = [[0.02, -0.02], [-0.02, 0.02]] m^2, i.e. the same sign as the
    # local Hessian term.  Pinning it keeps the two frames from mixing again.
    covariance = observation_covariance(
        [candidate(0, 0, 0.9), candidate(2, 2, 0.9)], 0.1, "selected")
    assert covariance[0, 1] == pytest.approx(-0.02)
    assert covariance[0, 0] == pytest.approx(0.01 + 0.02 + SIGMA0_M ** 2)


def test_selected_risk_maps_every_term_through_one_transform():
    local_a = np.array([[1.5, 0.4], [0.4, 0.7]])
    local_b = np.array([[0.6, -0.2], [-0.2, 1.1]])
    candidates = [candidate(1.0, -2.0, 0.8, local_a),
                  candidate(4.0, 1.0, 0.7, local_b)]
    shifts = np.array([[1.0, -2.0], [4.0, 1.0]])
    weights = np.exp(50.0 * (np.array([0.8, 0.7]) - 0.8))
    weights /= weights.sum()
    local = weights[0] * local_a + weights[1] * local_b
    delta = shifts - shifts[0]
    covariance_px = local + (delta.T * weights) @ delta
    transform = np.diag([0.1, -0.1])
    expected = transform @ covariance_px @ transform.T + SIGMA0_M ** 2 * np.eye(2)
    np.testing.assert_allclose(
        observation_covariance(candidates, 0.1, "selected"), expected, atol=1e-15)


def test_a2x_keeps_structure_confirmed_local_covariance():
    row = dict(dx_m=0.0, dy_m=-0.2, sigma_e=0.11, sigma_n=0.12,
               sigma_en=0.003, structure_status="qualified",
               risk_candidates=[dict(dx_m=0.0, dy_m=0.0, rho=0.9,
                                     covariance_px=np.eye(2).tolist())])
    updated, = a2x_observations([row], 0.1)
    assert updated["sigma_e"] == 0.11
    assert updated["sigma_n"] == 0.12
    assert updated["sigma_en"] == 0.003
    assert row["sigma_e"] == 0.11

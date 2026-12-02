import numpy as np
import pytest

from registration_algorithms.dsm_registration import observation_covariance
from registration_algorithms.masked_ecc import SIGMA0_M


def candidate(sx, sy, cc, covariance=None):
    return {"sx": sx, "sy": sy, "cc": cc,
            "covariance_px": (np.eye(2) if covariance is None
                               else np.asarray(covariance, float)).tolist()}


def test_mixture_risk_adds_the_candidate_scatter():
    candidates = [candidate(0.0, 0.0, 0.9), candidate(10.0, 0.0, 0.8)]
    covariance = observation_covariance(candidates, 0.1)
    # pi = softmax(0, -5); scatter_xx = 0.665 px^2 -> 0.00665 m^2.
    assert covariance[0, 0] == pytest.approx(0.00915, abs=5e-4)
    assert covariance[1, 1] == pytest.approx(SIGMA0_M ** 2)
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_single_candidate_reduces_to_the_floor():
    covariance = observation_covariance([candidate(0.0, 0.0, 0.9)], 0.1)
    assert np.allclose(covariance, SIGMA0_M ** 2 * np.eye(2))


def test_mixture_maps_the_search_frame_through_one_transform():
    candidates = [candidate(0, 0, 0.9), candidate(2, 2, 0.9)]
    covariance = observation_covariance(candidates, 0.1)
    # Equal weights: scatter [[2, 2], [2, 2]] px^2 -> [[0.02, -0.02], [-0.02, 0.02]] m^2.
    assert covariance[0, 1] == pytest.approx(-0.01)
    assert covariance[0, 0] == pytest.approx(0.01 + SIGMA0_M ** 2)

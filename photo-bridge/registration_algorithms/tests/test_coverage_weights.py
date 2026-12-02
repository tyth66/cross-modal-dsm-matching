"""Exact coverage-weight scale: area semantics and frame invariance."""
import numpy as np
import pytest

from registration_algorithms.residual_model import _coverage_weight_scale

TILE = 10.0


def coverage(centers):
    return _coverage_weight_scale(np.asarray(centers, float), TILE)


def test_single_tile_is_one():
    assert coverage([[0.0, 0.0]])[0] == pytest.approx(1.0)


def test_coincident_tiles_add_up():
    assert coverage([[0.0, 0.0]] * 5)[0] == pytest.approx(5.0)


def test_disjoint_tiles_contribute_nothing():
    values = coverage([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0]])
    assert np.allclose(values, 1.0)


def test_edge_touching_tiles_have_zero_area():
    assert coverage([[0.0, 0.0], [TILE, 0.0]])[0] == pytest.approx(1.0)


def test_half_overlap_is_one_and_a_half():
    assert coverage([[0.0, 0.0], [TILE / 2.0, 0.0]])[0] == pytest.approx(1.5)


def test_half_overlap_nine_grid_centre_is_four():
    grid = [[TILE / 2.0 * i, TILE / 2.0 * j] for i in range(3) for j in range(3)]
    assert coverage(grid)[4] == pytest.approx(4.0)


def test_pairwise_overlap_is_symmetric():
    centers = np.array([[0.0, 0.0], [3.0, 1.0], [7.0, 4.0], [12.0, 9.0]])
    i, j = 1, 2
    contribution_ij = coverage(np.vstack([centers[[j]], centers[[i]]]))[-1] - 1.0
    contribution_ji = coverage(np.vstack([centers[[i]], centers[[j]]]))[-1] - 1.0
    assert contribution_ij == pytest.approx(contribution_ji)
    assert contribution_ij > 0.0


def test_translation_and_large_offsets_are_invariant():
    centers = np.array([[2.0, 1.0], [7.0, 1.0], [3.0, 4.0], [9.0, 8.0], [12.0, 2.0]])
    reference = coverage(centers)
    assert np.allclose(reference, coverage(centers + np.array([1.0e6, -2.0e6])))
    assert np.allclose(reference, coverage(centers + np.array([123.4, -56.7])))


def test_rotation_and_flip_are_invariant():
    centers = np.array([[2.0, 1.0], [7.0, 1.0], [3.0, 4.0], [9.0, 8.0], [12.0, 2.0]])
    reference = coverage(centers)
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(reference, coverage(centers @ rotation.T))
    assert np.allclose(reference, coverage(centers * np.array([1.0, -1.0])))


def test_coverage_varies_continuously():
    base = np.array([[0.0, 0.0], [6.0, 0.0]])
    before = coverage(base)[0]
    moved = coverage(np.array([[0.0, 0.0], [6.0 + 1e-6, 0.0]]))[0]
    assert abs(moved - before) < 1e-6


def test_single_axis_overlap_matches_closed_form():
    offset = 3.25
    values = coverage([[0.0, 0.0], [offset, 0.0]])
    assert values[0] == pytest.approx(2.0 - offset / TILE)

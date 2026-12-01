import numpy as np
import pytest
from types import SimpleNamespace

from registration_algorithms.application.quality import (
    _component_coverage, _jacobian_summary, block_holdout_quality,
    field_quality, matching_quality, observation_quality, solver_quality,
)
from registration_algorithms.residual_model import fit_regularized_field


def _record(east, north, dx=0.1, dy=0.0, candidates=None, **extra):
    row = {"east": east, "north": north, "dx_m": dx, "dy_m": dy,
           "cc": 0.9, "candidates": candidates or [],
           "candidate_count": len(candidates) if candidates else 1,
           "ambiguous": False, "alias_conflict": False,
           "search_boundary": False, "period_m": None,
           "sigma_e": 0.05, "sigma_n": 0.05, "sigma_en": 0.0,
           "structure_status": None}
    row.update(extra)
    return row


def test_single_candidate_is_not_reported_as_multi_peak():
    row = _record(0.0, 0.0, candidates=[{"cc": 0.9, "sx": 0.0, "sy": 0.0}])
    result = SimpleNamespace(records=[row], accepted=[row])
    report = matching_quality(result)
    assert report["single_candidate"] == 1
    assert report["multi_candidate"] == 0
    assert report["competing_candidate"] == 0
    assert report["periodic_ambiguity"] == 0
    assert report["tiles"][0]["selected_source"] == "dsm_peak"


def test_competing_peak_and_search_boundary_are_separate_flags():
    candidates = [{"cc": 0.9, "sx": 0.0, "sy": 0.0},
                  {"cc": 0.89, "sx": 10.0, "sy": 0.0}]
    row = _record(0.0, 0.0, candidates=candidates,
                  search_boundary=True, search_distance_m=2.0)
    result = SimpleNamespace(records=[row], accepted=[row])
    report = matching_quality(result)
    tile = report["tiles"][0]
    assert report["multi_candidate"] == 1
    assert report["competing_candidate"] == 1
    assert report["search_boundary_limited"] == 1
    assert tile["selected_source"] == "search_boundary_peak"
    assert tile["competing"] is True
    assert tile["search_boundary"] is True


def test_structure_replacement_is_distinguished_from_confirmation():
    replaced = _record(0.0, 0.0, structure_status="qualified",
                       structure_original_dx_m=0.0, structure_original_dy_m=0.0)
    confirmed = _record(10.0, 0.0, structure_status="qualified")
    result = SimpleNamespace(records=[replaced, confirmed],
                             accepted=[replaced, confirmed])
    report = matching_quality(result)
    assert report["structure_replaced"] == 1
    assert report["structure_confirmed_original"] == 1


def test_jacobian_summary_reports_non_positive_and_anomalous_scale():
    summary = _jacobian_summary(np.array([1.0, -0.01, 1.2]),
                                ["a", "b", "c"])
    assert summary["non_positive"] == 1
    assert summary["non_positive_panels"] == ["b"]
    assert summary["anomalous_scale"] >= 1


def test_component_coverage_keeps_point_and_component_states():
    rows = []
    for panel_id, valid in (("p0", 1), ("p1", 0)):
        rows.append({"panel_id": panel_id, "point": "center", "valid": valid,
                     "source_valid": 1, "field_supported": valid,
                     "target_valid": 1, "conservative_valid": valid,
                     "component_source_valid": 1,
                     "component_field_supported": valid,
                     "component_target_valid": 1,
                     "component_conservative_valid": valid,
                     "low_confidence": 0})
        for index in range(4):
            rows.append({"panel_id": panel_id, "point": "corner_%d" % index,
                         "valid": valid, "source_valid": 1,
                         "field_supported": valid, "target_valid": 1,
                         "conservative_valid": valid,
                         "component_source_valid": 1,
                         "component_field_supported": valid,
                         "component_target_valid": 1,
                         "component_conservative_valid": valid,
                         "low_confidence": 0})
    report = _component_coverage(rows)
    assert report["points"] == 10
    assert report["mapped_points"] == 5
    assert report["components"]["centers"] == 2
    assert report["components"]["delivered_components"] == 1
    assert report["components"]["component_conservative"] == 1


def test_solver_quality_marks_unavailable_extended_fields():
    report = solver_quality({}, extended=True)
    assert report["extended_requested_but_unavailable"] is True
    assert "definition" in report


def test_field_quality_detects_fold_from_jacobian():
    field = SimpleNamespace(
        matrix=np.eye(2), displacement_gradient=np.zeros((2, 2)), tile_m=10.0,
        jacobian=lambda east, north: {
            "det": np.array([1.0, -0.01]),
            "sigma_min": np.array([1.0, 1.0]),
            "sigma_max": np.array([1.0, 1.0])})
    rows = [{"panel_id": "p0", "point": "center", "valid": 1,
             "east_visible": 0.0, "north_visible": 0.0, "support_class": "interior"},
            {"panel_id": "p1", "point": "center", "valid": 1,
             "east_visible": 10.0, "north_visible": 0.0, "support_class": "edge"}]
    report = field_quality(field, rows, extended=False)
    assert report["core"]["non_positive"] == 1
    assert report["core"]["non_positive_panels"] == ["p1"]
    assert report["support_class_points"]["edge"] == 1


def test_block_holdout_refits_and_reports_folds():
    rows = []
    for index in range(12):
        east = float((index % 4) * 10.0)
        north = float((index // 4) * 10.0)
        rows.append({"east": east, "north": north,
                     "dx_m": 0.1 + 0.001 * east, "dy_m": -0.05,
                     "cc": 0.9, "quality_weight": 1.0,
                     "sigma_e": 0.05, "sigma_n": 0.05, "sigma_en": 0.0})
    field = fit_regularized_field(rows, tile_m=10.0, max_distance_m=30.0,
                                  kernel_length_m=20.0)
    result = SimpleNamespace(accepted=rows, field=field,
                             tiling=SimpleNamespace(tile_m=10.0))
    report = block_holdout_quality(result)
    assert report["available"] is True
    assert report["samples"] == len(rows)
    assert len(report["folds"]) == 4
    assert report["rmse_m"] >= 0.0


def test_isolated_holdout_drops_overlapping_training_tiles():
    rows = []
    for row in range(8):
        for col in range(8):
            rows.append({"east": 10.0 * col, "north": 10.0 * row,
                         "dx_m": 0.05, "dy_m": -0.02, "cc": 0.9,
                         "quality_weight": 1.0, "sigma_e": 0.05,
                         "sigma_n": 0.05, "sigma_en": 0.0})
    field = fit_regularized_field(rows, tile_m=10.0, max_distance_m=30.0,
                                  kernel_length_m=25.0)
    result = SimpleNamespace(accepted=rows, field=field,
                             tiling=SimpleNamespace(tile_m=15.0))
    report = block_holdout_quality(result)
    assert report["footprint_m"] == 15.0
    assert report["leakage"]["with_overlapping_training"] > 0
    assert report["isolated_available"] is True
    for fold in report["folds"]:
        assert fold["leaked_held"] > 0
        assert fold["isolated"]["training"] < fold["training"]
        assert fold["isolated"]["dropped"] == (fold["training"]
                                               - fold["isolated"]["training"])


def test_holdout_reports_sparse_phases_and_three_model_ablation():
    rows = []
    for row in range(6):
        for col in range(6):
            rows.append({"east": 10.0 * col, "north": 10.0 * row,
                         "dx_m": 0.05 + 0.01 * row, "dy_m": -0.02, "cc": 0.9,
                         "quality_weight": 1.0, "sigma_e": 0.05,
                         "sigma_n": 0.05, "sigma_en": 0.0})
    field = fit_regularized_field(rows, tile_m=10.0, max_distance_m=30.0,
                                  kernel_length_m=25.0)
    result = SimpleNamespace(accepted=rows, field=field,
                             tiling=SimpleNamespace(tile_m=10.0, step_m=10.0))
    report = block_holdout_quality(result)
    assert report["sparse"]["available"] is True
    assert report["sparse_rmse_m"] > 0.0
    phases = {tuple(fold["phase"]) for fold in report["sparse"]["folds"]}
    assert phases, "sparse parity split must produce at least one phase"
    assert set(report["ablation"]["quadrant"]) == {"M0", "M1", "M2"}
    assert set(report["sparse_ablation"]) == {"M0", "M1", "M2"}
    for fold in report["folds"] + report["sparse"]["folds"]:
        assert 0.0 <= fold["support_rate"] <= 1.0
        assert 0.0 <= fold["coverage"] <= 1.0
        assert fold["M0_rmse_m"] >= 0.0
        # Without thermal bounds M2 falls back to M1.
        assert fold["M2_rmse_m"] == pytest.approx(fold["rmse_m"])

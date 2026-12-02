
from types import SimpleNamespace

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from registration_algorithms.application import (
    FieldSupportPlan, FinalPipelineInputs, PlanimetricInputs, TilingPlan,
)
from registration_algorithms.application import final_pipeline as module


def _planimetric_inputs(thermal_dsm):
    return PlanimetricInputs(visible_dsm=Path("visible_dsm.tif"),
                             thermal_dsm=thermal_dsm,
                             visible_world={"panels": []})


def _pipeline_module():
    path = Path(__file__).resolve().parents[2] / "tools" / "run_3d_residual_mapping_pipeline.py"
    spec = importlib.util.spec_from_file_location("pipeline_config_test", path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def _planimetric_result():
    """Minimal PlanimetricResult-like object for provenance injection."""
    accepted = ({"east": 0.0, "north": 0.0, "dx_m": 0.0, "dy_m": 0.0,
                 "cc": 0.9, "ambiguous": False, "alias_conflict": False,
                 "search_boundary": False, "period_m": None,
                 "sigma_e": 0.05, "sigma_n": 0.05, "sigma_en": 0.0},
                {"east": 20.0, "north": 20.0, "dx_m": 0.0, "dy_m": 0.0,
                 "cc": 0.9, "ambiguous": False, "alias_conflict": False,
                 "search_boundary": False, "period_m": None,
                 "sigma_e": 0.05, "sigma_n": 0.05, "sigma_en": 0.0})
    return SimpleNamespace(
        field=SimpleNamespace(
            kernel_length_m=80.0, ridge=0.1, tile_m=40.0,
            matrix=np.eye(2), displacement_gradient=np.zeros((2, 2)),
            centers=np.array([[0.0, 0.0], [20.0, 20.0]]),
            east=np.array([0.0, 20.0]), north=np.array([0.0, 20.0]),
            tiles=[], hull=None,
            evaluate=lambda east, north: (np.zeros(len(east)),) * 4,
            support_metrics=lambda east, north: {
                "effective_count": np.ones(len(east)),
                "lambda_min": np.ones(len(east)),
                "lambda_max": np.ones(len(east)),
                "nearest_m": np.zeros(len(east))},
            support_confidence=lambda east, north: np.zeros(len(east)),
            tree=SimpleNamespace(query=lambda points, k=1: (
                np.zeros((len(points), k)), np.zeros((len(points), k), int))),
            jacobian=lambda east, north: {"det": np.ones(len(east)),
                                           "sigma_min": np.ones(len(east)),
                                           "sigma_max": np.ones(len(east))}),
        tiling=TilingPlan(
            tile_m=40.0, step_m=20.0, tile_px=400, step_px=200,
            overlap_width_m=202.0, overlap_height_m=299.1,
            requested_tile_m=40.0, requested_step_m=20.0),
        field_support=FieldSupportPlan(
            max_distance_m=30.0, short_overlap_m=202.0,
            requested_max_distance_m=30.0),
        attempts=({"attempt": 1, "tile_m": 40.0, "step_m": 20.0},
                  {"attempt": 2, "tile_m": 20.0, "step_m": 10.0}),
        structure=None,
        records=accepted, accepted=accepted,
        numeric_qa={},
        timings={},
    )


def test_pipeline_config_validates_parameters(tmp_path):
    pipeline = _pipeline_module()
    values = dict(
        result_dir=tmp_path, mapping_root=tmp_path,
        visible_dsm=tmp_path / "v.tif", thermal_dsm=tmp_path / "t.tif",
        visible_ortho=tmp_path / "vo.tif", thermal_ortho=tmp_path / "to.tif",
        out_dir=tmp_path / "out",
    )
    config = pipeline.PipelineConfig(**values)
    assert not hasattr(config, "array_plane_shrinkage")
    assert not hasattr(config, "planimetric_highpass_sigma_m")
    with pytest.raises(ValueError):
        pipeline.PipelineConfig(**values, grid_step=0)
    with pytest.raises(ValueError):
        pipeline.PipelineConfig(**values, planimetric_workers=0)
    # F10: the planimetric scale contract is validated at config construction.
    for name, invalid in (("planimetric_resolution_m", 0.0),
                          ("planimetric_tile_m", -1.0),
                          ("planimetric_step_m", 0.0),
                          ("planimetric_field_max_distance_m", float("nan"))):
        with pytest.raises(ValueError, match=name):
            pipeline.PipelineConfig(**values, **{name: invalid})


def test_pipeline_cli_requires_result_dir(tmp_path):
    # F6: the stale raw_registration default was removed; the caller must name
    # the result directory instead of silently resolving a missing path.
    pipeline = _pipeline_module()
    assert not hasattr(pipeline, "DEFAULT_RESULT")
    with pytest.raises(SystemExit):
        pipeline.main(["--visible-dsm", str(tmp_path / "v.tif")])


def test_final_pipeline_runs_two_stages_in_memory(monkeypatch, tmp_path):
    estimation = _planimetric_result()
    captured = {}
    computation = SimpleNamespace(summary={"method": "test"}, panel_rows=())

    def fake_estimate(inputs):
        captured["planimetric"] = inputs
        return estimation

    def fake_mapping(inputs):
        captured["mapping"] = inputs
        return computation

    monkeypatch.setattr(module, "estimate_planimetric", fake_estimate)
    monkeypatch.setattr(module, "compute_mapping", fake_mapping)

    output = tmp_path / "final.json"
    result = module.run_final_pipeline(FinalPipelineInputs(
        world={"panels": [{"panel_id": "p0"}]},
        planimetric=_planimetric_inputs(tmp_path / "thermal_dsm.tif"),
        visible_ortho=tmp_path / "visible_ortho.tif",
        thermal_ortho=tmp_path / "thermal_ortho.tif",
        output_json=output,
    ))

    assert output.exists()
    assert result.final_json == output
    assert [stage["stage"] for stage in result.stages] == [
        "planimetric_residual", "visible_to_thermal_mapping",
    ]
    assert all(stage.get("in_memory") for stage in result.stages)
    # Mapping reuses the planimetric DSM path for coverage.
    assert captured["mapping"].field is estimation.field
    assert captured["mapping"].thermal_dsm == tmp_path / "thermal_dsm.tif"
    assert captured["mapping"].grid_mode == "summary"
    assert not hasattr(captured["mapping"], "canonical")
    assert not hasattr(module.FinalPipelineInputs(
        world={}, planimetric=object(), visible_ortho=tmp_path / "v.tif",
        thermal_ortho=tmp_path / "t.tif", output_json=output), "visible_dsm")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == "visible_to_thermal_mapping_result/v3"
    assert "3D residual" not in payload["method"]
    assert payload["summary"]["planimetric"]["tiling"]["tile_m"] == pytest.approx(40.0)


def test_final_pipeline_payload_carries_planimetric_provenance(monkeypatch,
                                                              tmp_path):
    """F14: the delivered payload records how the planimetric field was fit."""
    estimation = _planimetric_result()
    computation = SimpleNamespace(summary={"method": "test"}, panel_rows=())
    monkeypatch.setattr(module, "estimate_planimetric",
                        lambda inputs: estimation)
    monkeypatch.setattr(module, "compute_mapping", lambda inputs: computation)
    output = tmp_path / "final.json"
    result = module.run_final_pipeline(FinalPipelineInputs(
        world={"panels": []}, planimetric=_planimetric_inputs(tmp_path / "dsm.tif"),
        visible_ortho=tmp_path / "v.tif", thermal_ortho=tmp_path / "t.tif",
        output_json=output))

    payload = json.loads(output.read_text(encoding="utf-8"))
    provenance = payload["summary"]["planimetric"]
    tiling = provenance["tiling"]
    assert tiling["tile_m"] == pytest.approx(40.0)
    assert tiling["step_m"] == pytest.approx(20.0)
    assert (tiling["tile_px"], tiling["step_px"]) == (400, 200)
    assert tiling["overlap_width_m"] == pytest.approx(202.0)
    assert tiling["overlap_height_m"] == pytest.approx(299.1)
    assert tiling["requested_tile_m"] == pytest.approx(40.0)
    assert tiling["requested_step_m"] == pytest.approx(20.0)
    support = provenance["field_support"]
    assert support["max_distance_m"] == pytest.approx(30.0)
    assert support["short_overlap_m"] == pytest.approx(202.0)
    assert support["requested_max_distance_m"] == pytest.approx(30.0)
    assert [attempt["tile_m"] for attempt in provenance["attempts"]] == [40.0, 20.0]
    assert provenance["kernel_length_m"] == pytest.approx(80.0)
    assert provenance["ridge"] == pytest.approx(0.1)
    assert result.summary["planimetric"] == provenance


def test_production_coverage_uses_thermal_dsm_on_its_native_grid(monkeypatch, tmp_path):
    visible_ortho = tmp_path / "visible.tif"
    thermal_ortho = tmp_path / "thermal.tif"
    thermal_dsm = tmp_path / "dsm.tif"
    profile = {"driver": "GTiff", "count": 1, "crs": "EPSG:32649"}
    for ortho in (visible_ortho, thermal_ortho):
        with rasterio.open(ortho, "w", **profile, width=20, height=12,
                           dtype="uint8", transform=from_origin(0, 12, 1, 1)) as ds:
            ds.write(np.zeros((12, 20), np.uint8), 1)

    elevations = np.full((6, 8), -99, np.float32)
    elevations[1, 1] = -2.0  # The only valid original point on the first panel.
    elevations[0, 0] = np.nan
    elevations[0, 2] = np.inf
    elevations[2, 0] = 8.0  # Explicitly invalidated by the dataset mask below.
    elevations[1, 5] = 12.0  # Reached only after shifting the second panel.
    mask = np.full(elevations.shape, 255, np.uint8)
    mask[2, 0] = 0
    with rasterio.open(thermal_dsm, "w", **profile, width=8, height=6,
                       dtype="float32", transform=from_origin(0, 12, 2, 2), nodata=-99) as ds:
        ds.write(elevations, 1)
        ds.write_mask(mask)

    world = {"panels": [{
        "panel_id": panel_id,
        "center_xyz": [x, 9.0, 0],
        "corners_xyz": [[x + dx, y, 0] for dx, y in (
            (-1.5, 10.5), (1.5, 10.5), (1.5, 7.5), (-1.5, 7.5))],
    } for panel_id, x in (("partial", 3.0), ("shifted", 9.0), ("outside", 18.0))]}
    estimation = _planimetric_result()
    estimation.field.max_distance_m = 30.0
    estimation.field.evaluate = lambda east, north: (
        np.full(len(east), 2.0), np.zeros(len(east)), np.ones(len(east)), np.zeros(len(east)))
    monkeypatch.setattr(module, "estimate_planimetric", lambda inputs: estimation)
    output = tmp_path / "final.json"
    result = module.run_final_pipeline(FinalPipelineInputs(
        world=world, planimetric=_planimetric_inputs(thermal_dsm),
        visible_ortho=visible_ortho, thermal_ortho=thermal_ortho, output_json=output,
        grid_step=2))

    payload = json.loads(output.read_text())
    assert [panel["panel_id"] for panel in payload["panels"]] == ["partial"]
    partial = payload["panels"][0]
    assert (partial["center"]["thermal_u"], partial["center"]["thermal_v"]) == (5.0, 3.0)
    assert partial["center"]["naive_valid"] == 1
    assert partial["center"]["corrected_valid"] == 0
    assert all(corner["naive_valid"] == 0 for corner in partial["corners"])
    assert result.summary["panel_points_corrected_valid"] == 1
    assert payload["summary"]["panel_ids_excluded_original_nodata"] == 2
    assert "valid thermal DSM elevation" in payload["summary"]["mapping_policy"]
    # Diagnostics are a separate entry point: the delivery run writes none and
    # the payload carries no diagnostic field.
    assert "quality_diagnostics" not in payload["summary"]
    assert "quality_report" not in payload["summary"]
    assert not (output.parent / "quality_report.json").exists()

    report_path = tmp_path / "quality.json"
    module.run_quality_report(module.QualityReportInputs(
        world=world, planimetric=_planimetric_inputs(thermal_dsm),
        visible_ortho=visible_ortho, thermal_ortho=thermal_ortho,
        output_json=report_path, level="basic", grid_step=2))
    quality = json.loads(report_path.read_text())
    assert quality["observations"]["fit_residual_m"]["median"] == pytest.approx(2.0)
    assert quality["mapping"]["centers_sampled"] == 3
    assert quality["mapping"]["thermal_dsm_corrected_centers_valid"] == 1
    assert quality["mapping"]["thermal_ortho"]["centers_valid"] == 2
    assert quality["mapping"]["jacobian"]["final_non_positive"] == 0

"""Structure gate: a candidate is accepted only with independent evidence."""
from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from registration_algorithms import ortho_structure
from registration_algorithms.application.planimetric import (
    _candidate_covariance, _inside_domain)


def _scores(scores, overlap, mass=100.0, diversity=0.2):
    def fake(desc, offsets):
        return {"structure_edges": (np.asarray(scores, float),
                                     np.asarray(overlap, float), mass, diversity)}
    return fake


def test_adjudicate_accepts_only_a_qualified_candidate(monkeypatch):
    candidates = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    monkeypatch.setattr(ortho_structure, "image_scores",
                        _scores([0.55, 0.40, 0.30], [0.9, 0.9, 0.9]))
    verdict = ortho_structure.adjudicate(None, candidates)
    assert verdict["status"] == ortho_structure.QUALIFIED
    assert (verdict["east"], verdict["north"]) == (0.0, 0.0)
    assert verdict["margin"] == pytest.approx(0.15)
    assert verdict["index"] == 0


def test_adjudicate_keeps_competing_or_weak_context_unqualified(monkeypatch):
    candidates = [[0.0, 0.0], [1.0, 0.0]]
    monkeypatch.setattr(ortho_structure, "image_scores",
                        _scores([0.55, 0.54], [0.9, 0.9]))
    assert ortho_structure.adjudicate(None, candidates)["status"] == \
        "competing_structure"
    monkeypatch.setattr(ortho_structure, "image_scores",
                        _scores([0.55, 0.30], [0.9, 0.9], mass=10.0))
    assert ortho_structure.adjudicate(None, candidates)["status"] == \
        "weak_context"
    assert ortho_structure.adjudicate(None, [])["status"] == "no_candidate"


def _write_ortho(path, crs):
    profile = dict(driver="GTiff", width=4, height=4, count=4, dtype="uint8",
                   crs=crs, transform=from_origin(0.0, 4.0, 1.0, 1.0))
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(np.zeros((4, 4, 4), np.uint8).transpose(2, 0, 1))


def test_reranker_rejects_mismatched_or_geographic_crs(tmp_path):
    world = {"panels": []}
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    _write_ortho(left, CRS.from_epsg(32650))
    _write_ortho(right, CRS.from_epsg(32651))
    with pytest.raises(ValueError, match="CRS differ"):
        ortho_structure.OrthoStructureReranker(left, right, world)
    geographic = tmp_path / "geographic.tif"
    _write_ortho(geographic, CRS.from_epsg(4326))
    with pytest.raises(ValueError, match="projected metre CRS"):
        ortho_structure.OrthoStructureReranker(geographic, geographic, world)


def test_domain_recheck_and_candidate_covariance():
    domain = {"center_dx_m": 0.0, "center_dy_m": 0.0,
              "covariance_m2": [[1.0, 0.0], [0.0, 1.0]], "radius": 2.0}
    assert _inside_domain(domain, 1.0, 0.0)
    assert not _inside_domain(domain, 3.0, 0.0)
    covariance = _candidate_covariance(
        {"covariance_px": [[1.0, 0.0], [0.0, 1.0]]}, 0.1)
    assert covariance[0, 0] == pytest.approx(0.01 + 0.0025)

def test_rescore_structure_parallel_loop_matches_serial(monkeypatch):
    """One reranker per thread, identical records and counts as the serial loop."""
    from pathlib import Path

    from registration_algorithms.application import planimetric

    class FakeReranker:
        def __init__(self, *args):
            pass

        def close(self):
            pass

        def rescore(self, east, north, candidates):
            index = 1 if east < 100.0 else 0
            return {
                "status": (ortho_structure.QUALIFIED if east < 100.0
                           else "weak_context"),
                "index": index,
                "east": candidates[index]["dx_m"],
                "north": candidates[index]["dy_m"],
                "scores": [0.5, 0.4], "score": 0.5, "margin": 0.1,
                "mass": 100.0, "diversity": 0.2,
            }

    monkeypatch.setattr(planimetric, "OrthoStructureReranker", FakeReranker)

    def records():
        return [{"east": float(index * 10), "north": 0.0,
                 "dx_m": 0.0, "dy_m": 0.0,
                 "structure_candidates": [
                     {"dx_m": 0.0, "dy_m": 0.0,
                      "covariance_px": [[1.0, 0.0], [0.0, 1.0]]},
                     {"dx_m": 0.2, "dy_m": -0.2,
                      "covariance_px": [[1.0, 0.0], [0.0, 1.0]]}]}
                for index in range(24)]

    def inputs(workers):
        return planimetric.PlanimetricInputs(
            visible_dsm=Path("visible.tif"), thermal_dsm=Path("thermal.tif"),
            visible_world={"panels": []}, visible_ortho=Path("visible_ortho.tif"),
            thermal_ortho=Path("thermal_ortho.tif"), ecc_workers=workers)

    serial, parallel = records(), records()
    serial_counts = planimetric.rescore_structure(serial, inputs(1), {})
    parallel_counts = planimetric.rescore_structure(parallel, inputs(4), {})
    assert parallel_counts == serial_counts
    names = ("dx_m", "dy_m", "sigma_e", "sigma_n", "sigma_en",
             "structure_status", "structure_score", "structure_margin")
    for left, right in zip(serial, parallel):
        for name in names:
            assert left.get(name) == right.get(name)

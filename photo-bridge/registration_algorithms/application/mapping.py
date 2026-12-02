
"""Mapping use case: planimetric field -> thermal panel/grid positions.

This module computes results only; CSV/PNG/JSON serialization stays in tools.
The mapping is positions-only: no vertical surface model participates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import rasterio
from rasterio.windows import Window

from ..dsm_sampling import dsm_pixels
from ..forward_mapping import grid_mapping, panel_points
from ..io_utils import stats
from ..residual_model import PlanimetricField, SUPPORT_CLASS_NAMES


@dataclass(frozen=True)
class MappingInputs:
    visible_world: Mapping[str, Any]
    field: PlanimetricField
    visible_ortho: Path
    thermal_ortho: Path
    residual_model_path: Path
    grid_step: int = 16
    field_max_distance_m: float | None = None
    field_chunk_workers: int = 2
    grid_mode: str = "full"
    thermal_dsm: Path | None = None


@dataclass(frozen=True)
class MappingComputation:
    panel_rows: tuple[dict, ...]
    grid: Mapping[str, np.ndarray]
    summary: dict
    thermal_resolution: float
    thermal_bounds: tuple[float, float, float, float] = ()


_COMPACT_GRID_KEYS = frozenset((
    "grid_height", "grid_width", "grid_points",
    "east", "north", "visible_u", "visible_v",
    "delta_e", "delta_n", "thermal_u", "thermal_v",
    "valid", "field_valid", "panel_mask",
))


def _compact_grid(grid: Mapping[str, np.ndarray]) -> dict:
    return {key: grid[key] for key in _COMPACT_GRID_KEYS if key in grid}


def compute_mapping(inputs: MappingInputs) -> MappingComputation:
    field = inputs.field
    with (rasterio.open(inputs.visible_ortho) as visible_ortho,
          rasterio.open(inputs.thermal_ortho) as thermal_ortho):
        coverage_transform = None
        mapping_policy = MAPPING_POLICY
        if inputs.thermal_dsm is None:
            thermal_coverage = thermal_ortho.read(4)
        else:
            with rasterio.open(inputs.thermal_dsm) as thermal_dsm:
                if thermal_dsm.crs is None or thermal_dsm.crs != thermal_ortho.crs:
                    raise ValueError("thermal DSM and thermal orthophoto must share a CRS")
                window = Window(0, 0, thermal_dsm.width, thermal_dsm.height)
                thermal_coverage = dsm_pixels(thermal_dsm, window)[1]
                coverage_transform = thermal_dsm.transform
            mapping_policy = DSM_MAPPING_POLICY
        thermal_transform = thermal_ortho.transform
        thermal_bounds = (
            thermal_transform.c,
            thermal_transform.c + thermal_transform.a * thermal_ortho.width,
            thermal_transform.f + thermal_transform.e * thermal_ortho.height,
            thermal_transform.f,
        )
        panel_args = (visible_ortho.transform,
            thermal_transform, thermal_ortho.width, thermal_ortho.height,
            thermal_coverage, inputs.field_max_distance_m)
        panel_options = dict(boundary=thermal_bounds,
                             field_chunk_workers=inputs.field_chunk_workers,
                             coverage_transform=coverage_transform)
        panel_rows = panel_points(inputs.visible_world, field, *panel_args, **panel_options)
        grid = grid_mapping(
            inputs.visible_world, field, visible_ortho.transform,
            visible_ortho.width, visible_ortho.height,
            thermal_transform, thermal_ortho.width, thermal_ortho.height,
            thermal_coverage, inputs.grid_step,
            inputs.field_max_distance_m, boundary=thermal_bounds,
            field_chunk_workers=inputs.field_chunk_workers,
            grid_mode=inputs.grid_mode, coverage_transform=coverage_transform)
        thermal_resolution = abs(thermal_ortho.transform.a)
    row_count = len(panel_rows)
    panel_order = [panel["panel_id"] for panel in inputs.visible_world["panels"]]
    panel_index = {panel_id: index for index, panel_id in enumerate(panel_order)}

    def column(key, dtype):
        return np.fromiter((row[key] for row in panel_rows), dtype=dtype,
                           count=row_count)

    codes = np.fromiter((panel_index[row["panel_id"]] for row in panel_rows),
                        dtype=np.int64, count=row_count)
    valid = column("valid", bool)
    naive_valid = column("naive_valid", bool)
    corrected_valid = column("corrected_valid", bool)
    field_valid = column("field_valid", bool)
    conservative_valid = np.fromiter(
        (row.get("conservative_valid", 0) for row in panel_rows),
        dtype=bool, count=row_count)
    component_conservative = np.fromiter(
        (row.get("component_conservative_valid", 0) for row in panel_rows),
        dtype=bool, count=row_count)
    edge_distance = column("edge_distance_m", float)
    edge_tail = column("edge_tail_applied", bool)
    panel_count = len(panel_order)
    counts = np.bincount(codes, minlength=panel_count)
    valid_counts = np.bincount(codes, weights=valid, minlength=panel_count)
    conservative_counts = np.bincount(
        codes, weights=component_conservative, minlength=panel_count)
    naive_counts = np.bincount(codes, weights=naive_valid, minlength=panel_count)
    fully_valid_panel_ids = np.flatnonzero(
        (counts == 5) & (valid_counts == 5))
    conservative_panel_ids = np.flatnonzero(
        (counts == 5) & (conservative_counts > 0))
    all_original_nodata_panel_ids = np.flatnonzero(
        (counts == 5) & (naive_counts == 0))
    edge_mask = edge_distance < 40.0
    panel_support_class = {}
    candidate_unambiguous_ids = set()
    center_sigma = []
    for row in panel_rows:
        if not row["valid"]:
            continue
        panel_id = row["panel_id"]
        if panel_id not in panel_support_class:
            panel_support_class[panel_id] = row["component_support_class"]
        if row["component_candidate_unambiguous"]:
            candidate_unambiguous_ids.add(panel_id)
        if row["point"] == "center":
            center_sigma.append(row["component_position_sigma_m"])
    support_counts = {
        name: sum(1 for value in panel_support_class.values() if value == name)
        for name in SUPPORT_CLASS_NAMES}
    valid_grid = grid["valid"]
    panel_mask = grid["panel_mask"]
    grid_size = int(grid.get("grid_points", len(grid.get("east", []))))
    summary = {
        "method": "visible ortho -> planimetric field -> thermal ortho",
        "visible_ortho": str(inputs.visible_ortho),
        "thermal_ortho": str(inputs.thermal_ortho),
        "residual_model": str(inputs.residual_model_path),
        "grid_step_px": int(grid.get("step_px", inputs.grid_step)),
        "grid_points": int(grid_size),
        "panel_points": len(panel_rows),
        "panels_total": len(inputs.visible_world["panels"]),
        "panel_points_valid": int(valid.sum()),
        "panel_points_conservative_valid": int(conservative_valid.sum()),
        "panel_points_corrected_valid": int(corrected_valid.sum()),
        "panel_points_unsupported": int((~field_valid).sum()),
        "panel_points_target_nodata": int((~corrected_valid).sum()),
        "panel_ids_valid": len(fully_valid_panel_ids),
        "panel_ids_conservative_valid": len(conservative_panel_ids),
        "panel_ids_all_original_nodata": len(all_original_nodata_panel_ids),
        "panel_ids_incomplete": int(np.count_nonzero(counts != 5)),
        "panel_ids_by_support_class": support_counts,
        "panel_ids_candidate_unambiguous": len(candidate_unambiguous_ids),
        "panel_position_sigma_m": stats(np.asarray(center_sigma, float)),
        "edge_band_m": 2.0 * float(getattr(field, "tile_m", 20.0)),
        "edge_tail_points": int(edge_tail[edge_mask].sum()),
        "grid_edge_tail_points": int(np.count_nonzero(grid.get("edge_tail_applied", []))),
        "field_max_distance_m": (field.max_distance_m if inputs.field_max_distance_m is None
                                 else inputs.field_max_distance_m),
        "mapping_policy": mapping_policy,
        "diagnostics_only": ["field_valid", "corrected_valid", "target_nodata"],
        "vertical_model_removed": True,
        "grid_naive_valid_fraction": float(grid["naive_valid"].mean()),
        "grid_corrected_valid_fraction": float(grid["corrected_valid"].mean()),
        "grid_valid_fraction": float(valid_grid.mean()),
        "grid_unsupported_fraction": float((~grid["field_valid"]).mean()),
        "grid_target_nodata_fraction": float(grid["target_nodata"].mean()),
        "grid_valid_points": int(valid_grid.sum()),
        "grid_unsupported_points": int((~grid["field_valid"]).sum()),
        "grid_target_nodata_points": int(grid["target_nodata"].sum()),
        "grid_field_fraction": float(grid["field_valid"].mean()),
        "grid_panel_fraction": float(panel_mask.mean()),
        "panel_field_shift_px": stats(column("field_shift_px", float)[valid]),
        "panel_residual_applied_count": int(column("residual_applied", int).sum()),
        "delta_e_m": stats(grid["delta_e"]),
        "delta_n_m": stats(grid["delta_n"]),
        "grid_field_shift_px": stats(
            np.hypot(grid["delta_e"][valid_grid], grid["delta_n"][valid_grid])
            / thermal_resolution),
        "thermal_bounds_m": list(thermal_bounds),
    }
    if inputs.grid_mode == "summary":
        grid = {"grid_height": int(grid.get("grid_height", 0)),
                "grid_width": int(grid.get("grid_width", 0)),
                "grid_points": grid_size, "summary_only": True}
    elif inputs.grid_mode == "compact":
        grid = _compact_grid(grid)
    return MappingComputation(panel_rows=tuple(panel_rows), grid=grid,
                              summary=summary, thermal_resolution=thermal_resolution,
                              thermal_bounds=tuple(thermal_bounds))

MAPPING_POLICY = (
    "only components with thermal alpha > 0 at any of their five original "
    "positions participate in the mapping; components whose five original "
    "positions are all nodata are excluded from the delivered payload")
DSM_MAPPING_POLICY = (
    "only components with valid thermal DSM elevation at any of their five original "
    "positions participate in the mapping; components whose five original "
    "positions are all nodata are excluded from the delivered payload")


def panel_point_groups(panel_rows):
    """Yield ``(panel_id, center, corners)`` per panel.

    Rows are contiguous per panel because ``panel_points`` builds them that
    way; the generator never copies the whole panel set at once.
    """
    current = None
    center = None
    corners = {}
    for row in panel_rows:
        panel_id = row["panel_id"]
        if panel_id != current:
            if current is not None:
                yield current, center, corners
            current = panel_id
            center = None
            corners = {}
        point = {key: value for key, value in row.items()
                 if key not in ("panel_id", "point")}
        if row["point"] == "center":
            center = point
        else:
            corners[row["point"]] = point
    if current is not None:
        yield current, center, corners


def mapping_panels(panel_rows):
    """Yield the delivered panel objects (center-valid panels only)."""
    for panel_id, center, corners in panel_point_groups(panel_rows):
        if center is None or center.get("valid", 0) != 1:
            continue
        names = sorted(corners, key=lambda name: int(name.split("_")[-1]))
        yield {"panel_id": panel_id, "center": center,
               "corners": [corners[name] for name in names]}


def nested_panel_points(panel_rows) -> list[dict]:
    """Group point rows into one center/corners object per panel."""
    return [{"panel_id": panel_id, "center": center,
             "corners": [corners[name] for name in
                         sorted(corners, key=lambda name: int(name.split("_")[-1]))]}
            for panel_id, center, corners in panel_point_groups(panel_rows)]


def mapping_result_header(computation: MappingComputation,
                          schema: str = "visible_to_thermal_mapping_result/v3") -> dict:
    """Payload fields that precede ``panels``.

    Components whose five original thermal positions are all nodata are
    dropped from the delivered payload; the excluded count stays in the
    summary so the exclusion remains auditable downstream.
    """
    total = 0
    included = 0
    current = None
    center_valid = False
    for row in computation.panel_rows:
        panel_id = row["panel_id"]
        if panel_id != current:
            if current is not None:
                total += 1
                included += int(center_valid)
            current = panel_id
            center_valid = False
        if row["point"] == "center":
            center_valid = bool(row.get("valid", 0) == 1)
    if current is not None:
        total += 1
        included += int(center_valid)
    summary = dict(computation.summary)
    summary["panel_ids_excluded_original_nodata"] = total - included
    summary.setdefault("mapping_policy", MAPPING_POLICY)
    return {
        "schema": schema,
        "method": computation.summary["method"],
        "summary": summary,
        "panel_count": included,
    }


def mapping_result_payload(computation: MappingComputation,
                           schema: str = "visible_to_thermal_mapping_result/v3") -> dict:
    header = mapping_result_header(computation, schema)
    return {**header, "panels": list(mapping_panels(computation.panel_rows))}


def write_mapping_result(computation: MappingComputation, output_json: Path,
                         schema: str = "visible_to_thermal_mapping_result/v3") -> Path:
    """Write the payload incrementally so panels never all live in memory twice."""
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_json.with_suffix(output_json.suffix + ".tmp")
    header = mapping_result_header(computation, schema)
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=True)
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(encoded[:-1])
        handle.write(',"panels":[')
        first = True
        for panel in mapping_panels(computation.panel_rows):
            if not first:
                handle.write(",")
            handle.write(json.dumps(panel, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=True))
            first = False
        handle.write("]}")
    temporary.replace(output_json)
    return output_json

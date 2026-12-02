"""Core visible-ortho to thermal-ortho forward position mapping.

A component maps when any of its five original thermal positions has coverage
data. Coverage at corrected positions and planimetric support are diagnostics.
The mapping is positions-only: the vertical (z) surface model was removed
because it never influenced the thermal pixel position.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .boundary_field import evaluate_boundary_field
from .residual_model import (
    PlanimetricField, SUPPORT_CLASS_NAMES, SUPPORT_EDGE_TILES, support_class,
)

SUPPORT_CLASS_BY_NAME = {name: code
                         for code, name in enumerate(SUPPORT_CLASS_NAMES)}
# Share of local observation weight that must come from tiles without a
# competing candidate mode or a search-boundary peak before the delivery
# marker calls the support uncontested.
UNAMBIGUOUS_FRACTION_MIN = 0.5

def _evaluate_with_support(field, east, north, workers: int = 1):
    if hasattr(field, "evaluate_with_support"):
        return field.evaluate_with_support(east, north, workers=workers)
    delta_e, delta_n, weight, nearest = field.evaluate(east, north)
    support = (field.support_confidence(east, north)
               if hasattr(field, "support_confidence")
               else np.ones(len(east), float))
    return delta_e, delta_n, weight, nearest, support


def _field_diagnostics(field, east, north, workers: int = 1):
    """One displacement pass plus the support evidence for every point."""
    if hasattr(field, "diagnostics"):
        return field.diagnostics(east, north, workers=workers)
    delta_e, delta_n, weight, nearest = field.evaluate(east, north)
    support = (field.support_confidence(east, north)
               if hasattr(field, "support_confidence")
               else np.ones(len(east), float))
    size = len(east)
    margin = np.zeros(size, float)
    return {
        "delta_e": delta_e, "delta_n": delta_n, "weight": weight,
        "nearest": nearest, "support_confidence": support,
        "hull_margin_m": margin,
        "effective_count": np.ones(size, float),
        "unambiguous_fraction": np.ones(size, float),
        "position_sigma_m": np.zeros(size, float),
        "support_class": support_class(margin, nearest,
                                        float(getattr(field, "tile_m", 1.0)),
                                        field.max_distance_m),
    }


def _hull_margin(field, east, north):
    if hasattr(field, "support_geometry"):
        return field.support_geometry(east, north)[0]
    return np.zeros(len(east), float)


def _pixels(inverse, east, north):
    east = np.asarray(east, float)
    north = np.asarray(north, float)
    with np.errstate(invalid="ignore", over="ignore"):
        col, row = inverse @ (east, north)
    return col, row


def _coverage_sampler(values, thermal_transform, width, height, coverage_transform):
    if coverage_transform is not None:
        height, width = values.shape
        inverse = ~coverage_transform
    else:
        inverse = ~thermal_transform

    def sample(east, north):
        u, v = _pixels(inverse, east, north)
        inside = (np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < width)
                  & (v >= 0) & (v < height))
        result = np.zeros(len(u), dtype=values.dtype)
        rows = np.minimum(v[inside].astype(int), values.shape[0] - 1)
        cols = np.minimum(u[inside].astype(int), values.shape[1] - 1)
        result[inside] = values[rows, cols]
        return result

    return sample


def _component_conservative(panel_rows):
    """A panel is delivery-conservative only with a common valid core."""
    center = next((row for row in panel_rows if row["point"] == "center"), None)
    corners = [row for row in panel_rows if row["point"] != "center"]
    if center is None or len(corners) != 4:
        return False
    return bool(center["conservative_valid"]
                and sum(row["conservative_valid"] for row in corners) >= 2)


def panel_points(visible_world: dict, field: PlanimetricField,
                 visible_transform, thermal_transform,
                 thermal_width: int, thermal_height: int,
                 thermal_coverage: np.ndarray,
                 field_max_distance: float | None = None,
                 boundary=None, field_chunk_workers: int = 1, *,
                 coverage_transform=None) -> list[dict]:
    visible_inverse = ~visible_transform
    thermal_inverse = ~thermal_transform
    entries = []
    groups = []
    for panel in visible_world["panels"]:
        panel_id = panel["panel_id"]
        start = len(entries)
        for point_name, point in _panel_points(panel):
            entries.append({
                "panel_id": panel_id, "point_name": point_name,
                "east": float(point[0]), "north": float(point[1]),
            })
        groups.append((panel_id, start, len(entries)))
    if not entries:
        return []
    east = np.asarray([entry["east"] for entry in entries], float)
    north = np.asarray([entry["north"] for entry in entries], float)
    diagnostics = _field_diagnostics(field, east, north, field_chunk_workers)
    delta_e = diagnostics["delta_e"]
    delta_n = diagnostics["delta_n"]
    weight = diagnostics["weight"]
    nearest = diagnostics["nearest"]
    support_confidence = diagnostics["support_confidence"]
    edge_distance = np.full(len(east), np.inf, float)
    edge_tail_applied = np.zeros(len(east), bool)
    if boundary is not None:
        delta_e, delta_n, edge_distance, edge_tail_applied = (
            evaluate_boundary_field(field, east, north, boundary,
                                    base_e=delta_e, base_n=delta_n))
    _require_finite_shift(delta_e, delta_n)
    field_valid = _field_valid_mask(weight, nearest,
                                    diagnostics["hull_margin_m"], field,
                                    field_max_distance)
    naive_u, naive_v = _pixels(thermal_inverse, east, north)
    visible_u, visible_v = _pixels(visible_inverse, east, north)
    east_t = east + delta_e
    north_t = north + delta_n
    applied_delta_e = delta_e.copy()
    applied_delta_n = delta_n.copy()
    for _, start, end in groups:
        shift_e = float(np.mean(delta_e[start:end]))
        shift_n = float(np.mean(delta_n[start:end]))
        east_t[start:end] = east[start:end] + shift_e
        north_t[start:end] = north[start:end] + shift_n
        applied_delta_e[start:end] = shift_e
        applied_delta_n[start:end] = shift_n
    corrected_u, corrected_v = _pixels(thermal_inverse, east_t, north_t)
    sample = _coverage_sampler(thermal_coverage, thermal_transform, thermal_width,
                               thermal_height, coverage_transform)
    naive_coverage = sample(east, north)
    corrected_coverage = sample(east_t, north_t)
    naive_valid = naive_coverage > 0
    corrected_valid = corrected_coverage > 0
    rows = []
    for panel_id, start, end in groups:
        panel_rows = []
        for i in range(start, end):
            row = {
                "panel_id": panel_id, "point": entries[i]["point_name"],
                "visible_u": float(visible_u[i]), "visible_v": float(visible_v[i]),
                "east_visible": float(east[i]), "north_visible": float(north[i]),
                "delta_e": float(applied_delta_e[i]),
                "delta_n": float(applied_delta_n[i]),
                "east_thermal": float(east_t[i]), "north_thermal": float(north_t[i]),
                "thermal_u": float(corrected_u[i]), "thermal_v": float(corrected_v[i]),
                "field_shift_px": float(np.hypot(corrected_u[i] - naive_u[i],
                                                 corrected_v[i] - naive_v[i])),
                "valid": 0,
                "naive_valid": int(naive_valid[i]),
                "corrected_valid": int(corrected_valid[i]),
                "field_valid": int(bool(field_valid[i])),
                "source_valid": int(naive_valid[i]),
                "field_supported": int(bool(field_valid[i])),
                "target_valid": int(corrected_valid[i]),
                "residual_applied": 1,
                "field_weight": float(weight[i]), "nearest_tile_m": float(nearest[i]),
                "support_confidence": float(support_confidence[i]),
                "support_class": SUPPORT_CLASS_NAMES[
                    int(diagnostics["support_class"][i])],
                "hull_margin_m": float(diagnostics["hull_margin_m"][i]),
                "position_sigma_m": float(diagnostics["position_sigma_m"][i]),
                "unambiguous_fraction": float(
                    diagnostics["unambiguous_fraction"][i]),
                "candidate_unambiguous": int(
                    diagnostics["unambiguous_fraction"][i]
                    >= UNAMBIGUOUS_FRACTION_MIN),
                "edge_distance_m": float(edge_distance[i]),
                "edge_tail_applied": int(bool(edge_tail_applied[i])),
            }
            if coverage_transform is None:
                row["naive_alpha"] = int(naive_coverage[i])
                row["thermal_alpha"] = int(corrected_coverage[i])
            panel_rows.append(row)
        component_mapped = bool(np.any(naive_valid[start:end]))
        center_row = next((row for row in panel_rows if row["point"] == "center"),
                          panel_rows[0])
        corner_supported = sum(row["field_supported"] for row in panel_rows
                               if row["point"] != "center")
        component_field_supported = bool(center_row["field_supported"]
                                         and corner_supported >= 3)
        component_target_valid = bool(sum(row["target_valid"] for row in panel_rows) >= 3)
        for row in panel_rows:
            row["conservative_valid"] = int(
                row["source_valid"] and row["field_supported"]
                and row["target_valid"])
        component_conservative_valid = _component_conservative(panel_rows)
        component_support_code = max(
            SUPPORT_CLASS_BY_NAME[row["support_class"]] for row in panel_rows)
        component_sigma = max(row["position_sigma_m"] for row in panel_rows)
        component_candidate_unambiguous = bool(
            center_row["candidate_unambiguous"]
            and sum(row["candidate_unambiguous"] for row in panel_rows
                    if row["point"] != "center") >= 3)
        for row in panel_rows:
            row["valid"] = int(component_mapped)
            row["component_source_valid"] = int(component_mapped)
            row["component_field_supported"] = int(component_field_supported)
            row["component_target_valid"] = int(component_target_valid)
            row["component_support_class"] = SUPPORT_CLASS_NAMES[
                component_support_code]
            row["component_position_sigma_m"] = float(component_sigma)
            row["component_candidate_unambiguous"] = int(
                component_candidate_unambiguous)
            row["low_confidence"] = int(not (component_field_supported
                                             and component_target_valid))
            row["component_conservative_valid"] = int(component_conservative_valid)
        rows.extend(panel_rows)
    return rows


def _panels_covered(panels, sample):
    coverage_points = [_panel_points(panel) for panel in panels]
    point_counts = {len(points) for points in coverage_points}
    if point_counts - {5}:
        raise ValueError("panel point count is not five: %s" % sorted(point_counts))
    east = np.asarray([point[1][0] for points in coverage_points for point in points], float)
    north = np.asarray([point[1][1] for points in coverage_points for point in points], float)
    return (sample(east, north) > 0).reshape(-1, 5).any(axis=1)


GRID_SUMMARY_MAX_POINTS = 120_000


def _summary_step(width: int, height: int, step: int) -> int:
    """Coarsen the summary grid until it reaches the target point count.

    The summary statistics are station-level fractions and percentiles, not a
    diagnostic image, so they do not need the full grid.  ``step`` stays a
    floor; the effective value is reported back as ``grid_step_px``.
    """
    needed = int(math.ceil(math.sqrt(float(width) * float(height)
                                    / GRID_SUMMARY_MAX_POINTS)))
    return max(int(step), needed)


def _grid_summary(visible_world: dict, field: PlanimetricField,
                  visible_transform, visible_width: int, visible_height: int,
                  sample, step: int,
                  field_max_distance: float | None,
                  boundary, field_chunk_workers: int) -> dict:
    step = _summary_step(visible_width, visible_height, step)
    grid_height = visible_height // step
    grid_width = visible_width // step
    if grid_height == 0 or grid_width == 0:
        raise ValueError("grid step exceeds visible raster dimensions")
    columns = (np.arange(grid_width) + 0.5) * step
    inverse = ~visible_transform
    panel_ids = [panel["panel_id"] for panel in visible_world["panels"]]
    panel_index = {panel_id: index + 1 for index, panel_id in enumerate(panel_ids)}
    mask = np.zeros((grid_height, grid_width), np.uint16)
    for panel in visible_world["panels"]:
        panel_id = panel["panel_id"]
        corners = np.asarray(panel["corners_xyz"], float)[:, :2]
        col, row = inverse @ (corners[:, 0], corners[:, 1])
        polygon = np.column_stack([col / step, row / step]).astype(np.int32)
        cv2.fillPoly(mask, [polygon], panel_index[panel_id])
    covered = _panels_covered(visible_world["panels"], sample)
    chunk_rows = max(1, 100_000 // grid_width)
    fields = {name: [] for name in (
        "delta_e", "delta_n", "valid", "naive_valid", "corrected_valid",
        "target_nodata", "field_valid", "panel_mask", "edge_tail_applied")}
    for start in range(0, grid_height, chunk_rows):
        stop = min(start + chunk_rows, grid_height)
        row_grid, column_grid = np.meshgrid(
            (np.arange(start, stop) + 0.5) * step, columns, indexing="ij")
        east, north = visible_transform @ (column_grid.ravel(), row_grid.ravel())
        delta_e, delta_n, weight, nearest, _ = _evaluate_with_support(
            field, east, north, field_chunk_workers)
        edge_tail_applied = np.zeros(len(east), bool)
        if boundary is not None:
            delta_e, delta_n, _, edge_tail_applied = evaluate_boundary_field(
                field, east, north, boundary, base_e=delta_e, base_n=delta_n)
        east_t = east + delta_e
        north_t = north + delta_n
        naive_valid = sample(east, north) > 0
        corrected_valid = sample(east_t, north_t) > 0
        field_valid = _field_valid_mask(
            weight, nearest, _hull_margin(field, east, north), field,
            field_max_distance)
        if not np.all(np.isfinite(delta_e) & np.isfinite(delta_n)):
            raise ValueError("non-finite planimetric prediction")
        index = mask[start:stop].ravel()
        panel_mask = index > 0
        valid = naive_valid.copy()
        valid[index > 0] = covered[index[index > 0] - 1]
        fields["delta_e"].append(delta_e)
        fields["delta_n"].append(delta_n)
        fields["valid"].append(valid)
        fields["naive_valid"].append(naive_valid)
        fields["corrected_valid"].append(corrected_valid)
        fields["target_nodata"].append(~corrected_valid)
        fields["field_valid"].append(field_valid)
        fields["panel_mask"].append(panel_mask)
        fields["edge_tail_applied"].append(edge_tail_applied)
    result = {name: np.concatenate(values) for name, values in fields.items()}
    result.update({"grid_height": grid_height, "grid_width": grid_width,
                   "grid_points": grid_height * grid_width,
                   "step_px": step})
    return result


def grid_mapping(visible_world: dict, field: PlanimetricField,
                 visible_transform, visible_width: int, visible_height: int,
                 thermal_transform, thermal_width: int, thermal_height: int,
                 thermal_coverage: np.ndarray, step: int,
                 field_max_distance: float | None = None,
                 boundary=None, field_chunk_workers: int = 1,
                 grid_mode: str = "full", *, coverage_transform=None) -> dict:
    if grid_mode not in ("full", "compact", "summary"):
        raise ValueError("unsupported grid mode: %s" % grid_mode)
    sample = _coverage_sampler(thermal_coverage, thermal_transform, thermal_width,
                               thermal_height, coverage_transform)
    if grid_mode == "summary":
        return _grid_summary(visible_world, field, visible_transform,
                             visible_width, visible_height, sample, step,
                             field_max_distance, boundary, field_chunk_workers)
    grid_height = visible_height // step
    grid_width = visible_width // step
    if grid_height == 0 or grid_width == 0:
        raise ValueError("grid step exceeds visible raster dimensions")
    columns = (np.arange(grid_width) + 0.5) * step
    rows = (np.arange(grid_height) + 0.5) * step
    column_grid, row_grid = np.meshgrid(columns, rows)
    inverse = ~visible_transform
    east, north = visible_transform @ (column_grid.ravel(), row_grid.ravel())
    panel_ids = [panel["panel_id"] for panel in visible_world["panels"]]
    panel_index = {panel_id: index + 1 for index, panel_id in enumerate(panel_ids)}
    mask = np.zeros((grid_height, grid_width), np.uint16)
    for panel in visible_world["panels"]:
        panel_id = panel["panel_id"]
        corners = np.asarray(panel["corners_xyz"], float)[:, :2]
        col, row = inverse @ (corners[:, 0], corners[:, 1])
        polygon = np.column_stack([col / step, row / step]).astype(np.int32)
        cv2.fillPoly(mask, [polygon], panel_index[panel_id])
    panel_index_grid = mask.ravel()
    delta_e, delta_n, weight, nearest, support_confidence = (
        _evaluate_with_support(field, east, north, field_chunk_workers))
    edge_distance = np.full(len(east), np.inf, float)
    edge_tail_applied = np.zeros(len(east), bool)
    if boundary is not None:
        delta_e, delta_n, edge_distance, edge_tail_applied = (
            evaluate_boundary_field(field, east, north, boundary,
                                    base_e=delta_e, base_n=delta_n))
    east_t_global = east + delta_e
    north_t_global = north + delta_n
    thermal_inverse = ~thermal_transform
    with np.errstate(invalid="ignore", over="ignore"):
        naive_u, naive_v = thermal_inverse @ (east, north)

    naive_valid = sample(east, north) > 0
    field_valid = _field_valid_mask(
        weight, nearest, _hull_margin(field, east, north), field,
        field_max_distance)
    use_corrected = np.isfinite(delta_e) & np.isfinite(delta_n)
    if not np.all(use_corrected):
        raise ValueError("non-finite planimetric prediction")

    index = panel_index_grid
    panel_mask = index > 0

    with np.errstate(invalid="ignore", over="ignore"):
        corrected_u, corrected_v = thermal_inverse @ (east_t_global, north_t_global)
    corrected_valid = sample(east_t_global, north_t_global) > 0
    target_nodata = ~corrected_valid
    valid = naive_valid.copy()
    covered = _panels_covered(visible_world["panels"], sample)
    valid[index > 0] = covered[index[index > 0] - 1]

    return {
        "grid_height": grid_height, "grid_width": grid_width,
        "grid_points": len(east),
        "visible_u": column_grid.ravel(), "visible_v": row_grid.ravel(),
        "east": east, "north": north,
        "delta_e": delta_e, "delta_n": delta_n,
        "east_t": east_t_global, "north_t": north_t_global,
        "thermal_u": corrected_u, "thermal_v": corrected_v,
        "naive_thermal_u": naive_u, "naive_thermal_v": naive_v,
        "valid": valid, "naive_valid": naive_valid,
        "corrected_valid": corrected_valid,
        "use_corrected": use_corrected, "target_nodata": target_nodata,
        "panel_id": np.asarray([""] + panel_ids, dtype=object)[panel_index_grid],
        "panel_mask": panel_mask,
        "field_weight": weight, "nearest_tile_m": nearest,
        "support_confidence": support_confidence,
        "field_valid": field_valid,
        "edge_distance_m": edge_distance,
        "edge_tail_applied": edge_tail_applied,
    }


def _field_valid_mask(weight, nearest, hull_margin, field,
                      max_distance: float | None):
    """A point is supported only inside the observation hull and in range.

    The previous rule kept any point whose nearest tile was within 2T, which
    accepted one-sided support: holdout boundary points outside the observed
    hull passed on distance alone and two of them were out of tolerance.
    """
    fallback = field.max_distance_m if max_distance is None else max_distance
    tile = float(getattr(field, "tile_m", fallback / 2.0))
    return ((np.asarray(weight, float) > 0.0)
            & (np.asarray(nearest, float) <= float(fallback))
            & (np.asarray(hull_margin, float) <= SUPPORT_EDGE_TILES * tile))


def _require_finite_shift(delta_e, delta_n):
    if not (np.all(np.isfinite(delta_e)) and np.all(np.isfinite(delta_n))):
        raise ValueError("non-finite planimetric prediction")


def _panel_points(panel):
    points = [("center", np.asarray(panel["center_xyz"], float)[:2])]
    points.extend(("corner_%d" % index, np.asarray(corner, float)[:2])
                  for index, corner in enumerate(panel["corners_xyz"]))
    return points

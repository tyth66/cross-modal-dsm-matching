"""Native-ortho structure re-selection of DSM tile candidates.

The DSM correlation peak is periodic on a panel array: a neighbouring row or
column can score as well as the true one.  Native visible and thermal
orthophotos carry component frames, gaps and array boundaries that the DSM
does not, so a candidate can be re-scored on edge orientation agreement.
Only a candidate that wins with a source-edge mass, direction diversity,
overlap and margin margin is accepted; otherwise the DSM peak stands and the
observation is left unconfirmed.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

from .visible_world_model import _is_metre_projected

GRID_M = 0.05
PATCH_RADIUS_M = 8.5
CONTEXT_RADIUS_M = 5.5
MIN_CONTEXT_MASS = 40.0
MIN_DIRECTION_SHARE = 0.075
MIN_EDGE_SCORE = 0.25
MIN_EDGE_MARGIN = 0.025
MIN_OVERLAP = 0.65
PEAK_DISTINCT_M = 0.18

QUALIFIED = "qualified"


def ortho_patch(dataset, point):
    """Resample a small RGBA patch onto the common 0.05 m EN grid."""
    east, north = point
    axis = GRID_M * np.arange(-round(PATCH_RADIUS_M / GRID_M),
                              round(PATCH_RADIUS_M / GRID_M) + 1)
    east_grid, north_grid = np.meshgrid(east + axis, north - axis)
    column, row = (~dataset.transform) @ (east_grid, north_grid)
    left, top = np.floor([column.min() - 2, row.min() - 2]).astype(int)
    right, bottom = np.ceil([column.max() + 2, row.max() + 2]).astype(int)
    left, top = max(left, 0), max(top, 0)
    right, bottom = min(right, dataset.width), min(bottom, dataset.height)
    if left >= right or top >= bottom:
        shape = east_grid.shape
        return np.zeros((*shape, 3), np.uint8), np.zeros(shape, bool)
    rgba = dataset.read((1, 2, 3, 4),
                        window=Window(left, top, right - left, bottom - top))
    rgba = rgba.transpose(1, 2, 0)
    image = cv2.remap(rgba, (column - left - 0.5).astype(np.float32),
                      (row - top - 0.5).astype(np.float32),
                      interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT)
    clean = cv2.erode((image[..., 3] >= 250).astype(np.uint8),
                      np.ones((9, 9), np.uint8)) != 0
    return image[..., :3], clean


def edge_description(image, mask):
    """Double-angle edge orientation and normalized edge strength."""
    blur = cv2.GaussianBlur(image.astype(np.float32) / 255, (0, 0), 1.5)
    dx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    xx, yy, xy = [cv2.GaussianBlur(np.sum(term, axis=2), (0, 0), 1.0)
                  for term in (dx * dx, dy * dy, dx * dy)]
    pair = np.dstack((xx - yy, 2 * xy))
    norm = np.linalg.norm(pair, axis=2)
    strength = np.sqrt(np.maximum(xx + yy, 0))
    peak = float(np.percentile(strength[mask], 90)) if mask.any() else 0.0
    strength = (np.minimum(strength / max(peak, 1e-6), 1)
                * norm / np.maximum(xx + yy, 1e-8))
    strength[~mask] = 0
    unit = pair / np.maximum(norm[..., None], 1e-8)
    return unit, strength.astype(np.float32)


def component_structure(panels, point, shape):
    """Weight source edges by their position relative to panel outlines."""
    delta = panels - point
    local = np.abs(delta[:, 0]).max(axis=1) < PATCH_RADIUS_M + 3
    image = np.zeros(shape, np.uint8)
    origin = (np.asarray(shape[::-1]) - 1) / 2
    for polygon in delta[local, 1:]:
        native = np.rint(origin + polygon * np.array([1, -1]) / GRID_M)
        cv2.fillConvexPoly(image, native.astype(np.int32), 1)
    enclosed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    interior = GRID_M * cv2.distanceTransform(enclosed, cv2.DIST_L2,
                                              cv2.DIST_MASK_PRECISE)
    exterior = GRID_M * cv2.distanceTransform(1 - enclosed, cv2.DIST_L2,
                                              cv2.DIST_MASK_PRECISE)
    return np.where(enclosed, np.where(interior <= 0.23, 1.4, 0),
                    np.where(exterior <= 0.30, 1.4,
                             np.where(exterior <= 1.5, 0.65, 0)))


def descriptors(visible, thermal, panels, point):
    rgb, valid_visible = ortho_patch(visible, point)
    infrared, valid_thermal = ortho_patch(thermal, point)
    orientation_visible, strength_visible = edge_description(rgb, valid_visible)
    orientation_thermal, strength_thermal = edge_description(infrared,
                                                             valid_thermal)
    axes = (np.arange(len(rgb)) - (len(rgb) - 1) / 2) * GRID_M
    radius = np.hypot(*np.meshgrid(axes, axes))
    common = strength_visible * np.maximum(
        1 - radius ** 2 / CONTEXT_RADIUS_M ** 2, 0)
    return (orientation_visible, orientation_thermal, strength_thermal,
            valid_thermal, {
                "dense_edges": common,
                "structure_edges": common * component_structure(
                    panels, point, valid_visible.shape),
            })


def image_scores(desc, candidates):
    (orientation_visible, orientation_thermal, strength_thermal,
     mask_thermal, fields) = desc
    active = np.logical_or.reduce([value > 0.015 for value in fields.values()])
    row, column = np.nonzero(active)
    if not len(row):
        return {method: (np.zeros(len(candidates)), np.zeros(len(candidates)),
                         0.0, 0.0) for method in fields}
    visible = orientation_visible[active]
    thermal = np.dstack((orientation_thermal, strength_thermal,
                         mask_thermal.astype(np.float32)))
    offsets = np.asarray(candidates) / GRID_M
    result = {}
    for method, field in fields.items():
        weight = field[active]
        use = weight > 0
        mass, diversity = orientation_quality(field, orientation_visible)
        if not use.any():
            result[method] = (np.zeros(len(candidates)),
                              np.zeros(len(candidates)), mass, diversity)
            continue
        scores, overlap = [], []
        x = column[use].astype(np.float32)
        y = row[use].astype(np.float32)
        length = len(x)
        pad = (-length) % 256
        for east, north in offsets:
            coords_x = np.pad(x + np.float32(east), (0, pad)).reshape(-1, 256)
            coords_y = np.pad(y - np.float32(north), (0, pad)).reshape(-1, 256)
            data = cv2.remap(thermal, coords_x, coords_y,
                             interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT).reshape(-1, 4)[:length]
            same_normal = np.clip(
                0.5 * (1 + np.einsum("ij,ij->i", visible[use], data[:, :2])),
                0, 1)
            scores.append(float(np.average(same_normal * data[:, 2],
                                           weights=weight[use])))
            overlap.append(float(np.average(data[:, 3], weights=weight[use])))
        result[method] = (np.array(scores), np.array(overlap), mass, diversity)
    return result


def orientation_quality(weights, orientation):
    mass = weights.sum()
    if mass <= 0:
        return 0.0, 0.0
    mean = np.sum(weights[..., None] * orientation, axis=(0, 1)) / mass
    return float(mass), float(0.5 * (1 - min(np.linalg.norm(mean), 1)))


def adjudicate(desc, candidates):
    """Return the structurally best candidate and whether it is qualified."""
    offsets = np.asarray(candidates, float)
    if offsets.size == 0:
        return {"status": "no_candidate"}
    scores, overlap, mass, diversity = image_scores(
        desc, offsets)["structure_edges"]
    best = int(np.argmax(scores))
    distinct = np.linalg.norm(offsets - offsets[best], axis=1) >= PEAK_DISTINCT_M
    margin = (float(scores[best] - scores[distinct].max())
              if distinct.any() else None)
    if mass < MIN_CONTEXT_MASS or diversity < MIN_DIRECTION_SHARE:
        status = "weak_context"
    elif overlap[best] < MIN_OVERLAP or scores[best] < MIN_EDGE_SCORE:
        status = "weak_overlap_or_score"
    elif margin is None or margin < MIN_EDGE_MARGIN:
        status = "competing_structure"
    else:
        status = QUALIFIED
    return {"status": status, "east": float(offsets[best][0]),
            "north": float(offsets[best][1]), "score": float(scores[best]),
            "margin": margin, "mass": float(mass),
            "diversity": float(diversity), "index": best,
            "scores": [float(value) for value in scores]}


class OrthoStructureReranker:
    """Score tile candidates against native ortho structure."""

    def __init__(self, visible_path: Path, thermal_path: Path,
                 world: dict):
        self._visible = rasterio.open(visible_path)
        self._thermal = rasterio.open(thermal_path)
        if self._visible.crs is None or self._thermal.crs is None:
            self._visible.close()
            self._thermal.close()
            raise ValueError("visible and thermal ortho must both declare a CRS")
        if self._visible.crs != self._thermal.crs:
            self._visible.close()
            self._thermal.close()
            raise ValueError("visible and thermal ortho CRS differ: %s != %s"
                             % (self._visible.crs, self._thermal.crs))
        if not _is_metre_projected(self._thermal.crs):
            self._visible.close()
            self._thermal.close()
            raise ValueError("ortho structure requires a projected metre CRS, "
                             "got %s" % self._thermal.crs)
        self.panels = np.asarray([
            np.vstack([np.asarray(panel["center_xyz"], float)[:2],
                       np.asarray(panel["corners_xyz"], float)[:, :2]])
            for panel in world["panels"]], float)

    def close(self) -> None:
        self._visible.close()
        self._thermal.close()

    def rescore(self, east: float, north: float, candidates) -> dict:
        if not candidates:
            return {"status": "no_candidate"}
        offsets = np.asarray([
            [item["dx_m"], item["dy_m"]] if isinstance(item, dict) else item
            for item in candidates], float)
        desc = descriptors(self._visible, self._thermal, self.panels,
                           np.array([east, north]))
        return adjudicate(desc, offsets)

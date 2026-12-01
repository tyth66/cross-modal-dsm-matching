"""Task-level quality records for DSM registration and delivered coordinates.

The quality report is diagnostic only: it never changes component admission,
coverage decisions or mapped coordinates.  Sections are split by the stage
that produced the evidence (matching, observation, solver, field, boundary,
mapping) and by cost level (basic / extended).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from scipy.spatial import cKDTree, ConvexHull, QhullError

from ..boundary_field import _fit_local, _side_distances, evaluate_boundary_field
from ..forward_mapping import _field_valid_mask
from ..io_utils import stats
from ..residual_model import (RegularizedPlanimetricField, fit_regularized_field,
                               SUPPORT_CLASS_NAMES)


def _percentiles(values, points=(50, 90, 95)):
    array = np.asarray([value for value in values if value is not None], float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0}
    return {"n": int(len(array)),
            "p50": float(np.percentile(array, 50)),
            "median": float(np.percentile(array, 50)),
            "p90": float(np.percentile(array, 90)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array))}


def _row_covariance(row):
    variance_e = float(row.get("sigma_e", 0.0)) ** 2
    variance_n = float(row.get("sigma_n", 0.0)) ** 2
    cross = float(row.get("sigma_en", 0.0))
    return np.array([[variance_e, cross], [cross, variance_n]], float)


def _covariance_metrics(covariance):
    covariance = np.asarray(covariance, float)
    eigenvalues = np.linalg.eigvalsh(covariance)
    condition = (float(eigenvalues[-1] / eigenvalues[0])
                 if eigenvalues[0] > 0 else None)
    _, eigenvectors = np.linalg.eigh(covariance)
    principal = eigenvectors[:, -1]
    angle = float(np.degrees(np.arctan2(principal[1], principal[0]))) % 180.0
    return {"lambda_min": float(max(eigenvalues[0], 0.0)),
            "lambda_max": float(max(eigenvalues[-1], 0.0)),
            "condition": condition,
            "isotropic": bool(np.isclose(eigenvalues[0], eigenvalues[-1],
                                         rtol=1e-6, atol=1e-12)),
            "principal_angle_deg": angle}


def _hull_info(field):
    if field.hull is None:
        return {"available": False, "vertices": 0, "area_m2": None}
    return {"available": True,
            "vertices": int(len(field.hull.vertices)),
            "area_m2": float(field.hull.volume)}


def _max_coverage_hole(field, step_m: float, max_samples: int = 200_000):
    """Largest nearest-observation distance on a grid inside the hull.

    The value is a sampling estimate, not a continuous coverage proof; the
    step and sample count are returned with it.
    """
    if field.hull is None or len(field.centers) == 0:
        return {"available": False, "step_m": float(step_m)}
    low = field.centers.min(axis=0)
    high = field.centers.max(axis=0)
    shape = np.maximum(1, np.ceil((high - low) / step_m).astype(int) + 1)
    if int(shape[0] * shape[1]) > max_samples:
        scale = np.sqrt(max_samples / float(shape[0] * shape[1]))
        step_m = float(step_m / max(scale, 1e-9))
        shape = np.maximum(1, np.ceil((high - low) / step_m).astype(int) + 1)
    axis_e = np.linspace(low[0], high[0], int(shape[0]))
    axis_n = np.linspace(low[1], high[1], int(shape[1]))
    east, north = np.meshgrid(axis_e, axis_n)
    points = np.column_stack([east.ravel(), north.ravel()])
    inside = np.all(points @ field.hull.equations[:, :2].T
                    + field.hull.equations[:, 2] <= 1e-9, axis=1)
    if not np.any(inside):
        return {"available": False, "step_m": float(step_m)}
    tree = cKDTree(field.centers)
    nearest, _ = tree.query(points[inside], k=1)
    return {"available": True, "step_m": float(step_m),
            "samples": int(inside.sum()),
            "nearest_p50_m": float(np.median(nearest)),
            "nearest_p95_m": float(np.percentile(nearest, 95)),
            "max_hole_m": float(np.max(nearest))}


def observation_quality(result, *, extended: bool = False) -> dict:
    """Observation count, spatial support and direction risk."""
    rows = list(result.accepted)
    field = result.field
    centers = field.centers
    shifts = np.asarray([(r["dx_m"], r["dy_m"]) for r in rows], float)
    evaluated = field.evaluate(*centers.T)
    error = np.linalg.norm(shifts - np.column_stack((evaluated[0], evaluated[1])),
                           axis=1)
    if len(rows) > 1:
        nearest = field.tree.query(centers, k=2)[0][:, 1]
    else:
        nearest = np.empty(0)
    covariance_metrics = [_covariance_metrics(_row_covariance(row)) for row in rows]
    support = field.support_metrics(*centers.T)
    tile_m = float(getattr(field, "tile_m", 1.0))
    hole_step = 1.0 if extended else max(1.0, tile_m / 4.0)
    hole = (_max_coverage_hole(field, hole_step) if extended
            else _max_coverage_hole(field, hole_step, max_samples=20_000))
    report = {
        "observations": len(rows),
        "nearest_neighbor_m": _percentiles(nearest),
        "fit_residual_m": _percentiles(error),
        "candidate_flags": {key: sum(bool(row.get(key, False)) for row in rows)
                            for key in ("ambiguous", "alias_conflict",
                                        "search_boundary", "candidate_unambiguous")},
        "ambiguous_with_period": sum(bool(row.get("ambiguous") and row.get("period_m"))
                                     for row in rows),
        "period_observations": sum(1 for row in rows if row.get("period_m") is not None),
        "search_distance_m": _percentiles(
            [row.get("search_distance_m") for row in rows]),
        "unambiguous_observations": sum(
            bool(row.get("candidate_unambiguous", True)) for row in rows),
        "unambiguous_fraction": (
            sum(bool(row.get("candidate_unambiguous", True)) for row in rows) / len(rows)
            if rows else 0.0),
        "hull": _hull_info(field),
        "max_coverage_hole": hole,
        "local_support": {
            "effective_count": _percentiles(support["effective_count"]),
            "lambda_min": _percentiles(support["lambda_min"]),
            "lambda_max": _percentiles(support["lambda_max"]),
        },
        "direction_risk": {
            "sigma_e_m": _percentiles([r["sigma_e"] for r in rows]),
            "sigma_n_m": _percentiles([r["sigma_n"] for r in rows]),
            "lambda_min": _percentiles([m["lambda_min"] for m in covariance_metrics]),
            "lambda_max": _percentiles([m["lambda_max"] for m in covariance_metrics]),
            "condition": _percentiles([m["condition"] for m in covariance_metrics
                                       if m["condition"] is not None]),
            "principal_angle_deg": _percentiles(
                [m["principal_angle_deg"] for m in covariance_metrics]),
        },
    }
    if extended:
        report["support_confidence"] = _percentiles(
            field.support_confidence(*centers.T))
    return report


def _selected_source(row) -> str:
    status = row.get("structure_status")
    original_e = row.get("structure_original_dx_m")
    original_n = row.get("structure_original_dy_m")
    replaced = (original_e is not None and original_n is not None
                and (abs(float(original_e) - float(row["dx_m"])) > 1e-9
                     or abs(float(original_n) - float(row["dy_m"])) > 1e-9))
    if replaced:
        return "structure_replacement"
    if status == "qualified":
        return "structure_confirmed"
    if row.get("search_boundary"):
        return "search_boundary_peak"
    if row.get("ambiguous"):
        return "ambiguous_dsm_peak"
    return "dsm_peak"


def _candidate_spacing(row, resolution_m: float):
    candidates = row.get("candidates") or []
    if len(candidates) < 2:
        return None
    points = np.asarray([[item["sx"] * resolution_m,
                          -item["sy"] * resolution_m] for item in candidates],
                        float)
    best = None
    for left in range(len(points)):
        for right in range(left + 1, len(points)):
            distance = float(np.linalg.norm(points[left] - points[right]))
            best = distance if best is None else min(best, distance)
    return best


def matching_quality(result, resolution_m: float = 0.1) -> dict:
    """Per-window candidate evidence, without claiming identity.

    A single-candidate window is recorded as single; it is never labelled a
    multi-peak ambiguity.  A search-boundary peak is a limitation of the
    searched disk, not evidence that the true displacement lies outside it.
    A competing peak is a risk flag, not a wrong-match verdict.
    """
    records = list(result.records)
    accepted = {(round(float(row["east"]), 4), round(float(row["north"]), 4))
                for row in result.accepted}
    tiles = []
    for row in records:
        candidates = row.get("candidates") or []
        count = int(row.get("candidate_count", len(candidates)))
        main_cc = float(row.get("cc", float("nan")))
        second_cc = (float(candidates[1]["cc"]) if len(candidates) > 1
                     else None)
        margin = (main_cc - second_cc if second_cc is not None else None)
        competing = bool(second_cc is not None and second_cc >= main_cc - 0.02)
        period_m = row.get("period_m")
        top_mass = float(row.get("candidate_top_mass", 1.0))
        mode_separation = float(row.get("candidate_mode_separation_m", 0.0))
        period_ambiguous = bool(
            period_m is not None and top_mass < 0.73
            and mode_separation >= max(1.0, 0.5 * float(period_m)))
        covariance = _row_covariance(row)
        risk = _covariance_metrics(covariance)
        key = (round(float(row["east"]), 4), round(float(row["north"]), 4))
        tiles.append({
            "east": float(row["east"]), "north": float(row["north"]),
            "admitted": key in accepted,
            "main_cc": main_cc,
            "candidate_count": count,
            "second_cc": second_cc,
            "cc_margin": margin,
            "competing": competing,
            "main_second_separation_m": row.get("separation_m"),
            "min_candidate_spacing_m": _candidate_spacing(row, resolution_m),
            "mode_count": row.get("candidate_mode_count"),
            "top_mode_mass": top_mass,
            "second_mode_mass": row.get("candidate_second_mass"),
            "mode_separation_m": mode_separation,
            "period_m": period_m,
            "period_ambiguous": period_ambiguous,
            "search_boundary": bool(row.get("search_boundary", False)),
            "search_distance_m": row.get("search_distance_m"),
            "global_cc": row.get("global_cc"),
            "global_separation_m": row.get("global_separation_m"),
            "alias_conflict": bool(row.get("alias_conflict", False)),
            "candidate_unambiguous": bool(row.get("candidate_unambiguous", True)),
            "structure_score": row.get("structure_score"),
            "structure_margin": row.get("structure_margin"),
            "structure_mass": row.get("structure_mass"),
            "structure_diversity": row.get("structure_diversity"),
            "selected_source": _selected_source(row),
            "structure_status": row.get("structure_status"),
            "structure_replaced": _selected_source(row) == "structure_replacement",
            "risk_eigenvalues": [risk["lambda_min"], risk["lambda_max"]],
            "risk_condition": risk["condition"],
            "risk_principal_angle_deg": risk["principal_angle_deg"],
            "risk_isotropic": risk["isotropic"],
        })
    single = sum(1 for tile in tiles if tile["candidate_count"] == 1)
    multi = sum(1 for tile in tiles if tile["candidate_count"] >= 2)
    competing = sum(1 for tile in tiles if tile["competing"])
    return {
        "records": len(tiles),
        "admitted": sum(1 for tile in tiles if tile["admitted"]),
        "single_candidate": single,
        "multi_candidate": multi,
        "competing_candidate": competing,
        "periodic_ambiguity": sum(1 for tile in tiles if tile["period_ambiguous"]),
        "period_available": sum(1 for tile in tiles if tile["period_m"] is not None),
        "search_boundary_limited": sum(1 for tile in tiles if tile["search_boundary"]),
        "candidate_unambiguous": sum(1 for tile in tiles if tile["candidate_unambiguous"]),
        "alias_conflict": sum(1 for tile in tiles if tile["alias_conflict"]),
        "structure_status": {str(key): int(value) for key, value in Counter(
            tile["structure_status"] for tile in tiles if tile["structure_status"]).items()},
        "structure_score": _percentiles([tile["structure_score"] for tile in tiles
                                          if tile["structure_score"] is not None]),
        "structure_margin": _percentiles([tile["structure_margin"] for tile in tiles
                                           if tile["structure_margin"] is not None]),
        "structure_confirmed_original": sum(
            1 for tile in tiles if tile["selected_source"] == "structure_confirmed"),
        "structure_replaced": sum(1 for tile in tiles if tile["structure_replaced"]),
        "structure_outside_domain": sum(
            1 for tile in tiles if tile["structure_status"] == "outside_domain"),
        "risk_eigenvalue_min": _percentiles([tile["risk_eigenvalues"][0] for tile in tiles]),
        "risk_eigenvalue_max": _percentiles([tile["risk_eigenvalues"][1] for tile in tiles]),
        "risk_condition": _percentiles([tile["risk_condition"] for tile in tiles
                                        if tile["risk_condition"] is not None]),
        "risk_principal_angle_deg": _percentiles(
            [tile["risk_principal_angle_deg"] for tile in tiles]),
        "tiles": tiles,
        "interpretation": {
            "single_candidate": "one peak in the searched disk; not a uniqueness proof",
            "competing_candidate": "second peak within 0.02 cc; a risk flag, not a wrong-match verdict",
            "search_boundary": "selected peak sits on the prior-disk boundary; the true displacement may be outside",
            "periodic_ambiguity": "period-like mode separation with a weak dominant mode",
        },
    }


def solver_quality(numeric_qa, *, extended: bool = False) -> dict:
    """Expose the GLS numerical audit and its cost level."""
    report = dict(numeric_qa or {})
    report.setdefault("extended", bool(extended and report.get("extended", False)))
    if extended and not report.get("extended"):
        report["extended_requested_but_unavailable"] = True
    report["definition"] = {
        "rbf_effective_dof": "sum(sigma^2/(sigma^2+ridge)) on the whitened design",
        "conditioning": "eigenvalues and 2-norm condition of the normal matrix",
        "noise_gain": "conditional RBF response to unit whitened observation noise",
    }
    return report


def _final_jacobian(field, centers, bounds):
    step = 0.05
    offset = np.asarray([[step, 0], [-step, 0], [0, step], [0, -step]])
    probe = (centers[:, None, :] + offset).reshape(-1, 2)
    delta_e, delta_n, _, _ = evaluate_boundary_field(field, *probe.T, bounds)
    points = (probe + np.column_stack((delta_e, delta_n))).reshape(-1, 4, 2)
    return np.linalg.det(np.stack(
        (points[:, 0] - points[:, 1], points[:, 2] - points[:, 3]), axis=-1)
        / (2 * step))


def _jacobian_summary(det, panel_ids=None, threshold=0.05):
    det = np.asarray(det, float)
    scale = np.sqrt(np.maximum(np.abs(det), 0.0))
    non_positive = np.flatnonzero(det <= 0.0)
    anomalous = np.flatnonzero(np.abs(np.log(np.maximum(np.abs(det), 1e-12))) > threshold)
    return {
        "det_min": float(np.min(det)) if len(det) else None,
        "det_p50": float(np.median(det)) if len(det) else None,
        "det_p95": float(np.percentile(det, 95)) if len(det) else None,
        "det_max": float(np.max(det)) if len(det) else None,
        "local_scale_p50": float(np.median(scale)) if len(scale) else None,
        "local_scale_change_p50": (float(np.median(scale - 1.0))
                                   if len(scale) else None),
        "non_positive": int(len(non_positive)),
        "non_positive_panels": ([panel_ids[index] for index in non_positive[:20]]
                                if panel_ids is not None else []),
        "anomalous_scale_threshold": float(threshold),
        "anomalous_scale": int(len(anomalous)),
        "anomalous_scale_panels": ([panel_ids[index] for index in anomalous[:20]]
                                   if panel_ids is not None else []),
    }


def _footprint_separation(centers, query_mask, reference_mask):
    """Chebyshev separation between two centre sets (square tile footprints)."""
    query = np.flatnonzero(query_mask)
    reference = np.flatnonzero(reference_mask)
    if not len(query) or not len(reference):
        return np.zeros((len(query), len(reference)), float)
    return np.abs(centers[query][:, None, :]
                  - centers[reference][None, :, :]).max(axis=2)


def _error_summary(values) -> dict:
    values = np.asarray(values, float)
    return {"samples": int(values.size),
            "rmse_m": float(np.sqrt(np.mean(values ** 2))),
            "p50_m": float(np.median(values)),
            "p95_m": float(np.percentile(values, 95)),
            "max_m": float(np.max(values))}


def _fold_errors(field, points, shift, bounds):
    """M0 similarity, M1 + RBF and M2 + boundary errors on one held set."""
    centered = points - np.asarray(field.center, float)
    similarity = (centered @ np.asarray(field.displacement_gradient).T
                  + np.asarray(field.translation))
    dx, dy = field.evaluate(points[:, 0], points[:, 1])[:2]
    rbf = np.column_stack([dx, dy])
    errors = {"M0": np.linalg.norm(similarity - shift, axis=1),
              "M1": np.linalg.norm(rbf - shift, axis=1)}
    if bounds is None:
        errors["M2"] = errors["M1"].copy()
    else:
        de, dn, _, _ = evaluate_boundary_field(
            field, points[:, 0], points[:, 1], bounds,
            base_e=rbf[:, 0], base_n=rbf[:, 1])
        errors["M2"] = np.linalg.norm(np.column_stack([de, dn]) - shift, axis=1)
    return errors


def _fold_support(field, points, max_distance):
    weight = field.evaluate(points[:, 0], points[:, 1])[2]
    margin, nearest = field.support_geometry(points[:, 0], points[:, 1])
    valid = _field_valid_mask(weight, nearest, margin, field, max_distance)
    coverage = np.isfinite(weight) & np.isfinite(margin) & np.isfinite(nearest)
    return float(np.mean(valid)), float(np.mean(coverage))


def _sparse_folds(rows, centers):
    """Deterministic grid-parity folds.

    Grid tiles carry their integer lattice indices as row/column, so the parity
    split needs no spacing estimate; contour tiles are annotated with
    sample_east and always stay in training.  Rows without lattice indices
    (synthetic tests) fall back to the parity of the sorted coordinate ranks.
    """
    on_grid = np.asarray(["sample_east" not in row for row in rows], bool)
    grid_row = np.asarray([int(row.get("row", -1)) for row in rows], int)
    grid_col = np.asarray([int(row.get("column", -1)) for row in rows], int)
    usable = on_grid & (grid_row >= 0) & (grid_col >= 0)
    folds = []
    if int(usable.sum()) >= 16:
        for phase_n in (0, 1):
            for phase_e in (0, 1):
                held = usable & (grid_row % 2 == phase_n) & (grid_col % 2 == phase_e)
                if int(held.sum()) >= 8 and int((~held).sum()) >= 6:
                    folds.append({"phase": [phase_e, phase_n], "held": held})
        return folds
    rank_e = np.argsort(np.argsort(centers[:, 0]))
    rank_n = np.argsort(np.argsort(centers[:, 1]))
    for phase_n in (0, 1):
        for phase_e in (0, 1):
            held = (rank_e % 2 == phase_e) & (rank_n % 2 == phase_n)
            if int(held.sum()) >= 8 and int((~held).sum()) >= 6:
                folds.append({"phase": [phase_e, phase_n], "held": held})
    return folds


def block_holdout_quality(planimetric, blocks: int = 2, bounds=None) -> dict:
    """Spatial holdout of the fitted RBF field (extended QA only).

    Two deterministic designs are reported.

    Quadrant split: one quarter of the tile centres is held out, and the
    isolated variant also removes every training tile whose square footprint
    touches a held tile.  Isolation uses the tile footprint T while the support
    gate accepts only nearest <= D with D at most 30 m; for T > D no held point
    can pass the gate, so the isolated metric is an extrapolation stability
    stress test, not a delivery-domain positioning error.

    Sparse parity split: one lattice parity (even/odd in both axes, up to four
    phases) is held out and every other tile stays in training, so nearest
    training observations stay inside the support distance.  This is the
    supported-domain prediction metric, reported as sparse_rmse_m.

    Every fold refits similarity, RBF and the boundary model on its own training
    rows, and M0/M1/M2 are evaluated on the same held set.
    """
    rows = list(planimetric.accepted)
    if len(rows) < 8:
        return {"available": False, "reason": "fewer than eight observations"}
    centers = np.asarray([(row["east"], row["north"]) for row in rows], float)
    shift = np.asarray([(row["dx_m"], row["dy_m"]) for row in rows], float)
    med = np.median(centers, axis=0)
    fold_id = ((centers[:, 0] > med[0]).astype(int)
               + 2 * (centers[:, 1] > med[1]).astype(int))
    field = planimetric.field
    options = dict(tile_m=float(planimetric.tiling.tile_m),
                   max_distance_m=float(field.max_distance_m),
                   kernel_length_m=float(field.kernel_length_m),
                   ridge=float(field.ridge))
    footprint_m = float(options["tile_m"])
    max_distance = float(options["max_distance_m"])
    errors = []
    isolated_errors = []
    ablation = {model: [] for model in ("M0", "M1", "M2")}
    isolated_ablation = {model: [] for model in ("M0", "M1", "M2")}
    folds = []
    held_total = leaked_total = 0
    for fold in range(blocks * blocks):
        held = fold_id == fold
        train = ~held
        if int(held.sum()) < 2 or int(train.sum()) < 6:
            continue
        fitted = fit_regularized_field([rows[i] for i in np.flatnonzero(train)],
                                       **options)
        fold_errors = _fold_errors(fitted, centers[held], shift[held], bounds)
        error = fold_errors["M1"]
        errors.extend(error.tolist())
        for model in ablation:
            ablation[model].extend(fold_errors[model].tolist())
        support_rate, coverage = _fold_support(fitted, centers[held], max_distance)

        separation = _footprint_separation(centers, held, train)
        leaked = int(np.count_nonzero(separation.min(axis=1) < footprint_m))
        held_total += int(held.sum())
        leaked_total += leaked
        isolated = np.zeros(len(rows), bool)
        isolated[np.flatnonzero(train)[separation.min(axis=0) >= footprint_m]] = True
        isolated_fit = None
        if int(isolated.sum()) >= 6:
            refit = fit_regularized_field([rows[i] for i in np.flatnonzero(isolated)],
                                          **options)
            refit_errors = _fold_errors(refit, centers[held], shift[held], bounds)
            refit_error = refit_errors["M1"]
            isolated_errors.extend(refit_error.tolist())
            for model in isolated_ablation:
                isolated_ablation[model].extend(refit_errors[model].tolist())
            isolated_support, isolated_coverage = _fold_support(
                refit, centers[held], max_distance)
            isolated_fit = {"training": int(isolated.sum()),
                            "dropped": int(train.sum() - isolated.sum()),
                            "rmse_m": float(np.sqrt(np.mean(refit_error ** 2))),
                            "support_rate": isolated_support,
                            "coverage": isolated_coverage,
                            "M0_rmse_m": float(np.sqrt(np.mean(refit_errors["M0"] ** 2))),
                            "M2_rmse_m": float(np.sqrt(np.mean(refit_errors["M2"] ** 2)))}
        folds.append({"fold": int(fold), "training": int(train.sum()),
                      "held": int(held.sum()),
                      "rmse_m": float(np.sqrt(np.mean(error ** 2))),
                      "leaked_held": leaked,
                      "support_rate": support_rate,
                      "coverage": coverage,
                      "M0_rmse_m": float(np.sqrt(np.mean(fold_errors["M0"] ** 2))),
                      "M2_rmse_m": float(np.sqrt(np.mean(fold_errors["M2"] ** 2))),
                      "isolated": isolated_fit})
    if not errors:
        return {"available": False, "reason": "no evaluable fold"}
    values = np.asarray(errors, float)
    report = {"available": True, "blocks": int(blocks),
              "samples": int(values.size),
              "rmse_m": float(np.sqrt(np.mean(values ** 2))),
              "p50_m": float(np.median(values)),
              "p95_m": float(np.percentile(values, 95)),
              "folds": folds,
              "scope": "tile displacements in held spatial blocks; not external truth"}
    report["footprint_m"] = footprint_m
    report["leakage"] = {
        "held_tiles": int(held_total),
        "with_overlapping_training": int(leaked_total),
        "fraction": (float(leaked_total) / held_total) if held_total else 0.0}
    report["isolated_available"] = bool(isolated_errors)
    if isolated_errors:
        isolated_summary = _error_summary(isolated_errors)
        report.update({"isolated_samples": isolated_summary["samples"],
                       "isolated_rmse_m": isolated_summary["rmse_m"],
                       "isolated_p50_m": isolated_summary["p50_m"],
                       "isolated_p95_m": isolated_summary["p95_m"]})
        report["isolated_ablation"] = {
            model: _error_summary(values)
            for model, values in isolated_ablation.items() if len(values)}
    report["isolated_scope"] = (
        "extrapolation stress test: every training tile whose square footprint "
        "overlaps a held tile is removed, so the nearest observation is at "
        "least T away and, for T > D, every held point fails the support gate; "
        "not delivery-domain positioning accuracy and not external truth")

    sparse_errors = []
    sparse_ablation = {model: [] for model in ("M0", "M1", "M2")}
    sparse_folds = []
    for phase in _sparse_folds(rows, centers):
        held = phase["held"]
        train = ~held
        fitted = fit_regularized_field([rows[i] for i in np.flatnonzero(train)],
                                       **options)
        fold_errors = _fold_errors(fitted, centers[held], shift[held], bounds)
        sparse_errors.extend(fold_errors["M1"].tolist())
        for model in sparse_ablation:
            sparse_ablation[model].extend(fold_errors[model].tolist())
        support_rate, coverage = _fold_support(fitted, centers[held], max_distance)
        sparse_folds.append({"phase": phase["phase"], "training": int(train.sum()),
                             "held": int(held.sum()),
                             "rmse_m": float(np.sqrt(np.mean(fold_errors["M1"] ** 2))),
                             "support_rate": support_rate, "coverage": coverage,
                             "M0_rmse_m": float(np.sqrt(np.mean(fold_errors["M0"] ** 2))),
                             "M2_rmse_m": float(np.sqrt(np.mean(fold_errors["M2"] ** 2)))})
    if sparse_errors:
        sparse = _error_summary(sparse_errors)
        report["sparse"] = {"available": True, "phases": len(sparse_folds),
                            "folds": sparse_folds, **sparse}
        report["sparse_rmse_m"] = sparse["rmse_m"]
        report["sparse_p50_m"] = sparse["p50_m"]
        report["sparse_p95_m"] = sparse["p95_m"]
        report["sparse_ablation"] = {
            model: _error_summary(values)
            for model, values in sparse_ablation.items() if len(values)}
        report["sparse_scope"] = (
            "supported-domain prediction: one lattice parity is held out and "
            "every other tile stays in training, so the nearest training "
            "observation stays inside the support distance; tile displacements, "
            "not component positioning")
    else:
        report["sparse"] = {"available": False, "reason": "no evaluable phase"}
    report["ablation"] = {
        "quadrant": {model: _error_summary(values)
                     for model, values in ablation.items() if len(values)}}
    return report

def field_quality(field, panel_rows, *, extended: bool = False, bounds=None) -> dict:
    """Jacobian, local scale and support of the final mapping field."""
    centers = [row for row in panel_rows
               if row["point"] == "center" and row.get("valid")]
    if not centers:
        return {"centers_sampled": 0,
                "scope": "component centers only; no global no-fold proof"}
    east = np.asarray([row["east_visible"] for row in centers], float)
    north = np.asarray([row["north_visible"] for row in centers], float)
    panel_ids = [row["panel_id"] for row in centers]
    points = np.column_stack([east, north])
    jacobian = field.jacobian(east, north)
    matrix = field.matrix
    report = {
        "centers_sampled": len(centers),
        "scope": "component centers only; finite sample, not a global no-fold proof",
        "similarity": {
            "rotation_deg": float(np.degrees(np.arctan2(matrix[1, 0],
                                                        matrix[0, 0]))),
            "scale": float(np.hypot(matrix[0, 0], matrix[1, 0])),
            "displacement_gradient": np.asarray(
                field.displacement_gradient).tolist(),
        },
        "core": _jacobian_summary(jacobian["det"], panel_ids),
        "singular_value_ratio_p50": _percentiles(
            jacobian["sigma_min"] / np.maximum(jacobian["sigma_max"], 1e-12)),
    }
    if bounds:
        final = _final_jacobian(field, points, bounds)
        report["final"] = _jacobian_summary(final, panel_ids)
        report["final"]["difference_step_m"] = 0.05
    support = Counter(row["support_class"] for row in panel_rows
                      if row.get("valid", 1))
    report["support_class_points"] = {name: int(support.get(name, 0))
                                       for name in SUPPORT_CLASS_NAMES}
    if extended:
        low = points.min(axis=0) - 2.0 * float(getattr(field, "tile_m", 20.0))
        high = points.max(axis=0) + 2.0 * float(getattr(field, "tile_m", 20.0))
        step = max(1.0, float(getattr(field, "tile_m", 20.0)) / 4.0)
        shape = np.maximum(1, np.ceil((high - low) / step).astype(int) + 1)
        east_grid, north_grid = np.meshgrid(
            np.linspace(low[0], high[0], int(shape[0])),
            np.linspace(low[1], high[1], int(shape[1])))
        det = field.jacobian(east_grid.ravel(), north_grid.ravel())["det"]
        report["grid"] = {"step_m": float(step), "samples": int(det.size),
                          **_jacobian_summary(det)}
    return report


def boundary_quality(field, panel_rows, bounds, *, extended: bool = False) -> dict:
    """Core-versus-final boundary correction and boundary observation support."""
    points = [row for row in panel_rows if row.get("valid", 1)]
    if not points:
        return {"points_sampled": 0}
    east = np.asarray([row["east_visible"] for row in points], float)
    north = np.asarray([row["north_visible"] for row in points], float)
    core_e, core_n, _, _ = field.evaluate(east, north)
    final_e, final_n, edge_distance, applied = evaluate_boundary_field(
        field, east, north, bounds)
    correction = np.hypot(final_e - core_e, final_n - core_n)
    tile_m = float(getattr(field, "tile_m", 1.0))
    boundary_band = 2.0 * tile_m
    centers = np.column_stack([field.east, field.north])
    distances = _side_distances(centers[:, 0], centers[:, 1], bounds)
    inward = np.min(distances, axis=1)
    boundary_tiles = int(np.count_nonzero(inward <= boundary_band))
    fits = _fit_local(field, bounds)
    sides = Counter(int(fit["side"]) for fit in fits)
    report = {
        "points_sampled": len(points),
        "boundary_band_m": float(boundary_band),
        "core_vs_final_difference_m": _percentiles(correction),
        "applied_points": int(np.count_nonzero(applied)),
        "applied_fraction": float(np.mean(applied)),
        "applied_panels": len({row["panel_id"] for row, used in zip(points, applied)
                               if used}),
        "boundary_observations": boundary_tiles,
        "boundary_observation_fraction": (boundary_tiles / len(field.east)
                                          if len(field.east) else 0.0),
        "local_fits": len(fits),
        "local_fits_by_side": {str(side): int(sides.get(side, 0))
                               for side in range(4)},
        "scope": "component points; correction is fitted in-sample",
    }
    if extended:
        report["edge_distance_m"] = _percentiles(edge_distance)
        report["correction_signed"] = {
            "east": _percentiles(final_e - core_e),
            "north": _percentiles(final_n - core_n),
        }
    return report


def _thermal_ortho_coverage(path, rows) -> tuple[dict, tuple]:
    with rasterio.open(path) as raster:
        transform = raster.transform
        bounds = (transform.c, transform.c + transform.a * raster.width,
                  transform.f + transform.e * raster.height, transform.f)
        alpha = next((i for i, kind in enumerate(raster.colorinterp, 1)
                      if kind == ColorInterp.alpha), None)
        inside = [(r["east_thermal"], r["north_thermal"]) for r in rows
                  if 0 <= r["thermal_u"] < raster.width
                  and 0 <= r["thermal_v"] < raster.height]
        samples = raster.sample(sorted(inside), indexes=alpha or 1,
                                masked=alpha is None)
        valid = sum(not np.ma.is_masked(pixel[0])
                    and (alpha is None or pixel[0] > 0)
                    for pixel in samples)
    return (dict(centers_in_bounds=len(inside), centers_valid=int(valid),
                 method="alpha" if alpha is not None else "band_1_mask"),
            bounds)


def _array_topology(rows, world) -> dict:
    arrays = defaultdict(list)
    index = {row["panel_id"]: row for row in rows}
    for panel in world["panels"]:
        if panel["panel_id"] in index and panel.get("array_id") is not None:
            arrays[panel["array_id"]].append(index[panel["panel_id"]])
    pairs = reversed_pairs = arrays_checked = arrays_with_reversal = 0
    spacing = []
    dispersion = []
    for entries in arrays.values():
        if len(entries) < 2:
            continue
        arrays_checked += 1
        source = np.asarray([(r["east_visible"], r["north_visible"])
                             for r in entries])
        target = np.asarray([(r["east_thermal"], r["north_thermal"])
                             for r in entries])
        shift = target - source
        dispersion.append(float(np.std(shift, axis=0).mean()))
        _, neighbors = cKDTree(source).query(source, k=2)
        anchor = np.arange(len(entries))
        neighbor = np.where(neighbors[:, 0] == anchor, neighbors[:, 1],
                            neighbors[:, 0])
        pair = np.unique(np.sort(np.column_stack((anchor, neighbor)), axis=1),
                         axis=0)
        a, b = pair.T
        delta = source[b] - source[a]
        length = np.linalg.norm(delta, axis=1)
        valid = length > 0
        moved = (target[b] - target[a])[valid]
        pairs += len(moved)
        reversed_count = int(np.count_nonzero(
            np.einsum("ij,ij->i", delta[valid], moved) <= 0))
        reversed_pairs += reversed_count
        arrays_with_reversal += int(reversed_count > 0)
        spacing.extend(np.abs(np.linalg.norm(moved, axis=1) / length[valid]
                              - 1))
    return dict(neighbor_pairs=pairs, reversed_pairs=reversed_pairs,
                arrays_checked=arrays_checked,
                arrays_with_reversal=arrays_with_reversal,
                relative_spacing_change=stats(spacing),
                relative_spacing_change_p90=(
                    float(np.percentile(spacing, 90)) if spacing else None),
                array_shift_dispersion_m=stats(dispersion))


def _jacobian_quality(field, panel_rows, bounds) -> dict:
    centers = np.asarray([(r["east_visible"], r["north_visible"])
                          for r in panel_rows if r["point"] == "center"], float)
    chunk = RegularizedPlanimetricField.DIAGNOSTIC_CHUNK
    core = np.concatenate([field.jacobian(*centers[i:i + chunk].T)["det"]
                           for i in range(0, len(centers), chunk)])
    final = _final_jacobian(field, centers, bounds)
    return dict(centers_sampled=len(centers), final_difference_step_m=0.05,
                core_det_min=float(core.min()),
                core_non_positive=int(np.count_nonzero(core <= 0)),
                final_det_min=float(final.min()),
                final_non_positive=int(np.count_nonzero(final <= 0)))


def _component_coverage(panel_rows) -> dict:
    center = [row for row in panel_rows if row["point"] == "center"]
    corners = [row for row in panel_rows if row["point"] != "center"]
    mapped = [row for row in panel_rows if row.get("valid")]
    def count(rows, key):
        return int(sum(bool(row.get(key, 0)) for row in rows))
    return {
        "points": len(panel_rows),
        "mapped_points": len(mapped),
        "point_roles": {
            "center": len(center), "corners": len(corners),
            "center_source_valid": count(center, "source_valid"),
            "center_field_supported": count(center, "field_supported"),
            "center_target_valid": count(center, "target_valid"),
            "center_conservative": count(center, "conservative_valid"),
            "corners_source_valid": count(corners, "source_valid"),
            "corners_field_supported": count(corners, "field_supported"),
            "corners_target_valid": count(corners, "target_valid"),
            "corners_conservative": count(corners, "conservative_valid"),
        },
        "components": {
            "centers": len(center),
            "delivered_components": sum(1 for row in center if row.get("valid")),
            "center_source_valid": count(center, "source_valid"),
            "center_field_supported": count(center, "field_supported"),
            "center_target_valid": count(center, "target_valid"),
            "center_conservative": count(center, "conservative_valid"),
            "component_source_valid": count(center, "component_source_valid"),
            "component_field_supported": count(center, "component_field_supported"),
            "component_target_valid": count(center, "component_target_valid"),
            "component_conservative": count(center, "component_conservative_valid"),
            "low_confidence": count(center, "low_confidence"),
        },
        "unsupported_points_mapped": int(
            sum(1 for row in mapped if not row.get("field_supported", 1))),
        "unsupported_points_all": int(
            sum(1 for row in panel_rows if not row.get("field_supported", 1))),
    }


def mapping_quality(field, panel_rows, world, thermal_ortho, *,
                    extended: bool = False, summary=None) -> dict:
    centers = [row for row in panel_rows if row["point"] == "center"]
    if not centers:
        return {"centers_sampled": 0, "component_coverage": _component_coverage(panel_rows)}
    footprint = world.get("panel_quality", {})
    source = [footprint.get(row["panel_id"], {}).get("dsm_valid_pixels")
              for row in centers]
    ortho, bounds = _thermal_ortho_coverage(thermal_ortho, centers)
    report = dict(
        centers_sampled=len(centers),
        visible_dsm_footprint_panels_with_data=sum(
            n is not None and n > 0 for n in source),
        visible_dsm_footprint_panels_unknown=sum(n is None for n in source),
        thermal_dsm_corrected_centers_valid=sum(r["target_valid"] for r in centers),
        thermal_ortho=ortho,
        field_supported_centers=sum(r["field_supported"] for r in centers),
        component_center_nearest_observation_m=stats(
            [r["nearest_tile_m"] for r in centers]),
        jacobian={**_jacobian_quality(field, centers, bounds),
                  "scope": "component centers only; finite sample, not a global no-fold proof"},
        array_topology=_array_topology([r for r in centers if r["valid"]], world),
        component_coverage=_component_coverage(panel_rows),
        interpretation=("coverage and field support are eligibility states, "
                        "not evidence that a mapped coordinate is correct"),
        grid=({key: summary.get(key) for key in (
            "grid_points", "grid_valid_fraction", "grid_unsupported_fraction",
            "grid_target_nodata_fraction", "grid_field_fraction",
            "grid_panel_fraction")} if summary else None),
    )
    if extended:
        report["component_center_support_confidence"] = _percentiles(
            [r.get("support_confidence") for r in centers])
        report["component_center_unambiguous_fraction"] = _percentiles(
            [r.get("unambiguous_fraction") for r in centers])
        report["component_center_position_sigma_m"] = _percentiles(
            [r.get("position_sigma_m") for r in centers])
    return report


def shadow_quality(primary, shadow) -> dict:
    baseline = {r["panel_id"]: r for r in primary
                if r["point"] == "center" and r["valid"]}
    candidate = {r["panel_id"]: r for r in shadow
                 if r["point"] == "center" and r["valid"]}
    common = baseline.keys() & candidate.keys()
    differences = [np.hypot(baseline[key]["east_thermal"] - candidate[key]["east_thermal"],
                            baseline[key]["north_thermal"] - candidate[key]["north_thermal"])
                   for key in sorted(common)]
    return dict(compared_panels=len(common),
                center_difference_m=stats(differences),
                coverage_set_difference=len(baseline.keys() ^ candidate.keys()),
                corrected_dsm_center_changed=sum(
                    baseline[key]["target_valid"] != candidate[key]["target_valid"]
                    for key in common),
                conservative_changed=sum(
                    baseline[key]["component_conservative_valid"]
                    != candidate[key]["component_conservative_valid"]
                    for key in common))


def build_quality_report(planimetric, computation, world, thermal_ortho, *,
                         level: str = "basic", timings=None,
                         resolution_m: float = 0.1):
    if level not in ("off", "basic", "extended"):
        raise ValueError("quality level must be off, basic or extended")
    if level == "off":
        return None
    extended = level == "extended"
    report = {
        "schema": "dsm_registration_quality/v2",
        "level": level,
        "matching": matching_quality(planimetric, resolution_m=resolution_m),
        "observation": observation_quality(planimetric, extended=extended),
        "solver": solver_quality(planimetric.numeric_qa, extended=extended),
        "field": field_quality(planimetric.field, computation.panel_rows,
                               extended=extended,
                               bounds=computation.thermal_bounds),
        "boundary": boundary_quality(planimetric.field, computation.panel_rows,
                                     computation.thermal_bounds,
                                     extended=extended),
        "mapping": mapping_quality(planimetric.field, computation.panel_rows,
                                   world, thermal_ortho, extended=extended,
                                   summary=computation.summary),
        "performance": dict(timings or {}),
    }
    if extended:
        report["field"]["block_holdout"] = block_holdout_quality(
            planimetric, bounds=computation.thermal_bounds)
    # Compatibility aliases for the first production quality schema.
    report["numerical"] = report["solver"]
    report["observations"] = report["observation"]
    return report

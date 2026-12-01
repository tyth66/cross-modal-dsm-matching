"""Application use case: estimate the planimetric DSM shift field."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from time import perf_counter

import numpy as np

from ..dsm_registration import (load_grid, observation_covariance,
                                pixel_covariance_to_world, register)
from ..masked_ecc import SIGMA0_M
from ..ortho_structure import QUALIFIED, OrthoStructureReranker
from ..residual_model import fit_regularized_field
from ..vertical_estimation import component_shifts

MINIMUM_TILE_PIXELS = 8
MINIMUM_ACCEPTED_TILES = 6
MAXIMUM_TILING_ATTEMPTS = 3
# Tile area target: 2% of the common DSM overlap, with 50% overlap between
# adjacent tiles.  The resulting tile is quantized to an even pixel count so
# step = tile / 2 is exact.
TARGET_TILE_AREA_RATIO = 0.02
# Field support ratio: 0.30 is the CONFIRMED design ratio (not 0.15). The
# adaptive formula is max_distance = min(30, max(10, 0.30 * short_edge)), so
# adaptation only bites when 0.30 * short_edge < 30 m, i.e. short_edge < 100 m.
# Stations whose short edge is 100-202 m are capped by the 30 m ceiling; the
# 141/277 baseline (202 m short edge) therefore uses 30 m. The 10 m floor covers
# very small overlaps where the ratio alone would shrink support below 10 m.
TARGET_FIELD_MAX_DISTANCE_SHORT_RATIO = 0.30
MIN_FIELD_MAX_DISTANCE_M = 10.0
MAX_FIELD_MAX_DISTANCE_M = 30.0
A2X_RISK_MODEL = "a2x-r3"
A2X_RISK_RADIUS_M = 3.0


@dataclass(frozen=True)
class PlanimetricInputs:
    visible_dsm: Path
    thermal_dsm: Path
    visible_world: Mapping[str, Any]
    resolution_m: float = 0.1
    tile_m: float | None = None
    step_m: float | None = None
    prior_radius_m: float = 2.0
    field_max_distance_m: float = 30.0
    warp_threads: int = 8
    ecc_workers: int = 8
    regularized_kernel_m: float | None = None
    regularized_ridge: float = 0.1
    visible_ortho: Path | None = None
    thermal_ortho: Path | None = None
    # Native-ortho re-selection is enabled by default when both orthos are
    # supplied: the six-station A/B shows a clear gain on both the tuning and
    # the holdout references.  It remains a ranking heuristic, not an
    # independent identity channel (candidate pools without the true peak
    # still pass).
    structure_rerank: bool = True
    # Observation covariance entering the GLS field: "mixture" is the
    # top-5 candidate scatter (between-mode ambiguity); "local" is the
    # selected peak's normalized inverse-Hessian covariance (within-mode).
    risk_model: str = "mixture"
    shadow_a2x: bool = False
    spectral_qa: bool = False


PLANIMETRIC_SCALE_PARAMETERS = ("resolution_m", "tile_m", "step_m",
                                "prior_radius_m", "field_max_distance_m")


def validate_planimetric_inputs(inputs: PlanimetricInputs) -> None:
    """Reject non-positive scale parameters before any DSM work starts.

    "not value > 0" is used instead of "value <= 0" so NaN is rejected too;
    each error names the offending field.
    """
    for name in PLANIMETRIC_SCALE_PARAMETERS:
        value = getattr(inputs, name)
        if value is None and name in ("tile_m", "step_m"):
            continue
        if not value > 0:
            raise ValueError("%s must be positive" % name)
    if inputs.risk_model not in ("mixture", A2X_RISK_MODEL):
        raise ValueError(f"unsupported risk_model {inputs.risk_model!r}")
    if inputs.shadow_a2x and inputs.risk_model != "mixture":
        raise ValueError("shadow_a2x requires the A0 mixture risk model")
    if (inputs.shadow_a2x or inputs.risk_model == A2X_RISK_MODEL) and (
        inputs.prior_radius_m != 2.0
    ):
        raise ValueError("A2-X requires the 2 m decision radius and standard structure reranking")


@dataclass(frozen=True)
class TilingPlan:
    tile_m: float
    step_m: float
    tile_px: int
    step_px: int
    overlap_width_m: float
    overlap_height_m: float
    requested_tile_m: float | None
    requested_step_m: float | None


@dataclass(frozen=True)
class FieldSupportPlan:
    max_distance_m: float
    short_overlap_m: float
    requested_max_distance_m: float


@dataclass(frozen=True)
class PlanimetricPreparation:
    visible_values: np.ndarray
    thermal_values: np.ndarray
    joint: np.ndarray
    transform: Any
    overlap_extent_m: tuple[float, float]
    tiling: TilingPlan
    field_support: FieldSupportPlan


def prepare_planimetric_inputs(visible_dsm, thermal_dsm, *, resolution_m: float,
                               tile_m: float, step_m: float,
                               field_max_distance_m: float,
                               warp_threads: int) -> PlanimetricPreparation:
    """Load both DSMs onto one grid and derive the shared tile plan."""
    visible_z, visible_valid, thermal_z, thermal_valid, transform, _ = load_grid(
        visible_dsm, thermal_dsm, resolution_m, warp_threads)
    joint = visible_valid & thermal_valid
    visible_z[~visible_valid] = 0.0
    thermal_z[~thermal_valid] = 0.0
    del visible_valid, thermal_valid
    overlap_height_m = joint.shape[0] * resolution_m
    overlap_width_m = joint.shape[1] * resolution_m
    return PlanimetricPreparation(
        visible_values=visible_z,
        thermal_values=thermal_z,
        joint=joint,
        transform=transform,
        overlap_extent_m=(overlap_width_m, overlap_height_m),
        tiling=adaptive_tiling(overlap_width_m, overlap_height_m,
                               resolution_m, tile_m, step_m),
        field_support=adaptive_field_support(
            overlap_width_m, overlap_height_m, field_max_distance_m),
    )


@dataclass(frozen=True)
class PlanimetricResult:
    field: PlanimetricField
    records: tuple[dict, ...]
    accepted: tuple[dict, ...]
    components: tuple[dict, ...]
    outliers: int
    joint_shape: tuple[int, int]
    overlap_extent_m: tuple[float, float]
    tiling: TilingPlan
    field_support: FieldSupportPlan
    attempts: tuple[dict, ...]
    structure: dict | None = None
    numeric_qa: dict | None = None
    shadow_field: PlanimetricField | None = None
    risk_model: str = "mixture"
    timings: dict | None = None


def adaptive_field_support(overlap_width_m: float,
                           overlap_height_m: float,
                           requested_max_distance_m: float) -> FieldSupportPlan:
    """Scale the field support distance with the short overlap edge.

    max_distance = min(30, max(10, 0.30 * short_edge)). The 0.30 ratio is the
    confirmed design value: adaptation only takes effect below a 100 m short
    edge, while the 141/277 baseline (202 m) sits at the 30 m cap. Without the
    ratio, small stations would inherit a support distance covering their whole
    DSM overlap, which turns the field correction near-global.
    """
    if overlap_width_m <= 0 or overlap_height_m <= 0:
        raise ValueError("empty DSM overlap extent")
    if requested_max_distance_m <= 0:
        raise ValueError("field support distance must be positive")
    short_m = min(float(overlap_width_m), float(overlap_height_m))
    max_distance_m = min(MAX_FIELD_MAX_DISTANCE_M,
                         max(MIN_FIELD_MAX_DISTANCE_M,
                             TARGET_FIELD_MAX_DISTANCE_SHORT_RATIO * short_m))
    return FieldSupportPlan(
        max_distance_m=float(max_distance_m), short_overlap_m=short_m,
        requested_max_distance_m=float(requested_max_distance_m))


def adaptive_tiling(overlap_width_m: float, overlap_height_m: float,
                    resolution_m: float, requested_tile_m: float | None,
                    requested_step_m: float | None) -> TilingPlan:
    """Choose a tile whose area is 2% of the DSM overlap, at 50% overlap.

    ``requested_tile_m`` is an optional upper bound; ``None`` uses the 2%
    target directly, so a large station is not truncated by a fixed cap.  The
    pixel count is rounded to an even number so the 50% step is exact after
    quantization.
    """
    if overlap_width_m <= 0 or overlap_height_m <= 0:
        raise ValueError("empty DSM overlap extent")
    if not resolution_m > 0:
        raise ValueError("resolution must be positive")
    if requested_tile_m is not None and not requested_tile_m > 0:
        raise ValueError("requested tile must be positive")
    if requested_step_m is not None and not requested_step_m > 0:
        raise ValueError("requested step must be positive")
    target_px = np.sqrt(TARGET_TILE_AREA_RATIO * overlap_width_m
                        * overlap_height_m) / resolution_m
    target_px = max(MINIMUM_TILE_PIXELS,
                    int(round(target_px / 2.0)) * 2)
    if requested_tile_m is None:
        tile_px = target_px
    else:
        requested_px = max(MINIMUM_TILE_PIXELS,
                           int(round(requested_tile_m / resolution_m)))
        tile_px = min(requested_px, target_px)
    step_px = max(1, tile_px // 2)
    tile_m = tile_px * resolution_m
    step_m = step_px * resolution_m
    return TilingPlan(
        tile_m=tile_px * resolution_m,
        step_m=step_px * resolution_m,
        tile_px=tile_px,
        step_px=step_px,
        overlap_width_m=float(overlap_width_m),
        overlap_height_m=float(overlap_height_m),
            requested_tile_m=(None if requested_tile_m is None
                              else float(requested_tile_m)),
            requested_step_m=(None if requested_step_m is None
                              else float(requested_step_m)),
    )



def estimate_planimetric(inputs: PlanimetricInputs) -> PlanimetricResult:
    validate_planimetric_inputs(inputs)
    use_a2x = inputs.risk_model == A2X_RISK_MODEL
    collect_a2x = use_a2x or inputs.shadow_a2x
    resolution = inputs.resolution_m
    started = perf_counter()
    prepared = prepare_planimetric_inputs(
        inputs.visible_dsm, inputs.thermal_dsm,
        resolution_m=resolution, tile_m=inputs.tile_m,
        step_m=inputs.step_m,
        field_max_distance_m=inputs.field_max_distance_m,
        warp_threads=inputs.warp_threads)
    prepared_seconds = perf_counter() - started
    joint = prepared.joint
    transform = prepared.transform
    plan = prepared.tiling
    field_support = prepared.field_support
    overlap_width_m, overlap_height_m = prepared.overlap_extent_m
    visible_values = prepared.visible_values
    thermal_values = prepared.thermal_values
    maximum_attempts = MAXIMUM_TILING_ATTEMPTS

    attempts: list[dict] = []
    best = None
    tile_m, step_m = plan.tile_m, plan.step_m
    matching_started = perf_counter()
    for attempt in range(1, maximum_attempts + 1):
        records, displacement = register(
            visible_values, thermal_values, joint, transform, resolution,
            tile_m, step_m, inputs.ecc_workers,
            prior_radius_m=inputs.prior_radius_m,
            include_boundary=True,
            structure_candidates=bool(inputs.structure_rerank
                                       and inputs.visible_ortho
                                       and inputs.thermal_ortho),
            # A2-X keeps the 2 m decision disk.  The 3 m pool is used only
            # for the observation precision, exactly as in the frozen A2-X
            # r=3 experiment.
            risk_model="selected" if use_a2x else inputs.risk_model,
            risk_radius_m=A2X_RISK_RADIUS_M if use_a2x else None,
            collect_risk_radius_m=A2X_RISK_RADIUS_M if collect_a2x else None)
        # Ambiguity/alias are recorded per tile as diagnostics only; the
        # displacement-domain filter inside register is the only admission gate.
        accepted_raw = list(records)
        attempts.append({
            "attempt": attempt, "tile_m": tile_m, "step_m": step_m,
            "tile_px": int(round(tile_m / resolution)),
            "step_px": int(round(step_m / resolution)),
            "records": len(records), "accepted": len(accepted_raw),
            "ambiguous": sum(bool(record.get("ambiguous", False))
                             for record in records),
            "invalid_displacements": displacement["rejected"],
            "displacement_domain_m": {
                key: displacement[key]
                for key in ("center_dx_m", "center_dy_m", "covariance_m2",
                            "semiaxis_m", "radius", "confidence",
                            "estimator", "domain_observations",
                            "uncontested_observations")},
        })
        if best is None or len(accepted_raw) > len(best[0]):
            best = (accepted_raw, records, tile_m, step_m, displacement)
        if len(accepted_raw) >= MINIMUM_ACCEPTED_TILES:
            break
        tile_m = max(plan.tile_m / (2 ** attempt), MINIMUM_TILE_PIXELS * resolution)
        step_m = max(plan.step_m / (2 ** attempt), resolution)

    if best is None or not best[0]:
        raise ValueError(
            "no usable DSM tiles after filtering; "
            "overlap=({:.1f} x {:.1f} m), tile=({:.2f}..{:.2f} m), "
            "attempts={}".format(
                overlap_width_m, overlap_height_m, plan.tile_m, tile_m, attempts))
    accepted_raw, records, tile_m, step_m, domain = best
    matching_seconds = perf_counter() - matching_started
    accepted = list(accepted_raw)
    structure_started = perf_counter()
    structure = rescore_structure(accepted, inputs, domain)
    structure_seconds = perf_counter() - structure_started
    outliers = len(records) - len(accepted)
    if not accepted:
        raise ValueError("no usable DSM tiles produced a finite registration")
    # Shadow mode keeps A0 as the delivered field and fits A2-X beside it.
    # The formal A2-X mode already carries the selected covariance from
    # register() and therefore fits accepted rows directly.
    a2x_rows = (a2x_observations(accepted, resolution)
                if inputs.shadow_a2x else None)
    fit_options = dict(tile_m=tile_m,
        max_distance_m=field_support.max_distance_m,
        kernel_length_m=inputs.regularized_kernel_m,
        ridge=inputs.regularized_ridge)
    numeric_qa = {}
    fit_started = perf_counter()
    field = fit_regularized_field(
        accepted, **fit_options,
        diagnostics=numeric_qa, spectral_diagnostics=inputs.spectral_qa)
    shadow_field = fit_regularized_field(a2x_rows, **fit_options) if inputs.shadow_a2x else None
    fit_seconds = perf_counter() - fit_started
    numeric_qa.update({
        "tile_m": float(tile_m), "step_m": float(step_m),
        "tile_px": int(round(tile_m / resolution)),
        "step_px": int(round(step_m / resolution)),
        "kernel_length_m": float(field.kernel_length_m),
        "ridge": float(field.ridge),
        "field_max_distance_m": float(field_support.max_distance_m),
    })
    components_started = perf_counter()
    components = component_shifts(inputs.visible_world["panels"], field)
    components_seconds = perf_counter() - components_started
    return PlanimetricResult(
        field=field, records=tuple(records), accepted=tuple(accepted),
        components=tuple(components), outliers=outliers,
        joint_shape=tuple(joint.shape),
        overlap_extent_m=(overlap_width_m, overlap_height_m),
        field_support=field_support,
        tiling=TilingPlan(
            tile_m=tile_m, step_m=step_m,
            tile_px=int(round(tile_m / resolution)),
            step_px=int(round(step_m / resolution)),
            overlap_width_m=overlap_width_m,
            overlap_height_m=overlap_height_m,
            requested_tile_m=plan.requested_tile_m,
            requested_step_m=plan.requested_step_m),
        attempts=tuple(attempts), structure=structure, numeric_qa=numeric_qa,
        shadow_field=shadow_field,
        risk_model=inputs.risk_model,
        timings={"prepare_s": prepared_seconds,
                 "matching_s": matching_seconds,
                 "structure_s": structure_seconds,
                 "field_fit_s": fit_seconds,
                 "components_s": components_seconds,
                 "total_s": perf_counter() - started})


def a2x_observations(records, resolution_m: float):
    """Reweight A0 rows with the frozen A2-X selected-covariance rule.

    Structure-confirmed rows already carry the candidate-local covariance set
    by rescore_structure; the frozen A2-X r=3 experiment kept that value and
    only replaced the covariance of rows that were not structurally promoted.
    """
    output = []
    for row in records:
        if row.get("structure_status") == QUALIFIED:
            output.append(dict(row))
            continue
        if not row.get("risk_candidates"):
            output.append(dict(row))
            continue
        candidates = [dict(sx=peak["dx_m"] / resolution_m,
                           sy=-peak["dy_m"] / resolution_m,
                           cc=peak["rho"], covariance_px=peak["covariance_px"])
                      for peak in row["risk_candidates"]]
        covariance = observation_covariance(candidates, resolution_m, "selected",
                                             selected=(row["dx_m"], row["dy_m"]))
        output.append(dict(row, sigma_e=float(np.sqrt(covariance[0, 0])),
                           sigma_n=float(np.sqrt(covariance[1, 1])),
                           sigma_en=float(covariance[0, 1])))
    return output


def _inside_domain(domain, east, north) -> bool:
    """Test a displacement against the admission ellipse used by register()."""
    covariance = domain.get("covariance_m2")
    if covariance is None:
        return True
    delta = np.array([east - float(domain["center_dx_m"]),
                      north - float(domain["center_dy_m"])])
    distance = float(delta @ np.linalg.inv(np.asarray(covariance, float)) @ delta)
    return distance <= float(domain["radius"]) ** 2


def _candidate_covariance(candidate, resolution_m: float):
    covariance = pixel_covariance_to_world(
        np.asarray(candidate["covariance_px"], float), resolution_m)
    return covariance + (SIGMA0_M ** 2) * np.eye(2)


def rescore_structure(records, inputs: PlanimetricInputs, domain) -> dict | None:
    """Replace the DSM peak with a structurally accepted candidate.

    Only a candidate that wins the native-ortho edge agreement with a source
    mass, direction diversity, overlap and margin gate is accepted.  The
    replacement is re-tested against the admission ellipse and takes the
    candidate's own ECC covariance; every other observation keeps the DSM
    peak and records why.
    """
    if not inputs.visible_ortho or not inputs.thermal_ortho:
        return None
    if not inputs.structure_rerank:
        return None
    reranker = OrthoStructureReranker(inputs.visible_ortho,
                                      inputs.thermal_ortho,
                                      inputs.visible_world)
    counts = {"scored": 0, "qualified": 0, "status": {}}
    try:
        for record in records:
            candidates = record.get("structure_candidates") or []
            verdict = reranker.rescore(record["east"], record["north"],
                                       candidates)
            status = verdict["status"]
            if status == QUALIFIED:
                if not _inside_domain(domain, verdict["east"],
                                      verdict["north"]):
                    status = "outside_domain"
                else:
                    candidate = candidates[verdict["index"]]
                    covariance = _candidate_covariance(
                        candidate, inputs.resolution_m)
                    record["sigma_e"] = float(np.sqrt(max(covariance[0, 0], 0.0)))
                    record["sigma_n"] = float(np.sqrt(max(covariance[1, 1], 0.0)))
                    record["sigma_en"] = float(covariance[0, 1])
                    record["structure_original_dx_m"] = record["dx_m"]
                    record["structure_original_dy_m"] = record["dy_m"]
                    record["dx_m"] = verdict["east"]
                    record["dy_m"] = verdict["north"]
                    counts["qualified"] += 1
            record["structure_status"] = status
            record["structure_scores"] = verdict.get("scores")
            record["structure_score"] = verdict.get("score")
            record["structure_margin"] = verdict.get("margin")
            record["structure_mass"] = verdict.get("mass")
            record["structure_diversity"] = verdict.get("diversity")
            counts["scored"] += 1
            counts["status"][status] = counts["status"].get(status, 0) + 1
    finally:
        reranker.close()
    return counts

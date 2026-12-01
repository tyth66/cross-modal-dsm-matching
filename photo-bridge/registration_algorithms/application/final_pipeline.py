
"""Application use case: final-only in-memory position pipeline.

Two stages: planimetric field estimation -> visible-to-thermal position
mapping. The former panel/thermal geometry and array vertical bias stages are
gone: they never influenced the mapped pixel position.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping
from time import perf_counter

from .artifacts import write_json
from .mapping import MappingInputs, compute_mapping, mapping_result_payload
from .planimetric import A2X_RISK_MODEL, A2X_RISK_RADIUS_M, PlanimetricInputs, estimate_planimetric
from .quality import build_quality_report, shadow_quality


@dataclass(frozen=True)
class FinalPipelineInputs:
    world: Mapping[str, Any]
    planimetric: PlanimetricInputs
    visible_ortho: Path
    thermal_ortho: Path
    output_json: Path
    grid_step: int = 16
    quality_level: str = "basic"
    quality_json: Path | None = None


@dataclass(frozen=True)
class FinalPipelineResult:
    final_json: Path
    summary: Mapping[str, Any]
    stages: tuple[dict, ...]


def planimetric_provenance(result) -> dict:
    """Serializable provenance of the planimetric estimation stage.

    The payload summary carries the estimation parameters that produced the
    field (tiling, field support, retry attempts) plus the fitted kernel length
    and ridge, so a delivered mapping can be traced back to its field fit.
    """
    tiling = result.tiling
    field_support = result.field_support
    return {
        "tiling": {
            "tile_m": float(tiling.tile_m),
            "step_m": float(tiling.step_m),
            "tile_px": int(tiling.tile_px),
            "step_px": int(tiling.step_px),
            "overlap_width_m": float(tiling.overlap_width_m),
            "overlap_height_m": float(tiling.overlap_height_m),
            "requested_tile_m": (None if tiling.requested_tile_m is None
                                 else float(tiling.requested_tile_m)),
            "requested_step_m": (None if tiling.requested_step_m is None
                                 else float(tiling.requested_step_m)),
        },
        "field_support": {
            "max_distance_m": float(field_support.max_distance_m),
            "short_overlap_m": float(field_support.short_overlap_m),
            "requested_max_distance_m": float(
                field_support.requested_max_distance_m),
        },
        "attempts": [dict(attempt) for attempt in result.attempts],
        "kernel_length_m": float(result.field.kernel_length_m),
        "ridge": float(result.field.ridge),
        "rbf_weighting": "covariance_gls",
        "structure": (dict(result.structure) if result.structure else None),
    }


def run_final_pipeline(inputs: FinalPipelineInputs) -> FinalPipelineResult:
    stages: list[dict] = []
    if inputs.quality_level not in ("off", "basic", "extended"):
        raise ValueError("quality_level must be off, basic or extended")
    started = perf_counter()
    planimetric_inputs = replace(inputs.planimetric,
                                 visible_ortho=inputs.visible_ortho,
                                 thermal_ortho=inputs.thermal_ortho)
    if inputs.quality_level == "extended" and not planimetric_inputs.spectral_qa:
        planimetric_inputs = replace(planimetric_inputs, spectral_qa=True)
    planimetric = estimate_planimetric(planimetric_inputs)
    planimetric_seconds = perf_counter() - started
    provenance = planimetric_provenance(planimetric)
    provenance["risk_model"] = planimetric_inputs.risk_model
    provenance["risk_radius_m"] = (A2X_RISK_RADIUS_M
                                   if planimetric_inputs.risk_model == A2X_RISK_MODEL
                                   else None)
    field = planimetric.field
    stages.append({"stage": "planimetric_residual", "in_memory": True})
    mapping_inputs = MappingInputs(
        visible_world=inputs.world,
        field=field,
        visible_ortho=inputs.visible_ortho,
        thermal_ortho=inputs.thermal_ortho,
        thermal_dsm=inputs.planimetric.thermal_dsm,
        residual_model_path=Path("in_memory"),
        grid_step=inputs.grid_step,
        grid_mode="summary",
        shadow_field=planimetric.shadow_field,
    )
    computation = compute_mapping(mapping_inputs)
    mapping_seconds = perf_counter() - started - planimetric_seconds
    quality_started = perf_counter()
    try:
        quality = build_quality_report(
            planimetric, computation, inputs.world, inputs.thermal_ortho,
            level=inputs.quality_level,
            timings={"planimetric_s": planimetric_seconds,
                     "mapping_s": mapping_seconds},
            resolution_m=float(planimetric_inputs.resolution_m))
    except Exception as exc:
        quality = {"schema": "dsm_registration_quality/v2",
                   "level": inputs.quality_level,
                   "error": "%s: %s" % (type(exc).__name__, exc)}
    quality_seconds = perf_counter() - quality_started
    if quality is not None:
        performance = quality.setdefault("performance", {})
        performance["quality_s"] = quality_seconds
        performance["total_s"] = quality_seconds + planimetric_seconds + mapping_seconds
        computation.summary["quality_diagnostics"] = quality
        if inputs.quality_json is not None:
            try:
                write_json(inputs.quality_json, quality, compact=True)
            except Exception as exc:
                quality["write_error"] = "%s: %s" % (type(exc).__name__, exc)
    if planimetric_inputs.shadow_a2x:
        try:
            computation.summary["shadow_risk"] = {
                "risk_model": A2X_RISK_MODEL, "risk_radius_m": A2X_RISK_RADIUS_M,
                **shadow_quality(computation.panel_rows, computation.shadow_panel_rows),
            }
        except Exception as exc:
            computation.summary["shadow_risk"] = {
                "risk_model": A2X_RISK_MODEL, "risk_radius_m": A2X_RISK_RADIUS_M,
                "error": "%s: %s" % (type(exc).__name__, exc),
            }
    computation.summary["planimetric"] = provenance
    computation.summary["outputs"] = [str(inputs.output_json)]
    computation.summary["residual_model"] = "in_memory"
    write_json(inputs.output_json, mapping_result_payload(computation),
               compact=True)
    stages.append({"stage": "visible_to_thermal_mapping", "in_memory": True})
    return FinalPipelineResult(final_json=inputs.output_json,
                               summary=dict(computation.summary),
                               stages=tuple(stages))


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
from .planimetric import PlanimetricInputs, estimate_planimetric
from .quality import build_quality_report


@dataclass(frozen=True)
class FinalPipelineInputs:
    world: Mapping[str, Any]
    planimetric: PlanimetricInputs
    visible_ortho: Path
    thermal_ortho: Path
    output_json: Path
    grid_step: int = 16


@dataclass(frozen=True)
class QualityReportInputs:
    """Inputs of the standalone diagnostic stage.

    The diagnostic entry re-runs the deterministic planimetric + mapping
    stages from the same inputs and writes only the quality report.  The
    delivered mapping payload is neither read nor modified.
    """

    world: Mapping[str, Any]
    planimetric: PlanimetricInputs
    visible_ortho: Path
    thermal_ortho: Path
    output_json: Path
    level: str = "basic"
    grid_step: int = 16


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


def _run_in_memory(inputs, *, spectral_qa: bool = False):
    """Run the deterministic planimetric + mapping stages in memory."""
    started = perf_counter()
    planimetric_inputs = replace(inputs.planimetric,
                                 visible_ortho=inputs.visible_ortho,
                                 thermal_ortho=inputs.thermal_ortho)
    if spectral_qa and not planimetric_inputs.spectral_qa:
        planimetric_inputs = replace(planimetric_inputs, spectral_qa=True)
    planimetric = estimate_planimetric(planimetric_inputs)
    planimetric_seconds = perf_counter() - started
    mapping_started = perf_counter()
    computation = compute_mapping(MappingInputs(
        visible_world=inputs.world,
        field=planimetric.field,
        visible_ortho=inputs.visible_ortho,
        thermal_ortho=inputs.thermal_ortho,
        thermal_dsm=inputs.planimetric.thermal_dsm,
        residual_model_path=Path("in_memory"),
        grid_step=inputs.grid_step,
        grid_mode="summary",
    ))
    timings = {"planimetric_s": planimetric_seconds,
               "mapping_s": perf_counter() - mapping_started}
    return planimetric, computation, timings


def run_final_pipeline(inputs: FinalPipelineInputs) -> FinalPipelineResult:
    planimetric, computation, _ = _run_in_memory(inputs)
    computation.summary["planimetric"] = planimetric_provenance(planimetric)
    computation.summary["outputs"] = [str(inputs.output_json)]
    computation.summary["residual_model"] = "in_memory"
    write_json(inputs.output_json, mapping_result_payload(computation),
               compact=True)
    return FinalPipelineResult(
        final_json=inputs.output_json,
        summary=dict(computation.summary),
        stages=(({"stage": "planimetric_residual", "in_memory": True}),
                ({"stage": "visible_to_thermal_mapping", "in_memory": True})),
    )


def run_quality_report(inputs: QualityReportInputs) -> Path:
    """Write the standalone diagnostic report without touching delivery."""
    if inputs.level not in ("basic", "extended"):
        raise ValueError("quality level must be basic or extended")
    planimetric, computation, timings = _run_in_memory(
        inputs, spectral_qa=inputs.level == "extended")
    started = perf_counter()
    report = build_quality_report(
        planimetric, computation, inputs.world, inputs.thermal_ortho,
        level=inputs.level, timings=timings,
        resolution_m=float(inputs.planimetric.resolution_m))
    quality_seconds = perf_counter() - started
    performance = report.setdefault("performance", {})
    performance["quality_s"] = quality_seconds
    performance["total_s"] = (quality_seconds + timings["planimetric_s"]
                              + timings["mapping_s"])
    write_json(inputs.output_json, report, compact=True)
    return inputs.output_json

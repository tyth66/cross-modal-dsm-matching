"""End-to-end research candidate-field mapping pipeline (writes a JSON artifact)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from registration_algorithms.application import (
    mapping_result_payload, write_csv, write_json,
)
from registration_algorithms.io_utils import load_json
from registration_algorithms.research import (
    ResearchPipelineInputs, ResearchPlanimetricInputs, run_research_pipeline,
)


def _provenance(planimetric, inputs, output_json):
    tiling = planimetric.tiling
    support = planimetric.field_support
    return {
        "estimator": "candidate_field_em",
        "tiling": {
            "tile_m": float(tiling.tile_m), "step_m": float(tiling.step_m),
            "tile_px": int(tiling.tile_px), "step_px": int(tiling.step_px),
            "overlap_width_m": float(tiling.overlap_width_m),
            "overlap_height_m": float(tiling.overlap_height_m),
        },
        "field_support": {
            "max_distance_m": float(support.max_distance_m),
            "short_overlap_m": float(support.short_overlap_m),
        },
        "attempts": [dict(attempt) for attempt in planimetric.attempts],
        "sigma_f_m": float(planimetric.sigma_f_m),
        "outliers_q0_gt_half": int(planimetric.outliers),
        "kernel_length_m": float(planimetric.field.kernel_length_m),
        "ridge": float(planimetric.field.ridge),
        "rbf_weighting": "covariance_gls",
        "em_iterations": len(planimetric.history),
        "em_history": [dict(item) for item in planimetric.history],
        "parameters": {
            "resolution_m": inputs.resolution_m,
            "requested_tile_m": inputs.tile_m,
            "requested_step_m": inputs.step_m,
            "prior_radius_m": inputs.prior_radius_m,
            "max_iterations": inputs.max_iterations,
            "outlier_prior": inputs.outlier_prior,
            "outlier_radius_m": inputs.outlier_radius_m,
            "dsm_covariance": inputs.dsm_covariance,
            "sigma_bounds": list(inputs.sigma_bounds),
            "sigma_prior_m": inputs.sigma_prior_m,
            "sigma_prior_scale_m": inputs.sigma_prior_scale_m,
            "sigma_prior_weight": inputs.sigma_prior_weight,
            "temperature_schedule": list(inputs.temperature_schedule),
            "ridge": inputs.ridge,
            "kernel_length_m": inputs.kernel_length_m,
        },
        "outputs": [str(output_json)],
        "residual_model": "in_memory",
    }


def run(args):
    world = load_json(args.world_model)
    inputs = ResearchPlanimetricInputs(
        visible_dsm=args.visible_dsm, thermal_dsm=args.thermal_dsm,
        visible_world=world, resolution_m=args.resolution_m,
        tile_m=args.tile_m, step_m=args.step_m,
        prior_radius_m=args.prior_radius_m,
        warp_threads=args.workers, ecc_workers=args.workers,
        max_iterations=args.max_iterations,
        outlier_prior=args.outlier_prior,
        outlier_radius_m=args.outlier_radius_m,
        dsm_covariance=args.dsm_covariance, ridge=args.ridge,
        kernel_length_m=args.kernel_length_m)
    result = run_research_pipeline(ResearchPipelineInputs(
        planimetric=inputs,
        visible_ortho=args.visible_ortho,
        thermal_ortho=args.thermal_ortho,
        grid_step=args.grid_step,
        grid_mode=args.grid_mode))
    planimetric, mapping = result.planimetric, result.mapping
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = out_dir / "visible_to_thermal_mapping_result.json"
    payload = mapping_result_payload(mapping)
    payload["summary"]["planimetric"] = _provenance(planimetric, inputs, result_json)
    payload["summary"]["outputs"] = [str(result_json)]
    write_json(result_json, payload, compact=True)

    q0 = planimetric.responsibilities["q0"]
    tile_mass = planimetric.responsibilities["tile_mass"]
    rows = []
    for index, record in enumerate(planimetric.records):
        rows.append({
            "row": record["row"], "column": record["column"],
            "east": record["east"], "north": record["north"],
            "dx_m": record["dx_m"], "dy_m": record["dy_m"],
            "cc": record["cc"], "candidate_count": record["candidate_count"],
            "ambiguous": int(bool(record["ambiguous"])),
            "alias_conflict": int(bool(record["alias_conflict"])),
            "sigma_e": record["sigma_e"], "sigma_n": record["sigma_n"],
            "q0": float(q0[index]), "tile_mass": float(tile_mass[index]),
        })
    write_csv(out_dir / "research_tiles.csv", rows)
    summary = {
        "estimator": "candidate_field_em",
        "output_json": str(result_json),
        "records": len(planimetric.records),
        "inliers_q0_le_half": len(planimetric.inliers),
        "outliers_q0_gt_half": planimetric.outliers,
        "sigma_f_m": float(planimetric.sigma_f_m),
        "tiling": {"tile_m": planimetric.tiling.tile_m,
                    "step_m": planimetric.tiling.step_m},
        "kernel_length_m": float(planimetric.field.kernel_length_m),
        "em_iterations": len(planimetric.history),
        "panel_points": mapping.summary["panel_points"],
        "panel_points_conservative_valid": mapping.summary[
            "panel_points_conservative_valid"],
        "panel_ids_conservative_valid": mapping.summary[
            "panel_ids_conservative_valid"],
        "panel_points_target_nodata": mapping.summary[
            "panel_points_target_nodata"],
    }
    write_json(out_dir / "research_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Research candidate-field mapping pipeline")
    parser.add_argument("--world-model", type=Path, required=True)
    parser.add_argument("--visible-dsm", type=Path, required=True)
    parser.add_argument("--thermal-dsm", type=Path, required=True)
    parser.add_argument("--visible-ortho", type=Path, required=True)
    parser.add_argument("--thermal-ortho", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grid-step", type=int, default=16)
    parser.add_argument("--grid-mode", default="summary")
    parser.add_argument("--resolution-m", type=float, default=0.1)
    parser.add_argument("--tile-m", type=float, default=40.0)
    parser.add_argument("--step-m", type=float, default=20.0)
    parser.add_argument("--prior-radius-m", type=float, default=2.0)
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--outlier-prior", type=float, default=0.1)
    parser.add_argument("--outlier-radius-m", type=float, default=4.0)
    parser.add_argument("--ridge", type=float, default=0.1)
    parser.add_argument("--kernel-length-m", type=float, default=None)
    parser.add_argument("--dsm-covariance", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

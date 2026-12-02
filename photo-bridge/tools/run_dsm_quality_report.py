"""Standalone diagnostic stage: re-runs mapping inputs and writes the quality report."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
BASE = TOOLS.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(TOOLS))
os.environ.setdefault("GDAL_CACHEMAX", "128")

from registration_algorithms.application import (  # noqa: E402
    PlanimetricInputs, QualityReportInputs, run_quality_report,
)
from registration_algorithms.io_utils import load_json  # noqa: E402
from run_3d_residual_mapping_pipeline import (  # noqa: E402
    DEFAULT_THERMAL_DSM, DEFAULT_THERMAL_ORTHO, DEFAULT_VISIBLE_DSM,
    DEFAULT_VISIBLE_ORTHO, PLANIMETRIC_FIELD_MAX_DISTANCE_M,
    PLANIMETRIC_RESOLUTION_M, PLANIMETRIC_STEP_M, PLANIMETRIC_TILE_M,
    PLANIMETRIC_WORKERS,
)


def _world_model_path(result_dir: Path) -> Path:
    for candidate in (result_dir / "world_model.json",
                      result_dir / "visible_world_model" / "world_model.json"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("world_model.json not found under %s" % result_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone DSM planimetric quality report")
    parser.add_argument("--result-dir", type=Path, required=True,
                        help="directory containing world_model.json")
    parser.add_argument("--world-model", type=Path, default=None,
                        help="override the world model path")
    parser.add_argument("--visible-dsm", type=Path, default=DEFAULT_VISIBLE_DSM)
    parser.add_argument("--thermal-dsm", type=Path, default=DEFAULT_THERMAL_DSM)
    parser.add_argument("--visible-ortho", type=Path, default=DEFAULT_VISIBLE_ORTHO)
    parser.add_argument("--thermal-ortho", type=Path, default=DEFAULT_THERMAL_ORTHO)
    parser.add_argument("--grid-step", type=int, default=16)
    parser.add_argument("--planimetric-resolution-m", type=float,
                        default=PLANIMETRIC_RESOLUTION_M)
    parser.add_argument("--planimetric-tile-m", type=float, default=PLANIMETRIC_TILE_M)
    parser.add_argument("--planimetric-step-m", type=float, default=PLANIMETRIC_STEP_M)
    parser.add_argument("--planimetric-field-max-distance-m", type=float,
                        default=PLANIMETRIC_FIELD_MAX_DISTANCE_M)
    parser.add_argument("--planimetric-workers", type=int, default=PLANIMETRIC_WORKERS)
    parser.add_argument("--regularized-kernel-m", type=float, default=None)
    parser.add_argument("--regularized-ridge", type=float, default=0.1)
    parser.add_argument("--level", choices=("basic", "extended"), default="extended",
                        help="diagnostic depth (default: extended)")
    parser.add_argument("--out", type=Path, required=True,
                        help="quality report JSON path")
    args = parser.parse_args(argv)

    result_dir = args.result_dir.resolve()
    world_path = (args.world_model.resolve() if args.world_model
                  else _world_model_path(result_dir))
    world = load_json(world_path)
    out = args.out.resolve()
    run_quality_report(QualityReportInputs(
        world=world,
        planimetric=PlanimetricInputs(
            visible_dsm=args.visible_dsm.resolve(),
            thermal_dsm=args.thermal_dsm.resolve(),
            visible_world=world,
            resolution_m=args.planimetric_resolution_m,
            tile_m=args.planimetric_tile_m,
            step_m=args.planimetric_step_m,
            field_max_distance_m=args.planimetric_field_max_distance_m,
            warp_threads=args.planimetric_workers,
            ecc_workers=args.planimetric_workers,
            regularized_kernel_m=args.regularized_kernel_m,
            regularized_ridge=args.regularized_ridge,
        ),
        visible_ortho=args.visible_ortho.resolve(),
        thermal_ortho=args.thermal_ortho.resolve(),
        output_json=out,
        level=args.level,
        grid_step=args.grid_step,
    ))
    print(json.dumps({"quality_json": str(out), "level": args.level}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
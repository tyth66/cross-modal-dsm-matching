# Visible–thermal DSM planimetric registration

Planimetrically register a thermal DSM to a visible DSM with masked ECC
candidate matching and a continuous displacement field.

## Status

- **Production:** two-stage estimator with hard delivery gates, panel
  mapping and conservative delivery. This is the only supported entry.

## Production API

```python
import json
from registration_algorithms.application import (
    PlanimetricInputs, estimate_planimetric,
)

world = json.load(open("world_model.json"))
result = estimate_planimetric(PlanimetricInputs(
    visible_dsm="visible_dsm.tif",
    thermal_dsm="thermal_dsm.tif",
    visible_world=world,
))
```

For the full panel-mapping pipeline, use `run_final_pipeline`.
Production coverage uses valid elevations in the native thermal DSM. A panel is covered when any of its five original sample positions
has a valid value. The projected coordinates still use the thermal orthophoto
pixel frame.

`MappingInputs.grid_mode` controls the in-memory grid payload:

- `full`: all mapping arrays (default, diagnostics);
- `compact`: core coordinates and validity arrays;
- `summary`: no full grid arrays; the delivered payload uses scalar grid
  statistics only.

The production final pipeline uses `summary` because the JSON payload does not
read the grid arrays.

### Risk modes and quality records

- The production observation risk model is A0 mixture: peak scatter about the
  softmax(50·cc)-weighted mean, mapped to EN by `B = diag(r, -r)`, plus a
  `sigma0 = 0.05 m` floor. It is the only risk implementation.
- Structurally reranked tiles take the selected candidate's normalized
  inverse-Hessian covariance instead of the mixture scatter.
- Both orthos are required inputs: native-ortho structure rerank is the only
  candidate-selection path, and there is no skip/fallback branch. Tiles the
  reranker does not confirm keep their DSM peak.

The production CLI uses the 2% area target with no fixed tile cap by
default; `--planimetric-tile-m` is an optional upper bound (run296 = 41.8 m).

Both CLIs cap the GDAL block cache at 128 MB (`GDAL_CACHEMAX`, override via the
same environment variable) and run structure rerank on `--planimetric-workers`
threads; the delivered JSON is bit-identical to the serial path.

The summary grid is capped at ~120k samples (`--grid-step` is a floor; the
effective value is reported as `grid_step_px`), which only changes the summary
statistics, not panel coordinates. The payload is streamed panel by panel.

Tile matching runs on forked worker processes (`--planimetric-workers`, 16 is
faster than 8 on a 32-core host); the masked-ECC FFT pads to `size + max_shift`
instead of `2 * size`. Both leave the delivered panels within 1.2e-7 px of the
serial result and keep the structure counts identical.

```bash
python3 tools/run_3d_residual_mapping_pipeline.py --result-dir <run> \
  --visible-dsm ... --thermal-dsm ... --visible-ortho ... --thermal-ortho ...

# standalone diagnostic report (re-runs the same stages, writes only the report)
python3 tools/run_dsm_quality_report.py --result-dir <run> --level extended \
  --out quality.json --visible-dsm ... --thermal-dsm ... \
  --visible-ortho ... --thermal-ortho ...
```

The quality report is a **separate entry point**: the mapping pipeline never
computes or writes diagnostics. Run `tools/run_dsm_quality_report.py` with the
same inputs (`--level basic|extended --out report.json`); it re-runs the
deterministic planimetric + mapping stages and writes only the report. The
report carries `matching`, `observation`, `solver`, `field`, `boundary`,
`mapping` and `performance` sections. `basic`
records the candidate evidence, support/coverage states, component-center
Jacobian and boundary correction. `extended` additionally records the normal
spectrum, whitened-design singular values, `d_eff = sum(sigma^2/(sigma^2+ridge))`
(conditional on fixed weights and fitted similarity), conditional noise gain,
a sampled Jacobian grid and three spatial holdouts (quadrant, footprint-isolated
and lattice-parity sparse) with an M0/M1/M2 ablation. Diagnostics never change
admission, coverage or coordinates; the diagnostic entry fails loudly and never
touches a delivered mapping.

The GLS matrix construction, 2x2 direction precision, solve and numerical
diagnostics live in `registration_algorithms/gls.py`; the production field fit
and the audit docs use the same operator.

## Package boundary

```text
registration_algorithms/
  application/          production planimetric + panel-mapping use cases
  dsm_registration.py    shared DSM grid and raw tile observations
  masked_ecc.py          shared ECC candidate extraction
  residual_model.py      shared centered displacement field
  gls.py                 GLS-RBF solver and numerical diagnostics
  boundary_field.py      production boundary correction
  ortho_structure.py     native-ortho structure reranking
```

## Documentation

- [CURRENT_ALGORITHM.md](CURRENT_ALGORITHM.md): production algorithm.
- [ALGORITHM_MATH_MODEL.md](ALGORITHM_MATH_MODEL.md): production math.

## Tests

```bash
python3 -m pytest -q
# 135 passed (production suite)
```

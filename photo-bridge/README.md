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

- A0 uses the default `risk_model="mixture"`.
- `--risk-model a2x-r3` (API `risk_model="a2x-r3"`) delivers A2-X r=3: the
  2 m decision disk and the selected displacement are unchanged; a 3 m
  risk-only candidate pool only replaces the GLS observation precision.
  The observation operator follows the frozen r=3 artifacts: the local
  Hessian covariance is mapped to EN and the candidate scatter is evaluated
  in the search frame. The global-similarity fit, boundary correction and
  component mapping are the unchanged production code.
- `--shadow-a2x` (API `shadow_a2x=True`) delivers A0 and records the paired
  comparison under `summary.shadow_risk`. Both fields use the same admitted
  and structurally reranked displacements.

The production CLI uses the 2% area target with no fixed tile cap by
default; `--planimetric-tile-m` is an optional upper bound (run296 = 41.8 m).

```bash
# A0 (default) with basic quality report
python3 tools/run_3d_residual_mapping_pipeline.py --result-dir <run> \
  --visible-dsm ... --thermal-dsm ... --visible-ortho ... --thermal-ortho ...

# A2-X r=3 with an extended standalone quality report
python3 tools/run_3d_residual_mapping_pipeline.py --result-dir <run> \
  --risk-model a2x-r3 --quality-level extended --quality-json quality.json \
  --visible-dsm ... --thermal-dsm ... --visible-ortho ... --thermal-ortho ...
```

`summary.quality_diagnostics` carries `matching`, `observation`, `solver`,
`field`, `boundary`, `mapping` and `performance` sections. `basic` (default)
records the candidate evidence, support/coverage states, component-center
Jacobian and boundary correction. `extended` additionally records the normal
spectrum, whitened-design singular values, `d_eff = sum(sigma^2/(sigma^2+ridge))`
(conditional on fixed weights and fitted similarity), conditional noise gain,
a sampled Jacobian grid and three spatial holdouts (quadrant, footprint-isolated
and lattice-parity sparse) with an M0/M1/M2 ablation. `--quality-json`
writes the report to a separate file; the mapping payload keeps its existing
fields. Diagnostics never change admission, coverage or coordinates, and a
diagnostic failure is recorded under `quality_diagnostics.error` rather than
failing the mapping.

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
- [A2X_INTEGRATION.md](A2X_INTEGRATION.md): A2-X and quality integration.

## Tests

```bash
python3 -m pytest -q
# 135 passed (production suite)
```

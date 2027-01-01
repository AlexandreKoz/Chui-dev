# Cooling and heating module

The cooling/heating module is split into three auditable layers:

1. **Table loading** (`MetalLineCoolingTable`): loads optional metal-line cooling tables and records provenance (`source_path`, `table_label`, `row_count`).
2. **Rate lookup** (`CoolingRateProvider`): combines primordial rates, optional metal-line rates, UV background choice, and explicit self-shielding approximation.
3. **Source integration** (`CoolingSourceIntegrator`): integrates specific internal energy with bounded fractional substeps and exposes stiffness diagnostics.

## Config and provenance hooks

Physics parameters now include:
- `physics.cooling_model`
- `physics.uv_background_model`
- `physics.self_shielding_model`
- `physics.metal_line_table_path`
- `physics.temperature_floor_k`

The normalized config dump preserves these keys in stable order for restart/snapshot reproducibility.

## Assumptions

- Primordial baseline uses a compact analytic cooling/heating fit intended as a stable reference implementation, not a full collisional network.
- Metal-line contribution is optional and table-driven; missing table assets fail at load time if table cooling is requested.
- Self-shielding currently exposes `none` and `rahmati13_like` as explicit, parameterized approximations.

## Metal authority after enrichment and mixing

Cooling consumes scalar metallicity derived from authoritative gas metal mass,
not a separately mutable cached abundance. Enrichment and diffusion update the
gas authority and refresh compatibility mirrors before the next legal source or
cooling boundary. Element-resolved cooling is not inferred from scalar
`Metallicity`; `metal_species_mode=core_elements` remains rejected until a
compatible abundance/yield/cooling schema is implemented.

## Cost of a network solve (A32)

One `ThermochemistrySolver::advanceCell` reads the UVB table once, because the redshift is fixed over the interval.

Each implicit (backward Euler) step is solved by iterating with the finite-difference derivatives taken once at the
start of the substep, shared by the full step, both half steps and retries (owner decision, 31 December 2026). This
changes how the step equation is solved, not the equation, the rates, the step control or their tolerances. Because the
iteration converges linearly, it is accepted only when its last update is 10,000 times below the full Newton test; if
it stops shrinking, is shortened for positivity or does not finish, the step is solved by the full Newton iteration.
On 33,472 cell solves recorded at z = 7.4 in one probe run, the results differ from the full Newton solver by at most
7e-12 in thermal energy (relative), 3e-14 in abundance (per H) and 1.4e-7 relative for species above 1e-8 per H. That
is not a bound. The review of PR 337 found single solves from other states that differ by up to 2.3% in energy, and
whole runs that differ by up to 0.4% in a few cells. The full Newton solver shows a spread of similar size when its own
input is nudged by 1e-10, and both are equally close to a reference with a 1000 times tighter tolerance.

`ThermochemistryCellOutput` carries two diagnostic counters, `rate_evaluations` and `uv_background_lookups`; they are
not state and are not written to snapshots or restarts, so callers need no migration.

When the UV background reaches cold neutral gas, a cell takes tens to hundreds of substeps and the step cost rises with
it. The number of substeps is unchanged by this; only the cost of each is lower.

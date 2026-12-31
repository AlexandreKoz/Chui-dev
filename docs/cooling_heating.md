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

One `ThermochemistrySolver::advanceCell` reads the UVB table once, because the redshift is fixed over the interval, and
evaluates the rates at the start of an implicit step once for every step length tried from that state. Neither changes an
equation, rate or tolerance. `ThermochemistryCellOutput` carries two diagnostic counters, `rate_evaluations` and
`uv_background_lookups`; they are not state and are not written to snapshots or restarts, so callers need no migration.

When the UV background reaches cold neutral gas, a cell takes tens to hundreds of substeps and the step cost rises with
it. That cost is not removed by this.

# Unit, Hubble-convention and frame audit (2026-12-22)

Contract: [`docs/units_cosmology_provenance.md`](../units_cosmology_provenance.md). This file records what was
found, what changed and how it was tested.

## Confirmed defects

| # | Defect | Visible when | Fix |
|---|---|---|---|
| F1 | Config box, softening, zoom geometry and neutrino wavenumber scale held in Mpc or kpc were used as code lengths | `length_unit` other than `mpc` | one conversion: `core::boxSizeCode`, `comovingMpcToCode`, `comovingKpcToCode` |
| F2 | `cosmo_cube` and `zoom_in` accepted `coordinate_frame = physical` although all their state is comoving | always contradictory | `ConfigError` |
| F3 | AMR ghost filling failed to wrap a patch onto its own periodic image | one patch spans the box | periodic self-image in `amr_ghost_fill.cpp` |
| F4 | Star-formation gradients were undefined (0/0) for a neighbour half a box away | two cells per axis | degenerate offset handled |
| F5 | Legacy Schmidt star formation, and its snapshot SFR, compared **comoving** density and cell size with physical thresholds; the timestep limiter already used physical ones | a != 1 (threshold wrong by a^3) | `physicalDensityCode`, `physicalCellScaleCode` |
| F6 | External gas ICs entered the first timestep with zero pressure, sound speed and temperature | first step; aborted two-rank runs | derived fields refreshed at startup |
| F7 | New stars and seeded black holes had a zero softening lane when a per-species softening was set; the timestep criterion then used its 1e-12 floor (force softening was right) | after the first birth | `workflows::assignSpeciesSoftening` |
| F8 | `global_step_max_retries > 0` aborted at step 1 unless a gas-free hierarchical force endpoint existed | gas runs and `hierarchical_max_rung = 0`, so all MHD decks | capture only when an endpoint exists; journal bytes enter the memory baseline |

F3, F4 and F6 to F8 are not unit errors. The equivalent-run tests exposed them, and they affect Mpc runs too.
F8 is a partial fix; see Open items.

## Checked, no defect found

"Run" means a paired mpc/kpc simulation or fixture; "source" means code inspection only.

| Area | Basis |
|---|---|
| Config versus IC header box: both reduced to comoving, h-free Mpc | run |
| Bridge IC exponents and frame, including density (h^2, a^3) | run |
| Gravity and TreePM, periodic; focused zoom correction; isolated | run |
| Hydro, single-level AMR leaves; two-rank decomposition | run |
| Ideal MHD interval and CFL at a = 0.1 | run (production bridge) |
| Grey radiation with constant opacity | run |
| Snapshot and restart round trip | run |
| `P(k)` value, k bins and fundamental mode | run |
| Cooling, thermochemistry, effective ISM, adaptive star formation, dust, SGS, metal diffusion, black holes and AGN: density / a^3 and lengths x a | source |
| Ionizing radiation, neutrinos, observables, halo finder lengths | source |
| Refined multi-level AMR and regrid | source |

## Regression evidence

`tests/integration/test_unit_frame_invariance.cpp` writes one IC in comoving kpc/h, 1e10 Msun/h and
`v / sqrt(a)` at h = 0.674, a = 0.1. It runs four steps with `length_unit = mpc` and again with `kpc`, and compares
every particle and cell in physical units against a bound of 1e-10.

| ctest name (`integration_unit_frame_invariance_...`) | Largest relative difference |
|---|---|
| `dmo` | 8.2e-16 |
| `gas` | 6.6e-14 |
| `star_formation` | 2.1e-13 |
| `radiation` | 2.9e-12 |
| `zoom` | 6.1e-14 |
| `isolated` (a = 1) | 4.7e-14 |

- Each variant also requires that a run stopped after two steps and restarted equals the uninterrupted one
  digest for digest, and that snapshot header and particles return the same state.
- `dmo_mpi_two_rank` and `gas_mpi_two_rank` repeat this on two ranks.
- `conventions` imports a comoving-frame and a physical-frame IC and compares them with the analytic state. It also
  requires refusal of a header box with h missing, h applied twice, a applied to the config, or the wrong frame.
- The star-formation threshold lies between the comoving and the physical gas density, so stars form only if
  `rho_com / a^3` is used.
- `integration_mhd_production_lifecycle` compares a magnetized interval at a = 0.1 to 1e-12.
- `integration_config_examples` pins the three CHUI-AREPO comparison decks: box exactly 14.761890702961235 code
  lengths (10 comoving Mpc/h at h = 0.67742), softening and bridge exponents unchanged.
- `unit_config_parser`: conversions, refusal of `/h` units, refusal of physical-frame cosmological modes.

No tolerance of an existing test was changed.

## Backward compatibility

- `length_unit = mpc`: box and softening code values are bitwise unchanged. The CHUI-AREPO comparison decks are Mpc,
  comoving and without star formation, so F1, F2, F5 and F7 do not touch them. A deck with external gas changes from
  its first step (F6).
- Other length units: results change. Do not resume restarts written by the earlier code with
  `length_unit = kpc`.
- `legacy_schmidt_threshold` at a != 1 changes, including `configs/cosmo_cube/cube_mhd_ref_v01.param.txt`:
  `sf_density_threshold_code` is now a physical density.
- Runs that form stars with a per-species softening take longer timesteps than before (F7). A restart that already
  contains stars with a zero softening lane is not repaired.
- No key, snapshot field or restart field was added or renamed.

## Open items

- **Step retry.** When a step is rejected in a run without a hierarchical force endpoint (gas, or
  `hierarchical_max_rung = 0`), the gravity state cannot be rolled back; the run stops with an explicit error on all
  ranks instead of retrying.
- **Non-cubic diagnostics.** Power spectrum, FOF and the density slices use only `box_size_x`. They are wrong for a
  non-cubic box and do not refuse it.
- **Naming.** PM and TreePM option fields named `*_mpc_comoving` hold code lengths. The values are right; the names
  mislead.
- **Absolute floors.** Some internal floors (for example 1e-12 and 1e-14) are absolute code values and so are not
  unit-invariant.
- The original CHUI-AREPO runs were not repeated: their IC files are not in the repository.

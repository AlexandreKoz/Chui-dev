# Units, cosmology, constants, and provenance

## Scope

This module centralizes foundational helpers shared by gravity, hydro, and I/O:

- Physical constants in one authoritative header.
- Unit-system conversions between code units and SI/CGS.
- LambdaCDM background helpers (`H(a)`, `rho_crit(a)`).
- Comoving/proper conversion utilities.
- Provenance serialization for run outputs.

## Assumptions

- `hubble_param` follows the standard `H0 = h * 100 km/s/Mpc` convention.
- Provenance records are authored by rank zero (`author_rank = 0`) and non-zero ranks skip file writes.
- Current hardware summary uses `std::thread::hardware_concurrency` as a portable baseline.
- Config hashes are deterministic FNV-1a over normalized config text.

## File format

Provenance is written to `provenance.meta.txt` in `key=value` lines with stable field order.
This format is intentionally lightweight and dependency-free for early pipeline bring-up.

## Unit, Hubble and frame contract

Three conversions exist. They are independent: none implies another, and each is applied exactly once, at a
boundary named below. **Removing h does not make a comoving length physical.**

| Conversion | Equation | Depends on |
|---|---|---|
| Hubble convention | `L[Mpc] = x[Mpc/h] / h` | `h = H0 / (100 km/s/Mpc)`, a constant of the cosmology; never `H(a)` |
| Frame | `L_phys = a L_com`, `a = 1/(1+z)` | the epoch only |
| Code normalization | `L_code = L_SI / length_si_per_code` | `units.length_unit` only (1 Mpc = 1000 kpc) |

At h = 0.674 and z = 9, 50 comoving Mpc/h = 74.184 comoving Mpc = 74,184 comoving kpc = 7.4184 physical Mpc.

### One representation per boundary

| Place | Lengths | Hubble | Frame |
|---|---|---|---|
| Config text (`cosmology.box_size*`, `numerics.gravity_softening*`) | explicit `mpc` or `kpc`; bare numbers use `units.length_unit` | h-free; `mpc/h` and `kpc/h` are rejected | comoving |
| Config text (`mode.zoom_region_*`, `mode.zoom_contamination_radius`) | bare numbers, always Mpc | h-free | comoving |
| Typed config (`*_mpc_comoving`, `*_kpc_comoving`) | Mpc or kpc, as named | h-free | comoving |
| Runtime state, solvers, restart files | code units | h-free | comoving in cosmological runs |
| External IC | declared by the bridge or manifest | declared | declared |
| Snapshot, AREPO/GADGET dialect (default when `coordinate_frame = comoving`) | code units | lengths and masses x h | comoving |
| Snapshot, `chui_native` dialect (default when `physical`) | code units | h-free | as run |

A typed-config length becomes a code length only through `core::boxSizeCode`, `core::comovingMpcToCode` or
`core::comovingKpcToCode`. Using a `*_mpc_comoving` value directly as a code length is a defect; it is
invisible with `length_unit = mpc`. Isolated runs have a = 1, where the two frames coincide.
`cosmo_cube` and `zoom_in` require `coordinate_frame = comoving` and refuse `physical`.

### Derived quantities

With `s` = new code length value / old value (1000 from Mpc to kpc) at fixed mass and velocity units:

| Quantity | Frame | Snapshot factor (AREPO dialect) | Code-value scaling |
|---|---|---|---|
| length, softening | `L_phys = a L_com` | h | s |
| wavenumber | `k_phys = k_com / a` | none (diagnostics are in `1/L_code`) | 1/s |
| volume, `P(k)` | `V_phys = a^3 V_com` | none (`P(k)` is in `L_code^3`) | s^3 |
| mass | - | h | 1 |
| density | `rho_phys = rho_com / a^3` | h^-2 | s^-3 |
| pressure | `P_phys = P_com / a^3` | h^-2 | s^-3 |
| specific internal energy | - | 1 | 1 |
| peculiar velocity | - | stored as `v / sqrt(a)` | 1 |
| time | - | - | s |
| comoving magnetic field (`B_phys = B_com / a^2`) | labelled code-comoving | none | s^(-3/2) |

`k[h/Mpc] = k_code / (h L_code[Mpc])` and `P[(Mpc/h)^3] = P_code (h L_code[Mpc])^3`.

Two decks that differ only in `length_unit` describe the same run only if every key documented in code units
(`*_code`, including `hydro_*_floor_code`, `sf_*_code`, `t_code_*`, `initial_field_*`) is rescaled by the last
column. Those keys are not converted automatically.

Any physical threshold or timescale (star formation, free-fall, cooling, chemistry, feedback) uses
`rho_phys` and `L_phys`; gravity, hydro and mesh geometry stay comoving with explicit factors of a.

Audit record and evidence: [`repair/unit_frame_contract_20261222.md`](repair/unit_frame_contract_20261222.md).

# Configuration reference

CosmoSim uses a GADGET/AREPO-style `.param.txt` workflow and normalizes it into a typed, validated `SimulationConfig` before execution. `.param.txt` is the authoritative simulation-input format for runtime decks, examples, release profiles, and test fixtures. YAML and JSON are not accepted alternative simulation-input formats; JSON remains appropriate for generated provenance, manifests, counters, profiles, and capability reports. See `docs/architecture/adr_param_txt_configuration_format.md`.

Authoritative structures: `include/cosmosim/core/config.hpp` and `src/core/config.cpp`.

## CLI runtime entry point

The shipped executable is now a real config-driven runtime application:

```bash
cosmosim_harness <config.param.txt>
```

That path:

- loads the config via `loadFrozenConfigFromFile(...)`
- validates the typed runtime contract
- constructs the reference workflow
- runs the live scheduler-driven execution path
- writes runtime artifacts into the config-driven run directory

The concrete run directory is:

```text
<output.output_directory>/<output.run_name>
```

## Parsing model

- Input supports `key=value` and `key value` forms.
- Comments: `#`, `;`, `//`.
- Sections (for example `[physics]`) prefix unqualified keys (`cooling_model` becomes `physics.cooling_model`).
- Unknown keys fail by default; compatibility opt-out is explicit (`compatibility.allow_unknown_keys=true`).

## Reproducibility invariants

- Config is normalized to canonical text.
- Every finite double-valued normalized field uses a shortest round-trip-safe decimal representation; reparsing `normalized_config.param.txt` therefore preserves the frozen binary value rather than a display-rounded approximation.
- Canonical text is hashed (stable FNV-1a) for provenance.
- The normalized config snapshot is written to `normalized_config.param.txt` inside the run directory once config loading succeeds.
- Stable naming constraints apply to `output.output_stem`, `output.restart_stem`, and diagnostics/halo stems.
- Mode policy is validated before runtime (`mode.mode`, boundary selection, zoom requirements).

## External strings vs internal typed contract

- User-facing param files remain string-based (`gravity_solver=treepm`, `fb_mode=momentum`, etc.).
- During freeze, policy-like values are converted to enums in `core::SimulationConfig`:
  - `units.coordinate_frame` -> `core::CoordinateFrame`
  - `numerics.gravity_solver` / `numerics.hydro_solver` -> `core::GravitySolver` / `core::HydroSolver`
  - `mode.hydro_boundary` / `mode.gravity_boundary` -> `core::ModeHydroBoundary` / `core::ModeGravityBoundary`
  - `physics.fb_mode` / `physics.fb_variant` -> `core::FeedbackMode` / `core::FeedbackVariant`
  - `physics.uv_background_model` / `physics.self_shielding_model` / `physics.cooling_model` -> `core::UvBackgroundModel` / `core::SelfShieldingModel` / `core::CoolingModel`
- Free-form strings remain strings only where the value is path-like, label-like, or intentionally open-ended (`ic_file`, output stems, table paths, `reionization_model`).

## Central key registry

- `src/core/config.cpp` contains a single authoritative key registry that records canonical keys and defaults.
- The same source file also defines deprecated alias mappings.
- Unknown-key checks and alias translation both use this registry path during freeze.

## Key groups

## `schema_version`

- `schema_version` (int, required to be `1` in this build)

## `[mode]`

- `mode` (`cosmo_cube`, `zoom_in`, `isolated_galaxy`, `isolated_cluster`)
- `ic_file`
- `ic_convention` (`generated`, `chui_canonical_v1`, `gadget_arepo_bridge_v1`, `manifest_v1`)
- `ic_manifest_file` (required for `manifest_v1`)
- `ic_chunk_particle_count` (positive bounded HDF5 read chunk; default `65536`)
- `ic_staging_particle_count` (positive bounded MPI routing/validation staging limit; default `65536`)
- `ic_part_type2_policy`, `ic_part_type3_policy` (`reject`, `dark_matter`, `star`, `black_hole`, `tracer`)
- missing-field policy keys: `ic_gas_internal_energy_policy`,
  `ic_gas_density_policy`, `ic_star_formation_time_policy`,
  `ic_star_initial_mass_policy`, `ic_star_metallicity_policy`, and
  `ic_bh_mdot_policy`
- missing-field policy values: `reject`, `reconstruct`, `use_config_value`,
  `dialect_defined_default`, `preserve_unavailable`; this build rejects
  `reconstruct` and `preserve_unavailable` until their scientific storage paths
  exist
- configured-value companions: `ic_gas_internal_energy_value_code`,
  `ic_gas_density_value_code`, `ic_star_formation_time_value`,
  `ic_star_initial_mass_value_code`, `ic_star_metallicity_value`, and
  `ic_bh_mdot_value_code`
- `zoom_high_res_region` (bool)
- `zoom_region_file` (required when `zoom_high_res_region=true`)
- `zoom_long_range_strategy` (`disabled`, `global_coarse_plus_focused_highres_correction`)
- `zoom_region_center_x`, `zoom_region_center_y`, `zoom_region_center_z` (comoving Mpc)
- `zoom_region_radius` (comoving Mpc; required `>0` when `zoom_high_res_region=true`)
- `zoom_focused_pm_grid_nx`, `zoom_focused_pm_grid_ny`, `zoom_focused_pm_grid_nz` (required when focused correction is enabled)
- `zoom_contamination_radius` (comoving Mpc; defaults to `zoom_region_radius` when `<=0`)
- `hydro_boundary` (`auto`, `periodic`, `open`, `reflective`)
- `gravity_boundary` (`auto`, `periodic`, `isolated_monopole`)
  - `isolated_monopole` activates non-periodic/open PM long-range gravity.
    Single-rank execution is the normal path. Multi-rank execution is accepted
    only by the bounded root gather/solve/scatter compatibility route governed
    by `parallel.isolated_pm_root_workspace_limit_bytes`; it is not a scalable
    distributed-open-PM claim.

### Initial-condition convention contract

External initial conditions are never selected by filename alone. The typed
`mode.ic_convention` value owns the scientific interpretation:

- `generated`: requires `mode.ic_file=generated` and uses the in-repository generator.
- `chui_canonical_v1`: reads an IC already expressed in the canonical CHUÍ v1 units,
  frame, velocity, species, and provenance contract.
- `gadget_arepo_bridge_v1`: requires a complete direct-bridge scientific
  convention. The source length, mass, and velocity SI scales, coordinate frame,
  velocity convention, and all length/mass/velocity h and scale-factor exponents
  are mandatory. There are no kpc/Msun/km/s or frame defaults. Standard
  GADGET/AREPO cosmological snapshot velocities must declare
  `gadget_arepo_stored_peculiar`, which applies
  `v_peculiar = v_stored * sqrt(a)`. The legacy/custom
  `sqrt_a_scaled_peculiar` convention is intentionally distinct and retains its
  existing inverse-`sqrt(a)` import semantic.
- `manifest_v1`: loads the strict versioned audit manifest named by
  `mode.ic_manifest_file`; relative source paths are resolved from the manifest.
  `mode.ic_file` is not required. If it is supplied, it is only a compatibility
  consistency check and must resolve to the same first source member or runtime
  startup fails as a conflicting authority. Source order, hashes, field
  contracts, species policy, and missing-field policy/value pairs are owned by
  the manifest; direct-bridge policy keys are not duplicate scientific
  authorities in this mode.

An external `mode.ic_file` without an explicitly written `mode.ic_convention`
fails validation. This prevents the runtime from guessing h scaling, coordinate
frame, scale-factor powers, velocity convention, or species policy. The normalized
configuration records the resolved convention, manifest path, chunk/staging limits,
and Type2/Type3 policies.

Example direct bridge import:

```ini
[mode]
mode = cosmo_cube
ic_file = ../ics/cube.0.hdf5
ic_convention = gadget_arepo_bridge_v1
ic_chunk_particle_count = 65536
ic_staging_particle_count = 65536
ic_part_type2_policy = reject
ic_part_type3_policy = reject
ic_bridge_source_length_unit_to_si = 3.0856775814913673e22
ic_bridge_source_mass_unit_to_si = 1.98847e30
ic_bridge_source_velocity_unit_to_si = 1000
ic_bridge_coordinate_frame = comoving
ic_bridge_velocity_convention = gadget_arepo_stored_peculiar
ic_bridge_length_hubble_exponent = -1
ic_bridge_length_scale_factor_exponent = 0
ic_bridge_mass_hubble_exponent = -1
ic_bridge_mass_scale_factor_exponent = 0
ic_bridge_velocity_hubble_exponent = 0
ic_bridge_velocity_scale_factor_exponent = 0
```


Missing physical fields fail closed by default. Gas `InternalEnergy` and
`Density`, stellar formation time/initial mass/metallicity, and black-hole
`BH_Mdot` are imported only when present or when an explicit typed policy is
selected. Every non-reject resolution is recorded in normalized configuration,
the IC manifest, runtime provenance, and conversion diagnostics. Negative
stellar formation times are diagnosed as unsupported AREPO wind particles
rather than reinterpreted as ordinary stars.

Direct-bridge values are part of the normalized configuration and provenance hash.
Accepted coordinate frames are `comoving` and `physical`. Accepted velocity
conventions are `physical_peculiar`, `sqrt_a_scaled_peculiar`, and
`comoving_coordinate_rate`. Unit scales must be finite and positive; all six
h/a exponents must be finite. Omitting any member of the contract is a
configuration error before HDF5 is opened.

Example manifest-driven import:

```ini
[mode]
mode = cosmo_cube
ic_file = ../ics/cube.0.hdf5
ic_convention = manifest_v1
ic_manifest_file = ../ics/cube.ic_manifest.json
```

## `[cosmology]`

- `omega_matter`, `omega_lambda`, `omega_baryon`
- `hubble_param`, `sigma8`, `scalar_index_ns`

The production `.param.txt` cosmology is currently a flat, radiation-free
matter-plus-Lambda model. Validation therefore requires
`omega_matter + omega_lambda = 1` within `1e-10`. This makes the configured
`hubble_param` the actual present-day Hubble constant, i.e. `H(a=1) = H0`.
Einstein-de Sitter (`omega_matter=1`, `omega_lambda=0`) is accepted.
- canonical axis-aware box lengths:
  - `box_size_x`, `box_size_y`, `box_size_z` (recommended; normalized output always emits these keys)
- backward-compatible scalar input:
  - `box_size` / `box_size_mpc_comoving` (legacy alias; when provided alone it maps to `box_size_x=y=z`)

## `[numerics]`

- `t_code_begin`, `t_code_end`
- `a_begin`, `a_end`, `z_begin`, `z_end`, `t_phys_begin`, `t_phys_end`, `integrator_time_variable`
- `max_global_steps`, `hierarchical_max_rung`, `amr_max_level`
  - `hierarchical_max_rung=0` retains the default global KDK path.
    Values `1..12` explicitly select source-implemented, unqualified DMO block
    KDK in `cosmo_cube`. Gas, stars, black holes, tracers, and enabled source
    physics are rejected. Bins are fixed inside each coarse block; code-time
    output events and cosmological limits clip the coarse interval. See the
    P6 operator and restart contract in `docs/time_integration.md`.
- `gravity_softening` / `gravity_softening_kpc_comoving`
- `gravity_softening_gas_cell_factor` (default `0`, off): gas softening follows the cell size, `factor * r_cell` with `r_cell = (3V/4π)^(1/3)` (comoving), as in AREPO; IllustrisTNG uses 2.5. `gravity_softening_gas` is the floor. The value is capped at the certified TreePM envelope `0.20 r_s`, so cells wider than about `0.13 r_s` (for factor 2.5) get the cap instead of the AREPO value. It sets both the gas force softening and the gas gravity time-step limit. A positive value is written to the normalized config; restarts require the same value.
  - the production gravity timestep combines this comoving length with
    comoving-coordinate acceleration `|A|/a^3`, not directly with scale-free
    TreePM `|A|` or the peculiar-velocity response `|A|/a^2`; after step commit
    it evaluates `dt_grav=eta sqrt(a^3 epsilon_com/|A|)`.
- `gravity_solver`, `hydro_solver`
- `hydro_active_batch_max_cells` (uint64, default `0`)
  - `0` selects the deterministic automatic ceiling (`16384` cells per active batch)
    before runtime headroom is considered.
  - a positive value caps the active hydro reconstruction/Riemann batch directly.
  - the existing process `MemoryGovernor` may only reduce this cap from current
    headroom; it does not create a second hydro memory authority or adaptive AIMD
    controller. The selected batch is aligned to eight cells when headroom permits.
- Hydro numerical-method selectors (CHUI Part 1; equations and compatibility
  matrix in `docs/hydro_numerics.md`). Defaults reproduce the historical
  PLM/MC/MUSCL-Hancock/HLLC path apart from the documented F1/F3 bug fixes.
  - `hydro_reconstruction` (`piecewise_constant` | `piecewise_linear` |
    `piecewise_parabolic`, default `piecewise_linear`). PPM needs a 3-cell
    stencil per side; near non-periodic patch boundaries it reduces to PLM and
    the reduction is counted (`stencil_degradation_count`).
  - `hydro_slope_limiter` (`minmod` | `mc` | `van_leer`, default `mc`). Used by
    PLM and by the PPM interface slopes/flattening fallback.
  - `hydro_integration_scheme` (`muscl_hancock` | `ctu`, default
    `muscl_hancock`). `ctu` is the simplified 3D corner-transport-upwind variant
    (2 Riemann solves per face). It is stable for Courant <= 1/2 in 3D; the
    runtime hydro CFL coefficient is 0.4.
  - `hydro_riemann_solver` (`hllc` | `hlle`, default `hllc`). HLLC falls back to
    HLLE (Einfeldt bounds) for degenerate/inadmissible star states.
  - `hydro_dual_energy` (`off` | `thermal_fraction`, default `off`) and
    `hydro_dual_energy_eta` (double in (0, 1), default `1.0e-3`). With
    `thermal_fraction`, cells whose conservative thermal energy is below
    `eta` of the total energy take their thermal state from an auxiliary
    internal-energy lane initialized from the canonical `e`; the solver never
    overwrites `E`, and the resulting non-conservative thermal correction is
    ledgered in `dual_energy_sync_delta` (`docs/hydro_numerics.md` section 7).
  - `hydro_dual_energy_neighbor_eta` (double in [0, 1), default `3.0e-3`, `0`
    disables). With dual energy on, `E - K` must also reach this fraction of
    the largest total energy density of the cell and its face neighbours.
    Results differ from earlier versions. A checkpoint written before this key
    existed resumes when dual energy is off, or with the key set to `0`.
  - Validation is fail-closed: unknown enum spellings and eta outside (0, 1)
    are rejected. All six keys appear in the normalized dump, so enabling them
    changes the normalized-config hash (reproducibility: intended).

Time/scale semantics (anti-ambiguity contract):

- `integrator_time_variable` is runtime authority, not descriptive metadata.
  `scale_factor` and `ln_a` make `a_begin/a_end` authoritative and derive the
  code-time interval from the configured flat FLRW background. `code_time`
  makes `t_code_begin/t_code_end` authoritative and derives the matching final
  scale factor. `physical_time` is rejected at config freeze until a complete
  production conversion path exists.
- A cosmological config that explicitly supplies contradictory scale-factor and
  code-time endpoint families fails before IC ingestion. Normalized config emits
  the resolved `a`, `z`, and code-time endpoints actually used by the runtime.
- If no time authority is explicitly named, a supplied `a_end`/`z_end` selects
  scale-factor authority; a code-time-only endpoint selects code time.
  Non-cosmological modes use code time.
- `max_global_steps` is a termination/safety cap. It does not generate the
  physical timestep. In the supported rung-zero path the accepted global step is
  the MPI minimum of active physical criteria, optional explicit test/embedding
  maximum, ordered output boundary, and authoritative run endpoint.
- Legacy `time_begin_code`/`time_end_code` and `initial_scale_factor`/`initial_redshift` are accepted only as user-input aliases.
- Committed/restart cosmological scale-factor authority is
  `IntegratorState.current_scale_factor`, while redshift remains derived
  (`z=1/a-1`). Within an in-flight step, `StepContext.timeline_step` owns stage
  epochs; post-drift hydro uses its `scale_factor_end/hubble_end_code` before
  `IntegratorState` commits.
- TreePM runtime controls (typed + normalized, no hidden workflow defaults):
  - canonical axis-aware PM grid:
    - `treepm_pm_grid_nx`, `treepm_pm_grid_ny`, `treepm_pm_grid_nz` (normalized output always emits these keys)
  - backward-compatible scalar input:
    - `treepm_pm_grid` (legacy alias; when provided alone it maps to `treepm_pm_grid_nx=ny=nz`)
  - `treepm_asmth_cells` (float, default `1.25`; split scale in mesh-cell units)
  - `treepm_rcut_cells` (finite positive float, default `6.25`; user-facing short-range cutoff control in mesh-cell units; this drives explicit residual-traversal pruning in the TreePM coupling path)
  - `treepm_tree_opening_criterion` (`geometric`, `com_distance`, or `relative_force_error`; default `com_distance`)
  - `treepm_tree_opening_theta` (finite positive float, default `0.7`; Barnes-Hut threshold and deterministic first-evaluation fallback threshold for the relative-force criterion)
  - `treepm_tree_relative_force_tolerance` (finite positive float, default `0.005`; relative-force MAC tolerance)
  - `treepm_tree_relative_force_acceleration_floor` (finite positive float in code-acceleration units, default `1e-30`; lower bound for the previous-acceleration scale used by the relative-force MAC)
  - `treepm_assignment_scheme` (`cic` or `tsc`; default `tsc`; the independent Ewald gate certifies TSC, while CIC remains available as a diagnostic/compatibility variant)
  - `treepm_enable_window_deconvolution` (bool, default `true`; applies
    scheme-aware PM transfer deconvolution for both `cic` and `tsc` on the
    periodic solver path). Isolated/open gravity requires this value to be
    explicitly `false`; typed config validation rejects `true` because that
    solver path has no periodic assignment window to deconvolve.
  - `treepm_update_cadence_steps` (int, default and currently required value
    `1`; every integrator-issued production force-refresh surface rebuilds the
    PM long-range field)
  - `treepm_allow_diagnostic_naive_dft` (bool, default `false`; explicit
    diagnostic/test override permitting the tiny-grid non-FFTW DFT backend.
    Production TreePM fails before evolution when no production FFT backend is
    available and this override is false)
  - `treepm_pm_decomposition_mode` (`slab` or `pencil`; default `slab`; `pencil` selects FFTW-MPI transposed spectral ownership while real-space particle deposition/interpolation retains x-slab ownership)
  - `treepm_tree_exchange_batch_bytes` (uint64 bytes, default `4194304`; cap for tree export/import payload chunking in distributed gravity paths)
  - `treepm_pm_exchange_batch_bytes` (uint64 bytes, default `16777216`; per-peer wire-payload high-water for distributed PM density/force routing; the implementation communicates in globally coordinated bounded rounds and does not retain TSC cell records proportional to `27 * N_local`)

TreePM split/cutoff semantics in this phase:

- `Δx = cosmology.box_size_x / numerics.treepm_pm_grid_nx`
- `Δy = cosmology.box_size_y / numerics.treepm_pm_grid_ny`
- `Δz = cosmology.box_size_z / numerics.treepm_pm_grid_nz`
- representative split spacing for TreePM scalar split controls remains
  `Δmesh = cbrt(Δx * Δy * Δz)` in this phase (pencil/isotropic split redesign deferred)
- `r_s = numerics.treepm_asmth_cells * Δmesh`
- `r_cut = numerics.treepm_rcut_cells * Δmesh`

For periodic gravity, typed validation additionally requires
`r_cut < 0.5 * min(Lx,Ly,Lz)`. The short-range residual evaluates one periodic
minimum image per source, so equality or a larger cutoff would make that
single-image traversal ambiguous. Invalid decks fail with the derived cutoff,
half-shortest-axis bound, and PM grid shape. Increase PM grid resolution or
reduce `treepm_rcut_cells`; the restriction does not apply to the isolated/open
operator.

Normalization emits the dimensionless controls exactly as provided and these are the same values consumed by runtime mapping.

Tree opening-criterion semantics are:

- `geometric`: accept an internal node when `l / r < theta`, where `l` is node width and `r` is target-to-node-COM distance.
- `com_distance` (default): tighten the Barnes-Hut test to account for the node center-to-COM offset, `(l + delta_com) / r < theta`.
- `relative_force_error`: accept when `G M l^2 <= alpha max(|a_previous|, a_floor) r^4`, using `treepm_tree_relative_force_tolerance` for `alpha`. When a finite previous-acceleration magnitude is unavailable, traversal deterministically falls back to the `com_distance` rule with `treepm_tree_opening_theta`.

All three criteria, the opening threshold, relative tolerance, and acceleration floor are typed fields in the frozen config and are emitted in normalized config text. This makes criterion selection and its numerical thresholds part of the reproducibility hash.

`treepm_update_cadence_steps` is production-restricted to `1`:

- Values other than `1` fail config validation with an explicit production-safety error.
- In default `hierarchical_max_rung=0`, every integrator-issued
  rank-coordinated force-refresh surface rebuilds PM. The optional hierarchy
  instead has explicit coarse PM endpoint surfaces; fine Tree-only solves
  perform no PM interpolation and are not PM cache-reuse calls.
- The coordinator's explicit lower-level reuse API requires a transient cache
  signature match for force epoch, force-evaluation scale factor, `G_code`,
  split scale, all three box axes, assignment scheme, boundary condition, PM
  decomposition mode, and window-deconvolution policy. A missing or
  incompatible cache makes reuse fail coherently; it is not silently converted
  into a solve. Divergent explicit refresh votes fail before PM collectives.
- Particle decomposition epoch is deliberately not part of PM compatibility:
  particles may change owner while the PM field remains owned by the same fixed
  FFT slabs. Tree packets still carry the actual workflow decomposition epoch,
  and dense-row force history is invalidated on an ownership change.
- That signature prevents accidental reuse across known solver/runtime changes,
  but it is not a long-range time predictor/interpolator for arbitrary
  multi-kick evolution.

`treepm_rcut_cells` is normalized, carried into provenance, and consumed by runtime residual traversal pruning (node-level AABB pruning + acceptance guard + pair culling beyond `r_cut`).

The certified default combines `treepm_asmth_cells=1.25` with
`treepm_rcut_cells=6.25`, so `r_cut/r_s=5`. The former `4.5`-cell cutoff and
other positive explicit values remain available for compatibility and
parameter sweeps when the periodic half-shortest-axis geometry guard is also
satisfied, but are not covered by the default Ewald certification: the
4.5-cell profile showed about nine-percent force error at the cutoff transition. Raising
the cutoff increases short-range traversal radius, pair work, and distributed
target/response volume; this is a deliberate accuracy/cost tradeoff and is part
of normalized config/provenance.
Zoom long-range strategy semantics:

- `disabled`: standard TreePM split force only.
- `global_coarse_plus_focused_highres_correction`:  
  `a_total = a_PM_global_coarse(all sources) + a_PM_zoom_correction(high-res targets) + a_tree_short_residual(all sources)`  
  where `a_PM_zoom_correction = a_PM_focused(high-res sources) - a_PM_coarse(high-res sources)` to avoid double counting while retaining global tidal content from the coarse PM solve.
  The focused correction uses the isolated/open convolution and forces window
  deconvolution off; isolated deconvolution is unsupported even when the global
  periodic PM profile enables TSC deconvolution.
`treepm_assignment_scheme` now maps directly to matched PM assignment+gather behavior:

- `cic`: 2-point/axis stencil, lower cost, stronger smoothing.
- `tsc`: 3-point/axis stencil, higher cost, smoother transfer and typically lower anisotropy.

`treepm_enable_window_deconvolution=true` deconvolves the matched deposit/gather
transfer window for the selected scheme with a safety floor in k-space and is
enabled by default for the certified periodic TSC profile. It is invalid with
an isolated/open gravity boundary. There is no silent mode-dependent override:
tracked isolated decks set the key to `false`, and user isolated decks must do
the same.
`treepm_pm_decomposition_mode`, `treepm_tree_exchange_batch_bytes`, and `treepm_pm_exchange_batch_bytes` are live
distributed runtime controls, not ignored Phase 2 placeholders. Both slab and
pencil FFTW-MPI paths are implemented; their current np1--np4 correctness
evidence remains a small-cluster validation boundary, not a large-scale
performance claim.

### `numerics.gas_gravity_work`

How the work done by gravity reaches the gas internal energy.

| Value | Meaning |
|---|---|
| `velocity_kick` (default) | The two half kicks change the velocity; the internal energy is not corrected. |
| `mass_flux` | Over each step a cell gains `W = g . D / a`, with `g` the mean of the opening and closing accelerations and `D` the sum over its faces of (mass out) times (face position minus cell position), using the mass flux of the gas update, including reflux and subcycles (Springel 2010, arXiv:0901.4107, eq. 94). The internal energy takes `W` minus the kinetic energy the half kicks added. |

- Valid for patch-based gas without MHD or the hydro shadow reference, on one MPI rank. Other combinations are
  refused. (Hydro runs do not support `hierarchical_max_rung > 0` at all.)
- Cells whose thermal energy the dual-energy switch does not take from the total energy are left alone.
- A step stops with an error if the correction would make a cell's internal energy non-positive.
- Accuracy evidence is a non-cosmological test (`integration_gas_gravity_work`): the error of the total energy is
  about ten times smaller than with `velocity_kick`, uniform and with one refinement level. The expansion factor
  follows the kick convention and has no separate energy test.
- Known limit on cold cosmological gas: on a 16^3 version of the cosmological cube at z = 24 with
  `hydro_dual_energy_eta = 0.01`, the run stops at the first step because the correction exceeds the thermal energy of
  a cold cell. The same deck runs with `hydro_dual_energy_eta = 0.1`, but there the switch skips almost every
  cell (about 15 of 4096 are corrected per step from z = 24 to 19), so the correction is nearly off at early times. Which value is right is an open choice.
- The key is written to the normalized config only when it is `mass_flux`.

## Migration notes (axis-aware TreePM geometry)

- Existing scalar configs remain valid:
  - `cosmology.box_size = L` maps to `box_size_x=box_size_y=box_size_z=L`.
  - `numerics.treepm_pm_grid = N` maps to `treepm_pm_grid_nx=ny=nz=N`.
- Mixed partial axis input is rejected:
  - either provide all three axis keys or provide the scalar compatibility key.
- Normalized config dumps now always emit canonical axis-aware keys (`box_size_{x,y,z}`, `treepm_pm_grid_n{xyz}`).

## Migration note (isolated/open window deconvolution)

The global default for `numerics.treepm_enable_window_deconvolution` remains
`true` for the periodic TSC profile. Consequently, an isolated/open deck that
omits this key inherits `true` and now fails during typed config loading with a
key-specific error. Set
`numerics.treepm_enable_window_deconvolution = false` explicitly. Runtime code
does not silently rewrite the frozen config, so normalized dumps and
reproducibility hashes continue to describe the solver policy actually used.

## Migration note (periodic cutoff geometry)

Periodic decks must satisfy
`treepm_rcut_cells * cbrt((Lx/Nx)(Ly/Ny)(Lz/Nz)) < min(Lx,Ly,Lz)/2`.
Older coarse-mesh decks that were accepted at or above this boundary now fail
during typed loading, and direct API callers are rejected again at TreePM solve
entry. Increase `treepm_pm_grid_n{x,y,z}` as appropriate or explicitly lower
`treepm_rcut_cells`; either choice changes the normalized numerical profile and
therefore requires fresh force-accuracy evidence.

## `[physics]`

Core toggles:

- `enable_cooling`, `enable_star_formation`, `enable_feedback`, `enable_stellar_evolution`

Cooling/heating:

- `reionization_model`, `uv_background_model`, `self_shielding_model`
- `cooling_model`, `metal_line_table_path`, `temperature_floor_k`

Star formation:

- `sf_density_threshold_code`, `sf_temperature_threshold_k`
- `sf_min_converging_flow_rate_code`, `sf_epsilon_ff`
- `sf_min_star_particle_mass_code`, `sf_stochastic_spawning`, `sf_random_seed`

Stellar feedback:

- `fb_mode` (`thermal`, `kinetic`, `momentum`, `thermal_kinetic_momentum`)
- `fb_variant` (`none`, `delayed_cooling`, `stochastic`)
- `fb_use_returned_mass_budget`
- `fb_epsilon_thermal`, `fb_epsilon_kinetic`, `fb_epsilon_momentum`
- `fb_sn_energy_erg_per_mass_code`, `fb_momentum_code_per_mass_code`
- `fb_neighbor_count`, `fb_delayed_cooling_time_code`
- `fb_stochastic_event_probability`, `fb_random_seed`

Stellar evolution + AGN:

- `stellar_evolution_table_path`, `stellar_evolution_hubble_time_years`
- `enable_black_hole_agn`
- `bh_seed_halo_mass_threshold_code`, `bh_seed_mass_code`, `bh_seed_max_per_cell`
- `bh_seed_model` (`none`, `halo_fof_serial` for one rank, or `halo_fof` for any rank count; seeding requires `bh_enable_seeding = true` (default `false`), `bh_engine_model = reference_v1` and `bh_seed_cadence_steps >= 1`)
- `bh_seed_core_particles` (default `32`, range 1 to 1024) and `bh_seed_core_retention` (default `0.5`, in (0, 1]). A seeded halo is remembered by this many dark matter particles nearest the seeding site; a later halo holding at least this fraction of them is not seeded again. Both defaults are provisional reference values, not calibrated ones. Reference engine only.
- `bh_alpha_bondi`, `bh_use_eddington_cap`, `bh_epsilon_r`, `bh_epsilon_f`
- `bh_feedback_coupling_efficiency`, `bh_duty_cycle_active_edd_ratio_threshold`
- `bh_proton_mass_si`, `bh_thomson_cross_section_si`, `bh_newton_g_si`, `bh_speed_of_light_si`

Tracers:

- `enable_tracers`, `tracer_track_mass`, `tracer_min_host_mass_code`

## `[output]`

- `run_name`
- `output_directory` (output root; the runtime appends `run_name` to form the concrete run directory)
- `output_stem`, `restart_stem` (stable character set only)
- `snapshot_interval_steps` (zero disables step-modulo events)
- `snapshot_interval_time_code` (zero disables code-time events; positive values are
  anchored at `numerics.time_begin_code` and steps are clipped rather than crossing them)
- `snapshot_layout` (`auto`, `single`, `aggregated`, or `sharded`; default `auto`)
  - serial output is one ordinary HDF5 science file;
  - MPI `auto`/`single` requires an MPI-enabled Parallel-HDF5 build and writes one collective `snap_NNN.hdf5` without a root gather;
  - `sharded` explicitly selects the legacy one-file-per-rank compatibility topology;
  - `aggregated` reserves a future fixed-file-count topology and currently fails closed at runtime.
- `snapshot_num_files` (default `0`, automatic; values greater than one are accepted only with `snapshot_layout = aggregated` and do not currently activate an unimplemented backend)
- `write_restarts`
- `restart_interval_steps` (default `0`: checkpoints follow snapshot events; `N > 0`: independent checkpoint cadence)
- `restart_interval_time_code` (default `0`; `T > 0`: independent code-time checkpoint cadence, combinable with `restart_interval_steps`)
- `snapshot_verification` (`full_readback` default, or `structural`)

At least one snapshot interval must be positive. Code-time cadence is part of the
normalized config and its next ordered event is restart-authoritative in restart
schema v21.

## `[analysis]`

- `enable_diagnostics`, `enable_halo_workflow`, `halo_on_the_fly`
- `diagnostics_execution_policy` (`run_health_only`, `run_health_and_light_science`, `all_including_provisional`)
- `run_health_interval_steps`, `science_light_interval_steps`, `science_heavy_interval_steps`
- `retention_bundle_count`
- `power_spectrum_mesh_n`, `power_spectrum_bin_count`, `sf_history_bin_count`, `quicklook_grid_n`
  - with the built-in FFT backend (`COSMOSIM_ENABLE_FFTW=OFF`), `power_spectrum_mesh_n` must be a power of two; the parser rejects unsupported meshes before execution;
  - FFTW-enabled builds accept FFTW-supported mesh sizes.
- `diagnostics_stem`, `halo_catalog_stem`, `merger_tree_stem`
- `halo_fof_linking_length_factor`, `halo_fof_min_group_size`
- `halo_include_gas`, `halo_include_stars`, `halo_include_black_holes`

With `enable_halo_workflow = true`, each science snapshot also writes a halo and subhalo catalogue
(`docs/halo_subhalo_merger_tree_workflow.md`). `halo_fof_min_group_size` counts dark matter particles there, and
`halo_include_* = false` leaves that species out of the catalogue.

Diagnostics maturity policy:

- `run_health_only`: only infrastructure health counters run.
- `run_health_and_light_science` (default): run-health + validated lightweight science diagnostics.
- `all_including_provisional`: also schedules scientifically provisional diagnostics. The power-spectrum estimator is computationally scalable FFT-backed; its direct DFT exists only as an explicit validation oracle.

## `[parallel]`

- `mpi_ranks_expected`, `omp_threads`, `gpu_devices`

CPU thread execution contract:

- `omp_threads = 0` selects the OpenMP runtime default when OpenMP is compiled in; positive values request an explicit team size. Builds without OpenMP reject values greater than one. Tree-gravity active-set traversal and production FFT analysis contain real OpenMP work when available.

GPU execution contract:

- `gpu_devices = 0` keeps PM execution on the host.
- `gpu_devices > 0` explicitly requests the CUDA PM path for CIC assignment/interpolation. The runtime validates that CUDA devices are visible and assigns ranks to devices round-robin across the requested device pool.
- `gpu_devices` must be `>= 0`; requesting more devices than are visible is a configuration/runtime error rather than a silent fallback.
- `deterministic_reduction`
- `decomposition_runtime_rebalance_enabled`
- `decomposition_debug_exact_ownership_audit` (default `false`): keep the routine runtime rebalance path on distributed compact SFC-cut metadata, but run the exact global ownership partition audit after a migration commit in debug/small MPI runs. This exact audit is read-only evidence and is not a production ownership authority.
- `isolated_pm_root_workspace_limit_bytes` (default `268435456`): maximum rank-0 transient workspace allowed for the current isolated/open PM root-gather path. Multi-rank isolated PM is accepted only inside this explicit small-grid budget and diagnostics must not describe it as scalable.
- `gravity_memory_budget_bytes` (default `0`, meaning unlimited): backward-compatible gravity-only preflight ceiling. CHUI-owned PM/FFT `PlanResources` arrays are now explicit known memory; only genuinely library-owned FFTW/CUDA plan/runtime allocations remain external.
- `process_memory_budget_bytes` (default `0`, meaning no total-process ceiling): authoritative composed per-rank process ceiling when set. The existing DMO preflight combines live canonical state, retained scheduler state, gravity/tree staging, PM fields, explicit FFT plan arrays, bounded PM/Tree communication, configured output/restart overlap, external reserves, and the process safety margin before large gravity staging allocations. M1B also constructs the process `MemoryGovernor` from this same ceiling for reserve-before-allocate runtime admission; zero remains unlimited while accounting/high-water stays active. This does not silently change the legacy gravity-only key and no second memory-budget configuration surface exists.
- Node-aware admission (CHUI Part 1; `docs/memory_governance.md`):
  - `node_memory_admission` (`off` | `shared_equal` | `shared_pool`, default
    `off`). `shared_pool` uses the same node limit/reserve but a node-shared
    accounting counter (ranks may use unequal amounts; the node-wide sum is
    bounded; admission under contention is not run-to-run reproducible). `off`
    preserves the historical per-process semantics exactly
    (`process_memory_budget_bytes = 0` stays unlimited). `shared_equal` derives
    the node limit as the minimum of `node_memory_budget_bytes` (if non-zero),
    the job cgroup limit, `SLURM_MEM_PER_NODE`, and physical RAM; subtracts
    `node_memory_reserve_bytes` once; and gives each co-located MPI rank
    `floor(usable / ranks_on_node)`. The per-rank governor ceiling is the
    smaller of that share and a non-zero `process_memory_budget_bytes`.
  - `node_memory_budget_bytes` (uint64, default `0` = discover) and
    `node_memory_reserve_bytes` (uint64, default `0`). Setting either while
    `node_memory_admission = off` is rejected (it would be silently ignored).
    A reserve that consumes the whole node limit is rejected.
- `process_memory_safety_reserve_bytes` (default `268435456`, 256 MiB): one shared reserve per rank for the program, library buffers and arrays too small to reserve one by one. The workflow reserves it at startup under the owner `workflow.safety_reserve`, so a `process_memory_budget_bytes` or node limit without room for it is refused there; a deck with a smaller limit must set its own value. At the end of a run the `memory.safety_reserve_check` event compares the measured peak resident memory of the process with the reservations (a warning, not a failure, when the measurement is larger). Older checkpoints without the key resume normally.
- `process_mpi_unknown_reserve_bytes`, `process_fftw_unknown_reserve_bytes`, `process_hdf5_unknown_reserve_bytes`, `process_allocator_unknown_reserve_bytes` (defaults `0`): explicit per-rank reserves for library/allocator memory CHUI cannot derive from owned container geometry. Known CHUI arrays must not be hidden in these reserves.
- `process_output_restart_overlap_bytes` (default `0`): explicit owned I/O/restart staging allowance that may overlap the resident DMO+gravity state. IC import staging is excluded from the gravity-phase peak because importer ownership ends before the production integrator takes over the canonical state.
- `process_memory_safety_margin_fraction` (default `0`, range `[0,1]`): multiplicative margin applied after known owned bytes plus external reserves. The M1B governor applies the same multiplicative/ceiling rule to reconciled runtime demand so preflight and runtime admission use compatible policy arithmetic. Swap and host overcommit are not part of this budget.
- `zoom_high_res_allgather_limit_bytes` (default `268435456`): maximum transient four-field high-resolution source payload allowed for the current focused zoom PM correction all-gather. Exceeding it fails before allocation/communication.

Distributed-memory determinism contract (infrastructure scope):

- `mpi_ranks_expected` must match across all ranks for a valid distributed run contract.
- `deterministic_reduction=true` means rank-local contributions are compared against a rank-ordered deterministic reference sum in tests and smoke paths.
- `deterministic_reduction=false` is allowed only when reduction error is evaluated explicitly against a documented policy mode in code/tests.
- With `deterministic_reduction=true` (the default), runtime rebalance ignores wall-clock and GPU kernel times, so `decomposition_measured_wall_ms_weight` has no effect and load balance follows work counters, memory and positions. With `false`, timing counts and two runs of one deck need not agree bit for bit.
- The normalized frozen config hash (`provenance.config_hash_hex`) is computed over the normalized config text itself and must match both the stored normalized-config hash field and the provenance hash field in continuation artifacts.

## `[units]`

- `length_unit`, `mass_unit`, `velocity_unit`, `coordinate_frame`

`length_unit` sets the code length and the unit of bare box and softening numbers. `cosmology.box_size*` and
`numerics.gravity_softening*` are comoving, h-free lengths; the runtime converts them to code units, so a deck gives
the same physical box with `mpc` and `kpc`. `mpc/h` and `kpc/h` are rejected: divide by h yourself. Zoom-region
keys are bare comoving Mpc whatever `length_unit` is. Keys ending in `_code` are never converted.
`coordinate_frame = physical` is refused in `cosmo_cube` and `zoom_in`. Full contract and scaling table:
[`units_cosmology_provenance.md`](units_cosmology_provenance.md).

Migration (2026-12-22): decks with `length_unit = kpc` previously used the Mpc number of the box as a code length
and now get the configured box. Do not resume their old restarts. With
`star_formation_model = legacy_schmidt_threshold`, `sf_density_threshold_code` is a physical density
(`rho_com / a^3`); results change where a != 1.

The three unit strings define one `core::UnitSystem` and its derived code-time
unit `T_code=L_code/V_code`. Production gravity derives

```text
G_code = G_SI * M_SI_per_code * T_SI_per_code^2 / L_SI_per_code^3
```

through `core::newtonGravitationalConstantCode(...)`; it does not assume
`G_code=1`. PM and the TreePM residual receive the same value. The normalized
unit strings and config hash remain reproducibility authority; the derived
value is also reported in the `gravity.treepm_setup` operational event. This is
an additive public helper, not a new config key or snapshot/restart schema
field.

## `[compatibility]`

- `allow_unknown_keys`

## Example configs

Canonical examples are in `configs/`:

- `minimal_cosmosim.param.txt`
- `cosmo_cube.param.txt`
- `zoom_in.param.txt`
- `isolated_galaxy.param.txt`
- `isolated_cluster.param.txt`
- `cooling_relaxation.param.txt`
- `configs/release/release_smoke_*.param.txt`


## Campaign B supplied-manifest authority

For `mode.ic_convention = manifest_v1`, `mode.ic_manifest_file` is the only
required source authority. `mode.ic_file` is optional and, when present, must
resolve to the same first source member. The validated manifest controls source
order, dialect, hashes, schema aliases, conversions, missing-field contracts and
replacement values, and species policy. Runtime configuration does not reapply
parallel scientific policies over the manifest.

The equivalent C++ APIs follow the same rule: any non-null supplied manifest is
validated or rejected; an incomplete manifest never falls back to source
discovery or live configuration. Distributed canonical manifests select
canonical inspection and therefore require a valid embedded/sidecar/marker
bundle.

## Campaign B capability and source-handoff status

No user configuration key or scientific ingestion policy changed in the final
source-package repair. Supplied-manifest authority and canonical bundle
validation remain as documented above.

Release packaging is now a build-validating source-distribution gate:

```bash
bash scripts/ci/package_source_zip.sh /absolute/path/to/source.zip archive_root
```

The command fails unless the actual source tree, staged tree, and extracted
archive are free of ADS/generated artifacts; required source sentinels exist;
staged and extracted file inventories and hashes match; and the extracted copy
configures with `cpu-only-debug` and builds `cosmosim_core` plus
`cosmosim_harness`.

This packaging closure does not promote distributed runtime capability. With
MPI/HDF5 enabled, `distributed_ic_import` remains `provisional` until the real
np1/np2/np4 and fault-injection acceptance matrix passes on a host with a
working MPI C++ toolchain.

## Adaptive bound–Jeans star formation

`physics.star_formation_model` is typed and accepts `legacy_schmidt_threshold` or `adaptive_bound_jeans`. Existing configurations without an explicit selector retain the legacy default; new reference profiles must select the adaptive model explicitly.

Adaptive keys:

- `sf_epsilon_ff`: local collapse efficiency; the reference profile uses `1.0` only after bound/Jeans/convergence filtering.
- `sf_bound_alpha_vir_max`: strict upper bound on the local support parameter.
- `sf_require_converging_flow`: require negative physical peculiar-flow divergence.
- `sf_collapse_timescale`: `free_fall` or `minimum_free_fall_or_compression`.
- `sf_jeans_mass_floor_code`: Jeans comparison floor.
- `sf_star_particle_mass_policy`: `fixed` or `gas_resolution_fraction`.
- `sf_target_star_particle_mass_code`, `sf_min_star_particle_mass_code`, `sf_max_star_particle_mass_code`.
- `sf_target_star_particle_mass_fraction`.
- `sf_max_spawn_particles_per_cell_step`.
- `sf_max_fractional_mass_conversion`.
- `sf_min_remaining_gas_fraction`, `sf_min_remaining_gas_mass_code`.
- `sf_random_seed`.
- `sf_temperature_safety_ceiling_k`; zero disables it.

Mass-valued keys accept raw code mass or explicit `kg`, `g`, and `msun` suffixes. Normalized configuration stores code-unit numbers and includes every key in the configuration hash. Unknown or misspelled keys fail parsing. `enable_star_formation=false` bypasses the production scan and consumes no star-formation random draw.


## Star-formation model selection

All star-forming profiles must explicitly set one of:

```text
physics.star_formation_model = legacy_schmidt_threshold
physics.star_formation_model = adaptive_bound_jeans
physics.star_formation_model = effective_multiphase_tng_like
```

The effective model provides typed keys for physical `sf_effective_n_h_threshold`, optional baryon overdensity, threshold timescale, evaporation law, cold/SN energies, massive-star fraction, `q_eos`, isothermal reference, hot-excess tolerance, relaxation policy, table resolution/range, SSP birth-mass convention, and feedback coupling. Number density accepts `cm^-3` or `m^-3`; temperatures accept `K`; times accept code, seconds, years, Myr, or Gyr; specific energy accepts code, J/kg, or erg/g. All resolved values enter normalized configuration and the config hash.

The defaults follow Springel & Hernquist (2003): `sf_effective_supernova_specific_energy_code = 1.81e6`, `sf_effective_t_star_at_threshold = 2.1 Gyr`, `sf_effective_parameter_set = chui_sh03_tng_like_v2`. Before order A13 they were `1.0e5`, `2.2 Gyr` and `..._v1`. A checkpoint that evolved gas with the earlier table cannot be resumed with this model; see `docs/restart_checkpointing.md`.

Known-inconsistent combinations, including `effective_eos_only` with explicit feedback enabled, fail validation. Shared particle-mass, stochastic, conversion, and remnant-gas keys are not duplicated for the effective model.

### Metals, delayed enrichment, and turbulent mixing

The scalar total-metal mode is the compatibility and memory-efficient default.

- `metal_species_mode`: `total_only` (default). `core_elements` is reserved and currently rejected fail-closed.
- `stellar_evolution_require_production_table`: default `false`; when true, a non-empty production-calibrated v2 table is required.
- `enable_metal_diffusion`: default `false`.
- `metal_diffusion_model`: `none` (default) or `smagorinsky`.
- `metal_diffusion_time_integrator`: `explicit_subcycling` (default) or `rkl2`.
- `metal_diffusion_coefficient`: default `0.05`; dimensionless Smagorinsky calibration coefficient.
- `metal_diffusion_cfl`: default `0.4`, accepted range `(0, 0.5]`.
- `metal_diffusion_max_subcycles`: default `128`.
- `metal_diffusion_max_rkl_stages`: default `64`, minimum `2`.
- `metal_diffusion_coefficient_floor_code`: default `0`.
- `metal_diffusion_coefficient_ceiling_code`: default `1e30`.

Diffusion requires `hierarchical_max_rung = 0`. Enabling diffusion with model
`none`, a non-positive coefficient, invalid stage limits, or invalid coefficient
bounds is rejected during typed configuration loading. See
`docs/metals_enrichment_and_mixing.md` for current AMR/MPI scope.

## P6 optional numerical and performance policies

All options use the existing `.param.txt` typed freeze, validation and normalized
dump. No new parser or budget authority is introduced. **Validation pending.**

| Key | Default | Authority / constraints |
| --- | --- | --- |
| `numerics.treepm_adaptive_acceptance_enabled` | `false` | Select adaptive relative residual accuracy plus independent guards; false retains strict reference policy. |
| `numerics.treepm_adaptive_maximum_opening_angle` | `0.25` | Finite `(0,1]` (widened from `(0,0.5]` in the October 2026 TreePM campaign; existing values remain valid); adaptive convergence safeguard, not the primary accuracy tolerance. This is an unqualified CHUI policy default. |
| `numerics.treepm_adaptive_error_estimator` | `residual_derivative` | `residual_derivative` (previous behavior: second-order screened-kernel derivative proxy) or `relative_monopole` (classic `G M l^2 <= alpha |a| r^4`, no per-node transcendental). Adaptive policy only. |
| `numerics.treepm_cutoff_node_policy` | `contain` | `contain` (previous behavior: open every node straddling `r_cut`) or `com_distance` (evaluate a straddling node at its COM distance, zero beyond `r_cut`). Adaptive policy only; the strict reference always contains. |
| `numerics.treepm_group_walk_enabled` | `false` | Opt-in group walk (one tree walk per leaf of targets, vectorized pair loop); requires `treepm_adaptive_acceptance_enabled = true`, `treepm_adaptive_error_estimator = relative_monopole`, `treepm_gaussian_pair_lookup_enabled = true`, leaf SIMD and full-residual lookup off. See `docs/tree_pm_coupling.md`. |
| `numerics.hierarchical_coarse_displacement_criterion` | `max_speed_mesh` | `max_speed_mesh` (previous behavior: fastest particle with the largest total acceleration may move at most one PM cell/split length per coarse block) or `rms_split_scale` (mass-weighted RMS speed may move `factor x min(r_s, mean interparticle spacing)`). Hierarchical KDK only. |
| `numerics.hierarchical_coarse_rms_displacement_factor` | `0.25` | Finite `(0,1]`; used only by `rms_split_scale`. |
| `numerics.hierarchical_encounter_timestep_enabled` | `true` | Hierarchical KDK only. Adds the softened-encounter rung criterion `dt <= eta sqrt(a^3 (r_nn^2+eps^2)^{3/2} / (G m_max))` (`eta = numerics.gravity_timestep_eta`, default 0.2), `r_nn` the nearest direct-pair separation from the synchronized Tree solve. `false` restores the acceleration-only rung criterion. See `docs/time_integration.md`. |
| `numerics.treepm_identical_source_tree_reuse_enabled` | `false` | Exact generation/count/build/frame/ownership/row-identity match required. |
| `numerics.treepm_topology_refit_enabled` | `false` | Certify every source inside its original leaf cell, fixed unwrap frame and row membership; rebuild on rejection. |
| `parallel.decomposition_spatial_work_enabled` | `false` | Fixed periodic `cosmo_cube`, 64 bounded SFC bins; reference feedback retained when false. |
| `numerics.hierarchical_max_rung` (existing) | `0` | `1..12`: optional collisionless DMO block KDK; 0 remains reference. |

Adaptive mode reuses `treepm_tree_relative_force_tolerance`,
`treepm_tree_relative_force_acceleration_floor`, and
`treepm_tree_opening_theta`. Missing, incompatible, tiny, zero or nonfinite
history selects geometric fallback without manufacturing an acceleration.
The kernel inequality is documented in `docs/tree_pm_coupling.md`.

The added normalized fields change the config hash even when defaults are
selected. Legacy restart files still use their existing reader/schema path,
but strict workflow config-hash checks are retained: old normalized provenance
is not silently treated as the new config. Qualification must establish an
explicit fixture/config migration if needed. No config tests were added or run
in this source-only campaign; they are required in the second campaign.

### October 2026 additions: compatibility and measured accuracy

All four keys above default to the previous behavior, so existing decks keep
their numerical results; the normalized dump gains the new lines and the
config hash changes accordingly. Measured total-force errors and timings of
each combination (clustered 64^3 box, strict-reference comparison) are in
`docs/tree_pm_coupling.md` ("Adaptive estimator and cutoff-node policy").
`configs/production_dmo_fast.param.txt` collects the qualified fast settings.

## TreePM recovery controls (2026-10-10; qualification pending)

Both keys use the typed `[numerics]` boolean parser and normalized `.param.txt`
dump; their values participate in the normalized configuration hash.

| Key | Default | Contract |
|---|---|---|
| `treepm_gaussian_pair_lookup_enabled` | `false` | Experimental cubic-Hermite Gaussian long-range radial coefficient for direct leaf pairs. Plummer softening is evaluated independently. Accepted-node monopoles/quadrupoles and MAC derivatives remain analytic. Enable only for controlled qualification. |
| `treepm_full_mac_diagnostics` | `true` | Preserve overlapping rejection accounting. `false` short-circuits the selected MAC when an independent guard already rejects, and reports `skipped_mac_evaluations`; a skipped MAC is neither passing nor failing evidence. Force acceptance policies are unchanged. |
| `treepm_full_residual_lookup_enabled` | `false` | Experimental bounded Hermite table for the complete Plummer-minus-Gaussian direct coefficient. Requires proven uniform effective pair softening, supported scales and an error-gated cell; otherwise evaluates the analytic law. Governed allocation denial also falls back. |
| `treepm_leaf_simd_enabled` | `false` | Experimental 16-source worker staging for uniform source softening; runtime-selected AVX2 distance/contribution arithmetic with portable scalar fallback. No particle-sized packed cache. |
| `treepm_radial_coefficients_enabled` | `false` | Experimental shared analytic radial value/derivatives for accepted monopoles/quadrupoles, retaining the full second moment. Adaptive MAC remains on its established analytic proxy. |
| `treepm_residual_block_size` | `64` | Production target scheduling block: exactly 16, 32, 64, 128 or 256. Memory estimates and all local/incoming traversal regions use this setting. |
| `treepm_tree_max_leaf_size` | `16` | Production tree leaf limit, integer in [1,1024]. This changes tree partition/approximation, so qualify force errors as well as timing. |

All five keys are under `[numerics]`, participate in typed validation and
normalized dumps/hashes, and preserve conservative defaults. Fast diagnostics
can skip COM geometry after independently mandatory descent;
`skipped_geometry_evaluations` identifies those unevaluated guards. Installed
lookup and AVX2 target counts describe eligible targets, not table hits or
vectorized pair counts. Requested flags alone do not prove acceleration ran.

`cosmosim_treepm_experiment_configs BASE.param.txt NEW_DIRECTORY` loads and
revalidates canonical text with the C++ loader, then writes separately named,
normalized experiments and hashes. It preserves the base physical split,
softening, IC and cosmology. `reference` and `optimized_matched` have identical
strict acceptance; the latter selects fast diagnostics. Separate `matched_*`
files attribute each kernel/reuse/refit switch. `adaptive_025` uses alpha 0.005
and angle 0.25; `adaptive_050_experimental` requires separate qualification.
Every experiment uses global KDK. Neither angle nor any new kernel is certified
by successful parsing. See the [source handoff](repair/treepm_deep_hotpath_attempt1_closure_20261012.md).

These additions change newly normalized text/hashes even when defaults are
selected. Existing strict restart/config compatibility checks remain in force;
no checkpoint hash is rewritten or grandfathered silently. Snapshot/restart
schemas are unchanged. New code remains replay-deterministic under its existing
execution contract, but reverse-octant traversal changes accumulation order
relative to earlier revisions. Compare older checksums with numerical tolerances.
No production mesh, leaf-capacity, OpenMP scheduling, acceptance, or hierarchical
rung default changes. `hierarchical_max_rung=0` remains the safe global-KDK default.

## October 25 2026 optimization campaign keys (unqualified; NOT compiled or tested)

All keys use the existing `.param.txt` typed freeze, validation and normalized
dump. Every default reproduces the previous behavior; every faster policy is
opt-in. See the [campaign record](repair/treepm_optimization_campaign_20261025.md).

| Key | Default | Authority / constraints |
| --- | --- | --- |
| `numerics.gravity_timestep_eta` | `0.2` | Finite `(0,1]`. Coefficient `eta` of the gravity criterion `dt = eta sqrt(eps a^3 / |A|)` (scale-free comoving `A`) used by the global KDK particle and gas-cell candidates and by the hierarchical rung criterion, and of the softened-encounter bound `dt <= eta sqrt(a^3 (r_nn^2+eps^2)^{3/2}/(G m_max))`. `0.2` is the value previously hardcoded in `time_coordinator.cpp`. This is **not** AREPO's `ErrTolIntAccuracy` (AREPO uses `sqrt(2 eta eps/|a|)`; equal step for `eta_CHUI = sqrt(2 eta_AREPO)`). The hydro CFL coefficient and source-term limits are unchanged. |
| `numerics.treepm_group_walk_target_size` | `0` | `0` keeps the legacy group (active targets of one source leaf). `N` in `[2, treepm_residual_block_size]` groups up to `N` consecutive tree-order targets inside one residual block, closed early when the group AABB would exceed `0.5 r_cut` on any axis. Requires `treepm_group_walk_enabled = true`. |
| `numerics.treepm_pm_force_gradient` | `spectral` | `spectral` (reference: three inverse FFTs of `-i k phi_k`) or `finite_difference_4` (one inverse FFT plus the fourth-order centered difference `-[8(phi_{i+1}-phi_{i-1})-(phi_{i+2}-phi_{i-2})]/(12h)`; no retained `phi_k` copy). Periodic host PM only, `>= 4` cells per axis, every MPI rank must own two `x` planes. Forces near the mesh scale are weaker by `T(kh) = (8 sin kh - sin 2kh)/(6kh)`; requires owner force validation. |
| `output.restart_interval_steps` | `0` | `0` keeps checkpoints coupled to snapshot events (legacy `write_restarts` behavior). `N > 0` writes a checkpoint every `N` completed global steps (coarse blocks under hierarchical KDK) and snapshot events no longer imply checkpoints. Requires `write_restarts = true`. The next checkpoint is derived from the restart-persisted step index (no restart schema change). |
| `output.restart_interval_time_code` | `0` | Finite `>= 0`. `T > 0` writes a checkpoint at the first completed global step (coarse block) ending at or after each event `t_begin + kT`; after a write the next event is the first multiple strictly after the current time. Either independent interval (step or time) disables snapshot-coupled checkpoints. Requires `write_restarts = true`. Derived from restart-persisted time on resume (no restart schema change). |
| `numerics.treepm_pm_reuse_policy` | `exact` | **Experimental, unqualified.** `exact` (reference: PM field refreshed for the exact source state; requires `treepm_update_cadence_steps = 1`), `multirate_outer_kick` (hierarchical KDK only: r-RESPA outer PM level. `treepm_update_cadence_steps` in `[2, 64]` is the *target* number of coarse blocks per PM cycle. The cycle length is fixed at opening from that target, the PM displacement criterion and the next output/end boundary. Inner blocks are re-planned by the reference criteria. An interior PM displacement violation rolls the cycle back and retries it shorter. PM is solved only at cycle ends. Output, checkpoints and the step budget are held to cycle ends (soft stop). See `docs/time_integration.md`) or `stale_within_cadence` (the long-range field is reused for up to `treepm_update_cadence_steps - 1` global steps after a refresh, while particles drift; requires cadence in `[2, 64]` and `hierarchical_max_rung = 0`). Checkpoints are deferred to the step before a refresh opportunity so resume reproduces the uninterrupted field age (`io.restart.deferred_for_pm_cadence`). Force error grows with field age; not equivalent to the reference. |
| `numerics.treepm_multirate_rollback_memory_policy` | `single_block_fallback` | Used only with `treepm_pm_reuse_policy = multirate_outer_kick`. Response when the MemoryGovernor (or an allocation) refuses the PM-cycle rollback snapshot (147 B/particle plus a small fixed part, derived from the buffer types; see `docs/time_integration.md` §5) on **any** rank; admission is agreed collectively, so every rank takes the same branch. `single_block_fallback`: that cycle opens as one coarse block on every rank. The block cannot be rejected and still honours the particle criteria and the PM displacement bound. It is recorded as cycle limiter `rollback_memory` in the block records, `multirate_memory_limited_cycles` and counter `time.hierarchical_multirate_cycle_memory_limited`. The numerical schedule then depends on the memory budget. `fail`: reproducibility mode; the run fails collectively instead, so the schedule never depends on memory. Added 2026-10-26 (round 4): changes the normalized config text/hash; no restart schema change. |
| `output.snapshot_verification` | `full_readback` | `full_readback` (materialize and compare every field) or `structural` (header-only: schema, file kind, provenance config hash, generation id, member/global per-type counts, header time/cosmology). Applies to non-collective members; collective single-file snapshots always use the bounded rank-partition readback. The SHA-256 member sidecar, completion marker and root snapshot-set validation run in both modes. |

The new keys change normalized text and therefore config hashes even when
defaults are selected. Existing restarts written before this change no longer
match the current normalized text and fail closed at resume; the narrow v23
migration projection does not cover these keys. No snapshot or restart schema
is changed.

A complete performance-oriented profile that combines these keys with the
audited TreePM settings is
`configs/performance/dmo_128_pm256_performance_unqualified.param.txt`; it is
explicitly marked as requiring scientific qualification.

## CHUI Part 2 baryonic physics keys (2026-11-03; source only, NOT RUN)

All keys live in `[physics]`. Defaults reproduce the Part 1 behaviour
(legacy cooling, total-metal tracking, legacy stellar table and deposition).
Pre-Part-2 checkpoints resume only with every key below at its default.
Handoff: `docs/repair/chui_part2_thermochemistry_stellar_physics_20261103.md`.

| Key | Values / default | Meaning |
|---|---|---|
| `thermochemistry_backend` | `legacy_cooling` \| `analytic_reference` \| `equilibrium_primordial` \| `fixed_hybrid` \| `fixed_detailed` | Part 2 backends run in the source stage and require `metal_species_mode = core_elements` and `enable_cooling = true`. |
| `metal_species_mode` | `total_only` \| `core_elements` | `core_elements` enables the 11-element composition sidecar (only with a Part 2 backend). |
| `uv_background_model` | adds `treecool_table` | Part 2 backends accept only `none` or `treecool_table` (`hm12`/`fg20` are legacy analytic proxies). With `treecool_table`, the reference cooling behind the `effective_multiphase_tng_like` EOS table applies no UV heating; the table's rates still act through the thermochemistry source. |
| `uv_background_table_path`, `uv_background_table_sha256` | "" | TREECOOL file and its SHA-256. Since Part 2.5 the checksum is **required** whenever a path is set (64 lower-case hex digits), for this pair and likewise for `metal_cooling_table_*` and `ssp_yield_table_*`. Data files are thereby bound to the config hash and restart identity. `tools/chui_data/validate_treecool.py` prints the value. |
| `thermochemistry_relative_tolerance` | 1e-4, (0, 0.1) | stiff-solver relative tolerance |
| `thermochemistry_abundance_absolute_tolerance` | 1e-15, (0, 1e-4] | per-H-nucleus floor for the ionized-hydrogen atol, which is 1e-5 of its value at the start of the step, held between this key and 1e-12; every other species uses max(key, 1e-12). The free-electron seed of neutral gas is ~1e-10 and collisional ionization grows from it: a fixed 1e-12 could silently miss that ionization. The default was 1e-12, so results differ, and a checkpoint written with it resumes with `legacy_cooling`; with any other backend set `1.0e-12` to resume |
| `thermochemistry_max_substeps`, `thermochemistry_max_newton_iterations` | 4096, 12 | step-attempt and Newton budgets; exhaustion rejects the stage (F2) |
| `thermochemistry_analytic_relaxation_time_years`, `thermochemistry_analytic_equilibrium_temperature_k` | 1e6, 1e4 | REFERENCE backend only |
| `isrf_g0_habing` | 0 | FUV field for H₂/CO photodissociation and photoelectric heating |
| `chemistry_shielding_length_max_pc` | 100 | cap on the Jeans shielding length |
| `metal_cooling_mode` | `none` \| `fine_structure_cold` \| `element_table` \| `element_table_and_fine_structure` | network backends only; table modes need `metal_cooling_table_path` |
| `metal_cooling_table_path`, `metal_cooling_table_sha256`, `metal_cooling_table_range` (`reject` \| `clamp_density_redshift`), `metal_cooling_switch_temperature_k` (1e4) | | element-resolved table (`chui_metal_cooling_table_v1`) |
| `chemistry_metal_ion_elements` (`none` \| subset of `C,O,Si,Fe`, normalized to that order), `metal_ion_rate_table_path`, `metal_ion_rate_table_sha256` | `none`, empty, empty | C02 fixed detailed metal-ion reference. Requires `thermochemistry_backend = fixed_detailed` and an external dataset of schema `chui_metal_ion_rates_v1` bound by SHA-256 (no coefficients are bundled; a path without elements, or elements without a path, is refused). A dataset declaring `verification unverified` additionally needs `thermochemistry_allow_unqualified_rates = true`. Adds one composition lane per ion stage (layout signature changes; restart refuses a mismatch). |
| `metal_cooling_accept_uv_background_mismatch` | false | Part 2.5. A metal table must declare its embedded `uv_background`. A table is compatible only if it declares `none` and no CHUI UVB is configured, or if its `uv_background_treecool_sha256` equals the configured TREECOOL SHA-256. Any other pairing (for example WSS09/HM01 tables with an FG20 TREECOOL) is refused unless this key is `true`. Setting it `true` without an element-table `metal_cooling_mode` is refused as a no-op. The key is part of the normalized config and the config hash. Part 2 checkpoints that predate it restart only at the default. |
| `chemistry_primordial_helium_mass_fraction` | 0.2449 | initialization policy |
| `chemistry_metallicity_scaled_dust_proxy` | false | D/D_MW = Z/Z_sun when no live dust lanes |
| `dust_model` | `none` \| `two_reservoir_v1` | live silicate + carbon dust (network backends) |
| `dust_accretion_timescale_ref_years`, `dust_sputtering_timescale_ref_years`, `dust_sn_swept_mass_msun`, `dust_sn_destruction_efficiency`, `dust_agb_condensation_efficiency`, `dust_cc_condensation_efficiency` | 2e7, 1.7e8, 6800, 0.3, 0.2, 0.1 | uncalibrated research defaults |
| `ism_regime_model` | `legacy` \| `effective_or_resolved` | required with Part 2 + effective SF |
| `ism_jeans_resolution_cells`, `ism_regime_hysteresis_fraction`, `ism_regime_min_dwell_years` | 4, 0.2, 1e6 | regime criterion |
| `sgs_turbulence_model` | `none` \| `budgeted_v1` | research closure |
| `sgs_dissipation_coefficient`, `sgs_eddy_viscosity_coefficient`, `sgs_feedback_energy_fraction` | 1.58, 0.05, 0 | `budgeted_v1`: exact SGS-to-thermal decay; traceless resolved stress with `nu_t = C_v Delta^2 |S*|`, conservative momentum/stress-work update and equal resolved-to-SGS production transfer; exclusive feedback share. The explicit stress stage enforces its parabolic stability bound. EXPERIMENTAL/UNQUALIFIED. |
| `chemistry_adaptive_selection` | `off` \| `local_v1` | requires `fixed_detailed`. A reduced row does not evolve C+ or CO but keeps the electrons of its stored C+ (all gas carbon for a row that was never detailed), in the chemistry and in the mean molecular weight (order A25). With a carbon ion ladder a reduced row counts no carbon electrons. |
| `chemistry_adaptive_hysteresis_fraction`, `chemistry_adaptive_min_dwell_years`, `chemistry_adaptive_cold_temperature_k`, `chemistry_adaptive_dense_nh_cm3` | 0.3, 1e6, 3e3, 1 | |
| `chemistry_adaptive_cooling_time_ratio` | 0 | R3, EXPERIMENTAL/UNQUALIFIED. Promotes a row to detailed chemistry when the network's net cooling time `u / (Lambda + chemical - Gamma)` is shorter than `ratio x interval` (stiff, rapidly cooling gas). Demotion additionally requires `t_cool > ratio x interval x (1 + h)`. The global promotion bias scales the ratio. 0 disables. Counted in the source event as `fidelity_promoted_by_cooling_time`. |
| `chemistry_adaptive_error_estimate_threshold` | 0 | C03, EXPERIMENTAL/UNQUALIFIED. Promotes from the previous accepted normalized local solver-error estimate; demotion requires the stored value below the hysteretic lower threshold. 0 disables. |
| `chemistry_adaptive_residual_fraction_threshold` | 0 | C03, EXPERIMENTAL/UNQUALIFIED. Promotes from the maximum of the previous dimensionless element-projection and charge residuals; demotion uses the hysteretic lower threshold. 0 disables. |
| `chemistry_shadow_sample_fraction`, `chemistry_shadow_max_cells`, `chemistry_shadow_interval_evidence_cells` | 0, 0, 0 | bounded shadow reference sampling. A cell qualifies when `hash(gas_cell_id, step) < fraction`; the hash changes from step to step (order A25). The qualifying cells are chosen once per global synchronized interval (also under recursive AMR stepping), from the cells that are not on the effective ISM closure at the start of the interval. `interval_evidence_cells` is the budget of distinct cells per interval over all ranks; when more qualify, the lowest hashes are kept, so the chosen cells do not depend on row order or rank count. 0 means the same value as `max_cells`. `max_cells` is only the cost cap: reference solves per rank and per source stage; 0 turns the reference off. The adaptive controller learns from the chosen cells unless a stage cap cut the sample, a reference solve failed, or nothing was sampled; then it holds the promotion bias. It also holds it when more cells were chosen than `max_cells`, even if the cells are spread so that no rank's stage was cut, so that the decision does not depend on the rank count; with `interval_evidence_cells` above `max_cells` the controller therefore learns only in intervals that choose at most `max_cells` cells. The event `sources.chemistry_shadow_evidence` reports the chosen and distinct cells, the total evaluations (a cell is evaluated once per source half, so more than once per interval), failures, cut rows and the reason. Changed 2026-12-29 (`BAR-B06`): before, the count of selected evaluations in the interval was compared with `max_cells` and the bias was held when it was larger. A checkpoint written before the new key resumes only with its default 0. The controller sidecar `chui_adaptive_chemistry_control_v1` gains `last_global_shadow_distinct_cells`, `last_global_shadow_evaluations`, `last_global_shadow_cell_digest` and `last_bias_update` (added keys; only `promotion_bias` is read back). |
| `stellar_population_model` | `legacy_table` \| `chabrier_reference_v1` \| `chabrier_yield_table_v1` | Part 2 SSP; table mode needs `ssp_yield_table_path` |
| `ssp_yield_table_path`, `ssp_yield_table_sha256` | "" | `chui_ssp_yield_table_v1` |
| `ssp_imf_mass_min_msun`, `ssp_imf_mass_max_msun`, `ssp_cc_mass_min_msun`, `ssp_cc_mass_max_msun` | 0.1, 100, 8, 40 | |
| `ssp_snia_per_msun`, `ssp_snia_delay_min_years`, `ssp_snia_delay_max_years`, `ssp_energy_per_sn_erg` | 1.3e-3, 4e7, 1.37e10, 1e51 | |
| `ssp_reference_net_metal_yield` | 0 | REFERENCE yields only |
| `ssp_stochastic_sn_events` | true | discrete events vs expectation |
| `ssp_clustered_associations` | false | RESEARCH; see the Part 3 associations table below (global friends-of-friends, decomposition independent since 2026-11-04) |
| `thermochemistry_allow_unqualified_rates` | false | Required for `equilibrium_primordial`, `fixed_hybrid` and `fixed_detailed`. After Part 2.5 the equilibrium rate set is primary-verified, but numerical validation is USER-RESERVED and pending. The network manifests still contain secondary-verified (R13/R15/R17/R20/R21) and unverified (R18) entries. See `docs/chemistry_rate_provenance.md`. |
| `fb_supernova_model` | `legacy` \| `mechanical_resolved_unresolved` | required by Part 2 populations when feedback is on |
| `fb_presn_wind_momentum_lsun_per_c` | 0 | EXPERIMENTAL pre-SN momentum closure |

`legacy_cooling` stays the default, but it is a one-line power law with a fixed heating term. A load that would use it
(`enable_cooling = true`) prints a warning and records it in the provenance warnings. The shipped gas decks select
`equilibrium_primordial` (cosmological decks with `self_shielding_model = rahmati13_like` and the FG20 TREECOOL
table, fetched by
`tools/chui_data/fetch_and_convert.sh chui_data`; isolated decks without a UV background). The smoke and test decks and
`legacy/star_formation_legacy_threshold_v01` keep `legacy_cooling`.

With a Part 2 backend, `enable_metal_diffusion = true` selects the element-resolved mixing operator
(see the metal diffusion section below).

## CHUI Part 3 — automatic AMR regrid (`numerics.*`)

Source only; NOT RUN — USER-RESERVED. All keys are typed, validated and
emitted in the normalized dump. Checkpoints written before Part 3 resume only
with every key at its default (exact restart projection).

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `amr_regrid_mode` | `off` \| `automatic` | `off` | `automatic` refines/derefines production AMR at synchronized hierarchy boundaries (after hydro sweep, reflux and composition commit). `off` keeps the static hierarchy. |
| `amr_regrid_interval_steps` | int >= 1 | `1` | Regrid every N accepted steps. Passes alternate refine-only / derefine-only (2:1 face balance without exchanging decisions across ranks). |
| `amr_root_block_cells` | `0` or 4..256 | in `cosmo_cube` with `amr_regrid_mode = automatic`: `16` with `mhd.enabled = true`, else `8`; otherwise `0` | Cells a side of the fixed blocks the root grid is cut into; refined patches are octants of a block and have the same number of cells. `0` keeps one root patch per rank, so refinement then depends on the rank count. When set, the gas must be a lattice of cubic cells filling the box and the value must divide the cell count on every axis. With MHD, 8-cell blocks exceed the MP02 limit of 512 bytes a cell (598 to 891 measured), and 16-cell blocks use 431 to 511. |
| `amr_regrid_max_operations` | int >= 1 | `64` | Deterministic optional-operation budget per pass. Fixed-reference mode uses ascending patch id; joint V02 mode uses the documented typed benefit/cost order with patch id as its final tie-breaker. |
| `amr_force_resolution_policy` | enum | `limit_optional_reject_mandatory` | A03 force-resolution action. `limit_optional_reject_mandatory` refuses optional refinement below gas softening and fails explicitly if a mandatory mass/Jeans/cooling request would cross it; `allow_counted_reference` preserves the historical counted/unqualified reference. |
| `v02_control_mode` | enum | `fixed_reference` | `fixed_reference` keeps chemistry shadow control and AMR operation budgets independent. `joint_error_resource_v1` persists their shared controller state, reserves observed sparse-chemistry growth, and ranks optional AMR by typed benefit/cell-step, MPI-face, churn and RAM costs. With `amr_root_block_cells > 0` one optional budget spans all ranks, ranked forced first, then benefit/cell-step, churn and patch ID; MPI-face cost is left out of that choice because it depends on the rank count (its ceiling and the memory budget still apply per rank). Requires automatic AMR and adaptive chemistry. |
| `v02_optional_memory_headroom_fraction` | double in (0,1] | `0.5` | Fraction of remaining governor headroom available to optional AMR in joint V02 mode after the collective old/new hierarchy copy and observed chemistry-growth reserve. Mandatory refinement is never reduced by this budget. |
| `amr_refine_cell_mass_code` | double >= 0 | `0.0` | Refine when the comoving cell mass `rho_com dx^3` exceeds it (0 disables). |
| `amr_refine_jump_threshold` | double >= 0 | `0.0` | Refine when `max(|drho|/rho_min, |dP|/P_min)` over face neighbours, including those in other patches and on other ranks, exceeds it (contact/shock indicator; 0 disables). |
| `amr_refine_jeans_cells` | double >= 0 | `4.0` | Truelove criterion on the comoving Jeans length `c_s sqrt(pi a/(G rho_com))` (0 disables). |
| `amr_derefine_hysteresis` | (0, 1] | `0.5` | Derefinement requires every criterion to be below `hysteresis x threshold` (Jeans: above `threshold / hysteresis`). |
| `amr_refine_cooling_length_cells` | double >= 0 | `0.0` | **Mandatory** (2026-11-04). Refine when the cooling length `c_s t_cool` spans fewer than N cells (physical lengths). Legacy cooling evaluates `t_cool = e / (Lambda_net n_H^2 / rho)` through its in-solver provider; Part 2 backends publish the accepted per-cell `t_cool` from their owning rate set in `GasCompositionSidecar`. Net heating imposes no constraint. Requires `enable_cooling = true`. |
| `amr_refine_metallicity_jump` | double >= 0 | `0.0` | Optional. Refine when `max |Z_a - Z_b| / max(Z_a, Z_b, 1e-6)` over face neighbours (across patch faces and ranks too) exceeds it. |
| `amr_refine_species_jump` | double >= 0 | `0.0` | Optional. Refine when the maximum absolute jump of a species mass fraction (composition gas mass) over face neighbours (across patch faces and ranks too) exceeds it. Requires `fixed_hybrid` or `fixed_detailed`. |
| `amr_predictive_event_lookahead_years` | double >= 0 | `0.0` | R2 (RESEARCH). A star's host cell, both now and at its drifted position `x + v dt / a`, is refined when that star's own event chronology produces a core-collapse or Ia event within this window. The chronology is the cumulative-Poisson thresholds of its population record, evaluated on a copy; no ordinal is consumed and no budget changes. In expectation mode (no stochastic events) the criterion is at least 0.5 expected events, which is a heuristic. Requires `amr_regrid_mode = automatic` and a Part 2 population model. Forecast positions are exchanged collectively, so a host crossing an MPI boundary is forced by its owning rank. Forced rows are optional-priority refinements, and they also block derefinement. |
| `amr_refine_vorticity` | double >= 0 | `0.0` | Optional. Refine when `|curl v| dx / c_s` (comoving gradients and widths, so the value is scale-free) exceeds it. Differences cross patch faces and are one-sided only at a domain face. |

The face neighbour indicators (jump, metallicity, species, vorticity) exchange every leaf patch's boundary cells, so each rank holds the face cells of the whole run while it plans a regrid. This memory grows with the global problem size and is reserved before it is allocated; nothing is exchanged when these indicators are off.

**Mandatory versus optional (R1).**
- Mandatory criteria: Jeans, cell mass and cooling length. They are
  scheduled before any optional request. A cell inside their hysteresis band
  is never derefined.
- Optional criteria: the jump indicator, metallicity, species and vorticity.
  The per-pass budget truncates these first.
- Mandatory requests bypass operation/RAM budgets. If `amr_max_level`, the
  current 2:1 hierarchy, or the selected force-resolution policy prevents
  them, planning fails explicitly and collectively instead of silently
  accepting an under-resolved state. The legacy
  `mandatory_truncated_by_budget` telemetry field therefore remains zero.
- Every stencil uses in-patch neighbours, so decisions are identical on any
  MPI decomposition.

`automatic` requires at least one non-zero criterion and `amr_max_level` in
[1, 30]. Regrid transfers mass, momentum, total energy and every composition
lane (elements, species, dust, SGS energy) conservatively; a refused memory
admission leaves the hierarchy untouched.

## CHUI Part 3 — stellar winds and associations (`physics.*`)

| Key | Type / range | Default | Meaning |
|---|---|---|---|
| `ssp_wind_model` | `none` \| `table_v1` | `none` | `table_v1`: age/metallicity-dependent wind/pre-SN mechanical energy and momentum from a `chui_ssp_wind_table_v1` file (no mass: wind mass is in the SSP CC continuous return). Refused together with `fb_presn_wind_momentum_lsun_per_c > 0` (double count). |
| `ssp_wind_table_path` / `ssp_wind_table_sha256` | path / 64-hex | empty | Required for `table_v1`; checksum verified at load. BLOCKED BY DATA: no table is bundled. The file may be `chui_ssp_wind_table_v1` (IMF undeclared) or `chui_ssp_wind_table_v2` (machine-readable `imf`, `imf_mass_min_msun`, `imf_mass_max_msun`, `normalization`, units, `metallicity_definition`; see `include/cosmosim/physics/stellar_wind.hpp`). |
| `ssp_wind_table_compatibility` | `strict` \| `approximate_research` | `strict` | Patch 58 (F02). `strict`: the table must be v2, declare `imf = chabrier2003_individual` (the CHUI SSP IMF) with IMF mass limits equal to `ssp_imf_mass_min_msun`/`ssp_imf_mass_max_msun` (relative 1e-9) and tabulate more than one metallicity; otherwise runtime construction is refused collectively; a birth metallicity outside the grid at use refuses the stellar-population stage (nothing commits). `approximate_research`: a v1 (undeclared IMF), mismatched-IMF, mismatched-limit or single-metallicity table is admitted as a named RESEARCH approximation, recorded in `sources.data_assumptions` (`ssp_wind_table_accepted_approximations`); no IMF reweighting or metallicity synthesis is performed and metallicity clamps are counted. Requires `ssp_wind_model = table_v1`. Restart: a checkpoint written before this key resumes only with the default. |
| `ssp_yield_table_coverage` | `reject` \| `edge_clamp_research` | `reject` | Patch 58 (S02). `reject` (strict/qualified use of `chabrier_yield_table_v1`): the configured AGB upper end and the whole CC range (`ssp_cc_mass_min_msun`..`ssp_cc_mass_max_msun`, capped by the IMF limits) must lie inside the tabulated mass axes, and no channel may be single-metallicity, else runtime construction is refused; remaining out-of-grid queries (AGB turnoff below the tabulated minimum mass, a birth metallicity outside a channel's grid, Ia included) refuse the stellar-population stage at use (collective transaction rejection; no partial return, event ordinal or cursor commits). `edge_clamp_research`: the historical edge-row clamp (no extrapolation) as an acknowledged RESEARCH approximation, counted in `yield_table_{mass,metallicity}_clamps`. Requires `stellar_population_model = chabrier_yield_table_v1`. With the staged NuGrid (1–25 M☉) + single-Z W7 data the default refuses; the example decks and `profiles/SAFE_DEFAULT_AVAILABLE_DATA.param.fragment` select the research value explicitly. Whether edge clamping is scientifically acceptable is an OPEN owner decision. Restart: a checkpoint written before this key resumes only with the default. |
| `ssp_clustered_associations` | bool | `false` | RESEARCH (EXPERIMENTAL/UNQUALIFIED): merge active feedback sources into associations BEFORE the remote stencil query. Discovery is a GLOBAL friends-of-friends over all ranks (link: minimum-image comoving separation <= radius AND birth-time difference <= window); identity = minimum member source id; members merge in id order on the leader's owner rank. Mass, elements, dust, SN/wind/pre-SN budgets and vector momentum are conserved; the members' internal velocity-dispersion kinetic energy is carried as `association_dispersion_energy_code` and deposited. Independent of the MPI decomposition. **Migration (2026-11-04):** grouping changed from rank-local lattice buckets to global FoF, so results differ from earlier revisions with this key enabled. |
| `ssp_association_radius_code` | double >= 0 | `0.0` | Comoving FoF linking length (code length); must be > 0 when associations are enabled. Semantics changed from lattice cell size to linking length (2026-11-04). |
| `ssp_association_time_window_years` | double > 0 | `3.0e6` | Birth-time linking window. |
| `ssp_max_event_publication_lag_years` | double >= 0 | `0.0` | Patch 52 (T02/S02/F01) event-aware time-authority bound. Every stochastic SN keeps its model-defined physical time (the age at which the star's cumulative expected count first reaches the event's pre-drawn threshold); it is deposited at the synchronized source-interval end. `0`: the publication lag is bounded only by the accepted coarse interval and is recorded per interval (`max_event_publication_lag_years` in the `sources.stellar_population` event). `> 0`: before each global step every rank forecasts its next pending event time from the persistent population records, the MIN over ranks plus this lag clips the step end (`time.source_event_publication_clip`, ordered with output events), and the source stage refuses an interval whose timed event exceeds the bound (fail closed). Requires a Part 2 `stellar_population_model` with `ssp_stochastic_sn_events = true` (expectation mode has no discrete event times). Steps are never shortened below the lag itself by this criterion. Restart: a checkpoint written before this key resumes only with the default `0`. Not numerically qualified. |
| `ssp_event_publication_mode` | `coarse_endpoint` \| `physical_event_barrier` | `coarse_endpoint` | Post-patch-53 (P1-TIME-01) explicit discrete-event publication-time contract. `coarse_endpoint`: the pre-existing contract of `ssp_max_event_publication_lag_years` (unchanged). `physical_event_barrier`: every global coarse step ends at the next global physical stochastic-SN event time plus the fixed barrier resolution `k_ssp_event_barrier_tolerance_years = 1 yr` (same guarded forecast and MIN reduction, `time.source_event_publication_clip`); forecast-covered events beyond that resolution fail closed. Requires a Part 2 `stellar_population_model`, `ssp_stochastic_sn_events = true` and `ssp_max_event_publication_lag_years = 0`. Deposition remains at the (now event-aligned) synchronized coarse endpoint; no intra-coarse-step fine-level barrier exists. Restart: a checkpoint written before this key resumes only with `coarse_endpoint`. Not numerically qualified. |
| (patch 53 constraint) `chemistry_metal_ion_elements` + `chemistry_adaptive_selection` | — | — | Refused unless `metal_cooling_mode = element_table` or `element_table_and_fine_structure`: demoted hybrid rows carry no ion ladder and take the ladder elements' cooling from the element table. See `docs/chui_data_staging.md` for the data fragments and `docs/time_integration_event_chronology.md` for the event-lag policy (`0` = extra bound disabled, not "zero lag"). |

`physics.enable_metal_diffusion` with an element-resolved composition sidecar
now selects the element-resolved mixing operator (Part 2 refused it).
Multi-rank metal diffusion remains refused (named blocker: no per-subcycle
remote interface exchange).

## CHUI Part 3 Milestone I — `numerics.amr_time_stepping`

`synchronized` (default; every AMR level advances the coordinator interval)
or `recursive_subcycling` (Berger-Oliger: level L advances dt / r^(L - L_min)
with nested temporal ghost histories and per-level reflux; requires a 2:1
balanced hierarchy, validated across ranks). **2026-11-04:** supported on any
number of ranks (directed ghost exchange per level clock, remote coarse ghosts
interpolated in time, remote register halves merged into the coarse owner's
pending store; ranks without cells traverse every level). The hydro CFL
candidate of a level-L cell is relaxed by r^(L - L_min,global); gravity,
expansion, source, diffusion and chemistry candidates are NOT relaxed (those
operators run at the coarse cadence). A level-aware accepted-step CFL guard
runs before the sweep. Event `time.timestep_limiter` records the limiting
criterion and level offset. Source only, NOT RUN — USER-RESERVED.

Metal diffusion (`physics.enable_metal_diffusion`) is supported on several
ranks for the element-resolved composition operator (unique-owner interface
fluxes); the legacy total-Z scalar operator without the composition sidecar
remains single-rank and is refused explicitly on several ranks.

### C04 sampled shadow hydrodynamics (mandatory v10 source requirement; experimental/unverified)

The existing `[numerics]` parameter-file section now accepts:

| Key | Default | Meaning |
| --- | --- | --- |
| `hydro_shadow_enabled` | `false` | Enable independent CTU/PPM diagnostic on eligible sampled hydro patches |
| `hydro_shadow_cadence_steps` | `16` | Positive coordinator-step interval for sampling |
| `hydro_shadow_seed` | `0` | Deterministic patch/epoch selection seed |
| `hydro_shadow_max_patches_per_rank` | `2` | **Legacy key interpreted as the GLOBAL top-K of physical sample regions** (AMR patches and fixed-grid lattice tiles alike), not a per-rank count (0 disables sampling) |
| `hydro_shadow_max_storage_cells_per_rank` | `8192` | Per-rank cap including sampled ghost slots |
| `hydro_shadow_max_workspace_bytes_per_rank` | `67108864` | Per-rank bound on private state and scratch reservations |

All fields enter the normalized configuration/provenance record (no key was
added or renamed in revision 6). Shadow samples never update accepted
physical state. Selection is a global top-K over **physical region keys**
(refinement level, global lattice origin, extent) ranked by a hash of key,
coordinator step and seed: AMR regions are production patches (one owner
rank each); fixed-grid regions are `8`-cell lattice tiles (production fixed
grid is single-rank; a multi-rank validation fixed grid submits no candidate,
counted as `skipped_region_split_across_ranks`). The same physical regions are
selected for any MPI decomposition. Per-rank storage/byte caps can refuse a
selected region; a refusal is counted and never replaced by another region.

The reference reuses production limiter, floors, gamma, dual-energy mode and
Riemann selection. Imported AMR ghosts (same-level, diagonal, coarse/fine, MPI)
receive endpoint values from the production ghost filler at the interval end
and are interpolated to the private midpoint; slots without a legal endpoint
are excluded through their dependency cones. Composition-enabled runs use a
private composition sink. With the T01 Strang split the full interval
(smooth thermochemistry/ISM/dust/SGS recomputed privately; diffusion, SGS
shear and discrete events as captured increments) is compared as well.
Results are published as `hydro.shadow_reference` at the acceptance barrier of
the next step. This contract is uncompiled/unverified; see
`docs/repair/chui_c04_rev5_cloud_source_closure.md`.

## MHD (`[mhd]`, `[mhd_nonideal]`, `[mhd_amr]`, `[mhd_io]`, `[mhd_performance]`)

Keys and defaults follow CHUI-MHD-REF-v1 section 12 and CHUI-MHD-PERF-v1
section 17 (`docs/architecture/chui_mhd_architecture_specification_v01.md`,
`docs/architecture/chui_mhd_memory_performance_specification_v01.md`).

**Runtime status (source pass 02, UNVALIDATED, never executed):** the
synchronized CPU reference path is source-implemented: `kHydroUpdate` runs the
D/H/I/H/D interval over the production leaf-AMR tiling (MPI halo/EMF/record
exchange, global-step retry ownership), with `cosmosim_restart_v26` and
`chui_science_snapshot_v7`. `mhd.enabled = true` is admitted only when every
predicate of `workflows::mhdProductionDispatchRefusal` holds; otherwise the run
is rejected at capability admission with the precise `MHD_UNSUPPORTED_PHYSICS`
reason. Required/refused combinations:

| Predicate | Requirement |
|---|---|
| `numerics.global_step_max_retries` | `>= 1` (the global-step transaction owns MHD retries: a numerically rejected step, with or without gas, is rolled back and retried at half the interval. Not supported with `treepm_pm_reuse_policy = stale_within_cadence`, whose reused mesh is not saved; a rejection then stops the run) |
| `numerics.hierarchical_max_rung` | `0` (one synchronized interval for all leaves) |
| `numerics.amr_time_stepping`, `mhd_amr.distributed_subcycling` | `synchronized`, `false` (tier `mhd_ref_amr_subcycled` not implemented) |
| `numerics.amr_regrid_mode` | any (pass 06: `automatic` applies every refine/derefine as one gas + magnetic transaction, `MhdRuntimeBridge::applyMagnetizedRegridPlan`; patch dimensions must be even; development status, unvalidated) |
| `parallel.decomposition_runtime_rebalance_enabled` | any (pass 06: AMR patch migration carries the authoritative face fluxes, wire v6; development status, unvalidated) |
| `numerics.hydro_shadow_enabled` | `false` |
| `mhd_performance.optional_gpu_backend` | `false` |
| `mhd_nonideal.coefficient_provider` | `constant` or `table` (`chemistry` refused). Pass 19 (M07-09): `table` with an active Part-2 composition is admitted for `thermochemistry_backend = fixed_hybrid`/`fixed_detailed` (cell-local, stage-consistent μ = M_c/P from the composition lanes, carried through interior, ghost and coarse/fine coefficient samples) and `analytic_reference` (model constant μ = 0.59 amu). `table` with an active composition is also admitted for `equilibrium_primordial`, where μ comes from the ionization equilibrium solved at each stage. All of these run on one or several ranks. Whole-patch execution of composition MHD currently exceeds the MP02 per-cell budget (`mhd_performance.mhd_scratch_max_bytes_per_active_cell` ≤ 512), so admission refuses such runs with `MHD_MEMORY_BUDGET_EXCEEDED` until tiled execution (Pass 21). Constant coefficients and composition-free runs are unchanged. No new key. |
| `physics.thermochemistry_backend` | any (pass 06: Part-2 admitted; stage-consistent SSPRK2 composition transport with stage donors; sources act on the thermal specific energy only; development status, unvalidated) |
| `observables.enabled`, `instruments.enabled` | `false` (pass 04, M04-02/M04-03: species-dependent products and publication inside `AnalysisHooks` before the global-step transaction commits) |
| `neutrinos.method` | not `linear_response` (pass 04, M04-01: combined retry of the spectral history unvalidated; `background_only` and `transfer_ratio` are admitted) |
| `mhd_io.output_divergence_diagnostics` | `true` (pass 04, M03-12: the flux-based `/MHD/Diagnostics` record is mandatory integrity output; `false` is refused at parse time) |
| Build | `COSMOSIM_ENABLE_HDF5=ON` (v26/v7 are the only magnetic IO authorities) |

The run also requires production AMR leaf coverage with explicit patch geometry
(a single-level tiling is a valid hierarchy); the legacy fixed-Cartesian path is
refused at the first `kHydroUpdate`. MHD never silently runs as ordinary hydro.

Dual energy (`[mhd]`, `docs/architecture/chui_mhd_dual_energy_contract_v01.md`):

| Key | Default | Meaning |
|---|---|---|
| `dual_energy` | `off` | `off`, `entropy_v1` or `entropy_shock_v1`. `entropy_v1` advects `rho s` and takes the thermal energy from it where `E - K - M` is unreliable; it adds one lane per cell to the MHD memory plan. `entropy_shock_v1` also keeps the heat of sensed shocks (contract section 8): it needs `reconstruction=ppm`, is sensitive to round-off in fast cold flow and is not qualified for science runs |
| `dual_energy_eta` | `1.0e-3` | Use `E - K - M` only if it is at least this fraction of the cell total energy; `(0, 1)` |
| `dual_energy_neighbor_eta` | `1.0e-3` | ... and at least this fraction of the largest total energy of the cell and its face neighbours; `[0, 1)`, `0` disables the neighbour test |

The thresholds are refused with `dual_energy = off`, and the three keys appear in the normalized configuration only
when it is on. A checkpoint therefore resumes only with the same mode and thresholds. Runs with `entropy_v1`,
non-ideal MHD and AMR together are unqualified (order B11).

Fresh-start magnetic seed (`[mhd_io]`, normalized only when `mhd.enabled`):

| Key | Default | Meaning |
|---|---|---|
| `initial_field_seed` | `none` | `none` (a v26 checkpoint must supply the field; a fresh start fails closed), `uniform`, `field_loop`, `circular_alfven`, `stochastic`, `imported_face_flux` (pass 06), `magnetized_shock` (pass 05: `B_y = +amplitude` for `x < center_x`, `-amplitude` otherwise; guide field from the uniform part) |
| `initial_field_uniform_b_{x,y,z}_comoving` | `0` | Uniform net-flux part `B_c` (normalized code units, `B_c = a_initial^2 B_phys`) |
| `initial_field_amplitude_comoving` | `0` | Vector-potential mode amplitude |
| `initial_field_length_comoving` | `0` | Loop radius (`field_loop`) or wavelength (`circular_alfven`); must be `> 0` for those seeds |
| `initial_field_center_{x,y,z}_comoving` | `0` | Loop centre; `center_x` is the reversal plane of `magnetized_shock` |
| `initial_field_path` | `""` | Pass 06: certified face-flux IC file (`chui_mhd_face_flux_ic_v1`: root attribute `ic_contract` + the v26 `/state/mhd` schema with `scale_factor = a_initial`); required iff `initial_field_seed = imported_face_flux` |
| `initial_field_random_seed` | `0` | SplitMix64 seed of the stochastic seed |
| `initial_field_k_max` | `0` | Stochastic modes `|k| <= k_max (2 pi / L)`, must lie in `[1,64]` for `stochastic` |
| `initial_field_spectral_index` | `0` | Stochastic amplitude spectral index |

Every seed is `Phi = Phi_uniform + C(A_edge)` on the real leaf topology
(divergence-free by construction, checked against `mhd` strict-CT tolerance);
a restored v26 field is never reseeded. Pass 05 (M05-05) supersedes the
pass-04 finest-lattice enumeration for every production seed: each seed has a
closed-form edge integral (`field_loop`, `circular_alfven`, `magnetized_shock`:
the potential component is constant along its edge, so `I = A L` is bitwise
additive; `stochastic`: exact `L sinc(k_d L/2)[c cos + s sin]` per mode with a
stable small-argument limit, additive to roundoff, algorithm id
`stochastic_fourier_closed_form_v2`). The stochastic seed is admitted
(immutable mode table, `kScratchArena`) and its mode x local-edge work is
forecast before construction; a forecast above `2^38` evaluations per rank is
refused. The value of a stochastic seed therefore differs from pass 04 by the
removed 3-point Gauss quadrature error (deterministic for a given seed).
Historical pass-04 text follows: every edge line
integral is the pairwise sum of the integrals over unit sub-edges of the
finest lattice present in the global hierarchy (integer-lattice start
points), so coarse and fine edge integrals are additive and coarse/fine
interface faces agree to roundoff for non-polynomial potentials. The
`field_loop` potential is a left-point line rule on that finest lattice. The
`stochastic` spectral index applies to the vector-potential mode amplitudes
(`|A_k| ~ |k|^index`, hence `|B_k| ~ |k|^(index+1)`); modes are drawn on the
Hermitian half space and projected perpendicular to `k`. Seeding happens once,
at the legal pre-step boundary `HydroAmrRuntime::initializeMagneticState`
(TimeCoordinator, before the first retry capture/timestep candidate/output);
the timestep candidate and `kHydroUpdate` refuse an uninitialized field
(pass 04, M03-11). `magnetized_shock` is implemented (pass 05). Pass 06:
`imported_face_flux` reads only the patch table plus this rank's leaves in
8 MiB hyperslabs (admitted first), certifies contract, units, provider SHA,
`a_initial`, per-patch divergence and full leaf geometry, and installs the
faces before the strict shared-face check at bind; cell-centred
`MagneticField` datasets are refused.
`mhd_io.output_face_flux` (bool, default `false`, pass 06): optional
authoritative `/MHD/FaceFlux` group in the v7 snapshot (same schema as v26
`/state/mhd`).

Pass 05 (M05-02) communication budget semantics:
Only MHD and composition traffic counts against this budget: the MHD communication leases, the composition owner map,
neighbour metadata and donor exchange. Other modules' buffers, such as gravity's TreePM arena, are limited by the memory
governor alone.
`mhd_performance.mhd_comm_budget_mib_per_rank` bounds ONE exchange round of the
MHD level stepper including the wire send staging, the received payloads, the
bounded all-to-all round buffers inside the transport, per-peer headers and
transport metadata. Rounds are split at item granularity (a large destination
is subdivided); only a single item (one ghost slab / face plane / edge box)
larger than the explicit maximum is refused. Pass 05 (M05-01): the 512
B/active-cell cap is unchanged; corrected formula values for one 32^3 leaf in
its own slot are 443.7 (PPM ideal), 425.6 (PLM ideal) and 503.5 (PPM
Hall-only) B/cell; super-stepping (Ohmic/ambipolar RKL2) single-leaf slots
exceed the cap and need several leaves per slot (`active_batch_target_patches`
smaller than the local leaf count).

`mhd.emf_scheme = uct_hll` (pass 04, M03-08, reconciliation R-UCT): the edge
EMF is UCT-HLL plus a face-consistency correction built from the actual
HLLD/HLLE/first-order face induction flux and the HLL flux on the UCT's own
PLM states, so aligned one-dimensional solutions reduce exactly to the face
flux used for the gas update (also for PPM). This is a numerical bug fix of
the pass-01/02 operator and changes magnetized trajectories (not MHD-off
runs); the snapshot v7 `EmfScheme` attribute reads `uct_hll_r_uct_v1`. Cell-centred IC fields are never
projected into face flux (`mhd_io.input_projection = reject`).

Compatibility rules:

* With `mhd.enabled = false` (default) the normalized configuration contains no
  `[mhd*]` section, so the normalized text and config hash are byte-identical
  to the pre-MHD schema. Any MHD key that differs from its default on a
  disabled run is rejected (it would otherwise be silently ignored).
* `mhd_ref_ideal_v01` requires `mhd_nonideal.enabled = false` and all operator
  flags false; `mhd_ref_nonideal_v01` requires `mhd_nonideal.enabled = true` and
  at least one of `ohmic_enabled`, `ambipolar_enabled`, `hall_enabled`.
* MHD requires `numerics.hydro_dual_energy = off` and is incompatible with
  `physics.star_formation_model = effective_multiphase_tng_like` only together
  with `mhd_nonideal.enabled = true` or a cosmic-ray model (not yet tested).
  Ideal MHD runs the closure (`docs/effective_multiphase_ism.md`, "With MHD").
  `mhd_amr.distributed_subcycling = true` and
  `mhd_performance.optional_gpu_backend = true` are rejected.
* Coefficient providers: `constant` takes `eta_ohmic_phys_cgs >= 0`, signed
  `eta_hall_phys_cgs`, `eta_ambipolar_phys_cgs >= 0` (cm^2/s, physical) and
  refuses a table path; `table` requires `coefficient_table_path`,
  `composition_id`, `grain_model_id` (optional `expected_table_sha256` pin) and
  refuses the constant keys; `chemistry` is rejected (no validated
  charged-carrier/collision/grain contract, amendment R5).
* Transport table contract `chui_mhd_transport_table_v1` (HDF5): root attribute
  `ContractId`; `/Axes/{LogDensityCgs, LogTemperatureK, LogMagneticFieldGauss}`
  (float64, `Units` = `log10(g/cm^3)`, `log10(K)`, `log10(G)`),
  `/Axes/{CompositionIds, GrainModelIds}` (strings),
  `/{EtaOhmicCgs, EtaHallCgs, EtaAmbipolarCgs}` float64
  `[nrho][nT][nB][ncomp][ngrain]` and `/BZeroLimit/{same}` float64
  `[nrho][nT][ncomp][ngrain]`, all with `Units = cm^2/s`. Ohmic/ambipolar must be
  finite and nonnegative, Hall finite; out-of-coverage queries are fatal.

Startup refuses `mhd.enabled=true` with `physics.enable_cooling=true` and
`physics.thermochemistry_backend=legacy_cooling` (both are the defaults): the magnetized update never applies the
legacy cooling source. Select a Part 2 backend or set `physics.enable_cooling=false`.

Example decks (UNVALIDATED, see headers): `configs/cosmo_cube/cube_mhd_ref_v01.param.txt`,
`configs/isolated_galaxy/disk_mhd_ref_v01.param.txt`. Both set `enable_cooling=false` until a Part 2 backend is
chosen (owner decision, 2026-12-24).

Temporary guard: startup also refuses `physics.rt_enabled=true` on more than one MPI rank when
`output.snapshot_layout` is `auto` or `single`, because the collective single-file codec has no radiation layout. Set
`output.snapshot_layout=sharded`.

## CHUI-RT-BH-AGN-REF-v1 options (pass 01, source only, UNVALIDATED)

Typed structs `PhysicsConfig::rt`, `PhysicsConfig::bh_engine`,
`PhysicsConfig::agn` (`include/cosmosim/core/config_rt_bh_agn.hpp`). All keys
live in `[physics]`. Full key table, units and refusal reasons:
`docs/rt_bh_agn.md`; compatibility mapping: amendment A1 in
`docs/architecture/chui_rt_bh_agn_compatibility_amendment_v01.md`.

* Disabled defaults (`rt_enabled = false`, `bh_engine_model = legacy_host_cell`,
  `agn_feedback_model = legacy_thermal_host`) leave the normalized text and the
  config hash byte-identical to the predecessor schema: the new blocks are
  emitted only when the corresponding model is enabled, and any non-default
  value on a disabled model is rejected as an inert key.
* Admission refuses (with the reason in the error): P1 backends/models
  (`rt_transport != m1`, `bh_supply_model = resolved_flux`, `bh_spin_model`,
  `bh_accretion_state_model`, `agn_magnetic_injection`, `agn_nozzle`),
  `rt_opacity_model = photoionization` with `mhd.enabled = true` (admitted without MHD since order C5, below),
  `rt_stellar_sources` (superseded 2026-11-27: now requires `rt_stellar_luminosity_table_*`, see the extended-physics section), `broad_uv_ir`/`agn_hard`
  profiles, RT with MPI > 1 / regrid / recursive subcycling / MHD, reduced c
  in cosmological modes, torque supply without an explicit `bh_torque_epsilon`,
  winds without disk-wind mass loading, velocities outside the declared
  nonrelativistic domain, legacy-only BH keys with `reference_v1`.
* Example decks: `configs/rt_bh_agn/isolated_cluster_reference_bh_agn.param.txt`,
  `configs/rt_bh_agn/grey_rhd_reference_rt.param.txt` (uncalibrated; exercise
  code paths only).

## CHUI-EXT-PHYS-REF-v1 extended-physics options (pass 01, source only, UNVALIDATED)

All keys are typed, validated at load (`validateExtendedPhysicsConfig`,
`src/core/config_extended_physics*.cpp`) and emitted in the normalized text
ONLY when their model is enabled (disabled runs keep byte-identical text and
config hash). Non-default values on a disabled model are rejected as inert.
Nothing here was compiled or executed in pass 01.

### `[cosmology]` relativistic background (S01/N01)

| Key | Default | Meaning |
|---|---|---|
| `radiation_background` | `none` | `none` (legacy flat matter+Λ) or `photons_neutrinos` |
| `t_cmb0_k` | `0` | present CMB temperature [K] (required > 0 when enabled) |
| `n_ur` | `0` | massless effective species (N_eff convention) |
| `ncdm_masses_ev` | empty | comma list, one massive eigenstate (g = 2) per entry |
| `ncdm_temperature_ratio` | `0` | T_ncdm/T_cmb: `instantaneous_decoupling` = (4/11)^(1/3) or a number (CLASS default 0.71611) |

With the background enabled `omega_matter` INCLUDES the present massive-neutrino density and the
closure Ω_γ + Ω_ur + Ω_m + Ω_Λ = 1 is strict (1e-10; the error names the required `omega_lambda`).
Requires a cosmological mode and `a_begin` after matter–radiation equality. Massive eigenstates require
an explicit `[neutrinos] method`.

When the background is enabled, gas Compton exchange with the CMB uses T = `t_cmb0_k` (1+z). With
`radiation_background = none` it uses 2.7255 (1+z) K. Migration note: runs that declare a `t_cmb0_k`
other than 2.7255 now cool differently from earlier builds, which ignored the key in this term.
The public defaults `RateEnvironment::t_cmb0_k`, `ThermochemistryConfig::t_cmb0_k` and the second
argument of `comptonCoolingCoefficient` keep existing callers unchanged.

A `chui_v1` transfer table may declare `h`, `omega_b` and `omega_cdm` header keys. A declared value
that differs from the run by more than 1e-6 relative is refused. Tables without the keys still load.
`omega_b` and `omega_cdm` are density parameters Ω, not Ωh².

### `[neutrinos]` (N02–N05)

`method` = `none | background_only | transfer_ratio | linear_response | particles | delta_f`
(`particles`/`delta_f`: see below). `table_format` = `chui_v1 | class_tk |
camb_transfer`, `table_gauge` = `synchronous | newtonian`, `table_paths`, `table_sha256`,
`table_redshifts` (strictly decreasing, ≥ 2 epochs; transfer ratio: bracket [z_end, z_begin]; linear
response: bracket z_begin), `response_k_bins` [8, 4096], `response_history_capacity` [16, 1048576],
`response_max_mean_velocity_c` (linear response; required in (0,1)), `response_k_min_h_mpc`,
`response_k_max_h_mpc` (must cover the PM mesh). Linear response: Newtonian gauge, no CAMB, degenerate
masses. Both PM models: periodic host PM only (`parallel.gpu_devices = 0`).

`particles` and `delta_f` (order A9) take neutrino particles from the IC file as `PartType2` (position, bulk
velocity, rest mass, ID; `delta_f` also `CHUI_NeutrinoDensityContrast`). They use no `table_*` or `response_*`
keys. Their own gravity acts through the PM mesh only (no Gaussian split, never the tree), so it is limited to
the mesh resolution. Neutrinos still feel cold matter through PM plus tree, so the two forces are not equal and
opposite below a few PM cells.

For `delta_f` the IC file must place the neutrino markers with number density proportional to `1 + delta_i`,
where `delta_i` is the `CHUI_NeutrinoDensityContrast` value, at equal rest mass per eigenstate. Uniformly placed
markers with a non-zero contrast give `delta/(1+delta)` instead of `delta`. CHUI does not check or correct this.

| Key | Default | Meaning |
| --- | --- | --- |
| `particle_max_drift_cells` | none, required > 0 | Largest rms neutrino comoving move per step, in PM cells. |
| `particle_seed` | `1` | Seed of the thermal momenta, which depend only on (seed, particle ID). |
| `profile_bins` | `0` | Logarithmic shells of the halo neutrino profile; `0` turns it off. |
| `profile_r_min_mpc_comoving`, `profile_r_max_mpc_comoving` | `0` | Inner and outer shell radius. |
| `spectrum_mesh` | `0` | Cubic mesh of the cold, cross and neutrino power spectra: a power of two in [8, 512], `0` off. Every rank holds two full meshes; cubic box only. |

Refused for now: hierarchical rungs, zoom correction, non-periodic boundaries, MHD, GPU devices and generated ICs.
`mode.ic_part_type2_policy` must stay at `reject`, because CHUI assigns `PartType2` itself.

### `[cosmic_rays]` (CR01–CR08)

`model` = `none | grey | two_moment | spectral`; every non-`none` value is still refused (kernels exist, no MHD
CR stage / persistence lanes; see the extended-physics ledger).

`model = grey` keys, checked before that refusal. Each is required with no default unless marked, and each is an
error with `model = none`:

| Key | Meaning |
| --- | --- |
| `kappa_parallel_cm2_s`, `kappa_perpendicular_cm2_s` | Proper diffusivities, cm^2/s, >= 0. |
| `weak_field_threshold_gauss` | Proper field strength, > 0. Below it diffusion is isotropic with `kappa_parallel` and nothing streams. |
| `streaming` | `true` or `false`; optional, default `false`. The speed is the Alfven speed from the **total** gas density, which underestimates it in mostly neutral gas. |
| `streaming_length_cm` | Proper regularization length, > 0; only with `streaming = true`. |
| `supernova_energy_fraction` | Share of the total supernova energy, [0, 1], taken from heat only. Standard decks use 0.1. |
| `agn_thermal_energy_fraction` | Share of the AGN thermal channel, [0, 1]. Standard decks use 0. |
| `losses` | `table` or `none`. `none` is for tests only, never science decks. |
| `loss_table_path`, `loss_table_sha256` | The `chui_cr_loss_rates_v1` table; only with `losses = table`. |

Cosmic ray energy starts at zero; only protons are followed.

### `[observables]` (L/C/RA, inline read-only pipeline)

`enabled`, `interval_steps` (≥ 1), `los_axis` (`x|y|z`), `sightlines_per_side` [1, 4096],
`output_stem` (plain stem), products `lyman_alpha_forest` (cosmological; `forest_profile` =
`voigt|doppler_only`, `forest_pixels` power of two ≥ 16, `forest_pdf_bins`), `hi_cube` (`hi_spin_model` =
`saturated_kinetic|collisional_table`, `hi_transfer` = `full_optical_depth|optically_thin`, `hi_channels`,
`hi_velocity_half_width_km_s`, `hi_collision_table_path`/`_sha256` for the table model; cosmological runs
need the CMB background), `sz_maps`, `dispersion_map`. Requires a Part 2 thermochemistry backend (species
lanes).

With several MPI ranks each rank traces only the leaf patches it owns (`patches.owning_rank`) and the root
orders one bounded batch of sightlines at a time, refuses a gap or an overlap between ranks, runs the line, SZ
and dispersion kernels and alone writes and publishes the products. Products agree with a single-rank run of
the same leaf tiling to round-off (`integration_distributed_rays_mpi_np{1,2,4}`). A sightline lying in a cell face
takes the upper side on every rank count. Ranks exchange raw sample
records, so they must share one architecture.

`max_product_mib` (default `65536`, i.e. 64 GiB; corrective pass 04, A01-02) is the explicit on-disk size
limit of one epoch's products; a deck whose forest/cube/map (and lower-bound visibility) volume exceeds it is
refused at admission. Run-time RAM is independent of this limit: products are streamed in row batches whose
size the memory governor bounds (`observables.pipeline_epoch`, class `diagnostic`). Products are staged under
`<output_directory>/.chui_observables_staging/step<N>/` and published (manifest last) only after the
global step that produced them was accepted (A02-05). Since pass 04 the forest flux and the HI cube are
channel averages of the emergent quantity (composite Gauss–Legendre, sub-intervals ≤ b_min/4), the forest
power uses the common ensemble mean, and the HI cube FITS axis order is `[VRAD, x, y]` (spectral axis fastest).

### `[instruments]` (O01–O05)

`enabled`, `backend` = `direct_rime | oskar_export | accelerated` (accelerated refused),
`station_layout_path`/`_sha256` (text `name E N U`), `latitude_deg`, `longitude_deg`,
`phase_centre_ra_deg`, `phase_centre_dec_deg`, `hour_angle_start_deg`, `integration_s`, `time_steps`,
`time_subsamples`, `channel_subsamples` [1, 64], `sefd_jy` (0 = noiseless), `noise_seed`, `beam` =
`none|gaussian|airy` (+ `beam_fwhm_deg`, `beam_reference_mhz` / `dish_diameter_m`), `source_distance_mpc`
(isolated runs only). Observes the `observables.hi_cube` product of the same step. `oskar_export` publishes
its inputs as a folder product, listed as one `member` of the observables manifest.

### `[lightcone]` (EXP-S03-b, evolving lightcone recorded during the run)

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | When `false`, every other key must keep its default. |
| `observer_x_mpc_comoving`, `_y_`, `_z_` | `0` | Observer position in the periodic box. The observer sits at `numerics.a_end`. |
| `axis_theta_deg`, `axis_phi_deg` | `0` | Centre of the field of view (theta from +z in [0, 180], phi from +x toward +y). |
| `field_of_view_deg` | `0` | Full side of the square gnomonic field, in (0, 120]. |
| `pixels_per_side` | `0` | Rays per side, [1, 4096]. |
| `max_redshift` | `0` | Earliest emission recorded; `1/(1+max_redshift)` must be below `numerics.a_end`. |
| `output_stem` | `lightcone` | Plain file stem. |
| `max_product_mib` | `65536` | Limit on the shell and map files. |

Requires a cosmological comoving run, `integrator_time_variable` `scale_factor` or `log_scale_factor`,
`physics.thermochemistry_backend` `fixed_hybrid` or `fixed_detailed` (the backends that store species),
`numerics.hierarchical_max_rung = 0`, and gas leaf patches that tile the whole box.
A run never deletes the lightcone of an earlier one: rerunning into the same directory is refused (see the
resume rules in `output_schema.md`). The maps are Compton-y, electron optical depth, kSZ and dispersion measure.
There is no full-sky
(HEALPix) pixelization and no line, lensing or ISW product. The periodic box is tiled with a fixed
orientation, so structures repeat along long rays; the summary file records how often.

### `[physics]` addition (F02)

`rt_stellar_luminosity_table_path`, `rt_stellar_luminosity_table_sha256` (schema
`chui_ssp_group_luminosity_v1`): required by `rt_stellar_sources = true`, which is now admitted in
cosmological modes with the `ionizing3` profile (the previous FAIL_CLOSED refusal is replaced by these
requirements). The keys appear in the normalized text only when set.

Example decks: `configs/extended_physics/*.param.txt` (NOT RUN).

## CHUI-RT-BH-AGN-REF-v1 + RMHD corrective pass 02 (source only, NOT RUN)

New typed keys (all in `[physics]`, registry defaults, typed parse, validation and model-aware normalized
dump; full rationale in `docs/architecture/chui_rt_bh_agn_compatibility_amendment_v02.md`):

| Key | Default | Values | Dumped when | Meaning |
|---|---|---|---|---|
| `rt_rmhd_coupling` | `none` | `none`, `ideal_reference` | value ≠ `none` | combined nonrelativistic radiation–MHD profile (R09); `ideal_reference` requires `mhd.enabled=true`, `rt_allow_reference_models=true`, `mhd_nonideal.enabled=false`, `mhd_amr.distributed_subcycling=false`, `rt_integrator=imex_pd_ars`; RT + MHD with `none` is refused |
| `agn_jet_model` | `momentum_entrainment` | `momentum_entrainment`, `mass_loaded_disk` | `agn_jet_efficiency > 0` | A11: energy-constrained entrainment jet (speed derived; `agn_jet_velocity_km_s` must be 0) or velocity-constrained mass-loaded jet (requires `agn_jet_velocity_km_s > 0`, `bh_disk_wind_loading > 0`, `agn_wind_efficiency = 0`) |
| `agn_jet_tracer` | `false` | `true`, `false` | a jet channel; `thermochemistry_backend` other than `legacy_cooling` | C14: conserved jet material passive scalar on the gas (bounded [0,1], no chemistry, does not drive refinement). Mass-loaded jets add the injected mass; momentum-entrainment jets count all pushed gas. Snapshot `CHUI_JetMaterialMassFraction` and three history columns. A restart cannot switch it on or off (composition layout differs) |
| `agn_unresolved_policy` | `inject_unresolved_volumetric` | `inject_unresolved_volumetric`, `hold_until_resolved` | `agn_refinement_enabled = true` | A14: named unresolved closure vs retaining every mechanical budget until the support is resolved |

Ionizing radiation (order C5, 2026-12-29): `rt_opacity_model = photoionization` is admitted. It needs
`spectral_profile` `ionizing3` and species-evolving thermochemistry, and is refused with `mhd.enabled = true`.

* One implicit radiation solve owns the H and He ionization state, its recombination (case B, on the spot) and the
  H/He line, recombination and collisional cooling. The chemistry operator keeps metals, molecules and dust.
* The UV background of `uv_background_model` is applied inside that solve, with the configured self-shielding.
* With `rt_c_fraction < 1` matter absorbs at the physical speed of light (`E_gas + (c/c_hat) E_rad`). Long reduced-c
  substeps are first order in time; check convergence in `rt_c_fraction` for front speeds and ion fractions.
* Stellar and AGN spectrum tables are not shipped. Nothing here is scientifically validated.

Changed admission (pass 02):

* **A01** — `bh_epsilon_f` / `bh_feedback_coupling_efficiency` are dumped only for `bh_engine_model = legacy_host_cell`;
  reference-engine decks now reparse their own normalized text. Legacy and disabled normalized text and hash are
  unchanged. **Migration:** a `reference_v1` checkpoint written before pass 02 carries a normalized text with these two
  lines; its config hash differs from the pass-02 hash of the same deck (restart admission compares hashes).
* **A02** — `rt_opacity_model = constant_reference` is grey-only (`rtMatterCouplingCapability`); `ionizing3` +
  `constant_reference` is refused (it previously transported radiation through transparent gas). Consequently stellar
  RT sources (which require `ionizing3`) had no admissible opacity until photoionization was admitted (order C5).
* **A11** — pass-01 decks that set `agn_jet_velocity_km_s` with a jet must either remove it (default energy-constrained
  model; the normalized text gains `agn_jet_model = momentum_entrainment`) or select `agn_jet_model = mass_loaded_disk`.
* **A14** — `agn_refinement_enabled = true` requires `numerics.amr_regrid_mode = automatic` (requests are consumed by
  the production regrid's forced-refinement path).
* **A15** — with `reference_v1`, non-default `bh_seed_max_per_cell`, `bh_newton_g_si` or `bh_speed_of_light_si` are
  refused (the reference engine does not read them); `bh_duty_cycle_active_edd_ratio_threshold` is now honoured
  (time-weighted active duty cycle).
* Rank-local BH models are refused with `parallel.mpi_ranks_expected > 1`: `bh_merger_model = bound_pair` and
  `bh_dynamics_model = unresolved_chandrasekhar` (distributed pair arbitration / background statistics not implemented).
* RT + MHD is no longer a blanket refusal: it is admitted only through `rt_rmhd_coupling = ideal_reference` with the
  grey constant-opacity coupling (full c; RSLA in isolated modes), synchronized AMR, ideal MHD. See
  `docs/architecture/chui_rmhd_integration_specification_v01.md` §1 for the complete matrix.

Decks: `configs/rmhd/grey_rmhd_reference.param.txt`, `configs/rmhd/grey_rmhd_rsla_reference.param.txt`,
`configs/rmhd/isolated_cluster_agn_rmhd_proposed.param.txt`, `configs/rmhd/cosmological_zoom_grey_rmhd_proposed.param.txt`
(NOT RUN; required datasets named in each header). `configs/rt_bh_agn/isolated_cluster_reference_bh_agn.param.txt`
migrated (A11 jet model; AGN refinement disabled because the deck has no automatic regrid).


## Corrective pass 03 keys (RT/BH/AGN P1; NOT_RUN, NOT_QUALIFIED)

| Key | Default | Meaning / rules |
|---|---|---|
| `physics.bh_allow_unqualified_p1_models` | `false` | Explicit opt-in required by `bh_spin_model=kerr_thin_disk` and `bh_accretion_state_model=thin_slim_madau2014`. Refused as an inert key when no P1 model is selected |
| `physics.bh_spin_model` | `none` | `kerr_thin_disk` is now admissible: vector disk J, King alignment, Lense–Thirring torque (Cenci et al. 2021), Thorne cap. Requires the opt-in, `bh_disk_model=scalar_reservoir` and `bh_mass_ledger=relativistic_defect` |
| `physics.bh_spin_warp_xi` | `0.7` | Cenci et al. 2021 ξ, in (0, 10]. Only with `kerr_thin_disk` |
| `physics.bh_spin_disk_alpha` | `0.1` | Warped-disk α, in (0, 1). Only with `kerr_thin_disk` |
| `physics.bh_accretion_state_model` | `none` | New `thin_slim_madau2014` (Madau, Haardt & Dotti 2014 eq. 3, bounded by the thin binding energy). Requires `kerr_thin_disk`. `thick_thin_slim` stays refused |
| `physics.agn_jet_model` | `momentum_entrainment` | New `spin_bz`: Blandford–Znajek power (Tchekhovskoy et al. 2011) extracted from the BH spin. Requires `kerr_thin_disk`, `agn_jet_efficiency=0` and `agn_jet_velocity_km_s=0` |
| `physics.agn_jet_mad_flux_fraction` | `0.0` | φ_BH/47, in (0, 1]. Only with `spin_bz` |
| `physics.agn_jet_bz_kappa` | `0.053` | TNM2011 geometry factor, in (0, 0.06]. Only with `spin_bz` |

The new keys are written to the normalized dump only when selected, so
existing dumps are unchanged. Coefficient provenance:
`docs/architecture/chui_rt_bh_agn_coefficient_provenance_pass03_v01.md`.

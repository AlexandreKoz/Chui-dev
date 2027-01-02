# Radiation, black holes and AGN (CHUI-RT-BH-AGN-REF-v1, pass 01)

**Status:** source implementation, UNVALIDATED. No build, test, benchmark or
simulation has been run for this module (user-reserved source-only pass).
Nothing here is verified, calibrated or production-qualified. Detailed
coverage: `docs/architecture/chui_rt_bh_agn_implementation_pass01_status.md`;
decisions: `docs/architecture/chui_rt_bh_agn_compatibility_amendment_v01.md`.

## Model selection (`.param.txt`, `[physics]`)

| Key | Values (default first) | Meaning |
|---|---|---|
| `bh_engine_model` | `legacy_host_cell`, `reference_v1` | legacy host-cell Bondi/Eddington/thermal callback (unchanged) or the reference engine |
| `bh_supply_model` | `bondi_torque`, `bondi`, `bondi_angular_suppressed`, `torque`, `resolved_flux` (P1, refused) | requested supply at the disk boundary |
| `bh_disk_model` | `scalar_reservoir`, `instantaneous` | scalar viscous reservoir or the legacy-equivalent instantaneous comparator |
| `bh_mass_ledger` | `legacy_newtonian`, `relativistic_defect` | `dM_bh = dm0` or `dM_bh = (1-eps_acc) dm0 - E_spin/c^2` |
| `bh_eddington_cap` | `reference_rate`, `none` | inner inflow cap at `mdot_Edd,ref = L_Edd/(eps_ref c^2)`; must agree with `bh_use_eddington_cap` |
| `bh_dynamics_model` | `none`, `unresolved_chandrasekhar` | Tremmel-range Chandrasekhar correction |
| `bh_merger_model` | `none`, `bound_pair` | bound, converging/unresolved pairs only |
| `bh_seed_model` | `none`, `halo_fof`, `halo_fof_serial` | FoF halo seeding: `halo_fof` on any rank count, `halo_fof_serial` on one rank |
| `bh_spin_model`, `bh_accretion_state_model` | `none` (P1 values refused) | Kerr/BZ and accretion-state sources exist but are not admitted |
| `agn_feedback_model` | `legacy_thermal_host`, `channels_v1` | channels consume only the engine's pending budgets |
| `agn_*_efficiency` | `>= 0`, sum + `bh_epsilon_r` < 1 | fractions of `dm0 c^2` per channel |
| `agn_radiation_coupling` | `none`, `rt_transport`, `local_empirical` | radiative budget escapes, is transported once, or a declared fraction heats locally (mutually exclusive) |
| `rt_enabled` | `false`, `true` | on-the-fly multigroup M1 |
| `rt_spectral_profile` | `ionizing3`, `grey`, `broad_uv_ir` (refused), `agn_hard` (refused) | group edges (physical eV) |
| `rt_opacity_model` | `photoionization` (refused, see amendment A5), `constant_reference` | |
| `rt_integrator` | `imex_pd_ars`, `explicit_reference` | PD-ARS (He et al. 2024) or split comparator |
| `rt_c_fraction` | `(0, 1]` (1) | globally constant reduced speed; `< 1` refused in cosmological modes |

Units: kernel radii are PHYSICAL kpc (`*_kpc_phys`), masses code units
(`*_code`), times years, velocities km/s, opacities cm^2/g.

## Runtime state map

| Truth | Owner | Lifetime / persistence |
|---|---|---|
| Horizon mass, disk mass/composition/J, pending budgets, cumulative ledgers | `chui_bh_engine_v1` module sidecar (per BH particle ID) | restart (generic module block), migrates with the particle |
| Core particle IDs of each seed | `chui_bh_seed_cores_v1` module block (run level) | restart (generic module block), same on every rank |
| Radiation moments `E, F` per group | `SimulationState::radiation` (`RadiationMomentSoa`) | restart v27 `/state/radiation` |
| Gas mass/momentum/energy/composition | hydro lanes (unchanged authority); mutated only through `SourceTransactionBatch` | — |
| Magnetic face flux | MHD (never touched by BH/AGN/RT) | — |
| Transported photo-rates | derived cache (`RadiationPhotoRateCache`) | not persistent |

## Chronology (one source interval)

At the SourceRuntime discrete-event epoch (coarse interval end, hierarchy
synchronized): star formation → stellar returns/feedback → BH engine
(4 collective support rounds: radius bins, kernel statistics, counter-rotation,
withdrawal prepare/vote/commit) → disk/horizon/budgets → DF → mergers →
seeding → AGN injection (statistics round, commit round) → RT interval
(AGN radiative budget emitted exactly once; PD-ARS subcycles; staged commit).
The legacy BH callback does not run when `reference_v1` is selected.

## Seeding, dynamical friction and mergers across ranks (order C6)

The results do not depend on the decomposition.

* **Halo definition (`halo_fof`, order A31).** Friends-of-friends links dark matter only, with
  `analysis.halo_fof_linking_length_factor` (reference 0.2) times the mean dark matter spacing. Each owned leaf gas
  cell, star and black hole joins the group of its nearest dark matter particle (equal distances: the smaller ID).
  Gas, stars and black holes always join for seeding: `analysis.halo_include_gas`, `halo_include_stars` and
  `halo_include_black_holes` choose what the halo catalogue lists and do not change seeding. The seeding threshold
  applies to the total mass of the group; `analysis.halo_fof_min_group_size` counts dark matter particles. Gas
  particles only mirror the cells and are not members. The donor is the densest gas cell of the group, and the
  halo key is its minimum dark matter particle ID. `halo_fof_serial` is the same provider on one rank.
* **Ranks.** Ranks exchange only the dark matter near another rank's dark matter (bucket width at least the linking
  length) and the elements whose nearest dark matter particle may be remote. Each halo is summed on rank
  `label % world`. No rank gathers the particle catalog. The seed is created on the rank that owns the donor cell.
* **Seeded-halo memory (order A31).** Each seed remembers up to 32 dark matter particles of its halo, the ones
  nearest the seeding site. A halo is not seeded if a black hole belongs to it, or if it holds at least half of the
  particles remembered for one seed (the settings are `physics.bh_seed_core_particles` and
  `physics.bh_seed_core_retention`). So a halo stays seeded after its black hole leaves; after a split, only a part
  keeping at least half of a core is protected. The count and the limit are provisional reference values (owner,
  31 December 2026), after the tagged-mass limit of Bhowmick et al. 2021 (arXiv:2105.08055). Using central dark
  matter particles is CHUI's adaptation and is not validated against that paper. Particles are chosen by distance,
  not binding energy, which is not known at seeding. Black holes that no seed of this kind created (initial
  conditions, older restarts) have no core: their halo is protected only while they belong to it. The registry is
  the run-level block `chui_bh_seed_cores_v1`, identical on every rank. Each seed adds 280 bytes per rank. It
  supplements the exactly-once seeding transaction and does not replace it. A history-based tracker or another
  seeding model can replace the occupancy rule without changing the transaction.
* **Memory.** A seeding commit builds a second set of the particle tables and module sidecars, and a copy of the
  particle scheduler, before it publishes. Each rank admits them first (`bh.seed.staged_tables`, sized by
  `core::particleMigrationStagingBytes` plus three times the scheduler capacity). If any rank is refused, every rank
  refuses and nothing is published. `BhSeedingParameters::memory_governor` is optional; callers of
  `prepareHaloSeeding` that leave it null get no admission. Black-hole mergers use the same staged rebuild and do not
  admit it yet.
* **Seed composition.** The elements and metals removed from the gas are recorded in the new black hole's
  captured-composition ledger (`captured_element_mass_code`, `captured_metal_mass_code`, engine block schema 4).
  They do not enter the disk or feedback. A merger adds the two ledgers.
* **Friction.** Each rank returns its nearest candidates, the black hole's owner keeps the nearest (ties by
  particle ID) and sends each reaction back to the particle's owner. All black holes see the same pre-friction
  particles and their reactions add.
* **Mergers.** Candidates go to ranks whose black-hole box lies within the merge radius. A pair merges when each
  is the other's best remaining partner, repeated until no pair is left. This gives the set of the one-rank greedy
  most-bound-first selection. The absorbed record moves to the survivor's rank.
* **Atomicity.** Every fallible step of seeding and merging is staged and voted on by all ranks before the first
  write. On failure every rank throws and no seed or merger is published. Stages of the interval that committed
  earlier (accretion, friction) stay committed.
* **Not modelled:** gas drag, a friction limit on the global timestep, the specification's local tidal context
  for mergers, recoil and delayed binaries.

## Known limitations (pass 01)

See the gap ledger in the status document. In particular: photoionization RT,
stellar RT sources, multi-rank RT, RT with regrid, P1
spin/state/jet-power models, nozzle and magnetic injection are refused at
admission; no science-snapshot export of the
new BH lanes; no measured accuracy of anything.

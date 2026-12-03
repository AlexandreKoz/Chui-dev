# CHUI RT/BH/AGN compatibility amendment v03 (corrective pass 03)

Supersedes nothing. It amends v01/v02 only where stated. The frozen
specifications are unchanged (SHA-256 values in the pass-03 preflight).
**Evidence state:** SOURCE ONLY, NOT_RUN, NOT_QUALIFIED.

## C1. Configuration keys (all `.param.txt`, typed, validated, dumped only when selected)

| Key | Type / default | Rule |
|---|---|---|
| `physics.bh_allow_unqualified_p1_models` | bool / false | Required when a P1 BH model is selected. Refused (as an inert key) otherwise |
| `physics.bh_spin_model = kerr_thin_disk` | existing enum, now admissible | Requires the opt-in above, `bh_disk_model=scalar_reservoir` and `bh_mass_ledger=relativistic_defect` |
| `physics.bh_spin_warp_xi` | double / 0.7 | (0, 10]. Only with `kerr_thin_disk` |
| `physics.bh_spin_disk_alpha` | double / 0.1 | (0, 1). Only with `kerr_thin_disk` |
| `physics.bh_accretion_state_model = thin_slim_madau2014` | new enum value | Requires `kerr_thin_disk`. `thick_thin_slim` stays refused |
| `physics.agn_jet_model = spin_bz` | new enum value | Requires `kerr_thin_disk`, `agn_jet_efficiency = 0` and `agn_jet_velocity_km_s = 0` |
| `physics.agn_jet_mad_flux_fraction` | double / 0.0 | (0, 1] for `spin_bz`. φ_BH = 47 f |
| `physics.agn_jet_bz_kappa` | double / 0.053 | (0, 0.06] for `spin_bz` |

Normalized-dump compatibility: existing decks produce byte-identical dumps.
The new lines appear only when the opt-in or `spin_bz` is selected.

## C2. Module sidecars

* `chui_bh_engine_v1` stays at **schema 2**, with no new fields. Flag bits
  9–12 (counter-aligned disk, slim state, binding-limited, NR remnant) were
  reserved-zero before. Pass-02 rows read them as 0.
* New `chui_agn_refinement_queue_v1` (schema 1, run-persistent,
  non-particle-indexed, fixed 104-byte rows `AgnRefinementQueueRecord`). It
  is absent in runs without AGN refinement. Readers refuse any other
  schema or size.

## C3. Public interface changes (`include/cosmosim/**`)

| Interface | Change | Migration |
|---|---|---|
| `SourceRuntime::agnRefinementRequestPoints()` | **removed** | Use `physics::loadAgnRefinementQueue(state)` |
| `ModuleSidecarRegistry::prepare/publish`, `PreparedBlock` | added | Transactional sidecar replacement; `upsert` unchanged |
| `BlackHoleEngineStore::buildBlock` | added | `store()` = `upsert(buildBlock())`, unchanged behavior |
| `RadiationRuntime::prepareInterval/publishInterval`, `RadiationIntervalCandidate` | added | `advanceInterval` = prepare + publish |
| `prepare/publishAgnRadiationReceipts` | added | `commitAgnRadiationReceipts` kept as composition |
| `RadiationLocalResult` | added `gas_internal_energy_change`, `radiation_energy_change` | Existing fields keep their meaning (now direct increments) |
| `PhotochemistryCell` / `PhotochemistryResult` | optional joint-recombination inputs/outputs | Default off: identical behavior |
| `RadiationRuntimeSettings::joint_recombination` | added, default false | — |
| `AgnRefinementRequest` | added `interval_index`, stored widths | Aggregate initializers of the first six fields unchanged |
| `BhSpinIntervalInputs/Result`, `evolveBhSpinInterval`, `madau2014SlimLuminosityRatio`, `cenci2021AlignmentTimeMyr`, `BhRemnantInputs/Result`, `barausseRezzollaRemnant` | added | — |
| `BlackHoleEngineParameters` | added `msun_per_mass_code`, `myr_per_time_code`, `bz_*` | Filled by `makeBlackHoleEngineParameters` |
| `BhEngineIntervalReport` | added spin/BZ/NR counters | — |
| `BhCollectiveFailure`, `collectiveStage`, fault injection | added | — |

## C4. Behavior changes that are bug fixes

1. The grey momentum four-force drag term is now (kF−kP) vE/c (was kF vE/c;
   PR-RT-05). Grey RHD/RMHD results with absorption and v ≠ 0 change.
2. RT boundary flux terms are now multiplied by 1/a (they were missing the
   factor in cosmological frames).
3. The RT conservation gate is global (E01). Distributed runs that were
   falsely refused are now admitted when globally conservative.
4. `bh_seed_provider.cpp` used an undeclared identifier (`parameters`); it
   now uses `par`.

## C5. Reproducibility impact

Config loading: new keys, identical dumps for existing decks. Restart: a new
optional sidecar module; mixed RT/non-RT rank files are now refused.
Scheduling: unchanged order (named Lie policy). Rank coordination: more
agreement votes per epoch (one per guarded stage), deterministic
rank-ordered reductions for the RT ledger. Results of the BH/AGN/RT
transactions are unchanged when nothing fails, except for the bug fixes in C4.

# CHUÍ RT/BH/AGN + RMHD — corrective pass 02 preflight

**Campaign:** CHUI-RT-BH-AGN-REF-v1 + radiation–MHD integration amendment, pass 02.
**Mode:** feature/repair implementation, SOURCE ONLY. No configure, compile, test, simulation or benchmark
was run (pass-specific exception to the AGENTS.md §10 evidence floor granted by the user's charter §0.1).
Every authored test is `NOT_RUN`; nothing is validated or qualified.

## 1. Repository and baseline

| Field | Value |
|---|---|
| Repository | `AlexandreKoz/Chui-dev` (`origin` = GitHub via the session proxy) |
| Development base | `origin/main` @ `76961464842ce70cca07451b97b05e1834130121` (2026-12-02 13:41 -0300, "Merge pull request #154 … MHD corrective pass 09") — fetched and confirmed equal to the local branch start |
| Isolated branch | `claude/upbeat-newton-d2usix` (session-mandated push target; the charter's suggested `feature/rt_bh_agn_rmhd_corrective_pass02` is not pushable from this session) |
| Worktree at start | clean (`git status`: nothing to commit) |
| CI triggers | `.github/workflows/ci.yml`: `pull_request`, `push` to `main`, nightly cron, manual dispatch. A push to the isolated branch triggers nothing; no PR is opened. |
| Reference snapshot | `Chui-dev-main(17).zip` (not supplied as a file; the live base already contains MHD pass 09, i.e. it is at least as new as archive 17). Archive line anchors in the audits were re-traced against live HEAD; live line numbers are recorded in the status ledger. |

## 2. Input hashes (SHA-256)

| Input | SHA-256 |
|---|---|
| Upload `chui_rt_bh_agn_rmhd_claude_pass02_package.zip` | `940b28e8cc0007edfdf09467903bd66261138b902f4c8289680b3892c3bdafcd` |
| `chui_rt_bh_agn_rmhd_corrective_claude_pass02_v01.md` (charter) | `4ea49b0214c8655673edecce8070f58fab392369fadedc277cde62158b203691` |
| `chui_rt_bh_agn_full_specification_audit_20261202_v01.md` (latest audit) | `23367d9047cb0d246738ff46c5c92d312c922e9d17a9268845db8002ad3a0e9f` |
| `chui_rt_bh_agn_full_specification_audit_20261128_v01.md` | `e3bd8e712c60ded70b75032eac17a8bac91a24ef70fe886f88268cca205fe206` |
| `chui_rt_bh_agn_independent_audit_pass01_v01.md` | `512c6c0dc4d0bcb4f2568dc3f42cd648a8ede100b5f632fd076b6ae8072b7a3a` |
| `chui_rt_bh_agn_bulk_implementation_claude_v01.md` (previous charter) | `fbcfb19dc7b5820935d8f6dff9cf6d90cb444832b0a04d88dc740e2122929858` |
| `chui_rt_bh_agn_master_design_v01.md` | `bfc50a8033600f1deee40d66f564bcf2e5680e6f75f869ef597ff9914dcbc39c` |
| `chui_radiative_transfer_architecture_specification_v01.md` | `c93a462344db4a8d9dbc66817fe7e36e22b361f895b0d13aad9d17718a101d16` |
| `chui_black_hole_accretion_spin_specification_v01.md` | `ac5f595c91bed798a6ac9c21fa962f73d2f7037261cbfce5270d38e634140b7d` |
| `chui_agn_feedback_amr_specification_v01.md` | `eae18b9e793037074dd4a2c582d3ffca6e842992a90eb2832b13218c273ad2dd` |
| `chui_rt_bh_agn_memory_performance_specification_v01.md` | `160216c6ffffa5d6328e8567c5da35c550d552e9d4919161f18c03ddb9cb31d8` |
| `chui_mhd_architecture_specification_v01.md` (frozen standalone MHD) | `00d27c2e38d0cfbef6268defa2955b79a94b662f911773e0443713526f6cbbce` |
| `chui_mhd_memory_performance_specification_v01.md` | `2019efed175251e2d153de8caea684a3c15a2262a21a7d4c347bfc2c3c9e2f7b` |

The five specification files in the package are byte-identical to the copies in `docs/architecture/` (verified
by hash). The specifications are NOT edited in this pass.

## 3. Live owners traced (configuration → runtime → persistence)

| Concern | Authority (live path) | Callers / persistence |
|---|---|---|
| Typed config + normalized dump | `src/core/config.cpp` (registry ~1860–1900, dump ~4150–4290, parse ~5750–5860), `src/core/config_rt_bh_agn.cpp` (admission) | `loadFrozenConfigFromString`, normalized text → config hash → restart admission |
| BH reference engine | `src/physics/black_hole/bh_engine.cpp` (`BlackHoleEngine::advanceInterval`), record `chui_bh_engine_v1` (`bh_engine_state.hpp`, particle-indexed module sidecar, schema 1) | bridge; module-sidecar migration and native restart block |
| BH seeding | `bh_seed_provider.cpp` (`applyHaloSeeding`), serial FoF provider in the bridge | bridge → `SourceRuntimeImpl` appends scheduler elements, `newly_created_particle_ids` |
| AGN injection | `src/physics/agn/agn_injection.cpp` (`AgnFeedbackInjector::apply`) | bridge |
| Gas source transactions | `src/physics/source_transaction.cpp` (`SourceTransactionBatch`) | BH withdrawal, seeding, AGN |
| Radiation runtime | `src/radiation/radiation_runtime.cpp` (`RadiationRuntime::advanceInterval`, low-storage PD-ARS, staged commit), topology/halo/reflux `radiation_transport.cpp` | bridge |
| AGN / stellar RT sources | `radiation_sources.cpp`, `radiation_stellar_sources.cpp` | bridge |
| Bridge (single interval coordinator) | `src/workflows/internal/rt_bh_agn_bridge.cpp` (`RtBhAgnSourceBridge::executeDiscreteEpoch`) | `SourceRuntimeImpl` discrete source events (`source_runtime.cpp` ~2640–2775) |
| Thermodynamic caches | `hydro::refreshGasThermodynamics` (single refresh contract; `notifyGasThermodynamicMutation` epochs) | source runtime after the bridge |
| Population ledger | `TimeCoordinator` (`m_newly_created_particle_ids`, `expected_global_particle_ids` rank shard, time_coordinator.cpp ~1529); completion check `reference_workflow.cpp` ~1046–1100; migration checks `migration_balance_runtime.cpp` ~1723 | — |
| MHD state | `core::MagneticFaceSoa` (face-integrated comoving flux; Lorentz–Heaviside); gas thermal energy stays `GasCellSidecar::internal_energy_code` (specific, thermal only); the MHD adapter (`mhd_runtime_adapter.cpp` ~440–525) forms `E = ρu + ρv²/2 + |B|²/(2a)` on load and recovers `u` on store | `/state/mhd` (restart v26) |
| Restart | `src/io/restart_checkpoint.cpp`: v25 base, v26 = +`/state/mhd`, v27 = +`/state/radiation`; exact-version tests at `requireMhdGroupForSchema` (~805), writer selection (~4076), expected-schema verify (~4662), reader (~5143, ~5235), digest flags (~5456) | — |
| Memory | `core::MemoryGovernor` reservations (`reserve/commit/reconcileBaselineOwnedAndRelease`) | bridge, RT runtime, regrid remap |

## 4. Schema and contract versions at base

| Contract | Version at base | Pass-02 decision |
|---|---|---|
| Restart | v25 (neither), v26 (MHD), v27 (RT) | Add **v28 = v25 + `/state/mhd` + `/state/radiation`** (unallocated at base; verified by search). v25/v26/v27 layouts and digests unchanged. Dispatch moves to a capability table. |
| `chui_bh_engine_v1` record | schema 1 | Schema 2 appends trailing fields (emission/mechanical cursors, birth epoch, time-weighted duty, accepted RT emission); schema-1 rows are read and zero-extended; written as schema 2 only by runs that select the reference engine. |
| Radiation restart group | group schema 1 | unchanged |
| Config | `.param.txt` typed registry | A01 dump becomes model-aware; new keys only with registry/parse/validate/dump/docs/tests |

## 5. Dependency ordering (implementation order)

1. Admission and identity (A01, A02 capability matrix incl. RMHD rows, A15 inert keys).
2. Transaction authority (A09) — prerequisite for A05/A07.
3. Population events (A03/A04) — TimeCoordinator ledger + seeding epoch.
4. AGN corrections (A05/A06/A11/A14) on the hardened transaction.
5. Radiation source quote/receipt (A07), capacity (D01), collective prepare (D02), commit preallocation (D04), stage-weighted
   boundary ledger (A08/D05), geometry identity (D06/A13), cache refresh before RT (A10), photon knots (N03).
6. RMHD: specification document, magnetized gas view in the RT exchange, joint admission, joint memory, v28 restart.
7. Tests, decks, documentation, ledger.

## 6. Proposed compatibility decisions (recorded in amendment v02)

* A01: legacy-only BH keys are dumped only when the legacy BH engine is selected; legacy/disabled normalized bytes unchanged.
* A02: `constant_reference` is grey-only; ionizing profiles require `photoionization` (still fail-closed for production).
* A11: new key `physics.agn_jet_model` (`momentum_entrainment` default, `mass_loaded_disk`); `agn_jet_velocity_km_s`
  is legal only with `mass_loaded_disk`. Changes the normalized text of `channels_v1` decks (unqualified reference mode;
  migration note in `docs/configuration.md`).
* RMHD: new key `physics.rt_rmhd_coupling` (`none` default, `ideal_reference`). Joint RT+MHD admission only with
  `ideal_reference`, ideal MHD, synchronized AMR, `rt_allow_reference_models=true`. Restart v28.
* BH engine record schema 2 (trailing fields; schema 1 readable).

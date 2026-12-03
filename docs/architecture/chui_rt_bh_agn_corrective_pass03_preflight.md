# CHUI RT/BH/AGN + RMHD corrective pass 03 — preflight

**Mode:** feature implementation with explicit corrective phases (AGENTS.md §2).
**Evidence state:** SOURCE ONLY. Nothing in this pass was configured, compiled,
executed, tested, simulated or benchmarked (user source-only exception to
AGENTS.md §10). Every authored test is NOT_RUN; every science model is
NOT_QUALIFIED.

## 1. Repository, base and branch

| Item | Value |
|---|---|
| Repository | `AlexandreKoz/Chui-dev` (`origin`) |
| Base | `origin/main` = `95e3c4bc2c8347102947dd21a22f689ad183c734` (merge of PR #155) |
| Pass 02 presence | Pass 02 head `01cb7691bd13934e80b43bb342682ca116295096` is an ancestor of the base (`git merge-base --is-ancestor` true); reported Pass 02 base `7696146` also present |
| Working branch | `claude/fervent-dirac-bunpej` (platform-mandated isolated branch for this session; the charter's suggested `feature/rt_bh_agn_rmhd_corrective_pass03` cannot be pushed from this session) |
| Worktree at start | clean |
| CI trigger check | `.github/workflows/ci.yml` triggers on `pull_request`, `push` to `main` and a nightly schedule; pushing the isolated branch triggers no workflow |

## 2. Input package (SHA-256, first 16 hex)

| File | SHA-256 |
|---|---|
| `chui_rt_bh_agn_rmhd_corrective_claude_pass03_v01.md` (charter) | `b6ddf49110d80e56` |
| `audits/chui_rt_bh_agn_rmhd_independent_audit_pass02_20261202_v01.md` | `700e2eb1af70c67b` |
| `reports/claude_pass02_after_action_report.txt` | `3c3ca4fcb70ab64d` |
| `prior_package/chui_rt_bh_agn_full_specification_audit_20261202_v01.md` | `23367d9047cb0d24` |
| `prior_package/chui_rt_bh_agn_full_specification_audit_20261128_v01.md` | `e3bd8e712c60ded7` |
| `prior_package/chui_rt_bh_agn_independent_audit_pass01_v01.md` | `512c6c0dc4d0bcb4` |
| `prior_package/chui_rt_bh_agn_rmhd_corrective_claude_pass02_v01.md` | `4ea49b0214c86556` |
| `prior_package/chui_rt_bh_agn_bulk_implementation_claude_v01.md` | `fbcfb19dc7b58209` |

Frozen specifications: package copy and live repository copy compared by
full SHA-256 — all identical, and unchanged by this pass:

| Specification | SHA-256 |
|---|---|
| `chui_rt_bh_agn_master_design_v01.md` | `bfc50a8033600f1deee40d66f564bcf2e5680e6f75f869ef597ff9914dcbc39c` |
| `chui_radiative_transfer_architecture_specification_v01.md` | `c93a462344db4a8d9dbc66817fe7e36e22b361f895b0d13aad9d17718a101d16` |
| `chui_black_hole_accretion_spin_specification_v01.md` | `ac5f595c91bed798a6ac9c21fa962f73d2f7037261cbfce5270d38e634140b7d` |
| `chui_agn_feedback_amr_specification_v01.md` | `eae18b9e793037074dd4a2c582d3ffca6e842992a90eb2832b13218c273ad2dd` |
| `chui_rt_bh_agn_memory_performance_specification_v01.md` | `160216c6ffffa5d6328e8567c5da35c550d552e9d4919161f18c03ddb9cb31d8` |
| `chui_mhd_architecture_specification_v01.md` | `00d27c2e38d0cfbef6268defa2955b79a94b662f911773e0443713526f6cbbce` |
| `chui_mhd_memory_performance_specification_v01.md` | `2019efed175251e2d153de8caea684a3c15a2262a21a7d4c347bfc2c3c9e2f7b` |
| `chui_rmhd_integration_specification_v01.md` (retained historical; v02 addendum written this pass) | `794bfdd184bd174a73b5c31aa9241a0a3d2694fdc7f93440cd4109a04e10ea0e` |

Differences from archive 19: none at the base (archive 18/19 content equals
the Pass 02 merge; the base adds only the PR #155 merge commit).

## 3. Authority map (owner, mutation rights, stage, invalidation, migration, rollback)

| Runtime fact | Owner | Mutated by | Stage | Cache/invalidation | Migration | Rollback |
|---|---|---|---|---|---|---|
| Gas conserved state (mass, momentum, thermal `u`) | `GasCellSoa` | hydro/MHD transport, source transactions, RT `publishInterval` | MHD transport; source epoch | `notifyGasThermodynamicMutation()` → refresh contract | particle/cell migration packets | source-runtime rollback checkpoint |
| Magnetic face flux | `MagneticFaceSoa` (CT) | MHD level stepper only (RT/AGN never write it in pass 03 except via the declared CT EMF path, §R07 refused) | MHD transport | divergence epoch | joint regrid (pass 09) | MHD controller rollback |
| Radiation moments `E,F` (4 FP64/group) | `RadiationMomentSoa` | `RadiationRuntime::publishInterval`, regrid remap | RT interval | geometry identity (`radiationRecordsMatchPatches`) | joint regrid remap | not committed until agreed (prepare/publish) |
| BH per-particle truth | `chui_bh_engine_v1` sidecar (schema 2→3 this pass) | BH engine, AGN, RT receipts, seeding, mergers via `ModuleSidecarRegistry::prepare/publish` | source epoch | cursors/event_sequence | particle-indexed sidecar migration | prepared blocks are discarded on refusal |
| Retired particle IDs | `chui_bh_retired_ids` lifecycle ledger + `TimeCoordinator` expected-ID shards | BH merger path | source epoch | — | collective | — |
| AGN refinement requests | source runtime (pass 03: typed queue, restart/rollback state) | bridge report → source runtime | after source epoch, consumed at regrid | epoch/version | regenerated per epoch + persisted | captured in rollback checkpoint |
| Composition species | `GasCompositionSidecar` | chemistry, RT photochemistry publication | chemistry / RT | — | migration packet | prepare/publish |

## 4. Configuration and schema inventory

* Configuration: `.param.txt`, typed in `config_rt_bh_agn.cpp`; Pass 02 keys
  (`rt_rmhd_coupling`, `agn_jet_model`) retained. Pass 03 adds keys only with
  typed validation, dump and docs (see compatibility amendment v03).
* Restart schemas: v25 hydro, v26 MHD, v27 radiation, v28 combined MHD+RT
  (capability table `restart_checkpoint.cpp:81–93`). Pass 03 does **not**
  repurpose v28.
* Module sidecars: `chui_bh_engine_v1` schema 2 (pass 02); pass 03 appends
  schema-3 fields (vector disk/spin state, accretion state, binary/pair
  persistence, event cursor) and keeps schema-1/2 upgrade on load.
* Composition schema 3, stellar population schema 2: unchanged.

## 5. Caller graph (verified live)

```
TimeCoordinator → SourceRuntime::execute… (source_runtime.cpp ~2660)
  ├─ legacy BH (only when reference engine disabled)
  └─ RtBhAgnSourceBridge::executeDiscreteEpoch (rt_bh_agn_bridge.cpp)
       ├─ MpiBhSupportExchange / LocalBhSupportExchange (collective rounds)
       ├─ BlackHoleEngine::advanceInterval (bh_engine.cpp) → supply, withdrawal, disk, mergers
       ├─ applyHaloSeeding (serial provider)
       ├─ AgnInjection::apply (agn_injection.cpp) → staged channels → SourceTransactionBatch
       ├─ refreshGasThermodynamics (agreed stage)
       ├─ RT: buildRadiationState (staged) → plan/fill AGN + stellar sources (guarded rounds)
       │      → RadiationRuntime::prepareInterval (collective, global ledger)
       │      → prepareAgnRadiationReceipts → ONE vote → publishInterval + publishAgnRadiationReceipts
       └─ report → SourceRuntime (refinement queue, retirements, thermodynamic refresh)
```

## 6. Scientific dependency register (summary; full detail in the coefficient provenance ledger)

Verified against accessible primary text this pass: Verner et al. 1996 He I
fit (Table 1), Tchekhovskoy et al. 2010/2011 BZ expansion and κ, He, Wibking &
Krumholz 2024 PD-ARS stages and mixed-frame four-force (2404.08247,
2407.18304), Anglés-Alcázar et al. 2017 / Davé et al. 2019 torque model,
Barausse & Rezzolla 2009 final spin, Barausse, Morozova & Rezzolla 2012
radiated energy, Campanelli et al. 2007 recoil (PRL), Quinlan 1996 hardening,
Fiacconi et al. 2018, Cenci et al. 2021, Madau et al. 2014 slim-disk fit.
Unverified (source unreachable or ID wrong): Hopkins & Quataert 2011 primary
text, Krumholz et al. 2007, Peters 1964, BPT 1972 primary text.

## 7. Planned phases

A global ledger/collective protocol/atomic transactions → B grey increment
solve, RMHD fixture repair, symmetric scheduling → C provenance ledger →
D photoionization joint solve → E distributed BH lifecycle → F AGN typed
refinement requests → G advanced BH/AGN P1 → H RT P1 → I persistence and
memory → J verification inventory, ledgers, docs, push.

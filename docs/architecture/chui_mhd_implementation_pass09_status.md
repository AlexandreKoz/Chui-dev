# CHUI-MHD corrective campaign — pass 09 status and ledger

**Date:** 2026-12-02. **Basis:** independent audits pass 07 (`Chui-dev-main(15)(1)`) and
pass 08 (`Chui-dev-main(16)`), REF v1.0, PERF v1.0, compatibility amendment (v26 / v7).
**Execution status of EVERY item below: NOT_RUN / NOT_QUALIFIED.** This was a
source-only pass: nothing was configured, compiled, tested, simulated or benchmarked.
"Implemented" below means source exists on a production caller path; it is not
evidence that it compiles or works.

Status legend: **SOURCE-CLOSED** = production source + verification source written,
unvalidated. **PARTIAL** = a named part is still missing. **OPEN** = not addressed.

## 1. Finding ledger

| ID | Status | Correction (source locations) | Production caller | Verification source (NOT_RUN) | Remaining limitation |
|---|---|---|---|---|---|
| M07-01 P0 composite regrid | SOURCE-CLOSED | New `MhdAmrSynchronizer::prolongFaceFluxesConstrained` (`src/mhd/mhd_amr.cpp`, header `mhd_amr.hpp`): exact flux-form Tóth–Roe interior solve with per-plane authority (prescribed fine subfaces / in-plane slopes / constant). Bridge `planCompositeRefinement` + `evaluateCompositeRefinement` (`src/workflows/internal/mhd_runtime_bridge.cpp`): directory adjacency incl. periodic wrap, local + remote (2 bounded all-to-all rounds) fine-face authority, same-level partner detection (identical plane rectangle; otherwise symmetric constant rule), collective monotone fallback-agreement fixpoint, nothing mutated before agreement; commit recomputes the agreed candidate. `acceptMagnetizedRegrid` (bind + `validateCanonicalConsistency` + normative run-wide divergence) runs in the collective transaction's `accept()` BEFORE publication. | `HydroAmrRuntime` regrid → `runCollectiveRegridTransaction` (apply + accept hooks, `src/workflows/hydro_amr_runtime.cpp`) | `tests/unit/mhd/test_mhd_composite_prolongation.cpp` (prescribed nonuniform twist authority reproduced exactly; simultaneous neighbours with different fallback agree bitwise; anisotropic cells; restriction∘prolongation = identity; inconsistent authority rejected); existing `test_mhd_production_lifecycle.cpp` regrid fixtures re-target the new path | No executed 2/4-rank regrid fixture was added in this pass (remote authority exchange is covered only by source review). Patch planes partly covered by fine leaves AND a refining same-level leaf are refused (cannot occur under 2:1 ratio-2 octree blocks). |
| M07-02 P0 regrid scratch | SOURCE-CLOSED | One plan-wide scratch lease admitted before allocation: refine = 8 child images (written in place; no staged copies, parent read in place from the SoA) + energy deltas + plane authority; derefine = 8 sibling + parent + restriction result + deltas. Streaming, allocation-free divergence (`maxNormalizedFaceDivergence`, `accumulateNormativeDivergence`, `mhd_geometry.cpp`). | same | `testMagnetizedRegridRejectedOnLowHeadroom` (unchanged assertions) | Old/new layout coexistence remains leased by the existing `regrid_layout` reservation; regrid pre-image by the transaction. |
| M07-03 P0 collective FaceFlux | SOURCE-CLOSED | `io::writeMhdFaceFluxGroupCollective` (`src/io/mhd_restart_state.cpp`): global extents, disjoint rank hyperslabs, GLOBAL exclusive offsets, single terminal owner, rank-agreed attributes, rank-uniform collective call counts with empty selections, own-hyperslab readback. Layout + run-wide SHA computed collectively in `output_restart_runtime.cpp`; `snapshot_hdf5.cpp` dispatches by layout. | `writeScienceSnapshotHdf5` (collective single file) | `tests/integration/test_mhd_face_flux_collective_mpi.cpp` (2/4 ranks, unequal populations, zero-work rank, serial readback, invalid-layout refusal) | Sharded/serial path unchanged. |
| M07-04 P0 IC probe | SOURCE-CLOSED | Metadata-only probe (extents/types, no array read); bounded reader: patch_id scanned in ≤8 MiB pieces against sorted local wanted ids, per-row hyperslab metadata reads, geometry/identity validated BEFORE lanes are sized; bridge admits staging + per-wanted scratch + local lanes before reading. | `MhdRuntimeBridge::seedFreshField` (imported seed) | `testCertifiedFaceFluxImportAndFaceFluxOutput` + new corruption fixtures | HDF5 library-internal metadata cache not separately leased. |
| M07-05 P0/P1 IC validation | SOURCE-CLOSED | Every face value checked finite while streamed; normative divergence; duplicate / missing ids; offsets prefix-sum per row + origin + terminal = extent; collective coverage proof (Σ wanted = table rows); transactional install: candidate installed, collective bind + shared-face + normative divergence acceptance, every rank restores the previous empty state on any failure. | same | NaN/±Inf in each axis, divergent face, malformed interior/origin offsets, missing id, stale generation, locally solenoidal but periodically incompatible field (all must leave `magnetic_faces` empty) | — |
| M07-06 P0 MPI planning | SOURCE-CLOSED | `planExchangeRounds` (`mhd_level_stepper.cpp`): counting pass (no allocation), agreed max proposal payload, ONE governed lease of the full planning live set (proposals, flat, per-peer sends, receives, merge) before allocation; exact merge growth. Per-round send buffers: all obsolete buffers released before any new reservation. Value-range subdivision of reconciliation / cross-level items (`finalizeItemLists`, `mhd_level_topology.cpp`). | `MhdLevelStepper::admitMemory` / every exchange | existing MPI stepper fixtures | Halo ghost-slab items are not subdivided (import-buffer layout); their refusal remains for slabs > comm max (≥ ~400² faces). Real MPI failure-injection under 64 MiB not added this pass. |
| M07-07 P0/P1 live set | PARTIAL | `MhdLevelMemoryPlan` gains `external_phase_resident_bytes` (bridge six-lane gas staging, supplied by the bridge) and `batch_active_cells`; MP02 measure = (stepper + external level-resident)/local cells + batch scratch/cells of the smallest active batch (no dilution). Deterministic headroom batch shrinking (8→4→2→1) before any workspace exists, with MP02 re-proved afterwards. | `MhdRuntimeBridge::bind` → `admitMemory` | existing memory fixtures (thresholds unchanged) | **Tile splitting of a single over-budget patch is NOT implemented**; such configurations are refused. Composition accumulators and regrid/migration coexistence are leased by their owners but not folded into one host-wide proof. |
| M07-08 P0 governor lifetime | SOURCE-CLOSED | Governor declared before every lease holder in `bench_mhd_allocation_plateau.cpp`, `test_mhd_hierarchy_runtime.cpp`, `test_mhd_memory_governance.cpp`; plateau benchmark: finite 42 GiB default limit, exactly 100 accepted intervals, warm-up 10, ≤2 % capacity/committed/RSS growth, non-zero exit on rejection/incomplete/plateau failure, raw JSON evidence. | bench/test harnesses | — | Not executed. |
| M07-09 P1 cell-local μ | **OPEN** | Not implemented in this pass. The guard refusing temperature-dependent table coefficients with active composition (`setCompositionTransport`) is intentionally RETAINED; constant-coefficient and ideal paths are unchanged. | — | — | Requires a μ lane through the MHD primitive cache, ghost/MPI exchange and AMR transfer. |
| M07-10 P1 composition | SOURCE-CLOSED (MHD path) | `CompositionFluxAccumulator`: strict mode (set by the MHD stage-B owner) rejects element+dust vs gas mass mismatch > 1e-10 in `validatePrepared` before mutation; commit reconciles only that round-off band; positivity clipping ledgered (`positivity_clipped_mass_code/values`); per-element/dust budget (`elementBudget()`). Legacy hydro path unchanged. | `hydro_amr_runtime.cpp` MHD composition stages | `testStrictConservationRejectsMismatchBeforeMutation` | MPI/regrid end-to-end composition fixture not added. |
| M07-11 P1 migration identity | PARTIAL | Run-wide identity (`AmrMagneticMigrationIdentity`, `agreeMagneticMigrationIdentity`): config enablement, agreed provider SHA delivered to zero-work ranks, run-wide B_ref, lattice origin and recomputed lattice generation; spacing-relative tolerances (no absolute floor); normative divergence; exact replacement capacity reserved once; MHD face/edge/non-ideal work in the decomposition cost model (`addMhdPatchWorkComponents`, all three patch cost sites). | `migration_balance_runtime.cpp` rebalance commit | `testMagneticPatchMigrationCommit` (unspecified identity, disabled run, provider mismatch, stale generation) | Cross-patch shared-face acceptance after migration is still proved at the next bind, not inside a migration rollback transaction. |
| M07-12 P1 math/diagnostics | PARTIAL | F2 derivation below; normative G03 diagnostic implemented (`accumulateNormativeDivergence`, `maxFaceDerivedField`, max + RMS, finite-counting, MPI-reducible); used by regrid acceptance, IC import, migration, prolongation. | regrid / IC / migration | composite prolongation test | R-UCT multidimensional energy/fallback derivation (F1) and the complete energy budget split (Hall numerical dissipation vs physical Joule heat) NOT advanced. |
| M07-13 P1 telemetry/bench | OPEN (narrow change) | Plateau benchmark semantics only (M07-08). | — | — | BP02/03/06–09 harnesses, per-phase HWM, MPI wait and imbalance telemetry not added. |
| M08-01 P0 decoder | SOURCE-CLOSED | `migration_wire.cpp`: identity/level/dims must match the decoded gas patch, checked products, the full magnetic payload must be present before the first lane is sized, finite values, positive widths, non-zero generation; gas-count bound by packet bytes. | wire decode of every migration record | `testMagneticWireBoundsAndIdentity` | Wire version unchanged (validation-only). |
| M08-02 P1 controller accounting | SOURCE-CLOSED | Transparent sidecar hashing (no temporary keys); snapshot lease = full retained capacity, taken before copies; leases declared before the copies they cover; rollback = lanes → controller sidecars → ONE measured baseline reconciliation on every rank → lease release; accepted publication reconciles the controller capacity delta. | `runCollectiveRegridTransaction` | controller cases in `test_collective_regrid_transaction_mpi.cpp` (present/absent block, changed length, peer already published, zero-work rank, asymmetric headroom) | — |
| M08-03 P1 no-op publication | SOURCE-CLOSED | All-no-op V02 publication runs through the transaction (controller-only; `has_local_operations=false`). | `hydro_amr_runtime.cpp` | "all-no-op controller rejection" case | — |
| M08-04 P1 zero-work identity | SOURCE-CLOSED | see M07-11 (enablement never inferred from payloads; unspecified identity refuses inbound magnetic content). | migration | as M07-11 | — |

## 2. Mathematical record (F2): constrained ratio-two prolongation

Inside one parent cell let the eight fine cells carry signs `(s_x, s_y, s_z) ∈ {±1}³`.
The 24 boundary subface fluxes `F_d^±(s_{d+1}, s_{d+2})` are fixed first (indices
cyclic). Write `P_d = (F_d^+ − F_d^-)/2` and the unknown interior face of normal `d`
as `u_d = (F_d^+ + F_d^-)/2 − Q_d`, and expand `P_d, Q_d` in the multilinear basis
`{1, s_{d+1}, s_{d+2}, s_{d+1}s_{d+2}}` with coefficients `p0,p1,p2,p12` and
`q0,q1,q2,q12`. The fine-cell flux balance

`Σ_d [ P_d + s_d Q_d ] = 0` for all eight sign triples

is equivalent to (matching the eight monomials)

* `p0_x + p0_y + p0_z = 0` — the parent-cell divergence (prescribed subfaces must
  sum to their parent face, so this is the parent constraint);
* `q0_d = −(p2_{d+1} + p1_{d+2})` (three equations, determine `q0`);
* `q1_d + q2_{d+1} = −p12_{d+2}` (three equations);
* `q12_x + q12_y + q12_z = 0`.

The five-dimensional null space consists of interior circulation modes. The
implementation takes the symmetric minimum-norm solution
`q1_d = q2_{d+1} = −p12_{d+2}/2`, `q12_d = 0` (Tóth & Roe 2002). Because the
equations are in flux units, cell aspect ratios never appear (anisotropic cells are
exact). For face-linear boundary data (`p12 = 0`, i.e. subfaces from a mean plus
two transverse slopes), `q1 = q2 = q12 = 0` and the interior faces are the boundary
averages minus `q0`, which is exactly the Balsara (2001) solenoidal polynomial used
before pass 09 written in flux form — hence the previous transfer is the special
case of the new one, and `amr.magnetic_transfer = toth_roe_compatible` is now an
accurate description. Restriction is the exact oriented subface sum, so
restriction∘prolongation is the identity, and fine subfaces on parent planes are
either prescribed authority or a deterministic function of the shared plane, so
composite interfaces are consistent by construction (verified again collectively
at acceptance).

## 3. Scientific / performance gate traceability (all NOT_RUN)

Unchanged from pass 07/08 except: G03 normative measure implemented (source);
G06/G07 composite regrid + acceptance source; G08 collective FaceFlux source and
fixture; G09/MP02 live set and shrink source; MP03 governed planning and item
subdivision source; MP05/MP11 harness semantics; MP06 regrid scratch. No gate is
qualified. I02, I04, I05 (convergence), I06, I07, I10, N02–N08 scientific
campaigns and BP02/03/06–09 harnesses were NOT added in this pass.

## 4. Reproducibility impact

Regrid now requires one extra collective planning exchange and a collective
acceptance bind per regrid; the prolonged field equals the previous Balsara field
whenever no prescribed authority or partner demotion applies (roundoff-level
differences possible from the flux-form evaluation). Collective single-file v7
output gains the additive `collective_single_file` attribute. Restart schema v26
and wire v8 unchanged.

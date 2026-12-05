# CHUI-MHD — Implementation Pass 11 status ledger

**Date:** 2026-12-05. **Branch:** `claude/confident-darwin-ovh5tz` (base `c00a453`, which is the
Pass 10 audit source plus the RT/BH/AGN Pass 03 merge; no MHD file differs from the audited
state other than through this pass). **Mode:** source-only. Nothing was configured, compiled,
executed, tested or benchmarked. **All execution evidence: NOT_RUN. All scientific and
performance certification: NOT_QUALIFIED.** Source closure and compliance conclusions are
reserved for the independent Pass 12 audit. Nothing was committed or pushed (owner instruction).

Normative sources: `chui_mhd_architecture_specification_v01.md` (REF),
`chui_mhd_memory_performance_specification_v01.md` (PERF),
`chui_mhd_dev_branch_compatibility_amendment_v01.md`; corrective reference: Pass 10 audit
(2026-12-03).

---

## A. Executive summary

This pass corrected the defects of the Pass 10 audit that are *mechanisms in existing
production code*: collective failure seams, unbounded/lease-gapped allocations, the
communication cap definition, HDF5 collective error propagation and staging, provenance, the
composition zero-mass escape, the plateau harness contract and the published divergence
diagnostic. It did **not** implement the large missing *capabilities* — cell-local μ through
the solver stages (M07-09), deterministic tile execution (M07-07/D1), halo-slab value-range
fragmentation, the R-UCT / anisotropic curl / nonideal-energy derivations in code (F1–F3), the
full BP01–BP10 / G / I / N campaign source, or a migration prepublication collective
transaction (M07-11). Those remain OPEN or PARTIAL and are listed in section G with reasons.
They are not hidden behind new refusals; existing refusals are unchanged and are recorded as
open blockers, not closures.

Architectural changes:

1. **One collective all-to-all implementation, three entry points**
   (`src/parallel/distributed_memory_transport.cpp:198` `boundedAlltoallImpl`): legacy full
   receive (unchanged behaviour), **governed** full receive (`:424`) and **streaming** (`:435`).
   The governed form checks the complete live set `L` against an explicit communication cap and
   admits the receive side against the governor *after the count exchange and before any
   payload allocation*, inside the existing agreed preparation block, and returns the lease with
   the payloads (lease declared first → destroyed last). The streaming form never materialises
   a full logical receive; consumer failures are captured, the identical round sequence is
   completed, and the failure is agreed.
2. **Two-phase governor baseline publication** (`src/core/memory_governor.cpp:709,724`):
   validate (checked, non-mutating, may throw) inside an agreed stage; publish (`noexcept`,
   saturating) after global acceptance.
3. **Collective regrid transaction** (`collective_regrid_transaction.cpp:200`): the final
   controller-capacity reconciliation is computed and validated inside the acceptance
   `collectiveStage`; only the no-throw publication runs after acceptance (M10-09).
4. **All-plan regrid admission with lease ownership** (`mhd_runtime_bridge.cpp:2153`,
   `CompositeRefinePlan` in `mhd_runtime_bridge.hpp:304`): exact sum over all constrained
   (entry, plane) pairs, metadata lease, request lease, reply lease spanning the reply exchange,
   governed inbound/answered/notice exchanges; leases travel with the retained entries through
   every commit (M10-01, M07-02).
5. **Seams before internal collectives** (M10-02): per-peer containers and notice buffers moved
   inside agreed blocks; joint radiation verification folded into the agreed verdict; migration
   identity staging and field scan agreed before their collectives.
6. **Full live-set MP03 check + retained-plan lease handoff** in the level stepper (M10-05).
7. **Collective HDF5 writer rewritten** (`mhd_restart_state.cpp:363–700`): `agreedStep` around
   every collective metadata/data operation, per-piece readback verdict agreed before the next
   collective, row-wise metadata conversion through two reusable governed 4 MiB buffers
   (8 MiB total, population-independent), run-agreed header SHA (M10-03, M10-04, M07-03).
8. **REF G03 normative divergence on every accepted interval** (`mhd_runtime_bridge.cpp:1414`,
   `:2011`), persisted as the stored divergence, with the old measure kept as a labelled guard
   (M10-08); overflow of `B_ref·A_ref` reported as non-finite (`mhd_geometry.cpp:231`).
9. **Strict composition validator classifies every row** (`composition_transport.cpp:336`)
   (M10-06).
10. **Plateau harness**: 10 warm-up + 100 measured accepted intervals, high-water comparison,
    positive limit and external reserve required (M10-07).

Deviations from earlier implementation decisions: the persisted `divergence_max_norm` value
semantics changed (section F); the regrid plane allowance in the one-operation scratch is now
*only* the per-evaluation constraint copy, the retained set is governed separately; the
stepper's MP03 refusal is now stricter (full live set).

---

## B. Finding traceability

Legend — Source status: IMPLEMENTED_UNVALIDATED / PARTIAL / OPEN / PRESERVED (previously
source-closed, not reopened). Qualification: NOT_RUN / NOT_QUALIFIED for every row.

### Previously source-closed (preserved; regression check only)

| ID | Disposition | Evidence |
|---|---|---|
| M07-04 | PRESERVED | `mhd_restart_state.cpp` reader/probe untouched by this pass (only the collective *writer* block was replaced). |
| M07-05 | PRESERVED | IC validation/install path untouched. |
| M08-01 | PRESERVED | `migration_wire.cpp` untouched. |
| M08-03 | PRESERVED | Controller-only no-op still uses `runCollectiveRegridTransaction` (`hydro_amr_runtime.cpp` no-op branch); its acceptance now also prepares the final baseline inside the agreed stage. |
| M08-04 | PRESERVED | Run-wide identity unchanged; the identity routine gained seams (M10-02) without semantic change. |

### Partially resolved / open inherited findings

| ID | Spec | Original mechanism | Correction in this pass | Entry point / files | Fixtures (source) | Remaining | Status |
|---|---|---|---|---|---|---|---|
| M07-01 | REF §7.2, G06/G07 | Constrained dynamic AMR lacked full distributed verification and bounded planning | Bounded all-plan admission, governed exchanges and seams in the composite planner (see M10-01/02) | `HydroAmrRuntime` regrid → `runCollectiveRegridTransaction` → `applyMagnetizedRegridPlan` (`mhd_runtime_bridge.cpp:2777`) → `planCompositeRefinement` (`:2153`) | Existing `test_mhd_composite_prolongation.cpp`; new `test_governed_alltoall_mpi.cpp` | No new 2/4-rank nonuniform *production* regrid fixture; anisotropic curl contract (F1) not derived | PARTIAL |
| M07-02 | PERF §9 MP06 | Single-operation reservation omitted retained all-plan constraints | Exact all-plan constraint lease + metadata + request + reply leases (M10-01) | as above | — | Old/new topology and migration coexistence not summed into one transaction-wide admission | PARTIAL |
| M07-03 | PERF §11 MP08, REF G08 | Collective output failure agreement and bounded staging missing | Per-operation agreement, 8 MiB bounded staging, agreed SHA (M10-03/04) | `snapshot_hdf5.cpp:1401` → `writeMhdFaceFluxGroupCollective` (`mhd_restart_state.cpp:504`) | Existing `test_mhd_face_flux_collective_mpi.cpp` (codec-level) | No production-writer single-rank fault fixture added; the surrounding (non-MHD) collective snapshot writer still relies on its outer agreement | PARTIAL |
| M07-06 | PERF §8 MP03 | Planning lease not the cap; retained-plan gap; slabs indivisible | Full live-set check incl. transport staging and held comm bytes; retained-plan lease taken before publication and not double-charged (M10-05) | `MhdLevelStepper::planExchangeRounds` (`mhd_level_stepper.cpp:660,829`), `admitMemory` (`:2947`); bridge sets `transport_staging_bytes` (`mhd_runtime_bridge.cpp:1209`) | — | Halo-slab value-range fragmentation not implemented (items larger than the cap are still refused); the stepper's injected transport still returns full logical receives (the streaming primitive exists but the stepper was not converted) | PARTIAL |
| M07-07 | PERF §4–§7 MP02 | No tile execution; shrink to one patch only | None this pass | — | — | Deterministic tile execution (D1), unified sizing descriptor (D2) and composition-workspace accounting not implemented; over-budget single patch still refused | OPEN |
| M07-08 | PERF §15 MP05/MP11 | Warm-up counted; zero cap accepted | Harness corrected (M10-07) | `bench/mhd/bench_mhd_allocation_plateau.cpp:52,70` | the harness itself | Not executed; MP11 production zero-limit enforcement not added | PARTIAL |
| M07-09 | REF §6 N05, compatibility amendment | Table coefficients + active composition refused; global μ | None in code | refusal unchanged at `MhdRuntimeBridge::setCompositionTransport` | — | Design in §C.5; requires a passive-scalar ν=1/μ lane through primitive cache, halos, AMR transfer and restart | OPEN |
| M07-10 | REF §6 G04 | Strict conservation incomplete | Zero-mass escape removed, clipping bounded (M10-06) | `CompositionFluxAccumulator::validatePrepared` (`composition_transport.cpp:336`) | `test_composition_transport.cpp:390` | Full element/species budget through MPI/AMR not proven; composition workspace not governed by the MHD plan | PARTIAL |
| M07-11 | REF G06, PERF MP06 | No prepublication collective migration transaction | Seams in identity routine only | `mhd_runtime_bridge.cpp:145,203` | — | Candidate-wide migration acceptance before ownership publication, decoded/wire/old/new admission | OPEN |
| M07-12 | REF §5, G03/G04 | Old metric published; R-UCT/curl/energy incomplete | Normative divergence published and enforced (M10-08) | `MhdRuntimeBridge` accepted store (`:1414`) | `test_mhd_discrete_complex.cpp:207` | F1 anisotropic curl, F2 R-UCT multidimensional energy/fallback, F3 Hall vs dissipative budget not completed in code | PARTIAL |
| M07-13 | PERF §13–15 | No full BP suite / telemetry | Normative divergence counters; plateau HWM | `hydro_amr_runtime.cpp:1268` | — | BP02/03/06–09, per-phase HWM, wait/imbalance telemetry | OPEN |
| M08-02 | REF §9 | Final baseline outside collective boundary | Moved inside the agreed acceptance stage (M10-09) | `collective_regrid_transaction.cpp:200` | existing `test_collective_regrid_transaction_mpi.cpp` (accept-after-publication rejection exercises the same stage) | No dedicated injected *validate* failure fixture | IMPLEMENTED_UNVALIDATED |

### Pass 10 new/expanded findings

| ID | Correction | Production path & source | Fixture source | Remaining | Status |
|---|---|---|---|---|---|
| M10-01 | Non-allocating sizing pass over the same contacts the allocating pass visits; `constraint_lease` = Σ over constrained (entry, plane) of `n1·n2·(1+32+1)` B; `metadata_lease` before tables are built; `request_lease` (×2 for framed copy); reply lease hoisted to live until the reply exchange returns and `replies` is freed; inbound/answered/notice exchanges governed with the configured MP03 cap and the inbound lease counted as coexisting during the reply exchange; plan leases moved with `CompositeRefinePlan` through every commit | `mhd_runtime_bridge.cpp:2153–2290, 2437–2545, 2691, 2872`; `distributed_memory_transport.cpp:198–445` | `tests/integration/test_governed_alltoall_mpi.cpp` (cap, asymmetric headroom, lease outlives payload) | Multi-parent production fixture not written; `leaves` vector of remote descriptors is admitted but the remote directory itself is owned by the binding lease | IMPLEMENTED_UNVALIDATED |
| M10-02 | Every local fallible step in the audited nested sequences now precedes an agreement: composite planner per-peer containers and notices inside agreed blocks; joint radiation verification exceptions folded into the agreed allreduce verdict; migration-identity staging and scan agreed; exchange primitive admission inside its own agreed block. Bridge `bind`, `validateCanonicalConsistency`, geometry assurance and `acceptMagnetizedRegrid` were inspected and already agree before their collectives; `remapRadiationAfterRegrid` contains no collective (it runs after the last internal collective of `apply`, so a failure is caught by the outer stage) | `mhd_runtime_bridge.cpp:145,203,2172,2437,2687`; `hydro_amr_runtime.cpp:5810` | `test_governed_alltoall_mpi.cpp` case (5) | Rank-asymmetric fault injection at *every* bridge seam in a production 2/4-rank regrid not written; MPI process loss is not recoverable by agreement (out of scope) | IMPLEMENTED_UNVALIDATED |
| M10-03 | `agreeCollective`/`agreedStep` (MPI_COMM_WORLD, the snapshot fapl communicator) around: validation+admission, parent group, group, each attribute, each dataset creation, each piece's selection/conversion, each transfer, each readback comparison | `mhd_restart_state.cpp:363–700` | existing codec test (all-rank invalid layout) | Single-rank fault production-writer fixture; HDF5 library-internal collective failures that abort inside the library are not recoverable | IMPLEMENTED_UNVALIDATED |
| M10-04 | Row-wise fill into one reusable stage buffer; one reusable readback buffer; each `k_mhd_restart_chunk_bytes/2` = 4 MiB; governed via the payload governor; header `CoefficientTableSha256` uses the agreed SHA in collective files | `mhd_restart_state.cpp:386,504`; `snapshot_hdf5.cpp:1364,1401` | — | Opaque HDF5/MPI-IO buffers remain under the external-runtime reserve | IMPLEMENTED_UNVALIDATED |
| M10-05 | MP03 check on `bytes + transport_staging_bytes + communicationCapacityBytes()`; retained-rounds lease acquired while the planning lease is held, moved into `m_retained_rounds_reservation` (declared before `m_exchange_rounds`), and subtracted from the `admitMemory` comm charge | `mhd_level_stepper.cpp:660,829,2947`; `mhd_level_stepper.hpp:152,740`; bridge `:1209` | — | Slab fragmentation; stepper not yet on the streaming primitive | PARTIAL |
| M10-06 | Every row classified; zero/positive and positive/zero rejected; negative/non-finite mass rejected; zero/zero admitted; Σ clipped ≤ tol·Σ mass | `composition_transport.cpp:336,503` | `test_composition_transport.cpp:390` | — | IMPLEMENTED_UNVALIDATED |
| M10-07 | 10 warm-up + 100 measured; HWM comparison (capacity, governor peak accounted/reserved, VmHWM); positive limit and external reserve required; `null` for unavailable `/proc` | `bench_mhd_allocation_plateau.cpp` | harness | Not executed | IMPLEMENTED_UNVALIDATED |
| M10-08 | `globalNormativeDivergence`: run-wide B_ref (agreed), per-cell normative ratio, global max/RMS/count/non-finite; enforced with the unchanged tolerance before the gas store; persisted as `divergence_max_normalized`; old measure → `local_guard_divergence_max`; overflow of `B_ref A_ref` → non-finite | `mhd_runtime_bridge.cpp:1414,2011`; `mhd_geometry.cpp:231`; counters `hydro_amr_runtime.cpp:1268` | `test_mhd_discrete_complex.cpp:207` | Threshold 1e-11 long-run campaign (G03) not executed | IMPLEMENTED_UNVALIDATED |
| M10-09 | Validate inside acceptance stage, `noexcept` publish after | `collective_regrid_transaction.cpp:200`; `memory_governor.cpp:709,724` | `test_memory_governor.cpp:475` | — | IMPLEMENTED_UNVALIDATED |

---

## C. Mathematical record

### C.1 Normative divergence (REF G03) — implemented

For cell *c* with oriented face fluxes Φ (comoving, Lorentz–Heaviside code units):

  r_c = |Σ_{f∈∂c} s_f Φ_f| / max( Σ_{f∈∂c} |Φ_f|, B_ref·A_ref, ε·A_ref ),

with B_ref = max over the run of |Φ_f|/A_f (allreduced max; non-finite on any rank → every rank
throws), A_ref = the largest face area of the cell's patch, ε = `k_mhd_b_zero_regularization_fraction`.
Published: max_c r_c, RMS = sqrt(Σ r_c² / N), N, number of non-finite cells. If
B_ref·A_ref or ε·A_ref overflows, r_c is reported non-finite (it would otherwise silently tend to 0).

**Ordering lemma.** Let G = max_{f∈patch} |Φ_f| (the stepper guard normaliser). Since
A_ref ≥ A_f for every face of the patch, B_ref·A_ref ≥ (|Φ_f|/A_f)·A_f = |Φ_f| for every f, hence
B_ref·A_ref ≥ G and r_c ≤ |net_c|/G = r_c^guard. Enforcing the *same* tolerance on r_c can therefore
only add rejections for non-finite or overflowing states. This is a proof about the
definitions, not evidence that either measure meets the long-run threshold.

### C.2 Constrained ratio-two transfer (F1) — not advanced in this pass

The Pass 09 derivation (flux partition, child divergence constraints, minimum-norm circulation
choice) is unchanged. As the Pass 10 audit states, a divergence-only minimum-norm interior
reconstruction does not establish the metric-weighted discrete curl compatibility on
anisotropic cells (Δx≠Δy≠Δz). The required next step is to write the 12 interior child-face
unknowns per parent as Φ = Φ_p + C·α (C: discrete curl of the 6 interior edge circulations α),
impose the REF §7.2 curl/transfer condition in the metric (h_e = edge length, A_f = face
area) inner product, and verify the resulting linear system's rank for prescribed boundary
data. This was not done in code; status OPEN.

### C.3 R-UCT (F2) and C.4 nonideal energy (F3) — not advanced

No code change. Required content (1-D reduction to the Riemann induction flux, edge
orientation, HLLD/HLLE fallback consistency with the energy flux, D·C = 0 preservation; and the
D(dt/2) H(dt/2) I(dt) H(dt/2) D(dt/2) energy ledger separating Ohmic/ambipolar Joule heating
from Hall transport and numerical dissipation) remains OPEN.

### C.5 Stage-local thermochemistry (E1/E2) — design only, not implemented

For an ideal gas with γ, T = (γ−1) μ m_p u_th / k_B with u_th the specific thermal energy from
the stage-local conserved state (total minus kinetic minus magnetic, comoving magnetic energy
B_comov²/(2a), converted once to physical units). During the ideal/nonideal MHD stages
chemistry is operator-split out, so ν ≡ 1/μ (particles per proton mass) is a Lagrangian scalar:
∂_t(ρν) + ∇·(ρν v) = 0. The required implementation is a conservative passive-scalar lane ρν
advanced with the *same* stage mass fluxes as the composition transport, reconstructed and
halo-exchanged with the gas primitives (one ghost layer suffices for the coefficient stencil
`evaluateCoefficients` uses, cells −1..n), prolonged/restricted mass-weighted under AMR, carried
in restart, and initialised each interval from the authoritative composition closure. The
coefficient evaluation (`mhd_transport.cpp` `MhdNonIdealRateOperator::evaluateCoefficients`)
would then take ν per padded cell instead of the scalar `mean_molecular_weight`. Until this lane
exists the table + active-composition combination stays refused; the constant provider is
T-independent and stays admitted.

---

## D. Resource proof (analytical; no measurement)

**Regrid authority (per rank).** Let E = local refine entries, P_c = constrained (entry, plane)
pairs with face counts n1·n2, L = local+remote leaves, R = remote finer contacts, Q = remote
same-level contacts, W = world size.
- metadata_lease = L·sizeof(CompositeLeaf) + E·sizeof(Entry) + 6E·24 + 8E + 3W·24 B;
- constraint_lease = Σ_{P_c} 34·n1·n2 B (exact retained masks, four fluxes per coarse face, coverage);
- request_lease = 2·(56+sizeof(PendingFine))·R + 16·Q B;
- reply lease = Σ requested values · 8 B, alive until `replies` is freed after the reply exchange;
- each exchange: L_x = Σsend + Σrecv + max send round + max recv round + layout (+ coexisting
  inbound lease for the reply exchange) ≤ `mhd_comm_budget_mib_per_rank` (default 64 MiB),
  admitted before payload allocation, lease held by the returned payloads.
Example (audit): three fully constrained 32³ parents → constraint_lease = 3·6·32²·34 = 626 688 B,
now admitted in full rather than bounded by a single-operation allowance.

**Level-stepper planning.** live = proposals + flat + (W−1)·local_payload + (W−1)·max_payload +
merge + transport_staging (2·round limit + W·(2·4+8)) + held comm capacity ≤ comm budget. The
audit's 4-rank 12 MiB example gives ≥ 12+12+36+36 MiB > 64 MiB and is now refused collectively.

**Collective magnetic HDF5.** Owned extra staging = 2·4 MiB, independent of local patch count;
canonical flux lanes are written in place. The previous 101 B/patch co-resident metadata
(9.63 MiB at 10⁵ patches) no longer exists.

**Transaction accounting.** Final baseline: validated (checked) inside the agreed stage;
publication saturating and `noexcept`; committed/reserved bytes only decrease between the
phases (preimage/controller lease releases).

Not proven here: the complete old/new/decoded/wire coexistence of migration (M07-11) and the
complete per-phase live set including composition (M07-07).

---

## E. Validation matrix (source coverage vs execution)

Execution status of **every** row: NOT_RUN. Qualification: NOT_QUALIFIED.

| Gate | Source coverage after pass 11 |
|---|---|
| G01 | Existing unit source (unchanged) |
| G02 | Existing discrete-complex unit source |
| G03 | Normative measure now published each accepted interval + unit fixture; 1000-interval distributed dynamic campaign source missing |
| G04 | Partial (composition strictness improved); full energy budget source incomplete (F3) |
| G05 | Partial; floor/fallback coverage incomplete |
| G06 | Partial; no new rank-equivalence campaign |
| G07 | Partial; composite fixtures pre-existing; no multi-parent distributed fixture |
| G08 | Collective writer agreement implemented; production-writer fault fixture missing |
| G09 | Governed all-to-all fixture added; full transaction cap proof incomplete |
| I01, I03, I09 | Existing sources |
| I02, I04–I08, I10 | Missing or partial |
| N01 | Existing source |
| N02–N08 | Missing/incomplete (N05 blocked by M07-09) |
| MP01 | Models/tests only |
| MP02 | Tile split missing (OPEN) |
| MP03 | Full live-set check + governed exchanges (partial: slab fragmentation missing) |
| MP04 | Not measured |
| MP05 | Harness corrected, not run |
| MP06 | All-plan regrid admission added; migration coexistence missing |
| MP07 | Not measured |
| MP08 | 8 MiB bounded staging implemented |
| MP09 | Not qualified |
| MP10 | OUT_OF_SCOPE_CONDITIONAL (GPU tier) |
| MP11 | Harness requires positive limit/reserve; production enforcement unchanged |
| MP12 | Divergence counters added; per-phase HWM, wait/imbalance missing |
| BP01, BP04, BP05, BP10 | Partial infrastructure (pre-existing) + plateau harness |
| BP02, BP03, BP06–BP09 | Missing |
| Cross-code (Athena++/AthenaK, IDEFIX, AREPO) | No infrastructure added; BLOCKED_EXTERNAL_DEPENDENCY for reference data |

New/changed test source (registered, not built): `tests/unit/test_composition_transport.cpp`
(zero-mass classes), `tests/unit/test_memory_governor.cpp` (two-phase baseline),
`tests/unit/mhd/test_mhd_discrete_complex.cpp` (normative definition, overflow, ordering),
`tests/integration/test_governed_alltoall_mpi.cpp` (CMake: `integration_governed_alltoall_mpi_np{1,2,4}`, labels `mhd;mpi;integration`).

---

## F. Regression and compatibility assessment

| Interface | Change | Consumers | Classification |
|---|---|---|---|
| `parallel::exchangeBoundedAlltoallBytes` | Re-implemented on the shared core; same collective sequence and results | MHD bridge, migration, RT, RT/BH/AGN bridge, tests | Behaviour-preserving refactor (risk: UNKNOWN until built) |
| `parallel::exchangeGovernedAlltoallBytes`, `exchangeStreamingAlltoallBytes`, `GovernedAlltoallOptions/Result` | New | MHD bridge regrid | New API |
| `distributed_memory.hpp` includes `memory_governor.hpp` | parallel → core (permitted direction) | all includers | Compile-time only |
| `MemoryGovernor::validateBaselineOwnedBytes / publishValidatedBaselineOwnedBytes` | New | regrid transaction | New API |
| `writeMhdFaceFluxGroupCollective(..., MemoryGovernor* = nullptr)`, `mhdFaceFluxCollectiveStagingBytes()` | Defaulted parameter, new function | snapshot writer, codec test | Source compatible |
| `MhdLevelStepperConfig::transport_staging_bytes` | New field default 0 | bridge, tests | Source compatible; MP03 refusal stricter (intentional) |
| `MhdRuntimeTelemetry` | New divergence fields; `divergence_max_normalized` now normative | counters | Semantic change, documented |
| Persisted `divergence_max_norm` / `DivergenceMaxNorm` | Value = normative global max (≤ previous value for the same state) | v26 restart, v7 snapshot | No layout/version change; documented in `docs/output_schema.md` |
| Collective `/Header/CoefficientTableSha256` | Agreed SHA | v7 collective files | Fix of PRE_EXISTING inconsistency |
| Composition strict mode | Pathological rows now rejected | MHD reference profile only (`setStrictConservation(true)` caller in `hydro_amr_runtime.cpp`) | Fix of PRE_EXISTING defect; legacy non-strict unchanged |

Nonmagnetized runs: no solver path changed; only the shared all-to-all core and the governor
gained code. Schema versions unchanged (v26/v25, v7/v6; RT/RMHD v28 contracts untouched).
Reproducibility impact: rank coordination adds agreement allreduces (deterministic); the RMS
divergence uses `allreduceSumDouble` (order may vary by MPI implementation; diagnostic only).

Defects found in this pass: none INTRODUCED knowingly. PRE_EXISTING (outside MHD scope, not
fixed): the non-MHD parts of the collective science snapshot writer rely on the outer
agreement only; a local failure between their collective HDF5 calls can still diverge the
sequence.

---

## G. Remaining blockers (complete list)

1. **M07-09 cell-local μ / table + composition** — OPEN. Needs the ρν passive-scalar lane
   (§C.5) through stepper kernels, halos, AMR and restart; not implementable safely without a
   build in this pass.
2. **M07-07 / D1 tile execution, D2 unified sizing descriptor, composition workspace** — OPEN.
3. **M07-06 halo-slab value-range fragmentation; stepper on the streaming primitive** — OPEN.
4. **M07-11 migration prepublication collective transaction and full coexistence admission** — OPEN.
5. **F1 anisotropic curl-compatible transfer, F2 R-UCT closure, F3 nonideal energy ledger** — OPEN.
6. **Production-path 2/4-rank fixtures** (nonuniform regrid, mixed refine/coarsen, remote
   authority, multi-parent, every-seam fault injection, joint MHD/RT rollback, production HDF5
   writer single-rank faults, migration rejection) — OPEN.
7. **Telemetry** (per-phase HWM, wait/imbalance, rank max/mean, coefficient-provider cost) — OPEN.
8. **BP02/03/06–09 and G/I/N campaign source; cross-code comparison** — OPEN /
   BLOCKED_EXTERNAL_DEPENDENCY for reference datasets.
9. **Non-MHD collective snapshot writer seams** — PRE_EXISTING, outside this campaign's MHD scope.

Commands run: none that configure, build, test or execute (source inspection and editing only).

# CHUI MHD — Pass 20B status: bounded magnetized migration, one communication cap, exact startup proof, streamed composition donors

Date: 2026-12-23. Base: `b358ae3` (Pass 20A on `5e31baa`). Branch `claude/quirky-edison-n2qg8a`, awaiting
review. Scope: audit findings R20-04 and R20-06 (residual M16-02/03/04/06, M07-01/02/06/11, M10-01/02/05, M12-02/06,
MP03/06/09). Persisted schemas (checkpoint v25-28, science v6/v7), `.param.txt` keys, the 512 B/active cell MP02
ceiling and the 64 MiB (approved 128) MP03 default are unchanged.

Status vocabulary: **SOURCE** (implemented), **PASS / FAIL** (observed in a run), **NOT_RUN**, **OPEN**, **BLOCKED**,
**NOT_QUALIFIED**. No statement below is a scientific qualification. No load calibration (Pass 25) and no anisotropic
CT closure (Pass 23) is claimed.

## 1. Result per item

| Item | Source | Evidence (np) | What stays open |
|---|---|---|---|
| R20-06 end-to-end streaming of magnetized migration | SOURCE | PASS 1/2/4 through the production `MigrationBalanceRuntime::rebalance` | Nonmagnetic (legacy) path still materializes records; particle commits are batched, O(batches × N) candidate rebuild |
| R20-06 one communication cap (proof, geometry, directed validation, family census) | SOURCE | PASS 1/2/4 | Node pressure on a shared node: NOT_RUN |
| R20-06 elected-owner AMR geometry proof (no root corner gather) | SOURCE | PASS 1/2/4 | — |
| R20-06 exact startup ownership proof | SOURCE | PASS 2/4 | O(N) broadcast in 4096-record chunks at startup |
| R20-06 generic regrid controller payload | unchanged | — | The 16 KiB envelope is admitted before the callback; a non-production callback's `std::vector` is still checked only after allocation (18C1 status **P**). The production V02 record is bounded at compile time, so the production path does not use a post-allocation check |
| R20-04 bounded composition donor protocol | SOURCE | PASS 2/4 against an allgather oracle, bitwise | The ten-line `HydroAmrRuntime` wrapper (live-byte sum, shadow hook) is compiled, NOT_RUN: a governed distributed composition step is BLOCKED by MP02 (21A/21B), and the table + composition rank guard is unchanged |
| G07 regrid per-parent exterior flux, shared boundary, positivity, anisotropic curl closure | unchanged | — | **OPEN** (Pass 23); existing 1e-9 mass/energy tolerance not touched |

## 2. Cap algebra

`C` = `mhd.performance.mhd_comm_budget_mib_per_rank` MiB per rank. Every communication-induced byte that is live at the
same time is charged against `C`; candidate (new-state) columns and scheduler exports stay under their own
`kPhaseResident` leases and are not wire storage.

**Migration stream** (`migration_stream_exchange.cpp`). With `L` = proof plan (4 B × (particles + patches)) + 8 B ×
moved entities, and `A` = what the stream already leased:

```
L + A + next <= C                                    (every lease, before allocation)
control   = P·(control lanes, peer tables) + patches·(wire source + manifest) + 4·outbound particles
index     = ParticleMigrationSource::indexBytes (O(sidecar + module rows), only when sending particles)
staging   = Σ_peers (one particle record out and in, one AMR patch decoder stage) + one decode record
round     = agreed min over ranks of min((C − L − A − staging)/8, transport limit)
buffers   = 4·aggregate packet(round) + staging + batch·particle record,
batch     = min(inbound particles, max(1, min(C − L − A − buffers', C/4)/record))
```

The minimum protocol unit is one fragment per peer (fragment header v2), one particle record and one fixed patch
decoder stage; no full native record population, encoded image or received patch record exists. A patch record larger
than `C` is streamed; a cap that cannot hold the unit is refused collectively before any mutation.

**Proof, geometry, validation.** `provePureMigrationExact` and the geometry proof receive `C − proof plan`, not `C` or
a separate constant. Directed AMR validation keys are limited to half of that (wire rounds take a quarter each way).
The family co-location census (2 × global families × 24 B) is checked against `C`.

**Donor phase** (`composition_donor_stream.cpp`), `L` lanes, `P` ranks:

```
coexisting = live kCommunication leases + remote-owner map + bridge composition metadata
             + group index (4 B/donor) + donor table ((8 + 8L) B/donor)
window K   = min(largest per-peer list, max(1, (C − coexisting − fixed)/2 / (P·(16 + 8 + 8L))))   agreed min
buffers    = fixed + K·P·(2·8 + 8 + 8L)          request out, request held, response out
corrections: record 8 + 8L, one source rank at a time, K' = (C − …)/2 / (P·(8 + 8L))
```

`coexisting + fixed + one entry per peer > C` is refused on every rank before any exchange. Windows carry a 64-byte
header (magic, section, stage, layout signature, lanes, step, hierarchy epoch, count, total); records are checked for
order, duplication, cell identity, finiteness and completeness.

## 3. Changes

| File / function | Change | Why |
|---|---|---|
| `migration_stream_exchange.{hpp,cpp}` (new), `migration_balance_runtime.cpp` | Magnetized path encodes from canonical SoA/sidecar/scheduler ranges and decodes incrementally into the private candidate; no native outbound/inbound record populations | R20-06 |
| `migration_wire.{hpp,cpp}` | `AmrPatchStateWireSource` (range encoder) and `AmrPatchStreamDecoder`; same v8 bytes as `encodeAmrPatchMigrationRecord` (checked byte for byte) | No wire or persisted schema change |
| `cosmosim/core/amr_patch_migration_builder.hpp` (new), `simulation_state_species.cpp` | Incremental patch commit; `ParticleMigrationSource` (indexed single-record extraction, one layout definition shared with the packer); `ParticleMigrationCommit` gains `destination_softening_expectation`, `advance_particle_generations` | Quadratic per-particle revalidation removed; batched commits |
| `migration_exact_proof.cpp` | `mean_molecular_weight` compared as a derived cache (destination NaN or the source bits) | **Pre-existing defect at `5e31baa`**: every magnetized composition migration with a finite mu cache was rejected, because unpack writes NaN and the proof compared it bit for bit |
| `amr_geometry_coverage.{hpp,cpp}`, `amr_geometry_assurance.{hpp,cpp}` | Corners routed to elected owners; only a failure gathers ≤4 samples per rank; governed transport under the cap | No root-materialized geometry |
| `startup_partition_proof.{hpp,cpp}` (new), `applyInitialGravityAwareDecomposition` | Sum/xor/sum-of-squares replaced by record-for-record comparison of (family, stable ID) before planning and (family, stable ID, intended owner) after, then exact local retention (particles, patches, gas cells) | Same ID set in another order was accepted before (test added) |
| `geometryProofCommunicationCap`, `hydro_amr_runtime.cpp`, `source_runtime.cpp` | The hydro setup, regrid-candidate and source-stage tiling proofs of a magnetized run use the MHD cap | Same cap as the migration proof |
| `composition_donor_stream.{hpp,cpp}` (new), `hydro_amr_runtime.cpp` `completeMagnetizedCompositionTransport` | Windowed requests, responses and corrections streamed into the private accumulator; legacy hydro path unchanged | R20-04 |
| `composition_transport.{hpp,cpp}` | `beginRemoteDonorFractions`, `remoteDonorIds`, `remoteDonorFractionTable` (in-place donor table) | No second copy of fractions |
| `mhd_runtime_bridge.hpp` | `compositionMetadataBytes()` | Retained neighbour metadata is charged |

**Order.** Inbound patches now append in (source rank, sender order); donor corrections apply in (source rank, cell)
order, independent of the cap. Both are deterministic. Ownership remains proven exactly before publication, and
donor results are bitwise those of the allgather reference under every tested cap.

## 4. Ownership and lifetimes

- The old state stays authoritative until the existing vote and `noexcept` publication; stream faults, proof
  refusals and accounting faults discard the private candidate and release every lease (governor committed and
  reserved return to zero in every fault case).
- Donor fractions and corrections live only in the attempt-private accumulator under the stage lease; no new persistent
  field, scheduler or directory.
- `ParticleMigrationSource` holds row indexes only and borrows the source state for the duration of the stream.

## 5. Public interface and migration notes

Additive: `core::AmrPatchInboundShape`, `core::AmrPatchMigrationBuilder`, `core::ParticleMigrationSource`, the
`SimulationState` row accessors, two defaulted members of `ParticleMigrationCommit`, the AMR coverage share helpers
(`amrCoverageElectedRank`, `AmrTilingDefect`, `findAmrTilingShareDefects`, `describeAmrTilingDefects`) and three
accumulator methods. Existing callers need no change; `verifyAmrExactTiling` keeps its diagnostics.

## 6. Measured (2 ranks, unless stated)

| Case | Logical size | Cap | Retained peak |
|---|---|---|---|
| Migration, 2 magnetized patches + 256 particles | — | 64 MiB | 33 555 728 B |
| Patch record above a low cap, 4 000 particles | 25 469 168 B record | 8 MiB | 4 184 368 B |
| Same cap, 16 000 particles | 25 469 168 B record | 8 MiB | 4 148 368 B |
| Patch record above the default cap (48³ fixture) | 85 911 792 B record | 64 MiB | 33 555 728 B |
| Donor stream (MHD attempt) | 172 288 B sent | 64 MiB / 224 KiB | 355 572 B / 192 244 B attempted peak |
| Donor + corrections, direct records | — | 128 KiB | 110 514 B (np4: 118 708 B) |

## 7. Tests

New: `integration_magnetized_migration_streaming_mpi_np{1,2,4}` (per-element digest oracle over every owned field,
byte identity of the range encoder, cap below one record, cap refusal, record above the default cap, 4× population,
faults at control sizing/exchange, candidate build, send, receive, midstream, proof stream, final accounting and
governor refusal, each with bitwise-preserved old state and canonical retry); `integration_amr_geometry_assurance_mpi_np{1,2,4}`
(exact, hole, overlap, overlap compensating a hole, cap refusal, leases); `integration_mhd_composition_donor_stream_mpi_np{2,4}`
(oracle equality at two caps, refusal, faults, corrupted requests/responses/corrections, clean retry);
a permuted-input case in `integration_migration_failure_boundaries_mpi`.

Gaining/losing scheduler and provider identities are covered by the exact proof
(`integration_migration_exact_proof_mpi`, unchanged) and the streaming digest oracle.

Focused regression results: see §8.

## 8. Verification runs

| Preset | Selection | Result |
|---|---|---|
| `mpi-hdf5-fftw-debug`, baseline `b358ae3` before the 20B edits | 83 related tests | 82 PASS, 1 Skipped (`integration_mhd_composition_production_path`) |
| `mpi-hdf5-fftw-debug`, final tree, full build | those 83 plus the new and geometry/migration neighbours (92), MPI on up to 4 ranks | 91 PASS, 1 Skipped (same), 0 FAIL |
| `cpu-only-debug`, final tree, full build | the same selection where registered (39) | 36 PASS, 3 Skipped (`integration_mhd_production_lifecycle`, `integration_mhd_composition_transaction`, `..._governed`), 0 FAIL. The three skip because the preset has no HDF5; `integration_mhd_composition_production_path` reports success in 0.00 s here and is not evidence |

`./scripts/ci/check_repo_hygiene.sh` passes on a clean export of the tracked and new files (in the working
directory it reports only the gitignored `build/` and `integration_outputs/`). NOT_RUN: the full ctest suite, the
other presets (ASan/UBSan, CUDA, Python, release), shared-node or multi-node MPI, scaling.

## 9. Limitations

- **Correction (2026-12-23).** This pass's migration fixtures had no black holes or tracers. With a host cell set,
  migration was refused (B1 "all supported fields" was not met). Fixed afterwards: ADR-SIDECAR-HOST-001 and
  `docs/repair_open_issues.md`.

- Test fixtures use 64×32×32 patches because a composition fixture on smaller patches exceeds MP02 (529 B/cell at
  64×32×32 before this pass's migration; R20-05, Pass 21A). The stepper is seeded before composition is enabled.
- Shared-node memory pressure, a governed distributed composition production step and larger rank counts: NOT_RUN.
- No performance or scaling claim; the focused timings are not calibration (Pass 25).

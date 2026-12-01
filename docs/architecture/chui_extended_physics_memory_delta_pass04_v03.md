# CHUI extended physics — memory delta, corrective pass 04 continuation v0.3

Campaign CHUI-EXT-PHYS-REF-v1. SOURCE ONLY. Every number below is a **source-derived
arithmetic model** (FP64, element counts x element sizes, checked formulas in the code),
**not** a measured RSS or peak. Status of every row: NOT_RUN / NOT_QUALIFIED. Ledger:
`chui_extended_physics_corrective_pass04_state.md`.

Same model in every column: FP64, same groups/bins/species, same c_hat, same closure,
same refinement and error budget. No precision, group, bin, c_hat or physics reduction.

## M01 — owner / lifetime inventory of changed owners

| Owner (file:symbol) | Class | Scale law | Lifetime / lease | Before -> after |
|---|---|---|---|---|
| `radiation_runtime.cpp:RadiationRuntime::advanceInterval` work states | kPhaseResident `radiation_interval_workspace` | 4 lanes x G x N per state | reserved before allocation, held to interval end | 6 states + dense source lane (25 lanes/G) -> 3 states (12 lanes/G), sparse source list (16 B/deposit) |
| same: gas copies | same lease | per record cell | same | `GasWork` x5 (gas, gas_initial, gas_saved, gas_stage, gas_s1; 100 B/cell) -> `GasConst` once (12 B photo / 20 B grey) + `GasVar` x2 (96 B photo / 32 B grey) |
| same: matter commit staging | same lease | per touched cell | until commit | `SourceTransactionBatch` plan, unreserved `push_back` of 184 B `GasCellIncrement` + ~180 B row aggregate (364–548 B/cell, **previously uncounted**) -> reserved 40 B delta + 4 B touched row (+48 B composition transfer, photo only) |
| same: rate cache | (was persistent, unleased) | per gas row | — | `RadiationPhotoRateCache` (56 B/row, `m_photo_rates.assign`, no lease) + `report.photo_rates` (64 B/row) -> **removed** (A05-01) |
| `radiation_transport.cpp:RadiationTopology` | kPhaseResident `radiation.topology.*` | records, expanded CSR, ghosts, slots, halo | per-phase leases held for the topology lifetime (continuous) | local-only estimate in the runtime -> phase-counted leases incl. retained remote records, expanded CSR, independently counted incoming requests, per-stage halo/reflux payload bounds |
| `radiation_runtime.cpp:remapRadiationAfterRegrid` | kCanonicalPersistent `radiation.regrid_moments` | changed region | reserve -> reconcile into baseline | lanes only reserved; records/coverage untracked; all-pairs scan -> lanes + records + coverage(max changed cells) + edges reserved; carried records bitwise; unchanged tiling: zero allocation |
| `collective_regrid_transaction.cpp:ControllerSidecarSnapshot` | kPhaseResident | named sidecar payloads (KiB) | apply..accept, all ranks | new (A05-09) |
| `observable_pipeline.cpp` provider + epoch | kDiagnostic | stations / plan peak | provider lease released before epoch lease -> provider lease continuous, epoch lease = plan peak - provider bytes | no double charge, no gap |
| `cosmic_ray_spectral_two_moment.cpp:CrSpectralWorkspace` | kScratchArena | 18 lanes x N + 42 x bins | per workspace lifetime | 12 lanes + 26 x bins -> 18 lanes + 42 x bins (**increase**, see M03) |
| `CrSpectralPreImage` | kPhaseResident | 8 lanes x bins x N | per coupled stepper lifetime | new: irreducible rollback term of the atomic coupled CR step |

Peak = simultaneous live set inside `advanceInterval` (canonical + work + gas + staging),
topology leases separately. Mutually exclusive maxima are not summed.

## M02 — RT interval peak (photochemistry coupling, local rank, uniform-equivalent N = n^3)

Columns in GiB. "v02" = pass 04 v02 source; "v03" = this pass. Staging v02 is the
upper bound of unreserved growth (lower bound 364 B/cell).

| n^3 | G | canonical | work v02 | work v03 | gas v02 | gas v03 | staging v02 | staging v03 | **peak v02** | **peak v03** |
|---|---|---|---|---|---|---|---|---|---|---|
| 128^3 | 3 | 0.188 | 1.172 | 0.562 | 0.977 | 0.398 | 1.070 | 0.180 | 3.41 | 1.33 |
| 128^3 | 6 | 0.375 | 2.344 | 1.125 | 0.977 | 0.398 | 1.070 | 0.180 | 4.77 | 2.08 |
| 256^3 | 3 | 1.5 | 9.375 | 4.5 | 7.812 | 3.188 | 8.562 | 1.438 | 27.25 | 10.62 |
| 256^3 | 6 | 3.0 | 18.75 | 9.0 | 7.812 | 3.188 | 8.562 | 1.438 | 38.12 | 16.62 |
| 512^3 | 3 | 12.0 | 75.0 | 36.0 | 62.5 | 25.5 | 68.5 | 11.5 | 218.0 | 85.0 |
| 512^3 | 6 | 24.0 | 150.0 | 72.0 | 62.5 | 25.5 | 68.5 | 11.5 | 305.0 | 133.0 |

Formulas: canonical 32 G B/cell; work v02 200 G, v03 96 G B/cell; gas v02 500, v03 204
B/cell; staging v02 548 (upper), v03 92 B/cell. Excluded and listed separately: topology
(records + ghosts 4 x surface x 16 B + CSR), halo/reflux payloads (O(active faces x G)),
hydro/gas/composition canonical state, persistence overlap.

Mechanisms (no change of equations): algebraic PD-ARS identity
`U^n + h/2[T(U^n)+T(U*)] + h/2 S(U*) == (U^n+U*)/2 + h/2 T(U*)` removes t0, t1, tmp, unew;
the accepted state is swapped, not copied; rejected substeps never touched `u`/`gas`, so
`gas_saved`/`gas_initial` are redundant (opening gas re-read from unmutated rows at
commit); the Heun matter blend is applied in place. Extra compute: none (one fewer copy
per substep). Alias safety: `ustar` is overwritten only after `T(U*)` was written into
`rate`; synchronous stage inputs preserved (no Gauss–Seidel effect).

Irreducible full-domain terms: canonical moments; `u` (accepted, kept until the global
verdict), `ustar` (stage state), `rate` (transport rate) — three states are required by a
two-stage method whose second explicit evaluation consumes the stage-1 state while the
opening state must survive for rollback. Not yet implemented (documented next step):
patch-batched local implicit solves already allocate nothing per cell; batching the
transport rate itself by patch would need per-stage halo ownership of the batch boundary
(open).

Distributed node aggregate (example, 4 ranks/node, uneven layout 40/30/20/10 % of 256^3,
G = 3): v03 peaks 4.25 / 3.19 / 2.12 / 1.06 GiB, node sum 10.62 GiB (+ topology leases,
which now include the retained remote metadata of each rank: global records x 72 B gather
buffer per rank). The rank maximum (4.25 GiB) is what must fit a rank budget; the node sum
what must fit node RAM.

## M03 — CR storage (2 species x 16 bins, FP64)

| n^3 | canonical (both species) | workspace v02 / v03 (one species) | pre-image (one species, coupled step) |
|---|---|---|---|
| 128^3 | 4.0 | 0.188 / 0.281 | 2.0 |
| 256^3 | 32.0 | 1.5 / 2.25 | 16.0 |
| 512^3 | 256.0 | 12.0 / 18.0 | 128.0 |

This is an **increase**, stated honestly: A05-04 required (a) the face exchange and
enthalpy lanes (2 x N), (b) gas staging (4 x N) and (c) an atomic combined S+P step.
The pre-image is irreducible for an atomic Lie split of two operators whose failures
are detected on different states (proof: P's validation needs all bins of a cell after S;
holding S's result for all bins without committing is the same size as the pre-image).
Avoidable copies removed: per-bin dry-run and commit reuse the same trial lanes; the
momentum step uses 32 x bins per-cell scratch, no per-thread spectra. When the CR01
runtime stage exists the stage-level transaction pre-image should subsume this one
(shared, not additive) — open, recorded in the ledger.

## M04 — AMR / MPI / persistence

* RT regrid: unchanged tiling -> no allocation; changed region only; reservation covers
  lanes, records, coverage and edges; baseline reconciled for lanes AND records.
* Regrid transaction: controller sidecars snapshotted on every rank (KiB scale).
* Topology: O(log P) owner lookup; gather buffer admitted before the allgather; retained
  remote metadata counted before growth; per-stage halo/reflux payloads bounded
  independently (incoming requests counted from the received bytes).
* Not yet: persistent packed peer buffers (each exchange still allocates its payload
  vectors, now within the admitted bound); direct receive into ghost storage (open).

## M05 — observables / neutrinos

Provider lease continuous; epoch lease covers the remainder; station capacity reconciled.
Disk: `max_product_mib` bounds one staged epoch; a re-accepted step briefly coexists with
its previous generation (<= 2 x for that step). Neutrino history unchanged (A04-10 open).

## M06 — gates authored (NOT_RUN)

* `tests/unit/test_rhd_reference_backends.cpp`: exact workspace formula per coupling mode
  and strict reduction vs the v02 formula.
* `tests/unit/test_rt_photochemistry_runtime.cpp`: coupled runtime budgets.
* `tests/integration/test_rt_distributed_halo_mpi.cpp`: topology leases visible and
  released; asymmetric low headroom refuses collectively.
* `tests/unit/test_cosmic_ray_transport.cpp`: workspace descriptor 18 lanes + 42 x bins.
* `bench/bench_extended_physics_kernels.cpp`: prints the v03 RT workspace formula
  (benchmark hook; not run).
High-water instrumentation: the governor's `peak_committed_bytes`/`peak_reserved_bytes`
per owner label above are the hooks; no measurement was taken.

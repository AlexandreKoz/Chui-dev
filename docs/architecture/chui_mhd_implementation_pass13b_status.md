# CHUÍ MHD implementation pass 13B

Repair mode. Source baseline SHA-256 is `314d1fcd83bcdc132be085fb4578021cd03da746e12663b2fcbdd8f6b687299a`. The attached file was named `Chui-dev-main(7).zip` and matched the digest specified for `Chui-dev-main(7)(4).zip`. New execution is **NOT_RUN** and qualification is **NOT_QUALIFIED**.

| Finding | Source status | Production correction and fixture source |
|---|---|---|
| M14-01 | IMPLEMENTED_UNVALIDATED | `MhdLevelStepper::admitMemory` reserves peer tables and collectively probes the minimum transport metadata after phase admission. `runItemsRound` co-admits caller staging and a committed minimum transport reservation before packing. `MpiMhdHaloTransport::exchangeStreaming` forwards the governor and reservation to `boundedAlltoallImpl`, which verifies governor, class and coverage against exchanged counts, then reserves only the additional cursor/wire demand. The MPI stepper fixture squeezes one rank to the exact phase-and-peer requirement and checks collective transport rejection and retry. The transport fixture uses an exact-limit minimum reservation to detect double charging. |
| M14-02 | IMPLEMENTED_UNVALIDATED | The vector wrapper borrows its table. The adapter and decoder use synchronous non-owning byte callbacks. Checked caller arithmetic is inside the pre-count agreement. Round boundary planning, resource votes, allocation/packing, receive validation and ordered apply have matched boundaries. After a consumer failure MPI completes the matched rounds before all ranks reject. Stage rollback restores canonical gas/faces and resets imports and candidate reconciliation fields. Fixtures inject wrapper, count, pack/entry and late halo-consumer failures, plus asymmetric coexisting-byte overflow. MPI process loss is outside this contract. |
| M14-03 | IMPLEMENTED_UNVALIDATED | `SendView::storageBytes` counts outer and backing capacities for owning vectors. Span callers explicitly declare total unique backing and descriptor capacity. MPI and serial charge the full output table and payloads when applicable. Serial full receive copies directly into the result. Exact-count arrays and byte buffers have no capacity growth. Fresh standard-vector cursor/output capacities are checked against their reservations. Fixtures compare aliased versus independent buffers, spare capacity, serial fallback and fixed cursor capacity at 2^40 logical rounds. The cursor and full-result APIs use the supported standard libraries' exact allocation for fresh vector sizing. A library that overallocates is detected after sizing, so the strict preallocation guarantee for those vectors depends on that library behavior. |
| M14-04 | IMPLEMENTED_UNVALIDATED | `runItems` elects one lexicographic boundary at a time. There are no proposal payloads, merge vectors, boundary keys retained across rounds, or retained slab-fragment tables. Current profile credit and process/node governor credit constrain each attempt. A refused preallocation vote shrinks the round or fragment before retry. A single oversized parent is emitted in contiguous planes, rows or value ranges, with a minimum derived from its wire record and transport staging. MPI selects a matched per-peer limit after seeing actual counts and can further reduce it under node contention. The fixed two-16-MiB staging floor is gone. The additional scalar reductions for boundary election and retry have no performance evidence. |
| M14-05 | IMPLEMENTED_UNVALIDATED | The registered 1-, 2- and 4-rank fixtures link the real workflow transport and invoke `admitMemory` with finite governors. They test uneven/empty ranks, periodic anisotropic and mixed-level geometries, multiple profile limits, independently constrained host credit, actual reservation high-water, and same-stepper retry after late halo consumption. Owned leaves are compared with a serial reference at absolute tolerance `1e-13`; rollback uses exact value equality. The fixture directly tests the production adapter and admission path, while the surrounding full workflow remains outside that fixture. |
| M14-06 | IMPLEMENTED_UNVALIDATED | Communication leases outlive their arrays on normal return, rejection, and destruction. The attempt frees every send, receive and decoder reference before releasing coverage. Re-admission reuses the existing same-governor peer lease or acquires new coverage before releasing it. The phase and topology member leases now outlive their owned arrays. Full-result move assignment destroys the previous result before releasing its lease. Phase/topology changes that require replacement may conservatively reserve both coverages during the vote. Tests assert the settled class commitments, peak demand, re-admission and final release. |

## Capacity and ordering

For a production streaming exchange, the accounted heap live set is

```text
L = W * sizeof(ExchangePeer) + W * sizeof(span<byte>)
    + unique send backing capacity + receive value staging capacity
    + W * 2 * sizeof(size_t)
    + W * 2 * (2 * sizeof(int) + sizeof(size_t))
    + maximum packed MPI send round + maximum packed MPI receive round.
```

The last four terms are owned by transport. The stepper's minimum reservation covers exactly those terms at one byte per active peer, and transport reserves any excess. Logical traffic is the sum of transmitted span sizes and remains part of separate sent/received telemetry. A shared span is charged once by its owner even when its contents fan out to multiple peers. The generic full-return API also includes the result's outer vector and per-peer capacities. There is no old/new wire or schedule coexistence. Fixed automatic storage and MPI/allocator internals are outside owned array capacity. Halo imports are separately admitted in level-resident memory because they supply the stage's ghost values after wire staging is destroyed. Local-only patch copies continue to use phase scratch coverage.

Analytically, the fixture's `32 × 24 × 24` PPM leaf sends up to `3 × 24 × 24 × 9 × 8 = 124,416` logical bytes in one x-normal ghost-cell slab, before framing. This exceeds the 65,536-byte combined cap on its own. For a conventional 64-bit MPI ABI, count/cursor heap storage is 48 bytes per rank in the communicator, or 192 bytes at four ranks. Neither claim is a measurement.

The rank-invariant reconciliation key preserves destination, kind, axis and source authority order. The box upper corner now breaks ties. Topology identifies writes intersecting another item's source footprint and the scheduler isolates those writes, so an MPI pack cannot move across a source-changing write. Overlapping destination writes are applied in list order, and independent halo slices decode into the same contiguous import layout. Numerical kernels, persistent schemas, and stage chronology retain their existing definitions.

## Shared callers and historical evidence

`exchangeBoundedAlltoallBytes` retains its vector signature and legacy collective sequence for migration, radiation, and the RT/BH/AGN bridge. Its wrapper no longer allocates a temporary span table. Governed full-return regrid callers now include physical vector capacities, and their available cap-only mode is explicit. Their caller-side regrid transaction and retained payloads remain **DEFERRED_OUT_OF_SCOPE**, as do TreePM's materialized planner and broader migration/HDF5 transactions.

C++ callers of managed span streaming must supply `span_storage_bytes`. A null governor requires explicit cap-only mode and a positive cap. Callback adapters pass a synchronous `ByteFragmentConsumer` whose callable lives through the call. In-tree `MhdHaloTransport` implementations now return combined peak capacity and can supply a minimum transport charge. `planMemory().communication_bytes` represents the effective ceiling. `communication_pool_bytes` represents retained exact-size peer storage.

Stabilization II lists historical MP02 failures and the MP03 hierarchy fixture repair in WP06. Its later failure inventory includes `integration_mhd_hierarchy_runtime:1474` (magnetised-shock initial condition), `integration_mhd_amr_mpi_restarts:138`, the Hall dispersion failure/Debug timeout in `integration_mhd_nonideal_reference`, the HDF5 production lifecycle failure and the missing `/MHD/FaceFlux` restart cases. The two historical stabilization ledgers remain as supplied. None of that evidence qualifies this patch.

## Patch inventory

15 files, 2 new and 13 modified. No deletions or renames.

- `CMakeLists.txt`
- `docs/architecture/chui_mhd_implementation_pass13b_status.md` (new)
- `include/cosmosim/core/byte_fragment_consumer.hpp` (new)
- `include/cosmosim/core/memory_governor.hpp`
- `include/cosmosim/mhd/mhd_level_stepper.hpp`
- `include/cosmosim/parallel/distributed_memory.hpp`
- `src/core/memory_governor.cpp`
- `src/mhd/mhd_level_stepper.cpp`
- `src/mhd/mhd_level_topology.cpp`
- `src/parallel/distributed_memory_transport.cpp`
- `src/workflows/internal/mhd_runtime_bridge.cpp`
- `src/workflows/internal/mhd_runtime_bridge.hpp`
- `tests/integration/test_governed_alltoall_mpi.cpp`
- `tests/integration/test_mhd_hierarchy_runtime.cpp`
- `tests/integration/test_mhd_level_stepper_mpi.cpp`

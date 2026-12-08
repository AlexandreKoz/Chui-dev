# CHUI-MHD Pass 13 — Bounded MPI Transport: status ledger

Scope: M12-01, M10-05, M07-06, M12-03 (PERF §6, MP03/MP06).
Execution evidence: **NOT_RUN** (source-only; nothing was configured, compiled or executed).
Qualification: **NOT_QUALIFIED**.

## 1. Finding disposition and remaining limitations

| Finding | Status | Disposition |
|---|---|---|
| M12-01 (round plans allocated before admission and not accounted) | IMPLEMENTED_UNVALIDATED | The governed, streaming and legacy byte all-to-all paths and the `MpiContext` bounded gathers now generate round layouts on demand through `BoundedMpiRoundCursor`, which keeps O(W) storage. No structure grows with the round count R. Admission uses an allocation-free shape probe before any cursor or buffer is allocated. |
| M12-01 residual: TreePM zoom high-res all-gather | OPEN | `gravity/tree_pm_coupling.cpp` still calls the legacy `planBoundedMpiTransferRounds`, which now materialises its plan over the cursor with identical layouts. Its retained layout is still 16·W·R bytes. It is outside the MHD scope. |
| M10-05 (aggregate communication cap) | IMPLEMENTED_UNVALIDATED | The transport caps the complete live set twice: before the count exchange, and after the counts arrive but before allocation. The live set is send + coexisting + consumer staging + round buffers + counts + cursors. A rejection on any rank is agreed by every rank. The stepper checks each round's live set against its communication lease before allocating anything for that round. |
| M07-06 (bounded production communication, halo fragmentation) | IMPLEMENTED_UNVALIDATED | The MHD level stepper's halo, reconciliation, cross-level and compare exchanges, and its round-proposal exchange, run on `MhdHaloTransport::exchangeStreaming`. Halo slabs are split into planes, then rows, then values. Fragments are decoded straight into `halo_import`. |
| M12-03 (communication collective failure seams) | IMPLEMENTED_UNVALIDATED | Local preparation is agreed before every collective. Consumer failures are deferred until the round sequence finishes and then agreed. The stepper's `agree` follows every streaming call. |

Remaining limitations:
- **Recovery:** recovery from an MPI process failure is not claimed. A non-`MPI_SUCCESS` return throws locally and cannot be agreed.
- **Ungoverned stepper:** a standalone stepper with no admitted communication lease passes `communication_cap_bytes = 0` to the transport. This keeps the Pass 05 behaviour of the in-process fixtures. Production admits a lease whenever a governor exists.
- **Ordered items are staged:** write-list items whose destination overlaps another item's destination, or another item's conservative source footprint, are staged per source and applied in list order after the round. The staging is bounded by the round's received values and admitted before allocation. Only halo values and unordered items are consumed directly.
- **Decoder scan cost:** each source's decoder scans the round's item span forward, so one round costs O(W·N_round) checks. No index memory is used.
- **Full-receive exchanges remain elsewhere:**
  - The bridge regrid-authority request, reply and notice exchanges (`exchangeGovernedAlltoallBytes`) still receive into leased, capped full payloads. They are now cursor-based. Their streaming migration belongs to the deferred regrid-transaction refactor (PARTIAL).
  - The non-MHD callers of `exchangeBoundedAlltoallBytes` keep full receives: radiation, RT/BH/AGN bridge, migration balance, and three other `mhd_runtime_bridge.cpp` exchanges that go through `exchangeBoundedAlltoallBytes`.
- **Stepper transport cap:** the stepper sets the cap to `comm_budget_bytes`, not to `min(comm_budget, limits.comm_max_bytes_per_rank)`. The lease check is the binding limit.

## 2. Modified files and production call paths

Files:
- `include/cosmosim/parallel/distributed_memory.hpp`: `BoundedMpiRoundCursor`, `GovernedAlltoallOptions::consumer_staging_bytes`, `exchangeStreamingAlltoallSpans`, `streamingAlltoallTransportBytes`.
- `src/parallel/distributed_memory_transport.cpp`:
  - cursor and allocation-free shape probe;
  - legacy planner rebuilt over the cursor;
  - `boundedAlltoallImpl` rewritten over a span send view and two cursors, with pre-count admission;
  - new seam `alltoall_pre_count`.
- `src/parallel/distributed_memory_mpi.cpp`: `gatherBytesToRoot` and `allgatherBytesBounded` use the cursor.
- `include/cosmosim/mhd/mhd_level_stepper.hpp`: `MhdStreamingExchangeLimits`, `MhdFragmentConsumer`, pure virtual `exchangeStreaming`, `Item::ordered` (fills existing padding), `PeerDecoder`, streaming members, `m_fragment_reservation`.
- `src/mhd/mhd_level_stepper.cpp`:
  - streaming `runItemsRound`, with a `direct` destination hook;
  - streaming proposal parser in `planExchangeRounds`;
  - halo fragment sub-key in `roundKey`;
  - accounting updates in `communicationCapacityBytes`, `planMemory` and `admitMemory`;
  - seams `exchange.consume` and `rounds.consume`.
- `src/mhd/mhd_level_topology.cpp`: `fragmentHaloItems`, `classifyReceiveOrdering`, `exchangePieceLimitBytes`, serial `exchangeStreaming`, and the topology post-check that now includes the fragment lease.
- `src/workflows/internal/mhd_runtime_bridge.{hpp,cpp}`: `MpiMhdHaloTransport::exchangeStreaming`; `transport_staging_bytes` is now set from `streamingAlltoallTransportBytes`.
- Tests and CMake: see §6.

Production MHD path:

```
mhd_runtime_bridge (MpiMhdHaloTransport)
  MhdLevelStepper::exchangeHalo / applyItemsWrite / reconcileFaces
    -> runItems -> runItemsRound
      -> MhdHaloTransport::exchangeStreaming
        -> MpiMhdHaloTransport::exchangeStreaming
          -> parallel::exchangeStreamingAlltoallSpans
            -> boundedAlltoallImpl (cursors)
          <- fragment consumer
             (PeerDecoder: halo_import | ordered staging | item scratch -> apply)

MhdLevelStepper::planExchangeRounds
  -> exchangeStreaming(one shared flat span, W views)
  <- ProposalParser -> merge lists
```

The stepper no longer calls `MhdHaloTransport::exchange`.

## 3. Capacity equations and scaling laws

Symbols:
- W: world size.
- B: round limit (`mpiTransportRoundLimitBytes`, 16 MiB by default).
- s_p, r_p: logical send and receive bytes for peer p.
- ℓ: the per-peer round share, ℓ = min(INT_MAX, ⌊B/W⌋).

Round layout, generated on demand for round r:

```
offset_p(r) = min(s_p, r·ℓ)
count_p(r)  = min(ℓ, s_p − offset_p(r))
R           = max_p ⌈s_p / ℓ⌉
```

The largest round is round 0, of size R_s0 = Σ_p min(ℓ, s_p), which is at most B.

Retained layout memory:

| | Bytes | Depends on R? |
|---|---|---|
| Before (send + receive plans) | 16·W·(R_s + R_r) | yes |
| Now (two cursors) | 2·16·W = 32·W | no |

Transport live set, charged and capped on every rank:

```
L = Σ s_p + coexisting + consumer_staging + T  [+ Σ r_p in full mode]
T = R_s0 + R_r0 + 16·W + 32·W   (round buffers, counts, cursors)
T ≤ 2·B + 48·W
```

T is `streamingAlltoallTransportBytes`. For messages of at least W·ℓ bytes per peer it is independent of message size.

Admission order inside the transport:
1. **Pre-count:** Σ s_p + coexisting + consumer_staging + 16·W is checked first. Then the 16·W count-array lease is reserved, and only then are the count arrays allocated.
2. **Post-count:** the full L is checked, then the transport lease T − 16·W is reserved, and only then are the cursors and round buffers allocated (plus the receive payloads in full mode).

Stepper round, one round per rank:

```
peak = S_wire + 8·V_stage + min(T_bound, S_wire + R_wire + 48·W) + W·(sizeof(PeerDecoder) + 16)
     ≤ Σ_cross 16·v + 384·W
     = model round
     ≤ m_comm_reservation ≤ B_comm
```

- V_stage = Σ_p (ordered_p + max scratch_p). It is 0 for halo phases.
- Piece limit: P = max(4 KiB, B_comm / 8) model bytes. Every halo and reconciliation item is at most P.
- Round partition: rounds hold at most B_comm − 384·W model bytes.

Planning (round proposals):

```
live = 72·k_local + flat + W·(sizeof(ProposalParser) + 16) + 8·lists + 72·k_merge + T_bound + comm capacity
     ≤ B_comm
```

The W − 1 send copies and W − 1 receive copies of the old scheme are gone.

Halo fragments:
- Fragment metadata lease: N_frag·sizeof(Item). It is reserved after a counting pass and before allocation.
- Fragment offset: off = off_parent + (lo − lo_parent[a])·stride_a·vpc, where stride_2 = e_x·e_y, stride_1 = e_x, stride_0 = 1, and vpc = 9 (ghost cells) or 1 (ghost faces).
- Contiguity holds because axes outside a are 1 cell wide, and a guard throws if they are not.

## 4. Allocation and lease ownership

| Storage | Owner / class | Lease and lifetime |
|---|---|---|
| Count arrays (16·W) | transport / kCommunication | `metadata_lease`, reserved before allocation and held for the whole exchange |
| Round buffers + 2 cursors | transport / kCommunication | `round_lease`, reserved after counts and before allocation, released on return or throw |
| Full-mode receive payloads | caller (`GovernedAlltoallResult`) | `result.lease`, declared first so it is destroyed after the payloads |
| MHD send staging, receive staging, decoders, send view | stepper / kCommunication | `m_comm_reservation` (round model plus per-peer metadata); exact per-round sizing after the check |
| MHD transport staging inside `MpiMhdHaloTransport` | covered by `m_comm_reservation` through `transport_staging_bytes` | the transport is called with `governor = nullptr`, so nothing is double-counted and nothing moves to another class |
| Halo fragment list | stepper topology / kPhaseResident | `m_fragment_reservation` (topology governor), declared before `m_halo_items`; handed over in `admitMemory` (with the topology lease), released on a rebuild without fragments |
| Retained round boundaries | stepper / kCommunication | `m_retained_rounds_reservation` (Pass 11), excluded from the transport's coexisting term |
| Planning workspace | stepper / kCommunication | `planning_reservation`, held through the streaming proposal exchange |

## 5. Collective failure boundaries

Transport (`boundedAlltoallImpl`), every rank:
1. Agree on pre-count admission and the count arrays (seam `alltoall_pre_count`).
2. `MPI_Alltoall` of the counts.
3. Agree on the shape, cap, leases and allocation (seam `alltoall_post_count`).
4. `allreduce` of the round count.
5. R rounds of `MPI_Alltoallv`. A consumer exception is caught and the remaining rounds still complete.
6. Agree on the consumer failure.

Empty and zero-work ranks take part in every step. Ranks with no work send zero layouts.

Stepper round:
1. `agree("exchange packing")`: sizing, lease check, then allocation.
2. `exchangeStreaming`: the transport agrees consumer failures (seam `exchange.consume`).
3. `agree("exchange receive")`: per-source completeness (seam `exchange.receive`).
4. `agree("exchange apply")`: the list-order pass.

Planning:
1. Staging is agreed.
2. Streaming (seam `rounds.consume`).
3. The union and the retained-plan admission are agreed.

A failed exchange touches only candidate stage storage, import buffers and staging. The interval `RollbackGuard` restores canonical state, so no partial candidate becomes authoritative. No allocation happens inside a noexcept transition: `BoundedMpiRoundCursor::layout` does not allocate.

## 6. Added fixtures (registered, NOT_RUN)

- **`tests/unit/test_parallel_distributed_memory.cpp`**, `testBoundedMpiRoundCursorOnDemand`:
  - cursor and legacy planner give identical layouts;
  - R = 5·10¹¹ rounds are addressed in 16·W storage;
  - first, middle, last and post-last layouts are exact;
  - invalid limits are rejected;
  - transport bytes are independent of logical size.
- **`tests/integration/test_governed_alltoall_mpi.cpp`**, cases (7)–(11), registered at 1, 2 and 4 ranks with 256 B rounds:
  - one shared payload sent through W views, verified byte by byte without rebuilding any message;
  - growing message size at a fixed 96 KiB cap, with the live-set decomposition and agreed rejection;
  - asymmetric consumer-staging rejection with zero bytes delivered;
  - one-rank pre-count and post-count failures;
  - lease committed during consumption and released after success, rejection and consumer failure.
- **`tests/integration/test_mhd_level_stepper_mpi.cpp`**, registered at 1, 2 and 4 ranks, production path with 4000 B transport rounds:
  - a 64 KiB budget, below one ghost slab of 110,592 model bytes;
  - bitwise equality with the serial reference (halo reconstruction plus shared face, edge and record reconciliation);
  - peak at most the budget, and every fragment at most one round;
  - one-rank consumer failures at `rounds.consume` and `exchange.consume` are refused by every rank, nothing is committed, and the ranks stay in lock-step.
- **`tests/integration/test_mhd_hierarchy_runtime.cpp`**:
  - the in-process and checked transports stream 1000 B fragments that split values;
  - `testOneRankPreparationFailureAgreed` adds the `rounds.consume` and `exchange.consume` seams under collective-matching verification;
  - the existing 2- and 4-rank bounded-round fixtures now run on the streaming path.

## 7. Effects on non-MHD callers

- **`planBoundedMpiTransferRounds`:** unchanged signature and layouts; now implemented over the cursor. Its callers are TreePM zoom (gravity) and the unit tests.
- **`exchangeBoundedAlltoallBytes`, `exchangeGovernedAlltoallBytes`, `exchangeStreamingAlltoallBytes`:** same results. They wrap an O(W) span view (16·W bytes) and run on cursors, so no per-round plans are built. Governed mode now holds the count arrays, round buffers and cursors in transient leases; `result.lease` covers the receive payloads only (before, it also held the round bytes).
- **`GovernedAlltoallOptions`:** new field `consumer_staging_bytes`, placed before `owner`. Designated initializers must keep the field order.
- **`MpiContext::gatherBytesToRoot` and `MpiContext::allgatherBytesBounded`:** cursor-based, with identical collective sequences.
- **New test-only seam:** `alltoall_pre_count` (`COSMOSIM_MPI_TEST_FAULT`).
- **`MhdHaloTransport`:** new pure virtual `exchangeStreaming`. Every implementer must add it. In-tree implementers are updated: serial, bridge MPI, and the three test transports.
- **Stepper behaviour:** `exchangePieceLimitBytes` lowers the split floor from 64 KiB to 4 KiB. Splitting is unchanged for any budget of at least 512 KiB, including the 64 MiB default.
- **Schemas:** no change to snapshot, restart, configuration or provenance schemas. The MHD wire format (header plus values in list order) is unchanged.

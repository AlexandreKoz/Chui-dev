#pragma once

// CHUI-RT-BH-AGN-REF-v1, RT companion sections 5 and 7 (RT02, RT06):
// level-synchronous finite-volume M1 transport over the authoritative leaf
// radiation records.
//
// Discretization: dU/dt = -(1/a) sum_faces A F_hat / V (comoving A, V; the
// factor 1/a converts the comoving divergence to physical; dt is proper).
// Transport variables (E, G = F c_hat/c) with speed c_hat: the reduced-speed
// system is the standard M1 system in (E, G) (RT companion section 6), so the
// physical flux F is recovered exactly as G c/c_hat.
// Reconstruction: unsplit piecewise-linear MC per axis with JOINT limiting of
// (E, G) — one theta per cell and axis so both face states remain in the
// admissible cone (no independent clipping of E or F). First-order variant.
// Riemann: HLL with exact M1 eigenvalue bounds (radiation_closure), GLF
// (global safe bound c_hat) per-face fallback when HLL is non-finite.
// Faces: each face flux is computed by every adjacent record from bitwise
// identical inputs (same code path, same ghost data), hence equal and
// opposite; at coarse/fine interfaces the coarse face flux is REPLACED by the
// area sum of the fine face fluxes (fine authority, per stage: reflux).
// Ghosts (axis slabs, width 2, no corners needed): same level copy; finer ->
// volume average of the ratio-2 children (admissible by convexity); coarser ->
// piecewise-constant prolongation (admissible); domain boundary: periodic
// wrap, outflow (zero gradient) or reflecting (normal G negated). Boundary
// conditions are the radiation's own declaration (physics.rt_boundary),
// independent of gravity.
// Stage admissibility: after a stage every cell must satisfy E >= 0,
// |G| <= c_hat E; otherwise the WHOLE stage is recomputed first-order GLF
// (realizable for the sum-of-speeds CFL <= 1/2) and counted; if still
// inadmissible the stage is rejected (caller rolls back and halves dt).
// Scope (pass 01): single-rank records (multi-rank halo exchange is not
// implemented; admission refuses rt with > 1 MPI rank).

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/core/config_rt_bh_agn.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::radiation {

struct RadiationTransportSettings {
  core::RtRiemannSolverConfig riemann = core::RtRiemannSolverConfig::kHll;
  core::RtReconstructionConfig reconstruction = core::RtReconstructionConfig::kPlmMc;
  core::RtBoundaryConfig boundary = core::RtBoundaryConfig::kPeriodic;
  std::array<double, 3> domain_origin_comoving{0.0, 0.0, 0.0};
  std::array<double, 3> domain_extent_comoving{0.0, 0.0, 0.0};
  double c_hat_code = 0.0;          // transport speed (c_hat), code velocity
  // Continuation (F01): distributed transport. Null or a single-rank context
  // keeps the rank-local topology; otherwise ghosts whose source cells live
  // on other ranks are served by a bounded per-peer halo exchange each stage
  // and coarse/fine registers are reconciled across ranks (no mesh
  // replication: only record METADATA of neighbouring records is held).
  const parallel::MpiContext* mpi = nullptr;
  // Continuation v03 (A05-06/M01): optional governor. When set, the topology
  // reserves every construction phase (records, gathered metadata, retained
  // neighbours, expanded bucket CSR, ghosts, slots, halo values and the
  // bounded per-stage halo/reflux payloads) BEFORE allocating and holds the
  // leases for its own lifetime. Not owned.
  core::MemoryGovernor* governor = nullptr;
};

// Working moments (E, G) for all records, layout identical to the canonical
// lanes (group-major per record).
struct RadiationWorkState {
  std::vector<double> e;
  std::vector<double> gx;
  std::vector<double> gy;
  std::vector<double> gz;
  void resize(std::size_t n) {
    e.assign(n, 0.0);
    gx.assign(n, 0.0);
    gy.assign(n, 0.0);
    gz.assign(n, 0.0);
  }
  [[nodiscard]] std::size_t size() const noexcept { return e.size(); }
};

struct RadiationStageDiagnostics {
  std::uint64_t hll_fallback_faces = 0U;
  std::uint64_t first_order_stage_fallbacks = 0U;
  std::uint64_t inadmissible_cells = 0U;
  // Rate of comoving energy (E V_comov per unit time) leaving through PHYSICAL
  // boundaries (outflow, reflecting walls); rank and AMR interfaces are not
  // boundaries. Pass 03 (E01): includes the 1/a divergence factor of the
  // evolved equation, so dE_total/dt = sources - outflow exactly.
  double boundary_energy_outflow_code = 0.0;
  // Pass 03 (E01): same for the evolved reduced flux G = F c_hat/c (vector
  // momentum ledger; a reflecting wall carries the radiation-pressure flux).
  std::array<double, 3> boundary_flux_outflow_code{};
  // v03 (A05-05/08): halo payload or reflux contribution rejected (malformed,
  // non-finite, duplicate or missing); the rate is not formed.
  bool exchange_rejected = false;
};

// Ghost-source map and reflux structure of the leaf record tiling.
class RadiationTopology {
 public:
  RadiationTopology(const core::RadiationMomentSoa& moments, const RadiationTransportSettings& settings);

  struct GhostSource {
    // kRemote (F01): source cells read through HALO SLOTS; `cells` hold slot
    // indices (cell_count = 1 same/coarser, 8 finer) and `relation` the level
    // relation of the source (0 same, 1 coarser, 2 finer). Continuation v03
    // (A05-08): a relation-2 ghost may mix children of several records and
    // owners; local children use SELF slots refreshed from the local state.
    enum class Kind : std::uint8_t { kSameLevel = 0, kCoarser = 1, kFiner = 2, kOutflow = 3, kReflecting = 4, kRemote = 5 };
    Kind kind = Kind::kOutflow;
    std::uint8_t relation = 0U;
    std::uint32_t record = 0U;
    std::array<std::uint32_t, 8> cells{};  // kFiner: 8 children; otherwise cells[0]
    std::uint8_t cell_count = 1U;
    std::int8_t reflect_axis = -1;
  };
  // Ghost slab index: record, axis (0..2), side (0 = low, 1 = high), layer
  // (0 = adjacent, 1 = second), transverse (u, v) of the slab.
  [[nodiscard]] const GhostSource& ghost(std::uint32_t record, int axis, int side, int layer, std::uint32_t u,
                                         std::uint32_t v) const;
  // Coarse faces whose neighbor is finer: (record, cell, axis, side) -> true.
  [[nodiscard]] bool faceIsCoarseFine(std::uint32_t record, std::uint32_t cell, int axis, int side) const;
  [[nodiscard]] std::size_t recordCount() const noexcept { return m_records.size(); }
  // Corrective pass 04 (A01-10): exact retained bytes of a topology built
  // for `moments` (records, ghost slabs, bucket index) plus an upper bound of
  // the coarse/fine face keys, computed WITHOUT allocating, so the owner can
  // admit it before construction (checked arithmetic).
  [[nodiscard]] static std::uint64_t constructionBytes(const core::RadiationMomentSoa& moments);
  // F01: checked upper bound of the distributed additions: gathered record
  // metadata (global_records x 136 B, gather buffer + retained neighbours),
  // one halo slot per ghost cell value (local_ghosts x 8 children bound) of
  // groups x 4 doubles, request/send lists and two exchange payload copies.
  [[nodiscard]] static std::uint64_t distributedBytesBound(std::uint64_t global_records, std::uint64_t local_ghosts,
                                                           std::uint32_t groups);
  [[nodiscard]] bool distributed() const noexcept { return m_mpi != nullptr; }
  [[nodiscard]] std::size_t localRecordCount() const noexcept { return m_local_count; }
  [[nodiscard]] std::size_t haloSlotCount() const noexcept { return m_slot_source.size(); }
  // COLLECTIVE (distributed only): refresh every halo slot from its owner for
  // the work state `values` (groups x 4 doubles per slot); self slots are
  // refreshed locally (also single-rank). Returns false (never throws past
  // the caller's collective agreement) on a malformed or non-finite payload.
  [[nodiscard]] bool exchangeHalo(const RadiationWorkState& values, std::uint32_t groups) const;
  // Checked bytes of the retained halo values plus the bounded per-stage
  // halo/reflux payloads (admitted in construction phase C).
  [[nodiscard]] std::uint64_t stagePayloadBound() const noexcept { return m_stage_payload_bound; }
  [[nodiscard]] std::uint64_t remoteFineFaceCount() const noexcept { return m_remote_fine_faces; }
  [[nodiscard]] std::uint64_t remoteCoarseFaceCount() const noexcept { return m_remote_coarse_faces; }
  [[nodiscard]] std::span<const double> haloSlot(std::uint32_t slot, std::uint32_t group) const {
    return {m_halo.data() + (static_cast<std::size_t>(slot) * m_groups + group) * 4U, 4U};
  }
  // Remote (record, cell) source of a halo slot (record index >= local count).
  [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> slotSource(std::uint32_t slot) const {
    return m_slot_source.at(slot);
  }
  [[nodiscard]] int recordOwner(std::uint32_t record) const { return m_owner.at(record); }
  [[nodiscard]] const core::RadiationPatchRecord& recordAt(std::uint32_t record) const {
    return m_records.at(record).record;
  }
  [[nodiscard]] std::int64_t localRecordByPatchId(std::uint64_t patch_id) const;

  // Bucket index geometry (public type; built by the topology).
  struct BucketGrid {
    std::array<double, 3> origin{};
    std::array<double, 3> width{};
    std::array<std::uint32_t, 3> count{1U, 1U, 1U};
    [[nodiscard]] std::uint64_t buckets() const noexcept {
      return static_cast<std::uint64_t>(count[0]) * count[1] * count[2];
    }
  };

 private:
  friend class RadiationLevelSolver;
  // Bucket index (A01-10): uniform buckets over the record bounding box,
  // bucket width = smallest record extent per axis (enlarged until the
  // bucket count is <= max(64, 8 records)); CSR lists of the records that
  // overlap each bucket. A point lookup scans one bucket instead of every
  // record (the pass-01 O(P) scan made construction O(P x ghosts)).
  [[nodiscard]] static BucketGrid bucketGrid(const core::RadiationMomentSoa& moments);
  [[nodiscard]] static std::array<std::uint32_t, 6> bucketRange(const BucketGrid& grid,
                                                                const core::RadiationPatchRecord& record);
  BucketGrid m_bucket_grid;
  std::vector<std::uint64_t> m_bucket_offsets;  // size buckets + 1 (A04-07: 64-bit)
  std::vector<std::uint32_t> m_bucket_records;
  struct RecordInfo {
    core::RadiationPatchRecord record{};
    std::array<std::uint64_t, 3> slab_offset{};  // into m_ghosts per axis (both sides, both layers)
  };
  [[nodiscard]] static BucketGrid bucketGridOf(const std::vector<RecordInfo>& records);
  [[nodiscard]] std::int64_t findContainingRecord(const std::array<double, 3>& point, int preferred_level) const;
  std::vector<RecordInfo> m_records;  // local records first, then remote neighbours (F01)
  std::size_t m_local_count = 0;
  std::vector<int> m_owner;           // per record: owning rank
  const parallel::MpiContext* m_mpi = nullptr;
  std::uint32_t m_groups = 0;
  // Halo (F01): slot -> remote (record, cell); per rank: requested slots in
  // order and the local (record, cell) list that rank requests from us.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> m_slot_source;
  std::vector<std::vector<std::uint32_t>> m_recv_slots;
  std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> m_send_cells;
  mutable std::vector<double> m_halo;
  std::vector<GhostSource> m_ghosts;
  std::vector<std::uint64_t> m_coarse_fine_faces;  // sorted keys
  RadiationTransportSettings m_settings;
  // v03: sorted (patch_id, local index) for O(log P) owner lookups.
  std::vector<std::pair<std::uint64_t, std::size_t>> m_local_by_id;
  std::uint64_t m_remote_fine_faces = 0U;    // local fine faces whose coarse neighbour is remote (layer 0)
  std::uint64_t m_remote_coarse_faces = 0U;  // local coarse faces with at least one remote child
  std::uint64_t m_stage_payload_bound = 0U;
  std::vector<core::MemoryReservation> m_leases;  // per construction phase, released at destruction
  void buildGhosts(const RadiationTransportSettings& settings, int world_rank);
};

// Explicit transport operator T(U) (flux divergence) on the full record set.
class RadiationLevelSolver {
 public:
  RadiationLevelSolver(const core::RadiationMomentSoa& moments, const RadiationTopology& topology,
                       RadiationTransportSettings settings);
  // rate = T(U) (per proper time). Returns false if any flux is non-finite.
  // `inverse_scale_factor` = 1/a at the stage time. `first_order` forces
  // first-order GLF everywhere (stage fallback).
  [[nodiscard]] bool transportRate(const RadiationWorkState& state, double inverse_scale_factor, bool first_order,
                                   RadiationWorkState& rate, RadiationStageDiagnostics& diagnostics) const;
  // Stable proper timestep: cfl / max_cells(sum_d c_hat / dx_phys_d).
  [[nodiscard]] double stableTimeStep(double cfl, double scale_factor) const;
  [[nodiscard]] bool admissible(const RadiationWorkState& state, std::uint64_t& bad_cells) const;
  [[nodiscard]] std::uint32_t groups() const noexcept { return m_groups; }

 private:
  const core::RadiationMomentSoa& m_moments;
  const RadiationTopology& m_topology;
  RadiationTransportSettings m_settings;
  std::uint32_t m_groups = 0U;
};

}  // namespace cosmosim::radiation

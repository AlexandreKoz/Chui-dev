#pragma once

// CHUI pass 20B (R20-06, M16-02): transactional, shape-preadmitted
// construction of the patch part of an authoritative migration commit.
//
// The builder is the ONE implementation of the AMR patch migration commit:
// SimulationState::commitAmrPatchMigration() feeds it from native records, and
// the magnetized runtime migration feeds it directly from the incremental wire
// decoder. Every destination lane is allocated once, from shapes agreed before
// any payload arrives; inbound cells, scheduler-independent metadata, f64 face
// fluxes and radiation moments are written in place; kept patches are copied
// row by row. No population of native gas-cell records exists.
//
// Layout contract: kept patches in their current order, then the inbound slots
// in slot order (their cells, magnetic faces and radiation values likewise),
// independent of the order in which the slots are filled. Values are
// independent of the fill order; the internal storage order of adaptive
// sparse composition rows follows the fill order.
//
// Transaction: nothing in the state changes before publish(). Destroying an
// unpublished (or failed) builder leaves the state exactly as it was. publish()
// performs every global validation first and then only noexcept moves.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::core {

// Fixed shape of one inbound patch, agreed before its payload.
struct AmrPatchInboundShape {
  std::uint64_t patch_id = 0U;
  std::uint32_t cell_count = 0U;
  std::int32_t level = 0;
  std::array<std::uint16_t, 3> cell_dims{};
  bool has_magnetic_faces = false;
  bool has_radiation = false;
  // Radiation payload carries a non-empty photochemistry remainder.
  bool has_species_remainder = false;
  // Number of inbound cells carrying an explicit adaptive-sparse composition
  // row (capacity admitted before the cells arrive; 0 for dense layouts).
  std::uint32_t explicit_sparse_rows = 0U;
};

class AmrPatchMigrationBuilder final {
 public:
  // `removal` supplies the world rank, run-wide magnetic identity and the
  // outbound/stale patch and stale cell removals; its inbound_records are not
  // read. `removal` and `state` must outlive the builder. Performs every
  // removal/identity check of the commit and writes the kept patches.
  AmrPatchMigrationBuilder(SimulationState& state,
                           const AmrPatchMigrationCommit& removal,
                           std::span<const AmrPatchInboundShape> inbound);
  ~AmrPatchMigrationBuilder();
  AmrPatchMigrationBuilder(const AmrPatchMigrationBuilder&) = delete;
  AmrPatchMigrationBuilder& operator=(const AmrPatchMigrationBuilder&) = delete;

  // Upper bound of the bytes the constructor and publish() allocate for these
  // shapes (destination lanes, identity map and transient publish indices),
  // computed without allocating. Used to admit the private candidate before
  // construction.
  [[nodiscard]] static std::uint64_t estimateCandidateBytes(
      const SimulationState& state,
      const AmrPatchMigrationCommit& removal,
      std::span<const AmrPatchInboundShape> inbound);

  // Payload of one slot. Each call checks identity, bounds and order (cells and
  // lane values arrive contiguously) before writing.
  void beginPatch(std::size_t slot, const AmrPatchMigrationFields& fields);
  void writeCell(std::size_t slot, std::uint32_t local_cell, std::uint32_t owning_rank,
                 const GasCellMigrationFields& fields);
  void beginMagnetic(std::size_t slot, const MagneticFacePatchRecord& record,
                     std::string_view coefficient_table_sha256);
  // axis 0..2: values [first, first + values.size()) of the patch's face lane.
  void writeMagneticFaces(std::size_t slot, std::size_t axis, std::size_t first, std::span<const double> values);
  void beginRadiation(std::size_t slot, const RadiationPatchRecord& record, std::string_view spectral_sha256,
                      std::uint32_t group_count, double scale_factor);
  // lane 0..3 = energy, flux x, flux y, flux z.
  void writeRadiationValues(std::size_t slot, std::size_t lane, std::size_t first, std::span<const double> values);
  void addPendingFluxRegister(std::size_t slot, const PendingFluxRegisterRecord& record);
  void addTemporalHistory(std::size_t slot, AmrTemporalBoundaryHistoryRecord record);
  // Completeness and per-patch physical validation (magnetic divergence,
  // radiation realizability).
  void finishPatch(std::size_t slot);

  // Global validation, then noexcept publication. Every slot must be finished.
  void publish();

  [[nodiscard]] std::size_t inboundCount() const noexcept;
  // Cells of one inbound slot in the final layout (valid after construction).
  [[nodiscard]] std::uint32_t slotFirstCell(std::size_t slot) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

}  // namespace cosmosim::core

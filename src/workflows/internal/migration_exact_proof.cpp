#include "workflows/internal/migration_exact_proof.hpp"

#include <bit>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/checked_arithmetic.hpp"

namespace cosmosim::workflows::internal {
namespace {

[[nodiscard]] constexpr std::uint64_t splitMix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

// Order-dependent field fingerprint. Deterministic across ranks and builds
// (pure integer arithmetic on IEEE-754 bit patterns).
class FieldKey {
 public:
  explicit FieldKey(std::uint64_t stable_id) noexcept : m_state(splitMix64(stable_id)) {}
  void add(std::uint64_t value) noexcept { m_state = splitMix64(m_state ^ splitMix64(value + m_count++)); }
  void add(double value) noexcept { add(std::bit_cast<std::uint64_t>(value)); }
  void addLane(std::span<const double> lane) noexcept {
    add(static_cast<std::uint64_t>(lane.size()));
    for (const double v : lane) add(v);
  }
  // The exact validator treats keys as opaque 64-bit identities; zero is the
  // conventional unassigned sentinel, so fold it away deterministically.
  [[nodiscard]] std::uint64_t value() const noexcept { return m_state == 0U ? 1U : m_state; }

 private:
  std::uint64_t m_state;
  std::uint64_t m_count = 0U;
};

enum class Family : std::uint8_t { kParticle, kGasCell, kPatch, kMagnetic };

[[nodiscard]] const char* familyName(Family family) noexcept {
  switch (family) {
    case Family::kParticle: return "particle";
    case Family::kGasCell: return "gas cell";
    case Family::kPatch: return "AMR patch";
    case Family::kMagnetic: return "magnetic face patch";
  }
  return "unknown";
}

[[nodiscard]] std::size_t familyRowCount(const core::SimulationState& state, Family family) {
  switch (family) {
    case Family::kParticle: return state.particles.size();
    case Family::kGasCell: return state.cells.size();
    case Family::kPatch: return state.patches.size();
    case Family::kMagnetic: return state.magnetic_faces.patches.size();
  }
  return 0U;
}

[[nodiscard]] std::span<const double> magneticLane(
    const core::MagneticFaceSoa& soa, std::size_t record, std::size_t axis) {
  const core::MagneticFacePatchRecord& r = soa.patches[record];
  const std::size_t nx = r.nx;
  const std::size_t ny = r.ny;
  const std::size_t nz = r.nz;
  const auto checked = [](std::span<const double> lane, std::uint64_t offset, std::size_t count) {
    if (offset > lane.size() || count > lane.size() - static_cast<std::size_t>(offset)) {
      throw std::runtime_error("exact migration proof found a magnetic face lane outside its flat storage");
    }
    return lane.subspan(static_cast<std::size_t>(offset), count);
  };
  if (axis == 0U) return checked(soa.face_flux_x_comoving, r.flux_x_offset, (nx + 1U) * ny * nz);
  if (axis == 1U) return checked(soa.face_flux_y_comoving, r.flux_y_offset, nx * (ny + 1U) * nz);
  return checked(soa.face_flux_z_comoving, r.flux_z_offset, nx * ny * (nz + 1U));
}

// Appends (stable id, field key) for each owned record of the family.
void collectFamilyKeys(
    const core::SimulationState& state, Family family, std::uint32_t world_rank,
    std::vector<std::uint64_t>& ids, std::vector<std::uint64_t>& keys) {
  switch (family) {
    case Family::kParticle: {
      const auto& p = state.particles;
      const auto& id = state.particle_sidecar.particle_id;
      if (id.size() != p.size()) throw std::runtime_error("exact migration proof: particle identity lane mismatch");
      for (std::size_t row = 0U; row < p.size(); ++row) {
        if (state.particleOwningRank(row) != world_rank) continue;
        FieldKey key(id[row]);
        key.add(p.position_x_comoving[row]);
        key.add(p.position_y_comoving[row]);
        key.add(p.position_z_comoving[row]);
        key.add(p.velocity_x_peculiar[row]);
        key.add(p.velocity_y_peculiar[row]);
        key.add(p.velocity_z_peculiar[row]);
        key.add(p.mass_code[row]);
        ids.push_back(id[row]);
        keys.push_back(key.value());
      }
      return;
    }
    case Family::kGasCell: {
      const auto& c = state.cells;
      const auto& g = state.gas_cells;
      if (g.size() != c.size()) throw std::runtime_error("exact migration proof: gas sidecar row mismatch");
      const auto emit = [&](std::size_t row) {
        const std::uint64_t gas_id = g.gas_cell_id[row];
        FieldKey key(gas_id);
        key.add(c.center_x_comoving[row]);
        key.add(c.center_y_comoving[row]);
        key.add(c.center_z_comoving[row]);
        key.add(c.mass_code[row]);
        key.add(g.velocity_x_peculiar[row]);
        key.add(g.velocity_y_peculiar[row]);
        key.add(g.velocity_z_peculiar[row]);
        key.add(g.density_code[row]);
        key.add(g.internal_energy_code[row]);
        key.add(g.metal_mass_code[row]);
        ids.push_back(gas_id);
        keys.push_back(key.value());
      };
      if (state.patches.size() == 0U) {
        for (std::size_t row = 0U; row < c.size(); ++row) emit(row);
        return;
      }
      for (std::size_t patch = 0U; patch < state.patches.size(); ++patch) {
        if (state.patches.owning_rank[patch] != world_rank) continue;
        const std::uint64_t first = state.patches.first_cell[patch];
        const std::uint64_t count = state.patches.cell_count[patch];
        if (first + count > c.size()) {
          throw std::runtime_error("exact migration proof: owned patch cell range exceeds cell storage");
        }
        for (std::uint64_t row = first; row < first + count; ++row) emit(static_cast<std::size_t>(row));
      }
      return;
    }
    case Family::kPatch: {
      const auto& p = state.patches;
      for (std::size_t row = 0U; row < p.size(); ++row) {
        if (p.owning_rank[row] != world_rank) continue;
        FieldKey key(p.patch_id[row]);
        key.add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.level[row])));
        key.add(p.parent_patch_id[row]);
        key.add(p.morton_key[row]);
        key.add(static_cast<std::uint64_t>(p.cell_count[row]));
        key.add(p.origin_x_comoving[row]);
        key.add(p.origin_y_comoving[row]);
        key.add(p.origin_z_comoving[row]);
        key.add(p.extent_x_comoving[row]);
        key.add(p.extent_y_comoving[row]);
        key.add(p.extent_z_comoving[row]);
        key.add((static_cast<std::uint64_t>(p.cell_dim_x[row]) << 32U) |
                (static_cast<std::uint64_t>(p.cell_dim_y[row]) << 16U) |
                static_cast<std::uint64_t>(p.cell_dim_z[row]));
        ids.push_back(p.patch_id[row]);
        keys.push_back(key.value());
      }
      return;
    }
    case Family::kMagnetic: {
      const auto& m = state.magnetic_faces;
      for (std::size_t row = 0U; row < m.patches.size(); ++row) {
        const core::MagneticFacePatchRecord& r = m.patches[row];
        FieldKey key(r.patch_id);
        key.add(r.geometry_generation);
        key.add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.level)));
        key.add((static_cast<std::uint64_t>(r.nx) << 42U) ^ (static_cast<std::uint64_t>(r.ny) << 21U) ^
                static_cast<std::uint64_t>(r.nz));
        key.add(r.origin_x_comoving);
        key.add(r.origin_y_comoving);
        key.add(r.origin_z_comoving);
        key.add(r.cell_width_x_comoving);
        key.add(r.cell_width_y_comoving);
        key.add(r.cell_width_z_comoving);
        for (std::size_t axis = 0U; axis < 3U; ++axis) key.addLane(magneticLane(m, row, axis));
        ids.push_back(r.patch_id);
        keys.push_back(key.value());
      }
      return;
    }
  }
}

void requireValid(const parallel::ExactOwnershipPartitionReport& report, std::string_view caller,
                  Family family, std::string_view what) {
  if (report.valid()) return;
  throw std::runtime_error(std::string(caller) + ": exact pure-migration proof rejected " +
                           familyName(family) + " " + std::string(what) + " coverage (duplicate=" +
                           std::to_string(report.duplicate_count) + ", missing=" +
                           std::to_string(report.missing_count) + ", extra=" +
                           std::to_string(report.extra_count) + ")");
}

[[nodiscard]] std::uint64_t proveFamily(
    const core::SimulationState& before, const core::SimulationState& after, Family family,
    const parallel::MpiContext& mpi_context, core::MemoryGovernor* memory_governor,
    std::string_view caller) {
  const auto world_rank = static_cast<std::uint32_t>(mpi_context.worldRank());
  std::vector<std::uint64_t> before_ids;
  std::vector<std::uint64_t> before_keys;
  std::vector<std::uint64_t> after_ids;
  std::vector<std::uint64_t> after_keys;
  core::MemoryReservation key_lease;
  std::exception_ptr preparation;
  try {
    const std::size_t before_rows = familyRowCount(before, family);
    const std::size_t after_rows = familyRowCount(after, family);
    const std::size_t lanes = core::checkedSizeMultiply(
        core::checkedSizeAdd(before_rows, after_rows, "exact migration proof rows"), 2U,
        "exact migration proof key lanes");
    const auto key_bytes = static_cast<std::uint64_t>(core::checkedSizeMultiply(
        lanes, sizeof(std::uint64_t), "exact migration proof key bytes"));
    if (memory_governor != nullptr && key_bytes != 0U) {
      key_lease = memory_governor->reserve(
          core::MemoryClass::kScratchArena, key_bytes, "migration.exact_proof.keys");
      key_lease.commit();
    }
    before_ids.reserve(before_rows);
    before_keys.reserve(before_rows);
    after_ids.reserve(after_rows);
    after_keys.reserve(after_rows);
    collectFamilyKeys(before, family, world_rank, before_ids, before_keys);
    collectFamilyKeys(after, family, world_rank, after_ids, after_keys);
  } catch (...) {
    preparation = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(preparation, "exact pure-migration proof key preparation");

  const auto identity = parallel::validateExactGlobalOwnershipPartition(
      mpi_context, after_ids, before_ids, memory_governor);
  requireValid(identity, caller, family, "stable-ID");
  const auto fields = parallel::validateExactGlobalOwnershipPartition(
      mpi_context, after_keys, before_keys, memory_governor);
  requireValid(fields, caller, family, "field");
  return identity.global_owned_count;
}

}  // namespace

PureMigrationProofReport provePureMigrationExact(
    const core::SimulationState& before,
    const core::SimulationState& after,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller) {
  std::exception_ptr provider_failure;
  try {
    const bool before_magnetic = !before.magnetic_faces.empty();
    const bool after_magnetic = !after.magnetic_faces.empty();
    // A rank may legitimately gain or lose every magnetic patch; provider
    // identity only has to agree where both sides hold an authoritative table.
    if (before_magnetic && after_magnetic &&
        (before.magnetic_faces.coefficient_table_sha256 != after.magnetic_faces.coefficient_table_sha256 ||
         before.magnetic_faces.contract != after.magnetic_faces.contract)) {
      throw std::runtime_error(std::string(caller) +
                               ": exact pure-migration proof found a changed magnetic provider identity");
    }
  } catch (...) {
    provider_failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(provider_failure, "exact pure-migration provider identity");

  PureMigrationProofReport report;
  report.global_particle_count =
      proveFamily(before, after, Family::kParticle, mpi_context, memory_governor, caller);
  report.global_gas_cell_count =
      proveFamily(before, after, Family::kGasCell, mpi_context, memory_governor, caller);
  report.global_patch_count =
      proveFamily(before, after, Family::kPatch, mpi_context, memory_governor, caller);
  report.global_magnetic_patch_count =
      proveFamily(before, after, Family::kMagnetic, mpi_context, memory_governor, caller);
  return report;
}

}  // namespace cosmosim::workflows::internal

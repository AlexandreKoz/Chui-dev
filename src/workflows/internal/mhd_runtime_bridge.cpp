// CHUI-MHD-REF-v1 workflow composition (pass 02). UNVALIDATED source.
// See workflows/internal/mhd_runtime_bridge.hpp for the ownership contract.

#include "workflows/internal/mhd_runtime_bridge.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/stage_transaction.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/io/mhd_restart_state.hpp"
#include "cosmosim/mhd/mhd_amr.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/workflows/hydro_amr_runtime.hpp"

namespace cosmosim::workflows::internal {
namespace {

constexpr std::uint64_t k_fnv_offset = 1469598103934665603ULL;
constexpr std::uint64_t k_fnv_prime = 1099511628211ULL;
constexpr std::size_t k_descriptor_words = 12U;
constexpr std::uint64_t k_mib = 1024ULL * 1024ULL;

void mix(std::uint64_t& hash, std::uint64_t word) noexcept;

// Lattice digest of one leaf (level, integer origin, cells): the magnetic
// record geometry generation. Shared by the directory and by every producer
// of new magnetic records (regrid, migration) so bindFaces always agrees.
[[nodiscard]] std::uint64_t latticeGeneration(std::int32_t level,
                                              const std::array<std::int64_t, 3>& origin_cell,
                                              const std::array<std::int64_t, 3>& cells) noexcept {
  std::uint64_t generation = k_fnv_offset;
  mix(generation, static_cast<std::uint64_t>(static_cast<std::int64_t>(level)));
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    mix(generation, static_cast<std::uint64_t>(origin_cell[axis]));
    mix(generation, static_cast<std::uint64_t>(cells[axis]));
  }
  return generation | 1U;
}

void mix(std::uint64_t& hash, std::uint64_t word) noexcept {
  for (int byte = 0; byte < 8; ++byte) {
    hash ^= (word >> (8 * byte)) & 0xFFULL;
    hash *= k_fnv_prime;
  }
}

[[noreturn]] void fail(std::string_view phase, const std::string& detail) {
  throw std::runtime_error("MHD_RUNTIME (" + std::string(phase) + "): " + detail);
}

[[nodiscard]] std::uint64_t checkedBytesMultiply(std::uint64_t lhs, std::uint64_t rhs,
                                                 std::string_view context) {
  if (rhs != 0U && lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
    fail("admission", std::string(context) + " overflows 64-bit byte arithmetic");
  }
  return lhs * rhs;
}

[[nodiscard]] std::int64_t roundToLattice(double value, std::string_view what) {
  const double rounded = std::nearbyint(value);
  if (!std::isfinite(value) || std::abs(value - rounded) > 1.0e-6 ||
      std::abs(rounded) > 9.0e15) {
    std::ostringstream stream;
    stream << what << " does not lie on the integer AMR lattice (value " << value << ")";
    fail("lattice", stream.str());
  }
  return static_cast<std::int64_t>(rounded);
}

[[nodiscard]] core::StageRejectionKind rejectionKindFor(mhd::MhdErrorCode code) noexcept {
  switch (code) {
    case mhd::MhdErrorCode::kNonPositiveState:
    case mhd::MhdErrorCode::kStiffnessBudgetExceeded:
      return core::StageRejectionKind::kNumericalRetry;
    case mhd::MhdErrorCode::kMemoryBudgetExceeded:
      return core::StageRejectionKind::kResourceRefused;
    default:
      return core::StageRejectionKind::kInvalidState;
  }
}

struct Descriptor {
  std::uint64_t patch_id = 0U;
  std::int32_t level = 0;
  std::array<std::int64_t, 3> cells{};
  std::array<double, 3> origin{};
  std::array<double, 3> extent{};
  std::int32_t owner_rank = 0;
  std::size_t local_patch_row = static_cast<std::size_t>(-1);
};

}  // namespace

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

int MpiMhdHaloTransport::rank() const noexcept { return std::max(m_mpi.worldRank(), 0); }

int MpiMhdHaloTransport::size() const noexcept {
  return m_mpi.isEnabled() ? std::max(m_mpi.worldSize(), 1) : 1;
}

std::vector<std::vector<std::uint8_t>> MpiMhdHaloTransport::exchange(
    const std::vector<std::vector<std::uint8_t>>& send) {
  if (size() == 1) {
    return std::vector<std::vector<std::uint8_t>>(1U);
  }
  return parallel::exchangeBoundedAlltoallBytes(m_mpi, send);
}

std::uint64_t MpiMhdHaloTransport::allreduceMaxUint64(std::uint64_t value) {
  return m_mpi.allreduceMaxUint64(value);
}

double MpiMhdHaloTransport::allreduceMinDouble(double value) {
  return m_mpi.allreduceMinDouble(value);
}

double MpiMhdHaloTransport::allreduceMaxDouble(double value) {
  return -m_mpi.allreduceMinDouble(-value);
}

void MpiMhdHaloTransport::allreduceSumDoubles(std::span<double> values) {
  m_mpi.allreduceSumDoublesInPlace(values);
}

// ---------------------------------------------------------------------------
// Bridge
// ---------------------------------------------------------------------------

MhdRuntimeBridge::MhdRuntimeBridge(const core::SimulationConfig& config,
                                   const parallel::MpiContext& mpi_context,
                                   core::MemoryGovernor* memory_governor,
                                   const core::UnitSystem& units)
    : m_config(config),
      m_mpi(mpi_context),
      m_governor(memory_governor),
      m_units(units),
      m_transport(mpi_context) {
  if (!config.mhd.enabled) {
    throw std::logic_error("MhdRuntimeBridge constructed for an MHD-disabled run");
  }
  // Pass 04: direct construction must obey the same precise admission as the
  // capability report and the HydroAmrRuntime factory (composition, observables,
  // linear-response neutrinos, regrid, rebalance, ...).
  if (const std::string refusal = mhdProductionDispatchRefusal(config, core::ModePolicy{});
      !refusal.empty()) {
    throw std::invalid_argument("MHD_UNSUPPORTED_PHYSICS: " + refusal);
  }
  m_policy = mhd::mhdNumericsPolicyFromConfig(config.mhd);
  m_temperature_dependent_coefficients = config.mhd.nonideal.enabled &&
      config.mhd.nonideal.coefficient_provider == core::MhdCoefficientProviderConfigMode::kTable;
  if (config.mhd.nonideal.enabled) {
    // Pass 05 (M05-04/M03-04): the HDF5 table (axes, three coefficient and
    // three B->0 tables, string axes, largest read buffer) is admitted from
    // its dataset extents before a single dataset is read.
    if (m_governor != nullptr &&
        config.mhd.nonideal.coefficient_provider == core::MhdCoefficientProviderConfigMode::kTable) {
      m_provider_reservation = m_governor->reserve(
          core::MemoryClass::kPersistentCache,
          mhd::TableMhdCoefficientProvider::admissionBytes(
              std::filesystem::path(config.mhd.nonideal.coefficient_table_path)),
          "mhd_runtime.coefficient_table");
      m_provider_reservation.commit();
    }
    m_provider = mhd::makeConfiguredCoefficientProvider(config.mhd);
    mhd::MhdPhysicalPropertyModel properties{};
    properties.units = &m_units;
    // Part-1 reference mean molecular weight, the runtime-wide convention of
    // temperatureKelvinPerInternalEnergyCode (composition-dependent mu is a
    // separate gated closure; see pass-02 ledger R-MU).
    properties.mean_molecular_weight = hydro::k_part1_reference_mean_molecular_weight;
    m_rate = std::make_unique<mhd::MhdNonIdealRateOperator>(
        m_provider.get(), properties, m_policy.stiffness, config.mhd.nonideal.ohmic_enabled,
        config.mhd.nonideal.hall_enabled, config.mhd.nonideal.ambipolar_enabled);
  }
}

MhdRuntimeBridge::~MhdRuntimeBridge() = default;

std::uint64_t MhdRuntimeBridge::ownedCapacityBytes() const noexcept {
  std::uint64_t bytes = m_stepper ? m_stepper->ownedCapacityBytes() : 0U;
  for (const LocalPatch& patch : m_patches) {
    bytes += patch.gas.ownedCapacityBytes() + patch.rows.capacity() * sizeof(std::uint32_t);
  }
  return bytes;
}

mhd::MhdLevelAdvanceOptions MhdRuntimeBridge::advanceOptions() const {
  mhd::MhdLevelAdvanceOptions options{};
  options.nonideal = m_rate.get();
  // Synchronized leaf AMR reconciles coarse/fine fluxes and EMFs at every
  // stage: no pending register, so neither edge nor boundary-flux integrals
  // are required by the production path (both remain available for audits).
  options.produce_edge_integrals = false;
  // Pass 04 (M03-12): accepted open/wall boundary gas and non-ideal Poynting
  // work enter the conservation budget. The integrals live in the stepper's
  // admitted level-resident boundary planes (O(patch surface)); they are
  // requested only when the global domain has a non-periodic side, so a fully
  // periodic run keeps its pass-02 memory plan.
  bool physical_boundary = false;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    physical_boundary = physical_boundary ||
        m_level_domain.lower[axis] != mhd::MhdBoundaryKind::kPeriodic ||
        m_level_domain.upper[axis] != mhd::MhdBoundaryKind::kPeriodic;
  }
  options.produce_boundary_flux_integrals = physical_boundary;
  // Pass 05 (M03-02): accepted face mass integrals for the composition owner.
  options.produce_face_mass_integrals = m_composition_transport;
  return options;
}

void MhdRuntimeBridge::setCompositionTransport(bool enabled) {
  // Corrective pass 04 (A03-04): a temperature-dependent coefficient table
  // samples T = mu m_p P / (k_B rho) with the Part-1 REFERENCE mean molecular
  // weight bound at construction, while an active composition sidecar
  // (Part-2 thermochemistry, ionization) gives every cell its own mu and the
  // gas thermodynamic refresh already uses that cell-local mu. The two
  // temperatures disagree for ionized/molecular gas, so the coefficient table
  // would be sampled at the wrong (rho, T) point. Until the cell-local mu is
  // carried through the MHD primitive cache including ghosts, the exact
  // combination is refused (the flag is collective, so every rank refuses
  // together, before any mutation). Constant coefficients do not depend on T
  // and stay admitted.
  if (enabled && m_temperature_dependent_coefficients) {
    fail("admission",
         "MHD_UNSUPPORTED_PHYSICS: mhd_nonideal.coefficient_provider=table samples "
         "temperature with the reference mean molecular weight, but the active gas composition "
         "makes mu cell-local; temperature-dependent coefficients with composition are refused "
         "until the authoritative cell-local mu is routed into the coefficient evaluation "
         "(audit A03-04)");
  }
  if (enabled == m_composition_transport) {
    return;
  }
  m_composition_transport = enabled;
  // Re-admission with (or without) the face-mass lanes at the next bind.
  m_stepper.reset();
  m_face_neighbours.clear();
  m_remote_cells.clear();
  m_composition_reservation.release();
}

std::uint64_t MhdRuntimeBridge::topologyFingerprint(const core::SimulationState& state) const {
  std::uint64_t hash = k_fnv_offset;
  const core::PatchSoa& patches = state.patches;
  mix(hash, patches.size());
  for (std::size_t p = 0; p < patches.size(); ++p) {
    if (patches.cell_count[p] == 0U) {
      continue;
    }
    mix(hash, patches.patch_id[p]);
    mix(hash, static_cast<std::uint64_t>(static_cast<std::int64_t>(patches.level[p])));
    mix(hash, patches.first_cell[p]);
    mix(hash, patches.cell_count[p]);
    mix(hash, std::bit_cast<std::uint64_t>(patches.origin_x_comoving[p]));
    mix(hash, std::bit_cast<std::uint64_t>(patches.origin_y_comoving[p]));
    mix(hash, std::bit_cast<std::uint64_t>(patches.origin_z_comoving[p]));
    mix(hash, std::bit_cast<std::uint64_t>(patches.extent_x_comoving[p]));
    mix(hash, std::bit_cast<std::uint64_t>(patches.extent_y_comoving[p]));
    mix(hash, std::bit_cast<std::uint64_t>(patches.extent_z_comoving[p]));
    mix(hash, patches.cell_dim_x[p]);
    mix(hash, patches.cell_dim_y[p]);
    mix(hash, patches.cell_dim_z[p]);
  }
  mix(hash, state.cells.size());
  return hash;
}

void MhdRuntimeBridge::buildDirectory(const core::SimulationState& state,
                                      const MhdDomainSpec& domain) {
  const int my_rank = m_transport.rank();
  std::vector<std::uint8_t> local_bytes;
  std::vector<Descriptor> local;
  std::exception_ptr failure;
  try {
    const core::PatchSoa& patches = state.patches;
    if (!patches.isConsistent()) {
      fail("directory", "PatchSoa lanes are inconsistent");
    }
    for (std::size_t p = 0; p < patches.size(); ++p) {
      if (patches.cell_count[p] == 0U) {
        continue;
      }
      if (patches.cell_dim_x[p] == 0U || patches.cell_dim_y[p] == 0U || patches.cell_dim_z[p] == 0U ||
          !(patches.extent_x_comoving[p] > 0.0) || !(patches.extent_y_comoving[p] > 0.0) ||
          !(patches.extent_z_comoving[p] > 0.0)) {
        fail("directory",
             "MHD requires explicit restart-authoritative patch geometry on every leaf patch");
      }
      Descriptor descriptor{};
      descriptor.patch_id = patches.patch_id[p];
      descriptor.level = patches.level[p];
      descriptor.cells = {patches.cell_dim_x[p], patches.cell_dim_y[p], patches.cell_dim_z[p]};
      descriptor.origin = {patches.origin_x_comoving[p], patches.origin_y_comoving[p],
                           patches.origin_z_comoving[p]};
      descriptor.extent = {patches.extent_x_comoving[p], patches.extent_y_comoving[p],
                           patches.extent_z_comoving[p]};
      descriptor.owner_rank = my_rank;
      descriptor.local_patch_row = p;
      local.push_back(descriptor);
      const std::array<std::uint64_t, k_descriptor_words> words{
          descriptor.patch_id,
          static_cast<std::uint64_t>(static_cast<std::int64_t>(descriptor.level)),
          static_cast<std::uint64_t>(descriptor.cells[0]),
          static_cast<std::uint64_t>(descriptor.cells[1]),
          static_cast<std::uint64_t>(descriptor.cells[2]),
          std::bit_cast<std::uint64_t>(descriptor.origin[0]),
          std::bit_cast<std::uint64_t>(descriptor.origin[1]),
          std::bit_cast<std::uint64_t>(descriptor.origin[2]),
          std::bit_cast<std::uint64_t>(descriptor.extent[0]),
          std::bit_cast<std::uint64_t>(descriptor.extent[1]),
          std::bit_cast<std::uint64_t>(descriptor.extent[2]),
          static_cast<std::uint64_t>(static_cast<std::int64_t>(descriptor.owner_rank))};
      const std::size_t offset = local_bytes.size();
      local_bytes.resize(offset + sizeof(words));
      std::memcpy(local_bytes.data() + offset, words.data(), sizeof(words));
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD leaf directory preparation");
  // Pass 04 (M03-04): admit the gathered directory, the decoded descriptor
  // table and the replacement row maps BEFORE they are allocated. Counts are
  // agreed collectively (zero-patch ranks contribute zero), so every rank
  // admits from the same global descriptor count. The previous row maps stay
  // charged until the replacement is built (old + new coexistence).
  std::uint64_t local_cells = 0U;
  for (const Descriptor& d : local) {
    local_cells += static_cast<std::uint64_t>(d.cells[0] * d.cells[1] * d.cells[2]);
  }
  const std::uint64_t global_descriptors =
      m_transport.size() > 1 ? m_mpi.allreduceSumUint64(local.size()) : local.size();
  core::MemoryReservation directory_reservation{};
  core::MemoryReservation row_map_reservation{};
  failure = nullptr;
  try {
    if (m_governor != nullptr) {
      const std::uint64_t per_descriptor = k_descriptor_words * sizeof(std::uint64_t) +
          sizeof(Descriptor) + sizeof(mhd::MhdRemotePatchDescriptor) +
          6U * sizeof(std::uint64_t) /* canonical epoch tuple */;
      const std::uint64_t directory_bytes = core::checkedMemoryBytesAdd(
          checkedBytesMultiply(global_descriptors, per_descriptor,
                                           "MHD directory bytes"),
          local_bytes.capacity(), "MHD directory bytes");
      directory_reservation = m_governor->reserve(core::MemoryClass::kCommunication,
                                                  directory_bytes, "mhd_runtime.directory");
      const std::uint64_t row_bytes = core::checkedMemoryBytesAdd(
          checkedBytesMultiply(local_cells, sizeof(std::uint32_t),
                                           "MHD row-map bytes"),
          checkedBytesMultiply(local.size(), sizeof(LocalPatch), "MHD row-map bytes"),
          "MHD row-map bytes");
      row_map_reservation = m_governor->reserve(core::MemoryClass::kPersistentCache, row_bytes,
                                                "mhd_runtime.row_maps");
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD directory and row-map admission");
  if (directory_reservation.pending()) {
    directory_reservation.commit();
  }
  if (row_map_reservation.pending()) {
    row_map_reservation.commit();
  }
  const std::vector<std::uint8_t> gathered =
      m_transport.size() > 1 ? m_mpi.allgatherBytesBounded(local_bytes) : local_bytes;
  std::uint64_t directory_digest = 0U;
  failure = nullptr;
  try {
    if (gathered.size() % (k_descriptor_words * sizeof(std::uint64_t)) != 0U) {
      fail("directory", "gathered leaf directory has a truncated record");
    }
    std::vector<Descriptor> all;
    const std::size_t count = gathered.size() / (k_descriptor_words * sizeof(std::uint64_t));
    all.reserve(count);
    for (std::size_t r = 0; r < count; ++r) {
      std::array<std::uint64_t, k_descriptor_words> words{};
      std::memcpy(words.data(), gathered.data() + r * sizeof(words), sizeof(words));
      Descriptor descriptor{};
      descriptor.patch_id = words[0];
      descriptor.level = static_cast<std::int32_t>(static_cast<std::int64_t>(words[1]));
      descriptor.cells = {static_cast<std::int64_t>(words[2]), static_cast<std::int64_t>(words[3]),
                          static_cast<std::int64_t>(words[4])};
      descriptor.origin = {std::bit_cast<double>(words[5]), std::bit_cast<double>(words[6]),
                           std::bit_cast<double>(words[7])};
      descriptor.extent = {std::bit_cast<double>(words[8]), std::bit_cast<double>(words[9]),
                           std::bit_cast<double>(words[10])};
      descriptor.owner_rank = static_cast<std::int32_t>(static_cast<std::int64_t>(words[11]));
      all.push_back(descriptor);
    }
    if (all.empty()) {
      fail("directory", "no leaf patch exists on any rank");
    }
    // Lattice: base level = coarsest leaf level; spacings must follow ratio 2.
    std::int32_t base_level = all.front().level;
    for (const Descriptor& d : all) {
      base_level = std::min(base_level, d.level);
    }
    std::array<double, 3> base_spacing{};
    bool have_base = false;
    for (const Descriptor& d : all) {
      if (d.level != base_level) {
        continue;
      }
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        const double spacing = d.extent[axis] / static_cast<double>(d.cells[axis]);
        if (!have_base) {
          base_spacing[axis] = spacing;
        } else if (std::abs(spacing - base_spacing[axis]) > 1.0e-9 * base_spacing[axis]) {
          fail("directory", "base-level leaves disagree on the cell spacing");
        }
      }
      have_base = true;
    }
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if (!(domain.extent_comoving[axis] > 0.0) || !std::isfinite(domain.origin_comoving[axis])) {
        fail("directory", "invalid global AMR hierarchy domain");
      }
      m_level_domain.cells[axis] =
          roundToLattice(domain.extent_comoving[axis] / base_spacing[axis], "domain extent");
      m_level_domain.origin_comoving[axis] = domain.origin_comoving[axis];
    }
    m_level_domain.base_level = base_level;
    const mhd::MhdPatchBoundary boundary = mhd::mhdBoundaryFromCondition(domain.boundary);
    m_level_domain.lower = boundary.lower;
    m_level_domain.upper = boundary.upper;
    m_patches.clear();
    m_remote.clear();
    // Pass 04 (M03-01): canonical GLOBAL directory digest. Integer tuples
    // (level, patch_id, lattice origin, cells, owner) sorted by
    // (level, patch_id); the allgather order and any floating bits are
    // irrelevant, so every rank computes the same value.
    std::vector<std::array<std::int64_t, 9>> canonical;
    canonical.reserve(all.size());
    std::int32_t finest_level = base_level;
    for (const Descriptor& d : all) {
      finest_level = std::max(finest_level, d.level);
    }
    m_finest_level = finest_level;
    m_base_spacing = base_spacing;
    for (const Descriptor& d : all) {
      const double factor = std::ldexp(1.0, -(d.level - base_level));
      std::array<double, 3> spacing{};
      std::array<std::int64_t, 3> origin_cell{};
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        spacing[axis] = base_spacing[axis] * factor;
        const double measured = d.extent[axis] / static_cast<double>(d.cells[axis]);
        if (std::abs(measured - spacing[axis]) > 1.0e-9 * spacing[axis]) {
          fail("directory", "leaf spacing is not base spacing / 2^(level - base)");
        }
        origin_cell[axis] = roundToLattice(
            (d.origin[axis] - domain.origin_comoving[axis]) / spacing[axis], "patch origin");
      }
      const std::uint64_t generation = latticeGeneration(d.level, origin_cell, d.cells);
      canonical.push_back({static_cast<std::int64_t>(d.level),
                           static_cast<std::int64_t>(d.patch_id), origin_cell[0], origin_cell[1],
                           origin_cell[2], d.cells[0], d.cells[1], d.cells[2],
                           static_cast<std::int64_t>(d.owner_rank)});
      if (d.owner_rank != my_rank) {
        mhd::MhdRemotePatchDescriptor remote{};
        remote.patch_id = d.patch_id;
        remote.geometry_generation = generation;
        remote.level = d.level;
        remote.origin_cell = origin_cell;
        remote.cells = d.cells;
        remote.owner_rank = d.owner_rank;
        m_remote.push_back(remote);
        continue;
      }
      LocalPatch patch{};
      patch.patch_id = d.patch_id;
      patch.geometry_generation = generation;
      patch.level = d.level;
      patch.origin_cell = origin_cell;
      patch.geometry.nx = static_cast<std::size_t>(d.cells[0]);
      patch.geometry.ny = static_cast<std::size_t>(d.cells[1]);
      patch.geometry.nz = static_cast<std::size_t>(d.cells[2]);
      patch.geometry.dx_comoving = spacing[0];
      patch.geometry.dy_comoving = spacing[1];
      patch.geometry.dz_comoving = spacing[2];
      patch.geometry.origin_x_comoving =
          domain.origin_comoving[0] + static_cast<double>(origin_cell[0]) * spacing[0];
      patch.geometry.origin_y_comoving =
          domain.origin_comoving[1] + static_cast<double>(origin_cell[1]) * spacing[1];
      patch.geometry.origin_z_comoving =
          domain.origin_comoving[2] + static_cast<double>(origin_cell[2]) * spacing[2];
      // Patch-local cell -> dense row from cell centres (no ordering assumption).
      const std::size_t cells = patch.geometry.cellCount();
      patch.rows.assign(cells, std::numeric_limits<std::uint32_t>::max());
      // Locate the PatchSoa row of this local descriptor.
      std::size_t patch_row = static_cast<std::size_t>(-1);
      for (const Descriptor& mine : local) {
        if (mine.patch_id == d.patch_id) {
          patch_row = mine.local_patch_row;
        }
      }
      if (patch_row == static_cast<std::size_t>(-1)) {
        fail("directory", "local leaf missing from the local descriptor list");
      }
      const std::uint32_t first = state.patches.first_cell[patch_row];
      const std::uint32_t count = state.patches.cell_count[patch_row];
      if (count != cells) {
        fail("directory", "patch cell count disagrees with its cell dimensions");
      }
      for (std::uint32_t offset = 0; offset < count; ++offset) {
        const std::uint32_t row = first + offset;
        const std::array<double, 3> center{state.cells.center_x_comoving[row],
                                           state.cells.center_y_comoving[row],
                                           state.cells.center_z_comoving[row]};
        const std::array<double, 3> origin{patch.geometry.origin_x_comoving,
                                           patch.geometry.origin_y_comoving,
                                           patch.geometry.origin_z_comoving};
        std::array<std::int64_t, 3> ijk{};
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          ijk[axis] =
              roundToLattice((center[axis] - origin[axis]) / spacing[axis] - 0.5, "cell centre");
          if (ijk[axis] < 0 || ijk[axis] >= d.cells[axis]) {
            fail("directory", "cell centre lies outside its owning patch");
          }
        }
        const std::size_t index = static_cast<std::size_t>(
            ijk[0] + d.cells[0] * (ijk[1] + d.cells[1] * ijk[2]));
        if (patch.rows[index] != std::numeric_limits<std::uint32_t>::max()) {
          fail("directory", "two gas rows map to one patch cell");
        }
        patch.rows[index] = row;
      }
      m_patches.push_back(std::move(patch));
    }
    std::sort(canonical.begin(), canonical.end(),
              [](const auto& lhs, const auto& rhs) {
                return std::tie(lhs[0], lhs[1]) < std::tie(rhs[0], rhs[1]);
              });
    for (std::size_t r = 1; r < canonical.size(); ++r) {
      if (canonical[r][1] == canonical[r - 1][1]) {
        fail("directory", "duplicate patch_id across ranks in the global leaf directory");
      }
    }
    std::uint64_t digest = k_fnv_offset;
    mix(digest, canonical.size());
    mix(digest, static_cast<std::uint64_t>(static_cast<std::int64_t>(base_level)));
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      mix(digest, static_cast<std::uint64_t>(m_level_domain.cells[axis]));
    }
    for (const auto& tuple : canonical) {
      for (const std::int64_t word : tuple) {
        mix(digest, static_cast<std::uint64_t>(word));
      }
    }
    directory_digest = digest;
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD leaf directory and lattice");
  // The gathered bytes and decode tables are released on return; only the
  // retained row maps stay charged (old maps were already cleared above).
  m_row_map_reservation = std::move(row_map_reservation);
  directory_reservation.release();
  // Collectively committed generation: buildDirectory is entered by every
  // rank the same number of times (rebuild decisions are reduced), so the
  // counter is rank-invariant. The wire epoch distinguishes successive
  // hierarchies even when their descriptors coincide.
  ++m_hierarchy_generation;
  agreeHierarchyValue(directory_digest, "global leaf directory digest");
  m_directory_digest = directory_digest;
  std::uint64_t epoch = directory_digest;
  mix(epoch, m_hierarchy_generation);
  m_hierarchy_epoch = epoch | 1U;
  agreeHierarchyValue(m_hierarchy_epoch, "hierarchy wire epoch");
}

void MhdRuntimeBridge::agreeHierarchyValue(std::uint64_t value, std::string_view what) {
  if (m_transport.size() <= 1) {
    return;
  }
  const std::uint64_t high = m_mpi.allreduceMaxUint64(value);
  const std::uint64_t high_complement = m_mpi.allreduceMaxUint64(~value);
  const std::uint64_t local_disagree = (high != value || high_complement != ~value) ? 1U : 0U;
  // Every rank learns the same verdict before anyone throws (no partial
  // mutation, no rank left waiting in a later collective).
  if (m_mpi.allreduceMaxUint64(local_disagree) != 0U) {
    fail("epoch", "ranks disagree on the " + std::string(what) +
                      "; the hierarchy is not globally consistent (stale or corrupt directory)");
  }
}

void MhdRuntimeBridge::seedFreshField(core::SimulationState& state, const MhdDomainSpec& domain,
                                      double scale_factor) {
  const core::MhdConfig::Io& io = m_config.mhd.io;
  core::MagneticFaceSoa storage{};
  core::MemoryReservation layout_reservation{};
  core::MemoryReservation seed_scratch_reservation{};
  core::MemoryReservation seed_table_reservation{};  // pass 05: stochastic modes
  std::uint64_t process_baseline_before = 0U;
  std::uint64_t old_owned = 0U;
  std::exception_ptr failure;
  try {
    if (io.initial_field_seed == core::MhdInitialFieldSeedConfigMode::kNone) {
      fail("initial conditions",
           "fresh start without a magnetic state: set mhd_io.initial_field_seed (uniform, "
           "field_loop, circular_alfven, stochastic) or restart from a cosmosim_restart_v26 "
           "checkpoint; cell-centred fields are never projected into face flux");
    }
    // Pass 04 (M03-04): checked upper bound of the authoritative layout (three
    // flux lanes + records + alignment slack) and of the per-patch seed edge
    // scratch, admitted BEFORE any allocation. The layout is canonical
    // persistent state; the edge scratch is a scratch arena held only while
    // seeding.
    std::uint64_t face_values = 0U;
    std::uint64_t max_edge_values = 0U;
    for (const LocalPatch& patch : m_patches) {
      const mhd::MhdPatchGeometry& g = patch.geometry;
      face_values = core::checkedMemoryBytesAdd(
          face_values, g.faceCountX() + g.faceCountY() + g.faceCountZ(), "MHD seed layout");
      const std::uint64_t edges = static_cast<std::uint64_t>(g.nx) * (g.ny + 1U) * (g.nz + 1U) +
          static_cast<std::uint64_t>(g.nx + 1U) * g.ny * (g.nz + 1U) +
          static_cast<std::uint64_t>(g.nx + 1U) * (g.ny + 1U) * g.nz;
      max_edge_values = std::max(max_edge_values, edges);
    }
    constexpr std::uint64_t k_lane_alignment_slack = 3U * 256U;
    const std::uint64_t layout_bytes = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesAdd(
            checkedBytesMultiply(face_values, sizeof(double), "MHD seed layout"),
            checkedBytesMultiply(m_patches.size(), sizeof(core::MagneticFacePatchRecord),
                                 "MHD seed layout"),
            "MHD seed layout"),
        k_lane_alignment_slack + 128U, "MHD seed layout");
    const std::uint64_t scratch_bytes = core::checkedMemoryBytesAdd(
        checkedBytesMultiply(max_edge_values, sizeof(double), "MHD seed scratch"),
        k_lane_alignment_slack, "MHD seed scratch");
    if (m_governor != nullptr) {
      process_baseline_before = m_governor->snapshot().baseline_owned_bytes;
      old_owned = core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
      if (process_baseline_before < old_owned) {
        // The process baseline has not been measured yet (very first
        // allocation of the run): the replacement is then charged relative to
        // the state it replaces only.
        process_baseline_before = old_owned;
      }
      layout_reservation = m_governor->reserve(core::MemoryClass::kCanonicalPersistent,
                                               layout_bytes, "mhd_runtime.seed_layout");
      seed_scratch_reservation = m_governor->reserve(core::MemoryClass::kScratchArena,
                                                     scratch_bytes, "mhd_runtime.seed_scratch");
      layout_reservation.commit();
      seed_scratch_reservation.commit();
    }
    std::vector<mhd::MhdAdapterPatchBinding> bindings;
    bindings.reserve(m_patches.size());
    for (const LocalPatch& patch : m_patches) {
      bindings.push_back({patch.patch_id, patch.geometry_generation, patch.level, patch.geometry});
    }
    storage = mhd::buildMagneticFaceLayout(
        bindings, m_provider ? m_provider->tableSha256().value_or(std::string()) : std::string());
    const std::array<double, 3> uniform{io.initial_field_uniform_b_x_comoving,
                                        io.initial_field_uniform_b_y_comoving,
                                        io.initial_field_uniform_b_z_comoving};
    mhd::MhdEdgePotential potential{};
    switch (io.initial_field_seed) {
      case core::MhdInitialFieldSeedConfigMode::kNone:
      case core::MhdInitialFieldSeedConfigMode::kUniform:
        break;
      case core::MhdInitialFieldSeedConfigMode::kFieldLoop:
        potential = mhd::fieldLoopPotential(
            io.initial_field_amplitude_comoving, io.initial_field_length_comoving,
            {io.initial_field_center_x_comoving, io.initial_field_center_y_comoving,
             io.initial_field_center_z_comoving});
        break;
      case core::MhdInitialFieldSeedConfigMode::kCircularAlfven:
        potential = mhd::circularAlfvenPotential(io.initial_field_amplitude_comoving,
                                                 io.initial_field_length_comoving);
        break;
      case core::MhdInitialFieldSeedConfigMode::kStochastic: {
        // Pass 05 (M05-05): seed-specific admission and a bounded work
        // forecast BEFORE the immutable mode table is built. Work is the
        // number of (mode, local edge) closed-form evaluations; the cap is a
        // per-rank engineering bound (about a minute of single-core work),
        // refused collectively rather than silently running for hours.
        constexpr std::uint64_t k_seed_work_cap = 1ULL << 38U;
        std::uint64_t local_edges = 0U;
        for (const LocalPatch& patch : m_patches) {
          local_edges = core::checkedMemoryBytesAdd(local_edges,
                                                    mhd::mhdEdgeCount(patch.geometry),
                                                    "MHD stochastic seed edge count");
        }
        const std::uint64_t work = mhd::stochasticSeedWork(io.initial_field_k_max, local_edges);
        if (work > k_seed_work_cap) {
          std::ostringstream stream;
          stream << "stochastic seed forecast " << work << " mode-edge evaluations on this rank "
                 << "exceeds the bounded seeding cap " << k_seed_work_cap
                 << "; reduce mhd_io.initial_field_k_max or distribute the hierarchy";
          fail("initial conditions", stream.str());
        }
        if (m_governor != nullptr) {
          seed_table_reservation = m_governor->reserve(
              core::MemoryClass::kScratchArena,
              mhd::stochasticSeedTableBytes(io.initial_field_k_max), "mhd_runtime.seed_modes");
          seed_table_reservation.commit();
        }
        potential = mhd::stochasticSeedPotential(
            domain.extent_comoving, io.initial_field_k_max, io.initial_field_amplitude_comoving,
            io.initial_field_spectral_index, io.initial_field_random_seed);
        break;
      }
      case core::MhdInitialFieldSeedConfigMode::kMagnetizedShock:
        potential = mhd::magnetizedShockPotential(io.initial_field_amplitude_comoving,
                                                  io.initial_field_center_x_comoving);
        break;
      case core::MhdInitialFieldSeedConfigMode::kImportedFaceFlux:
        break;  // certified face fluxes below; no potential, no uniform part
    }
    // Pass 04 (M03-10): one common geometric edge authority on the composite
    // hierarchy. Every edge line integral is evaluated as the pairwise
    // (binary-tree) sum of the integrals over its unit sub-edges of the
    // FINEST lattice present anywhere in the global hierarchy, with sub-edge
    // start points computed from integer finest-lattice coordinates. A coarse
    // edge therefore equals the floating-point sum of its two fine halves with
    // the identical association, so the coarse interface face flux C(A)
    // equals the sum of its four fine faces to roundoff and the strict entry
    // consistency check holds for non-polynomial potentials as well.
    // Pass 05 (M05-05): every production seed now has a CLOSED-FORM edge
    // integral (uniform: none; field_loop / circular_alfven /
    // magnetized_shock: the potential component is constant along its
    // edge, so I = A L is bitwise additive over power-of-two halves;
    // stochastic: exact sinc form, additive to roundoff), so the pass-04
    // finest-lattice enumeration (2^depth inner evaluations per coarse edge,
    // also far from any interface) is no longer applied. Same-level shared
    // edges are bitwise identical (same function of identical integer-lattice
    // arguments), and coarse/fine coincident edges agree to O(eps |A| L),
    // inside the strict 1e-12 entry tolerance of validateCanonicalConsistency.
    // compositeEdgePotential remains available for a future potential without
    // a closed form, with its 2^depth cost forecast.
    double divergence = 0.0;
    if (io.initial_field_seed == core::MhdInitialFieldSeedConfigMode::kImportedFaceFlux) {
      // Pass 06 (M03-10): certified oriented face-flux import. Bounded: the
      // O(P) table plus only this rank's leaves are read (8 MiB hyperslabs),
      // admitted before reading. Certified: contract, units, provider SHA,
      // a_initial, per-patch divergence (reader), and here full geometry and
      // topology against the live leaves; shared faces are then checked by
      // the stepper's strict entry consistency at bind. Nothing is projected
      // from cell-centred data.
      const io::MhdFaceFluxIcProbe probe = io::probeMhdFaceFluxInitialConditions(io.initial_field_path);
      if (m_governor != nullptr) {
        std::uint64_t local_faces = 0U;
        for (const LocalPatch& patch : m_patches) {
          local_faces += patch.geometry.faceCountTotal();
        }
        seed_table_reservation = m_governor->reserve(
            core::MemoryClass::kScratchArena,
            core::checkedMemoryBytesAdd(
                checkedBytesMultiply(probe.patch_count, 14U * sizeof(std::uint64_t),
                                     "MHD IC table bytes"),
                checkedBytesMultiply(local_faces, sizeof(double), "MHD IC face bytes"),
                "MHD IC bytes"),
            "mhd_runtime.ic_import");
        seed_table_reservation.commit();
      }
      io::MhdRestartExpectation expected{};
      expected.reference_contract = std::string(io::k_mhd_restart_reference_contract);
      expected.coefficient_table_sha256 = storage.coefficient_table_sha256;
      expected.scale_factor = scale_factor > 0.0 ? scale_factor : 1.0;
      expected.divergence_tolerance = m_policy.divergence_tolerance;
      std::vector<std::uint64_t> wanted;
      wanted.reserve(m_patches.size());
      for (const LocalPatch& patch : m_patches) {
        wanted.push_back(patch.patch_id);
      }
      const core::MagneticFaceSoa imported =
          io::readMhdFaceFluxInitialConditions(io.initial_field_path, expected, wanted);
      for (std::size_t index = 0; index < m_patches.size(); ++index) {
        const LocalPatch& patch = m_patches[index];
        const core::MagneticFacePatchRecord& r = imported.patches[index];
        const mhd::MhdPatchGeometry& g = patch.geometry;
        bool matches = r.level == patch.level && r.nx == g.nx && r.ny == g.ny && r.nz == g.nz;
        const std::array<double, 3> width{g.dx_comoving, g.dy_comoving, g.dz_comoving};
        const std::array<double, 3> origin{g.origin_x_comoving, g.origin_y_comoving,
                                           g.origin_z_comoving};
        const std::array<double, 3> r_width{r.cell_width_x_comoving, r.cell_width_y_comoving,
                                            r.cell_width_z_comoving};
        const std::array<double, 3> r_origin{r.origin_x_comoving, r.origin_y_comoving,
                                             r.origin_z_comoving};
        for (std::size_t axis = 0; axis < 3U && matches; ++axis) {
          matches = std::abs(r_width[axis] - width[axis]) <= 1.0e-12 * width[axis] &&
              std::abs(r_origin[axis] - origin[axis]) <=
                  1.0e-9 * std::max(width[axis], std::abs(origin[axis]));
        }
        if (!matches) {
          fail("initial conditions", "imported face-flux patch " + std::to_string(patch.patch_id) +
                                         " disagrees with the leaf geometry (level, dims, widths "
                                         "or origins)");
        }
        mhd::MhdFaceFluxMutableView view =
            mhd::makeMutableMagneticFaceView(storage, bindings[index], index);
        const auto copy = [&](const core::AlignedVector<double>& lane, std::uint64_t offset,
                              std::span<double> to) {
          std::copy(lane.begin() + static_cast<std::ptrdiff_t>(offset),
                    lane.begin() + static_cast<std::ptrdiff_t>(offset + to.size()), to.begin());
        };
        copy(imported.face_flux_x_comoving, r.flux_x_offset, view.phi_x);
        copy(imported.face_flux_y_comoving, r.flux_y_offset, view.phi_y);
        copy(imported.face_flux_z_comoving, r.flux_z_offset, view.phi_z);
        const double normalizer =
            mhd::magneticDivergenceNormalizer(g, view.phi_x, view.phi_y, view.phi_z);
        divergence = std::max(divergence, mhd::maxNormalizedFaceDivergence(
                                              g, view.phi_x, view.phi_y, view.phi_z, normalizer));
      }
    } else {
      for (std::size_t index = 0; index < m_patches.size(); ++index) {
        const LocalPatch& patch = m_patches[index];
        const mhd::MhdAdapterPatchBinding& binding = bindings[index];
        mhd::MhdFaceFluxMutableView view = mhd::makeMutableMagneticFaceView(storage, binding, index);
        divergence = std::max(divergence, mhd::seedFaceFlux(patch.geometry, uniform, potential,
                                                            view.phi_x, view.phi_y, view.phi_z));
      }
    }
    if (!(divergence <= m_policy.divergence_tolerance)) {
      std::ostringstream stream;
      stream << "seeded magnetic field violates the strict-CT divergence bound (" << divergence
             << ")";
      fail("initial conditions", stream.str());
    }
    storage.divergence_max_normalized = divergence;
    (void)scale_factor;  // Seeds are B_c (comoving); B_phys = B_c / a_initial^2.
    if (m_governor != nullptr) {
      const std::uint64_t owned = static_cast<std::uint64_t>(
          (storage.face_flux_x_comoving.capacity() + storage.face_flux_y_comoving.capacity() +
           storage.face_flux_z_comoving.capacity()) * sizeof(double) +
          storage.patches.capacity() * sizeof(core::MagneticFacePatchRecord));
      if (owned > layout_reservation.bytes()) {
        fail("admission", "seeded magnetic layout capacity exceeds its pre-admitted bound");
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  seed_scratch_reservation.release();
  // The mode table is owned by `potential` (destroyed at scope exit); its
  // lease is released after it below the collective decision.
  // Collective success precedes mutation of the authoritative state: a seed
  // failure on any rank leaves every rank's (empty) magnetic state intact.
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD fresh-start magnetic seed");
  const std::uint64_t new_owned = static_cast<std::uint64_t>(
      (storage.face_flux_x_comoving.capacity() + storage.face_flux_y_comoving.capacity() +
       storage.face_flux_z_comoving.capacity()) * sizeof(double) +
      storage.patches.capacity() * sizeof(core::MagneticFacePatchRecord));
  const std::uint64_t replaced = static_cast<std::uint64_t>(
      (state.magnetic_faces.face_flux_x_comoving.capacity() +
       state.magnetic_faces.face_flux_y_comoving.capacity() +
       state.magnetic_faces.face_flux_z_comoving.capacity()) * sizeof(double) +
      state.magnetic_faces.patches.capacity() * sizeof(core::MagneticFacePatchRecord));
  state.magnetic_faces = std::move(storage);  // nothrow move of the vectors
  if (layout_reservation.valid() && layout_reservation.committed()) {
    // Hand the admitted bytes to the process baseline without a transient
    // double count (the old, empty state is retired in the same step).
    const std::uint64_t base = process_baseline_before >= replaced
        ? process_baseline_before - replaced
        : 0U;
    layout_reservation.reconcileBaselineOwnedAndRelease(base + new_owned);
  }
  (void)old_owned;
}

void MhdRuntimeBridge::bindFaces(core::SimulationState& state) {
  mhd::validateMagneticFaceSoa(state.magnetic_faces);
  // Provider identity is part of restart admission (REF 8.1/13.2).
  const std::string expected_sha =
      m_provider ? m_provider->tableSha256().value_or(std::string()) : std::string();
  if (state.magnetic_faces.coefficient_table_sha256 != expected_sha) {
    fail("bind", "magnetic state carries coefficient table SHA-256 '" +
                     state.magnetic_faces.coefficient_table_sha256 +
                     "' but the configured provider is '" + expected_sha + "'");
  }
  if (state.magnetic_faces.patches.size() != m_patches.size()) {
    fail("bind", "magnetic face records do not correspond one-to-one with the local leaves "
                 "(regrid or migration without magnetic transfer)");
  }
  for (LocalPatch& patch : m_patches) {
    const std::size_t record = mhd::findMagneticFacePatch(state.magnetic_faces, patch.patch_id,
                                                          patch.geometry_generation);
    if (record == state.magnetic_faces.patches.size()) {
      fail("bind", "no magnetic face record for leaf patch " + std::to_string(patch.patch_id) +
                       " at its current geometry generation (stale magnetic topology)");
    }
    const core::MagneticFacePatchRecord& r = state.magnetic_faces.patches[record];
    // Pass 04 (M03-13): full three-axis geometry (dimensions, widths and
    // origins) - the geometry generation alone is a lattice digest and does
    // not cover the comoving widths/origins recorded in the restart record.
    const std::array<double, 3> record_width{r.cell_width_x_comoving, r.cell_width_y_comoving,
                                             r.cell_width_z_comoving};
    const std::array<double, 3> record_origin{r.origin_x_comoving, r.origin_y_comoving,
                                              r.origin_z_comoving};
    const std::array<double, 3> width{patch.geometry.dx_comoving, patch.geometry.dy_comoving,
                                      patch.geometry.dz_comoving};
    const std::array<double, 3> origin{patch.geometry.origin_x_comoving,
                                       patch.geometry.origin_y_comoving,
                                       patch.geometry.origin_z_comoving};
    bool geometry_matches = r.level == patch.level && r.nx == patch.geometry.nx &&
        r.ny == patch.geometry.ny && r.nz == patch.geometry.nz;
    for (std::size_t axis = 0; axis < 3U && geometry_matches; ++axis) {
      geometry_matches = std::isfinite(record_width[axis]) && std::isfinite(record_origin[axis]) &&
          std::abs(record_width[axis] - width[axis]) <= 1.0e-12 * width[axis] &&
          std::abs(record_origin[axis] - origin[axis]) <=
              1.0e-9 * std::max(width[axis], std::abs(origin[axis]));
    }
    if (!geometry_matches) {
      fail("bind", "magnetic face record geometry (level, dims, x/y/z widths or origins) "
                   "disagrees with leaf patch " + std::to_string(patch.patch_id));
    }
    patch.face_record = record;
  }
}

void MhdRuntimeBridge::ensureMagneticState(core::SimulationState& state,
                                           const core::IntegratorState& integrator,
                                           const MhdDomainSpec& domain, bool allow_seed) {
  const bool has_leaves = [&]() {
    for (std::size_t p = 0; p < state.patches.size(); ++p) {
      if (state.patches.cell_count[p] != 0U) {
        return true;
      }
    }
    return false;
  }();
  const std::uint64_t local_empty = has_leaves && state.magnetic_faces.empty() ? 1U : 0U;
  const std::uint64_t local_present = !state.magnetic_faces.empty() ? 1U : 0U;
  const std::uint64_t ranks_empty =
      m_transport.size() > 1 ? m_mpi.allreduceSumUint64(local_empty) : local_empty;
  const std::uint64_t ranks_present =
      m_transport.size() > 1 ? m_mpi.allreduceSumUint64(local_present) : local_present;
  if (ranks_empty != 0U && ranks_present != 0U) {
    fail("admission", "some ranks hold a magnetic state and others do not");
  }
  if (ranks_empty != 0U) {
    if (!allow_seed) {
      fail("admission",
           "the magnetic state was not initialized at the legal pre-step boundary "
           "(HydroAmrRuntime::initializeMagneticState); a timestep candidate or kHydroUpdate "
           "never seeds the authoritative field");
    }
    if (integrator.step_index != 0U) {
      fail("admission",
           "magnetized run past step 0 without an authoritative magnetic state (restart from a "
           "non-magnetic checkpoint?); fields are never reseeded after the fresh start");
    }
    buildDirectory(state, domain);
    seedFreshField(state, domain, integrator.current_scale_factor);
    m_stepper.reset();
  }
  bind(state, domain);
}

void MhdRuntimeBridge::bind(core::SimulationState& state, const MhdDomainSpec& domain) {
  const std::uint64_t fingerprint = topologyFingerprint(state);
  const bool same = m_stepper != nullptr && fingerprint == m_fingerprint &&
      m_bound_face_data == state.magnetic_faces.face_flux_x_comoving.data() &&
      m_bound_identity_generation == state.gas_cell_identity.generation();
  const std::uint64_t rebuild_local = same ? 0U : 1U;
  const std::uint64_t rebuild =
      m_transport.size() > 1 ? m_mpi.allreduceMaxUint64(rebuild_local) : rebuild_local;
  if (rebuild == 0U) {
    return;
  }
  m_stepper.reset();
  m_staging_reservation.release();
  buildDirectory(state, domain);
  std::exception_ptr failure;
  try {
    bindFaces(state);
    // Gas staging (kPhaseResident): six comoving conserved lanes per local
    // cell, admitted BEFORE allocation.
    std::uint64_t staging = 0U;
    for (const LocalPatch& patch : m_patches) {
      staging += 6U * mhd::mhdAlignedLaneBytes(patch.geometry.cellCount());
    }
    if (m_governor != nullptr && staging != 0U) {
      m_staging_reservation =
          m_governor->reserve(core::MemoryClass::kPhaseResident, staging, "mhd_runtime.gas_staging");
    }
    for (LocalPatch& patch : m_patches) {
      patch.gas.resize(patch.geometry.cellCount());
    }
    if (m_staging_reservation.pending()) {
      m_staging_reservation.commit();
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD face binding and gas staging admission");
  failure = nullptr;
  try {
    std::vector<mhd::MhdLevelPatchBinding> bindings;
    bindings.reserve(m_patches.size());
    for (std::size_t index = 0; index < m_patches.size(); ++index) {
      LocalPatch& patch = m_patches[index];
      mhd::MhdAdapterPatchBinding adapter{patch.patch_id, patch.geometry_generation, patch.level,
                                          patch.geometry};
      mhd::MhdLevelPatchBinding binding{};
      binding.patch_id = patch.patch_id;
      binding.geometry_generation = patch.geometry_generation;
      binding.level = patch.level;
      binding.origin_cell = patch.origin_cell;
      binding.geometry = patch.geometry;
      binding.gas = &patch.gas;
      binding.faces = mhd::makeMutableMagneticFaceView(state.magnetic_faces, adapter,
                                                       patch.face_record);
      // Stable address: m_patches is never resized while the stepper lives.
      binding.faces.geometry = &patch.geometry;
      binding.owner_rank = m_transport.rank();
      bindings.push_back(binding);
    }
    mhd::MhdLevelStepperConfig stepper_config{};
    stepper_config.batch_patches =
        static_cast<std::uint32_t>(m_config.mhd.performance.active_batch_target_patches);
    stepper_config.retry_mode = mhd::MhdRetryMode::kExternal;
    stepper_config.transport = &m_transport;
    stepper_config.require_memory_admission = m_governor != nullptr;
    // Pass 04 (M03-01): globally agreed epoch, never the local fingerprint.
    stepper_config.hierarchy_epoch = m_hierarchy_epoch;
    stepper_config.topology_governor = m_governor;
    stepper_config.comm_budget_bytes = m_config.mhd.performance.mhd_comm_budget_mib_per_rank * k_mib;
    m_stepper = std::make_unique<mhd::MhdLevelStepper>(m_policy, m_level_domain, std::move(bindings),
                                                       m_remote, stepper_config);
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD hierarchy topology");
  // The stepper's own digest of its global directory must agree on every rank
  // (it includes the owner ranks the bridge assigned).
  agreeHierarchyValue(m_stepper->directoryDigest(), "stepper directory digest");
  failure = nullptr;
  try {
    if (m_governor != nullptr) {
      mhd::MhdResourceLimits limits{};
      limits.scratch_bytes_per_active_cell =
          m_config.mhd.performance.mhd_scratch_max_bytes_per_active_cell;
      limits.comm_budget_bytes_per_rank =
          m_config.mhd.performance.mhd_comm_budget_mib_per_rank * k_mib;
      limits.comm_max_bytes_per_rank = m_config.mhd.performance.mhd_comm_max_mib_per_rank * k_mib;
      limits.io_chunk_bytes_per_rank = m_config.mhd.performance.mhd_io_chunk_mib_per_rank * k_mib;
      limits.active_batch_target_patches =
          static_cast<std::uint32_t>(m_config.mhd.performance.active_batch_target_patches);
      m_stepper->admitMemory(*m_governor, advanceOptions(), limits);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD memory admission");
  if (m_composition_transport) {
    resolveCompositionNeighbours(state);
  } else {
    m_face_neighbours.clear();
    m_remote_cells.clear();
    m_composition_reservation.release();
  }
  m_fingerprint = fingerprint;
  m_bound_face_data = state.magnetic_faces.face_flux_x_comoving.data();
  m_bound_identity_generation = state.gas_cell_identity.generation();
}

void MhdRuntimeBridge::loadGas(const core::SimulationState& state, double scale_factor) {
  std::exception_ptr failure;
  try {
    for (LocalPatch& patch : m_patches) {
      mhd::MhdAdapterPatchBinding adapter{patch.patch_id, patch.geometry_generation, patch.level,
                                          patch.geometry};
      const mhd::MhdFaceFluxView view =
          mhd::makeMagneticFaceView(state.magnetic_faces, adapter, patch.face_record);
      mhd::loadMhdGasFromState(state, patch.geometry, patch.rows, view, scale_factor, patch.gas);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD gas staging load");
}

double MhdRuntimeBridge::stableTimeStep(core::SimulationState& state,
                                        const core::IntegratorState& integrator,
                                        const MhdDomainSpec& domain, bool cosmological) {
  ensureMagneticState(state, integrator, domain);
  const double a = integrator.current_scale_factor > 0.0 ? integrator.current_scale_factor : 1.0;
  loadGas(state, a);
  mhd::MhdStageContext interval{};
  interval.time_code = integrator.current_time_code;
  interval.scale_factor = a;
  interval.scale_factor_end = a;
  interval.comoving_coordinates = cosmological;
  try {
    return m_stepper->estimateStableTimeStep(interval, advanceOptions());
  } catch (const mhd::MhdError& error) {
    throw core::StageTransactionRejected(rejectionKindFor(error.code()),
                                         std::string("MHD timestep candidate: ") + error.what());
  }
}

void MhdRuntimeBridge::advance(core::StepContext& context, const MhdDomainSpec& domain,
                               double temperature_k_per_internal_energy_code) {
  core::SimulationState& state = context.state;
  ensureMagneticState(state, context.integrator_state, domain);
  const core::CosmologicalStepFactors& step = context.timeline_step;
  mhd::MhdStageContext interval{};
  interval.dt_code = context.integrator_state.dt_time_code;
  interval.time_code = context.integrator_state.current_time_code;
  interval.comoving_coordinates = step.cosmological;
  if (step.cosmological) {
    interval.scale_factor = step.scale_factor_begin;
    interval.scale_factor_end = step.scale_factor_end;
    interval.hubble_rate_code = step.hubble_begin_code;
    interval.hubble_rate_end_code = step.hubble_end_code;
    // REF 4.3/8.5 expansion ownership (pass-02 R-EXP): the MHD ideal stage is
    // the single owner of -H m_c and -H(2K_c + 3p_c + M_c); the gas KDK kick
    // of magnetized runs applies no drag or adiabatic scaling.
    interval.apply_expansion_source = true;
  } else {
    interval.scale_factor = 1.0;
    interval.scale_factor_end = 1.0;
    interval.hubble_rate_code = 0.0;
    interval.hubble_rate_end_code = 0.0;
    interval.apply_expansion_source = false;
  }
  loadGas(state, interval.scale_factor);
  ++m_telemetry.attempted_intervals;
  try {
    m_last = m_stepper->advance(interval, advanceOptions());
  } catch (const mhd::MhdError& error) {
    ++m_telemetry.rejected_intervals;
    throw core::StageTransactionRejected(rejectionKindFor(error.code()),
                                         std::string("MHD interval: ") + error.what());
  }
  m_telemetry.ideal_stage_evaluations_attempted += m_last.ideal_stage_evaluations_attempted;
  m_telemetry.mpi_bytes_sent += m_last.mpi_bytes_sent;
  m_telemetry.mpi_bytes_received += m_last.mpi_bytes_received;
  m_telemetry.exchange_rounds += m_last.exchange_rounds;
  m_telemetry.exchange_phases += m_last.exchange_phases;
  m_telemetry.communication_peak_bytes =
      std::max(m_telemetry.communication_peak_bytes, m_last.communication_peak_bytes);
  if (!m_last.accepted) {
    ++m_telemetry.rejected_intervals;
    std::ostringstream stream;
    stream << "MHD interval rejected (retryable, nothing committed): " << m_last.last_rejection
           << "; suggested dt " << m_last.dt_suggested_code;
    throw core::StageTransactionRejected(core::StageRejectionKind::kNumericalRetry, stream.str());
  }
  // Pass 04 (M03-12): accepted physical-boundary budget of this interval.
  // Lane 0 is mass, lane 4 the ideal TOTAL (gas + magnetic) energy flux of
  // the HLLD/HLLE face solver. Gas: the record integral I = sum_stage w F / a updates a cell by
  // -/+ I / dx, so the comoving amount leaving through a face is +/- I * A
  // (upper side positive outward, lower side negative). Non-ideal Poynting
  // energy uses the same convention with the energy-record integral.
  // Rank-local sums are reduced collectively (zero-patch ranks contribute 0).
  {
    std::array<double, 3> boundary{0.0, 0.0, 0.0};  // mass, gas energy, Poynting energy out
    const mhd::MhdLevelAdvanceOptions options = advanceOptions();
    // Pass 05 (M05-03): the local accumulation is agreed before the reduction.
    std::exception_ptr budget_failure;
    try {
    if (options.produce_boundary_flux_integrals) {
      for (std::size_t index = 0; index < m_patches.size(); ++index) {
        const mhd::MhdPatchBoundary& sides = m_stepper->patchBoundary(index);
        const mhd::MhdBoundaryFaceFluxes& gas = m_stepper->boundaryGasFluxIntegral(index);
        const mhd::MhdBoundaryFaceEnergyFluxes& energy =
            m_stepper->boundaryEnergyFluxIntegral(index);
        const mhd::MhdPatchGeometry& g = m_patches[index].geometry;
        const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
        const std::array<double, 3> area{g.faceAreaX(), g.faceAreaY(), g.faceAreaZ()};
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          const std::size_t t1 = (axis + 1U) % 3U;
          const std::size_t t2 = (axis + 2U) % 3U;
          for (std::size_t side = 0; side < 2U; ++side) {
            const mhd::MhdBoundaryKind kind = side == 0U ? sides.lower[axis] : sides.upper[axis];
            if (kind != mhd::MhdBoundaryKind::kOpen &&
                kind != mhd::MhdBoundaryKind::kReflectingConductingWall) {
              continue;
            }
            const double outward = side == 0U ? -1.0 : 1.0;
            for (std::size_t b = 0; b < n[t2]; ++b) {
              for (std::size_t a = 0; a < n[t1]; ++a) {
                const double* record = gas.at(axis, side, a, b);
                boundary[0] += outward * record[0] * area[axis];
                boundary[1] += outward * record[4] * area[axis];
                if (m_rate != nullptr) {
                  boundary[2] += outward * energy.at(axis, side, a, b) * area[axis];
                }
              }
            }
          }
        }
      }
    }
    } catch (...) {
      budget_failure = std::current_exception();
    }
    m_mpi.rethrowCollectivePreparationFailure(budget_failure, "MHD boundary budget accumulation");
    if (m_transport.size() > 1) {
      m_transport.allreduceSumDoubles(std::span<double>(boundary.data(), boundary.size()));
    }
    m_telemetry.boundary_mass_out_comoving += boundary[0];
    m_telemetry.boundary_gas_energy_out_comoving += boundary[1];
    m_telemetry.boundary_poynting_energy_out_comoving += boundary[2];
    m_telemetry.last_boundary_mass_out_comoving = boundary[0];
    m_telemetry.last_boundary_energy_out_comoving = boundary[1] + boundary[2];
  }
  std::exception_ptr failure;
  try {
    hydro::GasThermodynamicRefreshPolicy policy{};
    policy.adiabatic_index = m_policy.gamma_adiabatic;
    policy.density_floor_code = 0.0;
    policy.pressure_floor_code = 0.0;
    policy.scale_factor = interval.scale_factor_end;
    policy.redshift = 1.0 / interval.scale_factor_end - 1.0;
    policy.closure = nullptr;
    policy.temperature_k_per_internal_energy_code = temperature_k_per_internal_energy_code;
    for (LocalPatch& patch : m_patches) {
      mhd::MhdAdapterPatchBinding adapter{patch.patch_id, patch.geometry_generation, patch.level,
                                          patch.geometry};
      const mhd::MhdFaceFluxView view =
          mhd::makeMagneticFaceView(state.magnetic_faces, adapter, patch.face_record);
      mhd::storeMhdGasToState(state, patch.geometry, patch.rows, patch.gas, view,
                              interval.scale_factor_end, m_policy.gamma_adiabatic);
      for (const std::uint32_t row : patch.rows) {
        (void)hydro::refreshGasThermodynamicCell(state, row, policy);
      }
    }
    state.magnetic_faces.divergence_max_normalized = m_last.divergence_max_normalized;
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD accepted-state store");
  ++m_telemetry.accepted_intervals;
  m_telemetry.ideal_stage_evaluations_accepted += m_last.ideal_stage_evaluations_accepted;
  m_telemetry.hlld_fallback_faces += m_last.ideal.hlle_fallback_faces;
  m_telemetry.first_order_faces += m_last.ideal.first_order_faces;
  m_telemetry.hall_subcycles += m_last.transport.hall_subcycle_count;
  m_telemetry.rkl_stages += m_last.transport.rkl_stage_count;
  m_telemetry.rkl_cycles += m_last.transport.rkl_cycle_count;
  m_telemetry.ghost_prolongation_slope_fallbacks += m_last.ghost_prolongation_slope_fallbacks;
  m_telemetry.scratch_capacity_bytes = m_last.scratch_capacity_bytes;
  m_telemetry.staging_capacity_bytes = ownedCapacityBytes() - m_last.scratch_capacity_bytes;
  m_telemetry.divergence_max_normalized = m_last.divergence_max_normalized;
  m_telemetry.last_dt_accepted_code = m_last.dt_accepted_code;
  m_telemetry.last_magnetic_energy = m_last.budget_end.energy_magnetic;
  m_telemetry.last_total_energy = m_last.budget_end.energy_total;
}


// ---------------------------------------------------------------------------
// Pass 05 (M03-02/M04-02): composition transport with the accepted MHD flux
// ---------------------------------------------------------------------------

namespace {

void appendWord(std::vector<std::uint8_t>& bytes, std::uint64_t word) {
  const std::size_t offset = bytes.size();
  bytes.resize(offset + sizeof(word));
  std::memcpy(bytes.data() + offset, &word, sizeof(word));
}

[[nodiscard]] std::uint64_t readWord(const std::vector<std::uint8_t>& bytes, std::size_t index) {
  std::uint64_t word = 0U;
  std::memcpy(&word, bytes.data() + index * sizeof(word), sizeof(word));
  return word;
}

}  // namespace

void MhdRuntimeBridge::resolveCompositionNeighbours(const core::SimulationState& state) {
  m_face_neighbours.clear();
  m_remote_cells.clear();
  m_composition_reservation.release();
  const int world = m_transport.size();
  const int me = m_transport.rank();
  std::vector<std::vector<std::uint8_t>> requests(static_cast<std::size_t>(world));
  std::exception_ptr failure;
  try {
    // Admission BEFORE allocation: one neighbour record per boundary face,
    // at most one remote identity per boundary face, and the request /
    // response words (2 + 1 per remote identity, each side of the exchange).
    std::uint64_t faces = 0U;
    for (const LocalPatch& patch : m_patches) {
      const mhd::MhdPatchGeometry& g = patch.geometry;
      faces = core::checkedMemoryBytesAdd(
          faces, 2U * (static_cast<std::uint64_t>(g.ny) * g.nz + static_cast<std::uint64_t>(g.nx) * g.nz +
                       static_cast<std::uint64_t>(g.nx) * g.ny),
          "MHD composition neighbour faces");
    }
    const std::uint64_t per_face = sizeof(mhd::MhdBoundaryFaceNeighbour) +
        sizeof(RemoteCellIdentity) + 6U * sizeof(std::uint64_t);
    const std::uint64_t bytes = core::checkedMemoryBytesAdd(
        checkedBytesMultiply(faces, per_face, "MHD composition neighbour bytes"),
        checkedBytesMultiply(m_patches.size() + static_cast<std::size_t>(world),
                             sizeof(std::vector<std::uint8_t>), "MHD composition neighbour bytes"),
        "MHD composition neighbour bytes");
    if (m_governor != nullptr) {
      m_composition_reservation = m_governor->reserve(core::MemoryClass::kPersistentCache, bytes,
                                                      "mhd_runtime.composition_neighbours");
      m_composition_reservation.commit();
    }
    m_face_neighbours.resize(m_patches.size());
    for (std::size_t index = 0; index < m_patches.size(); ++index) {
      m_stepper->boundaryFaceNeighbours(index, m_face_neighbours[index]);
      for (const mhd::MhdBoundaryFaceNeighbour& n : m_face_neighbours[index]) {
        if ((n.kind != mhd::MhdBoundaryFaceNeighbour::Kind::kSameLevel &&
             n.kind != mhd::MhdBoundaryFaceNeighbour::Kind::kCoarser) ||
            n.owner_rank == me) {
          continue;
        }
        const auto remote = std::find_if(m_remote.begin(), m_remote.end(), [&](const auto& r) {
          return r.patch_id == n.patch_id;
        });
        if (remote == m_remote.end()) {
          fail("composition", "face neighbour leaf is missing from the remote directory");
        }
        const auto cell = static_cast<std::uint64_t>(
            n.cell[0] + remote->cells[0] * (n.cell[1] + remote->cells[1] * n.cell[2]));
        m_remote_cells.push_back({n.patch_id, cell, 0U, n.owner_rank});
      }
    }
    std::sort(m_remote_cells.begin(), m_remote_cells.end(), [](const auto& lhs, const auto& rhs) {
      return std::tie(lhs.patch_id, lhs.cell) < std::tie(rhs.patch_id, rhs.cell);
    });
    m_remote_cells.erase(std::unique(m_remote_cells.begin(), m_remote_cells.end(),
                                     [](const auto& lhs, const auto& rhs) {
                                       return lhs.patch_id == rhs.patch_id && lhs.cell == rhs.cell;
                                     }),
                         m_remote_cells.end());
    for (const RemoteCellIdentity& remote : m_remote_cells) {
      std::vector<std::uint8_t>& out = requests[static_cast<std::size_t>(remote.owner_rank)];
      appendWord(out, remote.patch_id);
      appendWord(out, remote.cell);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition neighbour requests");
  if (world <= 1) {
    return;  // every neighbour is local
  }
  const std::vector<std::vector<std::uint8_t>> inbound =
      parallel::exchangeBoundedAlltoallBytes(m_mpi, requests);
  requests.clear();
  std::vector<std::vector<std::uint8_t>> responses(static_cast<std::size_t>(world));
  failure = nullptr;
  try {
    for (std::size_t rank = 0; rank < inbound.size(); ++rank) {
      const std::vector<std::uint8_t>& bytes = inbound[rank];
      if (bytes.size() % (2U * sizeof(std::uint64_t)) != 0U) {
        fail("composition", "truncated composition identity request");
      }
      const std::size_t count = bytes.size() / (2U * sizeof(std::uint64_t));
      for (std::size_t r = 0; r < count; ++r) {
        const std::uint64_t patch_id = readWord(bytes, 2U * r);
        const std::uint64_t cell = readWord(bytes, 2U * r + 1U);
        const auto local = std::find_if(m_patches.begin(), m_patches.end(),
                                        [&](const LocalPatch& p) { return p.patch_id == patch_id; });
        if (local == m_patches.end() || cell >= local->rows.size()) {
          fail("composition", "composition identity requested for a leaf cell this rank does not own");
        }
        const std::uint32_t row = local->rows[static_cast<std::size_t>(cell)];
        const std::uint64_t id = state.gas_cells.gas_cell_id[row];
        if (id == 0U) {
          fail("composition", "face-adjacent gas cell has no stable identity");
        }
        appendWord(responses[rank], id);
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition identity responses");
  const std::vector<std::vector<std::uint8_t>> answered =
      parallel::exchangeBoundedAlltoallBytes(m_mpi, responses);
  responses.clear();
  failure = nullptr;
  try {
    std::vector<std::size_t> cursor(static_cast<std::size_t>(world), 0U);
    for (RemoteCellIdentity& remote : m_remote_cells) {
      const auto owner = static_cast<std::size_t>(remote.owner_rank);
      const std::vector<std::uint8_t>& bytes = answered[owner];
      if ((cursor[owner] + 1U) * sizeof(std::uint64_t) > bytes.size()) {
        fail("composition", "owner answered fewer composition identities than requested");
      }
      remote.gas_cell_id = readWord(bytes, cursor[owner]++);
      if (remote.gas_cell_id == 0U) {
        fail("composition", "owner returned an invalid stable gas_cell_id");
      }
    }
    for (std::size_t owner = 0; owner < answered.size(); ++owner) {
      if (cursor[owner] * sizeof(std::uint64_t) != answered[owner].size()) {
        fail("composition", "owner answered more composition identities than requested");
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition identity assembly");
}

std::unique_ptr<physics::CompositionFluxAccumulator> MhdRuntimeBridge::buildCompositionTransfers(
    const core::SimulationState& state,
    std::vector<std::pair<std::uint64_t, int>>& remote_cell_owner, std::size_t stage) const {
  using Side = physics::CompositionFluxAccumulator::ResolvedSide;
  using Kind = mhd::MhdBoundaryFaceNeighbour::Kind;
  remote_cell_owner.clear();
  if (!m_composition_transport || m_stepper == nullptr || !m_last.accepted) {
    fail("composition", "composition transfers requested without an accepted magnetized interval");
  }
  if (m_face_neighbours.size() != m_patches.size()) {
    fail("composition", "composition neighbour maps are not bound to the current hierarchy");
  }
  auto flux = std::make_unique<physics::CompositionFluxAccumulator>(state);
  std::size_t faces_total = 0U;
  for (const LocalPatch& patch : m_patches) {
    faces_total += patch.geometry.faceCountTotal();
  }
  flux->reserve(faces_total);
  const int me = m_transport.rank();
  const auto localRow = [&](std::uint64_t patch_id, const std::array<std::int64_t, 3>& cell,
                            bool update) {
    const auto local = std::find_if(m_patches.begin(), m_patches.end(),
                                    [&](const LocalPatch& p) { return p.patch_id == patch_id; });
    if (local == m_patches.end()) {
      fail("composition", "same-rank face neighbour leaf is not bound locally");
    }
    const mhd::MhdPatchGeometry& g = local->geometry;
    const std::size_t index = g.cellIndex(static_cast<std::size_t>(cell[0]),
                                          static_cast<std::size_t>(cell[1]),
                                          static_cast<std::size_t>(cell[2]));
    return Side{local->rows.at(index), 0U, update};
  };
  const auto remoteSide = [&](const mhd::MhdBoundaryFaceNeighbour& n, bool update) {
    const auto remote = std::find_if(m_remote.begin(), m_remote.end(),
                                     [&](const auto& r) { return r.patch_id == n.patch_id; });
    if (remote == m_remote.end()) {
      fail("composition", "remote face neighbour leaf is missing from the directory");
    }
    const auto cell = static_cast<std::uint64_t>(
        n.cell[0] + remote->cells[0] * (n.cell[1] + remote->cells[1] * n.cell[2]));
    const auto found = std::lower_bound(
        m_remote_cells.begin(), m_remote_cells.end(), std::make_pair(n.patch_id, cell),
        [](const RemoteCellIdentity& lhs, const std::pair<std::uint64_t, std::uint64_t>& key) {
          return std::tie(lhs.patch_id, lhs.cell) < std::tie(key.first, key.second);
        });
    if (found == m_remote_cells.end() || found->patch_id != n.patch_id || found->cell != cell ||
        found->gas_cell_id == 0U) {
      fail("composition", "remote face-adjacent cell has no resolved stable identity");
    }
    return Side{physics::CompositionFluxAccumulator::k_unresolved, found->gas_cell_id, update};
  };
  for (std::size_t index = 0; index < m_patches.size(); ++index) {
    const LocalPatch& patch = m_patches[index];
    const mhd::MhdPatchGeometry& g = patch.geometry;
    const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
    const std::array<double, 3> area{g.faceAreaX(), g.faceAreaY(), g.faceAreaZ()};
    const std::array<mhd::MhdDoubleArray, 3>& integral = m_stepper->faceMassIntegral(index, stage);
    const auto faceIndex = [&](std::size_t axis, const std::array<std::size_t, 3>& c) {
      return axis == 0U ? g.faceIndexX(c[0], c[1], c[2])
                        : (axis == 1U ? g.faceIndexY(c[0], c[1], c[2]) : g.faceIndexZ(c[0], c[1], c[2]));
    };
    const auto row = [&](const std::array<std::size_t, 3>& c) {
      return patch.rows.at(g.cellIndex(c[0], c[1], c[2]));
    };
    // Interior faces: both cells are local real cells of this leaf.
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if (integral[axis].size() != (axis == 0U ? g.faceCountX() : (axis == 1U ? g.faceCountY() : g.faceCountZ()))) {
        fail("composition", "face mass integral lanes do not match the leaf geometry");
      }
      for (std::size_t k = 0; k < n[2]; ++k) {
        for (std::size_t j = 0; j < n[1]; ++j) {
          for (std::size_t i = 0; i < n[0]; ++i) {
            std::array<std::size_t, 3> upper{i, j, k};
            if (upper[axis] == 0U) {
              continue;  // face f = 0 is a boundary face
            }
            std::array<std::size_t, 3> lower = upper;
            lower[axis] -= 1U;
            const double mass = integral[axis][faceIndex(axis, upper)] * area[axis];
            flux->recordResolvedTransfer(Side{row(lower), 0U, true}, Side{row(upper), 0U, true}, mass);
          }
        }
      }
    }
    // Boundary faces in the (axis, side, t2, t1) order of boundaryFaceNeighbours.
    std::size_t cursor = 0U;
    const std::vector<mhd::MhdBoundaryFaceNeighbour>& neighbours = m_face_neighbours[index];
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      const std::size_t t1 = (axis + 1U) % 3U;
      const std::size_t t2 = (axis + 2U) % 3U;
      for (std::size_t side = 0; side < 2U; ++side) {
        for (std::size_t b = 0; b < n[t2]; ++b) {
          for (std::size_t a = 0; a < n[t1]; ++a) {
            if (cursor >= neighbours.size()) {
              fail("composition", "boundary-face neighbour map is shorter than the leaf surface");
            }
            const mhd::MhdBoundaryFaceNeighbour& neighbour = neighbours[cursor++];
            if (neighbour.kind == Kind::kCovered) {
              continue;  // the fine leaves apply these transfers to this cell
            }
            std::array<std::size_t, 3> cell{};
            cell[axis] = side == 0U ? 0U : n[axis] - 1U;
            cell[t1] = a;
            cell[t2] = b;
            std::array<std::size_t, 3> face = cell;
            face[axis] = side == 0U ? 0U : n[axis];
            const double mass = integral[axis][faceIndex(axis, face)] * area[axis];
            const Side local{row(cell), 0U, true};
            Side outside{};
            if (neighbour.kind == Kind::kPhysical) {
              outside = Side{local.row, 0U, false};  // zero-gradient donor
            } else {
              const bool update = neighbour.kind == Kind::kCoarser;
              outside = neighbour.owner_rank == me ? localRow(neighbour.patch_id, neighbour.cell, update)
                                                   : remoteSide(neighbour, update);
            }
            // Positive mass moves in +axis: lower side -> upper side.
            if (side == 0U) {
              flux->recordResolvedTransfer(outside, local, mass);
            } else {
              flux->recordResolvedTransfer(local, outside, mass);
            }
          }
        }
      }
    }
    if (cursor != neighbours.size()) {
      fail("composition", "boundary-face neighbour map is longer than the leaf surface");
    }
  }
  remote_cell_owner.reserve(m_remote_cells.size());
  for (const RemoteCellIdentity& remote : m_remote_cells) {
    remote_cell_owner.emplace_back(remote.gas_cell_id, remote.owner_rank);
  }
  std::sort(remote_cell_owner.begin(), remote_cell_owner.end());
  return flux;
}


// ---------------------------------------------------------------------------
// Pass 06 (M03-07/M03-09): production magnetized regrid transaction
// ---------------------------------------------------------------------------

namespace {

[[nodiscard]] mhd::MhdPatchGeometry geometryFromDescriptor(const amr::PatchDescriptor& patch) {
  mhd::MhdPatchGeometry g{};
  g.nx = patch.cell_dims[0];
  g.ny = patch.cell_dims[1];
  g.nz = patch.cell_dims[2];
  g.dx_comoving = patch.extent_comov[0] / static_cast<double>(patch.cell_dims[0]);
  g.dy_comoving = patch.extent_comov[1] / static_cast<double>(patch.cell_dims[1]);
  g.dz_comoving = patch.extent_comov[2] / static_cast<double>(patch.cell_dims[2]);
  g.origin_x_comoving = patch.origin_comov[0];
  g.origin_y_comoving = patch.origin_comov[1];
  g.origin_z_comoving = patch.origin_comov[2];
  return g;
}

[[nodiscard]] double cellMagneticEnergyDensity(const mhd::MhdFaceFluxStorage& faces, std::size_t i,
                                               std::size_t j, std::size_t k, double a) {
  const std::array<double, 3> b = faces.cellFieldComoving(i, j, k);
  return 0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / a;
}

void copyFaces(const core::MagneticFaceSoa& soa, std::size_t record, mhd::MhdFaceFluxStorage& out) {
  const core::MagneticFacePatchRecord& r = soa.patches[record];
  const auto copy = [](std::span<const double> from, std::span<double> to) {
    std::copy(from.begin(), from.end(), to.begin());
  };
  copy(std::span<const double>(soa.face_flux_x_comoving).subspan(r.flux_x_offset, out.fluxX().size()),
       out.fluxX());
  copy(std::span<const double>(soa.face_flux_y_comoving).subspan(r.flux_y_offset, out.fluxY().size()),
       out.fluxY());
  copy(std::span<const double>(soa.face_flux_z_comoving).subspan(r.flux_z_offset, out.fluxZ().size()),
       out.fluxZ());
}

[[nodiscard]] std::size_t recordByPatchId(const core::MagneticFaceSoa& soa, std::uint64_t id) {
  for (std::size_t r = 0; r < soa.patches.size(); ++r) {
    if (soa.patches[r].patch_id == id) {
      return r;
    }
  }
  return soa.patches.size();
}

[[nodiscard]] std::optional<std::size_t> statePatchRow(const core::SimulationState& state,
                                                       std::uint64_t id) {
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (state.patches.patch_id[p] == id) {
      return p;
    }
  }
  return std::nullopt;
}

// Corrective pass 04 (A03-02): retained capacity of the authoritative
// magnetic face SoA, measured exactly as core::collectSimulationMemoryReport
// accounts it (capacity x element size of the three face lanes and records).
[[nodiscard]] std::uint64_t magneticFaceOwnedBytes(const core::MagneticFaceSoa& faces) {
  const std::uint64_t lanes = checkedBytesMultiply(
      static_cast<std::uint64_t>(faces.face_flux_x_comoving.capacity()) +
          static_cast<std::uint64_t>(faces.face_flux_y_comoving.capacity()) +
          static_cast<std::uint64_t>(faces.face_flux_z_comoving.capacity()),
      sizeof(double), "magnetic face lane capacity");
  const std::uint64_t records = checkedBytesMultiply(
      static_cast<std::uint64_t>(faces.patches.capacity()), sizeof(core::MagneticFacePatchRecord),
      "magnetic face record capacity");
  return core::checkedMemoryBytesAdd(lanes, records, "magnetic face owned capacity");
}

// Corrective pass 04 (A03-02): hand the committed replacement layout to the
// process baseline at the single magnetic commit point. The gas AMR owner has
// already reconciled its own (gas/composition) retained growth; this moves
// the magnetic old -> new capacity change in the same governor lock and
// releases the layout lease, so the baseline is neither understated (second
// refine of the same plan) nor double counted.
void commitMagneticCandidate(core::SimulationState& state, core::MagneticFaceSoa&& candidate,
                             core::MemoryGovernor* governor, core::MemoryReservation& layout) {
  const std::uint64_t old_owned = magneticFaceOwnedBytes(state.magnetic_faces);
  const std::uint64_t new_owned = magneticFaceOwnedBytes(candidate);
  std::uint64_t baseline = 0U;
  if (governor != nullptr) {
    baseline = governor->snapshot().baseline_owned_bytes;
    if (baseline < old_owned) {
      throw std::logic_error(
          "magnetized regrid: process baseline does not contain the live magnetic face capacity");
    }
    baseline = core::checkedMemoryBytesAdd(baseline - old_owned, new_owned,
                                           "magnetized regrid retained magnetic baseline");
  }
  state.magnetic_faces = std::move(candidate);  // nothrow vector moves
  if (governor != nullptr && layout.valid() && layout.committed()) {
    layout.reconcileBaselineOwnedAndRelease(baseline);
  }
}

}  // namespace

std::vector<amr::PatchDescriptor> MhdRuntimeBridge::remoteLeafDescriptors() const {
  std::vector<amr::PatchDescriptor> out;
  out.reserve(m_remote.size());
  for (const mhd::MhdRemotePatchDescriptor& remote : m_remote) {
    amr::PatchDescriptor patch{};
    patch.patch_id = remote.patch_id;
    patch.level = static_cast<std::uint8_t>(remote.level);
    const double factor = std::ldexp(1.0, -(remote.level - m_level_domain.base_level));
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      const double spacing = m_base_spacing[axis] * factor;
      patch.origin_comov[axis] =
          m_level_domain.origin_comoving[axis] + static_cast<double>(remote.origin_cell[axis]) * spacing;
      patch.extent_comov[axis] = static_cast<double>(remote.cells[axis]) * spacing;
      patch.cell_dims[axis] = static_cast<std::uint16_t>(remote.cells[axis]);
    }
    out.push_back(patch);
  }
  return out;
}

amr::ProductionAmrRegridSummary MhdRuntimeBridge::applyMagnetizedRegridPlan(
    core::SimulationState& state, const amr::ProductionAmrRegridPlan& plan,
    const amr::ProductionAmrRegridIdWindow& window, const amr::ProductionAmrHydroOptions& options,
    double scale_factor) {
  amr::ProductionAmrRegridSummary summary{};
  if (plan.operations.empty()) {
    return summary;
  }
  if (!(scale_factor > 0.0) || !std::isfinite(scale_factor)) {
    fail("regrid", "invalid scale factor for the magnetized regrid");
  }
  if (plan.required_patch_ids > window.patch_id_count ||
      plan.required_gas_cell_ids > window.gas_cell_id_count) {
    fail("regrid", "regrid plan exceeds its identity window");
  }
  // Corrective pass 04 (A03-01/A03-02): the gas AMR owner and the magnetic
  // owner must account against ONE process governor, otherwise the magnetic
  // retained capacity is invisible to the gas baseline guard.
  if (m_governor == nullptr || options.regrid_memory_governor != m_governor) {
    fail("regrid",
         "magnetized regrid requires the bridge and ProductionAmrHydroOptions to share the "
         "process MemoryGovernor");
  }
  // Lattice of the bound hierarchy (bind precedes every regrid: the
  // magnetized kHydroUpdate of this step bound it).
  const auto originCell = [&](std::int32_t level, const std::array<double, 3>& origin) {
    std::array<std::int64_t, 3> cell{};
    const double factor = std::ldexp(1.0, -(level - m_level_domain.base_level));
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      cell[axis] = roundToLattice(
          (origin[axis] - m_level_domain.origin_comoving[axis]) / (m_base_spacing[axis] * factor),
          "regrid patch origin");
    }
    return cell;
  };
  const auto binding = [&](std::uint64_t id, std::int32_t level, const mhd::MhdPatchGeometry& g) {
    mhd::MhdAdapterPatchBinding b{};
    b.patch_id = id;
    b.level = level;
    b.geometry = g;
    b.geometry_generation = latticeGeneration(
        level, originCell(level, {g.origin_x_comoving, g.origin_y_comoving, g.origin_z_comoving}),
        {static_cast<std::int64_t>(g.nx), static_cast<std::int64_t>(g.ny),
         static_cast<std::int64_t>(g.nz)});
    return b;
  };
  hydro::GasThermodynamicRefreshPolicy refresh{};
  refresh.adiabatic_index = m_policy.gamma_adiabatic;
  refresh.scale_factor = scale_factor;
  refresh.redshift = 1.0 / scale_factor - 1.0;
  std::uint64_t next_patch_id = window.first_patch_id;
  std::uint64_t next_gas_cell_id = window.first_gas_cell_id;
  for (const amr::ProductionAmrRegridOperation& operation : plan.operations) {
    const amr::PatchDescriptor& target = operation.patch;
    // Admission of the operation's simultaneous magnetic lifetimes: the
    // replacement layout coexists with the live one, plus 9 patch-sized face
    // scratch copies (parent + 8 children) and the per-cell energy deltas.
    const mhd::MhdPatchGeometry parent_geometry = geometryFromDescriptor(target);
    const std::uint64_t patch_faces = parent_geometry.faceCountTotal();
    const std::uint64_t parent_cells = parent_geometry.cellCount();
    core::MemoryReservation scratch_reservation;
    core::MemoryReservation layout_reservation;
    if (m_governor != nullptr) {
      scratch_reservation = m_governor->reserve(
          core::MemoryClass::kScratchArena,
          checkedBytesMultiply(9U * patch_faces + parent_cells, sizeof(double), "MHD regrid scratch"),
          "mhd_runtime.regrid_scratch");
      scratch_reservation.commit();
    }
    if (operation.kind == amr::AmrRegridOperationKind::kRefine) {
      const std::size_t record = recordByPatchId(state.magnetic_faces, target.patch_id);
      if (record == state.magnetic_faces.patches.size()) {
        fail("regrid", "refined leaf has no magnetic face record");
      }
      const auto parent_row_patch = statePatchRow(state, target.patch_id);
      if (!parent_row_patch.has_value()) {
        fail("regrid", "refined leaf is absent from the gas patch table");
      }
      mhd::MhdFaceFluxStorage parent(parent_geometry);
      copyFaces(state.magnetic_faces, record, parent);
      std::array<mhd::MhdFaceFluxStorage, 8> children;
      for (std::int32_t c = 0; c < 8; ++c) {
        children[static_cast<std::size_t>(c)] =
            mhd::MhdFaceFluxStorage(mhd::MhdAmrSynchronizer::childGeometry(parent_geometry, c));
      }
      // Thermal admissibility per parent cell, first with MC slopes, then with
      // the zero-slope fallback; never a floor.
      std::vector<double> delta_m(parent_cells, 0.0);  // <M_fine> - M_parent (energy density)
      const std::uint32_t first_row = state.patches.first_cell[*parent_row_patch];
      const auto attempt = [&](bool zero_slopes) {
        const mhd::MhdAmrSynchronizer::TransferResult result =
            mhd::MhdAmrSynchronizer::prolongFaceFluxes(parent_geometry, parent.fluxX(),
                                                       parent.fluxY(), parent.fluxZ(), children,
                                                       m_policy.divergence_tolerance, zero_slopes);
        if (!result.ok) {
          return false;
        }
        m_telemetry.regrid_max_divergence =
            std::max(m_telemetry.regrid_max_divergence, result.max_cell_divergence_residual);
        const std::size_t hx = parent_geometry.nx / 2U;
        const std::size_t hy = parent_geometry.ny / 2U;
        const std::size_t hz = parent_geometry.nz / 2U;
        for (std::size_t k = 0; k < parent_geometry.nz; ++k) {
          for (std::size_t j = 0; j < parent_geometry.ny; ++j) {
            for (std::size_t i = 0; i < parent_geometry.nx; ++i) {
              const std::size_t child = (i / hx) + 2U * ((j / hy) + 2U * (k / hz));
              double fine = 0.0;
              for (std::size_t s = 0; s < 8U; ++s) {
                const std::size_t ci = 2U * (i % hx) + (s & 1U);
                const std::size_t cj = 2U * (j % hy) + ((s >> 1U) & 1U);
                const std::size_t ck = 2U * (k % hz) + ((s >> 2U) & 1U);
                fine += cellMagneticEnergyDensity(children[child], ci, cj, ck, scale_factor);
              }
              const std::size_t cell = parent_geometry.cellIndex(i, j, k);
              const double m_parent = cellMagneticEnergyDensity(parent, i, j, k, scale_factor);
              const double delta = fine / 8.0 - m_parent;
              const std::uint32_t row = first_row + static_cast<std::uint32_t>(cell);
              const double thermal =
                  state.gas_cells.density_code[row] * state.gas_cells.internal_energy_code[row];
              if (!(thermal - delta > 0.0) || !std::isfinite(delta)) {
                return false;
              }
              delta_m[cell] = delta;
            }
          }
        }
        return true;
      };
      if (parent_geometry.nx % 2U != 0U || parent_geometry.ny % 2U != 0U ||
          parent_geometry.nz % 2U != 0U) {
        fail("regrid", "magnetized refinement needs even patch dimensions (ratio-two children)");
      }
      if (!attempt(false)) {
        ++m_telemetry.regrid_zero_slope_fallbacks;
        if (!attempt(true)) {
          fail("regrid",
               "magnetized refinement of leaf " + std::to_string(target.patch_id) +
                   " would make the thermal energy non-positive even with the zero-slope "
                   "prolongation; refinement refused before any mutation");
        }
      }
      std::vector<std::uint64_t> removed{target.patch_id};
      std::vector<mhd::MhdInsertedFacePatch> inserted;
      inserted.reserve(8U);
      for (std::size_t c = 0; c < 8U; ++c) {
        mhd::MhdInsertedFacePatch patch{};
        patch.binding = binding(next_patch_id + c, static_cast<std::int32_t>(target.level) + 1,
                                children[c].geometry());
        patch.phi_x = children[c].fluxX();
        patch.phi_y = children[c].fluxY();
        patch.phi_z = children[c].fluxZ();
        inserted.push_back(patch);
      }
      if (m_governor != nullptr) {
        layout_reservation = m_governor->reserve(
            core::MemoryClass::kCanonicalPersistent,
            mhd::replacementMagneticFaceBytes(state.magnetic_faces, removed, inserted),
            "mhd_runtime.regrid_layout");
        layout_reservation.commit();
      }
      core::MagneticFaceSoa candidate =
          mhd::replaceMagneticFacePatches(state.magnetic_faces, removed, inserted);
      if (magneticFaceOwnedBytes(candidate) > layout_reservation.bytes()) {
        fail("regrid", "replacement magnetic layout capacity exceeds its admitted bound");
      }
      double magnetic_after = 0.0;  // net magnetic energy change of the operation
      const double parent_volume = parent_geometry.cellVolume();
      for (std::size_t cell = 0; cell < parent_cells; ++cell) {
        magnetic_after += delta_m[cell] * parent_volume;
      }
      // Gas operation (atomic candidate commit inside the AMR owner).
      const auto diagnostics = amr::refineProductionPatchInSimulationState(
          state, target, next_patch_id, next_gas_cell_id, options);
      // Commit point: noexcept move with the A03-02 baseline handoff, then
      // noexcept thermal reallocation of every child cell (children copy the
      // parent state piecewise-constantly).
      commitMagneticCandidate(state, std::move(candidate), m_governor, layout_reservation);
      for (std::size_t c = 0; c < 8U; ++c) {
        const auto child_row = statePatchRow(state, next_patch_id + c);
        if (!child_row.has_value()) {
          continue;  // cannot happen after a successful refine commit
        }
        const mhd::MhdPatchGeometry& g = children[c].geometry();
        const std::uint32_t first = state.patches.first_cell[*child_row];
        for (std::size_t k = 0; k < g.nz; ++k) {
          for (std::size_t j = 0; j < g.ny; ++j) {
            for (std::size_t i = 0; i < g.nx; ++i) {
              const std::size_t pi = (c & 1U) * (g.nx / 2U) + i / 2U;
              const std::size_t pj = ((c >> 1U) & 1U) * (g.ny / 2U) + j / 2U;
              const std::size_t pk = ((c >> 2U) & 1U) * (g.nz / 2U) + k / 2U;
              const double delta = delta_m[parent_geometry.cellIndex(pi, pj, pk)];
              const std::uint32_t row = first + static_cast<std::uint32_t>(g.cellIndex(i, j, k));
              state.gas_cells.internal_energy_code[row] -= delta / state.gas_cells.density_code[row];
              (void)hydro::refreshGasThermodynamicCell(state, row, refresh);
            }
          }
        }
      }
      m_telemetry.regrid_magnetic_energy_change += magnetic_after;
      m_telemetry.regrid_thermal_energy_change -= magnetic_after;
      ++m_telemetry.regrid_refinements;
      next_patch_id += operation.new_patch_ids;
      next_gas_cell_id += operation.new_gas_cell_ids;
      ++summary.applied_refinements;
      summary.created_gas_cells += diagnostics.created_gas_cell_count;
      summary.retired_gas_cells += diagnostics.retired_gas_cell_count;
      summary.mass_change_code += diagnostics.conserved_mass_after - diagnostics.conserved_mass_before;
      summary.total_energy_change_code +=
          diagnostics.conserved_total_energy_after - diagnostics.conserved_total_energy_before;
      continue;
    }
    // Derefine: the eight local siblings of the reconstructed parent.
    std::array<std::size_t, 8> sibling_record{};
    std::array<std::uint64_t, 8> sibling_id{};
    std::array<bool, 8> found{};
    for (std::size_t p = 0; p < state.patches.size(); ++p) {
      if (state.patches.parent_patch_id[p] != target.patch_id ||
          state.patches.morton_key[p] < target.morton_key * 8U + 1U) {
        continue;
      }
      const std::uint64_t octant = state.patches.morton_key[p] - target.morton_key * 8U - 1U;
      if (octant >= 8U) {
        continue;
      }
      const std::size_t record = recordByPatchId(state.magnetic_faces, state.patches.patch_id[p]);
      if (record == state.magnetic_faces.patches.size()) {
        fail("regrid", "derefined sibling has no magnetic face record");
      }
      sibling_record[octant] = record;
      sibling_id[octant] = state.patches.patch_id[p];
      found[octant] = true;
    }
    if (!std::all_of(found.begin(), found.end(), [](bool f) { return f; })) {
      fail("regrid", "derefinement needs all eight local siblings with magnetic records");
    }
    std::array<mhd::MhdFaceFluxStorage, 8> children;
    std::array<double, 8> sibling_volume{};
    for (std::size_t c = 0; c < 8U; ++c) {
      const mhd::MhdPatchGeometry g =
          mhd::magneticPatchGeometry(state.magnetic_faces.patches[sibling_record[c]]);
      children[c] = mhd::MhdFaceFluxStorage(g);
      copyFaces(state.magnetic_faces, sibling_record[c], children[c]);
      sibling_volume[c] = g.cellVolume();
    }
    mhd::MhdFaceFluxStorage parent(parent_geometry);
    mhd::MhdAmrSynchronizer::restrictFaceFluxes(parent_geometry, parent.fluxX(), parent.fluxY(),
                                                parent.fluxZ(), children);
    std::vector<double> delta_m(parent_cells, 0.0);  // M_parent - <M_fine> (<= 0)
    const std::size_t hx = parent_geometry.nx / 2U;
    const std::size_t hy = parent_geometry.ny / 2U;
    const std::size_t hz = parent_geometry.nz / 2U;
    double magnetic_change = 0.0;
    for (std::size_t k = 0; k < parent_geometry.nz; ++k) {
      for (std::size_t j = 0; j < parent_geometry.ny; ++j) {
        for (std::size_t i = 0; i < parent_geometry.nx; ++i) {
          const std::size_t child = (i / hx) + 2U * ((j / hy) + 2U * (k / hz));
          double fine = 0.0;
          for (std::size_t s = 0; s < 8U; ++s) {
            fine += cellMagneticEnergyDensity(children[child], 2U * (i % hx) + (s & 1U),
                                              2U * (j % hy) + ((s >> 1U) & 1U),
                                              2U * (k % hz) + ((s >> 2U) & 1U), scale_factor);
          }
          const std::size_t cell = parent_geometry.cellIndex(i, j, k);
          delta_m[cell] = cellMagneticEnergyDensity(parent, i, j, k, scale_factor) - fine / 8.0;
          magnetic_change += delta_m[cell] * parent_geometry.cellVolume();
        }
      }
    }
    (void)sibling_volume;
    std::vector<std::uint64_t> removed(sibling_id.begin(), sibling_id.end());
    std::vector<mhd::MhdInsertedFacePatch> inserted(1U);
    inserted[0].binding = binding(target.patch_id, static_cast<std::int32_t>(target.level),
                                  parent_geometry);
    inserted[0].phi_x = parent.fluxX();
    inserted[0].phi_y = parent.fluxY();
    inserted[0].phi_z = parent.fluxZ();
    if (m_governor != nullptr) {
      layout_reservation = m_governor->reserve(
          core::MemoryClass::kCanonicalPersistent,
          mhd::replacementMagneticFaceBytes(state.magnetic_faces, removed, inserted),
          "mhd_runtime.regrid_layout");
      layout_reservation.commit();
    }
    core::MagneticFaceSoa candidate =
        mhd::replaceMagneticFacePatches(state.magnetic_faces, removed, inserted);
    if (magneticFaceOwnedBytes(candidate) > layout_reservation.bytes()) {
      fail("regrid", "replacement magnetic layout capacity exceeds its admitted bound");
    }
    const auto diagnostics = amr::derefineProductionPatchInSimulationState(
        state, target, next_gas_cell_id, options);
    commitMagneticCandidate(state, std::move(candidate), m_governor, layout_reservation);
    if (const auto parent_row = statePatchRow(state, target.patch_id); parent_row.has_value()) {
      const std::uint32_t first = state.patches.first_cell[*parent_row];
      for (std::size_t cell = 0; cell < parent_cells; ++cell) {
        const std::uint32_t row = first + static_cast<std::uint32_t>(cell);
        state.gas_cells.internal_energy_code[row] -= delta_m[cell] / state.gas_cells.density_code[row];
        (void)hydro::refreshGasThermodynamicCell(state, row, refresh);
      }
    }
    m_telemetry.regrid_magnetic_energy_change += magnetic_change;
    m_telemetry.regrid_thermal_energy_change -= magnetic_change;
    ++m_telemetry.regrid_derefinements;
    next_gas_cell_id += operation.new_gas_cell_ids;
    ++summary.applied_derefinements;
    summary.created_gas_cells += diagnostics.created_gas_cell_count;
    summary.retired_gas_cells += diagnostics.retired_gas_cell_count;
    summary.mass_change_code += diagnostics.conserved_mass_after - diagnostics.conserved_mass_before;
    summary.total_energy_change_code +=
        diagnostics.conserved_total_energy_after - diagnostics.conserved_total_energy_before;
  }
  // The next bind rebuilds directory, epoch, topology and exchange plans.
  m_stepper.reset();
  return summary;
}

}  // namespace cosmosim::workflows::internal

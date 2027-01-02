// CHUI-MHD-REF-v1 workflow composition (pass 02). UNVALIDATED source.
// See workflows/internal/mhd_runtime_bridge.hpp for the ownership contract.

#include "workflows/internal/mhd_runtime_bridge.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <system_error>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include "cosmosim/amr/amr_patch_indexing.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/stage_transaction.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/io/mhd_restart_state.hpp"
#include "cosmosim/mhd/mhd_amr.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/physics/equilibrium_particle_closure.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/workflows/hydro_amr_runtime.hpp"
#include "parallel/internal/distributed_memory_support.hpp"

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

std::uint64_t magneticLatticeGeneration(std::int32_t level,
                                        const std::array<std::int64_t, 3>& origin_cell,
                                        const std::array<std::int64_t, 3>& cells) noexcept {
  return latticeGeneration(level, origin_cell, cells);
}

core::AmrMagneticMigrationIdentity agreeMagneticMigrationIdentity(
    const core::SimulationState& state, const core::SimulationConfig& config,
    const parallel::MpiContext& mpi) {
  core::AmrMagneticMigrationIdentity identity{};
  identity.specified = true;
  identity.enabled = config.mhd.enabled;
  const std::uint64_t enabled_max = mpi.allreduceMaxUint64(identity.enabled ? 1U : 0U);
  const std::uint64_t enabled_min = 1U - mpi.allreduceMaxUint64(identity.enabled ? 0U : 1U);
  if (enabled_max != enabled_min) {
    throw std::runtime_error("MHD migration identity: ranks disagree on MHD enablement");
  }
  if (!identity.enabled) {
    return identity;
  }
  // One bounded, exact provider identity. With only the elected source
  // contributing words, the vector SUM is equivalent to a broadcast.
  std::array<std::uint64_t, 17> provider{};
  constexpr std::size_t max_provider_bytes = 128U;
  const bool holds = !state.magnetic_faces.patches.empty();
  const auto& local_sha = state.magnetic_faces.coefficient_table_sha256;
  std::exception_ptr failure;
  try {
    identity.divergence_tolerance = mhd::mhdNumericsPolicyFromConfig(config.mhd).divergence_tolerance;
    identity.lattice_generation = &magneticLatticeGeneration;
    if (holds && local_sha.size() > max_provider_bytes) {
      throw std::runtime_error("MHD migration coefficient identity exceeds its wire bound");
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "MHD migration provider preparation");
  const auto none = static_cast<std::uint64_t>(mpi.worldSize());
  const auto source = mpi.allreduceMinUint64(holds ? static_cast<std::uint64_t>(mpi.worldRank()) : none);
  if (source != none) {
    if (static_cast<std::uint64_t>(mpi.worldRank()) == source) {
      provider[0] = local_sha.size();
      for (std::size_t n = 0; n < local_sha.size(); ++n) {
        provider[1U + n / 8U] |= static_cast<std::uint64_t>(
            static_cast<unsigned char>(local_sha[n])) << ((n % 8U) * 8U);
      }
    }
    mpi.allreduceSumUint64sInPlace(provider);
    failure = nullptr;
    try {
      if (provider.front() > max_provider_bytes) {
        throw std::runtime_error("invalid MHD migration coefficient identity extent");
      }
      identity.coefficient_table_sha256.resize(static_cast<std::size_t>(provider.front()));
      for (std::size_t n = 0; n < identity.coefficient_table_sha256.size(); ++n) {
        identity.coefficient_table_sha256[n] = static_cast<char>(
            (provider[1U + n / 8U] >> ((n % 8U) * 8U)) & 0xffU);
      }
      if (holds && identity.coefficient_table_sha256 != local_sha) {
        throw std::runtime_error("MHD migration ranks disagree on the exact coefficient provider");
      }
    } catch (...) {
      failure = std::current_exception();
    }
    mpi.rethrowCollectivePreparationFailure(failure, "MHD migration provider validation");
  }
  // Run-wide B_ref and lattice origin (min leaf origin; empty ranks +inf).
  double b_ref = 0.0;
  std::array<double, 3> origin{std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::infinity()};
  std::exception_ptr scan_failure;
  try {
  for (std::size_t r = 0; r < state.magnetic_faces.patches.size(); ++r) {
    const core::MagneticFacePatchRecord& rec = state.magnetic_faces.patches[r];
    const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(rec);
    const auto lane = [&](std::size_t axis) {
      const std::uint64_t offset = axis == 0U ? rec.flux_x_offset : (axis == 1U ? rec.flux_y_offset : rec.flux_z_offset);
      const std::size_t count = axis == 0U ? g.faceCountX() : (axis == 1U ? g.faceCountY() : g.faceCountZ());
      const auto& v = axis == 0U ? state.magnetic_faces.face_flux_x_comoving
                                 : (axis == 1U ? state.magnetic_faces.face_flux_y_comoving
                                               : state.magnetic_faces.face_flux_z_comoving);
      if (offset > v.size() || count > v.size() - static_cast<std::size_t>(offset)) {
        throw std::runtime_error("MHD migration reference field lane is outside owned storage");
      }
      return std::span<const double>(v).subspan(offset, count);
    };
    b_ref = std::max(b_ref, mhd::maxFaceDerivedField(g, lane(0U), lane(1U), lane(2U)));
  }
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    origin[0] = std::min(origin[0], state.patches.origin_x_comoving[p]);
    origin[1] = std::min(origin[1], state.patches.origin_y_comoving[p]);
    origin[2] = std::min(origin[2], state.patches.origin_z_comoving[p]);
  }
  } catch (...) {
    scan_failure = std::current_exception();
  }
  // Pass 11 (M10-02): a local geometry/lane failure is agreed before the
  // reference-field reductions.
  mpi.rethrowCollectivePreparationFailure(scan_failure, "MHD migration identity field scan");
  identity.reference_field = -mpi.allreduceMinDouble(-b_ref);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    identity.lattice_origin_comoving[axis] = mpi.allreduceMinDouble(origin[axis]);
  }
  if (!std::isfinite(identity.reference_field)) {
    throw std::runtime_error("MHD migration identity: non-finite magnetic face flux in the run");
  }
  return identity;
}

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

std::uint64_t MpiMhdHaloTransport::exchangeStreaming(
    std::span<const std::span<const std::uint8_t>> send,
    const mhd::MhdStreamingExchangeLimits& limits,
    const mhd::MhdFragmentConsumer& consumer) {
  if (size() == 1) {
    if (send.size() != 1U) {
      throw std::invalid_argument("MHD streaming exchange payload extent must match world size");
    }
    return 0U;
  }
  const auto self = static_cast<std::size_t>(rank());
  const std::array backing{limits.send_backing};
  const parallel::GovernedAlltoallOptions options{
      .governor = limits.governor,
      .communication_cap_bytes = limits.communication_cap_bytes,
      .coexisting_bytes = limits.coexisting_bytes,
      .owner = "mhd.level_stepper.exchange",
      .span_storage_bytes = limits.span_storage_bytes,
      .allow_cap_only = limits.allow_cap_only,
      .transport_minimum = limits.transport_minimum,
      .direct_send = true,
      .attempted_peak_bytes = limits.attempted_peak_bytes,
      .backing_allocations = backing,
      .caller_metadata = limits.caller_metadata,
      .caller_values = limits.caller_values,
      .require_caller_admission = limits.governor != nullptr};
  const auto consume_remote = [&](std::size_t source, std::size_t offset,
                                  std::span<const std::uint8_t> fragment) {
    if (source != self && consumer) consumer(source, offset, fragment);
  };
  return parallel::exchangeStreamingAlltoallSpans(m_mpi, send, options, consume_remote);
}

std::uint64_t MpiMhdHaloTransport::minimumStreamingBytes(
    std::size_t sending_peers, std::size_t receiving_peers) const {
  (void)sending_peers;
  return size() <= 1 ? 0U : parallel::directAlltoallTransportBytes(
      static_cast<std::size_t>(size()), receiving_peers);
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
                                   const core::UnitSystem& units, Purpose purpose)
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
    // A migration validator needs the provider identity (the magnetic state
    // carries the table SHA-256) but evaluates no coefficient.
    if (purpose == Purpose::kValidateMigratedState) return;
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

namespace {

// Pass 20A (R20-01/02): lease of one composition mode (closure weight vectors
// and rate operator), reserved before they are built and shrunk to the actual
// capacity afterwards. Four f64 weight vectors of the largest CHUI layout
// (< 128 lanes) fit in half of it.
constexpr std::uint64_t k_composition_mode_lease_bytes = 8U * 1024U;

// Everything a mode change publishes, built privately before the vote. The
// lease is declared first, so an abandoned candidate frees its storage first.
struct CompositionModeCandidate {
  core::MemoryReservation lease;
  physics::CompositionParticleClosure closure{};
  std::unique_ptr<mhd::MhdNonIdealRateOperator> rate;  // null: keep the current one
  bool lane = false;
};
static_assert(std::is_nothrow_move_assignable_v<physics::CompositionParticleClosure> &&
              std::is_nothrow_move_assignable_v<core::MemoryReservation>);

}  // namespace

void MhdRuntimeBridge::requireCompositionRows(const core::SimulationState& state, bool enabled,
                                              const physics::CompositionParticleClosure& closure) const {
  const core::GasCompositionSidecar& sidecar = state.gas_composition;
  const std::size_t rows = state.cells.size();
  if (!enabled) {
    if (rows != 0U && m_temperature_dependent_coefficients &&
        physics::part2ThermochemistrySelected(m_config.physics)) {
      fail("composition",
           "MHD_UNSUPPORTED_PHYSICS: mhd_nonideal.coefficient_provider=table with a Part-2 "
           "thermochemistry backend needs the run's gas composition before the first timestep "
           "candidate; no rank holds a composition sidecar (no default mu is assumed)");
    }
    return;
  }
  if (rows != 0U && !sidecar.enabled()) {
    fail("composition", "composition is active on another rank but this rank's " +
                            std::to_string(rows) + " gas rows carry no composition sidecar");
  }
  if (!sidecar.enabled()) return;  // zero-row rank
  if (sidecar.rowCount() != rows) {
    fail("composition", "the composition sidecar is not aligned with the gas rows");
  }
  // A legacy (no Part-2 model) configuration has no layout to compare with;
  // the runtime refuses that combination before the bridge is entered.
  if (closure.kind() != physics::CompositionParticleClosureKind::kReferenceNoComposition &&
      !closure.matchesLayout(sidecar.descriptor())) {
    fail("composition", "the composition sidecar layout does not match the configured "
                        "thermochemistry layout");
  }
}

void MhdRuntimeBridge::prepareCompositionMode(const core::SimulationState& state) {
  const std::uint64_t local = state.gas_composition.enabled() ? 1U : 0U;
  const std::uint64_t active = m_transport.size() > 1 ? m_mpi.allreduceMaxUint64(local) : local;
  applyCompositionMode(active != 0U, &state);
}

void MhdRuntimeBridge::setCompositionTransport(bool enabled) { applyCompositionMode(enabled, nullptr); }

void MhdRuntimeBridge::applyCompositionMode(bool enabled, const core::SimulationState* state) {
  // Corrective pass 04 (A03-04) refused table coefficients with an active
  // composition because T was sampled with the Part-1 reference mu. Pass 19
  // (M07-09) routes the single composition particle closure into the
  // coefficient sampling instead. The closure is built from the
  // configuration, so the verdict and the stepper layout (halo values per
  // cell) are identical on every rank (the flag itself is collective).
  const bool changed = !m_composition_mode_prepared || enabled != m_composition_transport;
  CompositionModeCandidate candidate;
  std::unique_ptr<EquilibriumClosure> equilibrium;
  std::exception_ptr failure;
  try {
    if (changed) {
      double model_mu_proton_masses = hydro::k_part1_reference_mean_molecular_weight;
      equilibrium.reset();
      if (enabled) {
        if (m_governor != nullptr) {
          std::uint64_t lease_bytes = k_composition_mode_lease_bytes;
          // The equilibrium closure loads the UV background table below. A
          // TREECOOL row is at least 14 bytes and retains at most 10 times
          // that (64 B, vector growth included).
          if (m_temperature_dependent_coefficients &&
              m_config.physics.thermochemistry_backend ==
                  core::ThermochemistryBackendMode::kEquilibriumPrimordial &&
              m_config.physics.uv_background_model == core::UvBackgroundModel::kTreecoolTable) {
            std::error_code error;
            const std::uintmax_t file = std::filesystem::file_size(m_config.physics.uv_background_table_path, error);
            if (!error) lease_bytes += 10U * static_cast<std::uint64_t>(file);  // a missing file fails in the loader
          }
          candidate.lease = m_governor->reserve(core::MemoryClass::kPersistentCache,
                                                lease_bytes,
                                                "mhd_runtime.composition_mode");
          candidate.lease.commit();
        }
        candidate.closure = physics::CompositionParticleClosure::makeFromConfig(m_config.physics);
        if (m_temperature_dependent_coefficients) {
          switch (candidate.closure.kind()) {
            case physics::CompositionParticleClosureKind::kStoredSpecies:
              candidate.lane = true;  // cell-local, stage-consistent mu through the stepper lanes
              break;
            case physics::CompositionParticleClosureKind::kAnalyticConstant:
              // One model constant for every cell: the same mu the analytic
              // thermochemistry commit writes into the mu cache.
              model_mu_proton_masses = candidate.closure.constantMeanMolecularWeightAmu() *
                  (1.66053906660e-24 / 1.67262192369e-24);
              break;
            case physics::CompositionParticleClosureKind::kUnsupported:
              if (m_config.physics.thermochemistry_backend ==
                  core::ThermochemistryBackendMode::kEquilibriumPrimordial) {
                // MHD-21B: species are not stored, so mu follows the stage
                // thermal state through the chemistry solver.
                physics::BaryonicDataProducts data = physics::loadBaryonicDataProducts(m_config.physics);
                physics::ThermochemistryOperatorConfig config =
                    physics::makeThermochemistryOperatorConfig(m_config, m_units, data);
                auto solver = std::make_unique<physics::ThermochemistrySolver>(config.solver);
                equilibrium = std::make_unique<EquilibriumClosure>(EquilibriumClosure{
                    std::move(data), std::move(config), std::move(solver),
                    physics::CompositionLayout::make(
                        physics::compositionLayoutRequestFromConfig(m_config.physics))});
                candidate.lane = true;
                break;
              }
              fail("admission",
                   "MHD_UNSUPPORTED_PHYSICS: mhd_nonideal.coefficient_provider=table with an active gas "
                   "composition requires a stage-consistent particle closure: " +
                       candidate.closure.refusal());
            case physics::CompositionParticleClosureKind::kReferenceNoComposition:
              fail("admission",
                   "MHD_UNSUPPORTED_PHYSICS: composition transport requested but the configuration "
                   "selects no Part-2 composition model");
          }
        }
      }
      std::uint64_t retained = candidate.closure.ownedCapacityBytes();
      if (equilibrium != nullptr) {
        retained += sizeof(EquilibriumClosure) + sizeof(physics::ThermochemistrySolver) +
            equilibrium->layout.lanes().capacity() * sizeof(physics::CompositionLane);
        if (equilibrium->data.uv_background != nullptr) {
          retained += equilibrium->data.uv_background->ownedCapacityBytes();
        }
      }
      if (m_rate != nullptr && m_rate->properties().mean_molecular_weight != model_mu_proton_masses) {
        mhd::MhdPhysicalPropertyModel properties = m_rate->properties();
        properties.mean_molecular_weight = model_mu_proton_masses;
        candidate.rate = std::make_unique<mhd::MhdNonIdealRateOperator>(
            m_provider.get(), properties, m_policy.stiffness, m_config.mhd.nonideal.ohmic_enabled,
            m_config.mhd.nonideal.hall_enabled, m_config.mhd.nonideal.ambipolar_enabled);
        retained += sizeof(mhd::MhdNonIdealRateOperator);
      }
      if (candidate.lease.valid()) {
        if (retained > candidate.lease.bytes()) {
          fail("composition", "composition closure storage exceeds its admitted bound");
        }
        candidate.lease.shrinkTo(std::max<std::uint64_t>(retained, 1U));
      }
    }
    if (state != nullptr) {
      requireCompositionRows(*state, enabled, changed ? candidate.closure : m_closure);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  // Every rank learns the verdict before any bind, exchange or publication.
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composition mode preparation");
  if (!changed) return;
  // Publication: moves and frees only.
  const bool rebind = enabled != m_composition_transport || candidate.lane != m_closure_lane;
  if (candidate.rate != nullptr) m_rate = std::move(candidate.rate);
  m_closure = std::move(candidate.closure);               // frees the old weights ...
  m_closure_reservation = std::move(candidate.lease);     // ... then their lease
  m_composition_transport = enabled;
  m_closure_lane = candidate.lane;
  m_equilibrium = std::move(equilibrium);
  m_composition_mode_prepared = true;
  if (!rebind) return;
  // Re-admission with (or without) the face-mass / closure lanes at the next bind.
  m_stepper.reset();
  releaseCompositionBindings();
  releaseAcceptedMass();
}

void MhdRuntimeBridge::releaseCompositionBindings() noexcept {
  std::vector<std::vector<mhd::MhdBoundaryFaceNeighbour>>().swap(m_face_neighbours);
  std::vector<RemoteCellIdentity>().swap(m_remote_cells);
  m_composition_reservation.release();
}

void MhdRuntimeBridge::releaseAcceptedMass() noexcept {
  std::vector<double>().swap(m_accepted_mass);
  m_accepted_mass_reservation.release();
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
      // Pass 18C1 (R18-01): commit() is fallible; it belongs to the local
      // stage BEFORE the agreement, never between the agreement and the
      // directory allgather (a local throw there would leave peers inside
      // the collective).
      directory_reservation.commit();
      row_map_reservation.commit();
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD directory and row-map admission");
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
    // Pass 20A: exact table capacity, as admitted (sizeof(LocalPatch) each).
    if (m_patches.capacity() != local.size()) {
      std::vector<LocalPatch>().swap(m_patches);
      m_patches.reserve(local.size());
    }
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
    // Pass 20A (R20-02): the replacement maps are abandoned with their lease.
    std::vector<LocalPatch>().swap(m_patches);
    m_remote.clear();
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
  std::uint64_t import_table_count = 0U;  // pass 09: IC table extent (coverage proof)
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
      // Pass 09 (M07-04): metadata-only probe (no O(P) allocation), then ONE
      // admission of the reader's complete local live set BEFORE any read:
      // patch_id scan staging (<= 8 MiB), per-wanted ordering / row / offset
      // scratch, the candidate records and face lanes of THIS rank's leaves.
      const io::MhdFaceFluxIcProbe probe = io::probeMhdFaceFluxInitialConditions(io.initial_field_path);
      if (m_governor != nullptr) {
        std::uint64_t local_faces = 0U;
        for (const LocalPatch& patch : m_patches) {
          local_faces = core::checkedMemoryBytesAdd(local_faces, patch.geometry.faceCountTotal(),
                                                    "MHD IC local faces");
        }
        const std::uint64_t staging = std::min<std::uint64_t>(
            io::k_mhd_restart_chunk_bytes, checkedBytesMultiply(probe.patch_count, sizeof(std::uint64_t),
                                                                "MHD IC id staging"));
        const std::uint64_t per_wanted = sizeof(std::pair<std::uint64_t, std::size_t>) +
            sizeof(std::uint64_t) + 3U * sizeof(std::uint64_t) + sizeof(core::MagneticFacePatchRecord) +
            sizeof(io::MhdIcExpectedPatch);
        seed_table_reservation = m_governor->reserve(
            core::MemoryClass::kScratchArena,
            core::checkedMemoryBytesAdd(
                core::checkedMemoryBytesAdd(staging,
                                            checkedBytesMultiply(m_patches.size(), per_wanted,
                                                                 "MHD IC row scratch"),
                                            "MHD IC bytes"),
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
      std::vector<io::MhdIcExpectedPatch> wanted;
      wanted.reserve(m_patches.size());
      for (const LocalPatch& patch : m_patches) {
        io::MhdIcExpectedPatch e{};
        e.patch_id = patch.patch_id;
        e.geometry_generation = patch.geometry_generation;
        e.level = patch.level;
        e.cells = {static_cast<std::uint32_t>(patch.geometry.nx),
                   static_cast<std::uint32_t>(patch.geometry.ny),
                   static_cast<std::uint32_t>(patch.geometry.nz)};
        e.origin_comoving = {patch.geometry.origin_x_comoving, patch.geometry.origin_y_comoving,
                             patch.geometry.origin_z_comoving};
        e.width_comoving = {patch.geometry.dx_comoving, patch.geometry.dy_comoving,
                            patch.geometry.dz_comoving};
        wanted.push_back(e);
      }
      std::uint64_t table_count = 0U;
      const core::MagneticFaceSoa imported = io::readMhdFaceFluxInitialConditions(
          io.initial_field_path, expected, wanted, /*reference_field=*/-1.0, &table_count);
      import_table_count = table_count;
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
  // Pass 09 (M07-05): GLOBAL expected-patch coverage of an imported field.
  // Every rank found each of its leaves exactly once (reader); the sum of
  // wanted leaves must equal the table extent, so the table holds exactly the
  // leaf set (no extra, missing or duplicated rows anywhere).
  if (io.initial_field_seed == core::MhdInitialFieldSeedConfigMode::kImportedFaceFlux) {
    const std::uint64_t wanted_total =
        m_transport.size() > 1 ? m_mpi.allreduceSumUint64(m_patches.size()) : m_patches.size();
    const std::uint64_t table_max =
        m_transport.size() > 1 ? m_mpi.allreduceMaxUint64(import_table_count) : import_table_count;
    const std::uint64_t table_min_complement = m_transport.size() > 1
        ? m_mpi.allreduceMaxUint64(m_patches.empty() ? 0U : ~import_table_count)
        : (m_patches.empty() ? 0U : ~import_table_count);
    if (wanted_total != table_max ||
        (table_min_complement != 0U && ~table_min_complement != table_max)) {
      fail("initial conditions",
           "imported magnetic IC patch table does not cover exactly the global leaf set (" +
               std::to_string(table_max) + " table rows, " + std::to_string(wanted_total) +
               " leaves)");
    }
  }
  const std::uint64_t new_owned = static_cast<std::uint64_t>(
      (storage.face_flux_x_comoving.capacity() + storage.face_flux_y_comoving.capacity() +
       storage.face_flux_z_comoving.capacity()) * sizeof(double) +
      storage.patches.capacity() * sizeof(core::MagneticFacePatchRecord));
  const std::uint64_t replaced = static_cast<std::uint64_t>(
      (state.magnetic_faces.face_flux_x_comoving.capacity() +
       state.magnetic_faces.face_flux_y_comoving.capacity() +
       state.magnetic_faces.face_flux_z_comoving.capacity()) * sizeof(double) +
      state.magnetic_faces.patches.capacity() * sizeof(core::MagneticFacePatchRecord));
  // Pass 09 (M07-05): TRANSACTIONAL installation. The candidate is installed,
  // the hierarchy is bound and the strict shared-face / coarse-face authority
  // and the normative run-wide divergence are proved COLLECTIVELY; on any
  // failure on any rank every rank restores its previous (empty) magnetic
  // state and the governor baseline before the exception propagates, so no
  // partially valid field is ever published.
  core::MagneticFaceSoa previous = std::move(state.magnetic_faces);
  state.magnetic_faces = std::move(storage);  // nothrow move of the vectors
  std::exception_ptr acceptance_failure;
  try {
    acceptMagnetizedRegrid(state, domain);  // bind + shared faces + normative divergence
  } catch (...) {
    acceptance_failure = std::current_exception();
  }
  if (acceptance_failure != nullptr) {
    m_stepper.reset();
    state.magnetic_faces = std::move(previous);
    std::rethrow_exception(acceptance_failure);  // already agreed on every rank
  }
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
  // Pass 20A (R20-01): the composition mode is agreed before the first bind,
  // stepper admission, forecast or update of this state.
  prepareCompositionMode(state);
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
  std::uint64_t fingerprint = 0U;
  std::exception_ptr failure;
  try {
    if (!state.patches.isConsistent()) fail("binding", "inconsistent patch lanes");
    fingerprint = topologyFingerprint(state);
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD hierarchy fingerprint");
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
  // Gas staging belongs to the old LocalPatch table until buildDirectory
  // has replaced that table.
  buildDirectory(state, domain);
  m_staging_reservation.release();
  failure = nullptr;
  try {
    bindFaces(state);
    // Gas staging (kPhaseResident): the comoving conserved lanes per local
    // cell (six, seven with the dual-energy tracer), admitted BEFORE
    // allocation.
    std::uint64_t staging = 0U;
    for (const LocalPatch& patch : m_patches) {
      staging += gasStagingLanes() * mhd::mhdAlignedLaneBytes(patch.geometry.cellCount());
    }
    if (m_governor != nullptr && staging != 0U) {
      m_staging_reservation =
          m_governor->reserve(core::MemoryClass::kPhaseResident, staging, "mhd_runtime.gas_staging");
    }
    for (LocalPatch& patch : m_patches) {
      patch.gas.resize(patch.geometry.cellCount(), dualEnergy());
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
    stepper_config.particle_closure_lane = m_closure_lane;  // pass 19
    // The ISM regime tag gates the closure (as in hydro) whenever the run has
    // composition; without it the closure owns every cell and needs no lane.
    stepper_config.eos_gate_lane =
        m_policy.thermodynamic_closure != nullptr && m_composition_transport;
    // MHD-21A: run the kernels on patch tiles when whole-patch scratch exceeds
    // the MP02 limit or the governor refuses it.
    stepper_config.tiled_execution = true;
    if (dualEnergy()) {
      stepper_config.dual_energy = mhd::MhdDualEnergyThresholds{
          m_config.mhd.dual_energy_eta, m_config.mhd.dual_energy_neighbor_eta,
          m_config.mhd.dual_energy == core::MhdDualEnergyConfigMode::kEntropyShockV1};
    }
    m_stepper = std::make_unique<mhd::MhdLevelStepper>(m_policy, m_level_domain, std::move(bindings),
                                                       m_remote, stepper_config);
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD hierarchy topology");
  // The stepper's own digest of its global directory must agree on every rank
  // (it includes the owner ranks the bridge assigned).
  agreeHierarchyValue(m_stepper->directoryDigest(), "stepper directory digest");
  mhd::MhdResourceLimits limits{};
  failure = nullptr;
  try {
    limits.scratch_bytes_per_active_cell =
        m_config.mhd.performance.mhd_scratch_max_bytes_per_active_cell;
    limits.comm_budget_bytes_per_rank = m_config.mhd.performance.mhd_comm_budget_mib_per_rank * k_mib;
    limits.comm_max_bytes_per_rank = m_config.mhd.performance.mhd_comm_max_mib_per_rank * k_mib;
    limits.io_chunk_bytes_per_rank = m_config.mhd.performance.mhd_io_chunk_mib_per_rank * k_mib;
    limits.active_batch_target_patches =
        static_cast<std::uint32_t>(m_config.mhd.performance.active_batch_target_patches);
    // The gas image is counted in MP02 and leased by the bridge.
    for (const LocalPatch& patch : m_patches) {
      const auto bytes = core::checkedMemoryBytesMultiply(
          gasStagingLanes(), mhd::mhdAlignedLaneBytes(patch.geometry.cellCount()),
          "MHD bridge gas staging");
      limits.external_phase_resident_bytes = core::checkedMemoryBytesAdd(
          limits.external_phase_resident_bytes, bytes, "MHD bridge gas staging");
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD memory admission input");
  if (m_governor != nullptr) m_stepper->admitMemory(*m_governor, advanceOptions(), limits);
  if (dualEnergy() && m_config.mhd.nonideal.enabled && m_stepper->levelCount() > 1 &&
      !m_warned_unqualified && m_transport.rank() == 0) {
    m_warned_unqualified = true;
    std::cerr << "WARNING: unqualified run: mhd.dual_energy="
              << core::mhdDualEnergyConfigModeToString(m_config.mhd.dual_energy)
              << " with non-ideal MHD and AMR is not yet qualified (order B11)\n";
  }
  if (m_composition_transport) {
    resolveCompositionNeighbours(state);
  } else {
    releaseCompositionBindings();
  }
  m_fingerprint = fingerprint;
  m_bound_domain = domain;
  m_has_bound_domain = true;
  m_bound_face_data = state.magnetic_faces.face_flux_x_comoving.data();
  m_bound_identity_generation = state.gas_cell_identity.generation();
}

mhd::MhdLevelAdvanceOptions MhdRuntimeBridge::loadAttempt(const core::SimulationState& state,
                                                          double scale_factor,
                                                          PublicationPlan* publication) {
  mhd::MhdLevelAdvanceOptions options{};
  std::exception_ptr failure;
  try {
    if (publication != nullptr && m_composition_transport && m_attempt_hooks == nullptr) {
      fail("composition", "composition transport is active but no private composition owner was supplied");
    }
    for (LocalPatch& patch : m_patches) {
      mhd::MhdAdapterPatchBinding adapter{patch.patch_id, patch.geometry_generation, patch.level,
                                          patch.geometry};
      const mhd::MhdFaceFluxView view =
          mhd::makeMagneticFaceView(state.magnetic_faces, adapter, patch.face_record);
      mhd::loadMhdGasFromState(state, patch.geometry, patch.rows, view, scale_factor, patch.gas,
                               m_policy.gamma_adiabatic);
    }
    options = attemptOptions(state, publication);
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD gas staging load");
  return options;
}

double MhdRuntimeBridge::stableTimeStep(core::SimulationState& state,
                                        const core::IntegratorState& integrator,
                                        const MhdDomainSpec& domain, bool cosmological) {
  ensureMagneticState(state, integrator, domain);
  const double a = integrator.current_scale_factor > 0.0 ? integrator.current_scale_factor : 1.0;
  const mhd::MhdLevelAdvanceOptions options = loadAttempt(state, a, nullptr);
  mhd::MhdStageContext interval{};
  interval.time_code = integrator.current_time_code;
  interval.scale_factor = a;
  interval.scale_factor_end = a;
  interval.comoving_coordinates = cosmological;
  try {
    return m_stepper->estimateStableTimeStep(interval, options);
  } catch (const mhd::MhdError& error) {
    throw core::StageTransactionRejected(rejectionKindFor(error.code()),
                                         std::string("MHD timestep candidate: ") + error.what());
  }
}

void MhdRuntimeBridge::advance(core::StepContext& context, const MhdDomainSpec& domain,
                               double temperature_k_per_internal_energy_code,
                               const CompositionAttemptHooks* composition) {
  core::SimulationState& state = context.state;
  // Pass 19: the private composition of THIS call (reset on every exit).
  struct AttemptScope {
    MhdRuntimeBridge& bridge;
    ~AttemptScope() {
      bridge.m_attempt_hooks = nullptr;
      bridge.m_attempt_open = false;
      bridge.m_attempt_prepared = false;
    }
  } attempt_scope{*this};
  m_attempt_prepared = false;
  ensureMagneticState(state, context.integrator_state, domain);
  // Pass 20A: the mode is the agreed one of THIS state; a rank without a
  // complete owner is refused by the vote of loadAttempt().
  m_attempt_hooks = m_composition_transport && composition != nullptr && composition->prepare &&
          composition->commit
      ? composition
      : nullptr;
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
  PublicationPlan publication{};
  publication.scale_factor_end = interval.scale_factor_end;
  publication.refresh.adiabatic_index = m_policy.gamma_adiabatic;
  publication.refresh.density_floor_code = 0.0;
  publication.refresh.pressure_floor_code = 0.0;
  publication.refresh.scale_factor = interval.scale_factor_end;
  publication.refresh.redshift = 1.0 / interval.scale_factor_end - 1.0;
  publication.refresh.closure = m_policy.thermodynamic_closure;
  publication.refresh.temperature_k_per_internal_energy_code = temperature_k_per_internal_energy_code;
  const mhd::MhdLevelAdvanceOptions options =
      loadAttempt(state, interval.scale_factor, &publication);
  ++m_telemetry.attempted_intervals;
  try {
    m_last = m_stepper->advance(interval, options);
  } catch (const mhd::MhdError& error) {
    m_telemetry.communication_peak_bytes = std::max(m_telemetry.communication_peak_bytes,
        m_stepper->attemptedCommunicationPeakBytes());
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
  // Accepted on every rank, and every fallible step was agreed before the
  // acceptance: nothing below can fail, vote or allocate.
  publishAcceptedInterval(state, publication);
  if (dualEnergy() && context.profiler_session != nullptr) {
    try {
      core::CounterRegistry& counters = context.profiler_session->counters();
      // IEEE-754 bit patterns, as for the divergence counters.
      const mhd::MhdDualEnergyLedger& ledger = m_last.dual_energy;
      const auto record = [&counters](const char* name, double value) {
        counters.setCount(name, std::bit_cast<std::uint64_t>(value));
      };
      record("mhd_dual_energy_signed_kinetic_bits", ledger.signed_kinetic_dominated);
      record("mhd_dual_energy_absolute_kinetic_bits", ledger.absolute_kinetic_dominated);
      record("mhd_dual_energy_signed_magnetic_bits", ledger.signed_magnetic_dominated);
      record("mhd_dual_energy_absolute_magnetic_bits", ledger.absolute_magnetic_dominated);
      counters.addCount("mhd_dual_energy_entropy_cell_selections", ledger.entropy_cells);
    } catch (...) {
      context.profiler_session->noteDroppedEvent();
    }
  }
}

void MhdRuntimeBridge::preparePublication(const core::SimulationState& state, PublicationPlan& plan) {
  plan.ready = false;
  // Pass 04 (M03-12): physical-boundary budget of this interval.
  // Lane 0 is mass, lane 4 the ideal TOTAL (gas + magnetic) energy flux of
  // the HLLD/HLLE face solver. Gas: the record integral I = sum_stage w F / a updates a cell by
  // -/+ I / dx, so the comoving amount leaving through a face is +/- I * A
  // (upper side positive outward, lower side negative). Non-ideal Poynting
  // energy uses the same convention with the energy-record integral.
  // Rank-local sums are reduced collectively (zero-patch ranks contribute 0).
  std::array<double, 3> boundary{0.0, 0.0, 0.0};
  std::exception_ptr failure;
  try {
    if (m_composition_transport && !m_attempt_prepared) {
      fail("composition", "candidate interval has no prepared private composition");
    }
    if (advanceOptions().produce_boundary_flux_integrals) {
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
    // Every published row (all patches) from exactly the values that will be
    // written, against the candidate faces.
    for (LocalPatch& patch : m_patches) {
      mhd::MhdAdapterPatchBinding adapter{patch.patch_id, patch.geometry_generation, patch.level,
                                          patch.geometry};
      patch.accepted_faces = mhd::makeMagneticFaceView(state.magnetic_faces, adapter, patch.face_record);
      // The view's geometry must outlive this scope (the adapter does not).
      patch.accepted_faces.geometry = &patch.geometry;
      mhd::validateMhdGasPublication(state, patch.geometry, patch.rows, patch.gas,
                                     patch.accepted_faces, plan.scale_factor_end,
                                     m_policy.gamma_adiabatic);
    }
    if (state.gas_cells.temperature_code.size() != state.gas_cells.internal_energy_code.size() ||
        state.gas_cells.sound_speed_code.size() != state.gas_cells.internal_energy_code.size()) {
      fail("publication", "derived gas lanes are not aligned with the gas rows");
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD accepted-state publication preparation");
  if (m_transport.size() > 1) {
    m_transport.allreduceSumDoubles(std::span<double>(boundary.data(), boundary.size()));
  }
  plan.boundary = boundary;
  // Pass 11 (M10-08): REF G03 normative accepted-state divergence, computed
  // collectively on the candidate faces BEFORE the acceptance. Because
  // B_ref A_ref >= max_run |Phi| >= the patch maximum used by the stepper's
  // local guard, r_normative <= r_guard cell by cell; enforcing the SAME
  // tolerance here therefore cannot reject an interval the guard accepted
  // except for non-finite/overflowing states. Pass 20A: the refusal rejects
  // the attempt, so faces, gas and composition stay those of the last
  // accepted interval (before, the stepper had already kept the new faces).
  plan.normative = globalNormativeDivergence(state);
  if (!plan.normative.within(m_policy.divergence_tolerance)) {
    // Identical verdict on every rank (reduced inputs).
    std::ostringstream stream;
    stream << "MHD_RUNTIME (divergence): candidate MHD interval violates the normative divergence "
              "contract (max "
           << plan.normative.max_normalized << ", non-finite cells " << plan.normative.nonfinite
           << ", tolerance " << m_policy.divergence_tolerance << ", B_ref " << plan.normative.b_ref << ")";
    mhd::MhdFailureContext context{};
    context.owner = "mhd_runtime";
    context.detail = stream.str();
    context.rank = m_transport.rank();
    throw mhd::MhdError(mhd::MhdErrorCode::kDivergenceContract, std::move(context));
  }
  plan.ready = true;
}

void MhdRuntimeBridge::publishAcceptedInterval(core::SimulationState& state,
                                               const PublicationPlan& plan) noexcept {
  if (!plan.ready) std::terminate();  // contract: acceptance requires the agreed preparation
  for (const LocalPatch& patch : m_patches) {
    mhd::publishValidatedMhdGas(state, patch.geometry, patch.rows, patch.gas, patch.accepted_faces,
                                plan.scale_factor_end, m_policy.gamma_adiabatic);
  }
  // Pass 19 (M07-10): the composition prepared INSIDE the accepted attempt
  // (validated against exactly the mass just stored) is committed here,
  // noexcept, and the derived mu cache is re-derived from the committed
  // lanes before the temperature refresh reads it (no stale mu).
  if (m_composition_transport) {
    m_attempt_hooks->commit();
    m_attempt_prepared = false;
    refreshMeanMolecularWeightCache(state);
  }
  for (const LocalPatch& patch : m_patches) {
    const double volume = patch.geometry.dx_comoving * patch.geometry.dy_comoving *
        patch.geometry.dz_comoving;
    for (const std::uint32_t row : patch.rows) {
      if (m_relaxation) {
        m_relaxation(state, row, volume);
      }
      (void)hydro::refreshGasThermodynamicCell(state, row, plan.refresh);
    }
  }
  // Pass 11 (M10-08): the persisted/published accepted-state divergence is
  // the REF-normative global maximum (rank-agreed), not the patch-local guard.
  const mhd::MhdNormativeDivergence& normative = plan.normative;
  state.magnetic_faces.divergence_max_normalized = normative.max_normalized;
  m_telemetry.boundary_mass_out_comoving += plan.boundary[0];
  m_telemetry.boundary_gas_energy_out_comoving += plan.boundary[1];
  m_telemetry.boundary_poynting_energy_out_comoving += plan.boundary[2];
  m_telemetry.last_boundary_mass_out_comoving = plan.boundary[0];
  m_telemetry.last_boundary_energy_out_comoving = plan.boundary[1] + plan.boundary[2];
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
  m_telemetry.divergence_max_normalized = normative.max_normalized;
  m_telemetry.divergence_rms_normalized = normative.rms();
  m_telemetry.divergence_cells = normative.cells;
  m_telemetry.divergence_nonfinite_cells = normative.nonfinite;
  m_telemetry.divergence_reference_field = normative.b_ref;
  m_telemetry.divergence_run_max_normalized =
      std::max(m_telemetry.divergence_run_max_normalized, normative.max_normalized);
  m_telemetry.local_guard_divergence_max = m_last.divergence_max_normalized;
  m_telemetry.last_dt_accepted_code = m_last.dt_accepted_code;
  m_telemetry.last_magnetic_energy = m_last.budget_end.energy_magnetic;
  m_telemetry.last_total_energy = m_last.budget_end.energy_total;
  if (dualEnergy()) {
    recordDualEnergyLedger(state);
  }
}

// Cumulative dual-energy ledger (contract v01): a run-level module sidecar, so
// it restarts with the run. Every value is rank-global. An allocation failure
// here terminates: the interval is already accepted.
void MhdRuntimeBridge::recordDualEnergyLedger(core::SimulationState& state) noexcept {
  constexpr std::string_view k_module = "mhd_dual_energy_ledger";
  const core::ModuleSidecarBlock* previous = state.sidecars.find(k_module);
  std::string text;
  if (previous != nullptr) {
    text.assign(reinterpret_cast<const char*>(previous->payload.data()), previous->payload.size());
  }
  const auto before = [&text](std::string_view key) {
    const std::string tag = "\n" + std::string(key) + "=";
    const std::size_t at = text.find(tag);
    return at == std::string::npos ? 0.0 : std::stod(text.substr(at + tag.size()));
  };
  const mhd::MhdDualEnergyLedger& step = m_last.dual_energy;
  const double signed_kinetic = before("signed_kinetic_dominated") + step.signed_kinetic_dominated;
  const double absolute_kinetic =
      before("absolute_kinetic_dominated") + step.absolute_kinetic_dominated;
  const double signed_magnetic =
      before("signed_magnetic_dominated") + step.signed_magnetic_dominated;
  const double absolute_magnetic =
      before("absolute_magnetic_dominated") + step.absolute_magnetic_dominated;
  const double cells = before("entropy_cell_selections") + static_cast<double>(step.entropy_cells);
  // Raw G04 change of the accepted intervals, then the same without what the
  // selection booked.
  const double raw = before("energy_change_raw") +
      (m_last.budget_end.energy_total - m_last.budget_begin.energy_total);
  const double total = m_last.budget_end.energy_total;
  const double thermal = m_last.budget_end.energy_thermal;
  const bool unqualified = m_config.mhd.nonideal.enabled && m_stepper->levelCount() > 1;
  std::ostringstream stream;
  stream.precision(17);
  stream << "ledger=mhd_dual_energy_v1"
         << "\nunits=comoving_code_energy"
         << "\neta=" << m_config.mhd.dual_energy_eta
         << "\nneighbor_eta=" << m_config.mhd.dual_energy_neighbor_eta
         << "\nqualification="
         << (unqualified || before("unqualified") != 0.0
                 ? "unqualified_entropy_v1_nonideal_amr"
                 : "standard")
         << "\nunqualified=" << (unqualified || before("unqualified") != 0.0 ? 1 : 0)
         << "\nsigned_kinetic_dominated=" << signed_kinetic
         << "\nabsolute_kinetic_dominated=" << absolute_kinetic
         << "\nsigned_magnetic_dominated=" << signed_magnetic
         << "\nabsolute_magnetic_dominated=" << absolute_magnetic
         << "\nentropy_cell_selections=" << cells
         << "\nenergy_change_raw=" << raw
         << "\nenergy_change_closed=" << raw - signed_kinetic - signed_magnetic
         << "\nenergy_total=" << total
         << "\nenergy_thermal=" << thermal
         << "\nsigned_fraction_of_total=" << (signed_kinetic + signed_magnetic) / total
         << "\nabsolute_fraction_of_total=" << (absolute_kinetic + absolute_magnetic) / total
         << "\nsigned_fraction_of_thermal=" << (signed_kinetic + signed_magnetic) / thermal
         << "\nabsolute_fraction_of_thermal=" << (absolute_kinetic + absolute_magnetic) / thermal
         << '\n';
  const std::string updated = stream.str();
  core::ModuleSidecarBlock block;
  block.module_name = std::string(k_module);
  block.schema_version = 1U;
  block.payload.resize(updated.size());
  std::memcpy(block.payload.data(), updated.data(), updated.size());
  state.sidecars.upsert(std::move(block));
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

[[nodiscard]] std::uint64_t readWord(std::span<const std::uint8_t> bytes, std::size_t index) {
  std::uint64_t word = 0U;
  std::memcpy(&word, bytes.data() + index * sizeof(word), sizeof(word));
  return word;
}

}  // namespace

mhd::MhdLevelAdvanceOptions MhdRuntimeBridge::attemptOptions(const core::SimulationState& state,
                                                             PublicationPlan* publication) {
  mhd::MhdLevelAdvanceOptions options = advanceOptions();
  if (m_policy.thermodynamic_closure != nullptr && m_composition_transport) {
    options.eos_gate = [this, &state](std::size_t index, std::span<double> gate) {
      const LocalPatch& patch = m_patches.at(index);
      if (gate.size() != patch.rows.size()) {
        fail("eos_gate", "regime gate lane does not match the bound patch");
      }
      for (std::size_t cell = 0; cell < gate.size(); ++cell) {
        gate[cell] = hydro::ismRegimeAllowsEffectiveClosure(state, patch.rows[cell]) != 0U ? 1.0 : 0.0;
      }
    };
  }
  if (m_closure_lane) {
    options.particle_closure_start = [this, &state](std::size_t index, std::span<double> particle,
                                                    std::span<double> mass) {
      m_equilibrium_delta = {};  // every attempt restarts from M^n
      fillParticleClosure(state, index, {}, particle, mass);
    };
    if (m_equilibrium != nullptr) {
      options.particle_closure_inverse_mu = [this, &state](std::size_t index, std::size_t cell, double rho,
                                                           double pressure, double scale_factor) {
        return equilibriumInverseMu(state, index, cell, rho, pressure, scale_factor);
      };
    }
  }
  if (publication != nullptr) {
    if (m_composition_transport) {
      options.post_ideal_stage = [this, &state]() { runPostIdealComposition(state); };
    }
    options.pre_accept_stage = [this, &state, publication]() { preparePublication(state, *publication); };
  }
  return options;
}

void MhdRuntimeBridge::fillParticleClosure(const core::SimulationState& state, std::size_t index,
                                           std::span<const double> delta,
                                           std::span<double> particle,
                                           std::span<double> mass) const {
  const LocalPatch& patch = m_patches.at(index);
  const core::GasCompositionSidecar& sidecar = state.gas_composition;
  if (particle.size() != patch.rows.size() || mass.size() != patch.rows.size()) {
    fail("composition", "particle-closure lanes do not match the bound patch");
  }
  if (!sidecar.enabled() || !m_closure.matchesLayout(sidecar.descriptor())) {
    fail("composition",
         "particle closure: the composition sidecar is absent or does not match the configured layout");
  }
  if (m_equilibrium != nullptr) {
    // M_c only: P is set from the stage thermal state before it is sampled.
    const core::GasCompositionLayoutDescriptor& d = sidecar.descriptor();
    for (std::size_t cell = 0; cell < patch.rows.size(); ++cell) {
      const std::size_t row = patch.rows[cell];
      const auto lane = [&](std::size_t l) {
        return sidecar.value(l, row) + (delta.empty() ? 0.0 : delta[l * sidecar.rowCount() + row]);
      };
      double total = 0.0;
      for (std::uint32_t l = 0; l < d.element_lane_count; ++l) total += lane(d.element_lane_begin + l);
      for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) total += lane(d.dust_lane_begin + l);
      mass[cell] = total;
      particle[cell] = std::numeric_limits<double>::quiet_NaN();
    }
    return;
  }
  for (std::size_t cell = 0; cell < patch.rows.size(); ++cell) {
    const physics::CompositionParticleSample sample = m_closure.sample(sidecar, patch.rows[cell], delta);
    if (!sample.valid) {
      fail("composition", "particle closure undefined for gas row " + std::to_string(patch.rows[cell]) +
                              " (defect " + std::to_string(static_cast<unsigned>(sample.defect)) +
                              ": invalid lanes, tag, census, mass or particle content); no fallback mu");
    }
    particle[cell] = sample.particle_content_code;
    mass[cell] = sample.composition_mass_code;
  }
}

double MhdRuntimeBridge::equilibriumInverseMu(const core::SimulationState& state, std::size_t index,
                                              std::size_t cell, double rho_comoving,
                                              double pressure_comoving, double scale_factor) const {
  const core::GasCompositionSidecar& sidecar = state.gas_composition;
  const EquilibriumClosure& closure = *m_equilibrium;
  const physics::ThermochemistryOperatorConfig& config = closure.config;
  const std::size_t row = m_patches.at(index).rows.at(cell);
  const auto lane = [&](std::size_t l) {
    return sidecar.value(l, row) +
        (m_equilibrium_delta.empty() ? 0.0 : m_equilibrium_delta[l * sidecar.rowCount() + row]);
  };
  const core::GasCompositionLayoutDescriptor& d = sidecar.descriptor();
  double mass = 0.0;
  for (std::uint32_t l = 0; l < d.element_lane_count; ++l) mass += lane(d.element_lane_begin + l);
  for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) mass += lane(d.dust_lane_begin + l);
  physics::ThermochemistryCellInput input;
  const double frame = config.units.comoving ? 1.0 / (scale_factor * scale_factor * scale_factor) : 1.0;
  input.mass_density_cgs = rho_comoving * frame * config.units.density_code_to_cgs;
  const double u_code = pressure_comoving / ((config.solver.adiabatic_index - 1.0) * rho_comoving);
  input.specific_internal_energy_erg_g =
      u_code * config.units.velocity_code_to_cm_s * config.units.velocity_code_to_cm_s;
  input.redshift = config.solver.cosmological ? std::max(0.0, 1.0 / scale_factor - 1.0) : 0.0;
  for (std::size_t e = 0; e < physics::k_chemical_element_count; ++e) {
    input.gas_element_mass_fraction[e] =
        lane(closure.layout.elementLane(static_cast<physics::ChemicalElement>(e))) / mass;
  }
  if (!(mass > 0.0) || !(input.gas_element_mass_fraction[0] > 0.0)) {
    fail("composition", "equilibrium particle closure: gas row " + std::to_string(row) + " has no hydrogen");
  }
  const double mu = physics::equilibriumMeanMolecularWeightAmu(
      *closure.solver, config.solver.adiabatic_index, input, input.specific_internal_energy_erg_g);
  if (!std::isfinite(mu) || !(mu > 0.0)) {
    fail("composition", "equilibrium particle closure undefined for gas row " + std::to_string(row));
  }
  return 1.0 / mu;
}

void MhdRuntimeBridge::runPostIdealComposition(const core::SimulationState& state) {
  m_attempt_prepared = false;
  std::exception_ptr failure;
  try {
    if (m_attempt_hooks == nullptr) {
      fail("composition", "post-ideal composition stage without a private composition owner");
    }
    // Attempt-end gas mass per dense row, computed exactly as
    // storeMhdGasToState publishes it (rho_c * V); rows outside the bound
    // patches keep their stored mass. Admitted before the first allocation.
    const std::size_t rows = state.cells.size();
    if (m_accepted_mass.capacity() < rows) {
      const std::uint64_t bytes = core::checkedMemoryBytesMultiply(
          static_cast<std::uint64_t>(rows), sizeof(double), "MHD accepted composition mass");
      // Pass 20A (R20-02): the old buffer is freed before its lease, and the
      // replacement is admitted before it is allocated. A refusal leaves
      // neither, so the next attempt starts from an exact zero.
      releaseAcceptedMass();
      if (m_governor != nullptr) {
        m_accepted_mass_reservation = m_governor->reserve(
            core::MemoryClass::kPhaseResident, bytes, "mhd.composition_transport.accepted_mass");
        m_accepted_mass_reservation.commit();
      }
      m_accepted_mass.reserve(rows);
      if (m_governor != nullptr &&
          m_accepted_mass.capacity() * sizeof(double) > m_accepted_mass_reservation.bytes()) {
        fail("composition", "accepted-mass buffer exceeds its admitted capacity");
      }
    }
    m_accepted_mass.assign(state.cells.mass_code.begin(), state.cells.mass_code.end());
    for (const LocalPatch& patch : m_patches) {
      const double volume = patch.geometry.cellVolume();
      for (std::size_t cell = 0; cell < patch.rows.size(); ++cell) {
        m_accepted_mass.at(patch.rows[cell]) = patch.gas.loadGas(cell).rho_comoving * volume;
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD post-ideal composition mass");
  struct OpenScope {
    bool& open;
    ~OpenScope() { open = false; }
  } open_scope{m_attempt_open};
  m_attempt_open = true;
  const std::span<const double> delta = m_attempt_hooks->prepare(m_accepted_mass);  // collective
  m_attempt_open = false;
  failure = nullptr;
  try {
    if (m_closure_lane) {
      m_equilibrium_delta = delta;
      for (std::size_t index = 0; index < m_patches.size(); ++index) {
        const auto lanes = m_stepper->particleClosureLanes(index);
        fillParticleClosure(state, index, delta, lanes.first, lanes.second);
      }
    } else if (m_closure.kind() == physics::CompositionParticleClosureKind::kStoredSpecies) {
      // Pass 20A (R20-03): the publication re-derives mu and T of every row
      // from these lanes; a row without a closure is refused here instead of
      // being published with a reference mu.
      for (const LocalPatch& patch : m_patches) {
        for (const std::uint32_t row : patch.rows) {
          const physics::CompositionParticleSample sample =
              m_closure.sample(state.gas_composition, row, delta);
          if (!sample.valid) {
            fail("composition", "transported composition of gas row " + std::to_string(row) +
                                    " has no particle closure (defect " +
                                    std::to_string(static_cast<unsigned>(sample.defect)) + ")");
          }
        }
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD post-ideal particle closure");
  m_attempt_prepared = true;
}

void MhdRuntimeBridge::refreshMeanMolecularWeightCache(core::SimulationState& state) const noexcept {
  core::GasCompositionSidecar& sidecar = state.gas_composition;
  if (!sidecar.enabled() || !m_closure.matchesLayout(sidecar.descriptor())) {
    return;
  }
  // mean_molecular_weight is a DERIVED cache (amu; NaN = unknown). After
  // transport the committed lanes define it: stored-species closure M_c / P,
  // analytic model constant, otherwise unknown (equilibrium_primordial: the
  // next chemistry commit re-derives it; the refresh then uses the Part-1
  // reference convention instead of a stale value).
  for (const LocalPatch& patch : m_patches) {
    if (m_closure.refreshMeanMolecularWeight(sidecar, patch.rows)) continue;
    for (const std::uint32_t row : patch.rows) {
      if (row < sidecar.mean_molecular_weight.size()) {
        sidecar.mean_molecular_weight[row] = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }
}

void MhdRuntimeBridge::resolveCompositionNeighbours(const core::SimulationState& state) {
  releaseCompositionBindings();
  const int world = m_transport.size();
  const int me = m_transport.rank();
  // Pass 20A (R20-02): the wire image is transient and has its own lease
  // (declared before the buffers it covers); the retained caches keep only
  // their actual capacity.
  core::MemoryReservation wire_reservation{};
  std::vector<std::vector<std::uint8_t>> requests;
  std::exception_ptr failure;
  try {
    // Admission BEFORE allocation: one neighbour record per boundary face and
    // at most one remote identity per boundary face are retained.
    std::uint64_t faces = 0U;
    for (const LocalPatch& patch : m_patches) {
      const mhd::MhdPatchGeometry& g = patch.geometry;
      faces = core::checkedMemoryBytesAdd(
          faces, 2U * (static_cast<std::uint64_t>(g.ny) * g.nz + static_cast<std::uint64_t>(g.nx) * g.nz +
                       static_cast<std::uint64_t>(g.nx) * g.ny),
          "MHD composition neighbour faces");
    }
    const std::uint64_t bytes = core::checkedMemoryBytesAdd(
        checkedBytesMultiply(faces, sizeof(mhd::MhdBoundaryFaceNeighbour) + sizeof(RemoteCellIdentity),
                             "MHD composition neighbour bytes"),
        checkedBytesMultiply(m_patches.size(), sizeof(std::vector<mhd::MhdBoundaryFaceNeighbour>),
                             "MHD composition neighbour bytes"),
        "MHD composition neighbour bytes");
    // Wire words per boundary face: 2 requested + 1 answered for this rank's
    // own identities; a local cell is requested at most once per peer rank and
    // at most four finer faces touch one coarse face, so at most four times
    // (2 + 1) words arrive for / leave from it.
    const std::uint64_t wire_bytes = world <= 1
        ? 0U
        : core::checkedMemoryBytesAdd(
              checkedBytesMultiply(faces, 15U * sizeof(std::uint64_t), "MHD composition wire bytes"),
              checkedBytesMultiply(static_cast<std::uint64_t>(world),
                                   4U * sizeof(std::vector<std::uint8_t>),
                                   "MHD composition wire bytes"),
              "MHD composition wire bytes");
    if (m_governor != nullptr) {
      m_composition_reservation = m_governor->reserve(core::MemoryClass::kPersistentCache, bytes,
                                                      "mhd_runtime.composition_neighbours");
      m_composition_reservation.commit();
      if (wire_bytes != 0U) {
        wire_reservation = m_governor->reserve(core::MemoryClass::kCommunication, wire_bytes,
                                               "mhd_runtime.composition_neighbour_wire");
        wire_reservation.commit();
      }
    }
    requests.resize(static_cast<std::size_t>(world));
    m_face_neighbours.resize(m_patches.size());
    const auto isRemote = [me](const mhd::MhdBoundaryFaceNeighbour& n) {
      return (n.kind == mhd::MhdBoundaryFaceNeighbour::Kind::kSameLevel ||
              n.kind == mhd::MhdBoundaryFaceNeighbour::Kind::kCoarser) &&
          n.owner_rank != me;
    };
    std::size_t remote_faces = 0U;
    for (std::size_t index = 0; index < m_patches.size(); ++index) {
      const mhd::MhdPatchGeometry& g = m_patches[index].geometry;
      m_face_neighbours[index].reserve(2U * (g.ny * g.nz + g.nx * g.nz + g.nx * g.ny));
      m_stepper->boundaryFaceNeighbours(index, m_face_neighbours[index]);
      remote_faces += static_cast<std::size_t>(
          std::count_if(m_face_neighbours[index].begin(), m_face_neighbours[index].end(), isRemote));
    }
    m_remote_cells.reserve(remote_faces);
    for (const std::vector<mhd::MhdBoundaryFaceNeighbour>& neighbours : m_face_neighbours) {
      for (const mhd::MhdBoundaryFaceNeighbour& n : neighbours) {
        if (!isRemote(n)) continue;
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
    // Retained capacity = what was allocated; the unused bound is returned.
    std::uint64_t retained = m_face_neighbours.capacity() *
            sizeof(std::vector<mhd::MhdBoundaryFaceNeighbour>) +
        m_remote_cells.capacity() * sizeof(RemoteCellIdentity);
    for (const auto& neighbours : m_face_neighbours) {
      retained += neighbours.capacity() * sizeof(mhd::MhdBoundaryFaceNeighbour);
    }
    if (m_composition_reservation.valid()) {
      if (retained > m_composition_reservation.bytes()) {
        fail("composition", "neighbour caches exceed their admitted capacity");
      }
      m_composition_reservation.shrinkTo(std::max<std::uint64_t>(retained, 1U));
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
  std::vector<std::vector<std::uint8_t>> responses;
  failure = nullptr;
  try {
    responses.resize(static_cast<std::size_t>(world));
    for (std::size_t rank = 0; rank < inbound.size(); ++rank) {
      const auto bytes = inbound[rank];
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
      const auto bytes = answered[owner];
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

std::uint64_t MhdRuntimeBridge::activeCellCount() const noexcept {
  std::uint64_t cells = 0U;
  for (const LocalPatch& patch : m_patches) cells += patch.geometry.cellCount();
  return cells;
}

std::uint64_t MhdRuntimeBridge::compositionTransferStorageBytes(std::size_t lanes,
                                                                bool include_owner_map) const {
  using Accumulator = physics::CompositionFluxAccumulator;
  std::uint64_t faces = 0U;
  for (const LocalPatch& patch : m_patches) {
    faces = core::checkedMemoryBytesAdd(faces, patch.geometry.faceCountTotal(),
                                        "MHD composition transfer faces");
  }
  const std::uint64_t per_remote =
      Accumulator::remoteCellBytes(lanes) +
      (include_owner_map ? sizeof(std::pair<std::uint64_t, int>) : 0U);
  return core::checkedMemoryBytesAdd(
      checkedBytesMultiply(faces, Accumulator::recordBytes(), "MHD composition transfer records"),
      core::checkedMemoryBytesAdd(
          checkedBytesMultiply(m_remote_cells.size(), per_remote, "MHD composition remote donors"),
          Accumulator::laneScratchBytes(lanes), "MHD composition transfer bytes"),
      "MHD composition transfer bytes");
}

std::unique_ptr<physics::CompositionFluxAccumulator> MhdRuntimeBridge::buildCompositionTransfers(
    const core::SimulationState& state,
    std::vector<std::pair<std::uint64_t, int>>& remote_cell_owner, std::size_t stage) const {
  using Side = physics::CompositionFluxAccumulator::ResolvedSide;
  using Kind = mhd::MhdBoundaryFaceNeighbour::Kind;
  remote_cell_owner.clear();
  // Pass 19: only inside the post-ideal hook of an attempt (the stage face
  // mass integrals of that attempt are complete; nothing is published yet).
  if (!m_composition_transport || m_stepper == nullptr || !m_attempt_open) {
    fail("composition", "composition transfers requested outside the post-ideal attempt stage");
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
  std::optional<core::PreparedBaselineCommit> publication;
  if (governor != nullptr && layout.valid() && layout.committed()) {
    publication.emplace(governor->prepareBaselineTransfer(baseline, layout));
  }
  state.magnetic_faces = std::move(candidate);
  if (publication) publication->publish();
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

// ---------------------------------------------------------------------------
// Pass 09 (M07-01/M07-02): composite constrained magnetic regrid
// ---------------------------------------------------------------------------

namespace {

constexpr std::size_t k_no_local = static_cast<std::size_t>(-1);

struct CompositeLeaf {
  std::uint64_t patch_id = 0U;
  std::int32_t level = 0;
  std::array<std::int64_t, 3> origin{};
  std::array<std::int64_t, 3> cells{};
  std::int32_t owner = 0;
  std::size_t local = k_no_local;
  bool refining = false;
};

// Contact of leaf `x` (level == parent level or parent level + 1) with plane
// `plane` (= 2 axis + side) of `parent`, from OUTSIDE the parent. The overlap
// is returned in x's lattice for the two transverse axes (t1, t2).
struct PlaneContact {
  bool touches = false;
  std::array<std::int64_t, 2> lo{};
  std::array<std::int64_t, 2> hi{};
};

[[nodiscard]] PlaneContact planeContact(const CompositeLeaf& parent, std::size_t plane,
                                        const CompositeLeaf& x,
                                        const mhd::MhdLevelDomain& domain) {
  PlaneContact contact{};
  const std::int32_t shift = x.level - parent.level;
  if (shift < 0 || shift > 1 || x.level < domain.base_level) {
    return contact;
  }
  const std::size_t d = plane / 2U;
  const bool upper = (plane % 2U) == 1U;
  const std::int64_t f = std::int64_t{1} << shift;
  const std::int64_t pd = (upper ? parent.origin[d] + parent.cells[d] : parent.origin[d]) * f;
  const std::int64_t extent = domain.cells[d] << (x.level - domain.base_level);
  const bool periodic = domain.lower[d] == mhd::MhdBoundaryKind::kPeriodic &&
      domain.upper[d] == mhd::MhdBoundaryKind::kPeriodic;
  bool touches = false;
  if (upper) {
    touches = x.origin[d] == pd || (periodic && pd == extent && x.origin[d] == 0);
  } else {
    touches = x.origin[d] + x.cells[d] == pd ||
        (periodic && pd == 0 && x.origin[d] + x.cells[d] == extent);
  }
  if (!touches) {
    return contact;
  }
  for (std::size_t t = 0; t < 2U; ++t) {
    const std::size_t axis = (d + 1U + t) % 3U;
    contact.lo[t] = std::max(parent.origin[axis] * f, x.origin[axis]);
    contact.hi[t] = std::min((parent.origin[axis] + parent.cells[axis]) * f,
                             x.origin[axis] + x.cells[axis]);
    if (contact.lo[t] >= contact.hi[t]) {
      return contact;
    }
  }
  contact.touches = true;
  return contact;
}

[[nodiscard]] bool identicalPlaneRectangle(const CompositeLeaf& a, const CompositeLeaf& b,
                                           std::size_t plane) noexcept {
  const std::size_t d = plane / 2U;
  for (std::size_t t = 1U; t <= 2U; ++t) {
    const std::size_t axis = (d + t) % 3U;
    if (a.origin[axis] != b.origin[axis] || a.cells[axis] != b.cells[axis]) {
      return false;
    }
  }
  return true;
}

// Index of a face of a leaf with integer extents (spacing irrelevant).
[[nodiscard]] std::size_t latticeFaceIndex(const std::array<std::int64_t, 3>& cells,
                                           std::size_t axis,
                                           const std::array<std::int64_t, 3>& c) noexcept {
  const auto nx = static_cast<std::size_t>(cells[0]);
  const auto ny = static_cast<std::size_t>(cells[1]);
  const auto i = static_cast<std::size_t>(c[0]);
  const auto j = static_cast<std::size_t>(c[1]);
  const auto k = static_cast<std::size_t>(c[2]);
  if (axis == 0U) {
    return i + (nx + 1U) * (j + ny * k);
  }
  if (axis == 1U) {
    return i + nx * (j + (ny + 1U) * k);
  }
  return i + nx * (j + ny * k);
}

[[nodiscard]] std::span<const double> recordLane(const core::MagneticFaceSoa& soa,
                                                 std::size_t record, std::size_t axis) {
  const core::MagneticFacePatchRecord& r = soa.patches[record];
  const std::size_t nx = r.nx;
  const std::size_t ny = r.ny;
  const std::size_t nz = r.nz;
  if (axis == 0U) {
    return std::span<const double>(soa.face_flux_x_comoving)
        .subspan(r.flux_x_offset, (nx + 1U) * ny * nz);
  }
  if (axis == 1U) {
    return std::span<const double>(soa.face_flux_y_comoving)
        .subspan(r.flux_y_offset, nx * (ny + 1U) * nz);
  }
  return std::span<const double>(soa.face_flux_z_comoving)
      .subspan(r.flux_z_offset, nx * ny * (nz + 1U));
}

[[nodiscard]] std::uint64_t faceImageBytes(const mhd::MhdPatchGeometry& g) {
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesAdd(mhd::mhdAlignedLaneBytes(g.faceCountX()),
                                  mhd::mhdAlignedLaneBytes(g.faceCountY()), "MHD face image"),
      mhd::mhdAlignedLaneBytes(g.faceCountZ()), "MHD face image");
}


}  // namespace

void validateMagnetizedTopologyConservation(
    const core::SimulationState& before, const core::SimulationState& candidate,
    const parallel::MpiContext& mpi, double scale_factor, double relative_tolerance) {
  const auto inventory = [&](const core::SimulationState& state) {
    if (!state.cells.isConsistent() || !state.gas_cells.isConsistent() ||
        state.cells.size() != state.gas_cells.size() || !state.magnetic_faces.isConsistent()) {
      throw std::runtime_error("MHD topology inventory has inconsistent gas or magnetic lanes");
    }
    std::array<double, 2> result{};
    for (std::size_t row = 0U; row < state.cells.size(); ++row) {
      const auto mass = state.cells.mass_code[row];
      const auto vx = state.gas_cells.velocity_x_peculiar[row];
      const auto vy = state.gas_cells.velocity_y_peculiar[row];
      const auto vz = state.gas_cells.velocity_z_peculiar[row];
      result[0] += mass;
      result[1] += mass * (state.gas_cells.internal_energy_code[row] + 0.5 * (vx * vx + vy * vy + vz * vz));
    }
    for (std::size_t row = 0U; row < state.magnetic_faces.patches.size(); ++row) {
      const auto g = mhd::magneticPatchGeometry(state.magnetic_faces.patches[row]);
      const auto x = recordLane(state.magnetic_faces, row, 0U);
      const auto y = recordLane(state.magnetic_faces, row, 1U);
      const auto z = recordLane(state.magnetic_faces, row, 2U);
      const double volume_factor = g.dx_comoving * g.dy_comoving * g.dz_comoving / (2.0 * scale_factor);
      for (std::size_t k = 0U; k < g.nz; ++k) {
        for (std::size_t j = 0U; j < g.ny; ++j) {
          for (std::size_t i = 0U; i < g.nx; ++i) {
            const auto b = mhd::MhdStepOperator::cellFieldFromFaces(g, x, y, z, i, j, k);
            result[1] += volume_factor * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
          }
        }
      }
    }
    for (auto value : result) {
      if (!std::isfinite(value)) throw std::runtime_error("MHD topology inventory is non-finite");
    }
    return result;
  };
  std::array<double, 4> totals{};
  std::exception_ptr failure;
  try {
    if (!(scale_factor > 0.0) || !std::isfinite(scale_factor)) {
      throw std::runtime_error("MHD topology inventory scale factor is invalid");
    }
    const auto old = inventory(before);
    const auto next = inventory(candidate);
    totals = {old[0], old[1], next[0], next[1]};
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "MHD topology inventory preparation");
  mpi.allreduceSumDoublesInPlace(totals);
  for (std::size_t n = 0U; n < 2U; ++n) {
    if (!std::isfinite(totals[n]) || !std::isfinite(totals[n + 2U]) ||
        std::abs(totals[n + 2U] - totals[n]) >
            relative_tolerance * std::max(std::abs(totals[n]), std::numeric_limits<double>::min())) {
      fail("topology acceptance", "candidate violates the global mass or total energy tolerance");
    }
  }
}

mhd::MhdNormativeDivergence MhdRuntimeBridge::globalNormativeDivergence(
    const core::SimulationState& state) {
  const double b_ref = runWideReferenceField(state);  // collective, finite or throws everywhere
  mhd::MhdNormativeDivergence local{};
  std::exception_ptr failure;
  try {
    for (std::size_t r = 0; r < state.magnetic_faces.patches.size(); ++r) {
      const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(state.magnetic_faces.patches[r]);
      mhd::accumulateNormativeDivergence(g, recordLane(state.magnetic_faces, r, 0U),
                                         recordLane(state.magnetic_faces, r, 1U),
                                         recordLane(state.magnetic_faces, r, 2U), b_ref, local);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD normative divergence accumulation");
  mhd::MhdNormativeDivergence global = local;
  global.b_ref = b_ref;
  if (m_transport.size() > 1) {
    const double local_max =
        local.finite() ? local.max_normalized : std::numeric_limits<double>::infinity();
    global.max_normalized = -m_mpi.allreduceMinDouble(-local_max);
    global.sum_squared_normalized = m_mpi.allreduceSumDouble(local.sum_squared_normalized);
    global.cells = m_mpi.allreduceSumUint64(local.cells);
    global.nonfinite = m_mpi.allreduceSumUint64(local.nonfinite);
  }
  if (global.nonfinite != 0U) {
    global.max_normalized = std::numeric_limits<double>::infinity();
  }
  return global;
}

double MhdRuntimeBridge::runWideReferenceField(const core::SimulationState& state) {
  double local = 0.0;
  std::exception_ptr failure;
  try {
    for (std::size_t r = 0; r < state.magnetic_faces.patches.size(); ++r) {
      const core::MagneticFacePatchRecord& rec = state.magnetic_faces.patches[r];
      const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(rec);
      local = std::max(local, mhd::maxFaceDerivedField(g, recordLane(state.magnetic_faces, r, 0U),
                                                       recordLane(state.magnetic_faces, r, 1U),
                                                       recordLane(state.magnetic_faces, r, 2U)));
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD run-wide reference field");
  // max(x) = -min(-x); +inf (non-finite face) propagates as -inf through min.
  const double global = m_transport.size() > 1 ? -m_mpi.allreduceMinDouble(-local) : local;
  if (!std::isfinite(global)) {
    fail("divergence", "non-finite magnetic face flux in the run-wide reference field");
  }
  return global;
}

bool MhdRuntimeBridge::evaluateCompositeRefinement(
    const core::SimulationState& state, const CompositeRefineEntry& entry, bool fallback,
    double scale_factor, double b_ref, std::array<mhd::MhdFaceFluxStorage, 8>& children,
    std::vector<double>& delta_m) {
  const std::size_t record = recordByPatchId(state.magnetic_faces, entry.parent_id);
  const auto parent_row = statePatchRow(state, entry.parent_id);
  if (record == state.magnetic_faces.patches.size() || !parent_row.has_value()) {
    fail("regrid", "refined leaf has no magnetic face record or gas patch row");
  }
  mhd::MhdProlongationConstraints constraints = entry.constraints;
  constraints.zero_interior_slopes = fallback;
  constraints.b_ref = b_ref;
  for (std::size_t plane = 0; plane < 6U; ++plane) {
    mhd::MhdProlongationPlaneConstraint& c = constraints.planes[plane];
    const bool constant = entry.forced_constant[plane] || entry.demoted[plane] ||
        (fallback && !entry.has_partner[plane]);
    c.mode = constant ? mhd::MhdProlongationFaceMode::kConstant
                      : (c.prescribed_mask.empty() ? mhd::MhdProlongationFaceMode::kInPlaneSlopes
                                                   : mhd::MhdProlongationFaceMode::kPrescribed);
  }
  const mhd::MhdPatchGeometry& g = entry.geometry;
  const mhd::MhdAmrSynchronizer::TransferResult result =
      mhd::MhdAmrSynchronizer::prolongFaceFluxesConstrained(
          g, recordLane(state.magnetic_faces, record, 0U),
          recordLane(state.magnetic_faces, record, 1U),
          recordLane(state.magnetic_faces, record, 2U), constraints, children,
          m_policy.divergence_tolerance);
  if (!result.ok) {
    // A divergence or authority violation is not curable by lower order.
    fail("regrid", "composite magnetic prolongation of leaf " + std::to_string(entry.parent_id) +
                       " failed: " + result.detail);
  }
  m_telemetry.regrid_max_divergence =
      std::max(m_telemetry.regrid_max_divergence, result.max_cell_divergence_residual);
  const std::size_t parent_cells = g.cellCount();
  if (delta_m.size() < parent_cells) {
    fail("regrid", "regrid energy scratch is smaller than the admitted parent");
  }
  // A parent's gas rows may be stored in any order: each row is placed on the
  // lattice by its cell centre. delta_m doubles as the coverage marker.
  const std::uint32_t first_row = state.patches.first_cell[*parent_row];
  if (state.patches.cell_count[*parent_row] != parent_cells) {
    fail("regrid", "parent cell count disagrees with its magnetic geometry");
  }
  const amr::PatchDescriptor parent = amr::patchDescriptorFromStateRow(state, *parent_row);
  std::fill_n(delta_m.begin(), parent_cells, std::numeric_limits<double>::quiet_NaN());
  const std::size_t hx = g.nx / 2U;
  const std::size_t hy = g.ny / 2U;
  const std::size_t hz = g.nz / 2U;
  const auto parent_x = recordLane(state.magnetic_faces, record, 0U);
  const auto parent_y = recordLane(state.magnetic_faces, record, 1U);
  const auto parent_z = recordLane(state.magnetic_faces, record, 2U);
  for (std::uint32_t row = first_row; row < first_row + parent_cells; ++row) {
    const std::size_t cell = amr::patchLocalCellForRow(state, parent, row, "MHD composite refinement").linear_index;
    if (cell >= parent_cells || !std::isnan(delta_m[cell])) {
      fail("regrid", "parent gas rows do not cover the patch lattice once");
    }
    const std::size_t i = cell % g.nx;
    const std::size_t j = (cell / g.nx) % g.ny;
    const std::size_t k = cell / (g.nx * g.ny);
    const std::size_t child = (i / hx) + 2U * ((j / hy) + 2U * (k / hz));
    double fine = 0.0;
    for (std::size_t s = 0; s < 8U; ++s) {
      fine += cellMagneticEnergyDensity(children[child], 2U * (i % hx) + (s & 1U),
                                        2U * (j % hy) + ((s >> 1U) & 1U),
                                        2U * (k % hz) + ((s >> 2U) & 1U), scale_factor);
    }
    const std::array<double, 3> bp{
        0.5 * (parent_x[g.faceIndexX(i, j, k)] + parent_x[g.faceIndexX(i + 1U, j, k)]) /
            g.faceAreaX(),
        0.5 * (parent_y[g.faceIndexY(i, j, k)] + parent_y[g.faceIndexY(i, j + 1U, k)]) /
            g.faceAreaY(),
        0.5 * (parent_z[g.faceIndexZ(i, j, k)] + parent_z[g.faceIndexZ(i, j, k + 1U)]) /
            g.faceAreaZ()};
    const double m_parent = 0.5 * (bp[0] * bp[0] + bp[1] * bp[1] + bp[2] * bp[2]) / scale_factor;
    const double delta = fine / 8.0 - m_parent;
    const double thermal =
        state.gas_cells.density_code[row] * state.gas_cells.internal_energy_code[row];
    if (!std::isfinite(delta) || !std::isfinite(thermal) || !(thermal - delta > 0.0)) {
      return false;
    }
    delta_m[cell] = delta;
  }
  return true;
}

std::uint64_t MhdRuntimeBridge::commCapBytes() const noexcept {
  const std::uint64_t mib = m_config.mhd.performance.mhd_comm_budget_mib_per_rank;
  // Validated at configuration time (nonzero, <= the PERF maximum); the
  // saturation only protects the noexcept contract.
  return mib > std::numeric_limits<std::uint64_t>::max() / k_mib
      ? std::numeric_limits<std::uint64_t>::max()
      : mib * k_mib;
}

MhdRuntimeBridge::CompositeRefinePlan MhdRuntimeBridge::planCompositeRefinement(
    const core::SimulationState& state, const amr::ProductionAmrRegridPlan& plan,
    double scale_factor, double b_ref, std::array<mhd::MhdFaceFluxStorage, 8>& children,
    std::vector<double>& delta_m) {
  const int world = m_transport.size();
  const int me = m_transport.rank();
  CompositeRefinePlan result;
  std::vector<CompositeRefineEntry>& entries = result.entries;
  std::vector<CompositeLeaf> leaves;
  std::vector<std::vector<std::uint8_t>> coverage;
  std::exception_ptr failure;
  const auto preparePlane = [&](CompositeRefineEntry& entry, std::size_t plane) {
    const auto d = plane / 2U;
    const std::array n{entry.geometry.nx, entry.geometry.ny, entry.geometry.nz};
    const auto faces = core::checkedSizeMultiply(n[(d + 1U) % 3U], n[(d + 2U) % 3U],
                                                "regrid constraint plane");
    auto& constraint = entry.constraints.planes[plane];
    auto& mask = coverage[static_cast<std::size_t>(&entry - entries.data()) * 6U + plane];
    if (mask.empty()) {
      constraint.prescribed_mask.resize(faces, 0U);
      constraint.prescribed_flux.resize(core::checkedSizeMultiply(faces, 4U, "regrid subfaces"), 0.0);
      mask.resize(faces, 0U);
    }
  };
  const auto writeFine = [&](CompositeRefineEntry& entry, std::size_t plane,
                             std::int64_t g1, std::int64_t g2, double value) {
    const auto d = plane / 2U;
    const auto t1 = (d + 1U) % 3U;
    const auto t2 = (d + 2U) % 3U;
    const std::array n{entry.geometry.nx, entry.geometry.ny, entry.geometry.nz};
    const auto f1 = g1 - 2 * entry.origin_cell[t1];
    const auto f2 = g2 - 2 * entry.origin_cell[t2];
    if (!std::isfinite(value) || f1 < 0 || f2 < 0 ||
        static_cast<std::uint64_t>(f1) >= 2U * n[t1] ||
        static_cast<std::uint64_t>(f2) >= 2U * n[t2]) {
      fail("regrid", "fine-face authority value is invalid or outside its destination plane");
    }
    const auto x = static_cast<std::size_t>(f1);
    const auto y = static_cast<std::size_t>(f2);
    auto& mask = coverage[static_cast<std::size_t>(&entry - entries.data()) * 6U + plane];
    auto& bits = mask.at(x / 2U + n[t1] * (y / 2U));
    const auto bit = static_cast<std::uint8_t>(1U << ((x % 2U) + 2U * (y % 2U)));
    if ((bits & bit) != 0U) fail("regrid", "duplicate fine-face authority");
    entry.constraints.planes[plane].prescribed_flux.at(x + 2U * n[t1] * y) = value;
    bits |= bit;
  };
  const auto parentOf = [&](const CompositeRefineEntry& entry) {
    return CompositeLeaf{entry.parent_id, entry.level, entry.origin_cell,
        {static_cast<std::int64_t>(entry.geometry.nx), static_cast<std::int64_t>(entry.geometry.ny),
         static_cast<std::int64_t>(entry.geometry.nz)}, me, k_no_local};
  };
  const auto elect = [&](bool has_work) {
    return m_mpi.allreduceMinUint64(has_work ? static_cast<std::uint64_t>(me) :
                                              static_cast<std::uint64_t>(world));
  };
  const auto vote = [&](std::string_view phase, const auto& operation) {
    std::exception_ptr rejected;
    try { operation(); } catch (...) { rejected = std::current_exception(); }
    m_mpi.rethrowCollectivePreparationFailure(rejected, phase);
  };
  try {
    std::size_t refine_count = 0U;
    for (const amr::ProductionAmrRegridOperation& op : plan.operations) {
      refine_count += op.kind == amr::AmrRegridOperationKind::kRefine ? 1U : 0U;
    }
    // Pass 11 (M10-01): metadata admitted BEFORE the tables are allocated.
    {
      const std::uint64_t leaf_count =
          core::checkedMemoryBytesAdd(m_patches.size(), m_remote.size(), "regrid leaf table");
      std::uint64_t bytes = checkedBytesMultiply(leaf_count, sizeof(CompositeLeaf), "regrid leaves");
      bytes = core::checkedMemoryBytesAdd(
          bytes, checkedBytesMultiply(refine_count, sizeof(CompositeRefineEntry), "regrid entries"),
          "regrid plan metadata");
      bytes = core::checkedMemoryBytesAdd(
          bytes, checkedBytesMultiply(6U * refine_count, sizeof(std::vector<std::uint8_t>), "regrid coverage"),
          "regrid plan metadata");
      result.metadata_bytes = bytes;
      if (m_governor != nullptr && bytes != 0U) {
        result.metadata_lease = m_governor->reserve(core::MemoryClass::kPhaseResident, bytes,
                                                    "mhd_runtime.regrid_plan_metadata");
        result.metadata_lease.commit();
      }
    }
    leaves.reserve(m_patches.size() + m_remote.size());
    for (std::size_t index = 0; index < m_patches.size(); ++index) {
      const LocalPatch& p = m_patches[index];
      leaves.push_back({p.patch_id, p.level, p.origin_cell,
                        {static_cast<std::int64_t>(p.geometry.nx),
                         static_cast<std::int64_t>(p.geometry.ny),
                         static_cast<std::int64_t>(p.geometry.nz)},
                        me, index});
    }
    for (const mhd::MhdRemotePatchDescriptor& r : m_remote) {
      leaves.push_back({r.patch_id, r.level, r.origin_cell, r.cells, r.owner_rank, k_no_local});
    }
    entries.reserve(refine_count);
    coverage.resize(core::checkedSizeMultiply(6U, refine_count, "regrid coverage table"));
    for (std::size_t o = 0; o < plan.operations.size(); ++o) {
      const amr::ProductionAmrRegridOperation& op = plan.operations[o];
      if (op.kind != amr::AmrRegridOperationKind::kRefine) {
        continue;
      }
      const auto local = std::find_if(m_patches.begin(), m_patches.end(), [&](const LocalPatch& p) {
        return p.patch_id == op.patch.patch_id;
      });
      if (local == m_patches.end()) {
        fail("regrid", "refined leaf is not part of the bound local hierarchy (stale binding)");
      }
      const mhd::MhdPatchGeometry g = geometryFromDescriptor(op.patch);
      if (g.nx != local->geometry.nx || g.ny != local->geometry.ny || g.nz != local->geometry.nz ||
          g.nx % 2U != 0U || g.ny % 2U != 0U || g.nz % 2U != 0U) {
        fail("regrid", "magnetized refinement needs the bound even-extent leaf geometry");
      }
      CompositeRefineEntry entry{};
      entry.operation = o;
      entry.parent_id = local->patch_id;
      entry.level = local->level;
      entry.origin_cell = local->origin_cell;
      entry.geometry = local->geometry;
      entries.push_back(std::move(entry));
    }
    // The final constraint planes are application storage. Admit all of
    // them, including the subface coverage mask, before construction.
    std::uint64_t constraint_bytes = 0U;
    for (const auto& entry : entries) {
      const auto parent = parentOf(entry);
      const std::array n{entry.geometry.nx, entry.geometry.ny, entry.geometry.nz};
      for (std::size_t plane = 0U; plane < 6U; ++plane) {
        const bool constrained = std::any_of(leaves.begin(), leaves.end(), [&](const auto& leaf) {
          return leaf.level > entry.level && planeContact(parent, plane, leaf, m_level_domain).touches;
        });
        if (!constrained) continue;
        const auto d = plane / 2U;
        const auto faces = checkedBytesMultiply(n[(d + 1U) % 3U], n[(d + 2U) % 3U], "regrid plane faces");
        constraint_bytes = core::checkedMemoryBytesAdd(constraint_bytes,
            checkedBytesMultiply(faces, 2U + 4U * sizeof(double), "regrid plane constraint"),
            "regrid all-plan constraints");
      }
    }
    result.constraint_bytes = constraint_bytes;
    if (m_governor != nullptr && constraint_bytes != 0U) {
      result.constraint_lease = m_governor->reserve(core::MemoryClass::kPhaseResident,
          constraint_bytes, "mhd_runtime.regrid_plan_constraints");
      result.constraint_lease.commit();
    }
    for (auto& entry : entries) {
      const auto parent = parentOf(entry);
      for (std::size_t plane = 0U; plane < 6U; ++plane) {
        const auto d = plane / 2U;
        const auto t1 = (d + 1U) % 3U;
        const auto t2 = (d + 2U) % 3U;
        for (const auto& leaf : leaves) {
          if (leaf.level <= entry.level) continue;
          const auto contact = planeContact(parent, plane, leaf, m_level_domain);
          if (!contact.touches) continue;
          preparePlane(entry, plane);
          if (leaf.local == k_no_local) continue;
          const auto lane = recordLane(state.magnetic_faces, m_patches.at(leaf.local).face_record, d);
          for (auto g2 = contact.lo[1]; g2 < contact.hi[1]; ++g2) {
            for (auto g1 = contact.lo[0]; g1 < contact.hi[0]; ++g1) {
              std::array<std::int64_t, 3> index{};
              index[d] = plane % 2U == 1U ? 0 : leaf.cells[d];
              index[t1] = g1 - leaf.origin[t1];
              index[t2] = g2 - leaf.origin[t2];
              writeFine(entry, plane, g1, g2, lane[latticeFaceIndex(leaf.cells, d, index)]);
            }
          }
        }
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composite regrid constraint preparation");

  // Announce refining IDs directly into the existing directory. Only the
  // elected owner contributes to the fixed-size reduction frame.
  std::size_t announced = 0U;
  for (;;) {
    const auto source = elect(announced < entries.size());
    if (source == static_cast<std::uint64_t>(world)) break;
    std::array<std::uint64_t, 2> words{};
    if (source == static_cast<std::uint64_t>(me)) {
      words = {m_hierarchy_epoch, entries[announced++].parent_id};
    }
    m_mpi.allreduceSumUint64sInPlace(words);
    vote("MHD regrid refine notice", [&]() {
      const auto leaf = std::find_if(leaves.begin(), leaves.end(), [&](const auto& item) {
        return item.patch_id == words[1] && static_cast<std::uint64_t>(item.owner) == source;
      });
      if (words[0] != m_hierarchy_epoch || leaf == leaves.end() || leaf->refining) {
        fail("regrid", "invalid or duplicate refining leaf notice");
      }
      leaf->refining = true;
    });
  }

  // Scan remote contacts lazily. On every rank, the elected requester and
  // reply owner agree the exact rectangle before any reply word is produced.
  struct ContactCursor { std::size_t entry = 0U, plane = 0U, leaf = 0U; } cursor;
  PlaneContact contact;
  const auto advance = [&]() {
    while (cursor.entry < entries.size()) {
      if (cursor.plane == 6U) {
        ++cursor.entry;
        cursor.plane = 0U;
        cursor.leaf = 0U;
      } else if (cursor.leaf == leaves.size()) {
        ++cursor.plane;
        cursor.leaf = 0U;
      } else {
        const auto& leaf = leaves[cursor.leaf];
        const auto& entry = entries[cursor.entry];
        if (leaf.local == k_no_local && leaf.level > entry.level) {
          contact = planeContact(parentOf(entry), cursor.plane, leaf, m_level_domain);
          if (contact.touches) return;
        }
        ++cursor.leaf;
      }
    }
  };
  vote("MHD regrid first remote contact", advance);
  core::MemoryReservation wire_lease;
  std::unique_ptr<std::uint64_t[]> wire;
  std::size_t chunk_words = 0U;
  for (;;) {
    const auto requester = elect(cursor.entry < entries.size());
    if (requester == static_cast<std::uint64_t>(world)) break;
    if (chunk_words == 0U) {
      // At most 32 KiB, with an exact additional node/process claim on all
      // ranks. Simultaneous refusals shrink the common chunk before allocation.
      std::uint64_t words = 0U;
      vote("MHD regrid wire limit preparation", [&]() {
        const auto transport_words = std::max<std::uint64_t>(1U,
            parallel::mpiTransportRoundLimitBytes() / sizeof(std::uint64_t));
        words = std::min({std::uint64_t{4096U}, transport_words,
                          commCapBytes() / sizeof(std::uint64_t)});
      });
      words = m_mpi.allreduceMinUint64(words);
      while (words != 0U) {
        bool refused = false;
        vote("MHD regrid wire admission", [&]() {
          if (m_governor == nullptr) return;
          try {
            wire_lease = m_governor->reserve(core::MemoryClass::kCommunication,
                words * sizeof(std::uint64_t), "mhd_runtime.regrid_authority_wire");
            wire_lease.commit();
          } catch (const core::MemoryAdmissionError&) {
            refused = true;
          }
        });
        if (m_mpi.allreduceMaxUint64(refused ? 1U : 0U) == 0U) break;
        wire_lease.release();
        words /= 2U;
      }
      vote("MHD regrid wire allocation", [&]() {
        if (words == 0U) throw core::MemoryAdmissionError("regrid authority minimum wire word refused");
        chunk_words = static_cast<std::size_t>(words);
        wire = std::make_unique_for_overwrite<std::uint64_t[]>(chunk_words);
      });
    }
    std::array<std::uint64_t, 9> request{};
    if (requester == static_cast<std::uint64_t>(me)) {
      const auto& leaf = leaves[cursor.leaf];
      const auto d = cursor.plane / 2U;
      request = {m_hierarchy_epoch, static_cast<std::uint64_t>(leaf.owner), leaf.patch_id, d,
                 cursor.plane % 2U == 1U ? 0U : static_cast<std::uint64_t>(leaf.cells[d]),
                 std::bit_cast<std::uint64_t>(contact.lo[0]), std::bit_cast<std::uint64_t>(contact.hi[0]),
                 std::bit_cast<std::uint64_t>(contact.lo[1]), std::bit_cast<std::uint64_t>(contact.hi[1])};
    }
    m_mpi.allreduceSumUint64sInPlace(request);
    const auto d = static_cast<std::size_t>(request[3]);
    const auto t1 = (d + 1U) % 3U;
    const auto t2 = (d + 2U) % 3U;
    const auto lo1 = std::bit_cast<std::int64_t>(request[5]);
    const auto hi1 = std::bit_cast<std::int64_t>(request[6]);
    const auto lo2 = std::bit_cast<std::int64_t>(request[7]);
    const auto hi2 = std::bit_cast<std::int64_t>(request[8]);
    const CompositeLeaf* leaf = nullptr;
    std::span<const double> lane;
    std::uint64_t total = 0U;
    const auto row_words = static_cast<std::uint64_t>(hi1) - static_cast<std::uint64_t>(lo1);
    vote("MHD regrid authority request validation", [&]() {
      parallel::internal::injectMpiTestFault(m_mpi, "regrid_authority_request");
      if (request[0] != m_hierarchy_epoch || request[1] >= static_cast<std::uint64_t>(world) ||
          request[1] == requester || d > 2U || hi1 <= lo1 || hi2 <= lo2) {
        fail("regrid", "invalid fine-face rectangle request");
      }
      total = checkedBytesMultiply(row_words, static_cast<std::uint64_t>(hi2) -
          static_cast<std::uint64_t>(lo2), "regrid authority rectangle");
      if (request[1] != static_cast<std::uint64_t>(me)) return;
      const auto owner = std::find_if(leaves.begin(), leaves.end(), [&](const auto& x) {
        return x.patch_id == request[2] && x.local != k_no_local;
      });
      if (owner == leaves.end() || (request[4] != 0U && request[4] != static_cast<std::uint64_t>(owner->cells[d])) ||
          lo1 < owner->origin[t1] || hi1 > owner->origin[t1] + owner->cells[t1] ||
          lo2 < owner->origin[t2] || hi2 > owner->origin[t2] + owner->cells[t2]) {
        fail("regrid", "fine-face rectangle lies outside its authority");
      }
      leaf = &*owner;
      lane = recordLane(state.magnetic_faces, m_patches.at(leaf->local).face_record, d);
    });
    for (std::uint64_t offset = 0U; offset < total;) {
      const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_words, total - offset));
      const auto chunk = std::span(wire.get(), count);
      vote("MHD regrid authority reply preparation", [&]() {
        std::fill(chunk.begin(), chunk.end(), 0U);
        if (leaf == nullptr) return;
        for (std::size_t n = 0U; n < count; ++n) {
          const auto word = offset + n;
          std::array<std::int64_t, 3> index{};
          index[d] = static_cast<std::int64_t>(request[4]);
          index[t1] = lo1 + static_cast<std::int64_t>(word % row_words) - leaf->origin[t1];
          index[t2] = lo2 + static_cast<std::int64_t>(word / row_words) - leaf->origin[t2];
          chunk[n] = std::bit_cast<std::uint64_t>(lane[latticeFaceIndex(leaf->cells, d, index)]);
        }
      });
      m_mpi.allreduceSumUint64sInPlace(chunk);
      vote("MHD regrid authority reply consumption", [&]() {
        if (requester != static_cast<std::uint64_t>(me)) return;
        if (offset != 0U) parallel::internal::injectMpiTestFault(m_mpi, "regrid_reply_late");
        for (std::size_t n = 0U; n < count; ++n) {
          const auto word = offset + n;
          writeFine(entries[cursor.entry], cursor.plane,
              lo1 + static_cast<std::int64_t>(word % row_words),
              lo2 + static_cast<std::int64_t>(word / row_words), std::bit_cast<double>(chunk[n]));
        }
      });
      offset += count;
    }
    vote("MHD regrid next remote contact", [&]() {
      if (requester == static_cast<std::uint64_t>(me)) {
        ++cursor.leaf;
        advance();
      }
    });
  }
  wire.reset();
  wire_lease.release();
  failure = nullptr;
  try {
    for (std::size_t e = 0; e < entries.size(); ++e) {
      CompositeRefineEntry& entry = entries[e];
      const CompositeLeaf parent{entry.parent_id, entry.level, entry.origin_cell,
                                 {static_cast<std::int64_t>(entry.geometry.nx),
                                  static_cast<std::int64_t>(entry.geometry.ny),
                                  static_cast<std::int64_t>(entry.geometry.nz)},
                                 me, k_no_local};
      for (std::size_t plane = 0; plane < 6U; ++plane) {
        // Remote same-level leaves refining in the same plan.
        for (const CompositeLeaf& x : leaves) {
          if (x.level != entry.level || !x.refining ||
              !planeContact(parent, plane, x, m_level_domain).touches) {
            continue;
          }
          if (identicalPlaneRectangle(parent, x, plane)) {
            entry.has_partner[plane] = true;
            entry.partner_id[plane] = x.patch_id;
            entry.partner_owner[plane] = x.owner;
            entry.partner_plane[plane] = static_cast<std::uint8_t>(plane ^ 1U);
          } else {
            entry.forced_constant[plane] = true;
          }
        }
        // Prescribed coverage must be all-or-nothing per coarse face.
        mhd::MhdProlongationPlaneConstraint& c = entry.constraints.planes[plane];
        const std::vector<std::uint8_t>& count = coverage[6U * e + plane];
        if (c.prescribed_mask.empty()) {
          continue;
        }
        if (entry.has_partner[plane] || entry.forced_constant[plane]) {
          fail("regrid", "a parent plane touches both a refining same-level leaf and finer leaves");
        }
        for (std::size_t f = 0; f < count.size(); ++f) {
          if (count[f] != 0U && count[f] != 0x0fU) {
            fail("regrid", "finer neighbour leaves split a coarse face (lattice misalignment)");
          }
          c.prescribed_mask[f] = count[f] == 0x0fU ? 1U : 0U;
        }
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composite regrid partner resolution");
  // Coordinated fallback fixpoint (deterministic and monotone: a shared plane
  // can only be demoted from in-plane slopes to the constant split, on BOTH
  // sides at once; each iteration demotes at least one plane or terminates).
  const std::uint64_t global_entries =
      world > 1 ? m_mpi.allreduceSumUint64(entries.size()) : entries.size();
  const std::uint64_t iteration_cap = 6U * global_entries + 2U;
  for (std::uint64_t iteration = 0;; ++iteration) {
    std::uint64_t changed = 0U;
    failure = nullptr;
    try {
      if (iteration > iteration_cap) {
        fail("regrid", "composite regrid fallback agreement did not converge");
      }
      for (CompositeRefineEntry& entry : entries) {
        if (!entry.dirty) {
          continue;
        }
        entry.dirty = false;
        if (evaluateCompositeRefinement(state, entry, false, scale_factor, b_ref, children,
                                        delta_m)) {
          entry.fallback = false;
          continue;
        }
        if (evaluateCompositeRefinement(state, entry, true, scale_factor, b_ref, children,
                                        delta_m)) {
          entry.fallback = true;
          continue;
        }
        bool demoted_any = false;
        for (std::size_t plane = 0; plane < 6U; ++plane) {
          if (!entry.has_partner[plane] || entry.demoted[plane]) {
            continue;
          }
          entry.demoted[plane] = true;
          demoted_any = true;
          if (entry.partner_owner[plane] == me) {
            for (CompositeRefineEntry& other : entries) {
              if (other.parent_id == entry.partner_id[plane]) {
                const std::size_t op = entry.partner_plane[plane];
                if (!other.demoted[op]) {
                  other.demoted[op] = true;
                  other.dirty = true;
                }
              }
            }
          } else {
            entry.remote_demotions[plane] = true;
          }
        }
        if (!demoted_any) {
          fail("regrid",
               "magnetized refinement of leaf " + std::to_string(entry.parent_id) +
                   " would make the thermal energy non-positive with every coordinated "
                   "lower-order magnetic split; regrid refused before any mutation");
        }
        entry.dirty = true;
        changed = 1U;
      }
    } catch (...) {
      failure = std::current_exception();
    }
    m_mpi.rethrowCollectivePreparationFailure(failure, "MHD composite regrid fallback agreement");
    std::size_t entry_index = 0U;
    std::size_t plane_index = 0U;
    for (;;) {
      while (entry_index < entries.size()) {
        if (plane_index == 6U) {
          plane_index = 0U;
          ++entry_index;
        } else if (entries[entry_index].remote_demotions[plane_index]) {
          break;
        } else {
          ++plane_index;
        }
      }
      const auto source = elect(entry_index < entries.size());
      if (source == static_cast<std::uint64_t>(world)) break;
      std::array<std::uint64_t, 5> notice{};
      if (source == static_cast<std::uint64_t>(me)) {
        auto& entry = entries[entry_index];
        notice = {m_hierarchy_epoch, static_cast<std::uint64_t>(entry.partner_owner[plane_index]),
                  entry.partner_id[plane_index], entry.partner_plane[plane_index], entry.parent_id};
        entry.remote_demotions[plane_index++] = false;
      }
      m_mpi.allreduceSumUint64sInPlace(notice);
      vote("MHD regrid demotion notice", [&]() {
        if (notice[0] != m_hierarchy_epoch || notice[1] >= static_cast<std::uint64_t>(world) ||
            notice[3] >= 6U || notice[1] == source) {
          fail("regrid", "invalid demotion notice");
        }
        if (notice[1] != static_cast<std::uint64_t>(me)) return;
        const auto target = std::find_if(entries.begin(), entries.end(), [&](const auto& entry) {
          return entry.parent_id == notice[2];
        });
        const auto plane = static_cast<std::size_t>(notice[3]);
        if (target == entries.end() || !target->has_partner[plane] ||
            target->partner_id[plane] != notice[4] ||
            static_cast<std::uint64_t>(target->partner_owner[plane]) != source) {
          fail("regrid", "demotion notice disagrees with refining plane partner");
        }
        if (!target->demoted[plane]) {
          target->demoted[plane] = true;
          target->dirty = true;
          changed = 1U;
        }
      });
    }
    changed = m_mpi.allreduceMaxUint64(changed);
    if (changed == 0U) {
      break;
    }
  }
  return result;
}

void MhdRuntimeBridge::acceptMagnetizedRegrid(core::SimulationState& state,
                                              const MhdDomainSpec& domain) {
  // COLLECTIVE. (1) Rebind the candidate hierarchy: global directory, lattice
  // generations, epoch and every exchange plan are rebuilt from the
  // authoritative candidate (collective failure agreement inside bind).
  m_stepper.reset();
  bind(state, domain);
  // (2) Strict shared-face and coarse/fine interface authority: every shared
  // face mirror and every coarse face covered by finer leaves must agree with
  // its owner / the sum of its fine subfaces (allreduced; throws on every
  // rank).
  (void)m_stepper->validateCanonicalConsistency();
  // (3) Normative run-wide divergence (REF G03): finite-checked, max + RMS.
  const double b_ref = runWideReferenceField(state);
  mhd::MhdNormativeDivergence local{};
  std::exception_ptr failure;
  try {
    for (std::size_t r = 0; r < state.magnetic_faces.patches.size(); ++r) {
      const mhd::MhdPatchGeometry g = mhd::magneticPatchGeometry(state.magnetic_faces.patches[r]);
      mhd::accumulateNormativeDivergence(g, recordLane(state.magnetic_faces, r, 0U),
                                         recordLane(state.magnetic_faces, r, 1U),
                                         recordLane(state.magnetic_faces, r, 2U), b_ref, local);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid divergence acceptance");
  double maximum = local.finite() ? local.max_normalized : std::numeric_limits<double>::infinity();
  std::uint64_t nonfinite = local.nonfinite;
  if (m_transport.size() > 1) {
    maximum = -m_mpi.allreduceMinDouble(-maximum);
    nonfinite = m_mpi.allreduceSumUint64(nonfinite);
  }
  if (nonfinite != 0U || !(maximum <= m_policy.divergence_tolerance)) {
    std::ostringstream stream;
    stream << "magnetized regrid candidate violates the normative divergence contract (max "
           << maximum << ", non-finite cells " << nonfinite << ", tolerance "
           << m_policy.divergence_tolerance << ", B_ref " << b_ref << ")";
    fail("regrid acceptance", stream.str());
  }
  m_telemetry.regrid_max_divergence = std::max(m_telemetry.regrid_max_divergence, maximum);
}

amr::ProductionAmrRegridSummary MhdRuntimeBridge::applyMagnetizedRegridPlan(
    core::SimulationState& state, const amr::ProductionAmrRegridPlan& plan,
    const amr::ProductionAmrRegridIdWindow& window, const amr::ProductionAmrHydroOptions& options,
    double scale_factor) {
  // COLLECTIVE since pass 09 (composite authority, partner agreement and the
  // run-wide divergence reference): every rank enters, also without local
  // operations.
  amr::ProductionAmrRegridSummary summary{};
  std::exception_ptr failure;
  std::uint64_t scratch_bytes = 0U;
  try {
    if (!(scale_factor > 0.0) || !std::isfinite(scale_factor)) {
      fail("regrid", "invalid scale factor for the magnetized regrid");
    }
    if (plan.required_patch_ids > window.patch_id_count ||
        plan.required_gas_cell_ids > window.gas_cell_id_count) {
      fail("regrid", "regrid plan exceeds its identity window");
    }
    if (!window.operation_ids.empty() && window.operation_ids.size() != plan.operations.size()) {
      fail("regrid", "regrid identity window does not match the plan");
    }
    // Corrective pass 04 (A03-01/A03-02): the gas AMR owner and the magnetic
    // owner must account against ONE process governor.
    if (m_governor == nullptr || options.regrid_memory_governor != m_governor) {
      fail("regrid",
           "magnetized regrid requires the bridge and ProductionAmrHydroOptions to share the "
           "process MemoryGovernor");
    }
    // Pass 09 (M07-02): ONE plan-wide scratch admitted before any
    // allocation and reused by every operation. Refine: 8 candidate child
    // images (written in place, no staged copies, parent read in place from
    // the authoritative SoA) + per-cell energy deltas + prescribed plane
    // authority. Derefine: 8 sibling images + parent image + the
    // restriction's internal parent-sized result + deltas.
    for (const amr::ProductionAmrRegridOperation& op : plan.operations) {
      const mhd::MhdPatchGeometry g = geometryFromDescriptor(op.patch);
      const std::uint64_t image = faceImageBytes(g);
      const std::uint64_t cells = checkedBytesMultiply(g.cellCount(), sizeof(double), "regrid deltas");
      std::uint64_t bytes = 0U;
      if (op.kind == amr::AmrRegridOperationKind::kRefine) {
        const std::uint64_t plane_faces = 2U * (static_cast<std::uint64_t>(g.ny) * g.nz +
                                                static_cast<std::uint64_t>(g.nx) * g.nz +
                                                static_cast<std::uint64_t>(g.nx) * g.ny);
        bytes = core::checkedMemoryBytesAdd(
            core::checkedMemoryBytesAdd(checkedBytesMultiply(image, 8U, "regrid children"), cells,
                                        "regrid scratch"),
            checkedBytesMultiply(plane_faces, 2U * (4U * sizeof(double) + 1U),
                                 "regrid plane authority"),
            "regrid scratch");
      } else {
        // Deltas plus the five restricted gas sums of the positivity check.
        bytes = core::checkedMemoryBytesAdd(checkedBytesMultiply(image, 10U, "regrid siblings"),
                                            checkedBytesMultiply(cells, 6U, "regrid derefine cells"),
                                            "regrid scratch");
      }
      scratch_bytes = std::max(scratch_bytes, bytes);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid preparation");
  core::MemoryReservation scratch_reservation;
  failure = nullptr;
  try {
    if (scratch_bytes != 0U) {
      scratch_reservation = m_governor->reserve(core::MemoryClass::kScratchArena, scratch_bytes,
                                                "mhd_runtime.regrid_scratch");
      scratch_reservation.commit();
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid scratch admission");
  // The directory read by the composite planner must describe THIS state:
  // a stale binding (e.g. a regrid directly after a rollback) is rebuilt
  // collectively first.
  failure = nullptr;
  try {
    if (!m_has_bound_domain) {
      fail("regrid", "magnetized regrid before the hierarchy was ever bound");
    }
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid binding");
  bind(state, m_bound_domain);
  const double b_ref = runWideReferenceField(state);
  std::array<mhd::MhdFaceFluxStorage, 8> children;
  std::vector<double> delta_m;
  std::vector<double> restricted_gas;  // mass, momentum and energy densities
  failure = nullptr;
  try {
    std::size_t max_cells = 0U;
    std::size_t max_derefined_cells = 0U;
    for (const amr::ProductionAmrRegridOperation& op : plan.operations) {
      const std::size_t cells = geometryFromDescriptor(op.patch).cellCount();
      max_cells = std::max(max_cells, cells);
      if (op.kind != amr::AmrRegridOperationKind::kRefine) {
        max_derefined_cells = std::max(max_derefined_cells, cells);
      }
    }
    delta_m.assign(max_cells, 0.0);
    restricted_gas.assign(5U * max_derefined_cells, 0.0);
  } catch (...) {
    failure = std::current_exception();
  }
  m_mpi.rethrowCollectivePreparationFailure(failure, "magnetized regrid energy scratch");
  // Pass 11 (M10-01): the plan owns its all-plan leases; they live exactly
  // as long as the retained entries (through every commit below).
  CompositeRefinePlan composite =
      planCompositeRefinement(state, plan, scale_factor, b_ref, children, delta_m);
  std::vector<CompositeRefineEntry>& entries = composite.entries;
  if (plan.operations.empty()) {
    return summary;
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
  // Pass 20A (R20-03): a mixed (restricted) row's mu cache is NaN; re-derive
  // it from the remapped lanes. No-op for kinds without a lane closure.
  refresh.mean_molecular_weight = &m_closure;
  refresh.closure = m_policy.thermodynamic_closure;
  std::uint64_t next_patch_id = window.first_patch_id;
  std::uint64_t next_gas_cell_id = window.first_gas_cell_id;
  std::size_t entry_cursor = 0U;
  for (std::size_t op_index = 0; op_index < plan.operations.size(); ++op_index) {
    const amr::ProductionAmrRegridOperation& operation = plan.operations[op_index];
    const amr::PatchDescriptor& target = operation.patch;
    if (!window.operation_ids.empty()) {
      next_patch_id = window.operation_ids[op_index].first_patch_id;
      next_gas_cell_id = window.operation_ids[op_index].first_gas_cell_id;
    }
    const mhd::MhdPatchGeometry parent_geometry = geometryFromDescriptor(target);
    const std::size_t parent_cells = parent_geometry.cellCount();
    core::MemoryReservation layout_reservation;
    if (operation.kind == amr::AmrRegridOperationKind::kRefine) {
      if (entry_cursor >= entries.size() || entries[entry_cursor].operation != op_index) {
        fail("regrid", "composite refine plan does not match the regrid operation order");
      }
      const CompositeRefineEntry& entry = entries[entry_cursor++];
      // Deterministic recomputation with the AGREED constraints and ladder
      // level (identical to the admitted evaluation; nothing is retained per
      // operation, so scratch stays one operation wide).
      if (!evaluateCompositeRefinement(state, entry, entry.fallback, scale_factor, b_ref, children,
                                       delta_m)) {
        fail("regrid", "agreed composite refinement is no longer thermally admissible");
      }
      if (entry.fallback) {
        ++m_telemetry.regrid_zero_slope_fallbacks;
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
      layout_reservation = m_governor->reserve(
          core::MemoryClass::kCanonicalPersistent,
          mhd::replacementMagneticFaceBytes(state.magnetic_faces, removed, inserted),
          "mhd_runtime.regrid_layout");
      layout_reservation.commit();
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
      const auto diagnostics = amr::refineProductionPatchInSimulationState(
          state, target, next_patch_id, next_gas_cell_id, options);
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
    // Pass 09 (M07-02): sibling images reuse the plan-wide admitted scratch.
    for (std::size_t c = 0; c < 8U; ++c) {
      const mhd::MhdPatchGeometry g =
          mhd::magneticPatchGeometry(state.magnetic_faces.patches[sibling_record[c]]);
      children[c].resize(g);
      copyFaces(state.magnetic_faces, sibling_record[c], children[c]);
    }
    mhd::MhdFaceFluxStorage parent(parent_geometry);
    mhd::MhdAmrSynchronizer::restrictFaceFluxes(parent_geometry, parent.fluxX(), parent.fluxY(),
                                                parent.fluxZ(), children);
    std::fill(delta_m.begin(), delta_m.end(), 0.0);  // M_parent - <M_fine> (<= 0)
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
    // REF 7.2 / G07: every patch stays positively admissible. Restrict the gas
    // as the derefinement below will, then take delta_m out of it. A parent
    // that would be left without thermal energy keeps its eight children
    // (decided from local data only, before anything is changed).
    std::fill(restricted_gas.begin(), restricted_gas.end(), 0.0);
    const double gamma_minus_one = options.adiabatic_index - 1.0;
    for (std::size_t c = 0; c < 8U; ++c) {
      const auto child_row = statePatchRow(state, sibling_id[c]);
      if (!child_row.has_value()) {
        fail("regrid", "derefined sibling has no gas patch row");
      }
      const amr::PatchDescriptor child = amr::patchDescriptorFromStateRow(state, *child_row);
      const mhd::MhdPatchGeometry& g = children[c].geometry();
      const std::uint32_t first = state.patches.first_cell[*child_row];
      const std::uint32_t count = state.patches.cell_count[*child_row];
      for (std::uint32_t row = first; row < first + count; ++row) {
        const std::size_t cell =
            amr::patchLocalCellForRow(state, child, row, "MHD composite derefinement").linear_index;
        const std::size_t pi = (c & 1U) * hx + (cell % g.nx) / 2U;
        const std::size_t pj = ((c >> 1U) & 1U) * hy + ((cell / g.nx) % g.ny) / 2U;
        const std::size_t pk = ((c >> 2U) & 1U) * hz + (cell / (g.nx * g.ny)) / 2U;
        double* sum = restricted_gas.data() + 5U * parent_geometry.cellIndex(pi, pj, pk);
        const double rho = std::max(state.gas_cells.density_code[row], options.density_floor);
        const double u = state.gas_cells.internal_energy_code[row];
        const double pressure = std::max(
            u > 0.0 ? gamma_minus_one * rho * u : state.gas_cells.pressure_code[row],
            options.pressure_floor);
        const double vx = state.gas_cells.velocity_x_peculiar[row];
        const double vy = state.gas_cells.velocity_y_peculiar[row];
        const double vz = state.gas_cells.velocity_z_peculiar[row];
        sum[0] += rho / 8.0;
        sum[1] += rho * vx / 8.0;
        sum[2] += rho * vy / 8.0;
        sum[3] += rho * vz / 8.0;
        sum[4] += (pressure / gamma_minus_one + 0.5 * rho * (vx * vx + vy * vy + vz * vz)) / 8.0;
      }
    }
    bool admissible = true;
    for (std::size_t cell = 0; cell < parent_cells && admissible; ++cell) {
      const double* sum = restricted_gas.data() + 5U * cell;
      const double kinetic = 0.5 * (sum[1] * sum[1] + sum[2] * sum[2] + sum[3] * sum[3]) / sum[0];
      const double thermal =
          std::max(sum[4] - kinetic, options.pressure_floor / gamma_minus_one);
      admissible = std::isfinite(thermal) && thermal - delta_m[cell] > 0.0;
    }
    if (!admissible) {
      next_gas_cell_id += operation.new_gas_cell_ids;
      ++summary.skipped_nonpositive_derefinements;
      continue;
    }
    std::vector<std::uint64_t> removed(sibling_id.begin(), sibling_id.end());
    std::vector<mhd::MhdInsertedFacePatch> inserted(1U);
    inserted[0].binding = binding(target.patch_id, static_cast<std::int32_t>(target.level),
                                  parent_geometry);
    inserted[0].phi_x = parent.fluxX();
    inserted[0].phi_y = parent.fluxY();
    inserted[0].phi_z = parent.fluxZ();
    layout_reservation = m_governor->reserve(
        core::MemoryClass::kCanonicalPersistent,
        mhd::replacementMagneticFaceBytes(state.magnetic_faces, removed, inserted),
        "mhd_runtime.regrid_layout");
    layout_reservation.commit();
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

// Synchronized, transactional, topology-aware MHD interval owner.
//
// CHUI-MHD-REF v1.0 sections 5.2, 6.1, 7.3-7.5, 8.5, 15 and CHUI-MHD-PERF v1.0
// sections 5-9, 13. UNVALIDATED source (pass 02; never compiled or run in
// the source-only campaign). See
// docs/architecture/chui_mhd_implementation_pass02_status.md.

#include "cosmosim/mhd/mhd_anisotropic_flux.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <sstream>
#include <tuple>
#include <utility>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/openmp_runtime.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "mhd/internal/mhd_nonideal_slot_layout.hpp"
#include "mhd/internal/mhd_tile_plan.hpp"

#if COSMOSIM_HAVE_OPENMP
#include <omp.h>
#endif

namespace cosmosim::mhd {
namespace {

constexpr std::uint64_t k_payload_magic = 0x434855494D484432ULL;  // "CHUIMHD2"
constexpr std::size_t k_header_words = 4U;
constexpr std::size_t k_max_batch_slots = 64U;

MhdFailureContext makeContext(std::string_view owner, std::string detail) {
  MhdFailureContext context{};
  context.owner = std::string(owner);
  context.detail = std::move(detail);
  return context;
}

// Pass 05 (M05-01): lends a patch's level-resident stage outputs (EMF and,
// optionally, boundary gas-flux records) to a batch workspace whose
// `borrows_edge_outputs` flag is set, and returns them on every exit path.
// std::swap of the MhdDoubleArray-based storages is noexcept (pointer swaps),
// so no allocation or copy happens on either side.
class BorrowedEdgeOutputs final {
 public:
  BorrowedEdgeOutputs(MhdStageWorkspace& workspace, MhdEdgeEmfStorage& emf,
                      MhdBoundaryFaceFluxes* records) noexcept
      : m_workspace(workspace), m_emf(emf), m_records(records) {
    std::swap(m_workspace.emf, m_emf);
    if (m_records != nullptr) {
      std::swap(m_workspace.boundary_fluxes, *m_records);
    }
  }
  BorrowedEdgeOutputs(const BorrowedEdgeOutputs&) = delete;
  BorrowedEdgeOutputs& operator=(const BorrowedEdgeOutputs&) = delete;
  ~BorrowedEdgeOutputs() {
    std::swap(m_workspace.emf, m_emf);
    if (m_records != nullptr) {
      std::swap(m_workspace.boundary_fluxes, *m_records);
    }
  }

 private:
  MhdStageWorkspace& m_workspace;
  MhdEdgeEmfStorage& m_emf;
  MhdBoundaryFaceFluxes* m_records;
};

// Pass 05 (M05-01) / Campaign II WP06: the batch-slot non-ideal lane
// descriptor lives in internal/mhd_nonideal_slot_layout.hpp, shared with the
// standalone estimator (estimatePatchMemory) so the two MP02 figures agree.
using internal::foldCoefficientLanesIntoSignals;
using internal::k_coefficient_donor_lanes;
using internal::k_nonideal_coefficient_lanes;
using internal::k_nonideal_slot_lanes;
using internal::nonIdealSlotCounts;

void reserveNonIdealSlot(MhdNonIdealWorkspace& workspace,
                         const std::array<std::size_t, k_nonideal_slot_lanes>& counts) {
  const auto grow = [](MhdDoubleArray& lane, std::size_t count) {
    if (count > lane.size()) {
      lane.resize(count, 0.0);
    }
  };
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    for (std::size_t side = 0; side < 2U; ++side) {
      grow(workspace.boundary_energy.values[axis][side], counts[3U + 2U * axis + side]);
    }
  }
  workspace.boundary_energy.nx = workspace.boundary_energy.ny = workspace.boundary_energy.nz = 0U;
}

// Pass 05 (M05-01, MP02): within one batch slot the non-ideal coefficient
// lanes (evaluateCoefficients -> computeEmf / applyEnergyFlux / stable-dt) and
// the ideal face-signal lanes (evaluateIdealStage -> buildUctHll) are never
// live at the same time: every use of either set is preceded by prepareSlot()
// for that patch and finishes before the slot is reused. The coefficients
// therefore borrow three signal lanes (reserved at max(signal, (n+2)^3)
// capacity) for the duration of one non-ideal evaluation. The swaps are
// noexcept; the destructor returns the storage and marks the signal patch
// unshaped, so the next recoverPrimitives() -> MhdStageWorkspace::resize()
// re-shapes the three donor lanes inside their capacity before any ideal use
// (buildUctHll refuses an unshaped signal patch). No values are carried
// between the two uses: the coefficients are re-evaluated at every non-ideal
// stage and the signals at every ideal stage (both fully overwritten).
class NonIdealCoefficientLease final {
 public:
  NonIdealCoefficientLease(MhdStageWorkspace& workspace, MhdNonIdealWorkspace& nonideal) noexcept
      : m_workspace(workspace), m_nonideal(nonideal) {
    swapLanes();
  }
  NonIdealCoefficientLease(const NonIdealCoefficientLease&) = delete;
  NonIdealCoefficientLease& operator=(const NonIdealCoefficientLease&) = delete;
  ~NonIdealCoefficientLease() {
    swapLanes();
    m_workspace.signals.nx = m_workspace.signals.ny = m_workspace.signals.nz = 0U;
  }

 private:
  void swapLanes() noexcept {
    m_nonideal.eta_ohmic_code.swap(m_workspace.signals.speed_plus[0]);
    m_nonideal.eta_hall_code.swap(m_workspace.signals.speed_minus[0]);
    m_nonideal.eta_ambipolar_code.swap(m_workspace.signals.induction_correction[0][0]);
  }
  MhdStageWorkspace& m_workspace;
  MhdNonIdealWorkspace& m_nonideal;
};

// Failures that a shorter interval can legitimately cure. Everything else is
// a contract violation that must not masquerade as a numerical retry.
[[nodiscard]] bool retryable(MhdErrorCode code) noexcept {
  return code == MhdErrorCode::kNonPositiveState ||
      code == MhdErrorCode::kStiffnessBudgetExceeded;
}

// Collective failure word: non-retryable codes dominate retryable ones so all
// ranks take the same rollback/retry decision.
[[nodiscard]] std::uint64_t encodeFailure(MhdErrorCode code) noexcept {
  const std::uint64_t priority = retryable(code) ? 1U : 2U;
  return (priority << 8U) | (static_cast<std::uint64_t>(code) + 1U);
}

[[nodiscard]] MhdErrorCode decodeFailure(std::uint64_t word) noexcept {
  const std::uint64_t code = (word & 0xFFU);
  if (code == 0U || code > static_cast<std::uint64_t>(MhdErrorCode::kMpiEpochMismatch) + 1U) {
    return MhdErrorCode::kInvalidField;
  }
  return static_cast<MhdErrorCode>(code - 1U);
}

[[nodiscard]] std::size_t faceIndex(const MhdPatchGeometry& geometry, std::size_t axis,
                                    std::int64_t i, std::int64_t j, std::int64_t k) noexcept {
  const auto ui = static_cast<std::size_t>(i);
  const auto uj = static_cast<std::size_t>(j);
  const auto uk = static_cast<std::size_t>(k);
  return axis == 0U ? geometry.faceIndexX(ui, uj, uk)
                    : (axis == 1U ? geometry.faceIndexY(ui, uj, uk) : geometry.faceIndexZ(ui, uj, uk));
}

[[nodiscard]] std::size_t edgeIndex(const MhdPatchGeometry& geometry, std::size_t axis,
                                    std::int64_t i, std::int64_t j, std::int64_t k) noexcept {
  const auto ui = static_cast<std::size_t>(i);
  const auto uj = static_cast<std::size_t>(j);
  const auto uk = static_cast<std::size_t>(k);
  return axis == 0U ? geometry.edgeIndexX(ui, uj, uk)
                    : (axis == 1U ? geometry.edgeIndexY(ui, uj, uk) : geometry.edgeIndexZ(ui, uj, uk));
}

[[nodiscard]] std::span<double> emfLane(MhdEdgeEmfStorage& emf, std::size_t axis) noexcept {
  return axis == 0U ? emf.emfX() : (axis == 1U ? emf.emfY() : emf.emfZ());
}

[[nodiscard]] std::span<const double> emfLane(const MhdEdgeEmfStorage& emf,
                                              std::size_t axis) noexcept {
  return axis == 0U ? emf.emfX() : (axis == 1U ? emf.emfY() : emf.emfZ());
}

[[nodiscard]] double faceArea(const MhdPatchGeometry& geometry, std::size_t axis) noexcept {
  return axis == 0U ? geometry.faceAreaX()
                    : (axis == 1U ? geometry.faceAreaY() : geometry.faceAreaZ());
}

[[nodiscard]] std::size_t extentAlong(const MhdPatchGeometry& geometry, std::size_t axis) noexcept {
  return axis == 0U ? geometry.nx : (axis == 1U ? geometry.ny : geometry.nz);
}

void copyLane(std::span<double> to, std::span<const double> from) noexcept {
  std::copy(from.begin(), from.end(), to.begin());
}

void copyEdgeField(MhdEdgeEmfStorage& to, const MhdEdgeEmfStorage& from) noexcept {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    copyLane(emfLane(to, axis), emfLane(from, axis));
  }
}

void copyRecords(MhdBoundaryFaceFluxes& to, const MhdBoundaryFaceFluxes& from) noexcept {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    for (std::size_t side = 0; side < 2U; ++side) {
      copyLane(to.values[axis][side].span(), from.values[axis][side].span());
    }
  }
}

void copyRecords(MhdBoundaryFaceEnergyFluxes& to, const MhdBoundaryFaceEnergyFluxes& from) noexcept {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    for (std::size_t side = 0; side < 2U; ++side) {
      copyLane(to.values[axis][side].span(), from.values[axis][side].span());
    }
  }
}

void zeroRecords(MhdBoundaryFaceFluxes& records) noexcept {
  for (auto& axis : records.values) {
    for (MhdDoubleArray& lane : axis) {
      lane.assignFill(0.0);
    }
  }
}

void zeroRecords(MhdBoundaryFaceEnergyFluxes& records) noexcept {
  for (auto& axis : records.values) {
    for (MhdDoubleArray& lane : axis) {
      lane.assignFill(0.0);
    }
  }
}

// target = alpha * base + beta * target + weight * add, lane-wise.
template <class Records>
void combineRecords(Records& target, const Records& base, double alpha, double beta,
                    const Records* add, double weight) noexcept {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    for (std::size_t side = 0; side < 2U; ++side) {
      std::span<double> t = target.values[axis][side].span();
      const std::span<const double> b = base.values[axis][side].span();
      for (std::size_t index = 0; index < t.size(); ++index) {
        double value = alpha * b[index] + beta * t[index];
        if (add != nullptr) {
          value += weight * add->values[axis][side][index];
        }
        t[index] = value;
      }
    }
  }
}

// Maximum oriented flux imbalance per cell (no allocation).
[[nodiscard]] double maxFluxImbalance(const MhdPatchGeometry& geometry, std::span<const double> phi_x,
                                      std::span<const double> phi_y,
                                      std::span<const double> phi_z) noexcept {
  double maximum = 0.0;
  for (std::size_t k = 0; k < geometry.nz; ++k) {
    for (std::size_t j = 0; j < geometry.ny; ++j) {
      for (std::size_t i = 0; i < geometry.nx; ++i) {
        const double imbalance =
            phi_x[geometry.faceIndexX(i + 1U, j, k)] - phi_x[geometry.faceIndexX(i, j, k)] +
            phi_y[geometry.faceIndexY(i, j + 1U, k)] - phi_y[geometry.faceIndexY(i, j, k)] +
            phi_z[geometry.faceIndexZ(i, j, k + 1U)] - phi_z[geometry.faceIndexZ(i, j, k)];
        if (!std::isfinite(imbalance)) {
          return std::numeric_limits<double>::infinity();
        }
        maximum = std::max(maximum, std::abs(imbalance));
      }
    }
  }
  return maximum;
}

[[nodiscard]] double minmod(double a, double b) noexcept {
  if (a * b <= 0.0) {
    return 0.0;
  }
  return a > 0.0 ? std::min(a, b) : std::max(a, b);
}

[[nodiscard]] std::array<double, 9> packPrimitive(const MhdPrimitiveState& w) noexcept {
  return {w.rho_comoving, w.vel_x_peculiar, w.vel_y_peculiar, w.vel_z_peculiar,
          w.pressure_comoving, w.bx_comoving, w.by_comoving, w.bz_comoving,
          w.metallicity_mass_fraction};
}

[[nodiscard]] MhdPrimitiveState unpackPrimitive(const double* v) noexcept {
  MhdPrimitiveState w{};
  w.rho_comoving = v[0];
  w.vel_x_peculiar = v[1];
  w.vel_y_peculiar = v[2];
  w.vel_z_peculiar = v[3];
  w.pressure_comoving = v[4];
  w.bx_comoving = v[5];
  w.by_comoving = v[6];
  w.bz_comoving = v[7];
  w.metallicity_mass_fraction = v[8];
  return w;
}

// RAII interval transaction: restores the rollback image unless committed.
template <class Restore>
class RollbackGuard {
 public:
  explicit RollbackGuard(Restore restore) noexcept : m_restore(restore) {}
  RollbackGuard(const RollbackGuard&) = delete;
  RollbackGuard& operator=(const RollbackGuard&) = delete;
  ~RollbackGuard() {
    if (m_active) {
      m_restore();
    }
  }
  void commit() noexcept { m_active = false; }

 private:
  Restore m_restore;
  bool m_active = true;
};

// MHD-21A: a tile stores its own edges. Along each transverse axis it takes
// planes [first, first + extent); only the last tile also takes the upper
// patch plane, so every patch edge is written once.
void copyOwnedEdges(MhdEdgeEmfStorage& to, const MhdEdgeEmfStorage& from,
                    const MhdPatchGeometry& patch, const MhdPatchGeometry& tile,
                    const std::array<std::size_t, 3>& first) noexcept {
  const std::array<std::size_t, 3> n{patch.nx, patch.ny, patch.nz};
  const std::array<std::size_t, 3> t{tile.nx, tile.ny, tile.nz};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::span<const double> source = emfLane(from, axis);
    std::span<double> target = emfLane(to, axis);
    std::array<std::size_t, 3> count = t;
    for (std::size_t other = 0; other < 3U; ++other) {
      if (other != axis && first[other] + t[other] == n[other]) {
        ++count[other];
      }
    }
    for (std::size_t k = 0; k < count[2]; ++k) {
      for (std::size_t j = 0; j < count[1]; ++j) {
        for (std::size_t i = 0; i < count[0]; ++i) {
          target[edgeIndex(patch, axis, static_cast<std::int64_t>(first[0] + i),
                           static_cast<std::int64_t>(first[1] + j),
                           static_cast<std::int64_t>(first[2] + k))] =
              source[edgeIndex(tile, axis, static_cast<std::int64_t>(i),
                               static_cast<std::int64_t>(j), static_cast<std::int64_t>(k))];
        }
      }
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

MhdLevelStepper::MhdLevelStepper(MhdNumericsPolicy policy, MhdLevelDomain domain,
                                 std::vector<MhdLevelPatchBinding> patches,
                                 std::vector<MhdRemotePatchDescriptor> remote_patches,
                                 MhdLevelStepperConfig config)
    : m_policy(policy), m_operator(policy), m_domain(domain), m_config(config) {
  m_transport = m_config.transport != nullptr ? m_config.transport : &m_serial_transport;
  if (m_config.batch_patches == 0U || m_config.batch_patches > k_max_batch_slots) {
    throw MhdError(MhdErrorCode::kInvalidField,
                   makeContext("mhd_level_stepper", "batch_patches must lie in [1, 64]"));
  }
  if (m_config.comm_budget_bytes == 0U ||
      m_config.comm_budget_bytes > k_mhd_max_comm_budget_bytes_per_rank) {
    throw MhdError(MhdErrorCode::kInvalidField,
                   makeContext("mhd_level_stepper",
                               "communication budget must lie in (0, 128 MiB] (PERF 8.1)"));
  }
  m_local.reserve(patches.size());
  for (MhdLevelPatchBinding& binding : patches) {
    PatchRuntime runtime{};
    runtime.binding = binding;
    m_local.push_back(std::move(runtime));
  }
  const bool dual = m_config.dual_energy.has_value();
  if (dual && (!(m_config.dual_energy->eta > 0.0) || !std::isfinite(m_config.dual_energy->eta) ||
               !(m_config.dual_energy->eta2 >= 0.0) || !std::isfinite(m_config.dual_energy->eta2))) {
    throw MhdError(MhdErrorCode::kInvalidField,
                   makeContext("mhd_level_stepper", "dual-energy thresholds must be positive"));
  }
  for (const PatchRuntime& patch : m_local) {
    if (patch.binding.gas != nullptr && patch.binding.gas->hasEntropy() != dual) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper",
                                 "gas entropy lane disagrees with the dual-energy setting"));
    }
  }
  const bool cosmic_rays = m_config.cosmic_ray_lane;
  if (m_config.cosmic_ray_diffusion) {
    const MhdCosmicRayDiffusion& d = *m_config.cosmic_ray_diffusion;
    const auto valid = [](double v) { return std::isfinite(v) && v >= 0.0; };
    if (!cosmic_rays || !valid(d.kappa_parallel) || !valid(d.kappa_perpendicular) ||
        !valid(d.weak_field_threshold) || !(d.cfl > 0.0 && d.cfl <= 1.0)) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper", "invalid cosmic ray diffusion settings"));
    }
  }
  for (const PatchRuntime& patch : m_local) {
    if (patch.binding.gas != nullptr && patch.binding.gas->hasCosmicRays() != cosmic_rays) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper",
                                 "gas cosmic ray lane disagrees with the cosmic_ray_lane setting"));
    }
  }
  if (m_transport->size() > 1) {
    const std::uint64_t here = cosmic_rays ? 1U : 0U;
    const std::uint64_t any = m_transport->allreduceMaxUint64(here);
    const std::uint64_t none = m_transport->allreduceMaxUint64(1U - here);
    if (any != 0U && none != 0U) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper", "ranks disagree on the cosmic ray setting"));
    }
  }
  if (m_transport->size() > 1) {
    const std::uint64_t here = dual ? 1U : 0U;
    const std::uint64_t any = m_transport->allreduceMaxUint64(here);
    const std::uint64_t none = m_transport->allreduceMaxUint64(1U - here);
    if (any != 0U && none != 0U) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper", "ranks disagree on the dual-energy setting"));
    }
  }
  m_gas_lanes = MhdGasStateSoa::k_lane_count + (dual ? 1U : 0U) + (cosmic_rays ? 1U : 0U);
  m_record_width = m_gas_lanes + (cosmic_rays ? 1U : 0U);
  m_cell_values = crValueOffset() + (cosmic_rays ? 1U : 0U);
  buildTopology(std::move(remote_patches));
  const std::size_t slots =
      std::min<std::size_t>(m_config.batch_patches, std::max<std::size_t>(m_local.size(), 1U));
  m_slots.resize(m_local.empty() ? 0U : slots);
  if (m_config.tile_cells != 0U) {
    if (!m_config.tiled_execution || m_config.tile_cells < internal::k_min_tile_cells ||
        m_config.tile_cells > internal::k_max_tile_cells ||
        m_config.tile_cells < m_policy.ghostCells()) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper",
                                 "tile_cells requires tiled_execution and lies in [4, 32]"));
    }
    setTiling(m_config.tile_cells, m_config.batch_patches);
  }
  m_communication_cap = m_config.comm_budget_bytes;
}

std::span<double> MhdLevelStepper::faceLane(PatchRuntime& patch, std::size_t axis) noexcept {
  return axis == 0U ? patch.binding.faces.phi_x
                    : (axis == 1U ? patch.binding.faces.phi_y : patch.binding.faces.phi_z);
}

std::span<const double> MhdLevelStepper::faceLane(const PatchRuntime& patch,
                                                  std::size_t axis) const noexcept {
  return axis == 0U ? patch.binding.faces.phi_x
                    : (axis == 1U ? patch.binding.faces.phi_y : patch.binding.faces.phi_z);
}

const MhdEdgeEmfStorage& MhdLevelStepper::edgeIntegral(std::size_t index) const {
  return m_local.at(index).integral;
}

const MhdBoundaryFaceFluxes& MhdLevelStepper::boundaryGasFluxIntegral(std::size_t index) const {
  return m_local.at(index).gas_integral;
}

const MhdBoundaryFaceEnergyFluxes& MhdLevelStepper::boundaryEnergyFluxIntegral(
    std::size_t index) const {
  return m_local.at(index).energy_integral;
}

// ---------------------------------------------------------------------------
// Collective error agreement and exchange framework
// ---------------------------------------------------------------------------

void MhdLevelStepper::agree(const std::exception_ptr& local_failure, std::string_view phase) {
  // Pass 20A (R20-02): a communicator fault is terminal. Its peers may never
  // reach this vote, so it is propagated unchanged and unvoted.
  core::rethrowTerminalCommunicatorFault(local_failure);
  std::uint64_t local_word = 0U;
  // Exception classification must not allocate before the vote.
  if (local_failure) {
    try {
      std::rethrow_exception(local_failure);
    } catch (const MhdError& error) {
      local_word = encodeFailure(error.code());
    } catch (const core::MemoryAdmissionError&) {
      local_word = encodeFailure(MhdErrorCode::kMemoryBudgetExceeded);
    } catch (const std::bad_alloc&) {
      local_word = encodeFailure(MhdErrorCode::kMemoryBudgetExceeded);
    } catch (...) {
      local_word = encodeFailure(MhdErrorCode::kInvalidField);
    }
  }
  const std::uint64_t global_word =
      m_transport->size() > 1 ? m_transport->allreduceMaxUint64(local_word) : local_word;
  if (global_word == 0U) {
    return;
  }
  const MhdErrorCode code = decodeFailure(global_word);
  const char* local_detail = nullptr;
  if (local_failure && local_word == global_word) {
    try {
      std::rethrow_exception(local_failure);
    } catch (const MhdError&) {
      throw;
    } catch (const std::exception& error) {
      local_detail = error.what();
    } catch (...) {
      local_detail = "unknown failure";
    }
  }
  MhdFailureContext context = makeContext(
      "mhd_level_stepper",
      std::string("collective failure during ") + std::string(phase) +
          (local_detail == nullptr ? std::string(" (raised on another rank)")
                                   : std::string(": ") + local_detail));
  context.rank = m_transport->rank();
  throw MhdError(code, std::move(context));
}

template <class Fn>
void MhdLevelStepper::collective(std::string_view phase, Fn&& fn) {
  std::exception_ptr failure;
  try {
    fn();
  } catch (...) {
    failure = std::current_exception();
  }
  agree(failure, phase);
}

namespace {
constexpr std::size_t k_header_bytes = k_header_words * sizeof(std::uint64_t);

[[nodiscard]] std::uint64_t orderedInt(std::int64_t value) noexcept {
  return static_cast<std::uint64_t>(value) ^ (1ULL << 63U);
}

[[nodiscard]] std::uint64_t wireValueBytes(std::uint64_t values) {
  return core::checkedMemoryBytesMultiply(values, sizeof(double), "MHD exchange values");
}

[[nodiscard]] std::uint64_t addExchangeBytes(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesAdd(a, b, "MHD communication live set");
}

[[nodiscard]] std::uint64_t wireBytes(std::uint64_t values) {
  return values == 0U ? 0U : addExchangeBytes(k_header_bytes, wireValueBytes(values));
}
}  // namespace

void MhdLevelStepper::injectFault(std::string_view seam) const {
  if (m_config.test_fault_injection) m_config.test_fault_injection(seam);
}

bool MhdLevelStepper::exchangeItemCrossesRank(const Item& item) const noexcept {
  return m_topo[item.src].owner_rank != m_topo[item.dst].owner_rank;
}

MhdLevelStepper::RoundKey MhdLevelStepper::roundKey(std::uint64_t phase_id,
                                                    const Item& item) const noexcept {
  RoundKey key{};
  key[0] = item.dst;
  if (phase_id == 1U) {
    key[1] = item.ordinal;
    return key;
  }
  key[1] = (static_cast<std::uint64_t>(item.kind) << 8U) | item.axis;
  key[2] = ~m_topo[item.src].patch_id;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    key[3U + axis] = orderedInt(item.src_offset[axis]);
    key[6U + axis] = orderedInt(item.dst_box.lo[axis]);
    key[9U + axis] = orderedInt(item.dst_box.hi[axis]);
  }
  return key;
}

MhdLevelStepper::RoundKey MhdLevelStepper::minimumRoundKey(RoundKey local) {
  // Elect one lexicographic key using scalar reductions. Once a rank loses
  // the prefix it supplies the sentinel for all remaining words.
  RoundKey agreed{};
  bool candidate = true;
  for (std::size_t word = 0; word < agreed.size(); ++word) {
    agreed[word] = ~m_transport->allreduceMaxUint64(candidate ? ~local[word] : 0U);
    if (word == 0U && agreed[word] == std::numeric_limits<std::uint64_t>::max()) return local;
    candidate = candidate && local[word] == agreed[word];
  }
  return agreed;
}

std::uint64_t MhdLevelStepper::communicationMetadataBytes() const {
  return m_transport->size() <= 1 ? 0U : core::checkedMemoryBytesMultiply(
      static_cast<std::uint64_t>(m_transport->size()),
      sizeof(ExchangePeer) + sizeof(std::span<const std::uint8_t>), "MHD peer workspace");
}

std::uint64_t MhdLevelStepper::communicationCapacityBytes() const noexcept {
  // Between exchanges only the two exact-size peer tables are retained.
  return m_communication.peers == nullptr ? 0U :
      static_cast<std::uint64_t>(m_transport->size()) *
          (sizeof(ExchangePeer) + sizeof(std::span<const std::uint8_t>));
}

MhdLevelStepper::CommunicationWorkspace MhdLevelStepper::makeCommunicationWorkspace(
    core::MemoryGovernor* governor, std::uint64_t cap) const {
  CommunicationWorkspace workspace;
  if (m_transport->size() <= 1) return workspace;
  const auto bytes = communicationMetadataBytes();
  const auto workspace_minimum = addExchangeBytes(bytes, m_transport->minimumStreamingBytes(0U, 0U));
  if (cap < workspace_minimum) {
    throw core::MemoryAdmissionError("MHD communication cap cannot fit peer metadata");
  }
  if (governor != nullptr) {
    workspace.lease = governor->reserve(core::MemoryClass::kCommunication, bytes,
                                        "mhd_level.exchange_peers");
    workspace.lease.commit();
  }
  const auto world = static_cast<std::size_t>(m_transport->size());
  workspace.peers = std::make_unique<ExchangePeer[]>(world);
  workspace.views = std::make_unique<std::span<const std::uint8_t>[]>(world);
  return workspace;
}

std::uint64_t MhdLevelStepper::communicationCredit() const {
  const auto existing = communicationCapacityBytes();
  const auto remaining = m_communication_cap > existing ? m_communication_cap - existing : 0U;
  return m_admission_governor == nullptr ? remaining :
      std::min(remaining, m_admission_governor->availableAdmissionBytes());
}

template <class Packer, class Applier, class Direct>
void MhdLevelStepper::runItems(std::uint64_t phase_id, std::span<const Item> items, Packer&& pack,
                               Applier&& apply, Direct&& direct, bool remote_only) {
  ++m_exchange_phases;
  const auto run = [&](std::span<const Item> round) {
    const auto phase_word = (phase_id << 32U) ^ (m_phase_counter++ & 0xFFFFFFFFULL);
    if (!runItemsRound(phase_word, round, pack, apply, direct, remote_only)) return false;
    ++m_exchange_round_count;
    return true;
  };
  if (m_transport->size() <= 1) {
    run(items);
    return;
  }
  collective("exchange peer workspace", [&]() {
    if (m_communication.peers == nullptr) {
      requireModeAdmitted({});
      m_communication = makeCommunicationWorkspace(m_admission_governor, m_communication_cap);
    }
  });
  const auto world = static_cast<std::size_t>(m_transport->size());
  const auto peers = std::span(m_communication.peers.get(), world);
  constexpr auto no_word = std::numeric_limits<std::uint64_t>::max();
  RoundKey no_boundary{};
  no_boundary.fill(no_word);
  const bool compare_only = phase_id == 42U || phase_id == 43U;

  std::size_t begin = 0U;
  auto round_credit_cap = k_mhd_max_comm_budget_bytes_per_rank;
  const auto shrink_round = [&]() {
    if (round_credit_cap == 0U) {
      throw MhdError(MhdErrorCode::kMemoryBudgetExceeded,
                     makeContext("mhd_level_exchange", "minimum exchange workspace refused"));
    }
    round_credit_cap /= 2U;
  };
  for (;;) {
    RoundKey proposal = no_boundary;
    bool isolate = false;
    collective("exchange round boundary", [&]() {
      injectFault("exchange.boundary");
      const auto credit = std::min(communicationCredit(), round_credit_cap);
      const auto fixed = m_transport->minimumStreamingBytes(0U, 0U);
      auto bytes = fixed;
      for (auto& peer : peers) {
        peer.send_values = 0U;
        peer.decoder.expected_values = 0U;
      }
      for (std::size_t i = begin; i < items.size(); ++i) {
        const auto& item = items[i];
        if (!compare_only && item.ordered == 2U) {
          proposal = roundKey(phase_id, item);
          isolate = true;
          break;
        }
        if (!exchangeItemCrossesRank(item)) continue;
        const bool sends = m_topo[item.src].local != k_npos;
        auto& values = sends ? peers[static_cast<std::size_t>(m_topo[item.dst].owner_rank)].send_values
                             : peers[static_cast<std::size_t>(m_topo[item.src].owner_rank)].decoder.expected_values;
        const auto count = itemValueCount(item);
        const auto increment = addExchangeBytes(wireValueBytes(count),
                                                 values == 0U ? k_header_bytes : 0U);
        const auto staging = sends ? increment : (remote_only ? 0U : wireValueBytes(count));
        const auto next = addExchangeBytes(bytes, addExchangeBytes(increment, staging));
        if (next > credit) {
          proposal = roundKey(phase_id, item);
          isolate = bytes == fixed;
          break;
        }
        values = addExchangeBytes(values, count);
        bytes = next;
      }
    });

    const auto boundary = minimumRoundKey(proposal);
    if (boundary == no_boundary) {
      if (run(items.subspan(begin))) return;
      shrink_round();
      continue;
    }

    std::size_t end = begin;
    while (end < items.size() && roundKey(phase_id, items[end]) < boundary) ++end;
    if (m_transport->allreduceMaxUint64(end != begin ? 1U : 0U) != 0U) {
      if (!run(items.subspan(begin, end - begin))) {
        shrink_round();
        continue;
      }
    }
    begin = end;
    if (m_transport->allreduceMaxUint64(isolate && proposal == boundary ? 1U : 0U) == 0U) {
      continue;
    }

    const Item* parent = begin < items.size() && roundKey(phase_id, items[begin]) == boundary
        ? &items[begin] : nullptr;
    // One globally ordered item. Its sender and receiver use the same value
    // limit even when their caps or governor headroom differ. Ranks without
    // the item still participate in every fragment exchange.
    std::uint64_t element_cap = no_word;
    std::uint64_t transferred = 0U;
    const bool remote = parent != nullptr && exchangeItemCrossesRank(*parent);
    std::uint64_t local_elements = 0U;
    collective("exchange parent extent", [&]() {
      if (parent != nullptr) local_elements = remote ? itemElementCount(*parent) : 1U;
    });
    const auto total_elements = m_transport->allreduceMaxUint64(local_elements);
    while (transferred < total_elements) {
      std::uint64_t elements = element_cap;
      std::uint64_t values_per_element = 0U;
      collective("exchange fragment credit", [&]() {
        if (!remote) return;
        const bool sends = m_topo[parent->src].local != k_npos;
        values_per_element = itemValueCount(*parent) / local_elements;
        if (values_per_element == 0U) {
          throw std::logic_error("MHD exchange item has no wire element");
        }
        const auto unit = wireValueBytes(values_per_element);
        const bool stages = !sends && !remote_only;
        const auto credit = communicationCredit();
        const auto fixed = m_transport->minimumStreamingBytes(sends ? 1U : 0U, sends ? 0U : 1U);
        const auto minimum = addExchangeBytes(fixed, sends ? k_header_bytes : 0U);
        const auto unit_caller = (sends || stages) ? unit : 0U;
        if (addExchangeBytes(minimum, unit_caller) > credit) {
          // A node headroom sample is advisory. Give the protocol minimum
          // an actual matched reservation attempt before refusing it.
          elements = std::min<std::uint64_t>(elements, 1U);
          return;
        }
        // Prefer full wire buffering when affordable. The low-level cursor
        // can run with even one byte per active peer.
        const auto preferred = addExchangeBytes(minimum, k_header_bytes);
        const auto unit_with_wire = addExchangeBytes(unit_caller, unit);
        if (credit >= addExchangeBytes(preferred, unit_with_wire)) {
          elements = std::min(elements, (credit - preferred) / unit_with_wire);
        } else if (unit_caller != 0U) {
          elements = std::min(elements, (credit - minimum) / unit_caller);
        }
      });
      elements = ~m_transport->allreduceMaxUint64(~elements);

      Item fragment{};
      std::uint64_t local_count = 0U;
      collective("exchange fragment geometry", [&]() {
        if (parent == nullptr) return;
        fragment = *parent;
        local_count = local_elements;
        if (!remote || (transferred == 0U && elements >= local_elements)) return;

        // One contiguous range in (k, j, i) order. Prefer complete planes,
        // then rows, then a range of values. Recompute from the committed
        // offset when credit shrinks, so completed fragments stay completed.
        const auto nx = static_cast<std::uint64_t>(parent->dst_box.hi[0]) -
            static_cast<std::uint64_t>(parent->dst_box.lo[0]);
        const auto ny = static_cast<std::uint64_t>(parent->dst_box.hi[1]) -
            static_cast<std::uint64_t>(parent->dst_box.lo[1]);
        const auto plane = core::checkedMemoryBytesMultiply(nx, ny, "MHD halo plane");
        const std::array<std::uint64_t, 3> offset{
            transferred % nx, (transferred / nx) % ny, transferred / plane};
        std::array<std::uint64_t, 3> extent{1U, 1U, 1U};
        if (offset[0] == 0U && offset[1] == 0U && elements >= plane) {
          extent = {nx, ny, std::min((total_elements - transferred) / plane, elements / plane)};
        } else if (offset[0] == 0U && elements >= nx) {
          extent = {nx, std::min(ny - offset[1], elements / nx), 1U};
        } else {
          extent[0] = std::min(nx - offset[0], elements);
        }
        for (std::size_t axis = 0U; axis < extent.size(); ++axis) {
          fragment.dst_box.lo[axis] += static_cast<std::int64_t>(offset[axis]);
          fragment.dst_box.hi[axis] = fragment.dst_box.lo[axis] + static_cast<std::int64_t>(extent[axis]);
        }
        local_count = itemElementCount(fragment);
        if (phase_id == 1U) {
          fragment.import_offset = addExchangeBytes(fragment.import_offset,
              core::checkedMemoryBytesMultiply(transferred, values_per_element,
                                               "MHD halo fragment offset"));
        }
      });
      const auto count = m_transport->allreduceMaxUint64(local_count);
      if (count == 0U || count > total_elements - transferred) {
        throw MhdError(MhdErrorCode::kMpiEpochMismatch,
                       makeContext("mhd_level_exchange", "fragment does not advance its parent item"));
      }
      if (!run(parent != nullptr ? std::span<const Item>(&fragment, 1U) : std::span<const Item>{})) {
        if (count <= 1U) {
          throw MhdError(MhdErrorCode::kMemoryBudgetExceeded,
                         makeContext("mhd_level_exchange", "minimum fragment workspace refused"));
        }
        element_cap = count / 2U;
        continue;
      }
      transferred += count;
      element_cap = no_word;
    }
    if (parent != nullptr) ++begin;
  }
}

template <class Packer, class Applier, class Direct>
bool MhdLevelStepper::runItemsRound(std::uint64_t phase_word, std::span<const Item> items,
                                    Packer&& pack, Applier&& apply, Direct&& direct,
                                    bool remote_only) {
  const int world = m_transport->size();
  const int me = m_transport->rank();
  const auto peer_count = static_cast<std::size_t>(world > 1 ? world : 0);
  const std::span peers(m_communication.peers.get(), peer_count);
  const std::span views(m_communication.views.get(), peer_count);
  core::MemoryReservation staging_lease;
  core::MemoryReservation transport_minimum_lease;
  std::unique_ptr<double[]> receive_staging;
  std::unique_ptr<std::uint8_t[]> send_staging;
  RollbackGuard release_staging([&]() noexcept {
    for (std::size_t rank = 0U; rank < peers.size(); ++rank) {
      views[rank] = {};
      peers[rank].decoder = {};
    }
  });
  static_assert(k_header_bytes == sizeof(PeerDecoder::header));
  const auto receives_from = [&](const Item& item, std::size_t rank) {
    const TopoPatch& src = m_topo[item.src];
    return m_topo[item.dst].local != k_npos && src.local == k_npos &&
        static_cast<std::size_t>(src.owner_rank) == rank;
  };
  const auto epoch_failure = [&](std::string detail, std::size_t rank) {
    MhdFailureContext context = makeContext("mhd_level_exchange", std::move(detail));
    context.rank = static_cast<std::int64_t>(rank);
    return MhdError(MhdErrorCode::kMpiEpochMismatch, std::move(context));
  };
  if (world > 1) {
    std::exception_ptr failure;
    MhdStreamingExchangeLimits limits{};
    std::uint64_t staging_values = 0U;
    std::uint64_t sent_wire = 0U;
    std::uint64_t receive_bytes = 0U;
    bool refused = false;
    try {
      injectFault("exchange.packing");
      // (a) Sizes only: send values per destination rank, receiver plan per
      // source (expected values, ordered-region and scratch extents).
      for (auto& peer : peers) {
        peer.send_values = 0U;
        peer.decoder = {};
      }
      for (const Item& item : items) {
        const TopoPatch& src = m_topo[item.src];
        const TopoPatch& dst = m_topo[item.dst];
        const std::size_t count = itemValueCount(item);
        if (src.local != k_npos && dst.owner_rank != me) {
          auto& values = peers[static_cast<std::size_t>(dst.owner_rank)].send_values;
          values = addExchangeBytes(values, count);
        }
        if (dst.local != k_npos && src.local == k_npos) {
          PeerDecoder& decoder = peers[static_cast<std::size_t>(src.owner_rank)].decoder;
          decoder.expected_values = addExchangeBytes(decoder.expected_values, count);
          if (direct(item) == nullptr) {
            if (item.ordered != 0U) {
              decoder.ordered_cursor = addExchangeBytes(decoder.ordered_cursor, count);  // ordered extent (sizing pass)
            } else {
              decoder.scratch_values = std::max<std::uint64_t>(decoder.scratch_values, count);
            }
          }
        }
      }
      std::size_t sending_peers = 0U;
      std::size_t receiving_peers = 0U;
      for (auto& peer : peers) {
        auto& decoder = peer.decoder;
        decoder.ordered_base = staging_values;
        staging_values = addExchangeBytes(staging_values, decoder.ordered_cursor);
        decoder.ordered_cursor = decoder.ordered_base;
        decoder.ordered_read = decoder.ordered_base;
        decoder.scratch_base = staging_values;
        staging_values = addExchangeBytes(staging_values, decoder.scratch_values);
        sent_wire = addExchangeBytes(sent_wire, wireBytes(peer.send_values));
        sending_peers += peer.send_values != 0U;
        receiving_peers += decoder.expected_values != 0U;
      }
      receive_bytes = wireValueBytes(staging_values);
      const auto caller_bytes = addExchangeBytes(sent_wire, receive_bytes);
      const auto minimum_transport = m_transport->minimumStreamingBytes(sending_peers, receiving_peers);
      const auto combined = addExchangeBytes(
          communicationCapacityBytes(), addExchangeBytes(caller_bytes, minimum_transport));
      refused = combined > m_communication_cap;
      if (!refused && m_admission_governor != nullptr) {
        try {
          if (caller_bytes != 0U) {
            staging_lease = m_admission_governor->reserve(
                core::MemoryClass::kCommunication, caller_bytes, "mhd_level.exchange_staging");
            staging_lease.commit();
          }
          m_comm_peak_bytes = std::max(m_comm_peak_bytes,
              addExchangeBytes(communicationCapacityBytes(), caller_bytes));
          if (minimum_transport != 0U) {
            transport_minimum_lease = m_admission_governor->reserve(
                core::MemoryClass::kCommunication, minimum_transport, "mhd_level.exchange_transport");
            transport_minimum_lease.commit();
          }
          m_comm_peak_bytes = std::max(m_comm_peak_bytes, combined);
        } catch (const core::MemoryAdmissionError&) {
          refused = true;
        }
      }
    } catch (...) {
      failure = std::current_exception();
    }
    agree(failure, "exchange round preparation");
    // No payload storage, values or stage state have changed. Return the
    // same refusal on every rank so the scheduler can retry a smaller round.
    if (m_transport->allreduceMaxUint64(refused ? 1U : 0U) != 0U) return false;
    try {
      if (staging_values != 0U) {
        receive_staging = std::make_unique_for_overwrite<double[]>(
            static_cast<std::size_t>(staging_values));
      }
      if (sent_wire != 0U) {
        send_staging = std::make_unique_for_overwrite<std::uint8_t[]>(static_cast<std::size_t>(sent_wire));
      }
      std::size_t send_offset = 0U;
      for (std::size_t rank = 0; rank < peers.size(); ++rank) {
        auto& peer = peers[rank];
        const auto need = static_cast<std::size_t>(wireBytes(peer.send_values));
        if (need == 0U) continue;
        peer.send_begin = send_offset;
        send_offset += need;
        peer.send_cursor = k_header_bytes;
        views[rank] = {send_staging.get() + peer.send_begin, need};
        const std::array<std::uint64_t, k_header_words> header{
            k_payload_magic, phase_word, m_config.hierarchy_epoch, peer.send_values};
        std::memcpy(send_staging.get() + peer.send_begin, header.data(), sizeof(header));
      }
      for (const Item& item : items) {
        const TopoPatch& src = m_topo[item.src];
        const TopoPatch& dst = m_topo[item.dst];
        if (src.local == k_npos || dst.owner_rank == me) continue;
        const auto rank = static_cast<std::size_t>(dst.owner_rank);
        auto& peer = peers[rank];
        const auto count = static_cast<std::size_t>(wireValueBytes(itemValueCount(item)));
        if (peer.send_cursor > views[rank].size() || count > views[rank].size() - peer.send_cursor) {
          throw epoch_failure("packed value count mismatch", rank);
        }
        pack(item, std::as_writable_bytes(std::span(send_staging.get() + peer.send_begin + peer.send_cursor, count)));
        peer.send_cursor += count;
      }

      // The exact retained peer table, send descriptor table and send/receive
      // backing allocations. MPI owns and admits its staging separately.
      limits.communication_cap_bytes = m_communication_cap;
      limits.span_storage_bytes = addExchangeBytes(
          sent_wire, core::checkedMemoryBytesMultiply(peer_count, sizeof(views[0]),
                                                     "MHD send descriptor table"));
      limits.coexisting_bytes = addExchangeBytes(
          receive_bytes, core::checkedMemoryBytesMultiply(peer_count, sizeof(ExchangePeer),
                                                          "MHD exchange peer table"));
      limits.governor = m_admission_governor;
      limits.allow_cap_only = !m_config.require_memory_admission && limits.governor == nullptr;
      limits.attempted_peak_bytes = &m_comm_peak_bytes;
      limits.send_backing = {send_staging.get(), static_cast<std::size_t>(sent_wire)};
      if (m_communication.lease.valid()) limits.caller_metadata = &m_communication.lease;
      if (staging_lease.valid()) limits.caller_values = &staging_lease;
      if (transport_minimum_lease.valid()) limits.transport_minimum = &transport_minimum_lease;
      m_comm_peak_bytes = std::max(m_comm_peak_bytes,
          addExchangeBytes(limits.span_storage_bytes, limits.coexisting_bytes));
      injectFault("exchange.transport_entry");
    } catch (...) {
      failure = std::current_exception();
    }
    agree(failure, "exchange packing");

    // (e) Incremental consumer: fragments of one source arrive in order.
    double* const staging = receive_staging.get();
    const auto open_item = [&](PeerDecoder& decoder, std::size_t source) {
      std::size_t index = decoder.next_scan;
      while (index < items.size() && !receives_from(items[index], source)) {
        ++index;
      }
      if (index == items.size()) {
        throw epoch_failure("received more values than the receiver plan consumes", source);
      }
      decoder.item = index;
      decoder.next_scan = index + 1U;
      const Item& item = items[index];
      decoder.item_values = itemValueCount(item);
      decoder.item_position = 0U;
      if (double* target = direct(item); target != nullptr) {
        decoder.mode = 1U;
        decoder.target = target;
      } else if (item.ordered != 0U) {
        if (decoder.ordered_cursor + decoder.item_values > decoder.scratch_base) {
          throw epoch_failure("ordered receive staging overrun", source);
        }
        decoder.mode = 2U;
        decoder.target = staging + decoder.ordered_cursor;
        decoder.ordered_cursor += decoder.item_values;
      } else {
        if (decoder.item_values > decoder.scratch_values) {
          throw epoch_failure("item receive scratch overrun", source);
        }
        decoder.mode = 3U;
        decoder.target = staging + decoder.scratch_base;
      }
    };
    const auto finish_item = [&](PeerDecoder& decoder) {
      if (decoder.mode == 3U) {
        apply(items[decoder.item], static_cast<const double*>(decoder.target));
      }
      decoder.mode = 0U;
      decoder.target = nullptr;
      decoder.item_values = 0U;
      decoder.item_position = 0U;
    };
    const auto consumer = [&](std::size_t source, std::size_t offset,
                                             std::span<const std::uint8_t> fragment) {
      if (source >= peers.size() || static_cast<int>(source) == me) {
        throw epoch_failure("fragment from an invalid source rank", source);
      }
      PeerDecoder& decoder = peers[source].decoder;
      if (offset != decoder.logical_bytes) {
        throw epoch_failure("out-of-order or gapped payload fragment", source);
      }
      if (decoder.logical_bytes == 0U) {
        injectFault("exchange.consume");
      } else {
        injectFault("exchange.consume_later");
        if ((phase_word >> 32U) == 1U) injectFault("exchange.halo.consume_later");
      }
      decoder.logical_bytes += fragment.size();
      const std::uint8_t* bytes = fragment.data();
      const std::size_t n = fragment.size();
      std::size_t pos = 0U;
      if (decoder.header_bytes < k_header_bytes) {
        const std::size_t take = std::min<std::size_t>(n, k_header_bytes - decoder.header_bytes);
        std::memcpy(decoder.header.data() + decoder.header_bytes, bytes, take);
        decoder.header_bytes += static_cast<std::uint32_t>(take);
        pos += take;
        if (decoder.header_bytes < k_header_bytes) {
          return;
        }
        std::array<std::uint64_t, k_header_words> header{};
        std::memcpy(header.data(), decoder.header.data(), sizeof(header));
        if (header[0] != k_payload_magic || header[1] != phase_word ||
            header[2] != m_config.hierarchy_epoch || header[3] != decoder.expected_values ||
            decoder.expected_values == 0U) {
          throw epoch_failure(
              "payload magic, phase, hierarchy epoch or count disagree with the receiver plan",
              source);
        }
      }
      while (pos < n) {
        if (decoder.mode == 0U) {
          open_item(decoder, source);
          if (decoder.item_values == 0U) {
            finish_item(decoder);  // empty item: nothing to decode
            continue;
          }
        }
        if (decoder.carry_bytes != 0U) {
          const std::size_t take = std::min<std::size_t>(sizeof(double) - decoder.carry_bytes, n - pos);
          std::memcpy(decoder.carry.data() + decoder.carry_bytes, bytes + pos, take);
          decoder.carry_bytes += static_cast<std::uint32_t>(take);
          pos += take;
          if (decoder.carry_bytes == sizeof(double)) {
            std::memcpy(decoder.target + decoder.item_position, decoder.carry.data(), sizeof(double));
            decoder.carry_bytes = 0U;
            ++decoder.item_position;
            ++decoder.decoded_values;
          }
        } else {
          const std::size_t whole = std::min<std::size_t>((n - pos) / sizeof(double),
                                                          decoder.item_values - decoder.item_position);
          if (whole != 0U) {
            std::memcpy(decoder.target + decoder.item_position, bytes + pos, whole * sizeof(double));
            pos += whole * sizeof(double);
            decoder.item_position += whole;
            decoder.decoded_values += whole;
          } else {
            const std::size_t take = n - pos;  // < one value: carry it
            std::memcpy(decoder.carry.data(), bytes + pos, take);
            decoder.carry_bytes = static_cast<std::uint32_t>(take);
            pos = n;
          }
        }
        if (decoder.mode != 0U && decoder.item_position == decoder.item_values) {
          finish_item(decoder);
        }
      }
    };
    failure = nullptr;
    try {
      m_comm_peak_bytes = std::max(m_comm_peak_bytes,
          m_transport->exchangeStreaming(views, limits, consumer));
    } catch (...) {
      failure = std::current_exception();  // the transport agreed it on every rank
    }
    if (failure == nullptr) {
      try {
        injectFault("exchange.receive");
        for (std::size_t rank = 0; rank < peers.size(); ++rank) {
          const PeerDecoder& decoder = peers[rank].decoder;
          m_bytes_sent = addExchangeBytes(m_bytes_sent, views[rank].size());
          m_bytes_received = addExchangeBytes(m_bytes_received, decoder.logical_bytes);
          if (static_cast<int>(rank) == me) {
            continue;
          }
          const auto expected_bytes = wireBytes(decoder.expected_values);
          if (decoder.logical_bytes != expected_bytes || decoder.decoded_values != decoder.expected_values ||
              decoder.carry_bytes != 0U || decoder.mode != 0U) {
            throw epoch_failure("received fewer values than the receiver plan requires", rank);
          }
        }
      } catch (...) {
        failure = std::current_exception();
      }
    }
    agree(failure, "exchange receive");
  }
  // (f) List-order pass: local items (in list order, as before) and ORDERED
  // remote items from their per-source staging. Direct and unordered remote
  // items were applied on arrival (they commute with every other item).
  std::exception_ptr failure;
  try {
    for (const Item& item : items) {
      const TopoPatch& src = m_topo[item.src];
      const TopoPatch& dst = m_topo[item.dst];
      if (dst.local == k_npos) {
        continue;
      }
      if (src.local != k_npos) {
        if (remote_only) {
          continue;
        }
        m_exchange_scratch.resize(itemValueCount(item));
        pack(item, std::as_writable_bytes(std::span(m_exchange_scratch)));
        apply(item, m_exchange_scratch.data());
        continue;
      }
      if (world <= 1 || src.owner_rank < 0 ||
          static_cast<std::size_t>(src.owner_rank) >= peers.size()) {
        throw epoch_failure("remote exchange item without a streaming source",
                            static_cast<std::size_t>(std::max(src.owner_rank, 0)));
      }
      if (direct(item) != nullptr || item.ordered == 0U) {
        continue;
      }
      PeerDecoder& decoder = peers[static_cast<std::size_t>(src.owner_rank)].decoder;
      const std::size_t count = itemValueCount(item);
      if (decoder.ordered_read + count > decoder.ordered_cursor) {
        throw epoch_failure("ordered staging holds fewer values than the receiver plan",
                            static_cast<std::size_t>(src.owner_rank));
      }
      apply(item, static_cast<const double*>(receive_staging.get() + decoder.ordered_read));
      decoder.ordered_read += count;
    }
    for (std::size_t rank = 0; rank < peers.size() && world > 1; ++rank) {
      if (peers[rank].decoder.ordered_read != peers[rank].decoder.ordered_cursor) {
        throw epoch_failure("ordered staging not fully consumed in list order", rank);
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  agree(failure, "exchange apply");
  return true;
}

// Values of one item computed from its (local) source patch canonical or
// stage state, appended in (k, j, i) order of the destination box.
void MhdLevelStepper::computeItemValues(const Item& item, double scale_factor,
                                        std::span<std::byte> out) const {
  const auto append = [&](std::span<const double> values) {
    const auto bytes = std::as_bytes(values);
    if (bytes.size() > out.size()) {
      throw std::logic_error("MHD exchange exceeded its planned value count");
    }
    std::memcpy(out.data(), bytes.data(), bytes.size());
    out = out.subspan(bytes.size());
  };
  const auto push = [&](double value) { append(std::span(&value, 1U)); };
  const PatchRuntime& source = m_local[m_topo[item.src].local];
  const MhdPatchGeometry& g = source.binding.geometry;
  const MhdGasStateSoa& gas = *source.binding.gas;
  const std::span<const double> phi_x = source.binding.faces.phi_x;
  const std::span<const double> phi_y = source.binding.faces.phi_y;
  const std::span<const double> phi_z = source.binding.faces.phi_z;
  const std::array<std::span<const double>, 3> phi{phi_x, phi_y, phi_z};
  const double inverse_sqrt_a = 1.0 / std::sqrt(scale_factor);
  const std::size_t axis = item.axis;
  const std::size_t t1 = (axis + 1U) % 3U;
  const std::size_t t2 = (axis + 2U) % 3U;
  const auto fail = [&](std::string detail) {
    MhdFailureContext context = makeContext("mhd_level_halo", std::move(detail));
    context.patch_id = source.binding.patch_id;
    context.geometry_generation = source.binding.geometry_generation;
    context.scale_factor = scale_factor;
    throw MhdError(MhdErrorCode::kNonPositiveState, std::move(context));
  };
  const auto direct_cell = [&](std::int64_t i, std::int64_t j, std::int64_t k) {
    const auto ui = static_cast<std::size_t>(i);
    const auto uj = static_cast<std::size_t>(j);
    const auto uk = static_cast<std::size_t>(k);
    if (m_halo_energy_mode) {
      const std::size_t cell = g.cellIndex(ui, uj, uk);
      std::array<double, 9> energy{};
      energy[0] = gas.rho()[cell];
      energy[4] = gas.totalEnergy()[cell];
      append(energy);
      for (std::size_t extra = 9U; extra < m_cell_values; ++extra) {
        push(0.0);
      }
      return;
    }
    MhdPrimitiveState w{};
    if (!m_operator.recoverCellPrimitive(
            gas.loadGas(g.cellIndex(ui, uj, uk)),
            MhdStepOperator::cellFieldFromFaces(g, phi_x, phi_y, phi_z, ui, uj, uk), scale_factor,
            w)) {
      fail("inadmissible source cell for a ghost/sample value (no floor applied)");
    }
    const std::array<double, 9> v = packPrimitive(w);
    append(v);
    if (m_config.particle_closure_lane) {
      // Pass 19: x = P / M_c of the source cell (current stage closure).
      const std::size_t cell = g.cellIndex(ui, uj, uk);
      push(source.closure_particle[cell] / source.closure_mass[cell]);
    }
    if (m_config.cosmic_ray_lane) {
      push(gas.cosmicRayEnergy()[g.cellIndex(ui, uj, uk)]);
    }
  };
  const auto restricted_cell = [&](std::int64_t i0, std::int64_t j0, std::int64_t k0) {
    MhdConservedState sum{};
    for (std::int64_t dk = 0; dk < 2; ++dk) {
      for (std::int64_t dj = 0; dj < 2; ++dj) {
        for (std::int64_t di = 0; di < 2; ++di) {
          sum += gas.loadGas(g.cellIndex(static_cast<std::size_t>(i0 + di),
                                         static_cast<std::size_t>(j0 + dj),
                                         static_cast<std::size_t>(k0 + dk)));
        }
      }
    }
    // Pass 19: extensive restriction of the particle closure.
    double particle_sum = 0.0;
    double mass_sum = 0.0;
    if (m_config.particle_closure_lane) {
      for (std::int64_t dk = 0; dk < 2; ++dk) {
        for (std::int64_t dj = 0; dj < 2; ++dj) {
          for (std::int64_t di = 0; di < 2; ++di) {
            const std::size_t cell = g.cellIndex(static_cast<std::size_t>(i0 + di),
                                                 static_cast<std::size_t>(j0 + dj),
                                                 static_cast<std::size_t>(k0 + dk));
            particle_sum += source.closure_particle[cell];
            mass_sum += source.closure_mass[cell];
          }
        }
      }
    }
    double cosmic_ray_sum = 0.0;
    if (m_config.cosmic_ray_lane) {
      for (std::int64_t dk = 0; dk < 2; ++dk) {
        for (std::int64_t dj = 0; dj < 2; ++dj) {
          for (std::int64_t di = 0; di < 2; ++di) {
            cosmic_ray_sum += gas.cosmicRayEnergy()[g.cellIndex(static_cast<std::size_t>(i0 + di),
                                                                static_cast<std::size_t>(j0 + dj),
                                                                static_cast<std::size_t>(k0 + dk))];
          }
        }
      }
    }
    MhdConservedState mean{};
    mean.rho_comoving = sum.rho_comoving / 8.0;
    mean.momentum_density_x_comoving = sum.momentum_density_x_comoving / 8.0;
    mean.momentum_density_y_comoving = sum.momentum_density_y_comoving / 8.0;
    mean.momentum_density_z_comoving = sum.momentum_density_z_comoving / 8.0;
    mean.total_energy_density_comoving = sum.total_energy_density_comoving / 8.0;
    mean.metal_mass_density_comoving = sum.metal_mass_density_comoving / 8.0;
    // Coarse face fluxes = sums of the four fine faces; B_c = mean of the two.
    const std::array<std::int64_t, 3> base{i0, j0, k0};
    std::array<double, 3> b{};
    for (std::size_t n = 0; n < 3U; ++n) {
      const std::size_t a1 = (n + 1U) % 3U;
      const std::size_t a2 = (n + 2U) % 3U;
      double lower = 0.0;
      double upper = 0.0;
      for (std::int64_t d2 = 0; d2 < 2; ++d2) {
        for (std::int64_t d1 = 0; d1 < 2; ++d1) {
          std::array<std::int64_t, 3> f = base;
          f[a1] += d1;
          f[a2] += d2;
          lower += phi[n][faceIndex(g, n, f[0], f[1], f[2])];
          f[n] += 2;
          upper += phi[n][faceIndex(g, n, f[0], f[1], f[2])];
        }
      }
      b[n] = 0.5 * (lower + upper) / (4.0 * faceArea(g, n));
    }
    if (m_halo_energy_mode) {
      std::array<double, 9> energy{};
      energy[0] = mean.rho_comoving;
      energy[4] = mean.total_energy_density_comoving;
      append(energy);
      for (std::size_t extra = 9U; extra < m_cell_values; ++extra) {
        push(0.0);
      }
      return;
    }
    MhdPrimitiveState w{};
    if (!m_operator.recoverCellPrimitive(mean, b, scale_factor, w)) {
      fail("inadmissible restricted fine state for a ghost/sample value");
    }
    const std::array<double, 9> v = packPrimitive(w);
    append(v);
    if (m_config.particle_closure_lane) {
      push(particle_sum / mass_sum);
    }
    if (m_config.cosmic_ray_lane) {
      push(cosmic_ray_sum / 8.0);
    }
  };
  const Box& box = item.dst_box;
  const auto scale = static_cast<std::int64_t>(item.scale);
  for (std::int64_t k = box.lo[2]; k < box.hi[2]; ++k) {
    for (std::int64_t j = box.lo[1]; j < box.hi[1]; ++j) {
      for (std::int64_t i = box.lo[0]; i < box.hi[0]; ++i) {
        const std::array<std::int64_t, 3> s{scale * i + item.src_offset[0],
                                            scale * j + item.src_offset[1],
                                            scale * k + item.src_offset[2]};
        switch (item.kind) {
          case ItemKind::kGhostCellDirect:
          case ItemKind::kSampleCellDirect:
            direct_cell(s[0], s[1], s[2]);
            break;
          case ItemKind::kGhostCellRestricted:
          case ItemKind::kSampleCellRestricted:
            restricted_cell(s[0], s[1], s[2]);
            break;
          case ItemKind::kGhostFaceDirect:
          case ItemKind::kSampleFaceDirect:
            push(phi[axis][faceIndex(g, axis, s[0], s[1], s[2])] /
                          faceArea(g, axis) * inverse_sqrt_a);
            break;
          case ItemKind::kGhostFaceRestricted: {
            double sum = 0.0;
            for (std::int64_t d2 = 0; d2 < 2; ++d2) {
              for (std::int64_t d1 = 0; d1 < 2; ++d1) {
                std::array<std::int64_t, 3> f = s;
                f[t1] += d1;
                f[t2] += d2;
                sum += phi[axis][faceIndex(g, axis, f[0], f[1], f[2])];
              }
            }
            push(sum / (4.0 * faceArea(g, axis)) * inverse_sqrt_a);
            break;
          }
          case ItemKind::kFaceOwner:
            push(phi[axis][faceIndex(g, axis, s[0], s[1], s[2])]);
            break;
          case ItemKind::kFaceFine: {
            double sum = 0.0;
            for (std::int64_t d2 = 0; d2 < 2; ++d2) {
              for (std::int64_t d1 = 0; d1 < 2; ++d1) {
                std::array<std::int64_t, 3> f = s;
                f[t1] += d1;
                f[t2] += d2;
                sum += phi[axis][faceIndex(g, axis, f[0], f[1], f[2])];
              }
            }
            push(sum);
            break;
          }
          case ItemKind::kEdgeOwner:
            push(emfLane(source.emf, axis)[edgeIndex(g, axis, s[0], s[1], s[2])]);
            break;
          case ItemKind::kEdgeFine: {
            std::array<std::int64_t, 3> second = s;
            second[axis] += 1;
            const std::span<const double> lane = emfLane(source.emf, axis);
            push(lane[edgeIndex(g, axis, s[0], s[1], s[2])] +
                          lane[edgeIndex(g, axis, second[0], second[1], second[2])]);
            break;
          }
          case ItemKind::kGasRecordOwner:
          case ItemKind::kGasRecordFine:
          case ItemKind::kEnergyRecordOwner:
          case ItemKind::kEnergyRecordFine: {
            const auto node = static_cast<std::size_t>(s[axis]);
            const std::size_t n_axis = extentAlong(g, axis);
            if (node != 0U && node != n_axis) {
              throw MhdError(MhdErrorCode::kStaleGeometry,
                             makeContext("mhd_level_exchange",
                                         "boundary record item does not lie on a patch boundary"));
            }
            const std::size_t side = node == 0U ? 0U : 1U;
            const bool gas_record = item.kind == ItemKind::kGasRecordOwner ||
                item.kind == ItemKind::kGasRecordFine;
            const bool fine = item.kind == ItemKind::kGasRecordFine ||
                item.kind == ItemKind::kEnergyRecordFine;
            const std::int64_t span = fine ? 2 : 1;
            std::array<double, MhdGasStateSoa::k_max_record_width> sum{};
            double energy_sum = 0.0;
            for (std::int64_t d2 = 0; d2 < span; ++d2) {
              for (std::int64_t d1 = 0; d1 < span; ++d1) {
                const auto c1 = static_cast<std::size_t>(s[t1] + d1);
                const auto c2 = static_cast<std::size_t>(s[t2] + d2);
                if (gas_record) {
                  const double* record = source.records.at(axis, side, c1, c2);
                  for (std::size_t lane = 0; lane < m_record_width; ++lane) {
                    sum[lane] += record[lane];
                  }
                } else {
                  energy_sum += source.energy_records.at(axis, side, c1, c2);
                }
              }
            }
            const double inverse = fine ? 0.25 : 1.0;
            if (gas_record) {
              for (std::size_t lane = 0; lane < m_record_width; ++lane) {
                push(sum[lane] * inverse);
              }
            } else {
              push(energy_sum * inverse);
            }
            break;
          }
        }
      }
    }
  }
  if (!out.empty()) {
    throw std::logic_error("MHD exchange produced fewer values than planned");
  }
}

void MhdLevelStepper::refreshStateDependentClosure(double scale_factor) {
  if (!m_closure_inverse_mu) {
    return;
  }
  collective("particle_closure_refresh", [&]() {
    for (std::size_t index = 0; index < m_local.size(); ++index) {
      PatchRuntime& patch = m_local[index];
      const MhdPatchGeometry& g = patch.binding.geometry;
      const std::span<const double> phi_x = faceLane(patch, 0U);
      const std::span<const double> phi_y = faceLane(patch, 1U);
      const std::span<const double> phi_z = faceLane(patch, 2U);
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            const std::size_t cell = g.cellIndex(i, j, k);
            MhdPrimitiveState state{};
            if (!m_operator.recoverCellPrimitive(
                    patch.binding.gas->loadGas(cell),
                    MhdStepOperator::cellFieldFromFaces(g, phi_x, phi_y, phi_z, i, j, k), scale_factor,
                    state)) {
              throw MhdError(MhdErrorCode::kNonPositiveState,
                             makeContext("mhd_level_stepper",
                                         "inadmissible cell in the particle closure (no floor applied)"));
            }
            patch.closure_particle[cell] = patch.closure_mass[cell] *
                m_closure_inverse_mu(index, cell, state.rho_comoving, state.pressure_comoving, scale_factor);
          }
        }
      }
    }
  });
}

void MhdLevelStepper::exchangeHalo(double scale_factor) {
  if (!m_halo_energy_mode) {
    refreshStateDependentClosure(scale_factor);
  }
  if (m_transport->size() <= 1) {
    return;  // every halo source is local and is read directly at batch time
  }
  runItems(
      1U, std::span<const Item>(m_halo_items),
      [&](const Item& item, std::span<std::byte> out) {
        computeItemValues(item, scale_factor, out);
      },
      [&](const Item& item, const double* values) {
        PatchRuntime& patch = m_local[m_topo[item.dst].local];
        const std::size_t count = itemValueCount(item);
        if (item.import_offset + count > patch.halo_import.size()) {
          throw MhdError(MhdErrorCode::kMpiEpochMismatch,
                         makeContext("mhd_level_halo", "import offset outside the admitted buffer"));
        }
        std::copy(values, values + count, patch.halo_import.data() + item.import_offset);
      },
      // Pass 13 (M07-06): remote halo fragments are decoded straight into the
      // destination's governed import buffer (disjoint import ranges; no
      // intermediate receive payload).
      [&](const Item& item) -> double* {
        PatchRuntime& patch = m_local[m_topo[item.dst].local];
        const std::size_t count = itemValueCount(item);
        if (item.import_offset > patch.halo_import.size() ||
            count > patch.halo_import.size() - item.import_offset) {
          throw MhdError(MhdErrorCode::kMpiEpochMismatch,
                         makeContext("mhd_level_halo", "import offset outside the admitted buffer"));
        }
        return patch.halo_import.data() + item.import_offset;
      },
      true);
}

// ---------------------------------------------------------------------------
// Batch processing
// ---------------------------------------------------------------------------

template <class Fn>
void MhdLevelStepper::forEachLocalPatchBatched(Fn&& fn) {
  forEachBatched(m_local.size(), std::forward<Fn>(fn));
}

template <class Fn>
void MhdLevelStepper::forEachBatched(std::size_t count, Fn&& fn) {
  const std::size_t slots = m_slots.size();
  if (count == 0U) {
    return;
  }
  for (std::size_t begin = 0; begin < count; begin += slots) {
    const std::size_t chunk = std::min(slots, count - begin);
    std::array<std::exception_ptr, k_max_batch_slots> failures{};
    const auto chunk_signed = static_cast<std::ptrdiff_t>(chunk);
#if COSMOSIM_HAVE_OPENMP
    const int threads = std::max(
        1, std::min(core::configuredOpenMpThreadCount(), static_cast<int>(chunk)));
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (std::ptrdiff_t offset = 0; offset < chunk_signed; ++offset) {
      const auto slot = static_cast<std::size_t>(offset);
      try {
        fn(begin + slot, m_slots[slot]);
      } catch (...) {
        failures[slot] = std::current_exception();
      }
    }
    for (std::size_t slot = 0; slot < chunk; ++slot) {
      if (failures[slot]) {
        std::rethrow_exception(failures[slot]);
      }
    }
  }
}

MhdPrimitiveState MhdLevelStepper::prolongedPrimitive(const ProlongCell& recipe,
                                                      const BatchSlot& slot,
                                                      std::uint64_t& fallbacks) const {
  const double* center =
      slot.cell_samples.data() + m_cell_values * static_cast<std::size_t>(recipe.center);
  std::array<double, 9> value{};
  for (std::size_t lane = 0; lane < 9U; ++lane) {
    value[lane] = center[lane];
  }
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::int32_t minus = recipe.neighbour[2U * axis];
    const std::int32_t plus = recipe.neighbour[2U * axis + 1U];
    if (minus < 0 || plus < 0) {
      ++fallbacks;
      continue;
    }
    const double* lower = slot.cell_samples.data() + m_cell_values * static_cast<std::size_t>(minus);
    const double* upper = slot.cell_samples.data() + m_cell_values * static_cast<std::size_t>(plus);
    const double offset = 0.25 * static_cast<double>(recipe.half[axis]);
    for (std::size_t lane = 0; lane < 9U; ++lane) {
      value[lane] += offset * minmod(center[lane] - lower[lane], upper[lane] - center[lane]);
    }
  }
  MhdPrimitiveState state = unpackPrimitive(value.data());
  if (!(state.rho_comoving > 0.0) || !(state.pressure_comoving > 0.0) ||
      !std::isfinite(state.rho_comoving) || !std::isfinite(state.pressure_comoving)) {
    state = unpackPrimitive(center);
    ++fallbacks;
  }
  return state;
}

double MhdLevelStepper::prolongedCosmicRay(const ProlongCell& recipe, const BatchSlot& slot) const noexcept {
  const std::size_t offset_in_cell = crValueOffset();
  const auto at = [&](std::int32_t sample) {
    return slot.cell_samples[m_cell_values * static_cast<std::size_t>(sample) + offset_in_cell];
  };
  const double center = at(recipe.center);
  double value = center;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::int32_t minus = recipe.neighbour[2U * axis];
    const std::int32_t plus = recipe.neighbour[2U * axis + 1U];
    if (minus >= 0 && plus >= 0) {
      value += 0.25 * static_cast<double>(recipe.half[axis]) * minmod(center - at(minus), at(plus) - center);
    }
  }
  return value;
}

void MhdLevelStepper::fillExternalGhosts(std::size_t patch_index, BatchSlot& slot,
                                         double scale_factor) {
  PatchRuntime& patch = m_local[patch_index];
  MhdPrimitivePatch& primitives = slot.workspace.primitives;
  MhdStaggeredFieldPatch& staggered = slot.workspace.staggered;
  const HaloPlan& plan = patch.halo;
  for (const Item& item : plan.items) {
    const double* values = nullptr;
    if (m_topo[item.src].local != k_npos) {
      slot.values.resize(itemValueCount(item));
      computeItemValues(item, scale_factor, std::as_writable_bytes(std::span(slot.values)));
      values = slot.values.data();
    } else {
      values = patch.halo_import.data() + item.import_offset;
    }
    switch (item.kind) {
      case ItemKind::kGhostCellDirect:
      case ItemKind::kGhostCellRestricted: {
        std::size_t cursor = 0U;
        for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
          for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
            for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
              const MhdIndex3 cell{static_cast<std::ptrdiff_t>(i), static_cast<std::ptrdiff_t>(j),
                                   static_cast<std::ptrdiff_t>(k)};
              primitives.store(cell, unpackPrimitive(values + cursor));
              if (m_config.particle_closure_lane) {
                primitives.inverse_mu_amu[primitives.index(cell)] = values[cursor + 9U];
              }
              if (m_config.cosmic_ray_lane) {
                primitives.cosmic_ray_energy[primitives.index(cell)] = values[cursor + crValueOffset()];
              }
              cursor += m_cell_values;
            }
          }
        }
        break;
      }
      case ItemKind::kGhostFaceDirect:
      case ItemKind::kGhostFaceRestricted: {
        std::size_t cursor = 0U;
        const MhdAxis normal = static_cast<MhdAxis>(item.axis);
        for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
          for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
            for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
              staggered.at(normal, {static_cast<std::ptrdiff_t>(i), static_cast<std::ptrdiff_t>(j),
                                    static_cast<std::ptrdiff_t>(k)}) = values[cursor++];
            }
          }
        }
        break;
      }
      case ItemKind::kSampleCellDirect:
      case ItemKind::kSampleCellRestricted:
        std::copy(values, values + m_cell_values,
                  slot.cell_samples.data() + m_cell_values * item.slot);
        break;
      case ItemKind::kSampleFaceDirect:
        slot.face_samples[item.slot] = values[0];
        break;
      default:
        throw MhdError(MhdErrorCode::kStaleGeometry,
                       makeContext("mhd_level_halo", "non-halo item in a halo plan"));
    }
  }
  // Coarse -> fine ghost cells: minmod-limited linear primitives (each axis
  // contributes at most a quarter of a one-sided difference, so density and
  // pressure stay positive by construction); a missing neighbour sample
  // (physical boundary or a two-level jump) gives a counted zero slope.
  for (const ProlongCell& recipe : plan.prolong_cells) {
    const MhdPrimitiveState state = prolongedPrimitive(recipe, slot, slot.slope_fallbacks);
    primitives.store(recipe.dst, state);
    if (m_config.cosmic_ray_lane) {
      primitives.cosmic_ray_energy[primitives.index(recipe.dst)] = prolongedCosmicRay(recipe, slot);
    }
    if (m_config.particle_closure_lane) {
      // Pass 19: the particle closure of a prolonged ghost is the coarse
      // centre value (piecewise constant: no slope, so x stays a convex
      // value of the coarse closure and the coefficient sample is the
      // coarse cell's own composition).
      primitives.inverse_mu_amu[primitives.index(recipe.dst)] =
          slot.cell_samples[m_cell_values * static_cast<std::size_t>(recipe.center) + 9U];
    }
  }
  for (const ProlongFace& recipe : plan.prolong_faces) {
    const double first = slot.face_samples[static_cast<std::size_t>(recipe.first)];
    const double value = recipe.second < 0
        ? first
        : 0.5 * (first + slot.face_samples[static_cast<std::size_t>(recipe.second)]);
    staggered.at(static_cast<MhdAxis>(recipe.axis), recipe.dst) = value;
  }
}

void MhdLevelStepper::prepareSlot(std::size_t patch_index, BatchSlot& slot, double scale_factor) {
  PatchRuntime& patch = m_local[patch_index];
  const MhdFaceFluxView view{&patch.binding.geometry,
                             patch.binding.faces.phi_x,
                             patch.binding.faces.phi_y,
                             patch.binding.faces.phi_z,
                             patch.binding.patch_id,
                             patch.binding.geometry_generation,
                             patch.binding.level};
  const std::size_t bad = m_operator.recoverPrimitives(patch.binding.geometry, *patch.binding.gas,
                                                       view, scale_factor, slot.workspace);
  if (bad != 0U) {
    MhdFailureContext failure = makeContext(
        "mhd_level_stepper",
        std::to_string(bad) + " inadmissible cell(s) at stage preparation (no floor applied)");
    failure.patch_id = patch.binding.patch_id;
    failure.geometry_generation = patch.binding.geometry_generation;
    failure.scale_factor = scale_factor;
    throw MhdError(MhdErrorCode::kNonPositiveState, std::move(failure));
  }
  if (m_config.particle_closure_lane) {
    fillInteriorParticleClosure(patch_index, slot);
  }
  fillExternalGhosts(patch_index, slot, scale_factor);
  MhdStepOperator::fillPhysicalGhosts(patch.boundary, slot.workspace);
}

void MhdLevelStepper::fillInteriorParticleClosure(std::size_t patch_index,
                                                  BatchSlot& slot) const noexcept {
  const PatchRuntime& patch = m_local[patch_index];
  const MhdPatchGeometry& g = patch.binding.geometry;
  MhdPrimitivePatch& primitives = slot.workspace.primitives;
  for (std::size_t k = 0; k < g.nz; ++k) {
    for (std::size_t j = 0; j < g.ny; ++j) {
      for (std::size_t i = 0; i < g.nx; ++i) {
        const std::size_t cell = g.cellIndex(i, j, k);
        primitives.inverse_mu_amu[primitives.index(static_cast<std::ptrdiff_t>(i),
                                                   static_cast<std::ptrdiff_t>(j),
                                                   static_cast<std::ptrdiff_t>(k))] =
            patch.closure_particle[cell] / patch.closure_mass[cell];
      }
    }
  }
}

std::pair<std::span<double>, std::span<double>> MhdLevelStepper::particleClosureLanes(
    std::size_t index) {
  PatchRuntime& patch = m_local.at(index);
  return {patch.closure_particle.span(), patch.closure_mass.span()};
}

void MhdLevelStepper::fillParticleClosureStart(const MhdLevelAdvanceOptions& options) {
  m_closure_inverse_mu = m_config.particle_closure_lane ? options.particle_closure_inverse_mu : nullptr;
  if (!m_config.particle_closure_lane) {
    return;
  }
  collective("particle_closure_start", [&]() {
    if (!options.particle_closure_start) {
      throw MhdError(MhdErrorCode::kInvalidField,
                     makeContext("mhd_level_stepper",
                                 "particle-closure stepper requires a particle_closure_start "
                                 "provider (cell-local mu would be unknown)"));
    }
    for (std::size_t index = 0; index < m_local.size(); ++index) {
      PatchRuntime& patch = m_local[index];
      options.particle_closure_start(index, patch.closure_particle.span(),
                                     patch.closure_mass.span());
    }
  });
}

// ---------------------------------------------------------------------------
// Owner reconciliation and coarse <- fine overrides
// ---------------------------------------------------------------------------

void MhdLevelStepper::applyItemsWrite(std::span<const Item> items, std::uint64_t phase_id) {
  const auto apply = [&](const Item& item, const double* values) {
    PatchRuntime& patch = m_local[m_topo[item.dst].local];
    const MhdPatchGeometry& g = patch.binding.geometry;
    const std::size_t axis = item.axis;
    const std::size_t t1 = (axis + 1U) % 3U;
    const std::size_t t2 = (axis + 2U) % 3U;
    std::size_t cursor = 0U;
    for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
      for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
        for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
          switch (item.kind) {
            case ItemKind::kEdgeOwner:
            case ItemKind::kEdgeFine:
              emfLane(patch.emf, axis)[edgeIndex(g, axis, i, j, k)] = values[cursor++];
              break;
            case ItemKind::kGasRecordOwner:
            case ItemKind::kGasRecordFine:
            case ItemKind::kEnergyRecordOwner:
            case ItemKind::kEnergyRecordFine: {
              const std::array<std::int64_t, 3> d{i, j, k};
              const auto node = static_cast<std::size_t>(d[axis]);
              if (node != 0U && node != extentAlong(g, axis)) {
                throw MhdError(MhdErrorCode::kStaleGeometry,
                               makeContext("mhd_level_exchange",
                                           "record destination is not a patch boundary face"));
              }
              const std::size_t side = node == 0U ? 0U : 1U;
              const auto c1 = static_cast<std::size_t>(d[t1]);
              const auto c2 = static_cast<std::size_t>(d[t2]);
              if (item.kind == ItemKind::kGasRecordOwner || item.kind == ItemKind::kGasRecordFine) {
                double* record = patch.records.at(axis, side, c1, c2);
                std::copy(values + cursor, values + cursor + m_record_width, record);
                cursor += m_record_width;
              } else {
                patch.energy_records.at(axis, side, c1, c2) = values[cursor++];
              }
              break;
            }
            case ItemKind::kFaceOwner:
            case ItemKind::kFaceFine:
              faceLane(patch, axis)[faceIndex(g, axis, i, j, k)] = values[cursor++];
              break;
            default:
              throw MhdError(MhdErrorCode::kStaleGeometry,
                             makeContext("mhd_level_exchange", "unexpected item kind"));
          }
        }
      }
    }
  };
  runItems(
      phase_id, items,
      [&](const Item& item, std::span<std::byte> out) { computeItemValues(item, 1.0, out); },
      apply, [](const Item&) -> double* { return nullptr; }, false);
}

void MhdLevelStepper::reconcileEdges() {
  collective("edges.self", [&]() {
    for (const Item& item : m_edge_self_items) {
      PatchRuntime& patch = m_local[m_topo[item.dst].local];
      const MhdPatchGeometry& g = patch.binding.geometry;
      std::span<double> lane = emfLane(patch.emf, item.axis);
      for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
        for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
          for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
            lane[edgeIndex(g, item.axis, i, j, k)] =
                lane[edgeIndex(g, item.axis, i + item.src_offset[0], j + item.src_offset[1],
                               k + item.src_offset[2])];
          }
        }
      }
    }
  });
  applyItemsWrite(m_edge_cross_items, 10U);
  // Coarse <- fine, finest coarse level first (a coarse edge may itself be the
  // fine source of the next coarser override).
  for (std::size_t slot = m_edge_fine_items.size(); slot-- > 0U;) {
    applyItemsWrite(m_edge_fine_items[slot], 11U | (static_cast<std::uint64_t>(slot + 1U) << 8U));
  }
}

void MhdLevelStepper::reconcileGasRecords() {
  collective("records.self", [&]() {
    for (const Item& item : m_record_self_items) {
      PatchRuntime& patch = m_local[m_topo[item.dst].local];
      const std::size_t axis = item.axis;
      const std::size_t t1 = (axis + 1U) % 3U;
      const std::size_t t2 = (axis + 2U) % 3U;
      for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
        for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
          for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
            const std::array<std::int64_t, 3> d{i, j, k};
            const std::array<std::int64_t, 3> s{i + item.src_offset[0], j + item.src_offset[1],
                                                k + item.src_offset[2]};
            const std::size_t dst_side = d[axis] == 0 ? 0U : 1U;
            const std::size_t src_side = s[axis] == 0 ? 0U : 1U;
            const double* from = patch.records.at(axis, src_side, static_cast<std::size_t>(s[t1]),
                                                  static_cast<std::size_t>(s[t2]));
            double* to = patch.records.at(axis, dst_side, static_cast<std::size_t>(d[t1]),
                                          static_cast<std::size_t>(d[t2]));
            std::copy(from, from + m_record_width, to);
          }
        }
      }
    }
  });
  applyItemsWrite(m_record_cross_items, 20U);
  applyItemsWrite(m_record_fine_items, 21U);
}

void MhdLevelStepper::reconcileEnergyRecords() {
  collective("energy_records.self", [&]() {
    for (const Item& item : m_energy_self_items) {
      PatchRuntime& patch = m_local[m_topo[item.dst].local];
      const std::size_t axis = item.axis;
      const std::size_t t1 = (axis + 1U) % 3U;
      const std::size_t t2 = (axis + 2U) % 3U;
      for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
        for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
          for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
            const std::array<std::int64_t, 3> d{i, j, k};
            const std::array<std::int64_t, 3> s{i + item.src_offset[0], j + item.src_offset[1],
                                                k + item.src_offset[2]};
            patch.energy_records.at(axis, d[axis] == 0 ? 0U : 1U, static_cast<std::size_t>(d[t1]),
                                    static_cast<std::size_t>(d[t2])) =
                patch.energy_records.at(axis, s[axis] == 0 ? 0U : 1U,
                                        static_cast<std::size_t>(s[t1]),
                                        static_cast<std::size_t>(s[t2]));
          }
        }
      }
    }
  });
  applyItemsWrite(m_energy_cross_items, 30U);
  applyItemsWrite(m_energy_fine_items, 31U);
}

void MhdLevelStepper::reconcileFaces(bool compare_only, double* max_mismatch) {
  m_compare_max = 0.0;
  const auto self_pass = [&]() {
    for (const Item& item : m_face_self_items) {
      PatchRuntime& patch = m_local[m_topo[item.dst].local];
      const MhdPatchGeometry& g = patch.binding.geometry;
      std::span<double> lane = faceLane(patch, item.axis);
      for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
        for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
          for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
            const double value = lane[faceIndex(g, item.axis, i + item.src_offset[0],
                                                j + item.src_offset[1], k + item.src_offset[2])];
            double& target = lane[faceIndex(g, item.axis, i, j, k)];
            if (compare_only) {
              m_compare_max = std::max(m_compare_max, std::abs(target - value));
            } else {
              target = value;
            }
          }
        }
      }
    }
  };
  collective("faces.self", self_pass);
  if (!compare_only) {
    applyItemsWrite(m_face_cross_items, 40U);
    applyItemsWrite(m_face_fine_items, 41U);
    return;
  }
  const auto compare = [&](const Item& item, const double* values) {
    PatchRuntime& patch = m_local[m_topo[item.dst].local];
    const MhdPatchGeometry& g = patch.binding.geometry;
    const std::span<const double> lane = faceLane(patch, item.axis);
    std::size_t cursor = 0U;
    for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
      for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
        for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
          m_compare_max = std::max(
              m_compare_max, std::abs(lane[faceIndex(g, item.axis, i, j, k)] - values[cursor++]));
        }
      }
    }
  };
  const auto pack = [&](const Item& item, std::span<std::byte> out) {
    computeItemValues(item, 1.0, out);
  };
  const auto no_direct = [](const Item&) -> double* { return nullptr; };
  runItems(42U, std::span<const Item>(m_face_cross_items), pack, compare, no_direct, false);
  runItems(43U, std::span<const Item>(m_face_fine_items), pack, compare, no_direct, false);
  if (max_mismatch != nullptr) {
    *max_mismatch = m_transport->size() > 1 ? m_transport->allreduceMaxDouble(m_compare_max)
                                            : m_compare_max;
  }
}

double MhdLevelStepper::validateCanonicalConsistency() {
  double scale = 0.0;
  collective("validate.scale", [&]() {
    for (const PatchRuntime& patch : m_local) {
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        for (const double value : faceLane(patch, axis)) {
          if (!std::isfinite(value)) {
            MhdFailureContext context =
                makeContext("mhd_level_stepper", "non-finite canonical face flux");
            context.patch_id = patch.binding.patch_id;
            throw MhdError(MhdErrorCode::kInvalidField, std::move(context));
          }
          scale = std::max(scale, std::abs(value));
        }
      }
    }
  });
  if (m_transport->size() > 1) {
    scale = m_transport->allreduceMaxDouble(scale);
  }
  double mismatch = 0.0;
  reconcileFaces(true, &mismatch);
  const double normalizer = std::max(scale, std::numeric_limits<double>::min());
  if (mismatch > 1.0e-12 * normalizer) {
    std::ostringstream stream;
    stream << "shared face mirrors or coarse interface faces disagree with their owner beyond "
              "roundoff (max |difference| "
           << mismatch << ", flux scale " << scale << "); the canonical state is not consistent";
    throw MhdError(MhdErrorCode::kInvalidField, makeContext("mhd_level_stepper", stream.str()));
  }
  return mismatch / normalizer;
}

// ---------------------------------------------------------------------------
// Allocation, snapshots and rollback
// ---------------------------------------------------------------------------

void MhdLevelStepper::requireModeAdmitted(const MhdLevelAdvanceOptions& options) const {
  const bool admitted = m_admission.admitted();
  if (m_config.require_memory_admission && !admitted) {
    throw MhdError(MhdErrorCode::kMemoryBudgetExceeded,
                   makeContext("mhd_level_stepper",
                               "admitMemory() must succeed before any MHD workspace is allocated"));
  }
  if (!admitted) {
    return;
  }
  const bool nonideal = options.nonideal != nullptr;
  const bool super = nonideal && options.nonideal->diffusionEnabled();
  if ((nonideal && !m_admitted_nonideal) || (super && !m_admitted_super) ||
      (options.produce_edge_integrals && !m_admitted_mode.produce_edge_integrals) ||
      (options.produce_boundary_flux_integrals &&
       !m_admitted_mode.produce_boundary_flux_integrals) ||
      (options.produce_face_mass_integrals && !m_admitted_mode.produce_face_mass_integrals)) {
    throw MhdError(MhdErrorCode::kMemoryBudgetExceeded,
                   makeContext("mhd_level_stepper",
                               "interval mode needs workspaces that were not admitted"));
  }
}

void MhdLevelStepper::ensureAllocated(const MhdLevelAdvanceOptions& options) {
  const bool nonideal = options.nonideal != nullptr;
  const bool super = nonideal && options.nonideal->diffusionEnabled();
  const bool integral = options.produce_edge_integrals;
  const bool flux_integrals = options.produce_boundary_flux_integrals;
  const bool mass_integrals = options.produce_face_mass_integrals;
  const bool cr_diffusion = m_config.cosmic_ray_diffusion.has_value();
  const bool first = m_local.empty() ? false : m_local.front().rollback_gas.size() == 0U;
  const bool grow = first || (nonideal && !m_allocated_nonideal) || (super && !m_allocated_super) ||
      (integral && !m_allocated_integral) || (flux_integrals && !m_allocated_flux_integrals) ||
      (mass_integrals && !m_allocated_mass_integrals);
  if (!grow) {
    return;
  }
  for (PatchRuntime& patch : m_local) {
    const MhdPatchGeometry& g = patch.binding.geometry;
    const std::size_t cells = g.cellCount();
    const std::array<std::size_t, 3> faces{g.faceCountX(), g.faceCountY(), g.faceCountZ()};
    if (first) {
      patch.rollback_gas.resize(cells, m_config.dual_energy.has_value(), m_config.cosmic_ray_lane);
      patch.increment.resize(cells, m_config.dual_energy.has_value(), m_config.cosmic_ray_lane);
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        patch.rollback_faces[axis].resize(faces[axis], 0.0);
        patch.stage0_faces[axis].resize(faces[axis], 0.0);
      }
      patch.emf.resize(g);
      patch.records.resize(g, m_record_width);
      if (cr_diffusion) {
        patch.cr_y0.resize(cells, 0.0);
        patch.cr_yjm2.resize(cells, 0.0);
        patch.cr_rate0.resize(cells, 0.0);
        patch.cr_rate.resize(cells, 0.0);
        patch.energy_records.resize(g);
      }
      patch.halo_import.resize(static_cast<std::size_t>(patch.halo.import_doubles), 0.0);
      if (m_config.particle_closure_lane) {
        patch.closure_particle.resize(cells, 0.0);
        patch.closure_mass.resize(cells, 0.0);
      }
    }
    if (mass_integrals && !m_allocated_mass_integrals) {
      for (auto& stage : patch.mass_integral) {
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          stage[axis].resize(faces[axis], 0.0);
        }
      }
    }
    if (nonideal && !m_allocated_nonideal) {
      // Pass 05 (M05-01): a separate stage-0 gas image exists only when a
      // non-ideal operator can change gas before the ideal SSPRK2 step.
      patch.stage0_energy.resize(cells, 0.0);
      patch.energy_rate.resize(cells, 0.0);
      patch.energy_records.resize(g);
      if (m_config.dual_energy) {
        patch.stage0_entropy.resize(cells, 0.0);
        patch.entropy_rate.resize(cells, 0.0);
      }
    }
    if (super && !m_allocated_super) {
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        patch.yjm2_faces[axis].resize(faces[axis], 0.0);
      }
      patch.yjm2_energy.resize(cells, 0.0);
      patch.energy_rate_y0.resize(cells, 0.0);
      if (m_config.dual_energy) {
        patch.yjm2_entropy.resize(cells, 0.0);
        patch.entropy_rate_y0.resize(cells, 0.0);
      }
      if (!rklEmfLentFromSlots()) {
        patch.emf_y0.resize(g);  // otherwise lent from the slot per RKL2 cycle
      }
    }
    if (integral && !m_allocated_integral) {
      patch.integral.resize(g);
      patch.stage0_integral.resize(g);
      if (super || m_allocated_super) {
        patch.yjm2_integral.resize(g);
      }
    }
    if (integral && super && patch.yjm2_integral.emfX().size() != g.edgeCountX()) {
      patch.yjm2_integral.resize(g);
    }
    if (flux_integrals && !m_allocated_flux_integrals) {
      patch.gas_integral.resize(g, m_record_width);
      patch.stage0_gas_integral.resize(g, m_record_width);
      patch.rollback_gas_integral.resize(g, m_record_width);
    }
    if (flux_integrals && nonideal && patch.energy_integral.values[0][0].size() == 0U &&
        g.ny * g.nz != 0U) {
      patch.energy_integral.resize(g);
      patch.stage0_energy_integral.resize(g);
      patch.rollback_energy_integral.resize(g);
    }
    if (flux_integrals && super && patch.energy_records_y0.values[0][0].size() == 0U &&
        g.ny * g.nz != 0U) {
      patch.yjm2_energy_integral.resize(g);
      patch.energy_records_y0.resize(g);
    }
  }
  // Batch slots grow to the per-lane maximum over the local patch shapes and
  // keep that capacity (MhdDoubleArray retains capacity across shapes).
  std::uint32_t max_cell_samples = 0U;
  std::uint32_t max_face_samples = 0U;
  std::size_t max_item_values = 0U;
  for (const PatchRuntime& patch : m_local) {
    max_cell_samples = std::max(max_cell_samples, patch.halo.cell_sample_count);
    max_face_samples = std::max(max_face_samples, patch.halo.face_sample_count);
    for (const Item& item : patch.halo.items) {
      if (m_topo[item.src].local != k_npos) {
        max_item_values = std::max(max_item_values, itemValueCount(item));
      }
    }
  }
  // Pass 05 (M05-01): every slot lane is allocated ONCE at its planned
  // per-lane maximum (the same descriptor planMemory() charges), so growing a
  // slot through patches of different shapes never holds an old and a new
  // allocation of one lane at the same time.
  MhdStageWorkspaceLayout slot_layout{};
  slot_layout.owns_edge_outputs = false;
  std::array<std::size_t, k_nonideal_slot_lanes> nonideal_counts{};
  for (const PatchRuntime& patch : m_local) {
    slot_layout.maxWith(mhdStageWorkspaceLayout(slotGeometry(patch), m_policy.reconstruction,
                                                /*owns_edge_outputs=*/false));
    const auto counts = nonIdealSlotCounts(slotGeometry(patch));
    for (std::size_t lane = 0; lane < counts.size(); ++lane) {
      nonideal_counts[lane] = std::max(nonideal_counts[lane], counts[lane]);
    }
  }
  if (nonideal || m_allocated_nonideal) {
    foldCoefficientLanesIntoSignals(slot_layout, nonideal_counts);
  }
  for (BatchSlot& slot : m_slots) {
    slot.workspace.borrows_edge_outputs = true;
    slot.workspace.reserve(slot_layout);
    if (nonideal) {
      reserveNonIdealSlot(slot.nonideal, nonideal_counts);
    }
    for (const PatchRuntime& patch : m_local) {
      const MhdPatchGeometry shape = slotGeometry(patch);
      if (!m_tiles.empty()) {
        // Allocate each tile lane once at its largest shape; later tiles
        // re-shape inside that capacity.
        if (shape.cellCount() > slot.tile_increment.size()) {
          slot.tile_increment.resize(shape.cellCount(), m_config.dual_energy.has_value(),
                                     m_config.cosmic_ray_lane);
        }
        slot.tile_emf.reserveLanes(shape.edgeCountX(), shape.edgeCountY(), shape.edgeCountZ());
        const std::array<std::size_t, 3> face_counts{shape.faceCountX(), shape.faceCountY(),
                                                     shape.faceCountZ()};
        const std::array<std::size_t, 3> plane{shape.ny * shape.nz, shape.nx * shape.nz,
                                               shape.nx * shape.ny};
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          const std::size_t record_count = plane[axis] * m_record_width;
          for (MhdDoubleArray& lane : slot.tile_records.values[axis]) {
            if (record_count > lane.size()) {
              lane.resize(record_count, 0.0);
            }
          }
          if ((mass_integrals || m_allocated_mass_integrals) &&
              face_counts[axis] > slot.tile_mass[axis].size()) {
            slot.tile_mass[axis].resize(face_counts[axis], 0.0);
          }
        }
        if ((nonideal || m_allocated_nonideal) &&
            shape.cellCount() > slot.tile_energy_rate.size()) {
          slot.tile_energy_rate.resize(shape.cellCount(), 0.0);
        }
      }
      slot.workspace.resize(shape, m_policy.reconstruction);
      if (m_config.particle_closure_lane) {
        slot.workspace.primitives.enableParticleClosureLane(true);  // follows later resizes
      }
      if (m_config.cosmic_ray_lane) {
        slot.workspace.primitives.enableCosmicRayLane(true);
      }
    }
    if (slot.cell_samples.size() < m_cell_values * static_cast<std::size_t>(max_cell_samples)) {
      slot.cell_samples.resize(m_cell_values * static_cast<std::size_t>(max_cell_samples), 0.0);
    }
    if (slot.face_samples.size() < static_cast<std::size_t>(max_face_samples)) {
      slot.face_samples.resize(static_cast<std::size_t>(max_face_samples), 0.0);
    }
    slot.values.reserve(max_item_values);
  }
  m_exchange_scratch.reserve(maxLocalExchangeValues());
  m_allocated_nonideal = m_allocated_nonideal || nonideal;
  m_allocated_super = m_allocated_super || super;
  m_allocated_integral = m_allocated_integral || integral;
  m_allocated_flux_integrals = m_allocated_flux_integrals || flux_integrals;
  m_allocated_mass_integrals = m_allocated_mass_integrals || mass_integrals;
  if (m_admission.admitted()) {
    if (!m_admission_committed) {
      // Verifies measured retained capacity <= admitted bytes, then commits.
      m_admission.commit(ownedCapacityBytes());
      m_admission_committed = true;
    } else if (ownedCapacityBytes() > m_admission.phaseResidentBytes() + m_admission.scratchBytes()) {
      MhdFailureContext failure = makeContext(
          "mhd_level_stepper",
          "retained MHD capacity grew beyond the admitted plan (unexpected allocation growth)");
      failure.requested_bytes = ownedCapacityBytes();
      failure.admitted_bytes = m_admission.phaseResidentBytes() + m_admission.scratchBytes();
      throw MhdError(MhdErrorCode::kMemoryBudgetExceeded, std::move(failure));
    }
  }
}

void MhdLevelStepper::snapshotRollback() {
  for (PatchRuntime& patch : m_local) {
    for (std::size_t lane = 0; lane < m_gas_lanes; ++lane) {
      copyLane(patch.rollback_gas.lane(lane), patch.binding.gas->lane(lane));
    }
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      copyLane(patch.rollback_faces[axis].span(), faceLane(patch, axis));
    }
  }
}

// No-throw restoration from preallocated images (sizes fixed at allocation).
void MhdLevelStepper::restoreRollback() noexcept {
  m_compare_max = 0.0;
  for (PatchRuntime& patch : m_local) {
    for (std::size_t lane = 0; lane < m_gas_lanes; ++lane) {
      copyLane(patch.binding.gas->lane(lane), patch.rollback_gas.lane(lane));
    }
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      copyLane(faceLane(patch, axis), patch.rollback_faces[axis].span());
    }
    patch.halo_import.fill(0.0);
    patch.emf.zero();
    zeroRecords(patch.records);
    zeroRecords(patch.energy_records);
    if (m_track_integral) {
      patch.integral.zero();
    }
    if (m_track_flux_integrals) {
      zeroRecords(patch.gas_integral);
      if (m_nonideal != nullptr) {
        zeroRecords(patch.energy_integral);
      }
    }
    if (m_track_mass_integrals) {
      for (auto& stage : patch.mass_integral) {
        for (MhdDoubleArray& lane : stage) {
          lane.fill(0.0);
        }
      }
    }
  }
}

void MhdLevelStepper::snapshotStage0(bool gas_all_lanes) {
  for (PatchRuntime& patch : m_local) {
    if (gas_all_lanes && m_stage0_aliases_rollback) {
      // Pass 05 (M05-01): ideal-only interval. Between snapshotRollback() (or
      // restoreRollback() on a retry) and this point only faces are
      // normalized (reconcileFaces never writes gas), so the stage-0 gas
      // image IS the rollback image; no second copy is retained.
    } else {
      // Pass 06: only the energy lane can differ from the rollback image.
      copyLane(patch.stage0_energy.span(), patch.binding.gas->totalEnergy());
      if (m_config.dual_energy) {
        copyLane(patch.stage0_entropy.span(), patch.binding.gas->entropy());
      }
    }
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      copyLane(patch.stage0_faces[axis].span(), faceLane(patch, axis));
    }
    if (m_track_integral) {
      copyEdgeField(patch.stage0_integral, patch.integral);
    }
    if (m_track_flux_integrals) {
      copyRecords(patch.stage0_gas_integral, patch.gas_integral);
      if (m_nonideal != nullptr) {
        copyRecords(patch.stage0_energy_integral, patch.energy_integral);
      }
    }
  }
}

// magnetic := alpha * stage0 + beta * magnetic   (faces and tracked integral)
const std::array<MhdDoubleArray, 3>& MhdLevelStepper::faceMassIntegral(std::size_t index,
                                                                       std::size_t stage) const {
  return m_local.at(index).mass_integral.at(stage);
}

std::span<const double> MhdLevelStepper::stage0GasLane(const PatchRuntime& patch,
                                                      std::size_t lane) const noexcept {
  if (!m_stage0_aliases_rollback && lane == 4U) {
    return patch.stage0_energy.span();
  }
  if (!m_stage0_aliases_rollback && lane == 6U && m_config.dual_energy) {
    return patch.stage0_entropy.span();
  }
  return patch.rollback_gas.lane(lane);
}

std::span<const double> MhdLevelStepper::stage0Energy(const PatchRuntime& patch) const noexcept {
  return stage0GasLane(patch, 4U);
}

bool MhdLevelStepper::rklEmfLentFromSlots() const noexcept {
  // A tile slot cannot host a patch-sized EMF.
  return m_tiles.empty() && !m_local.empty() && m_slots.size() == m_local.size();
}

void MhdLevelStepper::lendRklEmf() {
  if (!rklEmfLentFromSlots()) {
    return;
  }
  // Verify every lane first: nothing is swapped unless all fit (the y-normal
  // signal lanes, (n_y+1)(n_z+2)(n_x+2) values, always exceed the edge counts).
  for (std::size_t index = 0; index < m_local.size(); ++index) {
    const MhdPatchGeometry& g = m_local[index].binding.geometry;
    const MhdFaceSignalPatch& signals = m_slots[index].workspace.signals;
    if (signals.speed_plus[1].ownedCapacityBytes() < mhdAlignedLaneBytes(g.edgeCountX()) ||
        signals.speed_minus[1].ownedCapacityBytes() < mhdAlignedLaneBytes(g.edgeCountY()) ||
        signals.induction_correction[1][0].ownedCapacityBytes() <
            mhdAlignedLaneBytes(g.edgeCountZ())) {
      throw MhdError(MhdErrorCode::kMemoryBudgetExceeded,
                     makeContext("mhd_rkl2", "slot signal lanes cannot host the RKL2 L(Y0) EMF"));
    }
  }
  for (std::size_t index = 0; index < m_local.size(); ++index) {
    PatchRuntime& patch = m_local[index];
    MhdStageWorkspace& workspace = m_slots[index].workspace;
    MhdFaceSignalPatch& signals = workspace.signals;
    patch.emf_y0.exchangeLanes(signals.speed_plus[1], signals.speed_minus[1],
                               signals.induction_correction[1][0]);
    signals.nx = signals.ny = signals.nz = 0U;
    workspace.signals_lent = true;
    patch.emf_y0.resize(patch.binding.geometry);  // within capacity: no allocation
  }
}

void MhdLevelStepper::returnRklEmf() noexcept {
  if (!rklEmfLentFromSlots()) {
    return;
  }
  for (std::size_t index = 0; index < m_local.size(); ++index) {
    MhdStageWorkspace& workspace = m_slots[index].workspace;
    if (!workspace.signals_lent) {
      continue;
    }
    MhdFaceSignalPatch& signals = workspace.signals;
    m_local[index].emf_y0.exchangeLanes(signals.speed_plus[1], signals.speed_minus[1],
                                        signals.induction_correction[1][0]);
    signals.nx = signals.ny = signals.nz = 0U;
    workspace.signals_lent = false;
  }
}

void MhdLevelStepper::combineMagnetic(PatchRuntime& patch, double alpha, double beta) {
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    std::span<double> lane = faceLane(patch, axis);
    const MhdDoubleArray& base = patch.stage0_faces[axis];
    for (std::size_t index = 0; index < lane.size(); ++index) {
      lane[index] = alpha * base[index] + beta * lane[index];
    }
  }
  if (m_track_integral) {
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      std::span<double> lane = emfLane(patch.integral, axis);
      const std::span<const double> base = emfLane(patch.stage0_integral, axis);
      for (std::size_t index = 0; index < lane.size(); ++index) {
        lane[index] = alpha * base[index] + beta * lane[index];
      }
    }
  }
}

// Phi -= weight * C(emf); the tracked time integral gains weight * emf so that
// Phi_end = Phi_begin - C(I) holds exactly for every linear stage combination.
void MhdLevelStepper::applyCt(PatchRuntime& patch, const MhdEdgeEmfStorage& emf, double weight) {
  applyInductionUpdate(patch.binding.geometry, patch.binding.faces.phi_x,
                       patch.binding.faces.phi_y, patch.binding.faces.phi_z, emf, weight);
  if (m_track_integral) {
    accumulateEdgeEmfIntegral(patch.binding.geometry, patch.integral, emf, weight);
  }
}

// ---------------------------------------------------------------------------
// Ideal SSPRK2 (operator I)
// ---------------------------------------------------------------------------

void MhdLevelStepper::idealStage(double alpha, double beta, double weight, double scale_factor,
                                 double hubble, bool expansion, MhdStageCounters& counters,
                                 MhdLevelAdvanceResult& result) {
  exchangeHalo(scale_factor);
  collective("ideal.evaluate", [&]() {
    if (!m_tiles.empty()) {
      const std::size_t stage = alpha == 0.0 ? 0U : 1U;
      if (m_track_mass_integrals) {
        for (PatchRuntime& patch : m_local) {
          for (MhdDoubleArray& lane : patch.mass_integral[stage]) {
            lane.fill(0.0);
          }
        }
      }
      forEachBatched(m_tiles.size(), [&](std::size_t index, BatchSlot& slot) {
        evaluateIdealTile(m_tiles[index], slot, stage, weight, scale_factor, hubble, expansion);
      });
      applyPatchEdgeRules();
    } else {
    forEachLocalPatchBatched([&](std::size_t index, BatchSlot& slot) {
      PatchRuntime& patch = m_local[index];
      prepareSlot(index, slot, scale_factor);
      for (std::size_t lane = 0; lane < m_gas_lanes; ++lane) {
        std::span<double> values = patch.increment.lane(lane);
        std::fill(values.begin(), values.end(), 0.0);
      }
      // Pass 05 (M05-01): the evaluation writes straight into the patch's own
      // level-resident EMF and boundary-record storage (lent to the slot and
      // returned noexcept on every exit), so the slot owns no duplicate lanes.
      // Both outputs are fully overwritten by the kernels (every edge, every
      // boundary face), so the values are bitwise those of the former copy.
      const BorrowedEdgeOutputs borrowed(slot.workspace, patch.emf, &patch.records);
      // Pass 06 (M03-02): stage-resolved face mass, I^(s) = (w / a) F
      // (stage 0: alpha = 0, w = dt; stage 1: alpha = 1/2, w = dt/2). Each
      // stage lane is written by exactly one stage evaluation per attempt.
      MhdFaceMassIntegralTarget mass_target{};
      const std::size_t mass_stage = alpha == 0.0 ? 0U : 1U;
      if (m_track_mass_integrals) {
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          std::span<double> lane = patch.mass_integral[mass_stage][axis].span();
          std::fill(lane.begin(), lane.end(), 0.0);
          mass_target.faces[axis] = lane;
        }
        mass_target.factor = weight / scale_factor;
      }
      m_operator.evaluateIdealStage(patch.binding.geometry, patch.boundary, scale_factor, hubble,
                                    expansion, weight, slot.workspace, patch.increment,
                                    slot.counters, m_track_mass_integrals ? &mass_target : nullptr);
    });
    }
    for (BatchSlot& slot : m_slots) {
      counters += slot.counters;
      slot.counters = MhdStageCounters{};
      result.ghost_prolongation_slope_fallbacks += slot.slope_fallbacks;
      slot.slope_fallbacks = 0U;
    }
  });
  ++result.ideal_stage_evaluations_attempted;
  reconcileGasRecords();
  reconcileEdges();
  collective("ideal.apply", [&]() {
    for (PatchRuntime& patch : m_local) {
      // The gas still holds the stage state here (updated below).
      const MhdStageVelocity stage{patch.binding.gas, &patch.binding.geometry, {}};
      MhdStepOperator::applyBoundaryFaceFluxes(
          patch.binding.geometry, patch.records, scale_factor, weight, patch.increment,
          &stage);
      if (m_track_mass_integrals) {
        // Boundary faces: the RECONCILED record mass flux, i.e. exactly what
        // applyBoundaryFaceFluxes just applied to the gas.
        const MhdPatchGeometry& g = patch.binding.geometry;
        const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
        const double factor = weight / scale_factor;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          const std::size_t t1 = (axis + 1U) % 3U;
          const std::size_t t2 = (axis + 2U) % 3U;
          std::span<double> lane = patch.mass_integral[alpha == 0.0 ? 0U : 1U][axis].span();
          for (std::size_t side = 0; side < 2U; ++side) {
            for (std::size_t b = 0; b < n[t2]; ++b) {
              for (std::size_t a = 0; a < n[t1]; ++a) {
                std::array<std::size_t, 3> c{};
                c[axis] = side == 0U ? 0U : n[axis];
                c[t1] = a;
                c[t2] = b;
                const std::size_t face = axis == 0U
                    ? g.faceIndexX(c[0], c[1], c[2])
                    : (axis == 1U ? g.faceIndexY(c[0], c[1], c[2]) : g.faceIndexZ(c[0], c[1], c[2]));
                lane[face] += factor * patch.records.at(axis, side, a, b)[0];
              }
            }
          }
        }
      }
      if (m_track_flux_integrals) {
        combineRecords(patch.gas_integral, patch.stage0_gas_integral, alpha, beta, &patch.records,
                       weight / scale_factor);
      }
      for (std::size_t lane = 0; lane < m_gas_lanes; ++lane) {
        std::span<double> values = patch.binding.gas->lane(lane);
        const std::span<const double> base = stage0GasLane(patch, lane);
        const std::span<const double> delta = patch.increment.lane(lane);
        for (std::size_t cell = 0; cell < values.size(); ++cell) {
          values[cell] = alpha * base[cell] + beta * values[cell] + delta[cell];
        }
      }
      combineMagnetic(patch, alpha, beta);
      applyCt(patch, patch.emf, weight);
    }
  });
  reconcileFaces(false, nullptr);
  // Stage 1 enters the final state with weight 1/2 (Y = Y0/2 + ...).
  selectDualEnergy(scale_factor, alpha == 0.0 ? 0.5 : 1.0);
}

void MhdLevelStepper::neighbourhoodEnergy(std::size_t patch_index, BatchSlot& slot,
                                          double scale_factor) {
  PatchRuntime& patch = m_local[patch_index];
  const MhdPatchGeometry& g = patch.binding.geometry;
  const std::span<const double> energy = std::as_const(*patch.binding.gas).totalEnergy();
  const std::span<double> largest = patch.increment.totalEnergy();
  const std::array<std::int64_t, 3> n{static_cast<std::int64_t>(g.nx),
                                      static_cast<std::int64_t>(g.ny),
                                      static_cast<std::int64_t>(g.nz)};
  const auto at = [&](const std::array<std::int64_t, 3>& c) {
    return g.cellIndex(static_cast<std::size_t>(c[0]), static_cast<std::size_t>(c[1]),
                       static_cast<std::size_t>(c[2]));
  };
  // Neighbours inside the patch, wrapping on an axis the patch spans.
  std::array<std::int64_t, 3> c{};
  for (c[2] = 0; c[2] < n[2]; ++c[2]) {
    for (c[1] = 0; c[1] < n[1]; ++c[1]) {
      for (c[0] = 0; c[0] < n[0]; ++c[0]) {
        double value = energy[at(c)];
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          for (const std::int64_t step : {std::int64_t{-1}, std::int64_t{1}}) {
            std::array<std::int64_t, 3> other = c;
            other[axis] += step;
            if (other[axis] < 0 || other[axis] >= n[axis]) {
              if (patch.boundary.lower[axis] != MhdBoundaryKind::kPeriodic) {
                continue;  // another patch (below), or a wall or open face
              }
              other[axis] = (other[axis] + n[axis]) % n[axis];
            }
            value = std::max(value, energy[at(other)]);
          }
        }
        largest[at(c)] = value;
      }
    }
  }
  // Neighbours held by other patches: only ghosts across one face count.
  const auto take = [&](std::array<std::int64_t, 3> ghost, double value) {
    std::size_t outside = 0U;
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if (ghost[axis] == -1 || ghost[axis] == n[axis]) {
        ++outside;
        ghost[axis] = ghost[axis] < 0 ? 0 : n[axis] - 1;
      } else if (ghost[axis] < 0 || ghost[axis] >= n[axis]) {
        return;
      }
    }
    if (outside == 1U) {
      largest[at(ghost)] = std::max(largest[at(ghost)], value);
    }
  };
  const HaloPlan& plan = patch.halo;
  for (const Item& item : plan.items) {
    const bool ghost = item.kind == ItemKind::kGhostCellDirect ||
        item.kind == ItemKind::kGhostCellRestricted;
    const bool sample = item.kind == ItemKind::kSampleCellDirect ||
        item.kind == ItemKind::kSampleCellRestricted;
    if (!ghost && !sample) {
      continue;
    }
    const double* values = nullptr;
    if (m_topo[item.src].local != k_npos) {
      slot.values.resize(itemValueCount(item));
      computeItemValues(item, scale_factor, std::as_writable_bytes(std::span(slot.values)));
      values = slot.values.data();
    } else {
      values = patch.halo_import.data() + item.import_offset;
    }
    if (sample) {
      std::copy(values, values + m_cell_values,
                slot.cell_samples.data() + m_cell_values * item.slot);
      continue;
    }
    std::size_t cursor = 0U;
    for (std::int64_t k = item.dst_box.lo[2]; k < item.dst_box.hi[2]; ++k) {
      for (std::int64_t j = item.dst_box.lo[1]; j < item.dst_box.hi[1]; ++j) {
        for (std::int64_t i = item.dst_box.lo[0]; i < item.dst_box.hi[0]; ++i) {
          take({i, j, k}, values[cursor + 4U]);
          cursor += m_cell_values;
        }
      }
    }
  }
  std::uint64_t ignored_fallbacks = 0U;
  for (const ProlongCell& recipe : plan.prolong_cells) {
    take({static_cast<std::int64_t>(recipe.dst[0]), static_cast<std::int64_t>(recipe.dst[1]),
          static_cast<std::int64_t>(recipe.dst[2])},
         prolongedPrimitive(recipe, slot, ignored_fallbacks).pressure_comoving);
  }
}

void MhdLevelStepper::selectDualEnergy(double scale_factor, double ledger_weight) {
  if (!m_config.dual_energy) {
    return;
  }
  {
    // The neighbour energies are those before any cell is selected.
    m_halo_energy_mode = true;
    RollbackGuard restore_mode([this]() noexcept { m_halo_energy_mode = false; });
    exchangeHalo(scale_factor);
    collective("dual_energy.neighbourhood", [&]() {
      forEachLocalPatchBatched([&](std::size_t index, BatchSlot& slot) {
        neighbourhoodEnergy(index, slot, scale_factor);
      });
    });
  }
  collective("dual_energy.select", [&]() {
    const double gamma = m_policy.gamma_adiabatic;
    for (PatchRuntime& patch : m_local) {
      const MhdPatchGeometry& g = patch.binding.geometry;
      MhdGasStateSoa& gas = *patch.binding.gas;
      const std::span<const double> largest = std::as_const(patch.increment).totalEnergy();
      const double volume = g.dx_comoving * g.dy_comoving * g.dz_comoving;
      MhdDualEnergyLedger ledger{};
      std::size_t refused = 0U;
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            const std::size_t cell = g.cellIndex(i, j, k);
            const double rho = gas.rho()[cell];
            const double mx = gas.momentumX()[cell];
            const double my = gas.momentumY()[cell];
            const double mz = gas.momentumZ()[cell];
            const double kinetic = 0.5 * (mx * mx + my * my + mz * mz) / rho;
            const std::array<double, 3> b = MhdStepOperator::cellFieldFromFaces(
                g, faceLane(patch, 0U), faceLane(patch, 1U), faceLane(patch, 2U), i, j, k);
            const double magnetic =
                0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / scale_factor;
            if (!mhdApplyDualEnergyCell(rho, kinetic, magnetic, gas.totalEnergy()[cell],
                                        largest[cell], gamma, *m_config.dual_energy, volume,
                                        gas.totalEnergy()[cell], gas.entropy()[cell], ledger)) {
              ++refused;
            }
          }
        }
      }
      if (refused != 0U) {
        MhdFailureContext failure = makeContext(
            "mhd_dual_energy", std::to_string(refused) +
                " cell(s) with no admissible thermal energy (no floor applied)");
        failure.patch_id = patch.binding.patch_id;
        failure.geometry_generation = patch.binding.geometry_generation;
        failure.scale_factor = scale_factor;
        throw MhdError(MhdErrorCode::kNonPositiveState, std::move(failure));
      }
      ledger.signed_kinetic_dominated *= ledger_weight;
      ledger.absolute_kinetic_dominated *= std::abs(ledger_weight);
      ledger.signed_magnetic_dominated *= ledger_weight;
      ledger.absolute_magnetic_dominated *= std::abs(ledger_weight);
      m_attempt_dual_energy += ledger;
    }
  });
}

void MhdLevelStepper::idealSsprk2(const MhdStageContext& interval, MhdStageCounters& counters,
                                  MhdLevelAdvanceResult& result) {
  const double dt = interval.dt_code;
  const bool expansion = interval.comoving_coordinates && interval.apply_expansion_source;
  snapshotStage0(true);
  // Stage 1: Y1 = Y0 + dt L(Y0, t_n).
  idealStage(0.0, 1.0, dt, interval.scale_factor, interval.hubble_rate_code, expansion, counters,
             result);
  // Stage 2: Y = Y0/2 + (Y1 + dt L(Y1, t_n + dt))/2.
  idealStage(0.5, 0.5, 0.5 * dt, interval.scale_factor_end, interval.hubble_rate_end_code,
             expansion, counters, result);
}

// ---------------------------------------------------------------------------
// Non-ideal operators D and H
// ---------------------------------------------------------------------------

double MhdLevelStepper::evaluateNonIdealRate(MhdNonIdealOperatorKind kind, double scale_factor,
                                             double time_weight,
                                             MhdTransportStageDiagnostics& diagnostics,
                                             MhdLevelAdvanceResult& result) {
  exchangeHalo(scale_factor);
  double local_stable = std::numeric_limits<double>::infinity();
  collective("nonideal.emf", [&]() {
    for (BatchSlot& slot : m_slots) {
      slot.stable_dt = std::numeric_limits<double>::infinity();
    }
    if (!m_tiles.empty()) {
      forEachBatched(m_tiles.size(), [&](std::size_t index, BatchSlot& slot) {
        evaluateNonIdealEmfTile(m_tiles[index], slot, kind, scale_factor);
      });
      applyPatchEdgeRules();
    } else {
    forEachLocalPatchBatched([&](std::size_t index, BatchSlot& slot) {
      PatchRuntime& patch = m_local[index];
      prepareSlot(index, slot, scale_factor);
      const NonIdealCoefficientLease lease(slot.workspace, slot.nonideal);
      slot.nonideal.resize(patch.binding.geometry, false);
      m_nonideal->evaluateCoefficients(patch.binding.geometry, slot.workspace.primitives,
                                       scale_factor, slot.nonideal, slot.transport);
      slot.stable_dt = std::min(
          slot.stable_dt,
          kind == MhdNonIdealOperatorKind::kDiffusion
              ? m_nonideal->diffusionStableTimeStep(patch.binding.geometry, slot.nonideal)
              : m_nonideal->hallStableTimeStep(patch.binding.geometry, slot.nonideal));
      // Pass 05 (M05-01): computeEmf overwrites every edge of the lent storage.
      const BorrowedEdgeOutputs borrowed(slot.workspace, patch.emf, nullptr);
      m_nonideal->computeEmf(kind, patch.binding.geometry, patch.boundary, slot.workspace.staggered,
                             scale_factor, slot.nonideal, slot.workspace.emf, slot.transport,
                             patch.entropy_rate.span());
    });
    }
    for (BatchSlot& slot : m_slots) {
      local_stable = std::min(local_stable, slot.stable_dt);
      // computeEmf accumulates the J.E rates; the reported integrals are the
      // rates times this evaluation's weight in the time-integrated EMF.
      slot.transport.joule_heating_integral *= time_weight;
      slot.transport.hall_work_integral *= time_weight;
      diagnostics += slot.transport;
      slot.transport = MhdTransportStageDiagnostics{};
      result.ghost_prolongation_slope_fallbacks += slot.slope_fallbacks;
      slot.slope_fallbacks = 0U;
    }
  });
  const double stable =
      m_transport->size() > 1 ? m_transport->allreduceMinDouble(local_stable) : local_stable;
  if (m_config.dual_energy) {
    const double gamma = m_policy.gamma_adiabatic;
    for (PatchRuntime& patch : m_local) {
      const std::span<const double> rho = std::as_const(*patch.binding.gas).rho();
      for (std::size_t cell = 0; cell < rho.size(); ++cell) {
        patch.entropy_rate[cell] *= (gamma - 1.0) * std::pow(rho[cell], 1.0 - gamma);
      }
    }
  }
  reconcileEdges();
  collective("nonideal.energy", [&]() {
    if (!m_tiles.empty()) {
      forEachBatched(m_tiles.size(), [&](std::size_t index, BatchSlot& slot) {
        applyNonIdealEnergyTile(m_tiles[index], slot, scale_factor);
      });
    } else {
    forEachLocalPatchBatched([&](std::size_t index, BatchSlot& slot) {
      PatchRuntime& patch = m_local[index];
      prepareSlot(index, slot, scale_factor);
      const NonIdealCoefficientLease lease(slot.workspace, slot.nonideal);
      slot.nonideal.resize(patch.binding.geometry, false);
      std::fill(patch.energy_rate.begin(), patch.energy_rate.end(), 0.0);
      m_nonideal->applyEnergyFlux(patch.binding.geometry, slot.workspace.primitives, patch.emf,
                                  scale_factor, 1.0, slot.nonideal, patch.energy_rate.span());
      copyRecords(patch.energy_records, slot.nonideal.boundary_energy);
    });
    }
    for (BatchSlot& slot : m_slots) {
      slot.slope_fallbacks = 0U;  // already counted by the EMF pass
    }
  });
  reconcileEnergyRecords();
  collective("nonideal.energy_apply", [&]() {
    for (PatchRuntime& patch : m_local) {
      applyBoundaryEnergyFluxes(patch.binding.geometry, patch.energy_records, 1.0,
                                patch.energy_rate.span());
    }
  });
  return stable;
}

void MhdLevelStepper::explicitNonIdealSubstep(MhdNonIdealOperatorKind kind,
                                              const MhdStageContext& sub,
                                              MhdTransportStageDiagnostics& diagnostics,
                                              MhdLevelAdvanceResult& result) {
  const double h = sub.dt_code;
  const auto require_stable = [&](double stable) {
    if (h > stable * (1.0 + 1.0e-12)) {
      MhdFailureContext failure = makeContext(
          kind == MhdNonIdealOperatorKind::kDiffusion ? "mhd_diffusion" : "mhd_hall",
          "stage coefficients grew beyond the forecast explicit stability bound");
      failure.time_code = sub.time_code;
      failure.scale_factor = sub.scale_factor;
      throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded, std::move(failure));
    }
  };
  snapshotStage0(false);
  require_stable(evaluateNonIdealRate(kind, sub.scale_factor, 0.5 * h, diagnostics, result));
  collective("nonideal.substep1", [&]() {
    for (PatchRuntime& patch : m_local) {
      std::span<double> energy = patch.binding.gas->totalEnergy();
      for (std::size_t cell = 0; cell < energy.size(); ++cell) {
        energy[cell] += h * patch.energy_rate[cell];
      }
      if (m_config.dual_energy) {
        std::span<double> entropy = patch.binding.gas->entropy();
        for (std::size_t cell = 0; cell < entropy.size(); ++cell) {
          entropy[cell] += h * patch.entropy_rate[cell];
        }
      }
      if (m_track_flux_integrals) {
        combineRecords(patch.energy_integral, patch.stage0_energy_integral, 0.0, 1.0,
                       &patch.energy_records, h);
      }
      applyCt(patch, patch.emf, h);
    }
  });
  reconcileFaces(false, nullptr);
  selectDualEnergy(sub.scale_factor_end, 0.5);
  require_stable(evaluateNonIdealRate(kind, sub.scale_factor_end, 0.5 * h, diagnostics, result));
  collective("nonideal.substep2", [&]() {
    for (PatchRuntime& patch : m_local) {
      std::span<double> energy = patch.binding.gas->totalEnergy();
      const std::span<const double> energy0 = stage0Energy(patch);
      for (std::size_t cell = 0; cell < energy.size(); ++cell) {
        energy[cell] = 0.5 * energy0[cell] + 0.5 * (energy[cell] + h * patch.energy_rate[cell]);
      }
      if (m_config.dual_energy) {
        std::span<double> entropy = patch.binding.gas->entropy();
        for (std::size_t cell = 0; cell < entropy.size(); ++cell) {
          entropy[cell] = 0.5 * patch.stage0_entropy[cell] +
              0.5 * (entropy[cell] + h * patch.entropy_rate[cell]);
        }
      }
      if (m_track_flux_integrals) {
        combineRecords(patch.energy_integral, patch.stage0_energy_integral, 0.5, 0.5,
                       &patch.energy_records, 0.5 * h);
      }
      combineMagnetic(patch, 0.5, 0.5);
      applyCt(patch, patch.emf, 0.5 * h);
    }
  });
  reconcileFaces(false, nullptr);
  selectDualEnergy(sub.scale_factor_end, 1.0);
}

void MhdLevelStepper::rkl2Cycle(const MhdStageContext& sub, std::int32_t stages,
                                MhdTransportStageDiagnostics& diagnostics,
                                MhdLevelAdvanceResult& result) {
  const MhdRkl2Coefficients coefficients = makeRkl2Coefficients(stages);
  const double tau = sub.dt_code;
  // All stages of one cycle use the cycle-midpoint scale factor for the
  // comoving coefficient conversion (second order in the slowly varying a);
  // physical properties are re-evaluated from every stage state.
  const double a_mid = 0.5 * (sub.scale_factor + sub.scale_factor_end);
  const double bound = rkl2StabilityFactor(stages);
  const auto require_stable = [&](double stable) {
    if (tau > stable * bound * (1.0 + 1.0e-12)) {
      MhdFailureContext failure =
          makeContext("mhd_rkl2", "stage coefficients grew beyond the RKL2 stability interval");
      failure.predicted_stages = static_cast<std::uint64_t>(stages);
      failure.time_code = sub.time_code;
      throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded, std::move(failure));
    }
  };
  // Weight of every L evaluation in Y_s, from the recurrence run backwards:
  // influence[j] = dY_s/dY_j. Used only by the heating diagnostics.
  std::vector<double> influence(static_cast<std::size_t>(stages) + 3U, 0.0);
  influence[static_cast<std::size_t>(stages)] = 1.0;
  for (auto j = static_cast<std::size_t>(stages) - 1U; j >= 1U; --j) {
    influence[j] = coefficients.mu[j + 1U] * influence[j + 1U] +
        (j + 2U <= static_cast<std::size_t>(stages)
             ? coefficients.nu[j + 2U] * influence[j + 2U]
             : 0.0);
  }
  double y0_rate_weight = coefficients.mu_tilde[1] * influence[1];
  for (std::size_t j = 2U; j <= static_cast<std::size_t>(stages); ++j) {
    y0_rate_weight += coefficients.gamma_tilde[j] * influence[j];
  }
  // Pass 06: the RKL2 L(Y_0) EMF borrows idle slot signal lanes for this cycle.
  lendRklEmf();
  RollbackGuard rkl_lease([this]() noexcept { returnRklEmf(); });
  snapshotStage0(false);  // Y_0 (energy + faces + integrals)
  require_stable(evaluateNonIdealRate(MhdNonIdealOperatorKind::kDiffusion, a_mid,
                                      y0_rate_weight * tau, diagnostics, result));
  collective("rkl2.stage1", [&]() {
    for (PatchRuntime& patch : m_local) {
      // Keep L(Y_0) and Y_{j-2} := Y_0.
      copyEdgeField(patch.emf_y0, patch.emf);
      copyLane(patch.energy_rate_y0.span(), patch.energy_rate.span());
      copyLane(patch.yjm2_energy.span(), stage0Energy(patch));
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        copyLane(patch.yjm2_faces[axis].span(), patch.stage0_faces[axis].span());
      }
      if (m_track_integral) {
        copyEdgeField(patch.yjm2_integral, patch.stage0_integral);
      }
      if (m_track_flux_integrals) {
        copyRecords(patch.energy_records_y0, patch.energy_records);
        copyRecords(patch.yjm2_energy_integral, patch.stage0_energy_integral);
        combineRecords(patch.energy_integral, patch.stage0_energy_integral, 0.0, 1.0,
                       &patch.energy_records_y0, coefficients.mu_tilde[1] * tau);
      }
      // Y_1 = Y_0 + mu~_1 tau L(Y_0).
      std::span<double> energy = patch.binding.gas->totalEnergy();
      for (std::size_t cell = 0; cell < energy.size(); ++cell) {
        energy[cell] += coefficients.mu_tilde[1] * tau * patch.energy_rate_y0[cell];
      }
      if (m_config.dual_energy) {
        copyLane(patch.entropy_rate_y0.span(), patch.entropy_rate.span());
        copyLane(patch.yjm2_entropy.span(), patch.stage0_entropy.span());
        std::span<double> entropy = patch.binding.gas->entropy();
        for (std::size_t cell = 0; cell < entropy.size(); ++cell) {
          entropy[cell] += coefficients.mu_tilde[1] * tau * patch.entropy_rate_y0[cell];
        }
      }
      applyCt(patch, patch.emf_y0, coefficients.mu_tilde[1] * tau);
    }
  });
  reconcileFaces(false, nullptr);
  selectDualEnergy(a_mid, influence[1]);
  ++diagnostics.rkl_stage_count;
  for (std::int32_t j = 2; j <= stages; ++j) {
    const auto index = static_cast<std::size_t>(j);
    const double mu = coefficients.mu[index];
    const double nu = coefficients.nu[index];
    const double y0_weight = 1.0 - mu - nu;
    const double mu_tilde_tau = coefficients.mu_tilde[index] * tau;
    const double gamma_tilde_tau = coefficients.gamma_tilde[index] * tau;
    require_stable(evaluateNonIdealRate(MhdNonIdealOperatorKind::kDiffusion, a_mid,
                                        coefficients.mu_tilde[index] * influence[index] * tau,
                                        diagnostics, result));
    collective("rkl2.stage", [&]() {
      for (PatchRuntime& patch : m_local) {
        // Y_j = mu Y_{j-1} + nu Y_{j-2} + (1-mu-nu) Y_0 + mu~ tau L(Y_{j-1})
        //       + gamma~ tau L(Y_0); rotate Y_{j-2}.
        std::span<double> energy = patch.binding.gas->totalEnergy();
        const std::span<const double> energy0 = stage0Energy(patch);
        for (std::size_t cell = 0; cell < energy.size(); ++cell) {
          const double previous = energy[cell];
          energy[cell] = mu * previous + nu * patch.yjm2_energy[cell] + y0_weight * energy0[cell] +
              mu_tilde_tau * patch.energy_rate[cell] + gamma_tilde_tau * patch.energy_rate_y0[cell];
          patch.yjm2_energy[cell] = previous;
        }
        if (m_config.dual_energy) {
          std::span<double> entropy = patch.binding.gas->entropy();
          for (std::size_t cell = 0; cell < entropy.size(); ++cell) {
            const double previous = entropy[cell];
            entropy[cell] = mu * previous + nu * patch.yjm2_entropy[cell] +
                y0_weight * patch.stage0_entropy[cell] +
                mu_tilde_tau * patch.entropy_rate[cell] +
                gamma_tilde_tau * patch.entropy_rate_y0[cell];
            patch.yjm2_entropy[cell] = previous;
          }
        }
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          std::span<double> lane = faceLane(patch, axis);
          MhdDoubleArray& yjm2 = patch.yjm2_faces[axis];
          const MhdDoubleArray& y0 = patch.stage0_faces[axis];
          for (std::size_t face = 0; face < lane.size(); ++face) {
            const double previous = lane[face];
            lane[face] = mu * previous + nu * yjm2[face] + y0_weight * y0[face];
            yjm2[face] = previous;
          }
        }
        if (m_track_integral) {
          for (std::size_t axis = 0; axis < 3U; ++axis) {
            std::span<double> lane = emfLane(patch.integral, axis);
            std::span<double> yjm2 = emfLane(patch.yjm2_integral, axis);
            const std::span<const double> y0 = emfLane(patch.stage0_integral, axis);
            for (std::size_t edge = 0; edge < lane.size(); ++edge) {
              const double previous = lane[edge];
              lane[edge] = mu * previous + nu * yjm2[edge] + y0_weight * y0[edge];
              yjm2[edge] = previous;
            }
          }
        }
        if (m_track_flux_integrals) {
          for (std::size_t axis = 0; axis < 3U; ++axis) {
            for (std::size_t side = 0; side < 2U; ++side) {
              std::span<double> lane = patch.energy_integral.values[axis][side].span();
              std::span<double> yjm2 = patch.yjm2_energy_integral.values[axis][side].span();
              const std::span<const double> y0 =
                  patch.stage0_energy_integral.values[axis][side].span();
              const std::span<const double> rate = patch.energy_records.values[axis][side].span();
              const std::span<const double> rate0 =
                  patch.energy_records_y0.values[axis][side].span();
              for (std::size_t face = 0; face < lane.size(); ++face) {
                const double previous = lane[face];
                lane[face] = mu * previous + nu * yjm2[face] + y0_weight * y0[face] +
                    mu_tilde_tau * rate[face] + gamma_tilde_tau * rate0[face];
                yjm2[face] = previous;
              }
            }
          }
        }
        // Magnetic parts of the L terms (L_Phi = -C(E)).
        applyCt(patch, patch.emf, mu_tilde_tau);
        applyCt(patch, patch.emf_y0, gamma_tilde_tau);
      }
    });
    reconcileFaces(false, nullptr);
    selectDualEnergy(a_mid, influence[index]);
    ++diagnostics.rkl_stage_count;
  }
  ++diagnostics.rkl_cycle_count;
}

void MhdLevelStepper::diffusionHalf(const MhdStageContext& sub,
                                    MhdTransportStageDiagnostics& diagnostics,
                                    MhdLevelAdvanceResult& result) {
  if (!m_nonideal->diffusionEnabled() || !(sub.dt_code > 0.0)) {
    return;
  }
  const double stable = m_forecast_dt_diffusion;
  if (!std::isfinite(stable)) {
    return;  // all diffusion coefficients exactly zero: exact no-op
  }
  const double ratio = sub.dt_code / stable;
  if (ratio <= static_cast<double>(m_nonideal->limits().rkl_switch_ratio)) {
    // Explicit SSPRK2 with the least number of equal substeps h <= dt_D.
    const auto substeps =
        static_cast<std::int32_t>(std::max(1.0, std::ceil(ratio * (1.0 - 1.0e-12))));
    for (std::int32_t step = 0; step < substeps; ++step) {
      const double begin = static_cast<double>(step) / substeps;
      const double end = static_cast<double>(step + 1) / substeps;
      explicitNonIdealSubstep(MhdNonIdealOperatorKind::kDiffusion,
                              subIntervalContext(sub, begin, end), diagnostics, result);
      ++diagnostics.explicit_diffusion_substeps;
    }
    return;
  }
  const MhdRkl2Plan plan = planRkl2(ratio, m_nonideal->limits().rkl_max_stages);
  if (m_interval_rkl_stages + plan.totalStages() > m_nonideal->limits().rkl_stage_cost_cap) {
    MhdFailureContext failure =
        makeContext("mhd_rkl2", "RKL2 stage forecast exceeds the per-interval cost cap");
    failure.predicted_stages =
        static_cast<std::uint64_t>(m_interval_rkl_stages + plan.totalStages());
    throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded, std::move(failure));
  }
  m_interval_rkl_stages += plan.totalStages();
  for (std::int32_t cycle = 0; cycle < plan.cycles; ++cycle) {
    const double begin = static_cast<double>(cycle) / plan.cycles;
    const double end = static_cast<double>(cycle + 1) / plan.cycles;
    rkl2Cycle(subIntervalContext(sub, begin, end), plan.stages_per_cycle, diagnostics, result);
  }
}

// ---------------------------------------------------------------------------
// Cosmic ray anisotropic diffusion (RKL2 on the composite grid)
// ---------------------------------------------------------------------------

void MhdLevelStepper::cosmicRayFaceRates(std::size_t patch_index, BatchSlot& slot, const MhdPatchGeometry& shape,
                                         const std::array<std::size_t, 3>& first, double scale_factor,
                                         bool tally) {
  PatchRuntime& patch = m_local[patch_index];
  const MhdCosmicRayDiffusion& model = *m_config.cosmic_ray_diffusion;
  const MhdPrimitivePatch& w = slot.workspace.primitives;
  const MhdPatchGeometry& g = patch.binding.geometry;
  const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
  const std::array<double, 3> dx{shape.dx_comoving, shape.dy_comoving, shape.dz_comoving};
  const double inverse_a2 = 1.0 / (scale_factor * scale_factor);
  const double kappa_parallel = model.kappa_parallel * inverse_a2;
  const double kappa_perpendicular = model.kappa_perpendicular * inverse_a2;
  // The primitive field is B_c / sqrt(a), and |B_c| = a^2 |B|.
  const double threshold = model.weak_field_threshold * scale_factor * std::sqrt(scale_factor);
  const MhdDoubleArray& e = w.cosmic_ray_energy;
  const auto at = [&](const MhdIndex3& c) { return e[w.index(c)]; };
  const auto field = [&](const MhdIndex3& c) {
    const std::size_t index = w.index(c);
    return std::array<double, 3>{w.field(MhdAxis::kX)[index], w.field(MhdAxis::kY)[index],
                                 w.field(MhdAxis::kZ)[index]};
  };
  // Flux through the face between cells `left` and `left + 1` along `axis`.
  const auto faceFlux = [&](const MhdIndex3& left, std::size_t axis) {
    MhdIndex3 right = left;
    right[axis] += 1;
    std::array<double, 3> gradient{};
    gradient[axis] = (at(right) - at(left)) / dx[axis];
    for (std::size_t t = 0; t < 3U; ++t) {
      if (t == axis) {
        continue;
      }
      MhdIndex3 lp = left, lm = left, rp = right, rm = right;
      lp[t] += 1;
      lm[t] -= 1;
      rp[t] += 1;
      rm[t] -= 1;
      gradient[t] = limitedTransverseSlope((at(lp) - at(left)) / dx[t], (at(left) - at(lm)) / dx[t],
                                           (at(rp) - at(right)) / dx[t], (at(right) - at(rm)) / dx[t]);
    }
    const std::array<double, 3> bl = field(left);
    const std::array<double, 3> br = field(right);
    return anisotropicFaceFlux({0.5 * (bl[0] + br[0]), 0.5 * (bl[1] + br[1]), 0.5 * (bl[2] + br[2])}, gradient,
                               axis, kappa_parallel, kappa_perpendicular, kappa_parallel, threshold);
  };
  for (std::size_t k = 0; k < shape.nz; ++k) {
    for (std::size_t j = 0; j < shape.ny; ++j) {
      for (std::size_t i = 0; i < shape.nx; ++i) {
        const MhdIndex3 c{static_cast<std::ptrdiff_t>(i), static_cast<std::ptrdiff_t>(j),
                          static_cast<std::ptrdiff_t>(k)};
        const std::array<std::size_t, 3> p{first[0] + i, first[1] + j, first[2] + k};
        double rate = 0.0;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          MhdIndex3 below = c;
          below[axis] -= 1;
          for (std::size_t side = 0; side < 2U; ++side) {
            const bool on_patch = side == 0U ? p[axis] == 0U : p[axis] + 1U == n[axis];
            const bool wall = on_patch && (side == 0U ? patch.boundary.lower[axis] : patch.boundary.upper[axis]) ==
                                              MhdBoundaryKind::kReflectingConductingWall;
            const double flux = wall ? 0.0 : faceFlux(side == 0U ? below : c, axis);
            if (on_patch) {
              patch.energy_records.at(axis, side, p[(axis + 1U) % 3U], p[(axis + 2U) % 3U]) = flux;
            } else {
              rate += (side == 0U ? flux : -flux) / dx[axis];
            }
          }
        }
        const std::size_t cell = g.cellIndex(p[0], p[1], p[2]);
        patch.cr_rate[cell] = rate;
        if (tally) {
          const std::array<double, 3> b = field(c);
          const double volume = shape.cellVolume();
          if (!(std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) > threshold)) {
            slot.cosmic_tally[0] += at(c) * volume;
          }
          slot.cosmic_tally[1] += at(c) * volume;
        }
      }
    }
  }
}

void MhdLevelStepper::cosmicRayDiffusionRate(double scale_factor, bool tally) {
  exchangeHalo(scale_factor);
  collective("cosmic_rays.rate", [&]() {
    if (!m_tiles.empty()) {
      forEachBatched(m_tiles.size(), [&](std::size_t index, BatchSlot& slot) {
        const Tile& tile = m_tiles[index];
        prepareTile(tile, slot, scale_factor);
        cosmicRayFaceRates(tile.patch, slot, tileGeometry(tile), {tile.first[0], tile.first[1], tile.first[2]},
                           scale_factor, tally);
      });
    } else {
      forEachLocalPatchBatched([&](std::size_t index, BatchSlot& slot) {
        prepareSlot(index, slot, scale_factor);
        cosmicRayFaceRates(index, slot, m_local[index].binding.geometry, {0U, 0U, 0U}, scale_factor, tally);
      });
    }
  });
  reconcileEnergyRecords();
  collective("cosmic_rays.boundary", [&]() {
    for (PatchRuntime& patch : m_local) {
      const MhdPatchGeometry& g = patch.binding.geometry;
      const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
      const std::array<double, 3> dx{g.dx_comoving, g.dy_comoving, g.dz_comoving};
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        const std::size_t t1 = (axis + 1U) % 3U;
        const std::size_t t2 = (axis + 2U) % 3U;
        for (std::size_t side = 0; side < 2U; ++side) {
          const double sign = side == 0U ? 1.0 : -1.0;
          for (std::size_t b = 0; b < n[t2]; ++b) {
            for (std::size_t a = 0; a < n[t1]; ++a) {
              std::array<std::size_t, 3> c{};
              c[axis] = side == 0U ? 0U : n[axis] - 1U;
              c[t1] = a;
              c[t2] = b;
              patch.cr_rate[g.cellIndex(c[0], c[1], c[2])] +=
                  sign * patch.energy_records.at(axis, side, a, b) / dx[axis];
            }
          }
        }
      }
    }
  });
}

void MhdLevelStepper::cosmicRayDiffusionHalf(const MhdStageContext& sub, MhdLevelAdvanceResult& result) {
  const MhdCosmicRayDiffusion& model = *m_config.cosmic_ray_diffusion;
  const double a = 0.5 * (sub.scale_factor + sub.scale_factor_end);
  const double kappa = std::max(model.kappa_parallel, model.kappa_perpendicular) / (a * a);
  if (!(kappa > 0.0) || !(sub.dt_code > 0.0)) {
    return;
  }
  double stable = std::numeric_limits<double>::infinity();
  for (const PatchRuntime& patch : m_local) {
    const MhdPatchGeometry& g = patch.binding.geometry;
    const double inverse = 1.0 / (g.dx_comoving * g.dx_comoving) + 1.0 / (g.dy_comoving * g.dy_comoving) +
        1.0 / (g.dz_comoving * g.dz_comoving);
    stable = std::min(stable, model.cfl / (2.0 * kappa * inverse));
  }
  if (m_transport->size() > 1) {
    stable = m_transport->allreduceMinDouble(stable);
  }
  // Intermediate stages may be negative: admitted by the preparation below.
  const auto setSigned = [&](bool value) noexcept {
    for (BatchSlot& slot : m_slots) {
      slot.workspace.signed_cosmic_rays = value;
    }
  };
  setSigned(true);
  const RollbackGuard restore([&]() noexcept { setSigned(false); });
  for (BatchSlot& slot : m_slots) {
    slot.cosmic_tally = {};
  }
  bool tally = true;
  std::int64_t parts = 1;
  std::int64_t done = 0;
  while (done < parts) {
    const double h = sub.dt_code / static_cast<double>(parts);
    const double ratio = h / stable;
    std::int32_t stages = 1;
    if (ratio > 1.0) {
      stages = selectRkl2StageCount(ratio, 4096);
      if (stages <= 0 || stages > 4096) {
        throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded,
                       makeContext("mhd_cosmic_rays", "diffusion needs more than 4096 RKL2 stages"));
      }
    }
    for (PatchRuntime& patch : m_local) {
      copyLane(patch.cr_y0.span(), std::as_const(*patch.binding.gas).cosmicRayEnergy());
    }
    cosmicRayDiffusionRate(a, tally);
    tally = false;
    ++result.cosmic_ray_diffusion_stages;
    if (stages == 1) {
      for (PatchRuntime& patch : m_local) {
        std::span<double> e = patch.binding.gas->cosmicRayEnergy();
        for (std::size_t cell = 0; cell < e.size(); ++cell) {
          e[cell] += h * patch.cr_rate[cell];
        }
      }
    } else {
      const MhdRkl2Coefficients co = makeRkl2Coefficients(stages);
      for (PatchRuntime& patch : m_local) {
        std::span<double> e = patch.binding.gas->cosmicRayEnergy();
        copyLane(patch.cr_rate0.span(), patch.cr_rate.span());
        copyLane(patch.cr_yjm2.span(), patch.cr_y0.span());
        for (std::size_t cell = 0; cell < e.size(); ++cell) {
          e[cell] = patch.cr_y0[cell] + co.mu_tilde[1] * h * patch.cr_rate0[cell];
        }
      }
      for (std::size_t j = 2U; j <= static_cast<std::size_t>(stages); ++j) {
        cosmicRayDiffusionRate(a, false);
        ++result.cosmic_ray_diffusion_stages;
        for (PatchRuntime& patch : m_local) {
          std::span<double> e = patch.binding.gas->cosmicRayEnergy();
          for (std::size_t cell = 0; cell < e.size(); ++cell) {
            const double previous = e[cell];
            e[cell] = co.mu[j] * previous + co.nu[j] * patch.cr_yjm2[cell] +
                (1.0 - co.mu[j] - co.nu[j]) * patch.cr_y0[cell] + co.mu_tilde[j] * h * patch.cr_rate[cell] +
                co.gamma_tilde[j] * h * patch.cr_rate0[cell];
            patch.cr_yjm2[cell] = previous;
          }
        }
      }
    }
    // Accept only a non-negative result; nothing is clipped.
    std::uint64_t negative = 0U;
    for (const PatchRuntime& patch : m_local) {
      for (const double e : std::as_const(*patch.binding.gas).cosmicRayEnergy()) {
        negative |= e >= 0.0 ? 0U : 1U;
      }
    }
    if (m_transport->size() > 1) {
      negative = m_transport->allreduceMaxUint64(negative);
    }
    if (negative != 0U) {
      for (PatchRuntime& patch : m_local) {
        copyLane(patch.binding.gas->cosmicRayEnergy(), patch.cr_y0.span());
      }
      if (stages == 1) {
        throw MhdError(MhdErrorCode::kNonPositiveState,
                       makeContext("mhd_cosmic_rays", "the explicit diffusion step gives negative energy"));
      }
      ++result.cosmic_ray_diffusion_retries;
      parts *= 2;
      done *= 2;
      continue;
    }
    ++done;
  }
  std::array<double, 2> total{};
  for (const BatchSlot& slot : m_slots) {
    total[0] += slot.cosmic_tally[0];
    total[1] += slot.cosmic_tally[1];
  }
  if (m_transport->size() > 1) {
    m_transport->allreduceSumDoubles(total);
  }
  result.cosmic_ray_weak_field_fraction = total[1] > 0.0 ? total[0] / total[1] : 0.0;
}

void MhdLevelStepper::hallHalf(const MhdStageContext& sub,
                               MhdTransportStageDiagnostics& diagnostics,
                               MhdLevelAdvanceResult& result) {
  if (!m_nonideal->hallEnabled() || !(sub.dt_code > 0.0)) {
    return;
  }
  const double stable = m_forecast_dt_hall;
  if (!std::isfinite(stable)) {
    return;  // eta_H exactly zero everywhere: exact no-op
  }
  const double ratio = sub.dt_code / stable;
  if (!std::isfinite(ratio) ||
      ratio > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
    throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded,
                   makeContext("mhd_hall", "Hall subcycle forecast is not representable"));
  }
  const auto subcycles =
      static_cast<std::int64_t>(std::max(1.0, std::ceil(ratio * (1.0 - 1.0e-12))));
  if (m_interval_hall_subcycles + subcycles > m_nonideal->limits().hall_subcycle_cost_cap) {
    MhdFailureContext failure =
        makeContext("mhd_hall", "Hall subcycle forecast exceeds the per-interval cost cap");
    failure.predicted_stages = static_cast<std::uint64_t>(m_interval_hall_subcycles + subcycles);
    throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded, std::move(failure));
  }
  m_interval_hall_subcycles += subcycles;
  for (std::int64_t step = 0; step < subcycles; ++step) {
    const double begin = static_cast<double>(step) / static_cast<double>(subcycles);
    const double end = static_cast<double>(step + 1) / static_cast<double>(subcycles);
    explicitNonIdealSubstep(MhdNonIdealOperatorKind::kHall, subIntervalContext(sub, begin, end),
                            diagnostics, result);
    ++diagnostics.hall_subcycle_count;
  }
}

// Pre-mutation stiffness forecast at the interval-start state (rank-global
// minima): the explicit bounds and, when requested, the per-interval Hall/RKL
// cost caps for both halves. Only scratch is written.
void MhdLevelStepper::forecastNonIdeal(const MhdStageContext& interval,
                                       MhdTransportStageDiagnostics& diagnostics,
                                       MhdLevelAdvanceResult& result, bool enforce_caps) {
  exchangeHalo(interval.scale_factor);
  double dt_diffusion = std::numeric_limits<double>::infinity();
  double dt_hall = std::numeric_limits<double>::infinity();
  collective("nonideal.forecast", [&]() {
    std::array<double, k_max_batch_slots> slot_d{};
    std::array<double, k_max_batch_slots> slot_h{};
    slot_d.fill(std::numeric_limits<double>::infinity());
    slot_h.fill(std::numeric_limits<double>::infinity());
    const auto sample = [&](const MhdPatchGeometry& geometry, BatchSlot& slot) {
      const NonIdealCoefficientLease lease(slot.workspace, slot.nonideal);
      slot.nonideal.resize(geometry, false);
      m_nonideal->evaluateCoefficients(geometry, slot.workspace.primitives, interval.scale_factor,
                                       slot.nonideal, slot.transport);
      const auto s = static_cast<std::size_t>(&slot - m_slots.data());
      slot_d[s] = std::min(slot_d[s], m_nonideal->diffusionStableTimeStep(geometry, slot.nonideal));
      slot_h[s] = std::min(slot_h[s], m_nonideal->hallStableTimeStep(geometry, slot.nonideal));
    };
    if (!m_tiles.empty()) {
      forEachBatched(m_tiles.size(), [&](std::size_t index, BatchSlot& slot) {
        prepareTile(m_tiles[index], slot, interval.scale_factor);
        sample(tileGeometry(m_tiles[index]), slot);
      });
    } else {
      forEachLocalPatchBatched([&](std::size_t index, BatchSlot& slot) {
        prepareSlot(index, slot, interval.scale_factor);
        sample(m_local[index].binding.geometry, slot);
      });
    }
    for (std::size_t s = 0; s < m_slots.size(); ++s) {
      dt_diffusion = std::min(dt_diffusion, slot_d[s]);
      dt_hall = std::min(dt_hall, slot_h[s]);
      diagnostics += m_slots[s].transport;
      m_slots[s].transport = MhdTransportStageDiagnostics{};
      result.ghost_prolongation_slope_fallbacks += m_slots[s].slope_fallbacks;
      m_slots[s].slope_fallbacks = 0U;
    }
  });
  if (m_transport->size() > 1) {
    dt_diffusion = m_transport->allreduceMinDouble(dt_diffusion);
    dt_hall = m_transport->allreduceMinDouble(dt_hall);
  }
  m_forecast_dt_diffusion =
      m_nonideal->diffusionEnabled() ? dt_diffusion : std::numeric_limits<double>::infinity();
  m_forecast_dt_hall =
      m_nonideal->hallEnabled() ? dt_hall : std::numeric_limits<double>::infinity();
  diagnostics.min_diffusion_dt_code =
      std::isfinite(m_forecast_dt_diffusion) ? m_forecast_dt_diffusion : 0.0;
  diagnostics.min_hall_dt_code = std::isfinite(m_forecast_dt_hall) ? m_forecast_dt_hall : 0.0;
  if (!enforce_caps) {
    return;
  }
  const double half = 0.5 * interval.dt_code;
  if (std::isfinite(m_forecast_dt_hall)) {
    const double subcycles = 2.0 * std::ceil(half / m_forecast_dt_hall);
    if (subcycles > static_cast<double>(m_nonideal->limits().hall_subcycle_cost_cap)) {
      MhdFailureContext failure =
          makeContext("mhd_hall", "forecast Hall subcycles exceed the per-interval cost cap");
      failure.predicted_stages = static_cast<std::uint64_t>(std::min(subcycles, 1.0e18));
      throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded, std::move(failure));
    }
  }
  if (std::isfinite(m_forecast_dt_diffusion)) {
    const double ratio = half / m_forecast_dt_diffusion;
    if (ratio > static_cast<double>(m_nonideal->limits().rkl_switch_ratio)) {
      const MhdRkl2Plan plan = planRkl2(ratio, m_nonideal->limits().rkl_max_stages);
      if (2 * plan.totalStages() > m_nonideal->limits().rkl_stage_cost_cap) {
        MhdFailureContext failure =
            makeContext("mhd_rkl2", "forecast RKL2 stages exceed the per-interval cost cap");
        failure.predicted_stages = static_cast<std::uint64_t>(2 * plan.totalStages());
        throw MhdError(MhdErrorCode::kStiffnessBudgetExceeded, std::move(failure));
      }
    }
  }
}

void MhdLevelStepper::validateAccepted(double scale_factor, MhdLevelAdvanceResult& result) {
  double divergence = 0.0;
  collective("validate.accepted", [&]() {
    for (PatchRuntime& patch : m_local) {
      const MhdPatchGeometry& g = patch.binding.geometry;
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            MhdPrimitiveState w{};
            if (!m_operator.recoverCellPrimitive(
                    patch.binding.gas->loadGas(g.cellIndex(i, j, k)),
                    MhdStepOperator::cellFieldFromFaces(g, patch.binding.faces.phi_x,
                                                        patch.binding.faces.phi_y,
                                                        patch.binding.faces.phi_z, i, j, k),
                    scale_factor, w) ||
                (m_config.cosmic_ray_lane &&
                 !(patch.binding.gas->cosmicRayEnergy()[g.cellIndex(i, j, k)] >= 0.0))) {
              MhdFailureContext failure =
                  makeContext("mhd_level_stepper", "inadmissible cell(s) in the candidate end state");
              failure.patch_id = patch.binding.patch_id;
              failure.scale_factor = scale_factor;
              throw MhdError(MhdErrorCode::kNonPositiveState, std::move(failure));
            }
          }
        }
      }
      const double normalizer = magneticDivergenceNormalizer(
          g, patch.binding.faces.phi_x, patch.binding.faces.phi_y, patch.binding.faces.phi_z);
      const double imbalance = maxFluxImbalance(g, patch.binding.faces.phi_x,
                                                patch.binding.faces.phi_y,
                                                patch.binding.faces.phi_z);
      const double norm = normalizer > 0.0 && std::isfinite(normalizer)
          ? imbalance / normalizer
          : (imbalance > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
      divergence = std::max(divergence, norm);
      MhdFailureContext context = makeContext("mhd_level_stepper", "post-interval strict CT");
      context.patch_id = patch.binding.patch_id;
      context.geometry_generation = patch.binding.geometry_generation;
      context.scale_factor = scale_factor;
      requireDivergenceContract(norm, m_policy.divergence_tolerance, context);
    }
  });
  result.divergence_max_normalized =
      m_transport->size() > 1 ? m_transport->allreduceMaxDouble(divergence) : divergence;
}

// ---------------------------------------------------------------------------
// Memory plan and governed admission
// ---------------------------------------------------------------------------

std::uint64_t MhdLevelStepper::topologyCapacityBytes() const noexcept {
  std::uint64_t bytes = m_topo.capacity() * sizeof(TopoPatch) +
      m_local.capacity() * sizeof(PatchRuntime) + m_slots.capacity() * sizeof(BatchSlot) +
      m_tiles.capacity() * sizeof(Tile);
  for (const auto& bins : m_bins) {
    bytes += bins.capacity() * sizeof(bins.front());
  }
  for (const std::vector<Item>* list :
       {&m_halo_items, &m_face_self_items, &m_face_cross_items, &m_edge_self_items,
        &m_edge_cross_items, &m_record_self_items, &m_record_cross_items, &m_face_fine_items,
        &m_record_fine_items, &m_energy_self_items, &m_energy_cross_items, &m_energy_fine_items}) {
    bytes += list->capacity() * sizeof(Item);
  }
  for (const std::vector<Item>& list : m_edge_fine_items) {
    bytes += list.capacity() * sizeof(Item);
  }
  for (const PatchRuntime& patch : m_local) {
    bytes += patch.halo.items.capacity() * sizeof(Item) +
        patch.halo.prolong_cells.capacity() * sizeof(ProlongCell) +
        patch.halo.prolong_faces.capacity() * sizeof(ProlongFace);
  }
  return bytes;
}

MhdLevelCapacityBreakdown MhdLevelStepper::measuredCapacity() const noexcept {
  MhdLevelCapacityBreakdown measured{};
  std::uint64_t bytes = 0U;
  for (const PatchRuntime& patch : m_local) {
    bytes += patch.halo_import.ownedCapacityBytes() + patch.rollback_gas.ownedCapacityBytes() +
        patch.stage0_gas.ownedCapacityBytes() + patch.stage0_energy.ownedCapacityBytes() +
        patch.increment.ownedCapacityBytes() +
        patch.stage0_entropy.ownedCapacityBytes() + patch.entropy_rate.ownedCapacityBytes() +
        patch.yjm2_entropy.ownedCapacityBytes() + patch.entropy_rate_y0.ownedCapacityBytes() +
        patch.emf.ownedCapacityBytes() + patch.records.ownedCapacityBytes() +
        patch.energy_rate.ownedCapacityBytes() + patch.energy_records.ownedCapacityBytes() +
        patch.cr_y0.ownedCapacityBytes() + patch.cr_yjm2.ownedCapacityBytes() +
        patch.cr_rate0.ownedCapacityBytes() + patch.cr_rate.ownedCapacityBytes() +
        patch.yjm2_energy.ownedCapacityBytes() + patch.energy_rate_y0.ownedCapacityBytes() +
        patch.emf_y0.ownedCapacityBytes() + patch.integral.ownedCapacityBytes() +
        patch.stage0_integral.ownedCapacityBytes() + patch.yjm2_integral.ownedCapacityBytes() +
        patch.gas_integral.ownedCapacityBytes() + patch.stage0_gas_integral.ownedCapacityBytes() +
        patch.rollback_gas_integral.ownedCapacityBytes() +
        patch.energy_integral.ownedCapacityBytes() +
        patch.stage0_energy_integral.ownedCapacityBytes() +
        patch.yjm2_energy_integral.ownedCapacityBytes() +
        patch.energy_records_y0.ownedCapacityBytes() +
        patch.rollback_energy_integral.ownedCapacityBytes() +
        patch.closure_particle.ownedCapacityBytes() + patch.closure_mass.ownedCapacityBytes();
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      bytes += patch.rollback_faces[axis].ownedCapacityBytes() +
          patch.stage0_faces[axis].ownedCapacityBytes() + patch.yjm2_faces[axis].ownedCapacityBytes();
    }
  }
  measured.level_resident_bytes = bytes;
  bytes = 0U;
  for (const BatchSlot& slot : m_slots) {
    bytes += slot.workspace.ownedCapacityBytes() + slot.nonideal.ownedCapacityBytes() +
        slot.cell_samples.ownedCapacityBytes() + slot.face_samples.ownedCapacityBytes() +
        slot.values.capacity() * sizeof(double) + slot.tile_increment.ownedCapacityBytes() +
        slot.tile_emf.ownedCapacityBytes() + slot.tile_records.ownedCapacityBytes() +
        slot.tile_energy_rate.ownedCapacityBytes() + slot.tile_mass[0].ownedCapacityBytes() +
        slot.tile_mass[1].ownedCapacityBytes() + slot.tile_mass[2].ownedCapacityBytes();
    measured.max_slot_signal_bytes =
        std::max(measured.max_slot_signal_bytes, slot.workspace.signals.ownedCapacityBytes());
  }
  bytes += m_exchange_scratch.capacity() * sizeof(double);
  measured.batch_scratch_bytes = bytes;
  measured.communication_bytes = communicationCapacityBytes();
  return measured;
}

std::uint64_t MhdLevelStepper::ownedCapacityBytes() const noexcept {
  const MhdLevelCapacityBreakdown measured = measuredCapacity();
  return measured.level_resident_bytes + measured.batch_scratch_bytes;
}

std::size_t MhdLevelStepper::maxLocalExchangeValues() const {
  std::size_t values = 0U;
  const auto inspect = [&](const std::vector<Item>& list) {
    for (const auto& item : list) {
      if (!exchangeItemCrossesRank(item)) values = std::max(values, itemValueCount(item));
    }
  };
  for (const auto* list : {&m_face_cross_items, &m_edge_cross_items, &m_record_cross_items,
                           &m_face_fine_items, &m_record_fine_items,
                           &m_energy_cross_items, &m_energy_fine_items}) {
    inspect(*list);
  }
  for (const auto& list : m_edge_fine_items) inspect(list);
  return values;
}

MhdLevelMemoryPlan MhdLevelStepper::planMemory(const MhdLevelAdvanceOptions& mode,
                                               const MhdResourceLimits& limits) const {
  MhdLevelMemoryPlan plan{};
  plan.external_phase_resident_bytes = limits.external_phase_resident_bytes;
  // Pass 05 (M05-01): retained capacity is monotonic (ensureAllocated never
  // frees a lane family once grown), so the plan covers the requested mode
  // AND every family already allocated by an earlier admitted mode.
  const bool nonideal = mode.nonideal != nullptr || m_allocated_nonideal;
  const bool super = (mode.nonideal != nullptr && mode.nonideal->diffusionEnabled()) ||
      m_allocated_super;
  const bool integrals = mode.produce_edge_integrals || m_allocated_integral;
  const bool flux_integrals = mode.produce_boundary_flux_integrals || m_allocated_flux_integrals;
  const bool mass_integrals = mode.produce_face_mass_integrals || m_allocated_mass_integrals;
  const auto lane = [](std::size_t count) -> std::uint64_t {
    return count == 0U ? 0U : mhdAlignedLaneBytes(count);
  };
  const auto record_bytes = [&](const MhdPatchGeometry& g, std::size_t per_face) {
    std::uint64_t bytes = 0U;
    const std::array<std::size_t, 3> plane{g.ny * g.nz, g.nx * g.nz, g.nx * g.ny};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      bytes += 2U * lane(per_face * plane[axis]);
    }
    return bytes;
  };
  // Per-lane maxima of the batch workspace over local shapes (retained
  // capacity of a reusable slot: every MhdDoubleArray keeps its largest size).
  // Pass 05 (M05-01): derived from the SAME descriptors that ensureAllocated()
  // reserves (mhdStageWorkspaceLayout with borrowed EMF/record outputs, i.e.
  // 9 primitive + 3 staggered + 12 signal lanes, and nonIdealSlotCounts), so
  // the four R-UCT-era signal lanes per normal can no longer be omitted.
  MhdStageWorkspaceLayout slot_layout{};
  slot_layout.owns_edge_outputs = false;
  std::array<std::size_t, k_nonideal_slot_lanes> nonideal_counts{};
  std::uint32_t max_cell_samples = 0U;
  std::uint32_t max_face_samples = 0U;
  std::size_t max_item_values = 0U;
  std::size_t max_padded_cells = 0U;  // pass 19: inverse_mu_amu slot lane
  std::uint64_t tile_output_bytes = 0U;  // MHD-21A: tile-sized kernel outputs
  for (const PatchRuntime& patch : m_local) {
    const MhdPatchGeometry& geo = patch.binding.geometry;
    const std::size_t cells = geo.cellCount();
    const std::uint64_t gas6 = m_gas_lanes * lane(cells);
    const std::uint64_t faces3 =
        lane(geo.faceCountX()) + lane(geo.faceCountY()) + lane(geo.faceCountZ());
    const std::uint64_t edges3 =
        lane(geo.edgeCountX()) + lane(geo.edgeCountY()) + lane(geo.edgeCountZ());
    const std::uint64_t gas_records = record_bytes(geo, m_record_width);
    const std::uint64_t energy_records = record_bytes(geo, 1U);
    // Level-resident per patch: rollback gas+faces, stage-0 faces, increment,
    // stage EMF (also the slot's borrowed EMF output), boundary records (also
    // the slot's borrowed record output), cross-rank halo import. The stage-0
    // GAS image exists only when a non-ideal operator is admitted (pass 05:
    // in an ideal-only interval it is the rollback image itself).
    std::uint64_t resident = (gas6 + faces3) + faces3 + gas6 + edges3 + gas_records +
        lane(static_cast<std::size_t>(patch.halo.import_doubles));
    if (nonideal) {
      // Pass 06: stage-0 ENERGY lane only (+ rate lane, energy records).
      resident += lane(cells) + lane(cells) + energy_records;
      if (m_config.dual_energy) {
        resident += 2U * lane(cells);  // stage-0 and rate of rho s
      }
    }
    if (super) {
      // Pass 06: L(Y_0) EMF lives in the patch's own slot when every patch has
      // one (single-patch RKL2 reference admission); otherwise level-resident.
      resident += faces3 + 2U * lane(cells) + (rklEmfLentFromSlots() ? 0U : edges3);
      if (m_config.dual_energy) {
        resident += 2U * lane(cells);  // Y_{j-2} and L(Y_0) of rho s
      }
    }
    if (m_config.cosmic_ray_diffusion) {
      resident += 4U * lane(cells) + (nonideal ? 0U : energy_records);
    }
    if (integrals) {
      resident += 2U * edges3 + (super ? edges3 : 0U);
    }
    if (mass_integrals) {
      resident += 2U * faces3;  // pass 06: per-stage accepted face mass integrals
    }
    if (m_config.particle_closure_lane) {
      resident += 2U * lane(cells);  // pass 19: particle-closure lanes (P, M_c)
    }
    if (flux_integrals) {
      resident += 3U * gas_records;
      if (nonideal) {
        resident += 3U * energy_records;
      }
      if (super) {
        resident += 2U * energy_records;
      }
    }
    plan.level_resident_bytes += resident;
    plan.active_cells += cells;
    const MhdPatchGeometry shape = slotGeometry(patch);
    slot_layout.maxWith(
        mhdStageWorkspaceLayout(shape, m_policy.reconstruction, /*owns_edge_outputs=*/false));
    if (m_config.particle_closure_lane || m_config.cosmic_ray_lane) {
      const std::size_t ghost = m_policy.ghostCells();
      max_padded_cells = std::max(max_padded_cells, (shape.nx + 2U * ghost) *
                                                        (shape.ny + 2U * ghost) *
                                                        (shape.nz + 2U * ghost));
    }
    if (!m_tiles.empty()) {
      std::uint64_t bytes = m_gas_lanes * lane(shape.cellCount()) + lane(shape.edgeCountX()) +
          lane(shape.edgeCountY()) + lane(shape.edgeCountZ()) +
          record_bytes(shape, m_record_width);
      if (nonideal) {
        bytes += lane(shape.cellCount());
      }
      if (mass_integrals) {
        bytes += lane(shape.faceCountX()) + lane(shape.faceCountY()) + lane(shape.faceCountZ());
      }
      tile_output_bytes = std::max(tile_output_bytes, bytes);
    }
    if (nonideal) {
      const auto counts = nonIdealSlotCounts(shape);
      for (std::size_t index = 0; index < counts.size(); ++index) {
        nonideal_counts[index] = std::max(nonideal_counts[index], counts[index]);
      }
    }
    max_cell_samples = std::max(max_cell_samples, patch.halo.cell_sample_count);
    max_face_samples = std::max(max_face_samples, patch.halo.face_sample_count);
    for (const Item& item : patch.halo.items) {
      if (m_topo[item.src].local != k_npos) {
        max_item_values = std::max(max_item_values, itemValueCount(item));
      }
    }
  }
  if (nonideal) {
    foldCoefficientLanesIntoSignals(slot_layout, nonideal_counts);
  }
  std::uint64_t per_slot = slot_layout.alignedBytes();
  for (const std::size_t count : nonideal_counts) {
    per_slot += count == 0U ? 0U : lane(count);
  }
  plan.slot_signal_bytes = slot_layout.signalBytes();
  per_slot += tile_output_bytes;
  const std::uint64_t padded_lanes = (m_config.particle_closure_lane ? 1U : 0U) + (m_config.cosmic_ray_lane ? 1U : 0U);
  per_slot += padded_lanes * lane(max_padded_cells) +
      lane(m_cell_values * static_cast<std::size_t>(max_cell_samples)) +
      lane(static_cast<std::size_t>(max_face_samples)) + max_item_values * sizeof(double);
  plan.batch_patches = static_cast<std::uint32_t>(m_slots.size());
  plan.batch_scratch_bytes = per_slot * m_slots.size() + maxLocalExchangeValues() * sizeof(double);
  // Pass 09 (M07-07): smallest batch (consecutive groups of m_slots.size()
  // local patches, the batch order of the stage driver).
  if (!m_slots.empty() && !m_local.empty()) {
    std::uint64_t smallest = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t first = 0; first < m_local.size(); first += m_slots.size()) {
      std::uint64_t cells = 0U;
      for (std::size_t p = first; p < std::min(m_local.size(), first + m_slots.size()); ++p) {
        cells += m_local[p].binding.geometry.cellCount();
      }
      smallest = std::min(smallest, cells);
    }
    plan.batch_active_cells = smallest;
  }
  if (!m_tiles.empty()) {
    plan.tile_cells = static_cast<std::uint32_t>(m_tile_cells);
    std::uint64_t smallest = std::numeric_limits<std::uint64_t>::max();
    for (const PatchRuntime& patch : m_local) {
      smallest = std::min<std::uint64_t>(smallest, patch.binding.geometry.cellCount());
    }
    plan.batch_active_cells = smallest;
  }
  plan.topology_bytes = topologyCapacityBytes();
  // Report the cap of the adaptive pool and the fixed retained metadata.
  // Transient high water comes from the exchange itself.
  plan.communication_bytes = m_transport->size() <= 1 ? 0U :
      std::min(m_communication_cap, limits.comm_max_bytes_per_rank);
  plan.communication_pool_bytes = communicationMetadataBytes();
  for (const PatchRuntime& patch : m_local) {
    const MhdPatchGeometry& g = patch.binding.geometry;
    plan.canonical_face_flux_bytes += 8U * g.faceCountTotal();
  }
  return plan;
}

void MhdLevelStepper::admitMemory(core::MemoryGovernor& governor, const MhdLevelAdvanceOptions& mode,
                                  const MhdResourceLimits& limits) {
  const auto cap = std::min(m_config.comm_budget_bytes, limits.comm_max_bytes_per_rank);
  MhdLevelMemoryPlan plan;
  MhdMemoryAdmission phase_replacement;
  core::MemoryReservation topology_replacement;
  core::MemoryReservation peer_lease_replacement;
  CommunicationWorkspace workspace;
  core::MemoryReservation transport_probe;
  bool replace_phase = false;
  collective("memory admission", [&]() {
    const auto require_scratch_limit = [&]() {
      if (plan.active_cells == 0U ||
          plan.bytesPerActiveCell() <= static_cast<double>(limits.scratch_bytes_per_active_cell)) return;
      MhdFailureContext failure = makeContext(
          "mhd_level_stepper", "phase and scratch bytes per active cell exceed MP02");
      failure.requested_bytes = plan.phasePlusScratchBytes();
      failure.safe_limit_bytes = limits.scratch_bytes_per_active_cell * plan.active_cells;
      throw MhdError(MhdErrorCode::kMemoryBudgetExceeded, std::move(failure));
    };

    injectFault("admission.peers");
    if (m_communication.peers == nullptr) {
      workspace = makeCommunicationWorkspace(&governor, cap);
    } else if (m_admission_governor != &governor) {
      // Attach new coverage before freeing the previous lease. The arrays
      // remain in place, and same-governor re-admission reuses their lease.
      peer_lease_replacement = governor.reserve(core::MemoryClass::kCommunication,
          communicationMetadataBytes(), "mhd_level.exchange_peers");
      peer_lease_replacement.commit();
    }

    const auto* topology_governor = m_admission_governor != nullptr
        ? m_admission_governor : m_config.topology_governor;
    const bool may_tile =
        m_config.tiled_execution && !m_local.empty() && ownedCapacityBytes() == 0U;
    for (;;) {
      plan = planMemory(mode, limits);
      if (may_tile &&
          plan.bytesPerActiveCell() > static_cast<double>(limits.scratch_bytes_per_active_cell) &&
          narrowTiling()) {
        continue;
      }
      require_scratch_limit();
      replace_phase = !m_admission.admitted() || m_admission_governor != &governor ||
          m_admission.phaseResidentBytes() < plan.level_resident_bytes ||
          m_admission.scratchBytes() < plan.batch_scratch_bytes;
      if (!replace_phase) break;
      try {
        MhdPatchMemoryEstimate aggregate{};
        aggregate.rollback_image_bytes = std::max(plan.level_resident_bytes,
                                                   m_admission.phaseResidentBytes());
        aggregate.primitive_cache_bytes = std::max(plan.batch_scratch_bytes, m_admission.scratchBytes());
        phase_replacement = MhdMemoryAdmission(governor, aggregate, 1U, false, "mhd_level_stepper");
        break;
      } catch (const MhdError& error) {
        if (error.code() != MhdErrorCode::kMemoryBudgetExceeded || ownedCapacityBytes() != 0U) {
          throw;
        }
        if (m_slots.size() <= 1U) {
          if (may_tile && narrowTiling()) continue;
          throw;
        }
      }
      m_slots.resize(std::max<std::size_t>(1U, m_slots.size() / 2U));
    }
    if (plan.topology_bytes != 0U &&
        (topology_governor != &governor || m_topology_reservation.bytes() < plan.topology_bytes)) {
      topology_replacement = governor.reserve(core::MemoryClass::kPhaseResident,
                                                plan.topology_bytes, "mhd_level_stepper.topology");
      topology_replacement.commit();
    }

    const bool distributed = m_transport->size() > 1;
    const auto transport_minimum = distributed ? m_transport->minimumStreamingBytes(0U, 0U) : 0U;
    if (addExchangeBytes(communicationMetadataBytes(), transport_minimum) > cap) {
      throw core::MemoryAdmissionError("MHD communication cap cannot fit transport metadata");
    }
    injectFault("admission.transport");
    if (transport_minimum != 0U) {
      // All ranks hold the minimum transport claim across the vote. Actual
      // exchanges reserve their own counts/layout and size the wire rounds.
      transport_probe = governor.reserve(core::MemoryClass::kCommunication, transport_minimum,
                                          "mhd_level.exchange_probe");
    }
  });
  if (workspace.peers != nullptr) m_communication = std::move(workspace);
  if (peer_lease_replacement.valid()) m_communication.lease = std::move(peer_lease_replacement);
  if (topology_replacement.valid()) m_topology_reservation = std::move(topology_replacement);
  if (replace_phase) {
    m_admission = std::move(phase_replacement);
    m_admission_committed = false;
  }
  m_admission_governor = &governor;
  m_communication_cap = cap;
  m_admitted_mode.produce_edge_integrals = mode.produce_edge_integrals;
  m_admitted_mode.produce_boundary_flux_integrals = mode.produce_boundary_flux_integrals;
  m_admitted_mode.produce_face_mass_integrals = mode.produce_face_mass_integrals;
  m_admitted_nonideal = mode.nonideal != nullptr;
  m_admitted_super = m_admitted_nonideal && mode.nonideal->diffusionEnabled();
}

// ---------------------------------------------------------------------------
// Interval driver
// ---------------------------------------------------------------------------

MhdLevelAdvanceResult MhdLevelStepper::advance(const MhdStageContext& interval,
                                               const MhdLevelAdvanceOptions& options) {
  if (!(interval.dt_code > 0.0) || !std::isfinite(interval.dt_code) ||
      !(interval.scale_factor > 0.0) || !(interval.scale_factor_end > 0.0) ||
      !std::isfinite(interval.hubble_rate_code) || !std::isfinite(interval.hubble_rate_end_code)) {
    throw MhdError(MhdErrorCode::kInvalidField,
                   makeContext("mhd_level_stepper", "invalid interval (dt, a or H)"));
  }
  if (!interval.comoving_coordinates &&
      (interval.scale_factor != 1.0 || interval.scale_factor_end != 1.0 ||
       interval.hubble_rate_code != 0.0 || interval.hubble_rate_end_code != 0.0)) {
    throw MhdError(MhdErrorCode::kInvalidField,
                   makeContext("mhd_level_stepper",
                               "isolated (non-comoving) runs require a = 1 and H = 0 exactly"));
  }
  // Collective: an admission/allocation refusal on any rank stops every rank
  // before the first exchange (no rank may enter a stage alone).
  collective("allocation", [&]() {
    requireModeAdmitted(options);
    ensureAllocated(options);
  });
  m_nonideal = options.nonideal;
  m_stage0_aliases_rollback = options.nonideal == nullptr;
  m_track_integral = options.produce_edge_integrals;
  m_track_flux_integrals = options.produce_boundary_flux_integrals;
  m_track_mass_integrals = options.produce_face_mass_integrals;
  MhdLevelAdvanceResult result{};
  result.dt_requested_code = interval.dt_code;
  const std::uint64_t bytes_sent_before = m_bytes_sent;
  const std::uint64_t bytes_received_before = m_bytes_received;
  const std::uint64_t phases_before = m_exchange_phases;
  const std::uint64_t rounds_before = m_exchange_round_count;
  m_comm_peak_bytes = 0U;  // per-call high water (MP12 telemetry)
  // (1) Read-only validation BEFORE anything is written; (2) the rollback
  // image is the exact caller state; (3) normalization happens inside the
  // transaction.
  (void)validateCanonicalConsistency();
  result.budget_begin = levelBudget(interval.scale_factor);
  snapshotRollback();
  const bool constant_timeline = interval.scale_factor == interval.scale_factor_end &&
      interval.hubble_rate_code == 0.0 && interval.hubble_rate_end_code == 0.0;
  const bool internal_retry = m_config.retry_mode == MhdRetryMode::kInternalTimeline &&
      (constant_timeline || static_cast<bool>(options.timeline));
  MhdStageContext attempt = interval;
  for (std::int32_t retry = 0; retry <= m_policy.max_step_retries; ++retry) {
    RollbackGuard guard([this]() noexcept { restoreRollback(); });
    MhdStageCounters attempt_ideal{};
    MhdTransportStageDiagnostics attempt_transport{};
    const std::uint64_t stages_before = result.ideal_stage_evaluations_attempted;
    std::exception_ptr failure;
    MhdErrorCode code = MhdErrorCode::kInvalidField;
    try {
      reconcileFaces(false, nullptr);
      for (PatchRuntime& patch : m_local) {
        if (m_track_integral) {
          patch.integral.zero();
        }
        if (m_track_flux_integrals) {
          zeroRecords(patch.gas_integral);
          if (m_nonideal != nullptr) {
            zeroRecords(patch.energy_integral);
          }
        }
        if (m_track_mass_integrals) {
          for (auto& stage : patch.mass_integral) {
            for (MhdDoubleArray& lane : stage) {
              lane.fill(0.0);
            }
          }
        }
      }
      m_interval_rkl_stages = 0;
      m_interval_hall_subcycles = 0;
      m_attempt_dual_energy = MhdDualEnergyLedger{};
      // Pass 19 (M07-09): every attempt restarts from the interval-start
      // closure (M^n); the forecast and the first D/H halves sample it.
      fillParticleClosureStart(options);
      // Pass 19 (M07-09/M07-10): private post-ideal composition stage. The
      // hook's own failures are collective; the agreement here additionally
      // covers a rank-local failure raised after its last internal vote.
      const auto post_ideal = [&]() {
        if (options.post_ideal_stage) {
          collective("post_ideal_stage", [&]() { options.post_ideal_stage(); });
        }
      };
      result.cosmic_ray_diffusion_stages = 0;
      result.cosmic_ray_diffusion_retries = 0;
      const auto cosmic_ray_half = [&](double begin, double end) {
        if (m_config.cosmic_ray_diffusion) {
          cosmicRayDiffusionHalf(subIntervalContext(attempt, begin, end), result);
        }
      };
      if (m_nonideal != nullptr) {
        forecastNonIdeal(attempt, attempt_transport, result, true);
        const MhdStageContext first_half = subIntervalContext(attempt, 0.0, 0.5);
        const MhdStageContext second_half = subIntervalContext(attempt, 0.5, 1.0);
        diffusionHalf(first_half, attempt_transport, result);
        hallHalf(first_half, attempt_transport, result);
        cosmic_ray_half(0.0, 0.5);
        idealSsprk2(attempt, attempt_ideal, result);
        post_ideal();  // second H/D halves sample the post-ideal closure
        cosmic_ray_half(0.5, 1.0);
        hallHalf(second_half, attempt_transport, result);
        diffusionHalf(second_half, attempt_transport, result);
      } else {
        cosmic_ray_half(0.0, 0.5);
        idealSsprk2(attempt, attempt_ideal, result);
        post_ideal();
        cosmic_ray_half(0.5, 1.0);
      }
      validateAccepted(attempt.scale_factor_end, result);
      result.budget_end = levelBudget(attempt.scale_factor_end);
      // Pass 20A (R20-03): the owner's last fallible, collective verdict on
      // the candidate end state. A throw on any rank rejects the attempt with
      // the exact rollback on every rank; after it returns nothing fails.
      if (options.pre_accept_stage) {
        collective("pre_accept_stage", [&]() { options.pre_accept_stage(); });
      }
      // Reduced before the commit: a transport failure still rolls back.
      MhdDualEnergyLedger ledger = m_attempt_dual_energy;
      if (m_config.dual_energy && m_transport->size() > 1) {
        std::array<double, 5> sums{
            ledger.signed_kinetic_dominated, ledger.absolute_kinetic_dominated,
            ledger.signed_magnetic_dominated, ledger.absolute_magnetic_dominated,
            static_cast<double>(ledger.entropy_cells)};
        m_transport->allreduceSumDoubles(sums);
        ledger = {sums[0], sums[1], sums[2], sums[3], static_cast<std::uint64_t>(sums[4])};
      }
      guard.commit();
      result.dual_energy = ledger;
      result.accepted = true;
      result.dt_accepted_code = attempt.dt_code;
      result.retry_count = retry;
      result.ideal = attempt_ideal;
      result.transport = attempt_transport;
      result.ideal_attempted += attempt_ideal;
      result.transport_attempted += attempt_transport;
      result.ideal_stage_evaluations_accepted =
          result.ideal_stage_evaluations_attempted - stages_before;
      const double faces =
          static_cast<double>(std::max<std::uint64_t>(1U, result.ideal.faces_solved));
      result.fallback_fraction =
          static_cast<double>(result.ideal.hlle_fallback_faces + result.ideal.first_order_faces) /
          faces;
      result.fallback_fraction_gate_exceeded =
          result.fallback_fraction > m_policy.fallback_fraction_limit;
      result.scratch_capacity_bytes = ownedCapacityBytes();
      result.communication_peak_bytes = m_comm_peak_bytes;
      result.mpi_bytes_sent = m_bytes_sent - bytes_sent_before;
      result.mpi_bytes_received = m_bytes_received - bytes_received_before;
      result.exchange_phases = m_exchange_phases - phases_before;
      result.exchange_rounds = m_exchange_round_count - rounds_before;
      return result;
    } catch (const core::TerminalCommunicatorFault&) {
      throw;  // local rollback by the guard only: no vote, no retry
    } catch (const MhdError& error) {
      failure = std::current_exception();
      code = error.code();
    } catch (const std::bad_alloc&) {
      failure = std::current_exception();
      code = MhdErrorCode::kMemoryBudgetExceeded;
    } catch (...) {
      failure = std::current_exception();
      code = MhdErrorCode::kInvalidField;
    }
    // A failure diagnostic can itself run out of memory. Decide whether to
    // retry collectively before doing any diagnostic string work.
    if (m_transport->size() > 1) {
      code = decodeFailure(m_transport->allreduceMaxUint64(encodeFailure(code)));
    }
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      try {
        result.last_rejection = error.what();
      } catch (...) {
        result.last_rejection.clear();
      }
    } catch (...) {
      result.last_rejection.clear();
    }
    // Atomic rejection: every local patch returns to the interval-start image
    // (the guard runs on every exit path below). Attempted counters only.
    result.ideal_attempted += attempt_ideal;
    result.transport_attempted += attempt_transport;
    ++result.rejected_attempts;
    if (!retryable(code) || retry == m_policy.max_step_retries) {
      guard.commit();
      restoreRollback();
      // Every rank reports the voted code: a rank-local failure of another
      // type or code (e.g. a diagnostic allocation) must not select a
      // different outer path on one rank.
      try {
        std::rethrow_exception(failure);
      } catch (const MhdError& error) {
        if (error.code() == code) throw;
      } catch (...) {
      }
      MhdFailureContext context =
          makeContext("mhd_level_stepper", "interval attempt rejected: " + result.last_rejection);
      context.rank = m_transport->rank();
      throw MhdError(code, std::move(context));
    }
    const double shorter = 0.5 * attempt.dt_code;
    if (!internal_retry) {
      // The scheduler owns the timeline: return the rejection; nothing of
      // this interval is committed.
      guard.commit();
      restoreRollback();
      result.accepted = false;
      result.retry_count = retry + 1;
      result.dt_suggested_code = shorter;
      result.scratch_capacity_bytes = ownedCapacityBytes();
      result.communication_peak_bytes = m_comm_peak_bytes;
      result.mpi_bytes_sent = m_bytes_sent - bytes_sent_before;
      result.mpi_bytes_received = m_bytes_received - bytes_received_before;
      result.exchange_phases = m_exchange_phases - phases_before;
      result.exchange_rounds = m_exchange_round_count - rounds_before;
      return result;
    }
    attempt.dt_code = shorter;
    if (options.timeline) {
      const std::pair<double, double> end = options.timeline(attempt.time_code + shorter);
      attempt.scale_factor_end = end.first;
      attempt.hubble_rate_end_code = end.second;
    }
    result.retry_count = retry + 1;
  }
  return result;
}

double MhdLevelStepper::estimateStableTimeStep(const MhdStageContext& interval,
                                               const MhdLevelAdvanceOptions& options) {
  double dt = std::numeric_limits<double>::infinity();
  collective("estimate.ideal", [&]() {
    for (const PatchRuntime& patch : m_local) {
      const MhdFaceFluxView view{&patch.binding.geometry,
                                 patch.binding.faces.phi_x,
                                 patch.binding.faces.phi_y,
                                 patch.binding.faces.phi_z,
                                 patch.binding.patch_id,
                                 patch.binding.geometry_generation,
                                 patch.binding.level};
      dt = std::min(dt, m_operator.estimateIdealTimeStep(patch.binding.geometry,
                                                         *patch.binding.gas, view,
                                                         interval.scale_factor, m_policy.cfl_ideal));
    }
  });
  if (options.nonideal != nullptr) {
    collective("estimate.allocation", [&]() {
      requireModeAdmitted(options);
      ensureAllocated(options);
    });
    fillParticleClosureStart(options);  // pass 19: M^n closure for the forecast
    m_nonideal = options.nonideal;
    MhdTransportStageDiagnostics scratch_diagnostics{};
    MhdLevelAdvanceResult scratch{};
    forecastNonIdeal(interval, scratch_diagnostics, scratch, false);
    const MhdStiffnessLimits& limits = m_nonideal->limits();
    if (m_nonideal->hallEnabled() && std::isfinite(m_forecast_dt_hall)) {
      // 2 * ceil(dt/2 / dt_H) <= cap  <=>  dt <= cap * dt_H (cap even part).
      dt = std::min(dt, static_cast<double>(limits.hall_subcycle_cost_cap / 2) * 2.0 *
                            m_forecast_dt_hall);
    }
    if (m_nonideal->diffusionEnabled() && std::isfinite(m_forecast_dt_diffusion)) {
      // Largest per-half ratio whose RKL2 plan fits half of the stage cap.
      const std::int32_t stages_per_half = std::max(2, limits.rkl_stage_cost_cap / 2);
      const std::int32_t cycles = std::max(1, stages_per_half / limits.rkl_max_stages);
      const std::int32_t per_cycle = std::min(limits.rkl_max_stages, stages_per_half);
      const double ratio = static_cast<double>(cycles) * rkl2StabilityFactor(per_cycle);
      dt = std::min(dt, 2.0 * ratio * m_forecast_dt_diffusion);
    }
  }
  return m_transport->size() > 1 ? m_transport->allreduceMinDouble(dt) : dt;
}

MhdConservationBudget MhdLevelStepper::levelBudget(double scale_factor) {
  MhdConservationBudget total{};
  collective("budget", [&]() {
    for (const PatchRuntime& patch : m_local) {
      const MhdFaceFluxView view{&patch.binding.geometry,
                                 patch.binding.faces.phi_x,
                                 patch.binding.faces.phi_y,
                                 patch.binding.faces.phi_z,
                                 patch.binding.patch_id,
                                 patch.binding.geometry_generation,
                                 patch.binding.level};
      const MhdConservationBudget budget =
          m_operator.patchBudget(patch.binding.geometry, *patch.binding.gas, view, scale_factor);
      total.mass += budget.mass;
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        total.momentum[axis] += budget.momentum[axis];
      }
      total.energy_thermal += budget.energy_thermal;
      total.energy_kinetic += budget.energy_kinetic;
      total.energy_magnetic += budget.energy_magnetic;
      total.energy_total += budget.energy_total;
      total.divergence_max_normalized =
          std::max(total.divergence_max_normalized, budget.divergence_max_normalized);
    }
  });
  if (m_transport->size() > 1) {
    std::array<double, 8> sums{total.mass,           total.momentum[0],     total.momentum[1],
                               total.momentum[2],    total.energy_thermal, total.energy_kinetic,
                               total.energy_magnetic, total.energy_total};
    m_transport->allreduceSumDoubles(sums);
    total.mass = sums[0];
    total.momentum = {sums[1], sums[2], sums[3]};
    total.energy_thermal = sums[4];
    total.energy_kinetic = sums[5];
    total.energy_magnetic = sums[6];
    total.energy_total = sums[7];
    total.divergence_max_normalized =
        m_transport->allreduceMaxDouble(total.divergence_max_normalized);
  }
  return total;
}

// ---------------------------------------------------------------------------
// MHD-21A: tiled kernel execution
//
// A tile is a box of one patch's cells. The unchanged kernels run on a
// tile-sized geometry in a tile-sized slot, with ghost data taken from the
// immutable stage state (the patch's own gas and faces, or the same halo items
// a whole patch uses). Fluxes on a face shared by two tiles come from bitwise
// identical inputs; each tile applies them to its own cells only, and every
// level-resident face, edge and record is written by exactly one tile, so the
// result does not depend on tile or worker order.
// ---------------------------------------------------------------------------

void MhdLevelStepper::setTiling(std::size_t tile_cells, std::size_t slot_count) {
  m_tiles.clear();
  m_tile_cells = tile_cells;
  if (tile_cells != 0U) {
    for (std::size_t index = 0; index < m_local.size(); ++index) {
      const MhdPatchGeometry& g = m_local[index].binding.geometry;
      const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
      std::array<std::size_t, 3> count{};
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        count[axis] = internal::tileCountAlong(n[axis], tile_cells);
      }
      for (std::size_t k = 0; k < count[2]; ++k) {
        for (std::size_t j = 0; j < count[1]; ++j) {
          for (std::size_t i = 0; i < count[0]; ++i) {
            const std::array<std::size_t, 3> at{i, j, k};
            Tile tile{};
            tile.patch = index;
            for (std::size_t axis = 0; axis < 3U; ++axis) {
              const auto range = internal::tileRange(n[axis], count[axis], at[axis]);
              tile.first[axis] = range[0];
              tile.cells[axis] = range[1];
            }
            m_tiles.push_back(tile);
          }
        }
      }
    }
  }
  const std::size_t units = tile_cells == 0U ? m_local.size() : m_tiles.size();
  const std::size_t slots =
      std::min<std::size_t>(slot_count, std::max<std::size_t>(units, 1U));
  m_slots.clear();
  m_slots.resize(m_local.empty() ? 0U : slots);
}

// Next admission candidate: tiles of 16 then 8 cells per axis (or only the
// forced size), halving the slot count within one size.
bool MhdLevelStepper::narrowTiling() {
  if (m_tile_cells != 0U && m_slots.size() > 1U) {
    setTiling(m_tile_cells, m_slots.size() / 2U);
    return true;
  }
  if (m_config.tile_cells != 0U) {
    return false;
  }
  const std::size_t previous = m_tile_cells;
  const std::size_t previous_slots = m_slots.size();
  // The smallest tile is tried only after the wider ones are refused: open and
  // wall boundaries (and several leaves) retain more per cell, so 16^3 leaves
  // need it to stay within the scratch limit.
  for (const std::size_t candidate :
       {std::size_t{16U}, std::size_t{8U}, internal::k_min_tile_cells}) {
    if (previous != 0U && candidate >= previous) {
      continue;
    }
    setTiling(candidate, m_config.batch_patches);
    if (m_tiles.size() > m_local.size()) {
      return true;
    }
  }
  setTiling(previous, previous_slots);
  return false;
}

MhdPatchGeometry MhdLevelStepper::tileGeometry(const Tile& tile) const noexcept {
  MhdPatchGeometry geometry = m_local[tile.patch].binding.geometry;
  geometry.nx = tile.cells[0];
  geometry.ny = tile.cells[1];
  geometry.nz = tile.cells[2];
  return geometry;
}

MhdPatchGeometry MhdLevelStepper::slotGeometry(const PatchRuntime& patch) const noexcept {
  MhdPatchGeometry geometry = patch.binding.geometry;
  if (m_tile_cells != 0U) {
    const auto largest = [this](std::size_t cells) {
      const std::size_t count = internal::tileCountAlong(cells, m_tile_cells);
      return (cells + count - 1U) / count;
    };
    geometry.nx = largest(geometry.nx);
    geometry.ny = largest(geometry.ny);
    geometry.nz = largest(geometry.nz);
  }
  return geometry;
}

// Boundary kinds of a tile's sides: the patch kinds where the tile spans the
// axis; otherwise only physical walls and open sides it touches remain.
MhdPatchBoundary MhdLevelStepper::tileBoundary(const Tile& tile) const noexcept {
  const PatchRuntime& patch = m_local[tile.patch];
  const MhdPatchGeometry& g = patch.binding.geometry;
  MhdPatchBoundary boundary = patch.boundary;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::size_t extent = extentAlong(g, axis);
    if (tile.cells[axis] == extent) {
      continue;
    }
    const auto side = [](MhdBoundaryKind kind, bool touches) {
      return touches && (kind == MhdBoundaryKind::kOpen ||
                         kind == MhdBoundaryKind::kReflectingConductingWall)
          ? kind
          : MhdBoundaryKind::kNeighborPatch;
    };
    boundary.lower[axis] = side(patch.boundary.lower[axis], tile.first[axis] == 0U);
    boundary.upper[axis] =
        side(patch.boundary.upper[axis], tile.first[axis] + tile.cells[axis] == extent);
  }
  return boundary;
}

// The tile equivalent of prepareSlot(): every value equals the one the
// whole-patch cube holds at the same patch coordinate.
void MhdLevelStepper::prepareTile(const Tile& tile, BatchSlot& slot, double scale_factor) {
  PatchRuntime& patch = m_local[tile.patch];
  const MhdPatchGeometry& g = patch.binding.geometry;
  if (!(scale_factor > 0.0) || !std::isfinite(scale_factor)) {
    throw MhdError(MhdErrorCode::kInvalidField,
                   makeContext("mhd_primitive_recovery", "non-positive scale factor"));
  }
  slot.workspace.resize(tileGeometry(tile), m_policy.reconstruction);
  MhdPrimitivePatch& primitives = slot.workspace.primitives;
  MhdStaggeredFieldPatch& staggered = slot.workspace.staggered;
  const auto ghost = static_cast<std::ptrdiff_t>(m_policy.ghostCells());
  const auto staggered_ghost = static_cast<std::ptrdiff_t>(k_mhd_staggered_tangential_ghost);
  const std::array<std::ptrdiff_t, 3> t{static_cast<std::ptrdiff_t>(tile.cells[0]),
                                        static_cast<std::ptrdiff_t>(tile.cells[1]),
                                        static_cast<std::ptrdiff_t>(tile.cells[2])};
  const std::array<std::ptrdiff_t, 3> first{static_cast<std::ptrdiff_t>(tile.first[0]),
                                            static_cast<std::ptrdiff_t>(tile.first[1]),
                                            static_cast<std::ptrdiff_t>(tile.first[2])};
  const std::array<std::ptrdiff_t, 3> n{static_cast<std::ptrdiff_t>(g.nx),
                                        static_cast<std::ptrdiff_t>(g.ny),
                                        static_cast<std::ptrdiff_t>(g.nz)};
  std::array<internal::TileAxisMap, 3> map{};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    map[axis] = internal::makeTileAxisMap(tile.first[axis], tile.cells[axis],
                                          extentAlong(g, axis), m_policy.ghostCells(),
                                          patch.boundary.lower[axis], patch.boundary.upper[axis]);
  }
  const bool closure = m_config.particle_closure_lane;
  const bool cosmic_rays = m_config.cosmic_ray_lane;
  // A wall image negates the normal velocity and the tangential field.
  const auto mirror = [](MhdPrimitiveState state, const std::array<bool, 3>& odd) {
    if (odd[0]) {
      state.vel_x_peculiar = -state.vel_x_peculiar;
      state.by_comoving = -state.by_comoving;
      state.bz_comoving = -state.bz_comoving;
    }
    if (odd[1]) {
      state.vel_y_peculiar = -state.vel_y_peculiar;
      state.bz_comoving = -state.bz_comoving;
      state.bx_comoving = -state.bx_comoving;
    }
    if (odd[2]) {
      state.vel_z_peculiar = -state.vel_z_peculiar;
      state.bx_comoving = -state.bx_comoving;
      state.by_comoving = -state.by_comoving;
    }
    return state;
  };

  // Cells held by this patch (tile cells and ghosts).
  const std::span<const double> phi_x = patch.binding.faces.phi_x;
  const std::span<const double> phi_y = patch.binding.faces.phi_y;
  const std::span<const double> phi_z = patch.binding.faces.phi_z;
  std::size_t bad = 0U;
  for (std::ptrdiff_t k = -ghost; k < t[2] + ghost; ++k) {
    const std::ptrdiff_t pk = map[2].at(k);
    if (pk < 0 || pk >= n[2]) continue;
    for (std::ptrdiff_t j = -ghost; j < t[1] + ghost; ++j) {
      const std::ptrdiff_t pj = map[1].at(j);
      if (pj < 0 || pj >= n[1]) continue;
      for (std::ptrdiff_t i = -ghost; i < t[0] + ghost; ++i) {
        const std::ptrdiff_t pi = map[0].at(i);
        if (pi < 0 || pi >= n[0]) continue;
        const auto ui = static_cast<std::size_t>(pi);
        const auto uj = static_cast<std::size_t>(pj);
        const auto uk = static_cast<std::size_t>(pk);
        const std::size_t cell = g.cellIndex(ui, uj, uk);
        MhdPrimitiveState state{};
        if (!m_operator.recoverCellPrimitive(
                patch.binding.gas->loadGas(cell),
                MhdStepOperator::cellFieldFromFaces(g, phi_x, phi_y, phi_z, ui, uj, uk),
                scale_factor, state)) {
          ++bad;
          continue;
        }
        const MhdIndex3 local{i, j, k};
        primitives.store(local, mirror(state, {map[0].odd(i), map[1].odd(j), map[2].odd(k)}));
        if (cosmic_rays) {
          const double energy = patch.binding.gas->cosmicRayEnergy()[cell];
          if (!std::isfinite(energy) || (!(energy >= 0.0) && !slot.workspace.signed_cosmic_rays)) {
            ++bad;
            continue;
          }
          primitives.cosmic_ray_energy[primitives.index(local)] = energy;
        }
        if (closure) {
          primitives.inverse_mu_amu[primitives.index(local)] =
              patch.closure_particle[cell] / patch.closure_mass[cell];
        }
      }
    }
  }
  if (bad != 0U) {
    MhdFailureContext failure = makeContext(
        "mhd_level_stepper",
        std::to_string(bad) + " inadmissible cell(s) at stage preparation (no floor applied)");
    failure.patch_id = patch.binding.patch_id;
    failure.geometry_generation = patch.binding.geometry_generation;
    failure.scale_factor = scale_factor;
    throw MhdError(MhdErrorCode::kNonPositiveState, std::move(failure));
  }

  // Staggered faces held by this patch.
  const double inverse_sqrt_a = 1.0 / std::sqrt(scale_factor);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::span<const double> lane = std::as_const(*this).faceLane(patch, axis);
    const double inverse_area = 1.0 / faceArea(g, axis);
    const std::size_t a = (axis + 1U) % 3U;
    const std::size_t b = (axis + 2U) % 3U;
    for (std::ptrdiff_t cb = -staggered_ghost; cb < t[b] + staggered_ghost; ++cb) {
      const std::ptrdiff_t pb = map[b].at(cb);
      if (pb < 0 || pb >= n[b]) continue;
      for (std::ptrdiff_t ca = -staggered_ghost; ca < t[a] + staggered_ghost; ++ca) {
        const std::ptrdiff_t pa = map[a].at(ca);
        if (pa < 0 || pa >= n[a]) continue;
        const double sign = map[a].odd(ca) != map[b].odd(cb) ? -1.0 : 1.0;
        for (std::ptrdiff_t f = 0; f <= t[axis]; ++f) {
          std::array<std::ptrdiff_t, 3> p{};
          p[axis] = first[axis] + f;
          p[a] = pa;
          p[b] = pb;
          const double value = lane[faceIndex(g, axis, p[0], p[1], p[2])];
          if (!std::isfinite(value)) {
            throw MhdError(MhdErrorCode::kInvalidField,
                           makeContext("mhd_primitive_recovery", "non-finite face flux"));
          }
          MhdIndex3 local{};
          local[axis] = f;
          local[a] = ca;
          local[b] = cb;
          staggered.at(static_cast<MhdAxis>(axis), local) =
              sign * (value * inverse_area * inverse_sqrt_a);
        }
      }
    }
    // Same guard as the whole-patch ghost fill: the two boundary planes of a
    // self-periodic patch are one logical face set.
    if (patch.boundary.lower[axis] == MhdBoundaryKind::kPeriodic && tile.first[axis] == 0U) {
      for (std::size_t cb = 0; cb < tile.cells[b]; ++cb) {
        for (std::size_t ca = 0; ca < tile.cells[a]; ++ca) {
          std::array<std::int64_t, 3> p{};
          p[a] = static_cast<std::int64_t>(tile.first[a] + ca);
          p[b] = static_cast<std::int64_t>(tile.first[b] + cb);
          const double lower = lane[faceIndex(g, axis, p[0], p[1], p[2])];
          p[axis] = n[axis];
          if (lower != lane[faceIndex(g, axis, p[0], p[1], p[2])]) {
            throw MhdError(MhdErrorCode::kInvalidField,
                           makeContext("mhd_induction",
                                       "periodic patch carries different face fluxes on its two "
                                       "boundary planes of the same logical face set"));
          }
        }
      }
    }
  }

  // Neighbour-side values: the patch halo items, clipped to this tile.
  const HaloPlan& plan = patch.halo;
  const auto cellLocals = [&](std::size_t axis, std::int64_t lo, std::int64_t hi) {
    return internal::tileLocalsIn(map[axis], -ghost, t[axis] + ghost, lo, hi);
  };
  // Face lattice of normal `normal`: faces 0..t along it, staggered ghosts across.
  const auto faceLocals = [&](std::size_t axis, std::size_t normal, std::int64_t lo,
                              std::int64_t hi) {
    if (axis != normal) {
      return internal::tileLocalsIn(map[axis], -staggered_ghost, t[axis] + staggered_ghost, lo, hi);
    }
    internal::TileLocalList list{};
    for (std::ptrdiff_t f = 0; f <= t[axis]; ++f) {
      const std::ptrdiff_t p = first[axis] + f;
      if (p >= lo && p < hi) {
        list.local[list.count] = f;
        list.patch[list.count] = p;
        ++list.count;
      }
    }
    return list;
  };
  for (const Item& item : plan.items) {
    const bool cell_item =
        item.kind == ItemKind::kGhostCellDirect || item.kind == ItemKind::kGhostCellRestricted;
    const bool face_item =
        item.kind == ItemKind::kGhostFaceDirect || item.kind == ItemKind::kGhostFaceRestricted;
    std::array<internal::TileLocalList, 3> list{};
    if (cell_item || face_item) {
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        list[axis] = cell_item
            ? cellLocals(axis, item.dst_box.lo[axis], item.dst_box.hi[axis])
            : faceLocals(axis, item.axis, item.dst_box.lo[axis], item.dst_box.hi[axis]);
      }
      if (list[0].count == 0U || list[1].count == 0U || list[2].count == 0U) {
        continue;
      }
    }
    const double* values = nullptr;
    if (m_topo[item.src].local != k_npos) {
      slot.values.resize(itemValueCount(item));
      computeItemValues(item, scale_factor, std::as_writable_bytes(std::span(slot.values)));
      values = slot.values.data();
    } else {
      values = patch.halo_import.data() + item.import_offset;
    }
    if (item.kind == ItemKind::kSampleCellDirect || item.kind == ItemKind::kSampleCellRestricted) {
      std::copy(values, values + m_cell_values,
                slot.cell_samples.data() + m_cell_values * item.slot);
      continue;
    }
    if (item.kind == ItemKind::kSampleFaceDirect) {
      slot.face_samples[item.slot] = values[0];
      continue;
    }
    if (!cell_item && !face_item) {
      throw MhdError(MhdErrorCode::kStaleGeometry,
                     makeContext("mhd_level_halo", "non-halo item in a halo plan"));
    }
    const std::int64_t width_x = item.dst_box.hi[0] - item.dst_box.lo[0];
    const std::int64_t width_y = item.dst_box.hi[1] - item.dst_box.lo[1];
    const std::size_t per_value = cell_item ? m_cell_values : 1U;
    for (std::size_t lk = 0; lk < list[2].count; ++lk) {
      for (std::size_t lj = 0; lj < list[1].count; ++lj) {
        for (std::size_t li = 0; li < list[0].count; ++li) {
          const std::int64_t offset = (list[0].patch[li] - item.dst_box.lo[0]) +
              width_x * ((list[1].patch[lj] - item.dst_box.lo[1]) +
                         width_y * (list[2].patch[lk] - item.dst_box.lo[2]));
          const double* value = values + per_value * static_cast<std::size_t>(offset);
          const MhdIndex3 local{list[0].local[li], list[1].local[lj], list[2].local[lk]};
          if (cell_item) {
            primitives.store(local, mirror(unpackPrimitive(value),
                                           {map[0].odd(local[0]), map[1].odd(local[1]),
                                            map[2].odd(local[2])}));
            if (closure) {
              primitives.inverse_mu_amu[primitives.index(local)] = value[9];
            }
            if (cosmic_rays) {
              primitives.cosmic_ray_energy[primitives.index(local)] = value[crValueOffset()];
            }
          } else {
            const std::size_t a = (item.axis + 1U) % 3U;
            const std::size_t b = (item.axis + 2U) % 3U;
            const double sign = map[a].odd(local[a]) != map[b].odd(local[b]) ? -1.0 : 1.0;
            staggered.at(static_cast<MhdAxis>(item.axis), local) = sign * value[0];
          }
        }
      }
    }
  }
  // Coarse -> fine ghosts. The first tile of a patch also evaluates the
  // recipes it does not need, so slope fallbacks are counted as for a patch.
  const bool counts_fallbacks =
      tile.first[0] == 0U && tile.first[1] == 0U && tile.first[2] == 0U;
  std::uint64_t ignored_fallbacks = 0U;
  for (const ProlongCell& recipe : plan.prolong_cells) {
    std::array<internal::TileLocalList, 3> list{};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      const auto q = static_cast<std::int64_t>(recipe.dst[axis]);
      list[axis] = cellLocals(axis, q, q + 1);
    }
    const bool needed = list[0].count != 0U && list[1].count != 0U && list[2].count != 0U;
    if (!needed && !counts_fallbacks) continue;
    const MhdPrimitiveState state = prolongedPrimitive(
        recipe, slot, counts_fallbacks ? slot.slope_fallbacks : ignored_fallbacks);
    for (std::size_t lk = 0; lk < list[2].count; ++lk) {
      for (std::size_t lj = 0; lj < list[1].count; ++lj) {
        for (std::size_t li = 0; li < list[0].count; ++li) {
          const MhdIndex3 local{list[0].local[li], list[1].local[lj], list[2].local[lk]};
          primitives.store(local, mirror(state, {map[0].odd(local[0]), map[1].odd(local[1]),
                                                 map[2].odd(local[2])}));
          if (cosmic_rays) {
            primitives.cosmic_ray_energy[primitives.index(local)] = prolongedCosmicRay(recipe, slot);
          }
          if (closure) {
            primitives.inverse_mu_amu[primitives.index(local)] =
                slot.cell_samples[m_cell_values * static_cast<std::size_t>(recipe.center) + 9U];
          }
        }
      }
    }
  }
  for (const ProlongFace& recipe : plan.prolong_faces) {
    std::array<internal::TileLocalList, 3> list{};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      const auto q = static_cast<std::int64_t>(recipe.dst[axis]);
      list[axis] = faceLocals(axis, recipe.axis, q, q + 1);
    }
    const double first_sample = slot.face_samples[static_cast<std::size_t>(recipe.first)];
    const double value = recipe.second < 0
        ? first_sample
        : 0.5 * (first_sample + slot.face_samples[static_cast<std::size_t>(recipe.second)]);
    const std::size_t a = (static_cast<std::size_t>(recipe.axis) + 1U) % 3U;
    const std::size_t b = (static_cast<std::size_t>(recipe.axis) + 2U) % 3U;
    for (std::size_t lk = 0; lk < list[2].count; ++lk) {
      for (std::size_t lj = 0; lj < list[1].count; ++lj) {
        for (std::size_t li = 0; li < list[0].count; ++li) {
          const MhdIndex3 local{list[0].local[li], list[1].local[lj], list[2].local[lk]};
          const double sign = map[a].odd(local[a]) != map[b].odd(local[b]) ? -1.0 : 1.0;
          staggered.at(static_cast<MhdAxis>(recipe.axis), local) = sign * value;
        }
      }
    }
  }
}

void MhdLevelStepper::evaluateIdealTile(const Tile& tile, BatchSlot& slot, std::size_t stage,
                                        double weight, double scale_factor, double hubble,
                                        bool expansion) {
  prepareTile(tile, slot, scale_factor);
  PatchRuntime& patch = m_local[tile.patch];
  const MhdPatchGeometry& g = patch.binding.geometry;
  const MhdPatchGeometry tg = tileGeometry(tile);
  slot.tile_increment.resize(tg.cellCount());
  for (std::size_t lane = 0; lane < m_gas_lanes; ++lane) {
    std::span<double> values = slot.tile_increment.lane(lane);
    std::fill(values.begin(), values.end(), 0.0);
  }
  slot.tile_emf.resize(tg);
  slot.tile_records.resize(tg, m_record_width);
  const double mass_factor = weight / scale_factor;
  MhdFaceMassIntegralTarget mass_target{};
  if (m_track_mass_integrals) {
    const std::array<std::size_t, 3> counts{tg.faceCountX(), tg.faceCountY(), tg.faceCountZ()};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      slot.tile_mass[axis].resize(counts[axis], 0.0);
      slot.tile_mass[axis].fill(0.0);
      mass_target.faces[axis] = slot.tile_mass[axis].span();
    }
    mass_target.factor = mass_factor;
  }
  {
    const BorrowedEdgeOutputs borrowed(slot.workspace, slot.tile_emf, &slot.tile_records);
    m_operator.evaluateIdealStage(tg, tileBoundary(tile), scale_factor, hubble, expansion, weight,
                                  slot.workspace, slot.tile_increment, slot.counters,
                                  m_track_mass_integrals ? &mass_target : nullptr);
  }
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::size_t a = (axis + 1U) % 3U;
    const std::size_t b = (axis + 2U) % 3U;
    // Faces shared with the lower neighbour tile are solved there as well.
    // Counted once in the denominator; a fallback on one is counted by both
    // tiles, so the fallback fraction can only be over-reported.
    if (tile.first[axis] != 0U) {
      slot.counters.faces_solved -= tile.cells[a] * tile.cells[b];
    }
    for (std::size_t side = 0; side < 2U; ++side) {
      const bool on_patch = side == 0U
          ? tile.first[axis] == 0U
          : tile.first[axis] + tile.cells[axis] == extentAlong(g, axis);
      for (std::size_t cb = 0; cb < tile.cells[b]; ++cb) {
        for (std::size_t ca = 0; ca < tile.cells[a]; ++ca) {
          double* record = slot.tile_records.at(axis, side, ca, cb);
          if (on_patch) {
            double* target =
                patch.records.at(axis, side, tile.first[a] + ca, tile.first[b] + cb);
            std::copy(record, record + m_record_width, target);
            std::fill(record, record + m_record_width, 0.0);
          } else if (side == 1U && m_track_mass_integrals) {
            std::array<std::size_t, 3> p{};
            p[axis] = tile.first[axis] + tile.cells[axis];
            p[a] = tile.first[a] + ca;
            p[b] = tile.first[b] + cb;
            patch.mass_integral[stage][axis][faceIndex(
                g, axis, static_cast<std::int64_t>(p[0]), static_cast<std::int64_t>(p[1]),
                static_cast<std::int64_t>(p[2]))] = mass_factor * record[0];
          }
        }
      }
    }
    if (m_track_mass_integrals) {
      for (std::size_t cb = 0; cb < tile.cells[b]; ++cb) {
        for (std::size_t ca = 0; ca < tile.cells[a]; ++ca) {
          for (std::size_t f = 1; f < tile.cells[axis]; ++f) {
            std::array<std::size_t, 3> local{};
            local[axis] = f;
            local[a] = ca;
            local[b] = cb;
            patch.mass_integral[stage][axis][faceIndex(
                g, axis, static_cast<std::int64_t>(tile.first[0] + local[0]),
                static_cast<std::int64_t>(tile.first[1] + local[1]),
                static_cast<std::int64_t>(tile.first[2] + local[2]))] =
                slot.tile_mass[axis][faceIndex(tg, axis, static_cast<std::int64_t>(local[0]),
                                               static_cast<std::int64_t>(local[1]),
                                               static_cast<std::int64_t>(local[2]))];
          }
        }
      }
    }
  }
  // Records of sides inside the patch act on this tile's cells; patch sides
  // were zeroed above and are applied after owner reconciliation.
  const MhdStageVelocity stage_velocity{patch.binding.gas, &g, {tile.first[0], tile.first[1], tile.first[2]}};
  MhdStepOperator::applyBoundaryFaceFluxes(tg, slot.tile_records, scale_factor, weight, slot.tile_increment,
                                           &stage_velocity);
  for (std::size_t lane = 0; lane < m_gas_lanes; ++lane) {
    const std::span<const double> from = slot.tile_increment.lane(lane);
    std::span<double> to = patch.increment.lane(lane);
    for (std::size_t k = 0; k < tg.nz; ++k) {
      for (std::size_t j = 0; j < tg.ny; ++j) {
        std::copy_n(from.begin() + static_cast<std::ptrdiff_t>(tg.cellIndex(0U, j, k)), tg.nx,
                    to.begin() + static_cast<std::ptrdiff_t>(g.cellIndex(
                                     tile.first[0], tile.first[1] + j, tile.first[2] + k)));
      }
    }
  }
  copyOwnedEdges(patch.emf, slot.tile_emf, g, tg, tile.first);
}

void MhdLevelStepper::evaluateNonIdealEmfTile(const Tile& tile, BatchSlot& slot,
                                              MhdNonIdealOperatorKind kind, double scale_factor) {
  prepareTile(tile, slot, scale_factor);
  PatchRuntime& patch = m_local[tile.patch];
  const MhdPatchGeometry tg = tileGeometry(tile);
  const NonIdealCoefficientLease lease(slot.workspace, slot.nonideal);
  slot.nonideal.resize(tg, false);
  m_nonideal->evaluateCoefficients(tg, slot.workspace.primitives, scale_factor, slot.nonideal,
                                   slot.transport);
  slot.stable_dt = std::min(slot.stable_dt,
                            kind == MhdNonIdealOperatorKind::kDiffusion
                                ? m_nonideal->diffusionStableTimeStep(tg, slot.nonideal)
                                : m_nonideal->hallStableTimeStep(tg, slot.nonideal));
  slot.tile_emf.resize(tg);
  {
    const BorrowedEdgeOutputs borrowed(slot.workspace, slot.tile_emf, nullptr);
    const std::span<double> heating = m_config.dual_energy
        ? slot.tile_energy_rate.span().first(tg.cellCount())
        : std::span<double>{};
    m_nonideal->computeEmf(kind, tg, tileBoundary(tile), slot.workspace.staggered, scale_factor,
                           slot.nonideal, slot.workspace.emf, slot.transport, heating);
    const MhdPatchGeometry& g = patch.binding.geometry;
    for (std::size_t k = 0; m_config.dual_energy && k < tg.nz; ++k) {
      for (std::size_t j = 0; j < tg.ny; ++j) {
        std::copy_n(heating.begin() + static_cast<std::ptrdiff_t>(tg.cellIndex(0U, j, k)), tg.nx,
                    patch.entropy_rate.span().begin() +
                        static_cast<std::ptrdiff_t>(g.cellIndex(
                            tile.first[0], tile.first[1] + j, tile.first[2] + k)));
      }
    }
  }
  copyOwnedEdges(patch.emf, slot.tile_emf, patch.binding.geometry, tg, tile.first);
}

void MhdLevelStepper::applyNonIdealEnergyTile(const Tile& tile, BatchSlot& slot,
                                              double scale_factor) {
  prepareTile(tile, slot, scale_factor);
  PatchRuntime& patch = m_local[tile.patch];
  const MhdPatchGeometry& g = patch.binding.geometry;
  const MhdPatchGeometry tg = tileGeometry(tile);
  const NonIdealCoefficientLease lease(slot.workspace, slot.nonideal);
  slot.nonideal.resize(tg, false);
  // All edges of the tile, after owner reconciliation of the patch EMF.
  slot.tile_emf.resize(tg);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::span<const double> from = emfLane(std::as_const(patch.emf), axis);
    std::span<double> to = emfLane(slot.tile_emf, axis);
    const std::size_t nx = tg.nx + (axis != 0U ? 1U : 0U);
    const std::size_t ny = tg.ny + (axis != 1U ? 1U : 0U);
    const std::size_t nz = tg.nz + (axis != 2U ? 1U : 0U);
    for (std::size_t k = 0; k < nz; ++k) {
      for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
          to[edgeIndex(tg, axis, static_cast<std::int64_t>(i), static_cast<std::int64_t>(j),
                       static_cast<std::int64_t>(k))] =
              from[edgeIndex(g, axis, static_cast<std::int64_t>(tile.first[0] + i),
                             static_cast<std::int64_t>(tile.first[1] + j),
                             static_cast<std::int64_t>(tile.first[2] + k))];
        }
      }
    }
  }
  slot.tile_energy_rate.resize(tg.cellCount(), 0.0);
  slot.tile_energy_rate.fill(0.0);
  m_nonideal->applyEnergyFlux(tg, slot.workspace.primitives, slot.tile_emf, scale_factor, 1.0,
                              slot.nonideal, slot.tile_energy_rate.span());
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    const std::size_t a = (axis + 1U) % 3U;
    const std::size_t b = (axis + 2U) % 3U;
    for (std::size_t side = 0; side < 2U; ++side) {
      const bool on_patch = side == 0U
          ? tile.first[axis] == 0U
          : tile.first[axis] + tile.cells[axis] == extentAlong(g, axis);
      if (!on_patch) continue;
      for (std::size_t cb = 0; cb < tile.cells[b]; ++cb) {
        for (std::size_t ca = 0; ca < tile.cells[a]; ++ca) {
          double& value = slot.nonideal.boundary_energy.at(axis, side, ca, cb);
          patch.energy_records.at(axis, side, tile.first[a] + ca, tile.first[b] + cb) = value;
          value = 0.0;
        }
      }
    }
  }
  applyBoundaryEnergyFluxes(tg, slot.nonideal.boundary_energy, 1.0, slot.tile_energy_rate.span());
  for (std::size_t k = 0; k < tg.nz; ++k) {
    for (std::size_t j = 0; j < tg.ny; ++j) {
      std::copy_n(slot.tile_energy_rate.data() + tg.cellIndex(0U, j, k), tg.nx,
                  patch.energy_rate.data() +
                      g.cellIndex(tile.first[0], tile.first[1] + j, tile.first[2] + k));
    }
  }
}

// The boundary rules of the whole-patch builders (periodic duplicate plane,
// conducting wall), applied to the assembled patch EMF.
void MhdLevelStepper::applyPatchEdgeRules() {
  for (PatchRuntime& patch : m_local) {
    (void)MhdEmfBuilder::applyEdgeBoundaryRules(patch.binding.geometry, patch.boundary, patch.emf);
  }
}

}  // namespace cosmosim::mhd

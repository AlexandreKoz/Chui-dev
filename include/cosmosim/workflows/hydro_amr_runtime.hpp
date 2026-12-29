#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/workflows/runtime_resources.hpp"
#include "cosmosim/workflows/runtime_module_registry.hpp"

namespace cosmosim::core {
struct MemoryReport;
}  // namespace cosmosim::core

namespace cosmosim::parallel {
struct DecompositionRuntimeMeasurements;
}  // namespace cosmosim::parallel

namespace cosmosim::physics {
class EffectiveMultiphaseEosTable;
}  // namespace cosmosim::physics

namespace cosmosim::workflows {

struct RuntimeServices;
class SourceRuntime;

// Bytes the AGN refinement pass admits before its two bounded all-gathers:
// request and patch counts are global, so every rank computes the same value.
// round_limit_bytes is the transport's per-round receive buffer limit (0 when
// there is no communicator and nothing is received).
[[nodiscard]] std::uint64_t agnRefinementAdmissionBytes(std::uint64_t request_bytes, std::uint64_t patch_count,
                                                        std::uint64_t cell_count,
                                                        std::uint64_t round_limit_bytes);

// Owner interface for the currently supported rung-zero hydro/AMR path.
// Communication counters are exposed as values so callers cannot reach the
// owner's ghost, patch, conserved-state, or geometry workspaces.
class HydroAmrRuntime {
 public:
  virtual ~HydroAmrRuntime() = default;

  virtual void execute(HydroAmrStageView& view) = 0;
  // Source owner is constructed after hydro/AMR in the runtime composition.
  // Binding is non-owning; the composition owns both runtimes for the full
  // workflow lifetime. It enables T02 level-local thermochemistry without a
  // second source implementation inside the AMR module.
  virtual void bindSourceRuntime(SourceRuntime* source_runtime) noexcept = 0;
  [[nodiscard]] virtual RuntimeTaskMemoryEstimate estimateMemory(
      const core::SimulationState&) const {
    return {0U, false, "hydro/AMR owner does not publish a complete memory model"};
  }

  [[nodiscard]] virtual const hydro::HydroProfileEvent&
  lastHydroProfile() const noexcept = 0;
  [[nodiscard]] virtual const core::HydroCflDiagnostics&
  lastHydroCflDiagnostics() const noexcept = 0;
  [[nodiscard]] virtual std::uint64_t
  ghostExchangeBytesRecent() const noexcept = 0;
  // Pass 17A2 (M16-07): publish measured MHD stage/subcycle counts of the most
  // recent accepted interval into the load-balance frame. Default: no MHD
  // owner, nothing published (the decomposition stays on the labelled
  // uncalibrated cold start). Implementations publish actual counts only.
  virtual void contributeMhdWorkMeasurements(
      parallel::DecompositionRuntimeMeasurements& /*measurements*/) const noexcept {}
  [[nodiscard]] virtual std::size_t
  remoteImportedGhostCount() const noexcept = 0;
  [[nodiscard]] virtual std::size_t
  remoteInterfaceFaceCount() const noexcept = 0;
  [[nodiscard]] virtual std::size_t
  remoteStaleInvalidPayloadCount() const noexcept = 0;
  // Production AMR uses directed patch/cell exchange rather than the legacy
  // fixed-Cartesian imported-ghost counters above. Expose narrow telemetry so
  // workflow qualification can assert that a real inter-rank AMR interface
  // was exercised without reaching into transport workspaces.
  [[nodiscard]] virtual std::uint64_t
  directedAmrRemoteInterfaceCount() const noexcept = 0;
  [[nodiscard]] virtual std::uint64_t
  directedAmrPatchCellRecordsReceived() const noexcept = 0;
  [[nodiscard]] virtual core::MemoryReport memoryReport() const = 0;
  // COLLECTIVE MHD timestep candidate (fast-magnetosonic CFL plus non-ideal
  // cost bounds, rank-global). +infinity for MHD-disabled runs.
  [[nodiscard]] virtual double magnetizedStableTimeStep(core::SimulationState& /*state*/,
                                                        const core::IntegratorState& /*integrator*/,
                                                        bool /*cosmological*/) {
    return std::numeric_limits<double>::infinity();
  }
  [[nodiscard]] virtual std::uint64_t magnetizedOwnedCapacityBytes() const noexcept { return 0U; }
  // Pass 04 (M03-11): COLLECTIVE legal initialization boundary of the
  // authoritative magnetic face state. Called once per segment by the
  // TimeCoordinator before the first retry capture, scheduler candidate and
  // output: a fresh start seeds Phi = Phi_uniform + C(A) on the real leaf
  // topology; a restart validates and binds the restored v26 state. No-op for
  // MHD-disabled runs.
  virtual void initializeMagneticState(core::SimulationState& /*state*/,
                                       const core::IntegratorState& /*integrator*/) {}
  // Pass 20A (R20-03): rank-local, allocation-free. Re-derives the
  // composition-derived gas caches (mean molecular weight, temperature mirror)
  // of rows recreated by a layout event (migration unpack, restart, AMR).
  // The TimeCoordinator calls it after every committed migration, before any
  // consumer or output. No-op without an active composition.
  virtual void rederiveGasCompositionCaches(core::SimulationState& /*state*/) noexcept {}
  // EXP-S03-b, COLLECTIVE: before the first step, create or restore the gas
  // composition and fill the temperature cache from the internal energy, so
  // the state a run starts from can be observed.
  virtual void prepareObservableGasState(core::SimulationState& /*state*/) {}
};

// Empty when every MHD admission predicate of the synchronized CPU reference
// path holds for `config`; otherwise the precise refusal (MHD_UNSUPPORTED_*).
[[nodiscard]] std::string mhdProductionDispatchRefusal(const core::SimulationConfig& config,
                                                       const core::ModePolicy& mode_policy);

[[nodiscard]] std::unique_ptr<HydroAmrRuntime> makeHydroAmrRuntime(
    const core::SimulationConfig& config,
    const core::ModePolicy& mode_policy,
    const RuntimeServices& services,
    std::shared_ptr<const physics::EffectiveMultiphaseEosTable> effective_eos_table = nullptr);

}  // namespace cosmosim::workflows

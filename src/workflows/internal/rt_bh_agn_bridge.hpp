#pragma once

// CHUI-RT-BH-AGN-REF-v1 production composition of the reference BH engine,
// halo seeding, AGN channel injection and radiative transfer inside the
// SourceRuntime discrete-event epoch (INT01).
//
// Chronology at the coarse-interval end epoch (all AMR levels synchronized,
// no open flux register, every rank participating):
//   star birth -> stellar returns/feedback (existing) ->
//   [this bridge] BH supply/withdrawal/disk/ledger/DF/mergers ->
//   halo seeding (cadence) -> AGN injection of pending budgets ->
//   RT interval (AGN radiative budget emitted exactly once, PD-ARS IMEX,
//   staged radiation+matter commit).
// The legacy BlackHoleAgnModel callback is NOT executed for an interval
// handled here (one owner per source; selected by physics.bh_engine_model).
// Caller responsibilities after the epoch: compatibility-mirror sync,
// thermodynamic cache refresh of touched rows, scheduler append for newborn
// BHs, newly-created-ID ledger, one collective gravity-source generation bump.

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/agn/agn_injection.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/physics/black_hole/bh_engine.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/black_hole/bh_seed_provider.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"
#include "cosmosim/radiation/radiation_sources.hpp"
#include "cosmosim/radiation/radiation_stellar_sources.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"

namespace cosmosim::core {
class HierarchicalTimeBinScheduler;
}
namespace cosmosim::physics {
class ParticleIdPrecommit;
}

namespace cosmosim::workflows::internal {

// Distributed owner-target support exchange (bounded alltoall; rank boxes of
// owned leaf cells allgathered once per epoch: O(ranks) metadata, no global
// cell/BH catalog). Replies are matched to the queries of the immediately
// preceding routeQueries() call by position.
class MpiBhSupportExchange final : public physics::BhSupportExchange {
 public:
  MpiBhSupportExchange(const parallel::MpiContext& mpi, const core::SimulationState& state,
                       std::span<const std::uint8_t> owned_leaf_mask, const physics::PeriodicBox& box);
  // Buffers of the query and reply rounds are reserved through the governor and
  // stay reserved for the life of the exchange (one epoch), because the engine
  // keeps records across rounds.
  void setMemoryGovernor(core::MemoryGovernor* governor) noexcept { m_governor = governor; }
  [[nodiscard]] std::vector<physics::BhSupportQuery> routeQueries(
      std::span<const physics::BhSupportQuery> local_queries) override;
  [[nodiscard]] std::vector<physics::BhSupportReply> returnReplies(
      std::span<const physics::BhSupportReply> replies) override;
  [[nodiscard]] bool allAgree(bool local_ok) override;
  [[nodiscard]] std::uint32_t worldRank() const noexcept override;
  [[nodiscard]] std::uint32_t worldSize() const noexcept override;
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchangeBytes(
      std::vector<std::vector<std::uint8_t>> send) override;
  [[nodiscard]] std::vector<std::uint8_t> allgatherBytes(std::span<const std::uint8_t> local) override;

 private:
  [[nodiscard]] bool sphereIntersectsRank(const physics::BhSupportQuery& q, int rank) const;
  const parallel::MpiContext& m_mpi;
  physics::PeriodicBox m_box;
  std::vector<std::array<double, 7>> m_rank_boxes;  // lo[3], hi[3], nonempty flag
  std::vector<physics::BhSupportQuery> m_last_routed;
  [[nodiscard]] core::MemoryReservation reserveBytes(std::uint64_t bytes, core::MemoryClass memory_class,
                                                     const char* label) const;
  // Per-peer views of one received round, with the storage that backs them.
  struct ReceivedRecords {
    std::vector<std::vector<std::uint8_t>> plain;
    parallel::GovernedAlltoallResult governed;
    std::vector<std::span<const std::uint8_t>> peers;
  };
  [[nodiscard]] ReceivedRecords exchangeRecords(const std::vector<std::vector<std::uint8_t>>& send) const;
  core::MemoryGovernor* m_governor = nullptr;
  std::vector<core::MemoryReservation> m_leases;
};

struct RtBhAgnEpochInputs {
  double time_begin_code = 0.0;
  double time_end_code = 0.0;
  double scale_factor_begin = 1.0;
  double scale_factor_end = 1.0;
  double physical_seconds = 0.0;
  double hubble_begin_si = 0.0;
  double hubble_end_si = 0.0;
  bool cosmological = false;
  std::uint64_t step_index = 0U;
  std::uint64_t interval_index = 0U;
  std::span<const std::uint8_t> owned_leaf_mask;
  core::HierarchicalTimeBinScheduler* particle_scheduler = nullptr;
  physics::ParticleIdPrecommit* id_precommit = nullptr;
  // Pass 02 (A10): the run's single thermodynamic refresh policy; when set,
  // rows mutated by BH/AGN are refreshed from authoritative state BEFORE the
  // RT interval reads temperature caches (touched rows only).
  const hydro::GasThermodynamicRefreshPolicy* thermodynamic_refresh = nullptr;
};

struct RtBhAgnEpochReport {
  bool gas_mutated = false;
  bool particle_mass_mutated = false;
  std::vector<std::uint32_t> touched_gas_rows;
  std::vector<std::uint64_t> seeded_particle_ids;
  std::vector<std::uint64_t> removed_particle_ids;
  physics::BhEngineIntervalReport engine{};
  physics::AgnInjectionReport agn{};
  radiation::RadiationIntervalReport radiation{};
  radiation::StellarRadiationSourceReport stellar_sources{};  // F02 emission ledger
  radiation::AgnRadiationSourceReport agn_sources{};          // pass 02: quoted AGN emission
  radiation::AgnRadiationReceiptReport agn_receipts{};        // pass 02: receipted (debited) AGN emission
  std::uint64_t thermodynamic_refreshed_rows = 0U;            // pass 02 (A10)
  double rmhd_magnetic_energy_comoving = 0.0;                 // pass 02 (R03): local, unchanged by RT
  std::uint64_t seeded = 0U;
  // Order C6: the seeding event already added its particles to the scheduler.
  bool seeded_particles_scheduled = false;
};

class RtBhAgnSourceBridge {
 public:
  RtBhAgnSourceBridge(const core::SimulationConfig& config, const core::UnitSystem& units,
                      const parallel::MpiContext& mpi, std::array<double, 3> box_extent_comoving, bool periodic);
  [[nodiscard]] bool engineEnabled() const noexcept { return m_engine.has_value(); }
  [[nodiscard]] bool radiationEnabled() const noexcept { return m_radiation.has_value(); }
  // F01: forwards the run's MemoryGovernor to the RT interval workspaces.
  void setMemoryGovernor(core::MemoryGovernor* governor) noexcept {
    m_governor = governor;
    if (m_radiation.has_value()) m_radiation->setMemoryGovernor(governor);
  }
  // Order C5: what the joint radiation solve needs from the chemistry
  // configuration: the run's UV background table (null: none), whether it is
  // self-shielded, and T_CMB(z=0) for Compton exchange (0 in non-cosmological
  // runs).
  void setJointChemistryEnvironment(std::shared_ptr<const physics::UvBackgroundTable> uv_background,
                                    bool self_shielding, double compton_t_cmb0_k) {
    m_uv_background = std::move(uv_background);
    m_uv_self_shielding = self_shielding;
    if (m_radiation.has_value()) m_radiation->setComptonCmbTemperature(compton_t_cmb0_k);
  }
  [[nodiscard]] RtBhAgnEpochReport executeDiscreteEpoch(core::SimulationState& state, const RtBhAgnEpochInputs& in);
  // Pass 02 (A12/R09): source-based pre-run/phase estimate of the RT peak on
  // this rank: canonical moments (if not yet allocated) + the interval
  // workspace scale law (3 four-lane work states, coupled gas lanes, commit
  // staging). Joint RMHD admission: the run's single MemoryGovernor admits
  // every RT lease against ALL live leases, including the MHD owner's
  // canonical face flux and its persistent level-stepper topology /
  // communication leases (mhd_level_stepper.cpp), so the joint peak is
  // admitted by construction rather than assumed disjoint. The pre-run
  // estimate reports this RT term next to the MHD owner's own estimate.
  [[nodiscard]] std::uint64_t radiationPeakEstimateBytes(const core::SimulationState& state) const;

 private:
  [[nodiscard]] std::vector<physics::BhHaloSeedCandidate> serialHaloCandidates(const core::SimulationState& state,
                                                                               const RtBhAgnEpochInputs& in) const;
  // Collective friends-of-friends over the owned particles of every rank
  // (physics.bh_seed_model=halo_fof). Each candidate is returned on the rank
  // that owns its donor cell.
  [[nodiscard]] std::vector<physics::BhHaloSeedCandidate> distributedHaloCandidates(
      const core::SimulationState& state, const RtBhAgnEpochInputs& in, physics::BhSupportExchange& exchange) const;
  core::SimulationConfig m_config;
  core::UnitSystem m_units;
  const parallel::MpiContext& m_mpi;
  physics::PeriodicBox m_box;
  std::optional<physics::BlackHoleEngine> m_engine;
  std::optional<physics::AgnFeedbackInjector> m_agn;
  std::optional<radiation::RadiationRuntime> m_radiation;
  std::unique_ptr<radiation::TabulatedSpectrum> m_agn_sed;
  // A01-11: stellar SED group authority (sed_table with stellar sources only).
  std::unique_ptr<radiation::TabulatedSpectrum> m_stellar_sed;
  // A01-10: canonical RT state and deposit admission.
  core::MemoryGovernor* m_governor = nullptr;
  std::vector<double> m_agn_group_fractions;
  std::shared_ptr<const physics::UvBackgroundTable> m_uv_background;
  bool m_uv_self_shielding = false;
  // CHUI-EXT-PHYS-REF-v1 F02 stellar luminosity provider (null when disabled).
  std::unique_ptr<radiation::StellarLuminosityTable> m_stellar_table;
  std::unique_ptr<core::LambdaCdmBackground> m_background;
};

}  // namespace cosmosim::workflows::internal

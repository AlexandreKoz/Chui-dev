#pragma once

// CHUI-RT-BH-AGN-REF-v1, BH companion section 3.1 (BH01): halo seeding.
//
// The seeder consumes authoritative halo candidate records from a provider;
// it never builds halo truth itself. Reference rule: at most one new seed per
// eligible, UNOCCUPIED halo per seeding event. Occupation is determined from
// membership at the event time (a halo containing any BH member is occupied),
// so halo merger/split and restart never cause reseeding through changed
// indices; the immutable birth key is mixed from the decomposition-independent
// halo key (minimum member particle ID) and the integration step. The gas
// donor is an owned gas cell named by the provider; the seed mass must not
// exceed the donor mass minus the floor (failed candidates are recorded, never
// converted into a synthetic mass source). Gas -> BH conversion transfers
// exactly the seed mass, its momentum, metals/elements, and the donor's
// thermal energy (into the BH engine's captured-energy ledger) through a
// SourceTransactionBatch; IDs come from the existing particle-ID precommit
// registry; new BHs are scheduled for the next legal tick by the caller.
//
// Providers (workflows bridge): `halo_fof` (distributed friends-of-friends,
// any rank count) and `halo_fof_serial` (single rank, FofHaloFinder on the
// local state, the comparison reference).

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/source_transaction.hpp"

namespace cosmosim::physics {

class BhSupportExchange;
class ParticleIdPrecommit;

struct BhHaloSeedCandidate {
  std::uint64_t halo_key = 0U;           // minimum member particle ID (decomposition independent)
  double halo_mass_code = 0.0;
  std::array<double, 3> center_stored{};
  bool occupied = false;                 // any BH member at the event time
  std::uint64_t donor_gas_cell_id = 0U;  // densest owned gas member (provider's choice, documented)
  std::uint32_t owner_rank = 0U;
};

struct BhSeedingParameters {
  double halo_mass_threshold_code = 0.0;
  double seed_mass_code = 0.0;
  double mass_floor_code = 1.0e-20;
  // Pass 02 (A04): scale factor of the committed seeding epoch (1 in
  // isolated modes). The new particle's drift metadata is stamped with
  // (event_time_code, event_scale_factor): it is born AT the epoch, never
  // drifted from time zero, and is scheduled from the next legal tick.
  double event_scale_factor = 1.0;
};

struct BhSeedingReport {
  std::uint64_t candidates = 0U;
  std::uint64_t occupied = 0U;
  std::uint64_t below_threshold = 0U;
  std::uint64_t donor_insufficient = 0U;
  std::uint64_t seeded = 0U;
  double seeded_mass_code = 0.0;
  std::vector<std::uint64_t> seeded_particle_ids;
  std::vector<std::uint32_t> touched_gas_rows;
};

// Releases the ID precommit lease when the seeding event ends.
struct BhPrecommitLeaseRelease {
  void operator()(ParticleIdPrecommit* registry) const noexcept;
};

// A fully staged seeding event on this rank; nothing is published yet.
struct PreparedHaloSeeding {
  BhSeedingReport report;
  std::unique_ptr<ParticleIdPrecommit, BhPrecommitLeaseRelease> lease;
  std::optional<SourceTransactionBatch> gas;
  std::optional<core::PreparedParticleMigration> particles;
  std::optional<core::HierarchicalTimeBinScheduler> scheduler;
};

// Collective over `exchange` (every rank calls it, with or without
// candidates). Each candidate must be given on the rank that owns its donor
// cell. Every fallible step happens here and the ranks vote on it; on failure
// every rank throws and no state has changed. `scheduler` may be null.
[[nodiscard]] PreparedHaloSeeding prepareHaloSeeding(core::SimulationState& state,
                                                     std::span<const BhHaloSeedCandidate> candidates,
                                                     const BhSeedingParameters& parameters, std::uint64_t step_index,
                                                     std::uint64_t interval_index, double event_time_code,
                                                     ParticleIdPrecommit& id_precommit, BhSupportExchange& exchange,
                                                     const core::HierarchicalTimeBinScheduler* scheduler);

// Publishes a prepared event: gas withdrawal, new particles and BH records,
// and (if staged) the scheduler with the new elements. Cannot fail.
void publishHaloSeeding(core::SimulationState& state, PreparedHaloSeeding& prepared,
                        core::HierarchicalTimeBinScheduler* scheduler) noexcept;

// Serial convenience: prepare and publish without a scheduler.
[[nodiscard]] BhSeedingReport applyHaloSeeding(core::SimulationState& state,
                                               std::span<const BhHaloSeedCandidate> candidates,
                                               const BhSeedingParameters& parameters, std::uint64_t step_index,
                                               std::uint64_t interval_index, double event_time_code,
                                               ParticleIdPrecommit& id_precommit);

[[nodiscard]] std::uint64_t bhHaloSeedBirthKey(std::uint64_t halo_key, std::uint64_t step_index) noexcept;

}  // namespace cosmosim::physics

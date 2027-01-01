// A24: the per-star population record sidecar is admitted before the store
// rebuilds it, holds no spare capacity, and its growth reaches the governor
// baseline.
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/retained_capacity_transaction.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/stellar_population.hpp"
#include "workflows/internal/population_record_admission.hpp"
#include "workflows/internal/retained_population_growth.hpp"

namespace core = cosmosim::core;
namespace physics = cosmosim::physics;
namespace internal = cosmosim::workflows::internal;

namespace {

core::SimulationState stars(std::size_t n) {
  core::SimulationState state;
  state.resizeParticles(n);
  state.star_particles.resize(n);
  state.species.count_by_species.fill(0U);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kStar)] = n;
  for (std::size_t i = 0; i < n; ++i) {
    state.particle_sidecar.particle_id[i] = i + 1U;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kStar);
    state.star_particles.particle_index[i] = static_cast<std::uint32_t>(i);
  }
  state.rebuildSpeciesIndex();
  return state;
}

std::uint64_t ownedBytes(const core::SimulationState& state) {
  return core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
}

// The birth path's order of operations, with a governor baseline that holds the
// state and nothing else, so any unpublished growth fails the next batch.
void twoBirthBatchesKeepTheBaselineCurrent() {
  constexpr std::size_t k_batch = 3000U;
  core::SimulationState state = stars(k_batch);
  cosmosim::physics::CompositionLayoutRequest request;
  state.gas_composition.configure(physics::CompositionLayout::make(request).descriptor(), 0U);
  assert(state.gas_composition.enabled());

  core::MemoryGovernor governor;
  governor.setBaselineOwnedBytes(ownedBytes(state));
  internal::PopulationRecordAdmission admission;
  for (int batch = 0; batch < 2; ++batch) {
    const std::size_t before = state.particles.size();
    core::RetainedCapacityTransaction plan([&]() { return ownedBytes(state); });
    internal::planParticlePopulationGrowth(plan, state, before + k_batch, state.star_particles.size() + k_batch,
                                           core::ParticleSpecies::kStar);
    // Batch 2 threw "stale governor baseline" when batch 1 left growth unpublished.
    plan.execute(&governor, core::MemoryClass::kCanonicalPersistent, "test.population_growth");
    admission.begin(state, k_batch, &governor);
    state.resizeParticles(before + k_batch);
    state.star_particles.resize(before + k_batch);
    state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kStar)] = before + k_batch;
    for (std::size_t i = before; i < before + k_batch; ++i) {
      state.particle_sidecar.particle_id[i] = i + 1U;
      state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kStar);
      state.star_particles.particle_index[i] = static_cast<std::uint32_t>(i);
    }
    state.rebuildSpeciesIndex();
    physics::StellarPopulationStore store(state);
    for (std::size_t i = before; i < before + k_batch; ++i) store.put(i + 1U, {});
    store.store(state);
    admission.finish(state);
    assert(governor.snapshot().baseline_owned_bytes >= ownedBytes(state));
  }
}

}  // namespace

int main() {
  twoBirthBatchesKeepTheBaselineCurrent();
  constexpr std::size_t k_stars = 40000U;
  core::SimulationState state = stars(k_stars);
  physics::StellarPopulationStore store(state);
  for (std::size_t i = 0; i < k_stars; ++i) store.put(i + 1U, {});
  store.store(state);
  // The rebuilt sidecar keeps exactly its rows.
  const auto* block = state.sidecars.find(physics::k_stellar_population_module);
  assert(block != nullptr);
  assert(block->payload.capacity() == k_stars * sizeof(physics::StellarPopulationRecord));
  assert(block->particle_id_by_row.capacity() == k_stars);

  // The reservation covers the rebuilt sidecar and is refused without room.
  assert(internal::populationRecordStoreBytes(k_stars) >=
         4U * k_stars * sizeof(physics::StellarPopulationRecord));
  core::MemoryGovernorPolicy small;
  small.hard_limit_bytes = 1024U * 1024U;
  core::MemoryGovernor refused(small);
  bool threw = false;
  try {
    (void)refused.reserve(core::MemoryClass::kPhaseResident, internal::populationRecordStoreBytes(k_stars), "x");
  } catch (const core::MemoryAdmissionError&) {
    threw = true;
  }
  assert(threw);

  // With composition off the store never runs in the birth path, so nothing is held.
  core::MemoryGovernor governor;
  internal::PopulationRecordAdmission admission;
  admission.begin(state, 100U, &governor);
  assert(governor.snapshot().committed_bytes == 0U);
  admission.finish(state);
  return 0;
}

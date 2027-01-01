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
#include "cosmosim/physics/stellar_population.hpp"
#include "workflows/internal/population_record_admission.hpp"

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

}  // namespace

int main() {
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

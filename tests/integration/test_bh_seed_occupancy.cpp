// Order A31: a halo is seeded once. The black hole that leaves its halo's FoF
// group must not make the halo eligible for a second seed.
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/star_formation.hpp"
#include "workflows/internal/rt_bh_agn_bridge.hpp"

namespace {

namespace core = cosmosim::core;
namespace phys = cosmosim::physics;

constexpr int k_n = 8;
constexpr double k_box = 4.0;
constexpr std::size_t k_halo_particles = 40U;

// Uniform gas on an 8^3 grid and one compact dark matter halo at the centre.
core::SimulationState makeState() {
  core::SimulationState s;
  const double dx = k_box / k_n;
  const std::size_t cells = static_cast<std::size_t>(k_n) * k_n * k_n;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.cell_count[0] = static_cast<std::uint32_t>(cells);
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_box;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = k_n;
  s.resizeCells(cells);
  std::vector<core::GasCellIdentityRecord> ids(cells);
  for (std::size_t r = 0; r < cells; ++r) {
    const std::size_t i = r % k_n, j = (r / k_n) % k_n, k = r / (static_cast<std::size_t>(k_n) * k_n);
    s.cells.center_x_comoving[r] = (static_cast<double>(i) + 0.5) * dx;
    s.cells.center_y_comoving[r] = (static_cast<double>(j) + 0.5) * dx;
    s.cells.center_z_comoving[r] = (static_cast<double>(k) + 0.5) * dx;
    const double mass = 1.0e7 * (1.0 + 1.0e-4 * static_cast<double>(r));
    s.cells.mass_code[r] = mass;
    s.gas_cells.density_code[r] = mass / (dx * dx * dx);
    s.gas_cells.internal_energy_code[r] = 1.0e4;
    s.gas_cells.temperature_code[r] = 1.0e6;
    s.gas_cells.sound_speed_code[r] = 1.0e2;
    s.gas_cells.gas_cell_id[r] = r + 1U;
    s.gas_cells.metal_mass_code[r] = 0.02 * mass;
    ids[r].gas_cell_id = r + 1U;
    ids[r].local_cell_row = static_cast<std::uint32_t>(r);
    ids[r].owning_patch_id = 1U;
  }
  s.gas_cell_identity.assign(std::move(ids));
  s.synchronizeGasCellIdentityCompatibilityMirrors();
  const phys::CompositionLayout layout = phys::CompositionLayout::make({});
  s.gas_composition.configure(layout.descriptor(), cells);
  for (std::size_t r = 0; r < cells; ++r) {
    const double m = s.cells.mass_code[r];
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kH), r, 0.74 * m);
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kHe), r, 0.24 * m);
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kO), r, 0.02 * m);
  }
  s.resizeParticles(k_halo_particles);
  for (std::size_t i = 0; i < k_halo_particles; ++i) {
    // A 5 x 4 x 2 lattice with spacing 0.2 around (2, 2, 2): wide enough that gas cells lie inside it.
    s.particles.position_x_comoving[i] = 1.6 + 0.2 * static_cast<double>(i % 5);
    s.particles.position_y_comoving[i] = 1.7 + 0.2 * static_cast<double>((i / 5) % 4);
    s.particles.position_z_comoving[i] = 1.9 + 0.2 * static_cast<double>(i / 20);
    s.particles.mass_code[i] = 2.0e6;
    s.particle_sidecar.particle_id[i] = 1000U + i;
    s.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter);
    ++s.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kDarkMatter)];
  }
  s.rebuildSpeciesIndex();
  return s;
}

core::SimulationConfig config() {
  const std::string text =
      "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n"
      "cosmology.box_size = 4.0 mpc\nnumerics.gravity_softening = 100.0 kpc\n"
      "physics.enable_black_hole_agn = true\nphysics.bh_engine_model = reference_v1\n"
      "physics.bh_supply_model = bondi\nphysics.agn_feedback_model = channels_v1\n"
      "physics.bh_kernel_radius_min_kpc_phys = 500.0\nphysics.bh_kernel_radius_max_kpc_phys = 1500.0\n"
      "physics.bh_kernel_target_gas_mass_code = 5.0e7\nphysics.bh_disk_viscous_time_years = 1.0e6\n"
      "physics.bh_enable_seeding = true\nphysics.bh_seed_model = halo_fof\nphysics.bh_seed_cadence_steps = 1\n"
      "physics.bh_seed_halo_mass_threshold_code = 1.0e7\nphysics.bh_seed_mass_code = 1.0e5\n"
      "analysis.halo_fof_min_group_size = 16\n";
  return core::loadFrozenConfigFromString(text, "a31_bridge").config;
}

// IDs equal to the birth keys: the same on every rank count.
class KeyIdRegistry final : public phys::ParticleIdPrecommit {
 public:
  std::vector<std::uint64_t> precommit(const core::SimulationState&, std::span<const std::uint64_t> keys) override {
    return {keys.begin(), keys.end()};
  }
  void preparePopulationGrowth(core::SimulationState&, std::size_t, core::ParticleSpecies) override {}
};

std::uint64_t seedingEvent(core::SimulationState& state, std::uint64_t step) {
  const cosmosim::parallel::MpiContext serial(false, 1, 0);
  const core::SimulationConfig cfg = config();
  const core::UnitSystem units =
      core::makeUnitSystem(cfg.units.length_unit, cfg.units.mass_unit, cfg.units.velocity_unit);
  const double box = core::comovingMpcToCode(cfg, cfg.cosmology.box_size_mpc_comoving);
  cosmosim::workflows::internal::RtBhAgnSourceBridge bridge(cfg, units, serial, {box, box, box}, true);
  core::HierarchicalTimeBinScheduler scheduler(2);
  scheduler.reset(static_cast<std::uint32_t>(state.particles.size()), 0U, 0U);
  const std::vector<std::uint8_t> owned(state.cells.size(), 1U);
  KeyIdRegistry ids;
  cosmosim::workflows::internal::RtBhAgnEpochInputs in;
  in.time_begin_code = 1.0e-3 * static_cast<double>(step - 1U);
  in.time_end_code = 1.0e-3 * static_cast<double>(step);
  in.physical_seconds = 1.0e-3 * units.timeSiPerCode();
  in.step_index = step;
  in.interval_index = step;
  in.owned_leaf_mask = owned;
  in.particle_scheduler = &scheduler;
  in.id_precommit = &ids;
  return bridge.executeDiscreteEpoch(state, in).seeded;
}

}  // namespace

int main() {
  core::SimulationState state = makeState();
  const std::uint64_t first = seedingEvent(state, 1U);
  if (first != 1U) {
    std::cerr << "FAILED: the halo is seeded once at first, got " << first << "\n";
    return 1;
  }
  // The black hole leaves the group (moved far from every particle).
  const std::size_t hole = k_halo_particles;
  state.particles.position_x_comoving[hole] = 0.25;
  state.particles.position_y_comoving[hole] = 0.25;
  state.particles.position_z_comoving[hole] = 0.25;
  const std::uint64_t second = seedingEvent(state, 2U);
  if (second != 0U) {
    std::cerr << "FAILED: a halo seeded before got " << second << " more seed(s); black holes now "
              << state.black_holes.size() << "\n";
    return 1;
  }
  return 0;
}

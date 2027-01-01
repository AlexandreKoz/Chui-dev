// P-04 item 8: the gas members of the catalogue are the leaf cells, before a
// refinement, after it and after the derefinement. A gas particle row is not
// counted beside its cell, and mass split off into a star is counted once. A
// star and a black hole born in a run have IDs above 2^63, and a particle may
// carry the number of a gas cell.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <mpi.h>

#include "amr_hydro_validation_helpers.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/star_formation.hpp"
#include "test_require.hpp"
#include "workflows/internal/halo_catalogue_output.hpp"

namespace {

namespace ahv = cosmosim::tests::amr_hydro_validation;
using namespace cosmosim;

double numberAfter(const std::string& text, const std::string& key) {
  const std::size_t at = text.find(key);
  CHUI_REQUIRE(at != std::string::npos);
  return std::stod(text.substr(at + key.size()));
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  CHUI_REQUIRE(argc == 2);
  {
    const parallel::MpiContext mpi;
    const std::filesystem::path run = argv[1];
    std::filesystem::remove_all(run);

    const amr::PatchDescriptor patches[2] = {
        {.patch_id = 501, .parent_patch_id = 0, .level = 0, .morton_key = 501,
         .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {0.5, 1.0, 1.0}, .cell_dims = {2, 2, 1}},
        {.patch_id = 502, .parent_patch_id = 0, .level = 0, .morton_key = 502,
         .origin_comov = {0.5, 0.0, 0.0}, .extent_comov = {0.5, 1.0, 1.0}, .cell_dims = {2, 2, 1}}};
    core::SimulationState state = ahv::makePatchState(
        {patches[0], patches[1]},
        [](const amr::PatchDescriptor&, std::size_t, const ahv::CellCenter&) {
          return hydro::HydroPrimitiveState{.rho_comoving = 1.0, .vel_x_peculiar = 0.0, .vel_y_peculiar = 0.0,
                                            .vel_z_peculiar = 0.0, .pressure_comoving = 1.0};
        });

    core::SimulationConfig config = core::makeUnvalidatedSimulationConfigForTests();
    config.mode.mode = core::SimulationMode::kIsolatedGalaxy;
    config.units.length_unit = "mpc";
    config.units.mass_unit = "msun";
    config.units.velocity_unit = "km_s";
    config.cosmology.box_size_mpc_comoving = 1.0;
    config.cosmology.box_size_x_mpc_comoving = 1.0;
    config.cosmology.box_size_y_mpc_comoving = 1.0;
    config.cosmology.box_size_z_mpc_comoving = 1.0;
    config.numerics.gravity_softening_kpc_comoving = 0.4;
    config.output.run_name = "leaf_cells";
    config.analysis.enable_halo_workflow = true;
    config.analysis.halo_fof_min_group_size = 32;
    config.analysis.halo_fof_linking_length_factor = 0.6;

    // One dark matter clump, so one group, which all the gas joins.
    const std::size_t dark = 64;
    const auto addParticle = [&state](std::uint64_t id, core::ParticleSpecies species, double x, double mass) {
      const std::size_t row = state.particles.size();
      state.resizeParticles(row + 1U);
      state.particle_sidecar.particle_id[row] = id;
      state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(species);
      state.particle_sidecar.owning_rank[row] = 0U;
      state.particles.position_x_comoving[row] = x;
      state.particles.position_y_comoving[row] = 0.5;
      state.particles.position_z_comoving[row] = 0.5;
      state.particles.mass_code[row] = mass;
    };
    const std::size_t first = state.particles.size();
    CHUI_REQUIRE(first == 0U);
    for (std::size_t i = 0; i < dark; ++i) {
      addParticle(900000U + i, core::ParticleSpecies::kDarkMatter, 0.25 + 1.0e-5 * static_cast<double>(i), 1.0);
    }

    core::ProfilerSession profiler;
    core::MemoryGovernor governor;
    const workflows::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
    core::IntegratorState integrator;
    double total_gas = 0.0;
    for (std::size_t c = 0; c < state.cells.size(); ++c) total_gas += state.cells.mass_code[c];
    const auto check = [&](std::uint64_t step, std::size_t gas_cells, std::size_t stars, double star_mass) {
      integrator.step_index = step;
      workflows::internal::writeHaloCatalogueIfEnabled(config, state, integrator, services, run);
      std::ifstream input(run / "analysis" / ("halo_catalog_step_" + std::to_string(step) + ".json"));
      const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
      CHUI_REQUIRE(numberAfter(text, "\"dark_matter_count\":") == static_cast<double>(dark));
      CHUI_REQUIRE(numberAfter(text, "\"member_count\":") == static_cast<double>(dark + gas_cells + stars));
      const std::size_t at = text.find("\"mass_by_species_code\":[");
      CHUI_REQUIRE(at != std::string::npos);
      const std::size_t comma = text.find(',', at);
      const double gas = std::stod(text.substr(comma + 1U));
      CHUI_REQUIRE(std::abs(gas - (total_gas - star_mass)) <= 1.0e-12 * total_gas);
    };

    check(1, 8, 0, 0.0);
    core::MemoryGovernor regrid_governor;
    const auto refine = amr::refineProductionPatchInSimulationState(
        state, patches[0], 700, 40000, ahv::productionAmrRegridOptions(state, regrid_governor));
    CHUI_REQUIRE(refine.created_gas_cell_count == 32U);
    check(2, 36, 0, 0.0);
    const auto derefine = amr::derefineProductionPatchInSimulationState(
        state, patches[0], 50000, ahv::productionAmrRegridOptions(state, regrid_governor));
    CHUI_REQUIRE(derefine.retired_gas_cell_count == 32U);
    check(3, 8, 0, 0.0);

    // A gas particle row beside the cells is not a second member.
    addParticle(950000U, core::ParticleSpecies::kGas, 0.3, 5.0);
    check(4, 8, 0, 0.0);
    // Part of a cell's gas split off into a star: the cell and the star count.
    const double split = 0.25 * state.cells.mass_code[0];
    state.cells.mass_code[0] -= split;
    const std::uint64_t star_id = physics::starFormationParticleIdFromBirthKey(12345U, 0U);
    CHUI_REQUIRE(star_id >= (std::uint64_t{1} << 63U));
    addParticle(star_id, core::ParticleSpecies::kStar, 0.25, split);
    check(5, 8, 1, split);
    // The born star is listed by its whole ID, in the catalogue and the tracers.
    for (const char* name : {"halo_catalog_step_5.json", "halo_catalog_step_5.tracers"}) {
      std::ifstream input(run / "analysis" / name);
      const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
      CHUI_REQUIRE(text.find(std::to_string(star_id)) != std::string::npos);
    }
    // A black hole born in the run, and a particle numbered like a gas cell.
    addParticle(physics::starFormationParticleIdFromBirthKey(67890U, 0U), core::ParticleSpecies::kBlackHole, 0.25,
                1.0);
    addParticle(state.gas_cells.gas_cell_id[0], core::ParticleSpecies::kDarkMatter, 0.25, 1.0);
    integrator.step_index = 6;
    workflows::internal::writeHaloCatalogueIfEnabled(config, state, integrator, services, run);
    std::ifstream input(run / "analysis" / "halo_catalog_step_6.json");
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    CHUI_REQUIRE(numberAfter(text, "\"dark_matter_count\":") == static_cast<double>(dark + 1U));
    CHUI_REQUIRE(numberAfter(text, "\"member_count\":") == static_cast<double>(dark + 1U + 8U + 2U));
    CHUI_REQUIRE(text.find("\"previous_step_index\":5,") != std::string::npos);
  }
  MPI_Finalize();
  return 0;
}

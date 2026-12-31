// P-04: made-up halos through the run's catalogue writer, with the particles
// spread over the ranks. Run at 1, 2 and 4 ranks: every run must write the same
// bytes (the reference is written by the 1-rank run). Also checks links between
// two snapshots, a memory refusal and a file that cannot be written.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <mpi.h>

#include "cosmosim/analysis/subfind.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/halo_catalogue_output.hpp"

namespace {

using namespace cosmosim;
using analysis::SubfindMember;
using analysis::SubfindSpecies;

#define REQUIRE(condition)                                                        \
  do {                                                                            \
    if (!(condition)) {                                                           \
      std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, \
                   #condition);                                                   \
      MPI_Abort(MPI_COMM_WORLD, 1);                                               \
    }                                                                             \
  } while (false)

struct Builder {
  std::vector<SubfindMember> members;
  std::mt19937_64 rng{12345};

  [[nodiscard]] double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

  [[nodiscard]] std::array<double, 3> direction() {
    const double z = 2.0 * uniform() - 1.0;
    const double phi = 2.0 * std::numbers::pi * uniform();
    const double s = std::sqrt(1.0 - z * z);
    return {s * std::cos(phi), s * std::sin(phi), z};
  }

  // Aarseth, Henon & Wielen (1974) sampling of a Plummer sphere.
  void plummer(std::size_t count, double total_mass, double a, std::array<double, 3> centre,
               std::array<double, 3> velocity, SubfindSpecies species = SubfindSpecies::kDarkMatter) {
    for (std::size_t i = 0; i < count; ++i) {
      double r = 0.0;
      do {
        r = a / std::sqrt(std::pow(uniform(), -2.0 / 3.0) - 1.0);
      } while (!(r < 8.0 * a));
      double q = 0.0;
      double g = 0.0;
      do {
        q = uniform();
        g = 0.1 * uniform();
      } while (g > q * q * std::pow(1.0 - q * q, 3.5));
      const double speed = q * std::sqrt(2.0 * total_mass / std::sqrt(r * r + a * a));
      add(centre, velocity, r, speed, total_mass / static_cast<double>(count), species);
    }
  }

  void add(std::array<double, 3> centre, std::array<double, 3> velocity, double r, double speed, double mass,
           SubfindSpecies species) {
    SubfindMember m;
    m.state.id = members.size() + 1U;
    m.species = species;
    const auto x = direction();
    const auto v = direction();
    for (std::size_t k = 0; k < 3; ++k) {
      double position = centre[k] + r * x[k];
      position -= std::floor(position);
      m.state.position_comoving[k] = position;
      m.state.velocity_peculiar[k] = velocity[k] + speed * v[k];
    }
    m.state.mass_code = mass;
    m.state.softening_comoving = 0.0004;  // well below the smallest halo here
    members.push_back(m);
  }
};

// This rank's share of the members. With several ranks, rank 1 holds nothing.
[[nodiscard]] core::SimulationState localState(const std::vector<SubfindMember>& members, int rank, int size,
                                               double mass_scale) {
  std::vector<std::size_t> mine;
  for (std::size_t i = 0; i < members.size(); ++i) {
    int owner = size > 1 ? static_cast<int>(i % static_cast<std::size_t>(size - 1)) : 0;
    if (size > 1 && owner >= 1) ++owner;
    if (owner == rank) mine.push_back(i);
  }
  core::SimulationState state;
  state.resizeParticles(mine.size());
  for (std::size_t row = 0; row < mine.size(); ++row) {
    const SubfindMember& m = members[mine[row]];
    state.particle_sidecar.particle_id[row] = m.state.id;
    state.particle_sidecar.species_tag[row] = static_cast<std::uint32_t>(
        m.species == SubfindSpecies::kStar ? core::ParticleSpecies::kStar : core::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[row] = static_cast<std::uint32_t>(rank);
    state.particles.position_x_comoving[row] = m.state.position_comoving[0];
    state.particles.position_y_comoving[row] = m.state.position_comoving[1];
    state.particles.position_z_comoving[row] = m.state.position_comoving[2];
    state.particles.velocity_x_peculiar[row] = m.state.velocity_peculiar[0];
    state.particles.velocity_y_peculiar[row] = m.state.velocity_peculiar[1];
    state.particles.velocity_z_peculiar[row] = m.state.velocity_peculiar[2];
    state.particles.mass_code[row] = m.state.mass_code * mass_scale;
  }
  return state;
}

[[nodiscard]] std::string slurp(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

[[nodiscard]] bool refused(const core::SimulationConfig& config, const core::SimulationState& state,
                           const core::IntegratorState& integrator, const workflows::RuntimeServices& services,
                           const std::filesystem::path& directory) {
  try {
    workflows::internal::writeHaloCatalogueIfEnabled(config, state, integrator, services, directory);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  REQUIRE(argc == 2);
  {
    const parallel::MpiContext mpi;
    const int rank = mpi.worldRank();
    const int size = mpi.worldSize();
    const std::filesystem::path work = argv[1];
    const std::filesystem::path run = work / ("np" + std::to_string(size));
    if (mpi.isRoot()) std::filesystem::remove_all(run);
    MPI_Barrier(MPI_COMM_WORLD);

    core::SimulationConfig config = core::makeUnvalidatedSimulationConfigForTests();
    config.mode.mode = core::SimulationMode::kIsolatedGalaxy;  // static frame: a = 1, H = 0
    config.units.length_unit = "mpc";
    config.units.mass_unit = "msun";
    config.units.velocity_unit = "km_s";
    config.cosmology.box_size_mpc_comoving = 1.0;
    config.cosmology.box_size_x_mpc_comoving = 1.0;
    config.cosmology.box_size_y_mpc_comoving = 1.0;
    config.cosmology.box_size_z_mpc_comoving = 1.0;
    config.numerics.gravity_softening_kpc_comoving = 0.4;
    config.output.run_name = "made_up_halos";
    config.analysis.enable_halo_workflow = true;
    config.analysis.halo_fof_min_group_size = 32;
    config.analysis.halo_fof_linking_length_factor = 0.6;  // one group for host and satellite
    const double g = core::newtonGravitationalConstantCode(core::makeUnitSystem("mpc", "msun", "km_s"));

    // Host, a satellite with stars, and a fast unbound stream through the host.
    Builder b;
    b.plummer(3000, 1.0, 0.05, {0.5, 0.5, 0.5}, {0.0, 0.0, 0.0});
    b.plummer(500, 0.2, 0.012, {0.62, 0.5, 0.5}, {0.0, 1.5, 0.0});
    b.plummer(100, 0.02, 0.006, {0.62, 0.5, 0.5}, {0.0, 1.5, 0.0}, SubfindSpecies::kStar);
    for (std::size_t i = 0; i < 150; ++i) {
      b.add({0.545, 0.5, 0.5}, {0.0, 0.0, 0.0}, 0.006 * std::cbrt(b.uniform()), 25.0, 1.0 / 3000.0,
            SubfindSpecies::kDarkMatter);
    }
    const core::SimulationState state = localState(b.members, rank, size, 1.0 / g);

    core::ProfilerSession profiler;
    core::MemoryGovernor governor;
    const workflows::RuntimeServices services{.mpi_context = mpi, .profiler = profiler, .memory_governor = &governor};
    core::IntegratorState integrator;
    for (const std::uint64_t step : {std::uint64_t{1}, std::uint64_t{2}}) {
      integrator.step_index = step;
      workflows::internal::writeHaloCatalogueIfEnabled(config, state, integrator, services, run);
    }

    if (mpi.isRoot()) {
      for (const std::string name : {"halo_catalog_step_1.json", "halo_catalog_step_2.json"}) {
        const std::string text = slurp(run / "analysis" / name);
        REQUIRE(!text.empty());
        const std::filesystem::path reference = work / ("reference_" + name);
        if (size == 1) {
          std::ofstream(reference, std::ios::binary | std::ios::trunc) << text;
        } else {
          REQUIRE(slurp(reference) == text);
        }
      }
      const std::string second = slurp(run / "analysis" / "halo_catalog_step_2.json");
      // Main halo and one satellite; the satellite holds the stars; the stream
      // is in neither. Both are linked to themselves at the earlier step.
      const std::size_t satellite = second.find("\"depth\":1,");
      REQUIRE(satellite != std::string::npos);
      const std::size_t masses = second.find("\"mass_by_species_code\":[", satellite) + 24U;
      std::istringstream mass(second.substr(masses, second.find(']', masses) - masses));
      std::array<double, 4> by_species{};
      char comma = 0;
      mass >> by_species[0] >> comma >> by_species[1] >> comma >> by_species[2] >> comma >> by_species[3];
      REQUIRE(by_species[2] * g > 0.9 * 0.02);  // over nine tenths of the stars
      REQUIRE(second.find("\"previous_step_index\":1,") != std::string::npos);
      REQUIRE(second.find("\"depth\":1,") != std::string::npos);
      REQUIRE(second.find("\"depth\":2,") == std::string::npos);
      REQUIRE(second.find("\"subhalo_count\":2}") != std::string::npos);
      REQUIRE(second.find("\"progenitor_id\":4294967297,") != std::string::npos);
      REQUIRE(second.find("\"progenitor_id\":4294967298,") != std::string::npos);
      REQUIRE(second.find("[4294967297,8589934593],[4294967298,8589934594]") != std::string::npos);
    }

    // A small memory limit refuses on every rank and writes nothing.
    {
      core::MemoryGovernorPolicy policy;
      policy.hard_limit_bytes = 1024U * 1024U;
      core::MemoryGovernor small(policy);
      const workflows::RuntimeServices limited{.mpi_context = mpi, .profiler = profiler, .memory_governor = &small};
      integrator.step_index = 3;
      REQUIRE(refused(config, state, integrator, limited, run));
      REQUIRE(!std::filesystem::exists(run / "analysis" / "halo_catalog_step_3.json"));
    }
    // A directory that cannot be made fails every rank.
    {
      const std::filesystem::path blocked = run / "blocked";
      if (mpi.isRoot()) std::ofstream(blocked) << "a file where a directory is wanted";
      MPI_Barrier(MPI_COMM_WORLD);
      integrator.step_index = 4;
      REQUIRE(refused(config, state, integrator, services, blocked));
    }
    // Another run's catalogue in the same folder is not linked to.
    {
      core::SimulationState other = state;
      other.metadata.normalized_config_hash = state.metadata.normalized_config_hash + 1U;
      integrator.step_index = 5;
      workflows::internal::writeHaloCatalogueIfEnabled(config, other, integrator, services, run);
      if (mpi.isRoot()) {
        const std::string text = slurp(run / "analysis" / "halo_catalog_step_5.json");
        REQUIRE(text.find("\"previous_step_index\":null") != std::string::npos);
      }
    }
    // A catalogue that cannot be written leaves no ID file behind.
    {
      const std::filesystem::path blocked_json = run / "analysis" / "halo_catalog_step_6.json";
      if (mpi.isRoot()) std::filesystem::create_directories(blocked_json / "not_empty");
      MPI_Barrier(MPI_COMM_WORLD);
      integrator.step_index = 6;
      REQUIRE(refused(config, state, integrator, services, run));
      REQUIRE(!std::filesystem::exists(run / "analysis" / "halo_catalog_step_6.tracers"));
    }
  }
  MPI_Finalize();
  return 0;
}

// Order B3 (MHD-21B): table coefficients with gas composition through the
// production workflow on 1, 2 and 4 ranks.
//
// Three 24^3 leaves in a row carry different compositions and a uniform x
// velocity, so composition crosses every shared face. The same three leaves are
// used at every rank count (np=2: 1 + 2 leaves; np=4: one each and one rank
// without gas), so on more than one rank the donors are remote.
//
// Each run checks
//  * the interval is admitted and composition moves between leaves,
//  * every committed row has non-negative lanes that sum to its gas mass and
//    (stored species) the mean molecular weight of those lanes,
//  * a restart continuation and a retried step equal the clean run bitwise.
// The one-rank run writes the per-cell result; the 2- and 4-rank runs must
// match it within the G06 rank-independence tolerance.
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/mhd_composition_fixture.hpp"
#include "../support/mpi_test_workspace.hpp"
#include "../support/multirank_snapshot_layout.hpp"
#include "../support/test_require.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "cosmosim/physics/composition_transport.hpp"
#include "cosmosim/physics/metal_ion_network.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

namespace {

namespace co = cosmosim::core;
namespace ph = cosmosim::physics;
namespace wf = cosmosim::workflows;
namespace fx = mhd_composition_fixture;

constexpr std::uint32_t k_roots = 3U;
// Cells per leaf edge.
std::uint32_t k_side = 24U;
std::uint32_t k_cells = 24U * 24U * 24U;
constexpr double k_leaf = 1.0;  // kpc
constexpr double k_dt = 1.0e-4;
constexpr std::uint64_t k_steps = 2U;
constexpr std::uint64_t k_derefine_steps = 3U;
constexpr std::uint64_t k_first_id = 9301U;
constexpr double k_rank_tolerance = 1.0e-8;  // G06

std::string configText(const std::string& name, int world_size, const std::string& backend,
                       const std::filesystem::path& table, bool lifecycle, bool derefine, bool mhd,
                       bool feedback_on) {
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
       "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
       "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
       "[cosmology]\nbox_size_x = "
    << k_roots * k_leaf << "\nbox_size_y = " << k_leaf << "\nbox_size_z = " << k_leaf
    << "\n\n[numerics]\ntime_begin_code = 0.0\ntime_end_code = 1.0\nmax_global_steps = "
    << (derefine ? k_derefine_steps : k_steps)
    << "\nhierarchical_max_rung = 0\nglobal_step_max_retries = 1\ntreepm_pm_grid_nx = 32\n"
       "treepm_pm_grid_ny = 32\ntreepm_pm_grid_nz = 32\ntreepm_asmth_cells = 0.5\ntreepm_rcut_cells = 1.5\n"
       "treepm_enable_window_deconvolution = false\ntreepm_update_cadence_steps = 1\n"
       "treepm_allow_diagnostic_naive_dft = true\ngravity_softening = 0.002 kpc\n";
  // Lifecycle case: the dense leaf is refined at the first step and patches
  // are rebalanced between ranks.
  if (lifecycle) {
    s << "amr_regrid_mode = automatic\namr_regrid_interval_steps = 1\namr_max_level = 1\n"
         "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = "
      << 1.5 * std::pow(k_leaf / k_side, 3.0) << "\namr_derefine_hysteresis = " << (derefine ? 0.12 : 0.01)
      << "\n";
  } else {
    s << "amr_regrid_mode = off\n";
  }
  s <<
       "\n[physics]\n"
    << (feedback_on
            // No cell reaches the threshold, so no star forms; the one star
            // particle of the initial state returns mass, metals and energy.
            ? "enable_star_formation = true\nsf_density_threshold_code = 1.0e30\nenable_stellar_evolution = true\n"
              "enable_feedback = true\nstellar_population_model = chabrier_reference_v1\n"
              "fb_supernova_model = mechanical_resolved_unresolved\n"
            : "enable_star_formation = false\nenable_stellar_evolution = false\nenable_feedback = false\n")
    <<
       "enable_black_hole_agn = false\nenable_tracers = false\nenable_cooling = true\n"
       "thermochemistry_backend = "
    << backend
    << "\nthermochemistry_allow_unqualified_rates = true\nuv_background_model = none\n"
       "metal_species_mode = core_elements\n";
  if (mhd) {
    s << "\n[mhd]\nenabled = true\nreference_profile = mhd_ref_nonideal_v01\nreconstruction = plm_mc\n\n"
       "[mhd_io]\ninitial_field_seed = uniform\ninitial_field_uniform_b_x_comoving = 0.125\noutput_face_flux = "
    << (lifecycle ? "true" : "false") << "\n\n[mhd_performance]\nactive_batch_target_patches = 1\n"
       "\n[mhd_nonideal]\nenabled = true\nohmic_enabled = true\ncoefficient_provider = table\n"
       "coefficient_table_path = "
    << table.string() << "\ncomposition_id = solar\ngrain_model_id = none\n";
  }
  s << "\n[output]\n";
  if (world_size > 1) s << cosmosim::test_support::k_multirank_snapshot_layout;
  s << "run_name = " << name
    << "\noutput_directory = out\noutput_stem = snapshot\nrestart_stem = restart\n"
       "snapshot_interval_steps = 1\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = "
    << world_size
    << "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
       "decomposition_runtime_rebalance_enabled = ";
  s << (lifecycle ? "true\ndecomposition_rebalance_imbalance_trigger = 1.0\n" : "false\n");
  return s.str();
}

int ownerOf(std::uint32_t root, int world_size) {
  if (world_size >= static_cast<int>(k_roots)) return static_cast<int>(root);
  return world_size == 2 ? (root == 0U ? 0 : 1) : 0;
}

// Every rank passes the same replicated state; startup keeps the owned leaves.
// Gives one row carbon and oxygen split over C+, CO and (when configured) the
// ion ladders, and dust, keeping the row's composition mass.
void addMetals(co::SimulationState& state, const ph::CompositionLayout& layout, std::size_t row,
               std::uint32_t root) {
  auto& sidecar = state.gas_composition;
  const double m = state.cells.mass_code[row];
  // A different metal and dust fraction on every leaf.
  const double z = root == 0U ? 0.02 : (root == 1U ? 0.004 : 0.012);
  const double dust = sidecar.descriptor().dust_lane_count > 0U ? 0.25 * z : 0.0;
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) sidecar.setValue(l, row, sidecar.value(l, row) * (1.0 - z - dust));
  const auto& elements = ph::chemicalElementTable();
  const double a_c = elements[static_cast<std::size_t>(ph::ChemicalElement::kC)].atomic_mass_amu;
  const double a_o = elements[static_cast<std::size_t>(ph::ChemicalElement::kO)].atomic_mass_amu;
  const double carbon = 0.3 * z * m;
  const double oxygen = 0.7 * z * m;
  sidecar.setValue(layout.elementLane(ph::ChemicalElement::kC), row, carbon);
  sidecar.setValue(layout.elementLane(ph::ChemicalElement::kO), row, oxygen);
  const auto species = [&](ph::ChemicalSpecies which, double nuclei) {
    sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(which)), row,
                     nuclei * ph::chemicalSpeciesInfo(which).mass_amu);
  };
  // A fifth of the carbon is in CO, half is singly ionized.
  species(ph::ChemicalSpecies::kCII, 0.5 * carbon / a_c);
  species(ph::ChemicalSpecies::kCO, 0.2 * carbon / a_c);
  if (sidecar.descriptor().ion_lane_count > 0U) {
    const ph::MetalIonElementSet ions = ph::MetalIonElementSet::parse("C,O");
    const std::size_t c0 = ions.stageOffset(ph::MetalIonElement::kC);
    const std::size_t o0 = ions.stageOffset(ph::MetalIonElement::kO);
    sidecar.setValue(layout.ionStageLane(c0), row, 0.3 * carbon);
    sidecar.setValue(layout.ionStageLane(c0 + 1U), row, 0.5 * carbon);
    const double oxygen_in_co = 0.2 * carbon / a_c * a_o;
    sidecar.setValue(layout.ionStageLane(o0), row, 0.6 * (oxygen - oxygen_in_co));
    sidecar.setValue(layout.ionStageLane(o0 + 1U), row, 0.4 * (oxygen - oxygen_in_co));
  }
  if (dust > 0.0) {
    sidecar.setValue(layout.dustLane(0), row, 0.6 * dust * m);
    sidecar.setValue(layout.dustLane(1), row, 0.4 * dust * m);
  }
  state.gas_cells.metal_mass_code[row] = (z + dust) * m;
}

// Synthetic C and O ladder rates (test values, not atomic data).
std::string ladderTable() {
  std::string text = "schema chui_metal_ion_rates_v1\nprovenance synthetic B9 test fixture (not physical data)\n"
                     "license test-only\nverification unverified\ntemperature_grid_log10_k 2 1 9\n";
  for (const auto& [symbol, z] : {std::pair<const char*, int>{"C", 6}, std::pair<const char*, int>{"O", 8}}) {
    for (int k = 0; k <= z; ++k) {
      const std::string stage = std::string(symbol) + " " + std::to_string(k);
      text += "rate " + stage + " collisional_ionization " + (k == z ? "-inf -inf" : "-18 -18") + "\n";
      text += "rate " + stage + " recombination " + (k == 0 ? "-inf -inf" : "-18 -18") + "\n";
      text += "rate " + stage + " cooling -35 -35\n";
    }
  }
  text += "energy_convention collisional_ionization_work_in_cooling\n";
  for (const auto& [symbol, z] : {std::pair<const char*, int>{"C", 6}, std::pair<const char*, int>{"O", 8}}) {
    for (int k = 0; k < z; ++k) {
      text += "ionization_potential " + std::string(symbol) + " " + std::to_string(k) + " " +
              std::to_string(10 * (k + 1)) + "\n";
    }
  }
  return text;
}

// Row order of a leaf: x fastest, or z fastest (the same cells and values).
struct InitialOptions {
  bool refine_last = false;
  bool z_fastest = false;
  double density_scale = 1.0;
  bool star = false;  // one 1 Msun star particle (so that its supernova share suits the thin gas), 5 Myr old, in leaf 1
};

co::SimulationState initialState(const co::SimulationConfig& config, int world_size, const InitialOptions& make) {
  std::vector<std::uint32_t> mine{0U, 1U, 2U};
  co::SimulationState state;
  state.resizeCells(mine.size() * k_cells);
  state.resizePatches(mine.size());
  const double dx = k_leaf / k_side;
  std::vector<co::GasCellIdentityRecord> ids;
  for (std::size_t p = 0; p < mine.size(); ++p) {
    const std::uint32_t root = mine[p];
    state.patches.patch_id[p] = 9101U + root;
    state.patches.first_cell[p] = static_cast<std::uint32_t>(p * k_cells);
    state.patches.cell_count[p] = k_cells;
    state.patches.owning_rank[p] = static_cast<std::uint32_t>(ownerOf(root, world_size));
    state.patches.origin_x_comoving[p] = root * k_leaf;
    state.patches.extent_x_comoving[p] = k_leaf;
    state.patches.extent_y_comoving[p] = k_leaf;
    state.patches.extent_z_comoving[p] = k_leaf;
    state.patches.cell_dim_x[p] = k_side;
    state.patches.cell_dim_y[p] = k_side;
    state.patches.cell_dim_z[p] = k_side;
    for (std::uint32_t c = 0; c < k_cells; ++c) {
      const std::size_t row = p * k_cells + c;
      const std::uint32_t slow = c / (k_side * k_side);
      const std::uint32_t mid = (c / k_side) % k_side;
      const std::uint32_t fast = c % k_side;
      const std::uint32_t ix = make.z_fastest ? slow : fast;
      const std::uint32_t iz = make.z_fastest ? fast : slow;
      // The ID follows the position, so both row orders compare cell by cell.
      const std::uint64_t id = k_first_id + root * k_cells + ix + k_side * (mid + k_side * iz);
      state.cells.center_x_comoving[row] = root * k_leaf + (ix + 0.5) * dx;
      state.cells.center_y_comoving[row] = (mid + 0.5) * dx;
      state.cells.center_z_comoving[row] = (iz + 0.5) * dx;
      // Leaf 0 is denser, so that the lifecycle case refines it alone.
      // With a star, a dense cloud surrounds it, so that the supernova's
      // momentum stays slow and its work is visible in the gas energy.
      const double rx = state.cells.center_x_comoving[row] - 1.5 * k_leaf;
      const double ry = state.cells.center_y_comoving[row] - 0.5 * k_leaf;
      const double rz = state.cells.center_z_comoving[row] - 0.5 * k_leaf;
      const bool cloud = make.star && rx * rx + ry * ry + rz * rz < 0.01 * k_leaf * k_leaf;
      const double density = (root == 0U ? 2.0 : 1.0) * make.density_scale * (cloud ? 1.0e5 : 1.0);
      state.cells.mass_code[row] = density * dx * dx * dx;
      state.cells.patch_index[row] = static_cast<std::uint32_t>(p);
      state.gas_cells.gas_cell_id[row] = id;
      state.gas_cells.density_code[row] = density;
      state.gas_cells.pressure_code[row] = 200.0 * density / (root == 0U ? 2.0 : 1.0);
      state.gas_cells.internal_energy_code[row] = 300.0;
      state.gas_cells.velocity_x_peculiar[row] = 0.4;
      state.gas_cells.sound_speed_code[row] = std::sqrt(200.0 * 5.0 / 3.0);
      ids.push_back({.gas_cell_id = id, .parent_particle_id = std::nullopt, .owning_patch_id = 9101U + root,
                     .local_cell_row = static_cast<std::uint32_t>(row)});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  const ph::CompositionLayout layout =
      ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(config.physics));
  ph::enableGasComposition(state, layout, {});
  auto& sidecar = state.gas_composition;
  const bool metals = config.physics.thermochemistry_backend == co::ThermochemistryBackendMode::kFixedDetailed &&
      (config.physics.dust_model != co::DustModelConfig::kNone ||
       config.physics.chemistry_metal_ion_elements != "none");
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) sidecar.setValue(l, row, 0.0);
    const std::uint32_t root = mine[row / k_cells];
    const double m = state.cells.mass_code[row];
    // Leaf 0 ionized and hydrogen-rich, leaf 1 neutral and helium-rich, leaf 2 between.
    const double hii = root == 0U ? 0.70 : (root == 1U ? 0.05 : 0.40);
    const double hi = root == 0U ? 0.02 : (root == 1U ? 0.25 : 0.20);
    const double heiii = root == 0U ? 0.28 : (root == 1U ? 0.0 : 0.10);
    const double hei = root == 0U ? 0.0 : (root == 1U ? 0.70 : 0.30);
    if (sidecar.descriptor().species_lane_count > 0U) {
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHII)), row, hii * m);
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHI)), row, hi * m);
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHeIII)), row, heiii * m);
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHeI)), row, hei * m);
    }
    sidecar.setValue(layout.elementLane(ph::ChemicalElement::kH), row, (hii + hi) * m);
    sidecar.setValue(layout.elementLane(ph::ChemicalElement::kHe), row, (heiii + hei) * m);
    sidecar.mean_molecular_weight[row] = std::numeric_limits<double>::quiet_NaN();
    if (metals) addMetals(state, layout, row, root);
  }
  if (make.star && ownerOf(1U, world_size) >= 0) {
    state.resizeParticles(1U);
    state.particles.position_x_comoving[0] = 1.5 * k_leaf;
    state.particles.position_y_comoving[0] = 0.5 * k_leaf;
    state.particles.position_z_comoving[0] = 0.5 * k_leaf;
    state.particles.mass_code[0] = 2.0e4;  // large enough to draw supernova events in this window
    state.particle_sidecar.particle_id[0] = 1U;
    state.particle_sidecar.sfc_key[0] = 1U;
    state.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(co::ParticleSpecies::kStar);
    state.particle_sidecar.owning_rank[0] = static_cast<std::uint32_t>(ownerOf(1U, world_size));
    state.species.count_by_species.fill(0);
    state.species.count_by_species[static_cast<std::size_t>(co::ParticleSpecies::kStar)] = 1;
    state.star_particles.resize(1U);
    state.star_particles.particle_index[0] = 0U;
    state.star_particles.formation_scale_factor[0] = 1.0;
    state.star_particles.birth_mass_code[0] = 2.0e4;
    state.star_particles.metallicity_mass_fraction[0] = 0.01;
    state.star_particles.birth_key[0] = 1U;
    state.star_particles.stellar_age_years_last[0] = 5.0e6;
    state.rebuildSpeciesIndex();
  }
  if (make.refine_last) {
    // The thinnest leaf starts refined, so that the derefine pass merges it.
    co::MemoryGovernor governor;
    governor.setBaselineOwnedBytes(co::memoryReportBaselineOwnedBytes(co::collectSimulationMemoryReport(state)));
    cosmosim::amr::ProductionAmrHydroOptions options;
    options.regrid_memory_governor = &governor;
    (void)cosmosim::amr::refineProductionPatchInSimulationState(
        state, cosmosim::amr::patchDescriptorFromStateRow(state, 2U), options);
  }
  return state;
}

using ReadBack = std::pair<cosmosim::io::RestartReadResult, co::SimulationState>;

void requireSame(const ReadBack& a, const ReadBack& b, const char* what, bool face_roundoff) {
  std::fprintf(stderr, "compare %s: step %llu/%llu time %.17g/%.17g\n", what,
               static_cast<unsigned long long>(a.first.integrator_state.step_index),
               static_cast<unsigned long long>(b.first.integrator_state.step_index),
               a.first.integrator_state.current_time_code, b.first.integrator_state.current_time_code);
  const co::SimulationState& s = a.second;
  const co::SimulationState& t = b.second;
  CHUI_REQUIRE(a.first.integrator_state.step_index == b.first.integrator_state.step_index);
  CHUI_REQUIRE(a.first.integrator_state.current_time_code == b.first.integrator_state.current_time_code);
  CHUI_REQUIRE(s.cells.size() == t.cells.size());
  fx::Snapshot x = fx::snapshot(s);
  fx::Snapshot y = fx::snapshot(t);
  if (face_roundoff) {
    // With refinement and migration the face fluxes that are zero analytically
    // carry different round-off, so they are compared on the scale of the
    // whole field (G06 restart tolerance); every gas field stays bitwise.
    double scale = 0.0;
    for (const double v : x.fx) scale = std::max(scale, std::abs(v));
    double worst = 0.0;
    // Item 4: compare each face, not sums, and report what differs.
    char component = 'x';
    for (const auto member : {&fx::Snapshot::fx, &fx::Snapshot::fy, &fx::Snapshot::fz}) {
      CHUI_REQUIRE((x.*member).size() == (y.*member).size());
      std::size_t differing = 0U;
      std::size_t at = 0U;
      double component_worst = 0.0;
      double component_scale = 0.0;
      for (std::size_t i = 0; i < (x.*member).size(); ++i) {
        const double difference = std::abs((x.*member)[i] - (y.*member)[i]);
        worst = std::max(worst, difference);
        component_scale = std::max(component_scale, std::abs((x.*member)[i]));
        if (difference != 0.0) ++differing;
        if (difference > component_worst) {
          component_worst = difference;
          at = i;
        }
      }
      if (differing != 0U) {
        std::fprintf(stderr, "%s face %c: %zu of %zu differ, worst %.3e at face %zu (value %.17g, field scale %.3e)\n",
                     what, component, differing, (x.*member).size(), component_worst, at, (x.*member)[at],
                     component_scale);
      }
      ++component;
      (x.*member).clear();
      (y.*member).clear();
    }
    CHUI_REQUIRE(worst <= 1.0e-10 * scale);
  }
  CHUI_REQUIRE(fx::sameSnapshot(x, y));
}

// Fields of every cell of the run, ordered by gas cell ID, followed by the
// sum and sum of squares of each face-flux component.
std::vector<double> gatherResult(const co::SimulationState& state, std::size_t lanes) {
  const std::size_t fields = 4U + lanes;
  const std::size_t total = static_cast<std::size_t>(k_roots) * k_cells;
  std::vector<double> out(total * fields + 6U, 0.0);
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    double* v = &out[(state.gas_cells.gas_cell_id[row] - k_first_id) * fields];
    v[0] = state.cells.mass_code[row];
    v[1] = state.gas_cells.velocity_x_peculiar[row];
    v[2] = state.gas_cells.internal_energy_code[row];
    const double mu = state.gas_composition.mean_molecular_weight[row];
    v[3] = std::isfinite(mu) ? mu : 0.0;
    for (std::size_t l = 0; l < lanes; ++l) v[4U + l] = state.gas_composition.value(l, row);
  }
  const auto face = [&](const auto& flux, std::size_t at) {
    for (const double value : flux) {
      out[total * fields + at] += value;
      out[total * fields + at + 1U] += value * value;
    }
  };
  face(state.magnetic_faces.face_flux_x_comoving, 0U);
  face(state.magnetic_faces.face_flux_y_comoving, 2U);
  face(state.magnetic_faces.face_flux_z_comoving, 4U);
  MPI_Allreduce(MPI_IN_PLACE, out.data(), static_cast<int>(out.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return out;
}

// Global totals, which do not depend on the IDs a regrid hands out: cells,
// mass, internal energy and every composition lane.
std::vector<double> gatherIntegrals(const co::SimulationState& state, std::size_t lanes) {
  std::vector<double> out(3U + lanes, 0.0);
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    out[0] += 1.0;
    out[1] += state.cells.mass_code[row];
    out[2] += state.cells.mass_code[row] * state.gas_cells.internal_energy_code[row];
    for (std::size_t l = 0; l < lanes; ++l) out[3U + l] += state.gas_composition.value(l, row);
  }
  MPI_Allreduce(MPI_IN_PLACE, out.data(), static_cast<int>(out.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  CHUI_REQUIRE(out[0] > static_cast<double>(k_roots * k_cells));  // the dense leaf was refined
  return out;
}

// Largest difference relative to the scale of each of `fields` interleaved
// columns; with one column, every entry is scaled by itself.
double worstRelative(const std::vector<double>& result, const std::vector<double>& expected, std::size_t fields) {
  double worst = 0.0;
  if (fields == 1U) {
    for (std::size_t i = 0; i < result.size(); ++i) {
      const double s = std::abs(expected[i]);
      const double difference = std::abs(result[i] - expected[i]);
      worst = std::max(worst, s > 0.0 ? difference / s : difference);
    }
    return worst;
  }
  // Scale per field, so a lane that is zero everywhere stays exact.
  std::vector<double> scale(fields, 0.0);
  const std::size_t cells = static_cast<std::size_t>(k_roots) * k_cells;
  for (std::size_t i = 0; i < cells * fields; ++i) {
    scale[i % fields] = std::max(scale[i % fields], std::abs(expected[i]));
  }
  for (std::size_t i = 0; i < cells * fields; ++i) {
    const double s = scale[i % fields];
    const double difference = std::abs(result[i] - expected[i]);
    worst = std::max(worst, s > 0.0 ? difference / s : difference);
  }
  // Shared faces appear once per owning leaf at every rank count.
  for (std::size_t i = cells * fields; i < result.size(); ++i) {
    const double s = std::max(std::abs(expected[i]), 1.0);
    worst = std::max(worst, std::abs(result[i] - expected[i]) / s);
  }
  return worst;
}

void requireValidRows(const co::SimulationState& state, const co::SimulationConfig& config) {
  const ph::CompositionParticleClosure closure = ph::CompositionParticleClosure::makeFromConfig(config.physics);
  const auto& sidecar = state.gas_composition;
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    const double mass = state.cells.mass_code[row];
    CHUI_REQUIRE(std::abs(fx::compositionMass(sidecar, row) - mass) <= ph::k_composition_reconcile_tolerance * mass);
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) CHUI_REQUIRE(sidecar.value(l, row) >= 0.0);
    const double mu = sidecar.mean_molecular_weight[row];
    // equilibrium_primordial keeps no species, so its committed cache stays unknown.
    if (closure.kind() == ph::CompositionParticleClosureKind::kUnsupported) continue;
    CHUI_REQUIRE(std::isfinite(mu) && mu > 0.0);
    if (closure.kind() == ph::CompositionParticleClosureKind::kStoredSpecies) {
      const ph::CompositionParticleSample sample = closure.sample(sidecar, row);
      CHUI_REQUIRE(sample.valid);
      CHUI_REQUIRE(std::abs(mu - sample.composition_mass_code / sample.particle_content_code) <= 1.0e-13 * mu);
    }
  }
}

// Global gas mass and H and He element masses of one checkpoint. Open
// boundaries: leaf 0 feeds mass in through x = 0 and leaf 2 lets it out, so
// the totals change by the boundary flux of the two untouched end states.
std::array<double, 3> elementTotals(const co::SimulationState& state, const ph::CompositionLayout& layout) {
  std::array<double, 3> out{};
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    out[0] += state.cells.mass_code[row];
    out[1] += state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kH), row);
    out[2] += state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kHe), row);
  }
  MPI_Allreduce(MPI_IN_PLACE, out.data(), 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return out;
}

std::uint64_t globalPatches(const co::SimulationState& state, int rank) {
  std::uint64_t n = 0U;
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (state.patches.owning_rank[p] == static_cast<std::uint32_t>(rank)) ++n;
  }
  MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  return n;
}

// The field is uniform along x and nothing bends it (v is parallel to B), so
// every face keeps B_x times its area, coarse or fine, and the others stay 0.
void requireUniformField(const co::SimulationState& state) {
  const double dx = k_leaf / k_side;
  const double coarse = 0.125 * dx * dx;
  for (const double flux : state.magnetic_faces.face_flux_x_comoving) {
    CHUI_REQUIRE(std::abs(flux - coarse) <= 1.0e-9 * coarse || std::abs(flux - 0.25 * coarse) <= 1.0e-9 * coarse);
  }
  for (const double flux : state.magnetic_faces.face_flux_y_comoving) CHUI_REQUIRE(std::abs(flux) <= 1.0e-9 * coarse);
  for (const double flux : state.magnetic_faces.face_flux_z_comoving) CHUI_REQUIRE(std::abs(flux) <= 1.0e-9 * coarse);
}

}  // namespace

// argv[1]: case name; argv[2]: directory for the one-rank reference file.
// argv[3], if given: only write the deck, a straight two-step run and a one-step
// checkpoint there, for test_mhd_composition_command_resume.py.
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  try {
    const std::string name = argc > 1 ? argv[1] : "hybrid";
    const std::filesystem::path reference_dir = argc > 2 ? argv[2] : ".";
    std::string backend = "fixed_hybrid";
    if (name == "adaptive") backend = "fixed_detailed\nchemistry_adaptive_selection = local_v1";
    if (name == "detailed") backend = "fixed_detailed";
    // Molecules (CO, C+), dust and the C and O ion ladders.
    if (name == "dust") backend = "fixed_detailed\ndust_model = two_reservoir_v1";
    if (name == "equilibrium") backend = "equilibrium_primordial";
    // "derefine": step 1 splits the dense leaf, step 2 merges the refined thin
    // leaf, step 3 advances on the new layout. "derefine_hydro": MHD off.
    // With MHD the run is split so each part fits the test limit in a debug
    // build: "derefine" (budgets and rank agreement), "derefine_restart" and
    // "derefine_retry". "derefine_hydro" does all three.
    const bool restart_only = name == "derefine_restart";
    const bool retry_only = name == "derefine_retry";
    const bool budgets_only = name == "derefine";
    const bool derefine = budgets_only || restart_only || retry_only || name == "derefine_hydro";
    const bool mhd = name != "derefine_hydro";
    // "zfast": the hybrid case with z-fastest rows, compared against the
    // x-fastest one-rank result. "feedback": a supernova in magnetized gas.
    const bool z_fastest = name == "zfast";
    const bool feedback = name == "feedback";
    const bool lifecycle = name == "lifecycle" || derefine;
    const std::uint64_t steps = derefine ? k_derefine_steps : k_steps;
    // Magnetized derefinement on several ranks exceeds the MP02 per-cell limit
    // on 16^3 leaves, so only MHD off uses them there. Feedback uses 16^3 to
    // stay inside the test limit in a debug build.
    if ((derefine && !mhd) || feedback) {
      k_side = 16U;
      k_cells = k_side * k_side * k_side;
    }
    const auto workspace = cosmosim::test_support::createMpiSharedWorkspace("mhd_composition_chemistry_" + name);
    const std::filesystem::path root = workspace.root();
    if (name == "ladder") {
      const std::filesystem::path rates = root / "ladder_rates.txt";
      if (rank == 0) std::ofstream(rates) << ladderTable();
      backend = "fixed_detailed\ndust_model = two_reservoir_v1\nchemistry_metal_ion_elements = C,O\n"
                "metal_ion_rate_table_path = " + rates.string() + "\n"
                "metal_ion_rate_table_sha256 = " + (MPI_Barrier(MPI_COMM_WORLD), ph::sha256FileHex(rates.string()));
    }
    const co::UnitSystem units = co::makeUnitSystem("kpc", "msun", "km_s");
    const fx::TableSpec table = fx::writeTable(
        units, 5.0e-5,
        "chui_b3_table_" + name + "_np" + std::to_string(world_size) + "_rank" + std::to_string(rank), 0.3, 4.0, 3.5,
        0.0, 0.0, feedback ? 9.0 : 1.0);
    // Every rank reads the table named in the shared configuration.
    const std::filesystem::path shared_table = root / "table.h5";
    if (rank == 0) std::filesystem::copy_file(table.path, shared_table);
    MPI_Barrier(MPI_COMM_WORLD);

    const auto load = [&](const std::string& run) {
      return co::loadFrozenConfigFromString(configText(run, world_size, backend, shared_table, lifecycle, derefine, mhd, feedback), run);
    };
    const auto frozen = load("clean");
    const co::SimulationState initial = initialState(frozen.config, world_size,
                                                      {.refine_last = derefine,
                                                       .z_fastest = z_fastest,
                                                       .density_scale = feedback ? 1.0e3 : 1.0,
                                                       .star = feedback});
    if (argc > 3) {
      const std::filesystem::path export_dir = argv[3];
      if (rank == 0) {
        std::filesystem::copy_file(table.path, export_dir / "table.h5");
        std::ofstream(export_dir / "deck.param.txt")
            << configText("resume", world_size, backend, export_dir / "table.h5", lifecycle, derefine, mhd, feedback);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      // The deck's own time step, as the command takes it.
      const wf::ReferenceWorkflowRunner exported(co::loadFrozenConfigFromFile(export_dir / "deck.param.txt", {}));
      for (const auto& [directory, count] : {std::pair{"straight", steps}, std::pair{"opening", steps - 1U}}) {
        wf::ReferenceWorkflowOptions options{.initial_state_override = &initial, .max_steps_override = count};
        options.write_outputs = true;
        static_cast<void>(exported.run(export_dir / directory, options));
      }
      std::filesystem::remove(table.path);
      MPI_Barrier(MPI_COMM_WORLD);
      MPI_Finalize();
      return 0;
    }
    const wf::ReferenceWorkflowRunner runner(frozen);
    // A checkpoint keeps the composition in its module block; restore it as a
    // resumed run does and re-derive the mean molecular weight cache.
    const auto read = [&](const wf::ReferenceWorkflowReport& report) {
      auto result = cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
      co::SimulationState state = result.state;
      if (state.cells.size() > 0U) {
        (void)ph::ensureGasCompositionInitialized(state, frozen.config.physics, nullptr);
        (void)ph::CompositionParticleClosure::makeFromConfig(frozen.config.physics)
            .refreshMeanMolecularWeight(state.gas_composition);
      }
      return std::pair{std::move(result), std::move(state)};
    };
    const auto run = [&](const std::string& directory, wf::ReferenceWorkflowOptions options) {
      options.dt_time_code = k_dt;
      options.write_outputs = true;
      return read(runner.run(root / directory, options));
    };

    wf::ReferenceWorkflowOptions clean_options{.initial_state_override = &initial, .max_steps_override = steps};
    clean_options.dt_time_code = k_dt;
    clean_options.write_outputs = true;
    std::filesystem::path clean_path;
    ReadBack clean;
    if (!retry_only) {
      const auto clean_report = runner.run(root / "clean", clean_options);
      clean_path = clean_report.restart_path;
      clean = read(clean_report);
      requireValidRows(clean.second, frozen.config);
    }

    ReadBack opening;
    std::filesystem::path opening_path;
    if (!budgets_only) {
      wf::ReferenceWorkflowOptions options{.initial_state_override = &initial, .max_steps_override = steps - 1U};
      options.dt_time_code = k_dt;
      options.write_outputs = true;
      const auto report = runner.run(root / "opening", options);
      opening_path = report.restart_path;
      opening = read(report);
    }
    if (!budgets_only && !retry_only) {
      const auto resumed = run("resumed", {.restart_state_override = &opening.first, .max_steps_override = 1U});
      requireSame(resumed, clean, "restart continuation", lifecycle);
      // The same continuation read from disk, as `chui --resume` does it.
      if (name == "hybrid" || lifecycle) {
        std::filesystem::path checkpoint = opening_path;
        if (world_size > 1) {
          // The run publishes one marker per step, and directory order is
          // unspecified: take the marker of the step the opening run returned
          // (restart_<step>_rank<r>.hdf5 -> restart_<step>.complete).
          const std::string member = opening_path.stem().string();
          const std::string marker = member.substr(0, member.rfind("_rank")) + ".complete";
          checkpoint.clear();
          for (const auto& entry : std::filesystem::recursive_directory_iterator(root / "opening")) {
            if (entry.path().filename() == marker) checkpoint = entry.path();
          }
          CHUI_REQUIRE(!checkpoint.empty());
        }
        const auto from_disk = run("resumed_disk", {.resume_checkpoint_path = checkpoint, .max_steps_override = 1U});
        requireSame(from_disk, clean, "resume from disk", lifecycle);
      }
    }

    // The last rank (without gas on four) rejects the last step once; the retry
    // runs at half the interval and must equal a clean half step.
    if (!budgets_only && !restart_only) {
      const auto retried = run("retried", {.initial_state_override = &initial,
                                           .max_steps_override = steps,
                                           .global_step_test_reject_point =
                                               wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf,
                                           .global_step_test_reject_step = steps - 1U,
                                           .global_step_test_reject_rank = world_size - 1});
      wf::ReferenceWorkflowOptions half{.restart_state_override = &opening.first, .max_steps_override = 1U};
      half.dt_time_code = 0.5 * k_dt;
      half.write_outputs = true;
      const auto half_report = runner.run(root / "half", half);
      requireSame(retried, read(half_report), "retried step", lifecycle);
    }

    if (restart_only || retry_only) {
      std::filesystem::remove(table.path);
      MPI_Barrier(MPI_COMM_WORLD);
      MPI_Finalize();
      return 0;
    }

    if (name == "dust" || name == "ladder") {
      // Element by element, gas plus dust, against the open x boundaries: the
      // leaf 0 state (rho = 2) flows in and the leaf 2 state (rho = 1) flows
      // out at v_x = 0.4 through a unit face. Sputtering moves mass between a
      // dust lane and its elements, and chemistry moves it between species.
      // The initial state holds every leaf, also on a rank that owns none.
      const auto& d = initial.gas_composition.descriptor();
      CHUI_REQUIRE(d.element_lane_count == ph::k_chemical_element_count && d.dust_lane_count == 2U);
      const auto element = [&](ph::ChemicalElement e) {
        return d.element_lane_begin + static_cast<std::uint32_t>(e);
      };
      using E = ph::ChemicalElement;
      // Dust lanes: silicate (MgFeSiO4), then carbonaceous.
      const std::vector<std::vector<std::uint32_t>> groups{
          {element(E::kH)}, {element(E::kHe)}, {element(E::kC), d.dust_lane_begin + 1U},
          {element(E::kN)}, {element(E::kNe)}, {element(E::kS)}, {element(E::kCa)},
          {element(E::kO), element(E::kMg), element(E::kSi), element(E::kFe), d.dust_lane_begin}};
      std::vector<double> totals(groups.size(), 0.0);
      for (std::size_t i = 0; i < groups.size(); ++i) {
        for (const std::uint32_t lane : groups[i]) {
          for (std::size_t row = 0; row < clean.second.cells.size(); ++row) {
            totals[i] += clean.second.gas_composition.value(lane, row);
          }
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, totals.data(), static_cast<int>(totals.size()), MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      double worst = 0.0;
      for (std::size_t i = 0; i < groups.size(); ++i) {
        double start = 0.0;
        double inflow = 0.0;
        double outflow = 0.0;
        for (const std::uint32_t lane : groups[i]) {
          for (std::size_t row = 0; row < initial.cells.size(); ++row) {
            start += initial.gas_composition.value(lane, row);
          }
          inflow += initial.gas_composition.value(lane, 0U) / initial.cells.mass_code[0];
          const std::size_t last = 2U * k_cells;
          outflow += initial.gas_composition.value(lane, last) / initial.cells.mass_code[last];
        }
        const double expected = start + static_cast<double>(steps) * 0.4 * k_dt * (2.0 * inflow - 1.0 * outflow);
        if (expected == 0.0) {
          CHUI_REQUIRE(totals[i] == 0.0);
          continue;
        }
        worst = std::max(worst, std::abs(totals[i] - expected) / expected);
      }
      if (rank == 0) std::printf("%s np=%d: worst element budget error %.3e\n", name.c_str(), world_size, worst);
      CHUI_REQUIRE(worst <= 1.0e-10);
    }

    if (derefine) {
      const auto layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(frozen.config.physics));
      // Leaf 0 (rho = 2, X = 0.72) flows in, leaf 2 (rho = 1, X = 0.60) flows out.
      const std::array<double, 3> per_step{(2.0 - 1.0) * 0.4 * k_dt, (2.0 * 0.72 - 0.60) * 0.4 * k_dt,
                                           (2.0 * 0.28 - 0.40) * 0.4 * k_dt};
      const std::array<double, 3> at_start{4.0, 2.0 * 0.72 + 0.30 + 0.60, 2.0 * 0.28 + 0.70 + 0.40};
      // 3 roots with the last refined (10 leaves) -> leaf 0 split (17) -> the last merged (10).
      const std::array<std::uint64_t, 3> patches{17U, 10U, 10U};
      // The clean run leaves one checkpoint per step, numbered after "restart_".
      const auto checkpoint = [&](std::uint64_t step) {
        std::string file = clean_path.filename().string();
        const std::size_t begin = file.find('_') + 1U;
        const std::size_t end = file.find_first_not_of("0123456789", begin);
        std::string digits = std::to_string(step);
        CHUI_REQUIRE(begin > 0U && end != std::string::npos && digits.size() <= end - begin);
        digits.insert(0U, end - begin - digits.size(), '0');
        file.replace(begin, end - begin, digits);
        wf::ReferenceWorkflowReport at;
        at.restart_path = clean_path.parent_path() / file;
        return read(at);
      };
      for (std::uint64_t n = 1U; n <= steps; ++n) {
        const ReadBack at = checkpoint(n);
        requireValidRows(at.second, frozen.config);
        if (mhd) requireUniformField(at.second);
        CHUI_REQUIRE(globalPatches(at.second, rank) == patches[n - 1U]);
        const std::array<double, 3> totals = elementTotals(at.second, layout);
        for (std::size_t i = 0; i < totals.size(); ++i) {
          const double expected = at_start[i] + static_cast<double>(n) * per_step[i];
          if (rank == 0) std::printf("%s step %llu budget %zu: %.17g expected %.17g\n", name.c_str(),
                                     static_cast<unsigned long long>(n), i, totals[i], expected);
          CHUI_REQUIRE(std::abs(totals[i] - expected) <= 1.0e-10 * expected);
        }
      }
    }

    if (feedback) {
      // The same run with the star inert. Every gram and every element the gas
      // gains must be what the star lost, deposited once; the retried and
      // restarted runs above already equal their clean runs bit for bit.
      const auto quiet_config = co::loadFrozenConfigFromString(
          configText("quiet", world_size, backend, shared_table, false, false, mhd, false), "quiet");
      wf::ReferenceWorkflowOptions options{.initial_state_override = &initial, .max_steps_override = steps};
      options.dt_time_code = k_dt;
      options.write_outputs = true;
      const ReadBack quiet = read(wf::ReferenceWorkflowRunner(quiet_config).run(root / "quiet", options));
      const auto layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(frozen.config.physics));
      // gas mass, star mass, gas thermal + kinetic energy, H, He, metals.
      const auto totals = [&](const co::SimulationState& state) {
        std::array<double, 6> out{};
        for (std::size_t row = 0; row < state.cells.size(); ++row) {
          const double m = state.cells.mass_code[row];
          const double v = state.gas_cells.velocity_x_peculiar[row];
          const double vy = state.gas_cells.velocity_y_peculiar[row];
          const double vz = state.gas_cells.velocity_z_peculiar[row];
          out[0] += m;
          out[2] += m * (state.gas_cells.internal_energy_code[row] + 0.5 * (v * v + vy * vy + vz * vz));
          out[3] += state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kH), row);
          out[4] += state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kHe), row);
        }
        for (std::size_t p = 0; p < state.particles.size(); ++p) out[1] += state.particles.mass_code[p];
        out[5] = out[0] - out[3] - out[4];
        MPI_Allreduce(MPI_IN_PLACE, out.data(), static_cast<int>(out.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return out;
      };
      const auto on = totals(clean.second);
      const auto off = totals(quiet.second);
      const double returned = off[1] - on[1];
      if (rank == 0) {
        std::printf("feedback np=%d returned %.17g gas gain %.17g H %.6g He %.6g metals %.6g energy gain %.6g\n",
                    world_size, returned, on[0] - off[0], on[3] - off[3], on[4] - off[4], on[5] - off[5],
                    on[2] - off[2]);
      }
      CHUI_REQUIRE(returned > 1.0e-6);
      CHUI_REQUIRE(std::abs((on[0] + on[1]) - (off[0] + off[1])) <= 1.0e-12 * off[0]);
      CHUI_REQUIRE(on[3] > off[3] && on[4] > off[4] && on[5] - off[5] > 0.0);
      // Element by element: what the lanes gain is what the star returned.
      const auto& d = initial.gas_composition.descriptor();
      std::vector<double> gain(d.element_lane_count + d.dust_lane_count, 0.0);
      for (std::size_t i = 0; i < gain.size(); ++i) {
        const std::uint32_t lane = i < d.element_lane_count
            ? d.element_lane_begin + static_cast<std::uint32_t>(i)
            : d.dust_lane_begin + static_cast<std::uint32_t>(i - d.element_lane_count);
        for (std::size_t row = 0; row < clean.second.cells.size(); ++row) {
          gain[i] += clean.second.gas_composition.value(lane, row);
        }
        for (std::size_t row = 0; row < quiet.second.cells.size(); ++row) {
          gain[i] -= quiet.second.gas_composition.value(lane, row);
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, gain.data(), static_cast<int>(gain.size()), MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      double lanes_gain = 0.0;
      for (const double g : gain) {
        CHUI_REQUIRE(g >= -1.0e-9 * returned);
        lanes_gain += g;
      }
      CHUI_REQUIRE(std::abs(lanes_gain - returned) <= 1.0e-9 * returned);
      if (rank == 0) std::printf("feedback gas energy on %.17g off %.17g\n", on[2], off[2]);
      CHUI_REQUIRE(on[2] > off[2] * (1.0 + 1.0e-9));
    }

    // A checkpoint written with another coefficient table is refused.
    if (name == "hybrid") {
      if (rank == 0) {
        std::filesystem::remove(shared_table);
        const fx::TableSpec other = fx::writeTable(units, 1.0e-4, "chui_b3_table_other_np" +
                                                   std::to_string(world_size), 0.3, 4.0, 3.5);
        std::filesystem::copy_file(other.path, shared_table);
        std::filesystem::remove(other.path);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      bool refused = false;
      try {
        (void)run("other_table", {.restart_state_override = &opening.first, .max_steps_override = 1U});
      } catch (const std::exception& error) {
        std::fprintf(stderr, "[rank %d] other table: %s\n", rank, error.what());
        refused = true;
      }
      CHUI_REQUIRE(refused);
      MPI_Barrier(MPI_COMM_WORLD);
    }

    const std::size_t lanes = static_cast<std::size_t>(ph::CompositionLayout::make(
        ph::compositionLayoutRequestFromConfig(frozen.config.physics)).descriptor().lane_count);
    const std::vector<double> result = lifecycle ? gatherIntegrals(clean.second, lanes)
                                                 : gatherResult(clean.second, lanes);
    const std::size_t fields = 4U + lanes;
    if (!lifecycle) {
      // Composition crossed a shared face: leaf 1's first column is no longer pure.
      const auto layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(frozen.config.physics));
      const std::size_t hydrogen = layout.elementLane(ph::ChemicalElement::kH);
      const double fraction = result[k_cells * fields + 4U + hydrogen] / result[k_cells * fields];
      CHUI_REQUIRE(fraction > 0.30 + 1.0e-6);
    }

    const std::filesystem::path reference =
        reference_dir / ("chui_b3_reference_" + std::string(z_fastest ? "hybrid" : name) + ".bin");
    if (rank == 0) {
      if (world_size == 1 && !z_fastest) {
        std::ofstream out(reference, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(result.data()),
                  static_cast<std::streamsize>(result.size() * sizeof(double)));
        CHUI_REQUIRE(out.good());
      } else {
        std::vector<double> expected(result.size());
        std::ifstream in(reference, std::ios::binary);
        in.read(reinterpret_cast<char*>(expected.data()),
                static_cast<std::streamsize>(expected.size() * sizeof(double)));
        CHUI_REQUIRE(in.gcount() == static_cast<std::streamsize>(expected.size() * sizeof(double)));
        const double worst = lifecycle ? worstRelative(result, expected, 1U)
                                       : worstRelative(result, expected, fields);
        std::printf("%s np=%d: max relative difference from np=1: %.3e\n", name.c_str(), world_size, worst);
        std::fflush(stdout);
        CHUI_REQUIRE(worst <= k_rank_tolerance);
      }
    }
    std::filesystem::remove(table.path);
    MPI_Barrier(MPI_COMM_WORLD);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] %s\n", rank, error.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  MPI_Finalize();
  return 0;
}

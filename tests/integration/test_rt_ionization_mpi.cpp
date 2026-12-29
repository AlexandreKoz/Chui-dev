// Order C5: production paths of the joint hydrogen/helium ionization solve on
// 1, 2 and 4 ranks.
//  * a .param.txt run ionizing hot gas by collisions, direct and resumed,
//    with and without a regrid;
//  * the ionization front of a central source in a box split into eight
//    patches dealt to the ranks, against the analytic volume and against the
//    same box on one rank;
//  * an expanded box (a = 0.5) against the same proper state at a = 1, and an
//    interval across changing scale factor (its ledger gates must close).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace ph = cosmosim::physics;
namespace r = cosmosim::radiation;
namespace par = cosmosim::parallel;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

// Order C5: a production run with rt_opacity_model=photoionization. Static hot
// neutral gas (n_H ~ 1 cm^-3, 1e5 K) in one 4^3 patch ionizes by collisions;
// only the joint radiation solve may change H and He, and a resumed run must
// match a direct one.
void testIonizingWorkflow(int rank, int size, bool refine) {
#if COSMOSIM_ENABLE_HDF5
  constexpr std::uint32_t n = 4U;
  constexpr double L = 0.004;
  constexpr double rho = 3.25e7;  // msun / kpc^3
  const std::string tag = std::string(refine ? "regrid_np" : "np") + std::to_string(size);
  const std::string text =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[cosmology]\nbox_size_x = 0.004\nbox_size_y = 0.004\nbox_size_z = 0.004\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 8.0e-6\nmax_global_steps = 8\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 8\ntreepm_enable_window_deconvolution = false\n"
      "treepm_allow_diagnostic_naive_dft = true\ngravity_softening = 0.00001 kpc\n" +
      std::string(refine ? "amr_regrid_mode = automatic\namr_max_level = 1\namr_refine_jeans_cells = 0\n"
                           "amr_refine_cell_mass_code = 6.0e-3\n"
                         : "") +
      "\n[physics]\n" + std::string(refine ? "rt_c_fraction = 0.01\n" : "") +
      "enable_cooling = true\nthermochemistry_backend = fixed_hybrid\nmetal_species_mode = core_elements\nuv_background_model = none\n"
      "thermochemistry_allow_unqualified_rates = true\nrt_enabled = true\nrt_opacity_model = photoionization\n"
      "rt_spectrum_upper_edge_ev = 100\nrt_source_shape = blackbody_reference\n"
      "rt_allow_reference_models = true\nrt_boundary = periodic\n\n[output]\n"
      "run_name = c5_" + tag + "\nsnapshot_layout = sharded\noutput_directory = integration_outputs\n"
      "output_stem = snapshot\nrestart_stem = restart\nsnapshot_interval_steps = 0\n"
      "snapshot_interval_time_code = 2.0e-6\nwrite_restarts = true\n\n[parallel]\nmpi_ranks_expected = " +
      std::to_string(size) +
      "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
      "decomposition_runtime_rebalance_enabled = false\n";

  core::SimulationState state;  // replicated: the startup partition takes each rank's share
  {
    const std::size_t cells = n * n * n;
    state.resizeParticles(cells);
    state.resizeCells(cells);
    // Eight patches, so restart and regrid run with cells on every rank.
    state.resizePatches(8);
    const double dx = L / n;
    const std::size_t h = n / 2, pc = h * h * h;
    std::vector<core::GasCellIdentityRecord> identities;
    std::uint32_t i = 0;
    for (std::uint32_t p = 0; p < 8; ++p) {
      state.patches.patch_id[p] = 9101U + p;
      state.patches.first_cell[p] = i;
      state.patches.cell_count[p] = static_cast<std::uint32_t>(pc);
      state.patches.extent_x_comoving[p] = state.patches.extent_y_comoving[p] = state.patches.extent_z_comoving[p] = L / 2;
      state.patches.origin_x_comoving[p] = (p & 1) * L / 2;
      state.patches.origin_y_comoving[p] = ((p >> 1) & 1) * L / 2;
      state.patches.origin_z_comoving[p] = ((p >> 2) & 1) * L / 2;
      state.patches.cell_dim_x[p] = state.patches.cell_dim_y[p] = state.patches.cell_dim_z[p] = h;
      for (std::uint32_t c = 0; c < pc; ++c, ++i) {
        const std::array<double, 3> x{state.patches.origin_x_comoving[p] + (c % h + 0.5) * dx,
          state.patches.origin_y_comoving[p] + (c / h % h + 0.5) * dx, state.patches.origin_z_comoving[p] + (c / (h * h) + 0.5) * dx};
        state.particles.position_x_comoving[i] = state.cells.center_x_comoving[i] = x[0];
        state.particles.position_y_comoving[i] = state.cells.center_y_comoving[i] = x[1];
        state.particles.position_z_comoving[i] = state.cells.center_z_comoving[i] = x[2];
        state.particles.mass_code[i] = state.cells.mass_code[i] = rho * dx * dx * dx;
        state.particle_sidecar.particle_id[i] = state.particle_sidecar.sfc_key[i] = 9201U + i;
        state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
        state.cells.patch_index[i] = p;
        state.gas_cells.gas_cell_id[i] = 9301U + i;
        state.gas_cells.parent_particle_id[i] = 9201U + i;
        state.gas_cells.density_code[i] = rho;
        state.gas_cells.internal_energy_code[i] = 2.0e3;
        state.gas_cells.pressure_code[i] = rho * 2.0e3 * 2.0 / 3.0;
        state.gas_cells.temperature_code[i] = 1.0e5;
        state.gas_cells.sound_speed_code[i] = 47.0;
        identities.push_back({.gas_cell_id = 9301U + i, .parent_particle_id = 9201U + i, .owning_patch_id = 9101U + p,
                              .local_cell_row = i});
      }
    }
    state.species.count_by_species.fill(0);
    state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = cells;
    state.rebuildSpeciesIndex();
    state.replaceGasCellIdentityRecords(identities);
  }

  const auto frozen = core::loadFrozenConfigFromString(text, "c5_workflow");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::filesystem::path root = "integration_outputs/c5_" + tag;
  if (rank == 0) std::filesystem::remove_all(root);
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  cosmosim::workflows::ReferenceWorkflowOptions direct_options;
  direct_options.dt_time_code = 1.0e-6;
  direct_options.initial_state_override = &state;
  direct_options.max_steps_override = 5U;
  const auto direct = runner.run(root / "direct", direct_options);
  cosmosim::workflows::ReferenceWorkflowOptions first_options = direct_options;
  first_options.max_steps_override = 4U;
  const auto first = runner.run(root / "first", first_options);
  require(!first.restart_path.empty(), "c5: a checkpoint was written", rank);
  if (first.restart_path.empty()) return;
  const cosmosim::io::RestartReadResult checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  cosmosim::workflows::ReferenceWorkflowOptions resume_options;
  resume_options.dt_time_code = 1.0e-6;
  resume_options.restart_state_override = &checkpoint;
  resume_options.max_steps_override = 1U;
  const auto resumed = runner.run(root / "resumed", resume_options);
  require(direct.final_state_digest == resumed.final_state_digest, "c5: resumed state digest", rank);
  if (refine) {
    require(direct.global_cell_count == 8U * n * n * n,
            "c5: the ionizing run regridded, cells " + std::to_string(direct.global_cell_count), rank);
  }
  const auto& gas = checkpoint.state;
  require(gas.radiation.group_count == 3U || gas.cells.size() == 0U, "c5: radiation state is in the checkpoint", rank);
  if (gas.cells.size() > 0U) {
    const auto layout = cosmosim::physics::CompositionLayout::make(
        cosmosim::physics::compositionLayoutRequestFromConfig(frozen.config.physics));
    core::SimulationState restored = checkpoint.state;
    cosmosim::physics::restoreGasCompositionFromModuleSidecar(restored, layout);
    using Sp = cosmosim::physics::ChemicalSpecies;
    double x_min = 1.0;
    double x_max = 0.0;
    for (std::uint32_t row = 0; row < restored.cells.size(); ++row) {
      auto lane = [&](Sp sp) {
        return restored.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(sp)), row);
      };
      const double x = lane(Sp::kHII) / (lane(Sp::kHI) + lane(Sp::kHII));
      x_min = std::min(x_min, x);
      x_max = std::max(x_max, x);
    }
    std::cout << "c5 workflow " << tag << " rank " << rank << ": x_HII " << x_min << " to " << x_max
              << " at the checkpoint, " << restored.cells.size() << " cells on this rank, direct run "
              << direct.global_cell_count << "\n";
    // The gas cannot fully ionize: its thermal energy pays for the ionizations
    // and the line cooling. An independent 0D integration of the same hydrogen
    // and helium rates with 2e5 s steps gives x_HII = 0.405 after 1.23e11 s.
    if (refine) {
      // The refined run uses reduced light speed, hence hundredfold longer
      // implicit substeps: only the range and the uniformity are checked.
      require(x_min > 0.2 && x_max < 0.45 && x_max - x_min < 1.0e-6, "c5: regridded gas ionized evenly", rank);
    } else {
      require(std::abs(x_min - 0.405) < 0.01 && std::abs(x_max - 0.405) < 0.01,
              "c5: hot gas ionized through the joint solve", rank);
    }
  }
#else
  (void)rank;
  (void)size;
#endif
}

// ---- ionization front across ranks -------------------------------------
constexpr std::uint32_t k_half = 6U;  // cells per patch side, 2 patches per side
constexpr std::uint32_t k_n = 2U * k_half;
constexpr std::uint32_t k_patch_cells = k_half * k_half * k_half;
constexpr double k_density_code = 0.22;  // n_H about 0.1 cm^-3

r::RadiationRuntimeSettings frontSettings(const par::MpiContext& mpi) {
  r::RadiationRuntimeSettings s;
  r::SpectralShape bb;
  bb.kind = r::SpectralShapeKind::kBlackbody;
  bb.blackbody_temperature_k = 1.0e5;
  s.spectrum = r::buildRadiationSpectralDefinition("ionizing3", 100.0, bb);
  s.config.cfl = 0.3;
  s.config.max_subcycles = 1000000U;
  s.config.max_retries = 16U;
  s.coupling.length_cm_per_code = 3.0856775814913673e21;
  s.coupling.density_cgs_per_code = 1.0e-24;
  s.coupling.energy_density_cgs_per_code = 1.0e-12;
  s.coupling.time_s_per_code = 3.15576e13;
  s.coupling.c_code = 2.99792458e10 * s.coupling.time_s_per_code / s.coupling.length_cm_per_code;
  s.coupling.c_hat_code = 0.01 * s.coupling.c_code;
  s.coupling.relative_tolerance = 1.0e-10;
  s.coupling.max_iterations = 64U;
  s.coupling_model = r::RadiationCouplingModel::kPhotoionization;
  s.joint_recombination = true;
  s.transport.boundary = core::RtBoundaryConfig::kPeriodic;
  s.transport.domain_extent_comoving = {1.0, 1.0, 1.0};
  s.transport.c_hat_code = s.coupling.c_hat_code;
  s.transport.mpi = &mpi;
  return s;
}

// The patches of the 2x2x2 tiling owned by `rank` of `size` (round robin).
core::SimulationState frontState(int rank, int size, double density_code, double specific_energy, bool neutral,
                                 std::uint32_t half = k_half) {
  const std::uint32_t patch_cells = half * half * half;
  const std::uint32_t n = 2U * half;
  std::vector<std::uint32_t> mine;
  for (std::uint32_t p = 0; p < 8U; ++p) {
    if (static_cast<int>(p % static_cast<std::uint32_t>(size)) == rank) mine.push_back(p);
  }
  core::SimulationState state;
  const std::size_t cells = mine.size() * patch_cells;
  state.resizeCells(cells);
  state.resizePatches(mine.size());
  const double dx = 1.0 / n;
  std::vector<core::GasCellIdentityRecord> records;
  std::uint32_t row = 0;
  for (std::size_t q = 0; q < mine.size(); ++q) {
    const std::uint32_t p = mine[q];
    const std::array<std::uint32_t, 3> o{p % 2U, (p / 2U) % 2U, p / 4U};
    const amr::PatchDescriptor d{.patch_id = 1U + p, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U + p,
                                 .origin_comov = {0.5 * o[0], 0.5 * o[1], 0.5 * o[2]},
                                 .extent_comov = {0.5, 0.5, 0.5}, .cell_dims = {half, half, half}};
    amr::writePatchDescriptorToStateRow(state, q, d);
    state.patches.first_cell[q] = row;
    state.patches.cell_count[q] = patch_cells;
    state.patches.owning_rank[q] = static_cast<std::uint32_t>(rank);
    for (std::uint32_t c = 0; c < patch_cells; ++c, ++row) {
      const std::array<std::uint32_t, 3> at{o[0] * half + c % half, o[1] * half + (c / half) % half,
                                            o[2] * half + c / (half * half)};
      const std::uint64_t id = 1U + at[0] + n * (at[1] + n * at[2]);
      state.cells.center_x_comoving[row] = (at[0] + 0.5) * dx;
      state.cells.center_y_comoving[row] = (at[1] + 0.5) * dx;
      state.cells.center_z_comoving[row] = (at[2] + 0.5) * dx;
      state.cells.patch_index[row] = static_cast<std::uint32_t>(q);
      state.cells.mass_code[row] = density_code * dx * dx * dx;
      state.gas_cells.gas_cell_id[row] = id;
      state.gas_cells.density_code[row] = density_code;
      state.gas_cells.internal_energy_code[row] = specific_energy;
      state.gas_cells.temperature_code[row] = 100.0;
      state.gas_cells.pressure_code[row] = (2.0 / 3.0) * density_code * specific_energy;
      records.push_back(core::GasCellIdentityRecord{.gas_cell_id = id, .parent_particle_id = std::nullopt,
                                                    .owning_patch_id = 1U + p, .local_cell_row = row});
    }
  }
  state.gas_cell_identity.assign(std::move(records));
  ph::enableGasComposition(state, ph::CompositionLayout::make({.network = ph::CompositionNetworkKind::kHybridLight}),
                           {});
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  for (std::uint32_t c = 0; c < cells; ++c) {
    const double h = state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kH), c);
    const double he = state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kHe), c);
    for (std::size_t sp = 0; sp < ph::k_hybrid_species_count; ++sp) {
      state.gas_composition.setValue(layout.speciesLane(sp), c, 0.0);
    }
    auto set = [&](ph::ChemicalSpecies sp, double v) {
      state.gas_composition.setValue(layout.speciesLane(static_cast<std::size_t>(sp)), c, v);
    };
    set(ph::ChemicalSpecies::kHI, neutral ? h : 0.999 * h);
    set(ph::ChemicalSpecies::kHII, neutral ? 0.0 : 0.001 * h);
    set(ph::ChemicalSpecies::kHeI, he);
  }
  return state;
}

double speciesValue(const core::SimulationState& state, ph::ChemicalSpecies sp, std::uint32_t row) {
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  return state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(sp)), row);
}

double ionizedFraction(const core::SimulationState& state, std::uint32_t row) {
  const double hi = speciesValue(state, ph::ChemicalSpecies::kHI, row);
  const double hii = speciesValue(state, ph::ChemicalSpecies::kHII, row);
  return hii / (hi + hii);
}

double sumAll(double v) {
#if COSMOSIM_ENABLE_MPI
  double out = 0.0;
  MPI_Allreduce(&v, &out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return out;
#else
  return v;
#endif
}

void testFrontAcrossRanks(const par::MpiContext& mpi, int rank, int size) {
  const par::MpiContext serial(false, 1, 0);
  const r::RadiationRuntime dist(frontSettings(mpi));
  const r::RadiationRuntime full(frontSettings(serial));
  const r::RadiationRuntimeSettings& s = dist.settings();
  core::SimulationState local = frontState(rank, size, k_density_code, 1.0e-3, true);
  core::SimulationState reference = frontState(0, 1, k_density_code, 1.0e-3, true);
  r::allocateRadiationState(local, s.spectrum, 0.01, 1.0, static_cast<std::uint32_t>(rank));
  r::allocateRadiationState(reference, s.spectrum, 0.01, 1.0, 0U);

  const double l = s.coupling.length_cm_per_code;
  const double dx = 1.0 / k_n;
  const double cell_cm3 = std::pow(dx * l, 3.0);
  const double eps = s.spectrum.groups[0].mean_photon_energy_ev * r::k_ev_erg;
  constexpr double k_q = 5.0e48;  // ionizing photons per second
  const double luminosity =
      k_q * eps * s.coupling.time_s_per_code / (8.0 * cell_cm3 * s.coupling.energy_density_cgs_per_code);
  // The eight cells around the box center: one corner of each patch.
  auto sources = [&](const core::SimulationState& state) {
    std::vector<r::RadiationSourceDeposit> out;
    const auto& records = state.radiation.patches;
    for (std::uint32_t rec = 0; rec < records.size(); ++rec) {
      const std::uint32_t p = static_cast<std::uint32_t>(records[rec].patch_id - 1U);
      const std::array<std::uint32_t, 3> o{p % 2U, (p / 2U) % 2U, p / 4U};
      std::uint32_t c = 0;
      for (int d = 2; d >= 0; --d) c = c * k_half + (o[static_cast<std::size_t>(d)] == 0U ? k_half - 1U : 0U);
      out.push_back({rec, c, 0U, luminosity});
    }
    return out;
  };
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.6;  // Myr; t_rec is about 1.2 Myr
  r::RadiationIntervalInputs ref_in = in;
  in.sources = sources(local);
  ref_in.sources = sources(reference);
  const double n_h = (speciesValue(reference, ph::ChemicalSpecies::kHI, 0U)) /
                     ph::compositionGasMass(reference.gas_composition, 0U) * k_density_code *
                     s.coupling.density_cgs_per_code /
                     (ph::chemicalSpeciesInfo(ph::ChemicalSpecies::kHI).mass_amu * ph::k_amu_g);
  double t_s = 0.0;
  for (std::uint64_t step = 1U; step <= 2U; ++step) {
    in.interval_index = ref_in.interval_index = step;
    (void)dist.advanceInterval(local, in);
    (void)full.advanceInterval(reference, ref_in);
    t_s += in.dt_proper_code * s.coupling.time_s_per_code;
    double volume = 0.0;
    double t_volume = 0.0;
    double worst = 0.0;
    for (std::uint32_t row = 0; row < local.cells.size(); ++row) {
      const std::uint32_t at = static_cast<std::uint32_t>(local.gas_cells.gas_cell_id[row] - 1U);
      // Reference rows are ordered patch by patch like the single-rank state.
      std::uint32_t ref_row = 0;
      while (reference.gas_cells.gas_cell_id[ref_row] != at + 1U) ++ref_row;
      const double x = ionizedFraction(local, row);
      worst = std::max(worst, std::abs(x - ionizedFraction(reference, ref_row)));
      const double he = speciesValue(local, ph::ChemicalSpecies::kHeI, row) +
                        speciesValue(local, ph::ChemicalSpecies::kHeII, row) +
                        speciesValue(local, ph::ChemicalSpecies::kHeIII, row);
      const double h = speciesValue(local, ph::ChemicalSpecies::kHI, row) +
                       speciesValue(local, ph::ChemicalSpecies::kHII, row);
      const double particles = n_h * (1.0 + x + 0.25 * he / h);
      const double t = (2.0 / 3.0) * k_density_code * local.gas_cells.internal_energy_code[row] *
                       s.coupling.energy_density_cgs_per_code / (ph::k_boltzmann_erg_per_k * particles);
      volume += x * cell_cm3;
      t_volume += x * cell_cm3 * t;
    }
    require(worst <= 1.0e-9, "c5 front: matches the one-rank box, worst " + std::to_string(worst), rank);
    volume = sumAll(volume);
    const double alpha_b = ph::rates::recombinationHIICaseBFerland1992(sumAll(t_volume) / volume);
    const double expected = k_q / (alpha_b * n_h * n_h) * (1.0 - std::exp(-t_s * alpha_b * n_h));
    const double ratio = std::cbrt(volume / expected);
    if (rank == 0) std::cout << "c5 front np=" << size << " step " << step << ": R/R_expected " << ratio << "\n";
    require(std::abs(ratio - 1.0) <= 0.05, "c5 front: radius", rank);
  }
}

// A front on a coarse 8^3 grid run past 4.2 Myr: far ahead of it the moments
// reach round-off and underflow, which used to end the run ("substep failed
// after 16 retries"). Photons must still be conserved:
// emitted = ionizations + (c/c_hat) x photons left.
void testLongFront(const par::MpiContext& mpi, int rank, int size) {
  constexpr std::uint32_t half = 4U;
  const r::RadiationRuntime rt(frontSettings(mpi));
  const r::RadiationRuntimeSettings& s = rt.settings();
  core::SimulationState state = frontState(rank, size, k_density_code, 1.0e-3, true, half);
  r::allocateRadiationState(state, s.spectrum, 0.01, 1.0, static_cast<std::uint32_t>(rank));
  const double cell_cm3 = std::pow(s.coupling.length_cm_per_code / (2U * half), 3.0);
  const double eps = s.spectrum.groups[0].mean_photon_energy_ev * r::k_ev_erg;
  constexpr double k_q = 5.0e48;
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.6;
  for (std::uint32_t rec = 0; rec < state.radiation.patches.size(); ++rec) {
    const std::uint32_t p = static_cast<std::uint32_t>(state.radiation.patches[rec].patch_id - 1U);
    const std::array<std::uint32_t, 3> o{p % 2U, (p / 2U) % 2U, p / 4U};
    std::uint32_t c = 0;
    for (int d = 2; d >= 0; --d) c = c * half + (o[static_cast<std::size_t>(d)] == 0U ? half - 1U : 0U);
    in.sources.push_back(
        {rec, c, 0U, k_q * eps * s.coupling.time_s_per_code / (8.0 * cell_cm3 * s.coupling.energy_density_cgs_per_code)});
  }
  double events = 0.0;
  for (std::uint64_t step = 1U; step <= 8U; ++step) {
    in.interval_index = step;
    events += rt.advanceInterval(state, in).global_photo_events_count;
  }
  double left = 0.0;
  for (std::size_t i = 0; i < state.radiation.energy_density_comoving.size(); ++i) {
    const std::size_t g = (i / (half * half * half)) % state.radiation.group_count;
    left += state.radiation.energy_density_comoving[i] * s.coupling.energy_density_cgs_per_code * cell_cm3 /
            (s.spectrum.groups[g].mean_photon_energy_ev * r::k_ev_erg);
  }
  const double emitted = k_q * 8.0 * in.dt_proper_code * s.coupling.time_s_per_code;
  const double balance = (events + 100.0 * sumAll(left) - emitted) / emitted;
  if (rank == 0) std::cout << "c5 long front np=" << size << ": photon balance " << balance << "\n";
  require(std::abs(balance) <= 1.0e-9, "c5 long front: photons conserved", rank);
}

// Collisional ionization and recombination only depend on proper densities:
// comoving density rho at a = 0.5 is the proper density 8 rho at a = 1.
void testExpandedBox(int rank) {
  const par::MpiContext serial(false, 1, 0);
  const r::RadiationRuntime rt(frontSettings(serial));
  const r::RadiationRuntimeSettings& s = rt.settings();
  constexpr double u = 10.0;  // about 9e4 K: partly ionized by collisions
  core::SimulationState expanded = frontState(0, 1, k_density_code / 8.0, u, false);
  core::SimulationState proper = frontState(0, 1, k_density_code, u, false);
  r::allocateRadiationState(expanded, s.spectrum, 0.01, 0.5, 0U);
  r::allocateRadiationState(proper, s.spectrum, 0.01, 1.0, 0U);
  r::RadiationIntervalInputs in;
  in.interval_index = 1U;
  in.dt_proper_code = 0.001;  // one substep at both scale factors (CFL uses a dx)
  in.scale_factor_begin = in.scale_factor_end = 0.5;
  in.frame_end.scale_factor = 0.5;
  in.frame_end.comoving_storage = true;
  r::RadiationIntervalInputs ref = in;
  ref.scale_factor_begin = ref.scale_factor_end = 1.0;
  ref.frame_end = cosmosim::physics::ProperFrameContext{};
  (void)rt.advanceInterval(expanded, in);
  (void)rt.advanceInterval(proper, ref);
  const double x = ionizedFraction(proper, 0U);
  std::cout << "c5 expanded box: x_HII " << ionizedFraction(expanded, 0U) << " vs proper " << x << "\n";
  require(x > 0.01 && x < 0.999, "c5 expansion: partly ionized", rank);
  require(std::abs(ionizedFraction(expanded, 0U) - x) <= 1.0e-9 * x, "c5 expansion: proper density", rank);
  // Across a changing scale factor the interval commits only if its ledgers close.
  in.interval_index = 2U;
  in.scale_factor_end = 0.55;
  in.frame_end.scale_factor = 0.55;
  in.dt_proper_code = 0.02;  // many substeps, so stage a differs from the end a
  in.hubble_begin_code = in.hubble_end_code = 1.0e-3;
  const r::RadiationIntervalReport rep = rt.advanceInterval(expanded, in);
  require(rep.photo_species_rows > 0U, "c5 expansion: species committed", rank);
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#endif
  {
    const par::MpiContext mpi;
    const int rank = mpi.worldRank();
    const int size = std::max(1, mpi.worldSize());
    // Two registrations per rank count, so each stays within the time limit.
    const std::string part = argc > 1 ? argv[1] : "";
    if (part.empty() || part == "workflow") {
      testIonizingWorkflow(rank, size, false);
      testIonizingWorkflow(rank, size, true);
    }
    if (part.empty() || part == "front") {
      testFrontAcrossRanks(mpi, rank, size);
      testLongFront(mpi, rank, size);
      if (rank == 0) testExpandedBox(rank);
    }
  }
  int rc = g_failures == 0 ? 0 : 1;
#if COSMOSIM_ENABLE_MPI
  int all = 0;
  MPI_Allreduce(&rc, &all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  rc = all;
  MPI_Finalize();
#endif
  return rc;
}

// Continuation v02 (F01) regression, NOT RUN: distributed RT transport on
// 2 and 4 ranks reproduces the single-rank transport rate on the same leaf
// tiling. Tiling of the unit periodic box: eight level-0 4^3 records in a
// 2x2x2 arrangement, except that octant 0 is refined into eight level-1
// 4^3 records (coarse/fine interfaces inside and across ranks). Records are
// dealt round-robin to ranks. Every rank also builds the full single-rank
// reference (all records, no MPI) and compares the rates of ITS records to
// 1e-13 relative (identical arithmetic up to the order of reflux sums), and
// checks the halo carries only neighbour metadata (retained remote records
// < total records on 4 ranks).
// Continuation v03 additions (A05-05/06/07/08), NOT RUN:
//  * mixed coarse/fine ownership: the eight level-1 records are dealt to
//    different ranks, so coarse ghosts mix local and remote children (served
//    by self + halo slots, formerly refused);
//  * zero-work rank: the last rank owns no record yet joins every phase and
//    the remaining ranks reproduce the reference rates;
//  * asymmetric low headroom: a 1-byte governor on rank 0 only makes EVERY
//    rank throw the collective refusal at the same phase (no hang, nothing
//    else constructed), while the other ranks have unlimited budgets;
//  * governed construction: the topology leases are visible in the governor
//    and released at destruction.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_HDF5
#include <hdf5.h>
#endif
#include "cosmosim/core/config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/agn/agn_refinement_queue.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_lifecycle.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_transport.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/star_formation.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "../support/test_require.hpp"
#include "workflows/internal/rt_bh_agn_bridge.hpp"

namespace {

namespace core = cosmosim::core;
namespace rad = cosmosim::radiation;
namespace par = cosmosim::parallel;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

struct Leaf {
  std::uint64_t id;
  int level;
  std::array<double, 3> origin;
  double width;
};

std::vector<Leaf> tiling() {
  std::vector<Leaf> leaves;
  for (int o = 1; o < 8; ++o) {
    leaves.push_back({static_cast<std::uint64_t>(10 + o), 0,
                      {0.5 * (o & 1), 0.5 * ((o >> 1) & 1), 0.5 * ((o >> 2) & 1)}, 0.125});
  }
  for (int c = 0; c < 8; ++c) {
    leaves.push_back({static_cast<std::uint64_t>(100 + c), 1,
                      {0.25 * (c & 1), 0.25 * ((c >> 1) & 1), 0.25 * ((c >> 2) & 1)}, 0.0625});
  }
  return leaves;
}

double field(const std::array<double, 3>& x, int lane) {
  const double two_pi = 6.283185307179586;
  return 1.0 + 0.3 * std::sin(two_pi * x[0] + lane) * std::cos(two_pi * x[1]) + 0.1 * std::sin(two_pi * x[2]);
}

core::RadiationMomentSoa build(const std::vector<Leaf>& leaves) {
  core::RadiationMomentSoa m;
  m.group_count = 1U;
  m.spectral_profile = "grey";
  m.scale_factor = 1.0;
  std::uint64_t offset = 0U;
  for (const Leaf& leaf : leaves) {
    core::RadiationPatchRecord r{};
    r.patch_id = leaf.id;
    r.geometry_generation = 1U;
    r.level = leaf.level;
    r.nx = r.ny = r.nz = 4U;
    r.origin_x_comoving = leaf.origin[0];
    r.origin_y_comoving = leaf.origin[1];
    r.origin_z_comoving = leaf.origin[2];
    r.cell_width_x_comoving = r.cell_width_y_comoving = r.cell_width_z_comoving = leaf.width;
    r.value_offset = offset;
    offset += 64U;
    m.patches.push_back(r);
    for (std::uint32_t c = 0; c < 64U; ++c) {
      const std::array<double, 3> x{leaf.origin[0] + (c % 4 + 0.5) * leaf.width,
                                    leaf.origin[1] + ((c / 4) % 4 + 0.5) * leaf.width,
                                    leaf.origin[2] + (c / 16 + 0.5) * leaf.width};
      m.energy_density_comoving.push_back(field(x, 0));
      m.flux_x_comoving.push_back(0.1 * field(x, 1));
      m.flux_y_comoving.push_back(-0.05 * field(x, 2));
      m.flux_z_comoving.push_back(0.02 * field(x, 3));
    }
  }
  return m;
}

rad::RadiationWorkState work(const core::RadiationMomentSoa& m) {
  rad::RadiationWorkState w;
  w.resize(m.energy_density_comoving.size());
  for (std::size_t i = 0; i < w.size(); ++i) {
    w.e[i] = m.energy_density_comoving[i];
    w.gx[i] = m.flux_x_comoving[i];
    w.gy[i] = m.flux_y_comoving[i];
    w.gz[i] = m.flux_z_comoving[i];
  }
  return w;
}

// Order C3 (RBA-F05, EXP-A06-05): a failure on ONE rank must make EVERY rank
// throw from the interval, never leave a peer waiting in an exchange.
rad::RadiationRuntimeSettings runtimeSettings(const par::MpiContext& mpi,
                                              const rad::RadiationTransportSettings& transport) {
  rad::RadiationRuntimeSettings rs;
  rs.spectrum = rad::buildRadiationSpectralDefinition("grey", 0.0, rad::SpectralShape{});
  rs.config.enabled = true;
  rs.config.spectral_profile = core::RtSpectralProfileConfig::kGrey;
  rs.coupling.c_code = 1.0;
  rs.coupling.c_hat_code = 1.0;
  rs.transport = transport;
  rs.transport.mpi = &mpi;
  return rs;
}

core::SimulationState runtimeState(const std::vector<Leaf>& leaves, const rad::RadiationRuntimeSettings& rs) {
  core::SimulationState state;
  state.radiation = build(leaves);
  state.radiation.spectral_profile = rs.spectrum.profile;
  state.radiation.spectral_definition_sha256 = rs.spectrum.sha256;
  state.radiation.group_edges_ev = rs.spectrum.edges_ev;
  state.radiation.c_hat_over_c = 1.0;
  return state;
}

// True when prepareInterval threw on this rank.
bool refuses(const rad::RadiationRuntimeSettings& rs, const core::SimulationState& state, double dt) {
  rad::RadiationIntervalInputs in;
  in.dt_proper_code = dt;
  try {
    (void)rad::RadiationRuntime(rs).prepareInterval(state, in);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

#if COSMOSIM_ENABLE_MPI
// Transport-fault seam (PMPI): while armed, the N-th data exchange completes and
// then reports an error on every rank; votes entered afterwards are counted.
int g_exchange_calls = 0;
int g_fail_exchange = 0;  // 0: disarmed
int g_votes_after_fault = 0;
bool g_fault_fired = false;

int faultAfter(int rc) {
  if (g_fail_exchange == 0 || ++g_exchange_calls != g_fail_exchange) return rc;
  g_fault_fired = true;
  return MPI_ERR_OTHER;
}
#endif

// RBA-F07 (order C4), hosted here because this binary is already registered on
// 2 and 4 ranks: AGN injection refinement through the production workflow while
// at least one rank holds no gas cell. One root patch, so one rank has all gas.
// With retry_case the deposit fires and step 1 is rejected once, so the ledger
// must hold one entry per committed step (RBA-K10).
// With resume_case a run stopped after two steps and resumed from disk must
// hold the same refinement queue as an uninterrupted one (RBA-K10).
// With jet_case (C14) the deck switches the jet tracer on and the black hole
// holds a momentum-jet budget: after regrid its lobes push all eight children,
// so every gas cell must end as pure jet material on every rank count, through
// a rejected step and through a resume.
void testAgnRegridWithEmptyRank(int rank, int size, bool retry_case = false, bool resume_case = false,
                                bool jet_case = false) {
  constexpr double L = 0.001;
  const std::string text =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[cosmology]\nbox_size_x = 0.001\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.000000003\nmax_global_steps = 3\n" + std::string(retry_case ? "global_step_max_retries = 2\n" : "") +
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\namr_regrid_mode = automatic\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 1.0e30\n\n[physics]\n"
      + std::string(jet_case ? "enable_cooling = true\n" : "enable_cooling = false\n") +
      "enable_black_hole_agn = true\nbh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\n"
      + std::string(retry_case || resume_case ? "bh_kernel_radius_min_kpc_phys = 0.0008\nbh_kernel_radius_max_kpc_phys = 0.0008\n"
                               : "bh_kernel_radius_min_kpc_phys = 0.0003\nbh_kernel_radius_max_kpc_phys = 0.0003\n") +
      "bh_kernel_target_gas_mass_code = 1.0e8\nagn_feedback_model = channels_v1\n"
      "agn_thermal_mode = reservoir\n" + std::string(retry_case || resume_case ? "agn_thermal_delta_t_k = 10\n" : "agn_thermal_delta_t_k = 1.0e12\n") +
      "agn_thermal_efficiency = 0.005\n"
      + std::string(jet_case ? "agn_jet_efficiency = 0.01\nagn_jet_half_opening_deg = 60\nagn_jet_tracer = true\n"
                               "thermochemistry_backend = equilibrium_primordial\nmetal_species_mode = core_elements\n"
                               "thermochemistry_allow_unqualified_rates = true\nuv_background_model = none\n"
                             : "") +
      "agn_refinement_enabled = true\n" + std::string(jet_case ? "agn_refinement_injection_cells = 4\n\n[output]\n"
                                                           : "agn_refinement_injection_cells = 1\n\n[output]\n") +
      "run_name = agn_regrid_mpi\noutput_directory = out\noutput_stem = snapshot\n"
      "restart_stem = restart\n" +
      std::string(resume_case ? "write_restarts = true\nrestart_interval_steps = 1\n\n" : "write_restarts = false\n\n") +
      "[parallel]\nmpi_ranks_expected = " +
      std::to_string(size) +
      "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
      "decomposition_runtime_rebalance_enabled = false\n";

  core::SimulationState state;
  state.resizeParticles(2);
  state.resizeCells(1);
  state.resizePatches(1);
  const double mass = 1.0e15 * L * L * L;
  state.patches.patch_id[0] = 9101U;
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 1U;
  state.patches.extent_x_comoving[0] = state.patches.extent_y_comoving[0] = state.patches.extent_z_comoving[0] = L;
  state.patches.cell_dim_x[0] = state.patches.cell_dim_y[0] = state.patches.cell_dim_z[0] = 1U;
  for (std::uint32_t i = 0; i < 2U; ++i) {
    state.particles.position_x_comoving[i] = state.particles.position_y_comoving[i] =
        state.particles.position_z_comoving[i] = 0.5 * L;
    state.particle_sidecar.particle_id[i] = 9201U + i;
    state.particle_sidecar.sfc_key[i] = 9201U + i;
  }
  state.particles.mass_code[0] = mass;
  state.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
  state.particles.mass_code[1] = 1.0e10;
  state.particle_sidecar.species_tag[1] = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
  state.cells.center_x_comoving[0] = state.cells.center_y_comoving[0] = state.cells.center_z_comoving[0] = 0.5 * L;
  state.cells.mass_code[0] = mass;
  state.cells.patch_index[0] = 0U;
  state.gas_cells.gas_cell_id[0] = 9301U;
  state.gas_cells.parent_particle_id[0] = 9201U;
  state.gas_cells.density_code[0] = 1.0e15;
  state.gas_cells.pressure_code[0] = 1.0e3;
  state.gas_cells.internal_energy_code[0] = 1.0e-3;
  state.gas_cells.temperature_code[0] = 100.0;
  state.gas_cells.sound_speed_code[0] = 1.0e-3;
  state.species.count_by_species.fill(0);
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = 1;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = 1;
  state.black_holes.resize(1);
  state.black_holes.particle_index[0] = 1U;
  state.black_holes.host_cell_index[0] = 0U;
  state.black_holes.subgrid_mass_code[0] = 1.0e10;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(
      {{.gas_cell_id = 9301U, .parent_particle_id = 9201U, .owning_patch_id = 9101U, .local_cell_row = 0U}});
  {
    cosmosim::physics::BlackHoleEngineStore store(state);
    cosmosim::physics::BlackHoleEngineRecord record{};
    record.horizon_mass_code = 1.0e10;
    record.pending_thermal_energy_code = retry_case || resume_case ? 1.0e8 : 1.0;
    if (jet_case) {
      record.pending_jet_energy_code = 1.0e6;
      record.disk_angular_momentum_code = {0.0, 0.0, 1.0};
    }
    store.put(9202U, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  const auto frozen = core::loadFrozenConfigFromString(text, "agn_regrid_mpi");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::string output_root = std::string(retry_case ? "integration_outputs/agn_retry_mpi_np" : "integration_outputs/agn_regrid_mpi_np") +
      std::to_string(size) + (jet_case ? "_jet" : "");
  // A committed snapshot is never overwritten, so a rerun starts clean.
  if (rank == 0) std::filesystem::remove_all(output_root);
  MPI_Barrier(MPI_COMM_WORLD);
  cosmosim::workflows::ReferenceWorkflowOptions options{
      .dt_time_code = 1.0e-9, .write_outputs = true, .initial_state_override = &state, .max_steps_override = 3U};
  if (retry_case) {
    options.global_step_test_reject_point = cosmosim::workflows::GlobalStepTestRejectPoint::kAfterSecondSourceHalf;
    options.global_step_test_reject_step = 1U;
  }
  if (resume_case) {
    const std::string root =
        "integration_outputs/agn_resume_mpi_np" + std::to_string(size) + (jet_case ? "_jet" : "");
    if (rank == 0) std::filesystem::remove_all(root);
    MPI_Barrier(MPI_COMM_WORLD);
    const auto queue = [](const std::filesystem::path& checkpoint) {
      const auto restored = cosmosim::io::readRestartCheckpointHdf5(checkpoint);
      const core::ModuleSidecarBlock* block =
          restored.state.sidecars.find(cosmosim::physics::k_agn_refinement_queue_module);
      return block == nullptr ? std::vector<std::byte>{}
                              : std::vector<std::byte>(block->payload.begin(), block->payload.end());
    };
    const auto direct = runner.run(root + "/direct", options);
    options.max_steps_override = 2U;
    const auto first = runner.run(root + "/first", options);
    int step = 2;
    const auto marker = first.shared_run_directory / ("restart_00" + std::to_string(step) + ".complete");
    require(std::filesystem::exists(marker), "checkpoint set marker after step 2", rank);
    const auto resumed = runner.run(root + "/resumed", cosmosim::workflows::ReferenceWorkflowOptions{
        .write_outputs = true, .resume_checkpoint_path = marker, .max_steps_override = 1U});
    const std::vector<std::byte> held = queue(first.restart_path);
    require(cosmosim::parallel::MpiContext{}.allreduceSumUint64(held.size()) > 0U,
            "the checkpoint holds a queued request", rank);
    // The feedback continues: the resumed run commits and debits the same
    // intervals as the uninterrupted one.
    const auto record = [](const std::filesystem::path& checkpoint) {
      const auto restored = cosmosim::io::readRestartCheckpointHdf5(checkpoint);
      const cosmosim::physics::BlackHoleEngineStore store(restored.state);
      return store.has(9202U) ? store.get(9202U) : cosmosim::physics::BlackHoleEngineRecord{};
    };
    const auto direct_record = record(direct.restart_path);
    const auto resumed_record = record(resumed.restart_path);
    require(resumed_record.mechanical_event_cursor == direct_record.mechanical_event_cursor,
            "resumed feedback cursor", rank);
    require(resumed_record.pending_thermal_energy_code == direct_record.pending_thermal_energy_code,
            "resumed thermal reservoir", rank);
    // A checkpoint written before chui_source_interval_v1 existed numbers on
    // from the stored cursors.
    auto older = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
    require(older.state.sidecars.take("chui_source_interval_v1").has_value(), "interval record in the checkpoint", rank);
    const auto from_older = runner.run(root + "/from_older", cosmosim::workflows::ReferenceWorkflowOptions{
        .write_outputs = true, .restart_state_override = &older, .max_steps_override = 1U});
    const auto older_record = record(from_older.restart_path);
    require(older_record.mechanical_event_cursor == direct_record.mechanical_event_cursor,
            "older checkpoint: feedback cursor", rank);
    require(older_record.pending_thermal_energy_code == direct_record.pending_thermal_energy_code,
            "older checkpoint: thermal reservoir", rank);
    require(queue(resumed.restart_path) == queue(direct.restart_path), "resumed refinement queue", rank);
    if (jet_case) {
      // {jet mass, gas mass} over all ranks, from the checkpoint on disk.
      const auto layout = cosmosim::physics::CompositionLayout::make(
          cosmosim::physics::compositionLayoutRequestFromConfig(frozen.config.physics));
      const auto totals = [rank, &layout](const std::filesystem::path& checkpoint) {
        auto restored = cosmosim::io::readRestartCheckpointHdf5(checkpoint);
        require(cosmosim::physics::restoreGasCompositionFromModuleSidecar(restored.state, layout),
                "checkpoint carries the gas composition", rank);
        const auto& sidecar = restored.state.gas_composition;
        const std::uint32_t lane = sidecar.descriptor().jet_tracer_lane;
        require(sidecar.enabled() && lane != core::GasCompositionLayoutDescriptor::k_no_lane,
                "checkpoint carries the jet tracer lane", rank);
        std::array<double, 2> out{};
        for (std::size_t row = 0; row < restored.state.cells.size(); ++row) {
          out[0] += sidecar.value(lane, row);
          out[1] += restored.state.cells.mass_code[row];
        }
        // Ranks may hold no gas: compare global totals.
        const cosmosim::parallel::MpiContext world;
        return std::array<double, 2>{world.allreduceSumDouble(out[0]), world.allreduceSumDouble(out[1])};
      };
      const auto a = totals(direct.restart_path);
      const auto b = totals(resumed.restart_path);
      require(a[1] > 0.0 && std::abs(a[0] - a[1]) <= 1.0e-10 * a[1], "all gas is jet material", rank);
      require(std::abs(a[0] - b[0]) <= 1.0e-12 * a[0], "resumed jet tracer", rank);
    }
    require(cosmosim::io::readRestartCheckpointHdf5(resumed.restart_path).integrator_state.step_index ==
                cosmosim::io::readRestartCheckpointHdf5(direct.restart_path).integrator_state.step_index,
            "resumed run reaches the same step", rank);
    return;
  }
  const auto report = runner.run(output_root,
      options);
  if (rank == 0) {
    std::cout << "AGN regrid np=" << size << ": " << report.global_cell_count << " gas cells\n";
  }
  require(retry_case || report.global_cell_count == 8U, "AGN refinement with an empty rank", rank);
  if (retry_case) {
    if (rank != 0) return;
    std::ifstream stream(report.operational_report_json_path);
    const std::string events((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    std::size_t entries = 0U;
    for (std::size_t at = events.find("sources.agn_feedback"); at != std::string::npos;
         at = events.find("sources.agn_feedback", at + 1U)) {
      ++entries;
    }
    require(entries == 3U, "one AGN ledger entry per committed step", rank);
    // Specification 8: one history file per committed step, the rejected
    // attempt included in none of them.
    std::size_t files = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(report.shared_run_directory / "diagnostics")) {
      if (entry.path().filename().string().rfind("agn_source_history_step", 0U) != 0U) continue;
      ++files;
      std::ifstream table(entry.path());
      std::string header;
      std::string row;
      require(static_cast<bool>(std::getline(table, header)) && header.rfind("bh_id,", 0U) == 0U,
              "AGN history header", rank);
      require(header.find(",thermal_mode,jet_model,accretion_state,eddington_capped") != std::string::npos,
              "AGN history mode columns", rank);
      require(static_cast<bool>(std::getline(table, row)) && row.rfind("9202,", 0U) == 0U,
              "AGN history names the black hole", rank);
      require(std::count(row.begin(), row.end(), ',') == std::count(header.begin(), header.end(), ','),
              "AGN history row width", rank);
      require(row.find(",continuous,") != std::string::npos || row.find(",reservoir,") != std::string::npos,
              "AGN history names the thermal mode", rank);
      require(row.find(",thin,") != std::string::npos || row.find(",slim,") != std::string::npos ||
                  row.find(",low_accretion_continuation,") != std::string::npos,
              "AGN history names the accretion state", rank);
    }
    require(files == 3U, "one AGN history file per committed step", rank);
    if (jet_case) {
      std::ifstream table(report.shared_run_directory / "diagnostics" / "agn_source_history_step00000002.csv");
      std::string header;
      std::string row;
      std::getline(table, header);
      std::getline(table, row);
      const auto column = [&](const std::string& name) {
        std::stringstream names(header);
        std::stringstream values(row);
        std::string key;
        std::string value;
        while (std::getline(names, key, ',') && std::getline(values, value, ',')) {
          if (key == name) return std::stod(value);
        }
        return -1.0;
      };
      // Eight children of the 1e6 Msun root cell, all pushed. The black hole
      // accretes a few Msun first and drifts slightly, hence the margins.
      const double mass = 1.0e15 * L * L * L;
      require(std::abs(column("jet_tracer_mass_code") - mass) <= 1.0e-5 * mass, "history tracer mass", rank);
      require(std::abs(column("jet_tracer_volume_code") - L * L * L) <= 1.0e-10 * L * L * L,
              "history tracer volume", rank);
      require(std::abs(column("jet_tracer_radius_code") - 0.25 * std::sqrt(3.0) * L) <= 1.0e-4 * L,
              "history tracer radius", rank);
    }
    const std::string key = "\"thermal_injected_code\": \"";
    const std::size_t at = events.find(key);
    require(at != std::string::npos && std::stod(events.substr(at + key.size())) > 0.0,
            "a non-zero AGN deposit reaches the ledger", rank);
    return;
  }
  // RBA-K10 (AGN specification 8): the applied ledger and the "resolution
  // inadequate" flag reach the run's output, summed over ranks.
  if (rank == 0) {
    std::ifstream stream(report.operational_report_json_path);
    const std::string events((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    require(events.find("sources.agn_feedback") != std::string::npos, "AGN ledger event in the output", rank);
    for (const char* key : {"resolution_inadequate", "resolution_inadequate_bh_ids", "thermal_injected_code",
                            "wind_mass_injected_code", "max_unresolved_mass_fraction"}) {
      require(events.find(key) != std::string::npos, key, rank);
    }
    // The black hole's support holds no recipient cell, so it is inadequate.
    require(events.find("\"resolution_inadequate\": \"true\"") != std::string::npos, "inadequate flag set", rank);
    require(events.find("\"resolution_inadequate_bh_ids\": \"9202\"") != std::string::npos,
            "inadequate black hole named", rank);
  }
}

// RBA-K10 split gas: two root cells on different ranks, the black hole on the
// face between them and a kernel that reaches both. Both are refined, the
// result matches the one-rank run and a resume from disk matches the run that
// never stopped. The one-rank run writes the reference the others compare.
void testAgnSplitGasRefinedSupport(int rank, int size, const std::filesystem::path& export_dir = {}) {
  constexpr double L = 0.001;
  const std::string text =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[cosmology]\nbox_size_x = 0.002\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = " +
      // The command takes the deck's own, longer step; leave room for four.
      std::string(export_dir.empty() ? "0.000000004" : "0.0000001") + "\nmax_global_steps = 4\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\namr_regrid_mode = automatic\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 1.0e30\n\n[physics]\n"
      "enable_cooling = false\nenable_black_hole_agn = true\nbh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\n"
      "bh_kernel_radius_min_kpc_phys = 0.0008\nbh_kernel_radius_max_kpc_phys = 0.0008\n"
      "bh_kernel_target_gas_mass_code = 1.0e8\nagn_feedback_model = channels_v1\n"
      "agn_thermal_mode = reservoir\nagn_thermal_delta_t_k = 10\nagn_thermal_efficiency = 0.005\n"
      "agn_refinement_enabled = true\nagn_refinement_injection_cells = 2\n\n[output]\n"
      "run_name = agn_split_mpi\noutput_directory = out\noutput_stem = snapshot\n"
      "restart_stem = restart\nwrite_restarts = true\nrestart_interval_steps = 1\n\n"
      "[parallel]\nmpi_ranks_expected = " + std::to_string(size) +
      "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
      "decomposition_runtime_rebalance_enabled = false\n";

  core::SimulationState state;
  state.resizeParticles(3);
  state.resizeCells(2);
  state.resizePatches(2);
  const double mass = 1.0e15 * L * L * L;
  state.species.count_by_species.fill(0);
  std::vector<core::GasCellIdentityRecord> identities;
  for (std::uint32_t c = 0; c < 2U; ++c) {
    state.patches.patch_id[c] = 9101U + c;
    state.patches.first_cell[c] = c;
    state.patches.cell_count[c] = 1U;
    state.patches.owning_rank[c] = size > 1 ? c : 0U;
    state.patches.origin_x_comoving[c] = c * L;
    state.patches.extent_x_comoving[c] = state.patches.extent_y_comoving[c] = state.patches.extent_z_comoving[c] = L;
    state.patches.cell_dim_x[c] = state.patches.cell_dim_y[c] = state.patches.cell_dim_z[c] = 1U;
    state.particles.position_x_comoving[c] = (c + 0.5) * L;
    state.particles.mass_code[c] = mass;
    state.particle_sidecar.species_tag[c] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
    state.particle_sidecar.owning_rank[c] = size > 1 ? c : 0U;
    state.cells.center_x_comoving[c] = (c + 0.5) * L;
    state.cells.center_y_comoving[c] = state.cells.center_z_comoving[c] = 0.5 * L;
    state.cells.mass_code[c] = mass;
    state.cells.patch_index[c] = c;
    state.gas_cells.gas_cell_id[c] = 9301U + c;
    state.gas_cells.parent_particle_id[c] = 9201U + c;
    state.gas_cells.density_code[c] = 1.0e15;
    state.gas_cells.pressure_code[c] = 1.0e3;
    state.gas_cells.internal_energy_code[c] = 1.0e-3;
    state.gas_cells.temperature_code[c] = 100.0;
    state.gas_cells.sound_speed_code[c] = 1.0e-3;
    identities.push_back({.gas_cell_id = 9301U + c, .parent_particle_id = 9201U + c,
                          .owning_patch_id = 9101U + c, .local_cell_row = c});
  }
  // Off the face and the cell centres' symmetry planes, so no two fine cells are
  // equally far from the black hole.
  state.particles.position_x_comoving[2] = 0.97 * L;
  state.particles.mass_code[2] = 1.0e10;
  state.particle_sidecar.species_tag[2] = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
  for (std::uint32_t i = 0; i < 3U; ++i) {
    state.particles.position_y_comoving[i] = i < 2U ? 0.5 * L : 0.48 * L;
    state.particles.position_z_comoving[i] = i < 2U ? 0.5 * L : 0.47 * L;
    state.particle_sidecar.particle_id[i] = 9201U + i;
    state.particle_sidecar.sfc_key[i] = 9201U + i;
  }
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = 2;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = 1;
  state.black_holes.resize(1);
  state.black_holes.particle_index[0] = 2U;
  state.black_holes.host_cell_index[0] = 0U;
  state.black_holes.subgrid_mass_code[0] = 1.0e10;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(identities));
  {
    cosmosim::physics::BlackHoleEngineStore store(state);
    cosmosim::physics::BlackHoleEngineRecord record{};
    record.horizon_mass_code = 1.0e10;
    record.pending_thermal_energy_code = 1.0e8;
    store.put(9203U, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  if (!export_dir.empty()) {
    // The deck, a two-step run and a one-step checkpoint for the `chui --resume`
    // test, at the deck's own time step.
    if (rank == 0) std::ofstream(export_dir / "deck.param.txt") << text;
    MPI_Barrier(MPI_COMM_WORLD);
    const cosmosim::workflows::ReferenceWorkflowRunner exported(
        core::loadFrozenConfigFromFile(export_dir / "deck.param.txt", {}));
    for (const auto& [directory, count] : {std::pair{"straight", 4U}, std::pair{"opening", 3U}}) {
      static_cast<void>(exported.run(export_dir / directory, cosmosim::workflows::ReferenceWorkflowOptions{
          .write_outputs = true, .initial_state_override = &state, .max_steps_override = count}));
    }
    // The checkpoint the command resumes from must already hold the refinement.
    std::uint64_t cells = 0U;
    std::uint64_t coarse = 0U;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(export_dir / "opening")) {
      const std::string name = entry.path().filename().string();
      const std::string mine = size > 1 ? "restart_003_rank00" + std::to_string(rank) + ".hdf5" : "restart_003.hdf5";
      if (name != mine) continue;
      const auto restored = cosmosim::io::readRestartCheckpointHdf5(entry.path());
      cells += restored.state.cells.size();
      for (std::size_t p = 0; p < restored.state.patches.size(); ++p) coarse += restored.state.patches.level[p] == 0;
    }
    const par::MpiContext mpi;
    require(mpi.allreduceSumUint64(cells) == 16U && mpi.allreduceSumUint64(coarse) == 0U,
            "the resumed-from checkpoint holds the refined support", rank);
    return;
  }
  cosmosim::workflows::ReferenceWorkflowRunner runner(core::loadFrozenConfigFromString(text, "agn_split_mpi"));
  const std::string root = "integration_outputs/agn_split_mpi_np" + std::to_string(size);
  if (rank == 0) std::filesystem::remove_all(root);
  MPI_Barrier(MPI_COMM_WORLD);
  cosmosim::workflows::ReferenceWorkflowOptions options{
      .dt_time_code = 1.0e-9, .write_outputs = true, .initial_state_override = &state, .max_steps_override = 4U};
  const auto direct = runner.run(root + "/direct", options);
  options.max_steps_override = 3U;
  const auto first = runner.run(root + "/first", options);
  const std::filesystem::path marker =
      size > 1 ? first.shared_run_directory / "restart_003.complete" : first.restart_path;
  const auto resumed = runner.run(root + "/resumed", cosmosim::workflows::ReferenceWorkflowOptions{
      .write_outputs = true, .resume_checkpoint_path = marker, .max_steps_override = 1U});

  // 16 fine cells (mass, internal energy, count, ID), the record and the ranks with gas.
  const auto gather = [&](const std::filesystem::path& checkpoint) {
    const auto restored = cosmosim::io::readRestartCheckpointHdf5(checkpoint);
    std::vector<double> values(67, 0.0);
    for (std::size_t row = 0; row < restored.state.cells.size(); ++row) {
      const auto slot = [&](double x) { return static_cast<std::size_t>(x / (0.5 * L)); };
      const std::size_t i = slot(restored.state.cells.center_x_comoving[row]) +
          4U * slot(restored.state.cells.center_y_comoving[row]) + 8U * slot(restored.state.cells.center_z_comoving[row]);
      require(i < 16U, "fine cell inside the box", rank);
      values[i] += restored.state.cells.mass_code[row];
      values[16U + i] += restored.state.gas_cells.internal_energy_code[row];
      values[32U + i] += 1.0;
      // New cell IDs key random draws, so they must not depend on the rank count.
      values[51U + i] += static_cast<double>(restored.state.gas_cells.gas_cell_id[row]);
    }
    const cosmosim::physics::BlackHoleEngineStore store(restored.state);
    if (store.has(9203U)) {
      values[48] = static_cast<double>(store.get(9203U).mechanical_event_cursor);
      values[49] = store.get(9203U).pending_thermal_energy_code;
    }
    values[50] = restored.state.cells.size() > 0U ? 1.0 : 0.0;
    MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return values;
  };
  const std::vector<double> got = gather(direct.restart_path);
  const std::vector<double> again = gather(resumed.restart_path);
  for (std::size_t i = 0; i < 16U; ++i) require(got[32U + i] == 1.0, "both halves refined, each cell once", rank);
  require(size == 1 || got[50] >= 2.0, "the refined support is split between ranks", rank);
  require(got[48] > 0.0 && got[49] < 1.0e8, "feedback was applied", rank);
  // Fine cells 1 and 2 along x sit on either side of the black hole's face.
  require(got[16U + 1U] > 1.0e-3 && got[16U + 2U] > 1.0e-3, "energy reached both halves of the support", rank);
  for (std::size_t i = 0; i < 67U; ++i) require(again[i] == got[i], "resumed run equals the straight run", rank);

  const std::string reference = "integration_outputs/agn_split_reference.txt";
  if (size == 1) {
    std::ofstream out(reference);
    out.precision(17);
    for (std::size_t i = 0; i < 67U; ++i) out << got[i] << '\n';
  } else {
    std::ifstream in(reference);
    for (std::size_t i = 0; i < 67U; ++i) {
      double expected = 0.0;
      require(static_cast<bool>(in >> expected), "one-rank reference present", rank);
      if (i == 50U) continue;  // the number of ranks holding gas
      require(std::abs(got[i] - expected) <= 1.0e-12 * std::max(std::abs(expected), 1.0e-300),
              "matches the one-rank run at value " + std::to_string(i), rank);
    }
  }
}

// Order C6: black hole seeding, dynamical friction and mergers give the same
// result on any rank count. One epoch of the source bridge runs on a slab
// decomposition of a 4 kpc periodic box and is compared, particle by particle
// and cell by cell, with the same population on one rank. Halos, a bound BH
// pair and the friction background straddle the slab faces.
namespace c6 {

constexpr int k_n = 8;
constexpr double k_box = 4.0;

struct Particle {
  std::uint64_t id;
  core::ParticleSpecies species;
  std::array<double, 3> x;
  std::array<double, 3> v;
  double mass;
};

std::vector<Particle> population() {
  std::vector<Particle> out;
  std::uint64_t next = 1000U;
  std::uint64_t state = 0x2545f4914f6cdd1dULL;
  const auto uniform = [&state] {
    state ^= state << 13U;
    state ^= state >> 7U;
    state ^= state << 17U;
    return static_cast<double>(state >> 11U) * (1.0 / 9007199254740992.0);
  };
  const auto add = [&](core::ParticleSpecies s, std::array<double, 3> x, std::array<double, 3> v, double m) {
    out.push_back(Particle{next++, s, x, v, m});
  };
  for (int i = 0; i < 400; ++i) {
    add(i % 5 == 0 ? core::ParticleSpecies::kStar : core::ParticleSpecies::kDarkMatter,
        {k_box * uniform(), k_box * uniform(), k_box * uniform()},
        {200.0 * (uniform() - 0.5), 200.0 * (uniform() - 0.5), 200.0 * (uniform() - 0.5)}, 1.0e6);
  }
  // An unoccupied halo across the face at x = 2 (a 2- and 4-rank face).
  for (int i = 0; i <= 20; ++i) {
    add(core::ParticleSpecies::kDarkMatter, {1.70 + 0.03 * i, 1.25, 1.25}, {100.0 * (uniform() - 0.5), 100.0 * (uniform() - 0.5), 100.0 * (uniform() - 0.5)}, 2.0e6);
  }
  // An occupied halo across the periodic face.
  for (int i = 0; i <= 20; ++i) {
    add(core::ParticleSpecies::kDarkMatter, {std::fmod(3.70 + 0.03 * i, k_box), 2.75, 2.75},
        {100.0 * (uniform() - 0.5), 100.0 * (uniform() - 0.5), 100.0 * (uniform() - 0.5)}, 2.0e6);
  }
  // A bound BH pair across x = 2, a single BH inside the occupied halo and a
  // bound pair across the periodic face.
  const auto bh = [&](std::uint64_t id, std::array<double, 3> x, std::array<double, 3> v, double m) {
    out.push_back(Particle{id, core::ParticleSpecies::kBlackHole, x, v, m});
  };
  bh(90U, {1.99999, 3.25, 0.75}, {10.0, 0.1, 0.0}, 1.0e7);
  bh(91U, {2.00001, 3.25, 0.75}, {10.0, -0.1, 0.0}, 5.0e6);
  bh(92U, {3.90, 2.75, 2.75}, {0.0, 0.0, 30.0}, 1.0e7);
  bh(93U, {3.999995, 0.75, 3.25}, {0.0, 0.05, 0.0}, 2.0e6);
  bh(94U, {0.000005, 0.75, 3.25}, {0.0, -0.05, 0.0}, 8.0e6);
  return out;
}

int slabOf(double x, int slabs) { return std::min(slabs - 1, static_cast<int>(x / (k_box / slabs))); }

// The cells and particles of one slab (slabs == 1: everything). A rank >=
// slabs owns nothing and joins every collective.
core::SimulationState makeState(int slab, int slabs, std::uint32_t owner) {
  namespace phys = cosmosim::physics;
  core::SimulationState s;
  const double dx = k_box / k_n;
  if (slab < slabs) {
    const int nx = k_n / slabs;
    const std::size_t cells = static_cast<std::size_t>(nx) * k_n * k_n;
    s.resizePatches(1);
    s.patches.patch_id[0] = 1U + static_cast<std::uint64_t>(slab);
    s.patches.level[0] = 0;
    s.patches.first_cell[0] = 0U;
    s.patches.cell_count[0] = static_cast<std::uint32_t>(cells);
    s.patches.parent_patch_id[0] = 0U;
    s.patches.origin_x_comoving[0] = slab * nx * dx;
    s.patches.extent_x_comoving[0] = nx * dx;
    s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_box;
    s.patches.cell_dim_x[0] = static_cast<std::uint32_t>(nx);
    s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = k_n;
    s.patches.owning_rank[0] = owner;
    s.resizeCells(cells);
    std::vector<core::GasCellIdentityRecord> ids(cells);
    std::size_t r = 0;
    for (int k = 0; k < k_n; ++k) {
      for (int j = 0; j < k_n; ++j) {
        for (int i = slab * nx; i < (slab + 1) * nx; ++i, ++r) {
          const std::uint64_t id = 1U + static_cast<std::uint64_t>(i + k_n * (j + k_n * k));
          s.cells.center_x_comoving[r] = (i + 0.5) * dx;
          s.cells.center_y_comoving[r] = (j + 0.5) * dx;
          s.cells.center_z_comoving[r] = (k + 0.5) * dx;
          // The densest cell near the halo at x = 2 is on the far side of the face.
          const double mass = 1.0e7 * (1.0 + 1.0e-3 * static_cast<double>(i));
          s.cells.mass_code[r] = mass;
          s.cells.patch_index[r] = 0U;
          s.gas_cells.density_code[r] = mass / (dx * dx * dx);
          s.gas_cells.internal_energy_code[r] = 1.0e4;
          s.gas_cells.temperature_code[r] = 1.0e6;
          s.gas_cells.sound_speed_code[r] = 1.0e2;
          s.gas_cells.velocity_x_peculiar[r] = 10.0;
          s.gas_cells.gas_cell_id[r] = id;
          s.gas_cells.metal_mass_code[r] = 0.02 * mass;
          ids[r].gas_cell_id = id;
          ids[r].local_cell_row = static_cast<std::uint32_t>(r);
          ids[r].owning_patch_id = s.patches.patch_id[0];
        }
      }
    }
    s.gas_cell_identity.assign(std::move(ids));
    s.synchronizeGasCellIdentityCompatibilityMirrors();
  }
  const phys::CompositionLayout layout = phys::CompositionLayout::make({});
  s.gas_composition.configure(layout.descriptor(), s.cells.size());
  for (std::size_t r = 0; r < s.cells.size(); ++r) {
    const double m = s.cells.mass_code[r];
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kH), r, 0.74 * m);
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kHe), r, 0.24 * m);
    s.gas_composition.setValue(layout.elementLane(phys::ChemicalElement::kO), r, 0.02 * m);
  }
  std::vector<Particle> mine;
  for (const Particle& p : population()) {
    if (slab < slabs && slabOf(p.x[0], slabs) == slab) mine.push_back(p);
  }
  s.resizeParticles(mine.size());
  for (std::size_t i = 0; i < mine.size(); ++i) {
    s.particles.position_x_comoving[i] = mine[i].x[0];
    s.particles.position_y_comoving[i] = mine[i].x[1];
    s.particles.position_z_comoving[i] = mine[i].x[2];
    s.particles.velocity_x_peculiar[i] = mine[i].v[0];
    s.particles.velocity_y_peculiar[i] = mine[i].v[1];
    s.particles.velocity_z_peculiar[i] = mine[i].v[2];
    s.particles.mass_code[i] = mine[i].mass;
    s.particle_sidecar.particle_id[i] = mine[i].id;
    s.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(mine[i].species);
    s.particle_sidecar.owning_rank[i] = owner;
    ++s.species.count_by_species[static_cast<std::size_t>(mine[i].species)];
  }
  phys::BlackHoleEngineStore store(s);
  for (std::size_t i = 0; i < mine.size(); ++i) {
    if (mine[i].species == core::ParticleSpecies::kStar) {
      const std::size_t row = s.star_particles.size();
      s.star_particles.resize(row + 1U);
      s.star_particles.particle_index[row] = static_cast<std::uint32_t>(i);
    }
    if (mine[i].species != core::ParticleSpecies::kBlackHole) continue;
    const std::size_t row = s.black_holes.size();
    s.black_holes.resize(row + 1U);
    s.black_holes.particle_index[row] = static_cast<std::uint32_t>(i);
    s.black_holes.subgrid_mass_code[row] = mine[i].mass;
    phys::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = mine[i].mass;
    rec.flags = phys::kBhFlagInitialized;
    store.put(mine[i].id, rec);
  }
  if (s.black_holes.size() > 0U) store.store(s);
  s.rebuildSpeciesIndex();
  return s;
}

core::SimulationConfig config(int ranks) {
  const std::string text =
      "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n"
      "cosmology.box_size = 4.0 mpc\nnumerics.gravity_softening = 100.0 kpc\n"
      "physics.enable_black_hole_agn = true\nphysics.bh_engine_model = reference_v1\n"
      "physics.bh_supply_model = bondi\nphysics.agn_feedback_model = channels_v1\n"
      "physics.bh_kernel_radius_min_kpc_phys = 500.0\nphysics.bh_kernel_radius_max_kpc_phys = 1500.0\n"
      "physics.bh_kernel_target_gas_mass_code = 5.0e7\nphysics.bh_disk_viscous_time_years = 1.0e6\n"
      "physics.bh_dynamics_model = unresolved_chandrasekhar\nphysics.bh_df_neighbor_count = 16\n"
      "physics.bh_merger_model = bound_pair\n"
      "physics.bh_enable_seeding = true\nphysics.bh_seed_model = halo_fof\nphysics.bh_seed_cadence_steps = 1\n"
      "physics.bh_seed_halo_mass_threshold_code = 1.0e7\nphysics.bh_seed_mass_code = 1.0e5\n"
      "analysis.halo_fof_min_group_size = 16\nparallel.mpi_ranks_expected = " +
      std::to_string(ranks) + "\n";
  return core::loadFrozenConfigFromString(text, "c6_bridge").config;
}

// IDs equal to the birth keys: the same on every rank count.
class KeyIdRegistry final : public cosmosim::physics::ParticleIdPrecommit {
 public:
  bool fail_growth = false;
  std::vector<std::uint64_t> precommit(const core::SimulationState&,
                                       std::span<const std::uint64_t> keys) override {
    return {keys.begin(), keys.end()};
  }
  void preparePopulationGrowth(core::SimulationState&, std::size_t, core::ParticleSpecies) override {
    if (fail_growth) throw std::runtime_error("injected growth failure");
  }
};

struct Run {
  cosmosim::workflows::internal::RtBhAgnEpochReport report;
  bool threw = false;
  std::size_t scheduler_elements = 0U;
};

Run epoch(core::SimulationState& state, const par::MpiContext& mpi, int ranks, KeyIdRegistry& ids) {
  const core::SimulationConfig cfg = config(ranks);
  const core::UnitSystem units =
      core::makeUnitSystem(cfg.units.length_unit, cfg.units.mass_unit, cfg.units.velocity_unit);
  const double box = core::comovingMpcToCode(cfg, cfg.cosmology.box_size_mpc_comoving);
  cosmosim::workflows::internal::RtBhAgnSourceBridge bridge(cfg, units, mpi, {box, box, box}, true);
  core::HierarchicalTimeBinScheduler scheduler(2);
  scheduler.reset(static_cast<std::uint32_t>(state.particles.size()), 0U, 0U);
  const std::vector<std::uint8_t> owned(state.cells.size(), 1U);
  cosmosim::workflows::internal::RtBhAgnEpochInputs in;
  in.time_end_code = 1.0e-3;
  in.physical_seconds = 1.0e-3 * units.timeSiPerCode();
  in.step_index = 1U;
  in.interval_index = 1U;
  in.owned_leaf_mask = owned;
  in.particle_scheduler = &scheduler;
  in.id_precommit = &ids;
  Run out;
  try {
    out.report = bridge.executeDiscreteEpoch(state, in);
  } catch (const std::exception& e) {
    out.threw = true;
    if (!ids.fail_growth && mpi.worldRank() == 0) std::cerr << "epoch failed: " << e.what() << "\n";
  }
  out.scheduler_elements = scheduler.elementCount();
  return out;
}

bool close(double a, double b, double scale) { return std::abs(a - b) <= 1.0e-10 * std::max(scale, std::abs(b)); }

std::size_t particleRow(const core::SimulationState& s, std::uint64_t id) {
  return static_cast<std::size_t>(std::find(s.particle_sidecar.particle_id.begin(),
                                            s.particle_sidecar.particle_id.end(), id) -
                                  s.particle_sidecar.particle_id.begin());
}

std::uint64_t sumOverRanks(std::uint64_t value) {
#if COSMOSIM_ENABLE_MPI
  std::uint64_t total = 0U;
  MPI_Allreduce(&value, &total, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  return total;
#else
  return value;
#endif
}

double sumOverRanks(double value) {
#if COSMOSIM_ENABLE_MPI
  double total = 0.0;
  MPI_Allreduce(&value, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return total;
#else
  return value;
#endif
}

void compare(const core::SimulationState& local, const core::SimulationState& full, int rank,
             const std::string& label) {
  namespace phys = cosmosim::physics;
  const phys::BlackHoleEngineStore mine(local);
  const phys::BlackHoleEngineStore reference(full);
  for (std::size_t i = 0; i < local.particles.size(); ++i) {
    const std::uint64_t id = local.particle_sidecar.particle_id[i];
    const std::size_t j = particleRow(full, id);
    require(j < full.particles.size(), label + ": particle " + std::to_string(id) + " not in the reference", rank);
    if (j >= full.particles.size()) continue;
    const std::string what = label + ": particle " + std::to_string(id);
    require(close(local.particles.mass_code[i], full.particles.mass_code[j], 1.0), what + " mass", rank);
    require(close(local.particles.position_x_comoving[i], full.particles.position_x_comoving[j], k_box) &&
                close(local.particles.position_y_comoving[i], full.particles.position_y_comoving[j], k_box) &&
                close(local.particles.position_z_comoving[i], full.particles.position_z_comoving[j], k_box),
            what + " position", rank);
    require(close(local.particles.velocity_x_peculiar[i], full.particles.velocity_x_peculiar[j], 100.0) &&
                close(local.particles.velocity_y_peculiar[i], full.particles.velocity_y_peculiar[j], 100.0) &&
                close(local.particles.velocity_z_peculiar[i], full.particles.velocity_z_peculiar[j], 100.0),
            what + " velocity " + std::to_string(local.particles.velocity_x_peculiar[i]) + " " +
                std::to_string(local.particles.velocity_y_peculiar[i]) + " vs " +
                std::to_string(full.particles.velocity_x_peculiar[j]) + " " +
                std::to_string(full.particles.velocity_y_peculiar[j]) + " dx " +
                std::to_string(local.particles.velocity_x_peculiar[i] - full.particles.velocity_x_peculiar[j]),
            rank);
    if (local.particle_sidecar.species_tag[i] != static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole)) {
      continue;
    }
    require(mine.has(id) && reference.has(id), what + " BH record", rank);
    if (!mine.has(id) || !reference.has(id)) continue;
    const auto a = mine.get(id);
    const auto b = reference.get(id);
    require(close(a.horizon_mass_code, b.horizon_mass_code, 1.0) && close(a.disk_mass_code, b.disk_mass_code, 1.0) &&
                close(a.gw_energy_code, b.gw_energy_code, 1.0) &&
                close(a.captured_metal_mass_code, b.captured_metal_mass_code, 1.0) && a.flags == b.flags &&
                a.seed_halo_key == b.seed_halo_key,
            what + " record values", rank);
    for (std::size_t e = 0; e < cosmosim::physics::k_chemical_element_count; ++e) {
      require(close(a.captured_element_mass_code[e], b.captured_element_mass_code[e], 1.0),
              what + " captured element " + std::to_string(e), rank);
    }
  }
  for (std::size_t r = 0; r < local.cells.size(); ++r) {
    const std::uint64_t id = local.gas_cells.gas_cell_id[r];
    const auto j = full.rowForGasCellId(id);
    const std::string what = label + ": cell " + std::to_string(id);
    require(close(local.cells.mass_code[r], full.cells.mass_code[*j], 1.0) &&
                close(local.gas_cells.internal_energy_code[r], full.gas_cells.internal_energy_code[*j], 1.0) &&
                close(local.gas_cells.velocity_x_peculiar[r], full.gas_cells.velocity_x_peculiar[*j], 100.0) &&
                close(local.gas_cells.metal_mass_code[r], full.gas_cells.metal_mass_code[*j], 1.0),
            what, rank);
  }
}

double gasElements(const core::SimulationState& s) {
  double total = 0.0;
  for (std::size_t lane = 0; lane < 3U; ++lane) {
    const auto element = lane == 0U ? cosmosim::physics::ChemicalElement::kH
        : lane == 1U                ? cosmosim::physics::ChemicalElement::kHe
                                    : cosmosim::physics::ChemicalElement::kO;
    const auto layout = cosmosim::physics::CompositionLayout::fromDescriptor(s.gas_composition.descriptor());
    for (std::size_t r = 0; r < s.cells.size(); ++r) {
      total += s.gas_composition.value(layout.elementLane(element), r);
    }
  }
  return total;
}

void test(const par::MpiContext& mpi, int rank, int size) {
  const par::MpiContext serial(false, 1, 0);
  // Every rank also runs the whole population alone.
  core::SimulationState full = makeState(0, 1, 0U);
  KeyIdRegistry ids;
  const Run reference = epoch(full, serial, 1, ids);
  require(!reference.threw, "one-rank epoch", rank);
  // The case exercises all three features.
  require(reference.report.engine.mergers == 2U,
          "reference merges two pairs, got " + std::to_string(reference.report.engine.mergers), rank);
  require(reference.report.seeded == 1U, "reference seeds one halo, got " + std::to_string(reference.report.seeded),
          rank);
  require(reference.report.engine.df_applied >= 3U,
          "reference applies friction, got " + std::to_string(reference.report.engine.df_applied), rank);
  if (size < 2) return;
  for (const int slabs : {size, size / 2}) {  // the second leaves ranks without cells or particles
    if (slabs < 1 || k_n % slabs != 0) continue;
    const std::string label = "c6 slabs=" + std::to_string(slabs);
    core::SimulationState local = makeState(rank, slabs, static_cast<std::uint32_t>(rank));
    const std::size_t before = local.particles.size();
    KeyIdRegistry local_ids;
    const Run run = epoch(local, mpi, size, local_ids);
    require(!run.threw, label + ": epoch", rank);
    if (run.threw) continue;
    compare(local, full, rank, label);
    require(sumOverRanks(local.particles.size()) == full.particles.size(), label + ": particle count", rank);
    require(sumOverRanks(run.report.engine.mergers) == reference.report.engine.mergers, label + ": mergers", rank);
    require(sumOverRanks(run.report.seeded) == reference.report.seeded, label + ": seeded", rank);
    require(sumOverRanks(run.report.removed_particle_ids.size()) == reference.report.removed_particle_ids.size(),
            label + ": removed", rank);
    require(run.scheduler_elements == local.particles.size(), label + ": scheduler elements", rank);
    require(before > 0U || rank >= slabs, label + ": owned rank has particles", rank);

    // A failure on rank 0 while seeding is staged: every rank throws and no
    // rank has seeded anything.
    core::SimulationState failing = makeState(rank, slabs, static_cast<std::uint32_t>(rank));
    KeyIdRegistry bad;
    bad.fail_growth = run.report.seeded > 0U;  // only the rank that would seed fails
    const Run failed = epoch(failing, mpi, size, bad);
    require(failed.threw, label + ": every rank refuses the injected seeding failure", rank);
    std::size_t bhs = 0U;
    for (const std::uint32_t tag : failing.particle_sidecar.species_tag) {
      bhs += tag == static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole) ? 1U : 0U;
    }
    // Mergers committed before seeding; the seed did not.
    require(sumOverRanks(bhs) == 3U, label + ": BH count after the refused seeding", rank);
    require(sumOverRanks(failing.particles.size()) + 1U == full.particles.size(),
            label + ": particle count after the refused seeding", rank);
    // Gas minus the successful run is what the seed would have taken.
    require(sumOverRanks(gasElements(failing) - gasElements(local)) > 0.0,
            label + ": the refused seed left the gas elements in place", rank);
  }
}

#if COSMOSIM_ENABLE_HDF5
// Order A31: one halo is seeded once, so a merger needs two dark matter halos.
// This IC is the generated isolated one (gas cells on a line, 36 dark matter
// particles at rest, here with 8 cells so 4 ranks get aligned patches) with the dark matter split into two separate clumps of 18.
void writeTwoHaloIc(const core::SimulationConfig& config, const std::filesystem::path& path) {
  const core::UnitSystem units =
      core::makeUnitSystem(config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
  const double box = core::comovingMpcToCode(config, config.cosmology.box_size_mpc_comoving);
  constexpr std::size_t k_gas = 8U;
  constexpr std::size_t k_dm = 36U;
  std::vector<double> gas_position, dm_position, gas_velocity, density;
  std::vector<std::uint64_t> gas_id, dm_id;
  for (std::size_t i = 0; i < k_gas; ++i) {
    gas_position.insert(gas_position.end(), {box * (static_cast<double>(i) + 0.5) / k_gas, 0.5 * box, 0.5 * box});
    gas_velocity.insert(gas_velocity.end(), {10.0, 0.0, 0.0});
    gas_id.push_back(1U + i);
  }
  const std::vector<double> gas_mass(k_gas, units.massSiToCode(1.0e34));
  density.assign(k_gas, gas_mass[0] / (box * box * box / k_gas));
  const std::vector<double> energy(k_gas, 1.5);
  for (std::size_t i = 0; i < k_dm; ++i) {
    const double start = i < k_dm / 2U ? 0.125 : 0.625;
    dm_position.insert(dm_position.end(),
                       {box * (start + static_cast<double>(i % (k_dm / 2U)) / 72.0), 0.25 * box, 0.25 * box});
    dm_id.push_back(1U + k_gas + i);
  }
  std::vector<double> dm_velocity(3U * k_dm, 0.0);
  // Two more particles 6.8 Mpc apart, closing at 16000 km/s: they come within
  // the linking length (about 3 Mpc) only after the step-4 checkpoint. They sit
  // off one end of the gas line, so that they get a gas cell and not the merged
  // black hole (at the middle), which would mark their halo as seeded, so a third
  // halo is seeded after the resume.
  for (const double side : {-1.0, 1.0}) {
    dm_position.insert(dm_position.end(), {box * (0.094 + side * 0.068), 0.84 * box, 0.5 * box});
    dm_velocity.insert(dm_velocity.end(), {-side * 8000.0, 0.0, 0.0});
    dm_id.push_back(1U + k_gas + dm_id.size());
  }
  constexpr std::size_t k_all_dm = k_dm + 2U;
  const std::vector<double> dm_mass(k_all_dm, units.massSiToCode(1.0e36));

  const auto attribute = [](hid_t object, const char* name, hid_t type, const void* values, hsize_t count) {
    const hid_t space = count == 0U ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &count, nullptr);
    const hid_t handle = H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    CHUI_REQUIRE(handle >= 0 && H5Awrite(handle, type, values) >= 0);
    H5Aclose(handle);
    H5Sclose(space);
  };
  const auto dataset = [](hid_t group, const char* name, hid_t type, const void* values, hsize_t rows,
                          hsize_t columns) {
    const std::array<hsize_t, 2> shape{rows, columns};
    const hid_t space = H5Screate_simple(columns == 1U ? 1 : 2, shape.data(), nullptr);
    const hid_t handle = H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    CHUI_REQUIRE(handle >= 0 && H5Dwrite(handle, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0);
    H5Dclose(handle);
    H5Sclose(space);
  };
  const hid_t file = H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t header = H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  const std::array<std::uint32_t, 6> here{k_gas, k_all_dm, 0, 0, 0, 0};
  const std::array<std::uint64_t, 6> total{k_gas, k_all_dm, 0, 0, 0, 0};
  const std::array<double, 6> mass_table{};
  const double one = 1.0;
  const double zero = 0.0;
  const std::int32_t files = 1;
  const double omega_matter = 0.31;
  const double omega_lambda = 0.69;
  const double hubble = 0.677;
  attribute(header, "NumPart_ThisFile", H5T_NATIVE_UINT32, here.data(), 6);
  attribute(header, "NumPart_Total", H5T_NATIVE_UINT64, total.data(), 6);
  attribute(header, "MassTable", H5T_NATIVE_DOUBLE, mass_table.data(), 6);
  attribute(header, "Time", H5T_NATIVE_DOUBLE, &one, 0);
  attribute(header, "Redshift", H5T_NATIVE_DOUBLE, &zero, 0);
  attribute(header, "BoxSize", H5T_NATIVE_DOUBLE, &box, 0);
  attribute(header, "NumFilesPerSnapshot", H5T_NATIVE_INT32, &files, 0);
  attribute(header, "Omega0", H5T_NATIVE_DOUBLE, &omega_matter, 0);
  attribute(header, "OmegaLambda", H5T_NATIVE_DOUBLE, &omega_lambda, 0);
  attribute(header, "HubbleParam", H5T_NATIVE_DOUBLE, &hubble, 0);
  H5Gclose(header);
  const hid_t gas = H5Gcreate2(file, "PartType0", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  dataset(gas, "Coordinates", H5T_NATIVE_DOUBLE, gas_position.data(), k_gas, 3);
  dataset(gas, "Velocities", H5T_NATIVE_DOUBLE, gas_velocity.data(), k_gas, 3);
  dataset(gas, "ParticleIDs", H5T_NATIVE_UINT64, gas_id.data(), k_gas, 1);
  dataset(gas, "Masses", H5T_NATIVE_DOUBLE, gas_mass.data(), k_gas, 1);
  dataset(gas, "Density", H5T_NATIVE_DOUBLE, density.data(), k_gas, 1);
  dataset(gas, "InternalEnergy", H5T_NATIVE_DOUBLE, energy.data(), k_gas, 1);
  H5Gclose(gas);
  const hid_t dm = H5Gcreate2(file, "PartType1", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  dataset(dm, "Coordinates", H5T_NATIVE_DOUBLE, dm_position.data(), k_all_dm, 3);
  dataset(dm, "Velocities", H5T_NATIVE_DOUBLE, dm_velocity.data(), k_all_dm, 3);
  dataset(dm, "ParticleIDs", H5T_NATIVE_UINT64, dm_id.data(), k_all_dm, 1);
  dataset(dm, "Masses", H5T_NATIVE_DOUBLE, dm_mass.data(), k_all_dm, 1);
  H5Gclose(dm);
  CHUI_REQUIRE(H5Fclose(file) >= 0);
}
#endif

// A .param.txt run with seeding, friction and mergers enabled through the
// reference workflow: a run resumed from the step-4 checkpoint ends in the same
// state as the uninterrupted run.
void testWorkflowRestart(int rank, int size) {
#if COSMOSIM_ENABLE_HDF5
  const std::filesystem::path ic = std::filesystem::absolute(
      "integration_outputs/c6_two_halo_np" + std::to_string(size) + ".hdf5");
  // Source units of the IC: the deck's default code units.
  const core::UnitSystem units = core::makeUnitSystem("mpc", "msun", "km_s");
  std::ostringstream bridge;
  bridge.precision(17);
  bridge << "ic_bridge_source_length_unit_to_si = " << units.lengthCodeToSi(1.0) << "\n"
         << "ic_bridge_source_mass_unit_to_si = " << units.massCodeToSi(1.0) << "\n"
         << "ic_bridge_source_velocity_unit_to_si = " << units.velocityCodeToSi(1.0) << "\n"
         << "ic_bridge_coordinate_frame = comoving\nic_bridge_velocity_convention = physical_peculiar\n";
  for (const char* quantity : {"length", "mass", "velocity"}) {
    bridge << "ic_bridge_" << quantity << "_hubble_exponent = 0\n"
           << "ic_bridge_" << quantity << "_scale_factor_exponent = 0\n";
  }
  const std::string deck =
      std::string() +
      "schema_version = 1\n"
      "\n"
      "[mode]\n"
      "mode = isolated_galaxy\n"
      "ic_file = " + ic.string() + "\n"
      "ic_convention = gadget_arepo_bridge_v1\n" + bridge.str() +
      ""
      "\n"
      "[numerics]\n"
      "time_begin_code = 0.0\n"
      "time_end_code = 6.0e-4\n"
      "max_global_steps = 8\n"
      "hierarchical_max_rung = 0\n"
      "gravity_solver = treepm\n"
      "hydro_solver = godunov_fv\n"
      "treepm_pm_grid = 16\n"
      "treepm_asmth_cells = 4.0\n"
      "treepm_rcut_cells = 7.0\n"
      "gravity_softening = 1500.0 kpc\n"
      "treepm_enable_window_deconvolution = false\n"
      "\n"
      "[physics]\n"
      "enable_black_hole_agn = true\n"
      "bh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\n"
      "bh_kernel_radius_min_kpc_phys = 500.0\n"
      "bh_kernel_radius_max_kpc_phys = 20000.0\n"
      "bh_kernel_target_gas_mass_code = 1.0e-3\n"
      "bh_disk_model = scalar_reservoir\n"
      "bh_disk_viscous_time_years = 1.0e7\n"
      "bh_dynamics_model = unresolved_chandrasekhar\n"
      "bh_df_neighbor_count = 8\n"
      "bh_merger_model = bound_pair\n"
      // Wide enough for the two halos' seeds (about 31 Mpc apart), which are at
      // rest relative to each other.
      "bh_merger_radius_softening_factor = 25.0\n"
      "bh_enable_seeding = true\n"
      "bh_seed_model = halo_fof\n"
      "bh_seed_cadence_steps = 2\n"
      "bh_seed_halo_mass_threshold_code = 1.0e-6\n"
      "bh_seed_mass_code = 1.0e3\n"
      "agn_feedback_model = channels_v1\n"
      "agn_thermal_efficiency = 0.005\n"
      "\n"
      "[analysis]\n"
      "enable_halo_workflow = false\n"
      "halo_fof_linking_length_factor = 0.2\n"
      "halo_fof_min_group_size = 2\n"
      "\n"
      "[output]\n"
      "run_name = c6_restart_np" + std::to_string(size) + "\n"
      "output_directory = integration_outputs\n"
      "output_stem = snapshot\n"
      "restart_stem = restart\n"
      "snapshot_interval_steps = 0\n"
      "snapshot_interval_time_code = 1.0e-4\n"
      "write_restarts = true\n"
      "\n"
      "[parallel]\n"
      "mpi_ranks_expected = " + std::to_string(size) + "\n"
      "omp_threads = 1\n"
      "gpu_devices = 0\n"
      "deterministic_reduction = true\n";
  const auto frozen = core::loadFrozenConfigFromString(deck, "c6_restart_deck");
  if (rank == 0) {
    std::filesystem::create_directories(ic.parent_path());
    writeTwoHaloIc(frozen.config, ic);
  }
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::filesystem::path root = "integration_outputs/c6_restart_np" + std::to_string(size);
  // Committed snapshots are never overwritten, so start from an empty tree.
  if (rank == 0) std::filesystem::remove_all(root);
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  cosmosim::workflows::ReferenceWorkflowOptions direct_options;
  direct_options.max_steps_override = 8U;
  const auto direct = runner.run(root / "direct", direct_options);
  cosmosim::workflows::ReferenceWorkflowOptions first_options;
  first_options.max_steps_override = 4U;
  const auto first = runner.run(root / "first", first_options);
  require(!first.restart_path.empty(), "c6 restart: a checkpoint was written", rank);
  if (first.restart_path.empty()) return;
  const cosmosim::io::RestartReadResult checkpoint = cosmosim::io::readRestartCheckpointHdf5(first.restart_path);
  cosmosim::workflows::ReferenceWorkflowOptions resume_options;
  resume_options.restart_state_override = &checkpoint;
  resume_options.max_steps_override = 4U;
  const auto resumed = runner.run(root / "resumed", resume_options);
  require(direct.global_particle_count == resumed.global_particle_count && direct.global_particle_count > 0U,
          "c6 restart: particle count", rank);
  std::size_t bhs = 0U;
  for (const std::uint32_t tag : checkpoint.state.particle_sidecar.species_tag) {
    bhs += tag == static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole) ? 1U : 0U;
  }
  require(sumOverRanks(static_cast<std::uint64_t>(bhs)) > 0U, "c6 restart: seeded before the checkpoint", rank);
  require(sumOverRanks(static_cast<std::uint64_t>(cosmosim::physics::retiredParticleIds(checkpoint.state).size())) > 0U,
          "c6 restart: a merger happened before the checkpoint", rank);
  require(direct.final_state_digest == resumed.final_state_digest, "c6 restart: final state digest", rank);
  // Live and merged-away black holes: one more of them means a seed was made.
  const auto blackHolesEver = [](const core::SimulationState& state) {
    std::uint64_t n = cosmosim::physics::retiredParticleIds(state).size();
    for (const std::uint32_t tag : state.particle_sidecar.species_tag) {
      n += tag == static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole) ? 1U : 0U;
    }
    return sumOverRanks(n);
  };
  require(!resumed.restart_path.empty(), "c6 restart: the resumed run wrote a checkpoint", rank);
  if (resumed.restart_path.empty()) return;
  const std::uint64_t at_checkpoint = blackHolesEver(checkpoint.state);
  const std::uint64_t at_end =
      blackHolesEver(cosmosim::io::readRestartCheckpointHdf5(resumed.restart_path).state);
  if (rank == 0) std::cout << "c6 restart: black holes ever " << at_checkpoint << " -> " << at_end << std::endl;
  require(at_end > at_checkpoint, "c6 restart: a seed was made after the resume", rank);
#else
  (void)rank;
  (void)size;
#endif
}

}  // namespace c6

// C14: the jet tracer mixing and diluting on a refined run, on 1, 2 and 4
// ranks. Four root patches along x, the black hole on the face of the middle two,
// which alone are refined. A momentum jet tags the fine cells in its cones, and
// a uniform flow along +x then carries that material across the rank faces and
// through the coarse/fine interface. The one-rank run writes the reference.
// With `square` the four patches form a 2x2 block in (y, z), two refined below
// two coarse. y and z lead the Morton key, so on 4 ranks each rank owns one
// patch and on 2 ranks a z half, and the jet gas crosses every rank face.
// (In the row along x, startup placement leaves nearly every patch on rank 0.)
void testAgnJetTracerMixing(int rank, int size, bool square) {
  constexpr double L = 0.001;
  const std::string text =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[cosmology]\nbox_size_x = " + std::string(square ? "0.001" : "0.004") +
      "\nbox_size_y = " + std::string(square ? "0.002" : "0.001") + "\nbox_size_z = " + std::string(square ? "0.002" : "0.001") + "\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.000000006\nmax_global_steps = 5\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\namr_regrid_mode = automatic\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 1.0e30\n\n[physics]\n"
      "enable_cooling = true\nenable_black_hole_agn = true\nbh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\n"
      "bh_kernel_radius_min_kpc_phys = 0.0008\nbh_kernel_radius_max_kpc_phys = 0.0008\n"
      "bh_kernel_target_gas_mass_code = 1.0e8\nagn_feedback_model = channels_v1\n"
      "agn_thermal_mode = reservoir\nagn_thermal_delta_t_k = 10\nagn_thermal_efficiency = 0.005\n"
      "agn_jet_efficiency = 0.01\nagn_jet_half_opening_deg = 60\nagn_jet_tracer = true\n"
      "thermochemistry_backend = equilibrium_primordial\nmetal_species_mode = core_elements\n"
      "thermochemistry_allow_unqualified_rates = true\nuv_background_model = none\n"
      "agn_refinement_enabled = true\nagn_refinement_injection_cells = 4\n\n[output]\n"
      "run_name = agn_jet_mixing\noutput_directory = out\noutput_stem = snapshot\n"
      "restart_stem = restart\nwrite_restarts = true\nrestart_interval_steps = 1\n\n"
      "[parallel]\nmpi_ranks_expected = " + std::to_string(size) +
      "\nomp_threads = 1\ngpu_devices = 0\ndeterministic_reduction = true\n"
      "decomposition_runtime_rebalance_enabled = false\n";

  constexpr std::uint32_t k_roots = 4U;
  // Each root patch is 2x2x2 cells: with one-cell patches, four ranks stop in
  // the fine-to-coarse exchange (with or without the tracer).
  constexpr std::uint32_t k_cells = 8U * k_roots;
  core::SimulationState state;
  state.resizeParticles(k_cells + 1U);
  state.resizeCells(k_cells);
  state.resizePatches(k_roots);
  const double mass = 1.0e15 * L * L * L;
  state.species.count_by_species.fill(0);
  std::vector<core::GasCellIdentityRecord> identities;
  for (std::uint32_t root = 0; root < k_roots; ++root) {
    const std::uint32_t owner = root * static_cast<std::uint32_t>(size) / k_roots;
    state.patches.patch_id[root] = 9101U + root;
    state.patches.first_cell[root] = 8U * root;
    state.patches.cell_count[root] = 8U;
    state.patches.owning_rank[root] = owner;
    // Patch position in units of L.
    const std::uint32_t px = square ? 0U : root;
    const std::uint32_t py = square ? root % 2U : 0U;
    const std::uint32_t pz = square ? root / 2U : 0U;
    state.patches.origin_x_comoving[root] = px * L;
    state.patches.origin_y_comoving[root] = py * L;
    state.patches.origin_z_comoving[root] = pz * L;
    state.patches.extent_x_comoving[root] = state.patches.extent_y_comoving[root] =
        state.patches.extent_z_comoving[root] = L;
    state.patches.cell_dim_x[root] = state.patches.cell_dim_y[root] = state.patches.cell_dim_z[root] = 2U;
    for (std::uint32_t local = 0; local < 8U; ++local) {
      const std::uint32_t c = 8U * root + local;
      const double x = (px + 0.25 + 0.5 * (local % 2U)) * L;
      const double y = (py + 0.25 + 0.5 * ((local / 2U) % 2U)) * L;
      const double z = (pz + 0.25 + 0.5 * (local / 4U)) * L;
      state.particles.position_x_comoving[c] = state.cells.center_x_comoving[c] = x;
      state.particles.position_y_comoving[c] = state.cells.center_y_comoving[c] = y;
      state.particles.position_z_comoving[c] = state.cells.center_z_comoving[c] = z;
      state.particles.mass_code[c] = state.cells.mass_code[c] = mass / 8.0;
      state.particle_sidecar.species_tag[c] = static_cast<std::uint32_t>(core::ParticleSpecies::kGas);
      state.particle_sidecar.owning_rank[c] = owner;
      state.cells.patch_index[c] = root;
      state.gas_cells.gas_cell_id[c] = 9301U + c;
      state.gas_cells.parent_particle_id[c] = 9201U + c;
      state.gas_cells.density_code[c] = 1.0e15;
      state.gas_cells.pressure_code[c] = 1.0e3;
      state.gas_cells.internal_energy_code[c] = 1.0e-3;
      state.gas_cells.temperature_code[c] = 100.0;
      state.gas_cells.sound_speed_code[c] = 1.0e-3;
      // About a fiftieth of a fine cell per step.
      if (square) {
        state.gas_cells.velocity_y_peculiar[c] = 0.0;
        state.gas_cells.velocity_z_peculiar[c] = 3.5e3;
      } else {
        state.gas_cells.velocity_x_peculiar[c] = 5.0e3;
      }
      identities.push_back({.gas_cell_id = 9301U + c, .parent_particle_id = 9201U + c,
                            .owning_patch_id = 9101U + root, .local_cell_row = c});
    }
  }
  state.particles.position_x_comoving[k_cells] = (square ? 0.47 : 1.97) * L;
  state.particles.position_y_comoving[k_cells] = (square ? 0.97 : 0.48) * L;
  // Low enough that the kernel does not refine the two upper patches.
  state.particles.position_z_comoving[k_cells] = (square ? 0.12 : 0.47) * L;
  state.particles.mass_code[k_cells] = 1.0e10;
  state.particle_sidecar.species_tag[k_cells] = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
  for (std::uint32_t i = 0; i <= k_cells; ++i) {
    state.particle_sidecar.particle_id[i] = 9201U + i;
    state.particle_sidecar.sfc_key[i] = 9201U + i;
  }
  const std::uint64_t bh_id = 9201U + k_cells;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kGas)] = k_cells;
  state.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kBlackHole)] = 1;
  state.black_holes.resize(1);
  state.black_holes.particle_index[0] = k_cells;
  state.black_holes.host_cell_index[0] = 8U;
  state.black_holes.subgrid_mass_code[0] = 1.0e10;
  state.rebuildSpeciesIndex();
  state.replaceGasCellIdentityRecords(std::move(identities));
  {
    cosmosim::physics::BlackHoleEngineStore store(state);
    cosmosim::physics::BlackHoleEngineRecord record{};
    record.horizon_mass_code = 1.0e10;
    record.pending_thermal_energy_code = 1.0e8;
    // Smaller in the square: a cell's kinetic energy millions of times the
    // energy a later jet releases fails the AGN closure check by roundoff.
    record.pending_jet_energy_code = square ? 1.0e9 : 1.0e12;
    // In the square the jet points along y, through the face between the two
    // lower patches, so the black hole can sit low in z.
    record.disk_angular_momentum_code = {0.0, square ? 1.0 : 0.0, square ? 0.0 : 1.0};
    store.put(bh_id, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  const auto frozen = core::loadFrozenConfigFromString(text, "agn_jet_mixing");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const std::string name = square ? "agn_jet_faces" : "agn_jet_mixing";
  const std::string root = "integration_outputs/" + name + "_np" + std::to_string(size);
  if (rank == 0) std::filesystem::remove_all(root);
  MPI_Barrier(MPI_COMM_WORLD);
  cosmosim::workflows::ReferenceWorkflowOptions options{
      .dt_time_code = 1.0e-9, .write_outputs = true, .initial_state_override = &state, .max_steps_override = 5U};
  const auto direct = runner.run(root + "/direct", options);

  // Slots an eighth of a root patch wide: every cell centre has its own.
  const std::size_t k_nx = square ? 8U : 32U, k_ny = square ? 16U : 8U, k_nz = k_ny;
  const std::size_t k_slots = k_nx * k_ny * k_nz;
  std::vector<double> values(3U * k_slots, 0.0);  // jet mass, gas mass, cell count
  std::vector<int> owner(k_slots, -1);
  {
    auto restored = cosmosim::io::readRestartCheckpointHdf5(direct.restart_path);
    const auto layout = cosmosim::physics::CompositionLayout::make(
        cosmosim::physics::compositionLayoutRequestFromConfig(frozen.config.physics));
    require(cosmosim::physics::restoreGasCompositionFromModuleSidecar(restored.state, layout),
            "checkpoint carries the gas composition", rank);
    const std::uint32_t lane = layout.descriptor().jet_tracer_lane;
    if (square) require(restored.state.cells.size() > 0U, "every rank holds gas", rank);
    for (std::size_t row = 0; row < restored.state.cells.size(); ++row) {
      const auto slot = [&](double x) { return static_cast<std::size_t>(x / (0.125 * L)); };
      const std::size_t i = slot(restored.state.cells.center_x_comoving[row]) +
          k_nx * (slot(restored.state.cells.center_y_comoving[row]) +
                  k_ny * slot(restored.state.cells.center_z_comoving[row]));
      require(i < k_slots, "cell inside the box", rank);
      values[i] += restored.state.gas_composition.value(lane, row);
      values[k_slots + i] += restored.state.cells.mass_code[row];
      values[2U * k_slots + i] += 1.0;
      owner[i] = rank;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  MPI_Allreduce(MPI_IN_PLACE, owner.data(), static_cast<int>(owner.size()), MPI_INT, MPI_MAX, MPI_COMM_WORLD);

  std::size_t cells = 0U, coarse = 0U, diluted = 0U;
  double coarse_jet = 0.0;
  for (std::size_t i = 0; i < k_slots; ++i) {
    if (values[2U * k_slots + i] == 0.0) continue;
    require(values[2U * k_slots + i] == 1.0, "one cell per slot", rank);
    ++cells;
    const double x = values[i] / values[k_slots + i];
    require(x >= 0.0 && x <= 1.0 + 1.0e-10, "jet fraction stays in [0, 1]", rank);
    if (x > 0.01 && x < 0.99) ++diluted;
    const std::size_t ix = i % k_nx, iz = i / (k_nx * k_ny);
    // Coarse: the outer patches of the row, the upper patches of the square.
    if (square ? iz >= 8U : (ix < 8U || ix >= 24U)) {
      ++coarse;
      coarse_jet += values[i];
    }
  }
  if (square) {
    // Rank faces with jet material on both sides. Centres are in eighths of a
    // patch; a fine cell sits on an odd slot and is 1 either side of it, a
    // coarse cell on an even slot and is 2.
    std::vector<std::pair<int, int>> pairs;
    std::size_t faces = 0U;
    const auto at = [&](std::size_t i) {
      return std::array<int, 3>{static_cast<int>(i % k_nx), static_cast<int>((i / k_nx) % k_ny),
                                static_cast<int>(i / (k_nx * k_ny))};
    };
    for (std::size_t i = 0; i < k_slots; ++i) {
      for (std::size_t j = i + 1U; j < k_slots; ++j) {
        if (owner[i] < 0 || owner[j] < 0 || owner[i] == owner[j] || values[i] <= 0.0 || values[j] <= 0.0) continue;
        const auto a = at(i), b = at(j);
        const int ha = a[0] % 2 == 1 ? 1 : 2, hb = b[0] % 2 == 1 ? 1 : 2;
        int touching = 0, overlapping = 0;
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          const int gap = std::abs(a[axis] - b[axis]);
          if (gap == ha + hb) ++touching;
          if (gap < std::max(ha, hb)) ++overlapping;
        }
        if (touching != 1 || overlapping != 2) continue;
        ++faces;
        const std::pair<int, int> pair{std::min(owner[i], owner[j]), std::max(owner[i], owner[j])};
        if (std::find(pairs.begin(), pairs.end(), pair) == pairs.end()) pairs.push_back(pair);
      }
    }
    if (rank == 0) {
      std::cout << "jet faces np=" << size << ": rank pairs=" << pairs.size() << " cell faces=" << faces << std::endl;
    }
    // 2x2 patches: one pair of ranks on 2 ranks, four neighbouring pairs on 4.
    const std::size_t expected = size == 1 ? 0U : (size == 2 ? 1U : 4U);
    require(pairs.size() == expected, "jet gas on both sides of every rank face", rank);
    require(size == 1 || faces >= 4U * expected, "several cell faces per rank face", rank);
  }
  if (rank == 0) {
    std::cout << "jet mixing np=" << size << ": cells=" << cells << " coarse=" << coarse << " diluted=" << diluted
              << " coarse_jet=" << coarse_jet << std::endl;
  }
  require(cells == 144U && coarse == 16U, "middle roots refined, outer roots coarse", rank);
  require(diluted > 0U, "advection diluted the tracer", rank);
  require(coarse_jet > 0.0, "the tracer crossed the coarse/fine interface", rank);

  const std::string reference = "integration_outputs/" + name + "_reference.txt";
  if (size == 1) {
    std::ofstream out(reference);
    out.precision(17);
    for (const double v : values) out << v << '\n';
  } else {
    std::ifstream in(reference);
    double worst = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      double expected = 0.0;
      require(static_cast<bool>(in >> expected), "one-rank reference present", rank);
      // Jet masses are compared on the scale of their cell's gas mass.
      const double scale = i < k_slots ? values[k_slots + i] : std::abs(expected);
      if (scale > 0.0) worst = std::max(worst, std::abs(values[i] - expected) / scale);
    }
    if (rank == 0) std::cout << "jet mixing np=" << size << ": worst difference from np1 " << worst << std::endl;
    require(worst <= 1.0e-12, "matches the one-rank run", rank);
  }
}

}  // namespace

#if COSMOSIM_ENABLE_MPI
extern "C" int MPI_Alltoall(const void* a, int b, MPI_Datatype c, void* d, int e, MPI_Datatype f, MPI_Comm g) {
  return faultAfter(PMPI_Alltoall(a, b, c, d, e, f, g));
}
extern "C" int MPI_Alltoallv(const void* a, const int* b, const int* c, MPI_Datatype d, void* e, const int* f,
                             const int* g, MPI_Datatype h, MPI_Comm i) {
  return faultAfter(PMPI_Alltoallv(a, b, c, d, e, f, g, h, i));
}
extern "C" int MPI_Allreduce(const void* a, void* b, int c, MPI_Datatype d, MPI_Op e, MPI_Comm f) {
  if (g_fault_fired) ++g_votes_after_fault;
  return PMPI_Allreduce(a, b, c, d, e, f);
}
#endif

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#else
  (void)argc;
  (void)argv;
#endif
  {
    const par::MpiContext mpi;
    const int rank = mpi.worldRank();
    const int size = std::max(1, mpi.worldSize());
    const std::string_view mode = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    if (mode == "agn_jet_mixing" || mode == "agn_jet_faces") {
      testAgnJetTracerMixing(rank, size, mode == "agn_jet_faces");
#if COSMOSIM_ENABLE_MPI
      MPI_Finalize();
#endif
      return g_failures == 0 ? 0 : 1;
    }
    if (mode == "agn_split" || mode == "agn_split_export") {
      testAgnSplitGasRefinedSupport(rank, size, mode == "agn_split_export" && argc > 2 ? argv[2] : "");
#if COSMOSIM_ENABLE_MPI
      MPI_Finalize();
#endif
      return g_failures == 0 ? 0 : 1;
    }
    testAgnRegridWithEmptyRank(rank, size);
    testAgnRegridWithEmptyRank(rank, size, true);
    testAgnRegridWithEmptyRank(rank, size, false, true);
    testAgnRegridWithEmptyRank(rank, size, true, false, true);
    testAgnRegridWithEmptyRank(rank, size, false, true, true);
    c6::test(mpi, rank, size);
    c6::testWorkflowRestart(rank, size);
    const std::vector<Leaf> all = tiling();
    std::vector<Leaf> mine;
    for (std::size_t i = 0; i < all.size(); ++i) {
      if (static_cast<int>(i % static_cast<std::size_t>(size)) == rank) mine.push_back(all[i]);
    }
    rad::RadiationTransportSettings settings;
    settings.boundary = core::RtBoundaryConfig::kPeriodic;
    settings.domain_origin_comoving = {0.0, 0.0, 0.0};
    settings.domain_extent_comoving = {1.0, 1.0, 1.0};
    settings.c_hat_code = 1.0;
    // Single-rank reference on every rank.
    const core::RadiationMomentSoa full = build(all);
    const rad::RadiationTopology ref_topology(full, settings);
    const rad::RadiationLevelSolver ref_solver(full, ref_topology, settings);
    rad::RadiationWorkState ref_rate;
    rad::RadiationStageDiagnostics ref_diag;
    require(ref_solver.transportRate(work(full), 1.0, false, ref_rate, ref_diag), "reference rate", rank);
    // Distributed.
    rad::RadiationTransportSettings dsettings = settings;
    dsettings.mpi = &mpi;
    const core::RadiationMomentSoa local = build(mine);
    const rad::RadiationTopology topology(local, dsettings);
    const rad::RadiationLevelSolver solver(local, topology, dsettings);
    rad::RadiationWorkState rate;
    rad::RadiationStageDiagnostics diag;
    require(solver.transportRate(work(local), 1.0, false, rate, diag), "distributed rate", rank);
    for (std::size_t li = 0; li < mine.size(); ++li) {
      const std::size_t gi = static_cast<std::size_t>(
          std::find_if(all.begin(), all.end(), [&](const Leaf& l) { return l.id == mine[li].id; }) - all.begin());
      for (std::size_t c = 0; c < 64U; ++c) {
        const std::size_t a = li * 64U + c;
        const std::size_t b = gi * 64U + c;
        const auto close = [](double x, double y) { return std::abs(x - y) <= 1.0e-13 * std::max(1.0, std::abs(y)); };
        require(close(rate.e[a], ref_rate.e[b]) && close(rate.gx[a], ref_rate.gx[b]) &&
                    close(rate.gy[a], ref_rate.gy[b]) && close(rate.gz[a], ref_rate.gz[b]),
                "distributed rate equals the single-rank rate (record " + std::to_string(mine[li].id) + ")", rank);
      }
    }
    if (size > 1) require(topology.haloSlotCount() > 0U, "remote ghosts are served by halo slots", rank);

    // Zero-work rank (A05-07): the last rank owns nothing.
    if (size > 1) {
      std::vector<Leaf> zmine;
      for (std::size_t i = 0; i < all.size(); ++i) {
        const int owner = static_cast<int>(i % static_cast<std::size_t>(size - 1));
        if (owner == rank && rank != size - 1) zmine.push_back(all[i]);
      }
      const core::RadiationMomentSoa zlocal = build(zmine);
      const rad::RadiationTopology ztopology(zlocal, dsettings);
      const rad::RadiationLevelSolver zsolver(zlocal, ztopology, dsettings);
      rad::RadiationWorkState zrate;
      rad::RadiationStageDiagnostics zdiag;
      require(zsolver.transportRate(work(zlocal), 1.0, false, zrate, zdiag), "zero-work layout rate", rank);
      for (std::size_t li = 0; li < zmine.size(); ++li) {
        const std::size_t gi = static_cast<std::size_t>(
            std::find_if(all.begin(), all.end(), [&](const Leaf& l) { return l.id == zmine[li].id; }) - all.begin());
        for (std::size_t c = 0; c < 64U; ++c) {
          require(std::abs(zrate.e[li * 64U + c] - ref_rate.e[gi * 64U + c]) <=
                      1.0e-13 * std::max(1.0, std::abs(ref_rate.e[gi * 64U + c])),
                  "zero-work layout reproduces the reference", rank);
        }
      }
    }

    // Governed construction and asymmetric low headroom (A05-05/06).
    {
      core::MemoryGovernor governor;
      rad::RadiationTransportSettings gsettings = dsettings;
      gsettings.governor = &governor;
      {
        const rad::RadiationTopology gtopology(local, gsettings);
        require(governor.snapshot().committed_bytes > 0U, "topology phases are leased", rank);
      }
      require(governor.snapshot().committed_bytes == 0U, "topology leases released at destruction", rank);
    }
    if (size > 1) {
      core::MemoryGovernorPolicy tight;
      tight.hard_limit_bytes = rank == 0 ? 1U : 0U;
      core::MemoryGovernor governor(tight);
      rad::RadiationTransportSettings gsettings = dsettings;
      gsettings.governor = &governor;
      bool refused = false;
      try {
        const rad::RadiationTopology gtopology(local, gsettings);
      } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("collective") != std::string::npos;
      }
      require(refused, "asymmetric low headroom refuses collectively on every rank", rank);
    }
    // One-rank failures through the whole runtime interval.
    {
      const rad::RadiationRuntimeSettings rs = runtimeSettings(mpi, settings);
      const core::SimulationState good = runtimeState(mine, rs);
      require(!refuses(rs, good, 0.05), "a healthy interval is accepted", rank);
      require(refuses(rs, good, rank == 0 ? -1.0 : 0.05), "bad dt on rank 0 refuses on every rank", rank);
      core::SimulationState foreign = good;
      if (rank == size - 1) foreign.radiation.spectral_definition_sha256.assign(64U, '0');
      require(refuses(rs, foreign, 0.05), "foreign spectrum on the last rank refuses on every rank", rank);
      namespace ph = cosmosim::physics;
      for (const char* phase : {"radiation.interval.prepare", "radiation.halo.pack", "radiation.reflux.pack",
                                "radiation.transport", "radiation.local_solve"}) {
        if (size == 1 && std::string(phase).ends_with(".pack")) continue;  // no exchange on one rank
        for (const int faulty : {0, size - 1}) {
          ph::setBhCollectiveFaultInjectionForTesting(
              ph::BhCollectiveFaultInjection{.phase = phase, .rank = faulty, .remaining = 1U});
          require(refuses(rs, good, 0.05),
                  std::string(phase) + " fault on rank " + std::to_string(faulty) + " refuses on every rank", rank);
          ph::setBhCollectiveFaultInjectionForTesting(std::nullopt);
        }
      }
      require(!refuses(rs, good, 0.05), "a clean retry after the faults is accepted", rank);
#if COSMOSIM_ENABLE_MPI
      // A communicator fault stays terminal: same type, and no further vote.
      for (int n = 1; size > 1 && n <= 24; ++n) {
        g_exchange_calls = 0;
        g_votes_after_fault = 0;
        g_fault_fired = false;
        g_fail_exchange = n;
        bool terminal = false;
        bool ordinary = false;
        rad::RadiationIntervalInputs in;
        in.dt_proper_code = 0.05;
        try {
          (void)rad::RadiationRuntime(rs).prepareInterval(good, in);
        } catch (const core::TerminalCommunicatorFault&) {
          terminal = true;
        } catch (const std::exception&) {
          ordinary = true;
        }
        const bool fired = g_fault_fired;
        const int votes = g_votes_after_fault;
        g_fail_exchange = 0;
        g_fault_fired = false;
        if (!fired) break;
        require(terminal && !ordinary && votes == 0,
                "fault at exchange " + std::to_string(n) + " stays terminal (votes after: " + std::to_string(votes) + ")",
                rank);
      }
#endif
    }
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return g_failures == 0 ? 0 : 1;
}

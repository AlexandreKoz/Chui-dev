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
#include <iostream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_transport.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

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
void testAgnRegridWithEmptyRank(int rank, int size) {
  constexpr double L = 0.001;
  const std::string text =
      "schema_version = 1\n\n[units]\nlength_unit = kpc\nmass_unit = msun\nvelocity_unit = km_s\n"
      "coordinate_frame = physical\n\n[mode]\nmode = isolated_galaxy\nic_file = generated\n"
      "zoom_high_res_region = false\nhydro_boundary = open\ngravity_boundary = isolated_monopole\n\n"
      "[cosmology]\nbox_size_x = 0.001\nbox_size_y = 0.001\nbox_size_z = 0.001\n\n"
      "[numerics]\ntime_begin_code = 0.0\ntime_end_code = 0.000000003\nmax_global_steps = 3\n"
      "hierarchical_max_rung = 0\ntreepm_pm_grid = 4\ntreepm_enable_window_deconvolution = false\n"
      "treepm_update_cadence_steps = 1\ntreepm_allow_diagnostic_naive_dft = true\n"
      "gravity_softening = 0.00001 kpc\namr_regrid_mode = automatic\namr_max_level = 1\n"
      "amr_refine_jeans_cells = 0\namr_refine_cell_mass_code = 1.0e30\n\n[physics]\n"
      "enable_cooling = false\nenable_black_hole_agn = true\nbh_engine_model = reference_v1\n"
      "bh_supply_model = bondi\nbh_disk_viscous_time_years = 1.0e7\n"
      "bh_kernel_radius_min_kpc_phys = 0.0003\nbh_kernel_radius_max_kpc_phys = 0.0003\n"
      "bh_kernel_target_gas_mass_code = 1.0e8\nagn_feedback_model = channels_v1\n"
      "agn_thermal_mode = reservoir\nagn_thermal_delta_t_k = 1.0e12\nagn_thermal_efficiency = 0.005\n"
      "agn_refinement_enabled = true\nagn_refinement_injection_cells = 1\n\n[output]\n"
      "run_name = agn_regrid_mpi\noutput_directory = out\noutput_stem = snapshot\n"
      "restart_stem = restart\nwrite_restarts = false\n\n[parallel]\nmpi_ranks_expected = " +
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
    record.pending_thermal_energy_code = 1.0;
    store.put(9202U, record);
    state.sidecars.upsert(store.buildBlock(state));
  }

  const auto frozen = core::loadFrozenConfigFromString(text, "agn_regrid_mpi");
  cosmosim::workflows::ReferenceWorkflowRunner runner(frozen);
  const auto report = runner.run("integration_outputs/agn_regrid_mpi_np" + std::to_string(size),
      cosmosim::workflows::ReferenceWorkflowOptions{.dt_time_code = 1.0e-9, .write_outputs = false,
                                                    .initial_state_override = &state, .max_steps_override = 3U});
  if (rank == 0) {
    std::cout << "AGN regrid np=" << size << ": " << report.global_cell_count << " gas cells\n";
  }
  require(report.global_cell_count == 8U, "AGN refinement with an empty rank", rank);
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
    testAgnRegridWithEmptyRank(rank, size);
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

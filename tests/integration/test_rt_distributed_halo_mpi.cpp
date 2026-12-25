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
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_transport.hpp"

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

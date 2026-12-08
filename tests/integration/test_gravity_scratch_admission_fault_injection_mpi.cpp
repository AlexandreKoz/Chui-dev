// Stabilization II (WP05): fault injection for the TreePM all-particle index
// scratch collective boundary (src/workflows/internal/gravity_scratch_admission.hpp).
//
// Every scenario injects at most one rank-local failure and requires a
// collective verdict: either every rank succeeds, or every rank throws (the
// faulting rank its own exception, its peers the collective-abort error).
// After each scenario all ranks must still agree on one allreduce, proving no
// rank was left inside, or skipped, a collective. The ctest TIMEOUT is the
// deadlock oracle. Registered at 2, 4 and 8 ranks.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/simulation_state_runtime.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "workflows/internal/gravity_scratch_admission.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace {

namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace wf = cosmosim::workflows;

int g_rank = 0;
int g_size = 1;

void require(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "[rank %d] requirement failed: %s\n", g_rank, what);
    std::abort();
  }
}

enum class Fault { kNone, kGovernorRefusal, kIndexOverflow, kMissingWorkspace };

struct Scenario {
  const char* name;
  Fault fault = Fault::kNone;
  int fault_rank = -1;
  // -1: every rank needs scratch; otherwise only this rank does.
  int only_needing_rank = -1;
};

enum class Outcome { kSucceeded, kOwnFailure, kPeerFailure };

Outcome runScenario(const Scenario& scenario, std::size_t particle_count) {
  const par::MpiContext mpi;
  core::ProfilerSession profiler(false);
  const wf::RuntimeServices services{.mpi_context = mpi, .profiler = profiler};
  const bool faulting = g_rank == scenario.fault_rank;
  core::MemoryGovernorPolicy policy;
  if (faulting && scenario.fault == Fault::kGovernorRefusal) policy.hard_limit_bytes = 64U;
  core::MemoryGovernor governor(policy);
  auto workspace = std::make_unique<core::TransientStepWorkspace>(&governor);
  const bool needed = scenario.only_needing_rank < 0 || g_rank == scenario.only_needing_rank;
  core::TransientStepWorkspace* view =
      faulting && scenario.fault == Fault::kMissingWorkspace ? nullptr : workspace.get();
  const std::uint64_t max_index = faulting && scenario.fault == Fault::kIndexOverflow
      ? static_cast<std::uint64_t>(particle_count) - 2U  // one index too many
      : wf::internal::k_gravity_local_index_max;
  Outcome outcome = Outcome::kSucceeded;
  try {
    const bool filled = wf::internal::admitAllParticleIndexScratchCollective(
        services, needed, view, particle_count, "test gravity scratch admission", max_index);
    require(filled == needed, "filled flag equals local need");
    if (filled) {
      const auto scratch = workspace->gravity_particle_index_scratch;
      require(scratch.size() == particle_count, "scratch extent");
      for (std::size_t i = 0; i < particle_count; ++i) require(scratch[i] == i, "identity fill");
    }
  } catch (const std::exception& error) {
    const std::string message = error.what();
    outcome = message.find("peer rank(s) reported failure") != std::string::npos ? Outcome::kPeerFailure
                                                                                  : Outcome::kOwnFailure;
  }
  // Sequence check: every rank reaches this allreduce exactly once.
  require(mpi.allreduceSumUint64(1U) == static_cast<std::uint64_t>(g_size), "ranks stay in collective lockstep");
  return outcome;
}

void expect(const Scenario& scenario, bool must_fail) {
  const Outcome outcome = runScenario(scenario, 257U);
  if (!must_fail) {
    require(outcome == Outcome::kSucceeded, scenario.name);
    return;
  }
  if (g_rank == scenario.fault_rank) {
    require(outcome == Outcome::kOwnFailure, "faulting rank rethrows its own failure");
  } else {
    require(outcome == Outcome::kPeerFailure, "peer ranks throw the collective abort");
  }
}

}  // namespace

int main() {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(nullptr, nullptr);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_size);
  const int last = g_size - 1;
  expect({.name = "healthy, all ranks need scratch"}, false);
  expect({.name = "healthy, only rank 0 needs scratch", .only_needing_rank = 0}, false);
  expect({.name = "healthy, only last rank needs scratch", .only_needing_rank = last}, false);
  for (const int fault_rank : {0, last}) {
    expect({.name = "governor refusal", .fault = Fault::kGovernorRefusal, .fault_rank = fault_rank}, true);
    expect({.name = "uint32 index overflow", .fault = Fault::kIndexOverflow, .fault_rank = fault_rank}, true);
    expect({.name = "missing workspace", .fault = Fault::kMissingWorkspace, .fault_rank = fault_rank}, true);
    // The faulting rank is the only rank that needs scratch: its peers only
    // cast the run vote and the failure vote, and must still fail together.
    expect({.name = "sole needing rank refused", .fault = Fault::kGovernorRefusal, .fault_rank = fault_rank,
            .only_needing_rank = fault_rank},
           true);
  }
  // Recovery: a healthy phase after the failures still agrees.
  expect({.name = "healthy after failures"}, false);
  if (g_rank == 0) std::printf("gravity scratch admission fault injection: %d ranks OK\n", g_size);
  MPI_Finalize();
#endif
  return 0;
}

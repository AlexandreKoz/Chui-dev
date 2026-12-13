// Source-only Pass 13B MPI fixtures with the workflow's actual transport,
// finite governors and MhdLevelStepper::admitMemory. NOT_RUN.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <mpi.h>

#include "../support/test_require.hpp"
#include "../unit/mhd/mhd_test_fixtures.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace {

using namespace cosmosim::mhd;
using cosmosim::mhd::test::GasPrimitive;

constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 6.283185307179586476925286766559;

using cosmosim::core::MemoryClass;
using cosmosim::core::MemoryGovernor;
using cosmosim::core::MemoryGovernorPolicy;
using cosmosim::parallel::MpiContext;
using cosmosim::workflows::internal::MpiMhdHaloTransport;

constexpr std::uint64_t k_small_budget = 64U * 1024U;
constexpr std::uint64_t k_governor_limit = 256U * 1024U * 1024U;
constexpr std::size_t k_communication_class = static_cast<std::size_t>(MemoryClass::kCommunication);

void requireAll(const MpiContext& mpi, bool condition, const char* message) {
  if (mpi.allreduceMaxUint64(condition ? 0U : 1U) != 0U) throw std::runtime_error(message);
}

GasPrimitive profile(std::array<double, 3> x) {
  GasPrimitive w{};
  w.rho = 1.0 + 0.2 * std::sin(k_two_pi * x[0]) * std::cos(k_two_pi * x[1]);
  w.velocity = {0.3, -0.1 * std::sin(k_two_pi * x[2]), 0.05};
  w.pressure = 0.6 + 0.1 * std::cos(k_two_pi * x[0]);
  w.metal_fraction = 0.01;
  return w;
}

// Each rank stores a fixture copy of every leaf but binds only its own.
struct PatchSpec {
  std::int32_t owner;
  std::int32_t level;
  std::array<std::int64_t, 3> origin;
  std::array<std::int64_t, 3> cells;
};

struct Row {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  std::vector<PatchSpec> patches;
  std::vector<MhdGasStateSoa> gas;
  std::vector<MhdFaceFluxStorage> faces;

  explicit Row(std::array<std::int32_t, 4> owners, bool mixed = false) {
    if (mixed) {
      domain.cells = {80, 24, 24};
      // The level-1 leaf covers base cells [32,48), with one coarse leaf
      // on each side. All extents leave enough room under the default MP02
      // per-cell budget while retaining periodic edges and mixed-level faces.
      patches = {{owners[0], 0, {0, 0, 0}, {32, 24, 24}},
                 {owners[1], 1, {64, 0, 0}, {32, 48, 48}},
                 {owners[0], 0, {48, 0, 0}, {32, 24, 24}}};
    } else {
      domain.cells = {128, 24, 24};
      for (std::size_t p = 0; p < owners.size(); ++p) {
        patches.push_back({owners[p], 0, {static_cast<std::int64_t>(32U * p), 0, 0}, {32, 24, 24}});
      }
    }
    gas.reserve(patches.size());
    faces.reserve(patches.size());
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const auto& spec = patches[p];
      MhdPatchGeometry g{};
      g.nx = static_cast<std::size_t>(spec.cells[0]);
      g.ny = static_cast<std::size_t>(spec.cells[1]);
      g.nz = static_cast<std::size_t>(spec.cells[2]);
      const auto refinement = static_cast<double>(1U << spec.level);
      g.dx_comoving = 1.0 / (refinement * static_cast<double>(domain.cells[0]));
      g.dy_comoving = 1.0 / (refinement * static_cast<double>(domain.cells[1]));
      g.dz_comoving = 1.0 / (refinement * static_cast<double>(domain.cells[2]));
      g.origin_x_comoving = static_cast<double>(spec.origin[0]) * g.dx_comoving;
      gas.emplace_back(g.cellCount());
      faces.emplace_back(g);
      (void)seedFaceFlux(g, {0.1, 0.05, 0.02}, {}, faces[p].fluxX(), faces[p].fluxY(),
                         faces[p].fluxZ());
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            const std::array<double, 3> x{g.origin_x_comoving + (i + 0.5) * g.dx_comoving,
                                          (j + 0.5) * g.dy_comoving, (k + 0.5) * g.dz_comoving};
            const GasPrimitive w = profile(x);
            const std::array<double, 3> b = faces[p].cellFieldComoving(i, j, k);
            MhdConservedState state{};
            state.rho_comoving = w.rho;
            state.momentum_density_x_comoving = w.rho * w.velocity[0];
            state.momentum_density_y_comoving = w.rho * w.velocity[1];
            state.momentum_density_z_comoving = w.rho * w.velocity[2];
            state.total_energy_density_comoving =
                w.pressure / (k_gamma - 1.0) +
                0.5 * w.rho * (w.velocity[0] * w.velocity[0] + w.velocity[1] * w.velocity[1] +
                               w.velocity[2] * w.velocity[2]) +
                0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            state.metal_mass_density_comoving = w.rho * w.metal_fraction;
            gas[p].storeGas(g.cellIndex(i, j, k), state);
          }
        }
      }
    }
  }
  [[nodiscard]] std::vector<MhdLevelPatchBinding> bindings(std::int32_t rank, bool all = false) {
    std::vector<MhdLevelPatchBinding> out;
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const auto& spec = patches[p];
      if (!all && spec.owner != rank) {
        continue;
      }
      MhdLevelPatchBinding binding{};
      binding.patch_id = 200U + p;
      binding.geometry_generation = 1U;
      binding.level = spec.level;
      binding.origin_cell = spec.origin;
      binding.geometry = faces[p].geometry();
      binding.gas = &gas[p];
      binding.faces = makeMutableFaceFluxView(faces[p], binding.patch_id, 1U, spec.level);
      binding.owner_rank = all ? 0 : rank;
      out.push_back(binding);
    }
    return out;
  }
  [[nodiscard]] std::vector<MhdRemotePatchDescriptor> remote(std::int32_t rank) const {
    std::vector<MhdRemotePatchDescriptor> out;
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const auto& spec = patches[p];
      if (spec.owner != rank) {
        out.push_back({200U + p, 1U, spec.level, spec.origin, spec.cells, spec.owner});
      }
    }
    return out;
  }
  [[nodiscard]] std::vector<double> leaf(std::size_t p) const {
    std::vector<double> out;
    for (std::size_t lane = 0; lane < MhdGasStateSoa::k_lane_count; ++lane) {
      const auto values = gas[p].lane(lane);
      out.insert(out.end(), values.begin(), values.end());
    }
    for (const auto values : {faces[p].fluxX(), faces[p].fluxY(), faces[p].fluxZ()}) {
      out.insert(out.end(), values.begin(), values.end());
    }
    return out;
  }
};

double maxDifference(const std::vector<double>& a, const std::vector<double>& b) {
  CHUI_REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

std::array<std::int32_t, 4> ownersFor(int world) {
  if (world == 1) return {0, 0, 0, 0};
  if (world == 2) return {0, 1, 1, 1};  // unequal ownership
  return {0, 1, 2, 0};                  // rank 3 (and beyond) owns nothing
}

double localDifference(const Row& a, const Row& b, int rank) {
  double difference = 0.0;
  for (std::size_t p = 0; p < a.patches.size(); ++p) {
    if (a.patches[p].owner == rank) {
      difference = std::max(difference, maxDifference(a.leaf(p), b.leaf(p)));
    }
  }
  return difference;
}

MhdLevelStepperConfig configFor(MpiMhdHaloTransport& transport, MemoryGovernor& governor,
                                 std::uint64_t budget) {
  MhdLevelStepperConfig config{};
  config.transport = &transport;
  config.topology_governor = &governor;
  config.require_memory_admission = true;
  config.hierarchy_epoch = 0x6d68645f6d7069ULL;
  config.comm_budget_bytes = budget;
  return config;
}

void testBudgets(const MpiContext& mpi, MpiMhdHaloTransport& transport, bool mixed) {
  const int rank = transport.rank();
  const int world = transport.size();
  const auto owners = ownersFor(world);
  Row reference(owners, mixed);
  MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true));
  const auto probe = cosmosim::mhd::test::isolatedInterval(0.0, 1.0);
  const double dt = 0.25 * serial.estimateStableTimeStep(probe, {});
  const auto interval = cosmosim::mhd::test::isolatedInterval(0.0, dt);
  CHUI_REQUIRE(serial.advance(interval, {}).accepted);
  const auto serial_budget = serial.levelBudget(1.0);
  const auto slab_bytes = sizeof(double) * 9U *
      static_cast<std::uint64_t>(MhdNumericsPolicy{}.ghostCells()) * 24U * 24U;
  if (!mixed) CHUI_REQUIRE(slab_bytes > k_small_budget);  // logical bytes, excluding the header

  std::uint64_t full_rounds = 0U;
  for (const auto budget : {k_mhd_default_comm_budget_bytes_per_rank, std::uint64_t{192U * 1024U},
                            k_small_budget}) {
    if (mixed && budget == 192U * 1024U) continue;
    MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
    {
      Row row(owners, mixed);
      const auto config = configFor(transport, governor, budget);
      MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), config);
      stepper.admitMemory(governor, {});
      const auto plan = stepper.planMemory({});
      const auto admitted = governor.snapshot();
      requireAll(mpi, admitted.committed_by_class[k_communication_class] == plan.communication_pool_bytes,
                 "peer-table capacity must be committed at admission");
      constexpr std::uint64_t constrained_credit = 24U * 1024U;
      const bool constrain_host = world > 1 && rank == 0 && budget == 192U * 1024U;
      requireAll(mpi, !constrain_host || governor.availableAdmissionBytes() > constrained_credit,
                 "constrained rank lacks fixture headroom");
      if (constrain_host) {
        governor.setBaselineOwnedBytes(governor.availableAdmissionBytes() - constrained_credit);
      }
      const auto result = stepper.advance(interval, {});
      requireAll(mpi, result.accepted, "governed interval was not accepted");
      requireAll(mpi, world == 1 || (result.communication_peak_bytes > 0U &&
                                     result.communication_peak_bytes <= budget),
                 "combined communication high water outside the profile cap");
      const auto settled = governor.snapshot();
      requireAll(mpi, !constrain_host || result.communication_peak_bytes <=
          plan.communication_pool_bytes + constrained_credit, "rank ignored current governor credit");
      requireAll(mpi,
          settled.committed_by_class[k_communication_class] == stepper.measuredCapacity().communication_bytes &&
              settled.reserved_by_class[k_communication_class] == 0U &&
              settled.peak_accounted_bytes - settled.accounted_bytes == result.communication_peak_bytes -
                  settled.committed_by_class[k_communication_class],
          "reservation high water must match simultaneously live communication capacity");
      requireAll(mpi, localDifference(row, reference, rank) <= 1.0e-13,
                 "owned-leaf difference from serial exceeds 1e-13");
      const auto global = stepper.levelBudget(1.0);
      requireAll(mpi, std::abs(global.mass - serial_budget.mass) <= 1.0e-8 * serial_budget.mass &&
          std::abs(global.energy_total - serial_budget.energy_total) <=
              1.0e-8 * std::abs(serial_budget.energy_total), "rank-global conservation differs");
      requireAll(mpi, result.exchange_rounds == mpi.allreduceMaxUint64(result.exchange_rounds),
                 "ranks used different exchange-round counts");
      if (budget == k_mhd_default_comm_budget_bytes_per_rank) full_rounds = result.exchange_rounds;
      if (!mixed && world > 1 && budget == k_small_budget) {
        requireAll(mpi, result.exchange_rounds > full_rounds, "oversized halo was not subdivided");
      }
      // Re-admission of the same mode must reuse the existing coverage.
      stepper.admitMemory(governor, {});
      requireAll(mpi, governor.snapshot().accounted_bytes == settled.accounted_bytes,
                 "re-admission altered coverage of retained arrays");
    }
    governor.setBaselineOwnedBytes(0U);
    requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "stepper leaked reservations");
  }
}

void testRefusalAndRetry(const MpiContext& mpi, MpiMhdHaloTransport& transport) {
  if (transport.size() == 1) return;
  const int rank = transport.rank();
  const auto owners = ownersFor(transport.size());
  Row row(owners);
  const Row before(owners);
  Row reference(owners);
  MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true));
  const auto probe = cosmosim::mhd::test::isolatedInterval(0.0, 1.0);
  const auto interval = cosmosim::mhd::test::isolatedInterval(
      0.0, 0.25 * serial.estimateStableTimeStep(probe, {}));
  CHUI_REQUIRE(serial.advance(interval, {}).accepted);

  MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  auto config = configFor(transport, governor, k_small_budget);
  std::string_view fail_at;
  bool reached_later_halo = false;
  config.test_fault_injection = [&](std::string_view seam) {
    if (rank == 0 && seam == fail_at) {
      reached_later_halo = reached_later_halo || seam == "exchange.halo.consume_later";
      throw std::runtime_error("injected rank-local exchange failure");
    }
  };
  MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), config);
  const auto plan = stepper.planMemory({});
  const auto topology_charge = governor.snapshot().accounted_bytes;
  const auto needed = plan.level_resident_bytes + plan.batch_scratch_bytes + plan.communication_pool_bytes;
  requireAll(mpi, rank != 0 || needed + topology_charge < k_governor_limit,
             "admission-refusal fixture needs room for the original state");
  if (rank == 0) {
    // Phase and peer allocations fit exactly. The first transport metadata
    // claim then fails on only this rank.
    governor.setBaselineOwnedBytes(k_governor_limit - topology_charge - needed);
  }
  bool rejected = false;
  try {
    stepper.admitMemory(governor, {});
  } catch (const MhdError& error) {
    rejected = error.code() == MhdErrorCode::kMemoryBudgetExceeded;
  }
  requireAll(mpi, rejected && !stepper.memoryAdmitted(), "asymmetric minimum transport refusal was not atomic");
  governor.setBaselineOwnedBytes(0U);
  requireAll(mpi, governor.snapshot().accounted_bytes == topology_charge, "failed admission leaked coverage");
  stepper.admitMemory(governor, {});

  for (const auto seam : {"exchange.transport_entry", "exchange.halo.consume_later"}) {
    fail_at = seam;
    rejected = false;
    try {
      (void)stepper.advance(interval, {});
    } catch (const MhdError&) {
      rejected = true;
    }
    requireAll(mpi, rejected && localDifference(row, before, rank) == 0.0,
               "communication failure changed canonical state or stranded a rank");
    requireAll(mpi, governor.snapshot().committed_by_class[k_communication_class] == plan.communication_pool_bytes,
               "failed exchange retained wire storage");
  }
  requireAll(mpi, rank != 0 || reached_later_halo, "fault did not occur after an earlier halo fragment");
  fail_at = {};
  const auto result = stepper.advance(interval, {});
  requireAll(mpi, result.accepted && localDifference(row, reference, rank) <= 1.0e-13,
             "same-stepper retry carried stale halo or reconciliation state");

  // Receiver-side header mismatch on one participant is collective.
  MemoryGovernor epoch_governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  Row stale(owners);
  auto wrong_epoch = configFor(transport, epoch_governor, k_small_budget);
  wrong_epoch.hierarchy_epoch += rank == 0 ? 1U : 0U;
  MhdLevelStepper epoch_stepper(MhdNumericsPolicy{}, stale.domain, stale.bindings(rank),
                                stale.remote(rank), wrong_epoch);
  epoch_stepper.admitMemory(epoch_governor, {});
  rejected = false;
  try {
    (void)epoch_stepper.advance(interval, {});
  } catch (const MhdError&) {
    rejected = true;
  }
  requireAll(mpi, rejected && localDifference(stale, before, rank) == 0.0,
             "epoch mismatch failed to reject collectively");
}

}  // namespace

int main(int argc, char** argv) {
  // A non-word-aligned round limit exercises carry bytes and late failures.
  setenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES", "3996", 1);
  MPI_Init(&argc, &argv);
  int exit_code = 0;
  {
    const MpiContext mpi;
    MpiMhdHaloTransport transport(mpi);
    try {
      testBudgets(mpi, transport, false);
      testBudgets(mpi, transport, true);
      testRefusalAndRetry(mpi, transport);
    } catch (const std::exception& error) {
      std::cerr << "rank " << transport.rank() << ": " << error.what() << '\n';
      exit_code = 1;
    }
    int global_code = exit_code;
    MPI_Allreduce(&exit_code, &global_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    exit_code = global_code;
  }
  MPI_Finalize();
  return exit_code;
}

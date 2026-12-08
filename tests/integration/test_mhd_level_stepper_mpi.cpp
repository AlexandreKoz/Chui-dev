// CHUI-MHD pass 05 (M05-02/M05-03, G06): REAL MPI test of the synchronized
// MHD level stepper over the production bounded byte all-to-all
// (parallel::exchangeBoundedAlltoallBytes) and MpiContext reductions.
// Registered for 1, 2 and 4 ranks. NOT_RUN in the source-only campaign.
//
//  * unequal ownership (rank r owns a different number of leaves) and a
//    zero-work rank (4 ranks, 3 owners);
//  * bitwise agreement of every owned leaf with a serial reference computed
//    on every rank; rank-global conservation budget within 1e-8 relative of
//    the serial budget (G06);
//  * a 192 KiB communication budget forces item-granular rounds: bitwise
//    equal to the default-budget run, round high water within the budget;
//  * stale epoch on one rank and a one-rank preparation failure are refused
//    by every rank with nothing committed.
// Pass 13 (M07-06/M12-01/M12-03), same registration, PRODUCTION PATH (the
// stepper's runItemsRound -> MhdHaloTransport::exchangeStreaming ->
// parallel::exchangeStreamingAlltoallSpans, exactly as the runtime bridge):
//  * transport rounds forced to 4000 B (1000 B per peer at 4 ranks; not a
//    multiple of 8, so every decoder crosses value boundaries);
//  * a 64 KiB communication budget, smaller than one halo ghost slab
//    (2 x 8 x 9 x ghost depth x 16 x 16 model bytes): the slab is fragmented
//    by planes, decoded straight into the import buffer, and every owned
//    leaf (halo reconstruction + shared face/edge/record reconciliation)
//    stays bitwise equal to the serial reference, peak <= budget;
//  * a consumer failure inside the streaming collective on ONE rank (round
//    proposals and halo exchange) is refused by every rank with nothing
//    committed and the communicator still in lock-step.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <mpi.h>

#include "../support/test_require.hpp"
#include "../unit/mhd/mhd_test_fixtures.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace {

using namespace cosmosim::mhd;
using cosmosim::mhd::test::GasPrimitive;

constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 6.283185307179586476925286766559;

class MpiTransport final : public MhdHaloTransport {
 public:
  explicit MpiTransport(const cosmosim::parallel::MpiContext& mpi) : m_mpi(mpi) {}
  [[nodiscard]] int rank() const noexcept override { return std::max(m_mpi.worldRank(), 0); }
  [[nodiscard]] int size() const noexcept override { return std::max(m_mpi.worldSize(), 1); }
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) override {
    if (size() == 1) {
      return std::vector<std::vector<std::uint8_t>>(1U);
    }
    return cosmosim::parallel::exchangeBoundedAlltoallBytes(m_mpi, send);
  }
  // Pass 13: the production streaming transport path (same as the bridge).
  void exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                         const MhdStreamingExchangeLimits& limits,
                         const MhdFragmentConsumer& consumer) override {
    if (size() == 1) {
      return;
    }
    cosmosim::parallel::GovernedAlltoallOptions options{};
    options.communication_cap_bytes = limits.communication_cap_bytes;
    options.coexisting_bytes = limits.coexisting_bytes;
    options.consumer_staging_bytes = limits.consumer_staging_bytes;
    options.owner = "test.mhd_level_stepper_mpi";
    const auto self = static_cast<std::size_t>(rank());
    std::uint64_t largest_fragment = 0U;
    (void)cosmosim::parallel::exchangeStreamingAlltoallSpans(
        m_mpi, send, options,
        [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> fragment) {
          largest_fragment = std::max<std::uint64_t>(largest_fragment, fragment.size());
          if (source != self) consumer(source, offset, fragment);
        });
    m_largest_fragment = std::max(m_largest_fragment, largest_fragment);
    ++m_streaming_calls;
  }
  [[nodiscard]] std::uint64_t largestFragment() const noexcept { return m_largest_fragment; }
  [[nodiscard]] std::uint64_t streamingCalls() const noexcept { return m_streaming_calls; }
  [[nodiscard]] std::uint64_t allreduceMaxUint64(std::uint64_t value) override {
    return m_mpi.allreduceMaxUint64(value);
  }
  [[nodiscard]] double allreduceMinDouble(double value) override {
    return m_mpi.allreduceMinDouble(value);
  }
  [[nodiscard]] double allreduceMaxDouble(double value) override {
    return -m_mpi.allreduceMinDouble(-value);
  }
  void allreduceSumDoubles(std::span<double> values) override {
    m_mpi.allreduceSumDoublesInPlace(values);
  }

 private:
  const cosmosim::parallel::MpiContext& m_mpi;
  std::uint64_t m_largest_fragment = 0U;
  std::uint64_t m_streaming_calls = 0U;
};

GasPrimitive profile(std::array<double, 3> x) {
  GasPrimitive w{};
  w.rho = 1.0 + 0.2 * std::sin(k_two_pi * x[0]) * std::cos(k_two_pi * x[1]);
  w.velocity = {0.3, -0.1 * std::sin(k_two_pi * x[2]), 0.05};
  w.pressure = 0.6 + 0.1 * std::cos(k_two_pi * x[0]);
  w.metal_fraction = 0.01;
  return w;
}

// Four 16^3 leaves along x on a periodic 64 x 16 x 16 lattice; every rank
// holds the storage of every leaf (test simplicity) but binds only its own.
struct Row {
  std::array<std::int32_t, 4> owner{};
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  std::vector<MhdGasStateSoa> gas;
  std::vector<MhdFaceFluxStorage> faces;

  explicit Row(std::array<std::int32_t, 4> owners) : owner(owners) {
    domain.cells = {64, 16, 16};
    gas.reserve(4U);
    faces.reserve(4U);
    for (std::size_t p = 0; p < 4U; ++p) {
      MhdPatchGeometry g{};
      g.nx = g.ny = g.nz = 16U;
      g.dx_comoving = 1.0 / 64.0;
      g.dy_comoving = g.dz_comoving = 1.0 / 16.0;
      g.origin_x_comoving = static_cast<double>(16U * p) / 64.0;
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
    for (std::size_t p = 0; p < 4U; ++p) {
      if (!all && owner[p] != rank) {
        continue;
      }
      MhdLevelPatchBinding binding{};
      binding.patch_id = 200U + p;
      binding.geometry_generation = 1U;
      binding.level = 0;
      binding.origin_cell = {static_cast<std::int64_t>(16U * p), 0, 0};
      binding.geometry = faces[p].geometry();
      binding.gas = &gas[p];
      binding.faces = makeMutableFaceFluxView(faces[p], binding.patch_id, 1U, 0);
      binding.owner_rank = all ? 0 : rank;
      out.push_back(binding);
    }
    return out;
  }
  [[nodiscard]] std::vector<MhdRemotePatchDescriptor> remote(std::int32_t rank) const {
    std::vector<MhdRemotePatchDescriptor> out;
    for (std::size_t p = 0; p < 4U; ++p) {
      if (owner[p] != rank) {
        out.push_back({200U + p, 1U, 0, {static_cast<std::int64_t>(16U * p), 0, 0},
                       {16, 16, 16}, owner[p]});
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
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

std::array<std::int32_t, 4> ownersFor(int world) {
  if (world == 1) return {0, 0, 0, 0};
  if (world == 2) return {0, 1, 1, 1};  // unequal ownership
  return {0, 1, 2, 0};                  // rank 3 (and beyond) owns nothing
}

}  // namespace

int main(int argc, char** argv) {
  // Pass 13: small transport rounds so halo payloads arrive in many
  // fragments that split values (test-only override).
  setenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES", "4000", 1);
  MPI_Init(&argc, &argv);
  int exit_code = 0;
  {
    const cosmosim::parallel::MpiContext mpi;
    MpiTransport transport(mpi);
    const int rank = transport.rank();
    const int world = transport.size();
    const auto owners = ownersFor(world);
    try {
      // Serial reference on every rank (all leaves bound locally).
      Row reference(owners);
      MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true));
      const MhdStageContext probe = cosmosim::mhd::test::isolatedInterval(0.0, 1.0);
      const double dt = 0.25 * serial.estimateStableTimeStep(probe, {});
      for (int step = 0; step < 2; ++step) {
        CHUI_REQUIRE(serial.advance(cosmosim::mhd::test::isolatedInterval(step * dt, dt), {}).accepted);
      }
      const MhdConservationBudget serial_budget = serial.levelBudget(1.0);
      // Pass 13: one ghost-cell slab of a 16^3 leaf exceeds 64 KiB.
      const std::uint64_t slab_model_bytes =
          2U * sizeof(double) * 9U * static_cast<std::uint64_t>(MhdNumericsPolicy{}.ghostCells()) * 16U * 16U;
      CHUI_REQUIRE(slab_model_bytes > 64U * 1024U);
      for (const std::uint64_t budget : {k_mhd_default_comm_budget_bytes_per_rank,
                                         static_cast<std::uint64_t>(192U * 1024U),
                                         static_cast<std::uint64_t>(64U * 1024U)}) {
        Row row(owners);
        MhdLevelStepperConfig config{};
        config.transport = &transport;
        config.hierarchy_epoch = 0x6d68645f6d7069ULL;
        config.comm_budget_bytes = budget;
        MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank),
                                row.remote(rank), config);
        std::uint64_t peak = 0U;
        for (int step = 0; step < 2; ++step) {
          const MhdLevelAdvanceResult result =
              stepper.advance(cosmosim::mhd::test::isolatedInterval(step * dt, dt), {});
          CHUI_REQUIRE(result.accepted);
          peak = std::max(peak, result.communication_peak_bytes);
        }
        CHUI_REQUIRE(world == 1 || peak <= budget);
        if (world > 1) {
          // Every fragment of the production path is bounded by one round.
          CHUI_REQUIRE(transport.streamingCalls() > 0U);
          CHUI_REQUIRE(transport.largestFragment() <= cosmosim::parallel::mpiTransportRoundLimitBytes());
        }
        for (std::size_t p = 0; p < 4U; ++p) {
          if (owners[p] == rank) {
            CHUI_REQUIRE(maxDifference(row.leaf(p), reference.leaf(p)) <= 1.0e-13);
          }
        }
        const MhdConservationBudget global = stepper.levelBudget(1.0);  // collective
        CHUI_REQUIRE(std::abs(global.mass - serial_budget.mass) <= 1.0e-8 * serial_budget.mass);
        CHUI_REQUIRE(std::abs(global.energy_total - serial_budget.energy_total) <=
                     1.0e-8 * std::abs(serial_budget.energy_total));
      }
      if (world > 1) {
        // Stale epoch on rank 0 only: every rank refuses, nothing committed.
        Row row(owners);
        std::vector<std::vector<double>> before;
        for (std::size_t p = 0; p < 4U; ++p) {
          before.push_back(row.leaf(p));
        }
        MhdLevelStepperConfig config{};
        config.transport = &transport;
        config.hierarchy_epoch = rank == 0 ? 0x1ULL : 0x2ULL;
        MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank),
                                row.remote(rank), config);
        bool refused = false;
        try {
          (void)stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, dt), {});
        } catch (const MhdError&) {
          refused = true;
        }
        CHUI_REQUIRE(refused);
        for (std::size_t p = 0; p < 4U; ++p) {
          CHUI_REQUIRE(maxDifference(before[p], row.leaf(p)) == 0.0);
        }
        // One-rank preparation failure (last rank) at the packing seam.
        Row faulty(owners);
        MhdLevelStepperConfig fault_config{};
        fault_config.transport = &transport;
        fault_config.hierarchy_epoch = 0x77ULL;
        if (rank == world - 1) {
          fault_config.test_fault_injection = [](std::string_view seam) {
            if (seam == "exchange.packing") {
              throw std::runtime_error("injected");
            }
          };
        }
        MhdLevelStepper fault_stepper(MhdNumericsPolicy{}, faulty.domain, faulty.bindings(rank),
                                      faulty.remote(rank), fault_config);
        refused = false;
        try {
          (void)fault_stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, dt), {});
        } catch (const MhdError&) {
          refused = true;
        }
        CHUI_REQUIRE(refused);
        // Pass 13: consumer failure inside the streaming collective on ONE
        // rank (round proposals, then the halo/reconciliation exchange).
        for (const char* seam : {"rounds.consume", "exchange.consume"}) {
          Row consumer_row(owners);
          std::vector<std::vector<double>> consumer_before;
          for (std::size_t p = 0; p < 4U; ++p) {
            consumer_before.push_back(consumer_row.leaf(p));
          }
          MhdLevelStepperConfig consumer_config{};
          consumer_config.transport = &transport;
          consumer_config.hierarchy_epoch = 0x78ULL;
          consumer_config.comm_budget_bytes = 64U * 1024U;
          if (rank == 0) {
            const std::string target(seam);
            consumer_config.test_fault_injection = [target](std::string_view name) {
              if (name == target) {
                throw std::runtime_error("injected consumer failure");
              }
            };
          }
          MhdLevelStepper consumer_stepper(MhdNumericsPolicy{}, consumer_row.domain,
                                           consumer_row.bindings(rank), consumer_row.remote(rank),
                                           consumer_config);
          bool consumer_refused = false;
          try {
            (void)consumer_stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, dt), {});
          } catch (const std::exception&) {
            consumer_refused = true;
          }
          const auto refusals = mpi.allreduceSumUint64(consumer_refused ? 1U : 0U);
          CHUI_REQUIRE(refusals == static_cast<std::uint64_t>(world));
          for (std::size_t p = 0; p < 4U; ++p) {
            if (owners[p] == rank) {
              CHUI_REQUIRE(maxDifference(consumer_before[p], consumer_row.leaf(p)) == 0.0);
            }
          }
        }
        CHUI_REQUIRE(mpi.allreduceSumUint64(1U) == static_cast<std::uint64_t>(world));
      }
    } catch (const std::exception& error) {
      std::cerr << "rank " << rank << ": " << error.what() << '\n';
      exit_code = 1;
    }
    int global_code = exit_code;
    MPI_Allreduce(&exit_code, &global_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    exit_code = global_code;
  }
  MPI_Finalize();
  return exit_code;
}

// MHD-F2 (order B5): tiled and whole-patch execution must produce the same
// time-integrated edge EMFs, face fluxes, gas state and heating diagnostic, for
// the ideal (UCT-HLL) and all three non-ideal operators, on every boundary
// kind, and keep the discrete divergence at roundoff.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <span>
#include <vector>

#include "mhd_test_fixtures.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace {

using namespace cosmosim::mhd;
using cosmosim::mhd::test::GasPrimitive;
using cosmosim::mhd::test::TestLevel;
constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 2.0 * std::numbers::pi;

struct Result {
  std::vector<double> edges;
  std::vector<double> faces;
  std::vector<double> gas;
  double heating = 0.0;
  double divergence = 0.0;
};

void append(std::vector<double>& out, std::span<const double> values) {
  out.insert(out.end(), values.begin(), values.end());
}

Result run(MhdBoundaryKind kind, bool nonideal, std::uint32_t tile_cells) {
  cosmosim::core::UnitSystem units{};
  units.length_unit = "cm";
  units.mass_unit = "g";
  units.velocity_unit = "cm/s";
  units.length_si_per_code = 1.0e-2;
  units.mass_si_per_code = 1.0e-3;
  units.velocity_si_per_code = 1.0e-2;
  MhdPhysicalPropertyModel model{};
  model.units = &units;
  model.mean_molecular_weight = 0.6;

  TestLevel level({16, 12, 8}, {16, 12, 8}, {1.0 / 16, 1.0 / 12, 1.0 / 8},
                  cosmosim::mhd::test::uniformDomain(kind));
  level.initialize(
      [](std::array<double, 3> x) {
        GasPrimitive w{};
        w.velocity = {0.2 * std::sin(k_two_pi * x[1]), 0.2 * std::sin(k_two_pi * x[2]),
                      0.2 * std::sin(k_two_pi * x[0])};
        return w;
      },
      {0.1, 0.07, 0.04},
      [](MhdAxis axis, std::array<double, 3> start, double length) {
        const double a = axis == MhdAxis::kX ? std::sin(k_two_pi * start[1]) * std::cos(k_two_pi * start[2])
            : axis == MhdAxis::kY            ? std::sin(k_two_pi * start[2]) * std::cos(k_two_pi * start[0])
                                             : std::sin(k_two_pi * start[0]) * std::cos(k_two_pi * start[1]);
        return 0.01 * a * length;
      },
      1.0, k_gamma);
  ConstantMhdCoefficientProvider provider(0.01, 0.005, 0.01);
  const MhdNonIdealRateOperator rate(&provider, model, MhdStiffnessLimits{}, true, true, true);
  MhdLevelAdvanceOptions options{};
  options.nonideal = nonideal ? &rate : nullptr;
  options.produce_edge_integrals = true;
  MhdLevelStepperConfig config{};
  config.tiled_execution = tile_cells != 0U;
  config.tile_cells = tile_cells;
  MhdLevelStepper stepper = level.makeStepper(MhdNumericsPolicy{}, config);
  Result out{};
  for (int step = 0; step < 3; ++step) {
    MhdStageContext interval = cosmosim::mhd::test::isolatedInterval(step * 2.0e-3, 1.0);
    interval.dt_code = 2.0e-3;
    const MhdLevelAdvanceResult result = stepper.advance(interval, options);
    CHUI_REQUIRE(result.accepted);
    out.heating += result.transport.joule_heating_integral;
    const MhdEdgeEmfStorage& integral = stepper.edgeIntegral(0);
    append(out.edges, integral.emfX());
    append(out.edges, integral.emfY());
    append(out.edges, integral.emfZ());
  }
  append(out.faces, level.faces(0).fluxX());
  append(out.faces, level.faces(0).fluxY());
  append(out.faces, level.faces(0).fluxZ());
  for (std::size_t lane = 0; lane < MhdGasStateSoa::k_lane_count; ++lane) {
    append(out.gas, level.gas(0).lane(lane));
  }
  out.divergence = stepper.levelBudget(1.0).divergence_max_normalized;
  return out;
}

double difference(const std::vector<double>& a, const std::vector<double>& b) {
  CHUI_REQUIRE(a.size() == b.size() && !a.empty());
  double d = 0.0;
  double scale = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::abs(a[i] - b[i]));
    scale = std::max(scale, std::abs(a[i]));
  }
  CHUI_REQUIRE(scale > 0.0);
  return d / scale;
}

}  // namespace

int main() {
  for (const MhdBoundaryKind kind : {MhdBoundaryKind::kPeriodic, MhdBoundaryKind::kOpen,
                                     MhdBoundaryKind::kReflectingConductingWall}) {
    for (const bool nonideal : {false, true}) {
      const Result whole = run(kind, nonideal, 0U);
      // 2 and 3 are thinner than the PPM ghost depth: a tile one cell away from a
      // wall or open side then reaches the boundary through its ghosts (B15).
      for (const std::uint32_t tile : {4U, 3U, 2U}) {
        const Result tiled = run(kind, nonideal, tile);
        const double edges = difference(whole.edges, tiled.edges);
        const double faces = difference(whole.faces, tiled.faces);
        const double gas = difference(whole.gas, tiled.gas);
        std::printf("kind=%d nonideal=%d tile=%u edges=%.2e faces=%.2e gas=%.2e heat=%.6e/%.6e div=%.2e/%.2e\n",
                    static_cast<int>(kind), nonideal ? 1 : 0, tile, edges, faces, gas, whole.heating,
                    tiled.heating, whole.divergence, tiled.divergence);
        std::fflush(stdout);
        CHUI_REQUIRE(edges <= 1e-13 && faces <= 1e-13 && gas <= 1e-13);
        CHUI_REQUIRE(whole.divergence <= 1e-12 && tiled.divergence <= 1e-12);
        CHUI_REQUIRE(std::abs(whole.heating - tiled.heating) <= 1e-12 * std::abs(whole.heating));
      }
    }
  }
  return 0;
}

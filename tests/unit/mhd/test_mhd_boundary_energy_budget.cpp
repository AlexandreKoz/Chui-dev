// MHD-F3 (order B5): on open and conducting-wall boxes the change of the
// volume-integrated total energy of an accepted interval must equal the energy
// carried by the reported boundary flux integrals (gas + non-ideal Poynting),
// for the ideal stages, explicit and RKL2 diffusion, and Hall subcycles.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>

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

struct Physics {
  const char* name;
  double eta_ohmic;
  double eta_hall;
  double eta_ambipolar;
};

void run(MhdBoundaryKind kind, const Physics& p, std::uint32_t tile_cells) {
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

  TestLevel level({16, 8, 8}, {16, 8, 8}, {1.0 / 16, 1.0 / 8, 1.0 / 8},
                  cosmosim::mhd::test::uniformDomain(kind));
  level.initialize(
      [](std::array<double, 3> x) {
        GasPrimitive w{};
        w.velocity = {0.2 * std::sin(k_two_pi * x[0] + 0.3), 0.2 * std::sin(k_two_pi * x[2] + 0.5),
                      0.2 * std::cos(k_two_pi * x[0])};
        w.pressure = 1.0 + 0.1 * std::cos(k_two_pi * x[0] + 0.7);
        return w;
      },
      {0.1, 0.07, 0.04},
      [](MhdAxis axis, std::array<double, 3> start, double length) {
        const double a = axis == MhdAxis::kX ? std::sin(5.0 * start[1] + 0.2) * std::cos(4.0 * start[2])
            : axis == MhdAxis::kY            ? std::sin(3.0 * start[2] + 0.4) * std::cos(5.0 * start[0])
                                             : std::sin(4.0 * start[0] + 0.1) * std::cos(3.0 * start[1]);
        return 0.02 * a * length;
      },
      1.0, k_gamma);
  ConstantMhdCoefficientProvider provider(p.eta_ohmic, p.eta_hall, p.eta_ambipolar);
  const MhdNonIdealRateOperator rate(&provider, model, MhdStiffnessLimits{}, p.eta_ohmic > 0.0,
                                     p.eta_hall != 0.0, p.eta_ambipolar > 0.0);
  const bool nonideal = p.eta_ohmic > 0.0 || p.eta_hall != 0.0 || p.eta_ambipolar > 0.0;
  MhdLevelAdvanceOptions options{};
  options.nonideal = nonideal ? &rate : nullptr;
  options.produce_boundary_flux_integrals = true;
  MhdLevelStepperConfig config{};
  config.tiled_execution = tile_cells != 0U;
  config.tile_cells = tile_cells;
  MhdLevelStepper stepper = level.makeStepper(MhdNumericsPolicy{}, config);

  double worst = 0.0;
  double outflow_total = 0.0;
  std::uint64_t rkl = 0U;
  for (int step = 0; step < 3; ++step) {
    const double before = stepper.levelBudget(1.0).energy_total;
    MhdStageContext interval = cosmosim::mhd::test::isolatedInterval(step * 4.0e-3, 1.0);
    interval.dt_code = 4.0e-3;
    const MhdLevelAdvanceResult result = stepper.advance(interval, options);
    CHUI_REQUIRE(result.accepted);
    rkl += result.transport.rkl_stage_count;
    const double after = stepper.levelBudget(1.0).energy_total;

    const MhdPatchGeometry& g = level.binding(0).geometry;
    const MhdPatchBoundary& sides = stepper.patchBoundary(0);
    const MhdBoundaryFaceFluxes& gas = stepper.boundaryGasFluxIntegral(0);
    const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
    const std::array<double, 3> area{g.faceAreaX(), g.faceAreaY(), g.faceAreaZ()};
    double outflow = 0.0;
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      for (std::size_t side = 0; side < 2U; ++side) {
        CHUI_REQUIRE((side == 0U ? sides.lower[axis] : sides.upper[axis]) == kind);
        const double outward = side == 0U ? -1.0 : 1.0;
        for (std::size_t b = 0; b < n[(axis + 2U) % 3U]; ++b) {
          for (std::size_t a = 0; a < n[(axis + 1U) % 3U]; ++a) {
            double flux = gas.at(axis, side, a, b)[4];
            if (nonideal) {
              flux += stepper.boundaryEnergyFluxIntegral(0).at(axis, side, a, b);
            }
            outflow += outward * flux * area[axis];
          }
        }
      }
    }
    worst = std::max(worst, std::abs(after - before + outflow) / before);
    outflow_total += outflow;
  }
  std::printf("kind=%d %s tile=%u residual=%.2e outflow=%.6e rkl=%llu\n", static_cast<int>(kind),
              p.name, tile_cells, worst, outflow_total, static_cast<unsigned long long>(rkl));
  std::fflush(stdout);
  CHUI_REQUIRE(worst <= 1.0e-12);
}

}  // namespace

int main() {
  for (const MhdBoundaryKind kind :
       {MhdBoundaryKind::kOpen, MhdBoundaryKind::kReflectingConductingWall}) {
    for (const Physics& p : {Physics{"ideal", 0.0, 0.0, 0.0},
                             Physics{"ohm_ambipolar", 0.01, 0.0, 0.01},
                             Physics{"rkl2", 1.0, 0.0, 0.0}, Physics{"hall", 0.0, 0.01, 0.0}}) {
      for (const std::uint32_t tile : {0U, 4U}) {
        run(kind, p, tile);
      }
    }
  }
  return 0;
}

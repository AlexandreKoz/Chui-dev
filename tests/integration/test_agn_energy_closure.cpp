// C15: the AGN energy closure check must not refuse a good injection through
// round-off. The energy released can be much smaller than the kinetic energy
// of the gas that receives it, or of the black hole itself, so no kinetic
// change may be computed as a difference of two kinetic energies.
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/agn/agn_injection.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"

namespace p = cosmosim::physics;
namespace c = cosmosim::core;

namespace {

constexpr std::uint32_t k_n = 8U;
constexpr double k_extent = 4.0;  // kpc (code length)

c::SimulationState makeState() {
  c::SimulationState s;
  const std::size_t cells = static_cast<std::size_t>(k_n) * k_n * k_n;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.level[0] = 0;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = static_cast<std::uint32_t>(cells);
  s.patches.parent_patch_id[0] = 0U;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_extent;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = k_n;
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(cells);
  const double dx = k_extent / k_n;
  for (std::uint32_t k = 0; k < k_n; ++k)
    for (std::uint32_t j = 0; j < k_n; ++j)
      for (std::uint32_t i = 0; i < k_n; ++i) {
        const std::size_t r = i + k_n * (j + k_n * k);
        s.cells.center_x_comoving[r] = (i + 0.5) * dx;
        s.cells.center_y_comoving[r] = (j + 0.5) * dx;
        s.cells.center_z_comoving[r] = (k + 0.5) * dx;
        s.cells.mass_code[r] = 1.0e7;
        s.cells.patch_index[r] = 0U;
        s.gas_cells.density_code[r] = 1.0e7 / (dx * dx * dx);
        s.gas_cells.internal_energy_code[r] = 1.0e4;     // (km/s)^2
        s.gas_cells.temperature_code[r] = 1.0e6;          // hot: Bondi phase
        s.gas_cells.sound_speed_code[r] = 1.0e2;
        s.gas_cells.velocity_x_peculiar[r] = 10.0;
        s.gas_cells.gas_cell_id[r] = 1U + r;
      }
  std::vector<c::GasCellIdentityRecord> ids(cells);
  for (std::uint32_t r = 0; r < cells; ++r) {
    ids[r].gas_cell_id = 1U + r;
    ids[r].local_cell_row = r;
    ids[r].owning_patch_id = 1U;
  }
  s.gas_cell_identity.assign(std::move(ids));
  s.synchronizeGasCellIdentityCompatibilityMirrors();
  s.resizeParticles(1);
  s.particles.position_x_comoving[0] = s.particles.position_y_comoving[0] = s.particles.position_z_comoving[0] = 2.0;
  s.particles.mass_code[0] = 1.0e7;
  s.particle_sidecar.particle_id[0] = 99U;
  s.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  s.black_holes.resize(1);
  s.black_holes.particle_index[0] = 0U;
  s.black_holes.subgrid_mass_code[0] = 1.0e7;
  s.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 1U;
  s.rebuildSpeciesIndex();
  return s;
}

struct Setup {
  c::SimulationState state = makeState();
  c::UnitSystem units = c::makeUnitSystem("kpc", "msun", "km_s");
  p::AgnInjectionContext ctx;
  p::LocalBhSupportExchange exchange;
};

struct Budgets {
  double thermal = 0.0;
  double kick = 0.0;
  double jet = 0.0;
};

// One black hole holding the given budgets; its jet axis is +z.
void arm(Setup& s, const Budgets& budget, double bh_mass, const std::array<double, 3>& gas_velocity,
         const std::array<double, 3>& bh_velocity) {
  s.state = makeState();
  for (std::size_t r = 0; r < s.state.cells.size(); ++r) {
    s.state.gas_cells.velocity_x_peculiar[r] = gas_velocity[0];
    s.state.gas_cells.velocity_y_peculiar[r] = gas_velocity[1];
    s.state.gas_cells.velocity_z_peculiar[r] = gas_velocity[2];
  }
  s.state.particles.velocity_x_peculiar[0] = bh_velocity[0];
  s.state.particles.velocity_y_peculiar[0] = bh_velocity[1];
  s.state.particles.velocity_z_peculiar[0] = bh_velocity[2];
  p::BlackHoleEngineRecord rec{};
  rec.horizon_mass_code = bh_mass;
  rec.pending_thermal_energy_code = budget.thermal;
  rec.pending_kick_energy_code = budget.kick;
  rec.pending_jet_energy_code = budget.jet;
  rec.disk_angular_momentum_code = {0.0, 0.0, 1.0};
  rec.last_kernel_radius_proper_code = 1.5;
  rec.flags = p::kBhFlagInitialized;
  s.state.particles.mass_code[0] = rec.dynamicalMassCode();
  p::BlackHoleEngineStore store(s.state);
  store.put(99U, rec);
  store.store(s.state);
  s.ctx.frame = p::ProperFrameContext::isolated(s.units);
  s.ctx.time_end_code = 1.0e-3;
  s.ctx.interval_index = 1U;
  s.ctx.box = p::PeriodicBox{{k_extent, k_extent, k_extent}, true};
}

c::AgnFeedbackConfig channels() {
  c::AgnFeedbackConfig agn;
  agn.model = c::AgnFeedbackModelConfig::kChannelsV1;
  agn.thermal_efficiency = 0.01;
  agn.kick_efficiency = 0.01;
  agn.jet_efficiency = 0.01;
  agn.jet_half_opening_deg = 40.0;  // this coarse grid has no cell centre within 15 degrees
  agn.jet_model = c::AgnJetModelConfig::kMomentumEntrainment;
  return agn;
}

// Energy the gas and the black hole gained, computed here from the velocity
// changes so that it does not share the production rounding.
double kineticAndThermalGain(const Setup& before, const Setup& after) {
  double gain = 0.0;
  const auto add = [&gain](double mass, const std::array<double, 3>& a, const std::array<double, 3>& b) {
    for (std::size_t axis = 0; axis < 3U; ++axis) gain += 0.5 * mass * (b[axis] - a[axis]) * (b[axis] + a[axis]);
  };
  const auto gas = [](const c::SimulationState& s, std::size_t r) {
    return std::array<double, 3>{s.gas_cells.velocity_x_peculiar[r], s.gas_cells.velocity_y_peculiar[r],
                                 s.gas_cells.velocity_z_peculiar[r]};
  };
  const auto hole = [](const c::SimulationState& s) {
    return std::array<double, 3>{s.particles.velocity_x_peculiar[0], s.particles.velocity_y_peculiar[0],
                                 s.particles.velocity_z_peculiar[0]};
  };
  for (std::size_t r = 0; r < after.state.cells.size(); ++r) {
    const double mass = after.state.cells.mass_code[r];
    add(mass, gas(before.state, r), gas(after.state, r));
    gain += mass * (after.state.gas_cells.internal_energy_code[r] - before.state.gas_cells.internal_energy_code[r]);
  }
  add(after.state.particles.mass_code[0], hole(before.state), hole(after.state));
  return gain;
}

// `gain_tolerance` is relative to the released energy. It bounds the round-off
// of the stored state (a fast cell's internal energy is recovered from a large
// total), which is not what the production gate checks.
void expectInjected(const Budgets& budget, double bh_mass, const std::array<double, 3>& gas_velocity,
                    const std::array<double, 3>& bh_velocity, double gain_tolerance) {
  Setup s;
  arm(s, budget, bh_mass, gas_velocity, bh_velocity);
  Setup before;
  arm(before, budget, bh_mass, gas_velocity, bh_velocity);
  const auto report = p::AgnFeedbackInjector(channels()).apply(s.state, s.ctx, s.exchange);
  const double released = report.thermal_injected_code + report.kinetic_budget_injected_code +
      report.jet_budget_injected_code;
  const double requested = budget.thermal + budget.kick + budget.jet;
  CHUI_REQUIRE(std::abs(released - requested) <= 1.0e-12 * requested);
  CHUI_REQUIRE(report.max_energy_closure_residual <= 1.0e-10);
  const double gain = kineticAndThermalGain(before, s);
  CHUI_REQUIRE(std::abs(gain - requested) <= gain_tolerance * requested);
}

// The case C14 found: gas moving at 5e4 km/s takes a small jet or kick. Its
// kinetic energy is about 1e7 times the energy released.
void testFastGas() {
  expectInjected({.jet = 1.0e9}, 1.0e7, {5.0e4, 0.0, 0.0}, {0.0, 0.0, 0.0}, 1.0e-4);
  expectInjected({.jet = 1.0e9}, 1.0e7, {3.0e4, -2.0e4, 5.0e4}, {0.0, 0.0, 0.0}, 1.0e-4);
  expectInjected({.kick = 1.0e9}, 1.0e7, {3.0e4, -2.0e4, 5.0e4}, {0.0, 0.0, 0.0}, 1.0e-4);
}

// A heavy black hole in motion releases little energy: (m v) / m is not v to
// the last bit, and that alone is far more than 1e-10 of the release.
void testMovingBlackHole() {
  expectInjected({.thermal = 1.0}, 10098960.2, {10.0, 0.0, 0.0}, {500.1, 0.0, 0.0}, 1.0e-2);
  expectInjected({.thermal = 1.0}, 10192215.74, {10.0, 0.0, 0.0}, {0.0, 999.1, 0.0}, 1.0e-2);
}

// Gas and black hole moving together (a fast galaxy).
void testComovingGasAndBlackHole() {
  expectInjected({.jet = 1.0e9}, 10098960.2, {5.0e4, 0.0, 0.0}, {5.0e4, 0.0, 0.0}, 1.0e-4);
  expectInjected({.kick = 1.0e9}, 10098960.2, {3.0e4, -2.0e4, 5.0e4}, {3.0e4, -2.0e4, 5.0e4}, 1.0e-4);
}

// A kick into inflowing gas with a very small release: the energy-consistent
// amplitude tends to -B/C, so the momentum does not shrink with the release and
// far larger terms cancel down to it. The check allows their round-off (owner,
// 1 January 2027); 1e-10 of the release alone cannot be met in double precision.
void testSmallKickIntoInflow() {
  for (const double energy : {1.0, 1.0e-3}) {
    Setup s;
    arm(s, {.kick = energy}, 1.0e7, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});
    for (std::size_t r = 0; r < s.state.cells.size(); ++r) {
      // Towards a point off the black hole, with some rotation.
      const double x = s.state.cells.center_x_comoving[r] - 2.1;
      const double y = s.state.cells.center_y_comoving[r] - 1.95;
      const double z = s.state.cells.center_z_comoving[r] - 2.03;
      s.state.gas_cells.velocity_x_peculiar[r] = -3.1 * x - 7.0 * y;
      s.state.gas_cells.velocity_y_peculiar[r] = -3.1 * y + 7.0 * x;
      s.state.gas_cells.velocity_z_peculiar[r] = -3.1 * z;
    }
    const auto report = p::AgnFeedbackInjector(channels()).apply(s.state, s.ctx, s.exchange);
    CHUI_REQUIRE(report.kinetic_budget_injected_code == energy);
    // Momentum of finite size, whatever the release: the case being tested.
    CHUI_REQUIRE(std::abs(s.state.gas_cells.velocity_x_peculiar[0]) > 1.0);
  }
  // A black hole moving fast through gas at rest: the same round-off, through
  // dp . v_bh.
  Setup s;
  arm(s, {.kick = 1.0}, 10098960.2, {0.0, 0.0, 0.0}, {3.0e4, -2.0e4, 5.0e4});
  const auto report = p::AgnFeedbackInjector(channels()).apply(s.state, s.ctx, s.exchange);
  CHUI_REQUIRE(report.kinetic_budget_injected_code == 1.0);
}

// A small momentum jet into fast gas: the two lobes' v . dp terms are far larger
// than the release and cancel between the lobes. Same round-off room as a kick
// (owner, 1 January 2027).
void testSmallJetIntoFastGas() {
  for (const double energy : {1.0, 1.0e-3}) {
    Setup s;
    arm(s, {.jet = energy}, 1.0e7, {3.0e4, -2.0e4, 5.0e4}, {0.0, 0.0, 0.0});
    // Off the grid's symmetry point, so mirrored cells do not cancel bit for bit.
    s.state.particles.position_x_comoving[0] = 2.1;
    s.state.particles.position_y_comoving[0] = 1.95;
    s.state.particles.position_z_comoving[0] = 2.03;
    const auto report = p::AgnFeedbackInjector(channels()).apply(s.state, s.ctx, s.exchange);
    CHUI_REQUIRE(report.jet_budget_injected_code == energy);
    CHUI_REQUIRE(report.jet_mass_injected_code == 0.0);  // a momentum jet
  }
}

}  // namespace

int main() {
  testFastGas();
  testMovingBlackHole();
  testComovingGasAndBlackHole();
  testSmallKickIntoInflow();
  testSmallJetIntoFastGas();
  return 0;
}

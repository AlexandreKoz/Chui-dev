// Pass 20A (R20-03): prepare / publish split of the MHD gas adapter.
//
//  * validateMhdGasPublication() refuses, before any write, every row whose
//    PUBLISHED values would be non-positive or non-finite, and every row map or
//    canonical lane layout the publication could not write;
//  * publishValidatedMhdGas() is noexcept and writes exactly
//    rho, m/rho, e_th/rho, (gamma-1) e_th, metal V and rho V with
//    e_th = E_c - |m|^2/(2 rho) - B_c^2/(2a);
//  * storeMhdGasToState() is the two in sequence, bit for bit.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "../../support/test_require.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/mhd/mhd_runtime_adapter.hpp"
#include "cosmosim/mhd/mhd_validation.hpp"
#include "mhd_test_fixtures.hpp"

namespace {

using namespace cosmosim;
constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_a = 0.5;
constexpr std::size_t k_cells = 4U * 4U * 4U;

mhd::test::GasPrimitive profile(std::array<double, 3> x) {
  return {.rho = 1.0 + x[0], .velocity = {0.3, -0.2, 0.1 * x[1]}, .pressure = 0.4 + x[2], .metal_fraction = 0.02};
}

struct Fixture {
  mhd::test::TestLevel level{{4, 4, 4}, {4, 4, 4}, {0.25, 0.25, 0.25}, mhd::test::periodicDomain()};
  core::SimulationState state;
  std::vector<std::uint32_t> rows;
  Fixture() {
    level.initialize(profile, {0.4, 0.3, -0.2}, {}, k_a, k_gamma);
    state.resizeCells(k_cells + 2U);  // two rows of another owner
    std::fill(state.gas_cells.density_code.begin(), state.gas_cells.density_code.end(), 7.0);
    for (std::size_t cell = 0; cell < k_cells; ++cell) rows.push_back(static_cast<std::uint32_t>(k_cells - cell));
  }
  mhd::MhdFaceFluxView faces() {
    const mhd::MhdFaceFluxMutableView& f = level.binding(0).faces;
    return {f.geometry, f.phi_x, f.phi_y, f.phi_z, f.patch_id, f.geometry_generation, f.refinement_level};
  }
  void validate() {
    mhd::validateMhdGasPublication(state, level.binding(0).geometry, rows, level.gas(0), faces(), k_a, k_gamma);
  }
  std::vector<double> lanes() const {
    std::vector<double> all;
    const auto add = [&all](const auto& lane) { all.insert(all.end(), lane.begin(), lane.end()); };
    add(state.gas_cells.density_code);
    add(state.gas_cells.velocity_x_peculiar);
    add(state.gas_cells.velocity_y_peculiar);
    add(state.gas_cells.velocity_z_peculiar);
    add(state.gas_cells.internal_energy_code);
    add(state.gas_cells.pressure_code);
    add(state.gas_cells.metal_mass_code);
    add(state.cells.mass_code);
    return all;
  }
};

bool close(double a, double b) { return std::abs(a - b) <= 1.0e-13 * std::max(1.0, std::abs(b)); }

void testPublishedValues() {
  static_assert(noexcept(mhd::publishValidatedMhdGas(
      std::declval<core::SimulationState&>(), std::declval<const mhd::MhdPatchGeometry&>(),
      std::declval<std::span<const std::uint32_t>>(), std::declval<const mhd::MhdGasStateSoa&>(),
      std::declval<const mhd::MhdFaceFluxView&>(), 1.0, 1.0)));
  Fixture f;
  const mhd::MhdPatchGeometry& g = f.level.binding(0).geometry;
  const std::vector<double> before = f.lanes();
  f.validate();
  CHUI_REQUIRE(f.lanes() == before);  // the preparation only reads
  mhd::publishValidatedMhdGas(f.state, g, f.rows, f.level.gas(0), f.faces(), k_a, k_gamma);
  const double volume = 0.25 * 0.25 * 0.25;
  for (std::size_t k = 0; k < 4U; ++k) {
    for (std::size_t j = 0; j < 4U; ++j) {
      for (std::size_t i = 0; i < 4U; ++i) {
        const std::uint32_t row = f.rows[g.cellIndex(i, j, k)];
        const mhd::test::GasPrimitive w = profile({(i + 0.5) * 0.25, (j + 0.5) * 0.25, (k + 0.5) * 0.25});
        CHUI_REQUIRE(close(f.state.gas_cells.density_code[row], w.rho));
        CHUI_REQUIRE(close(f.state.gas_cells.velocity_x_peculiar[row], w.velocity[0]));
        CHUI_REQUIRE(close(f.state.gas_cells.velocity_y_peculiar[row], w.velocity[1]));
        CHUI_REQUIRE(close(f.state.gas_cells.velocity_z_peculiar[row], w.velocity[2]));
        CHUI_REQUIRE(close(f.state.gas_cells.pressure_code[row], w.pressure));
        CHUI_REQUIRE(close(f.state.gas_cells.internal_energy_code[row], w.pressure / ((k_gamma - 1.0) * w.rho)));
        CHUI_REQUIRE(close(f.state.gas_cells.metal_mass_code[row], 0.02 * w.rho * volume));
        CHUI_REQUIRE(close(f.state.cells.mass_code[row], w.rho * volume));
      }
    }
  }
  CHUI_REQUIRE(f.state.gas_cells.density_code[0] == 7.0 && f.state.gas_cells.density_code[k_cells + 1U] == 7.0);
  Fixture combined;
  mhd::storeMhdGasToState(combined.state, g, combined.rows, combined.level.gas(0), combined.faces(), k_a, k_gamma);
  CHUI_REQUIRE(combined.lanes() == f.lanes());
}

void requireRefused(const std::function<void(Fixture&)>& damage, mhd::MhdErrorCode expected) {
  Fixture f;
  damage(f);
  const std::vector<double> before = f.lanes();
  bool refused = false;
  try {
    f.validate();
  } catch (const mhd::MhdError& error) {
    refused = error.code() == expected;
  }
  CHUI_REQUIRE(refused);
  const std::vector<double> after = f.lanes();
  CHUI_REQUIRE(before == after);
}

void testRefusalsBeforeAnyWrite() {
  using Code = mhd::MhdErrorCode;
  constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();
  // The damaged cell is the LAST one: a check interleaved with writes would
  // already have published the others.
  const auto withLast = [](const std::function<void(mhd::MhdConservedState&)>& change) {
    return [change](Fixture& f) {
      mhd::MhdConservedState c = f.level.gas(0).loadGas(k_cells - 1U);
      change(c);
      f.level.gas(0).storeGas(k_cells - 1U, c);
    };
  };
  requireRefused(withLast([](auto& c) { c.rho_comoving = 0.0; }), Code::kNonPositiveState);
  requireRefused(withLast([](auto& c) { c.rho_comoving = k_nan; }), Code::kNonPositiveState);
  requireRefused(withLast([](auto& c) { c.total_energy_density_comoving = k_nan; }), Code::kNonPositiveState);
  // Positive total energy that kinetic + magnetic energy exceed.
  requireRefused(withLast([](auto& c) { c.total_energy_density_comoving = 0.25; }), Code::kNonPositiveState);
  requireRefused(withLast([](auto& c) { c.momentum_density_z_comoving = k_nan; }), Code::kNonPositiveState);
  requireRefused(withLast([](auto& c) { c.metal_mass_density_comoving = k_nan; }), Code::kNonPositiveState);
  requireRefused([](Fixture& f) { f.state.gas_cells.pressure_code.pop_back(); }, Code::kStaleGeometry);
  // Row maps the publication could not write exactly once.
  for (const std::uint32_t row : {static_cast<std::uint32_t>(k_cells + 2U), 5U}) {  // out of range, duplicate
    Fixture f;
    f.rows.back() = row;
    bool refused = false;
    try {
      f.validate();
    } catch (const mhd::MhdError&) {
      refused = true;
    }
    CHUI_REQUIRE(refused);
  }
}

}  // namespace

int main() {
  testPublishedValues();
  testRefusalsBeforeAnyWrite();
  return 0;
}

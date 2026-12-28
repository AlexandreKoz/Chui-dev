// Continuation v02 (F03) regression, NOT RUN: conservative radiation remap
// after regrid. A single 4^3 root leaf is refined into eight 4^3 children
// (remap copies the parent density: sum E V and sum F V conserved bitwise
// up to roundoff, realizability |F| <= c E preserved), then derefined back
// (remap averages the eight children: original values restored to 1e-14).
// An uncovered new leaf (moments of the region absent) is refused.
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cosmosim/radiation/radiation_runtime.hpp"

namespace core = cosmosim::core;
namespace rad = cosmosim::radiation;

namespace {

void setPatch(core::SimulationState& s, std::size_t p, std::uint64_t id, std::uint64_t parent, int level,
              std::array<double, 3> origin, double extent) {
  s.patches.patch_id[p] = id;
  s.patches.parent_patch_id[p] = parent;
  s.patches.level[p] = level;
  s.patches.morton_key[p] = id;
  s.patches.origin_x_comoving[p] = origin[0];
  s.patches.origin_y_comoving[p] = origin[1];
  s.patches.origin_z_comoving[p] = origin[2];
  s.patches.extent_x_comoving[p] = extent;
  s.patches.extent_y_comoving[p] = extent;
  s.patches.extent_z_comoving[p] = extent;
  s.patches.cell_dim_x[p] = 4U;
  s.patches.cell_dim_y[p] = 4U;
  s.patches.cell_dim_z[p] = 4U;
  s.patches.cell_count[p] = 64U;
  s.patches.owning_rank[p] = 0U;
}

std::array<double, 4> integrals(const core::RadiationMomentSoa& r) {
  std::array<double, 4> sum{};
  for (const auto& rec : r.patches) {
    const double v = rec.cell_width_x_comoving * rec.cell_width_y_comoving * rec.cell_width_z_comoving;
    for (std::size_t i = 0; i < 64U * r.group_count; ++i) {
      sum[0] += v * r.energy_density_comoving[rec.value_offset + i];
      sum[1] += v * r.flux_x_comoving[rec.value_offset + i];
      sum[2] += v * r.flux_y_comoving[rec.value_offset + i];
      sum[3] += v * r.flux_z_comoving[rec.value_offset + i];
    }
  }
  return sum;
}

}  // namespace

int main() {
  core::SimulationState state;
  state.resizePatches(1U);
  setPatch(state, 0, 1U, 0U, 0, {0.0, 0.0, 0.0}, 1.0);
  rad::RadiationSpectralDefinition spectrum;
  spectrum.profile = "two_group_test";
  spectrum.sha256 = "test";
  spectrum.edges_ev = {13.6, 24.6, 54.4};
  spectrum.grey = false;
  spectrum.groups.resize(2U);
  rad::allocateRadiationState(state, spectrum, 1.0, 1.0, 0U);
  for (std::size_t i = 0; i < state.radiation.energy_density_comoving.size(); ++i) {
    state.radiation.energy_density_comoving[i] = 1.0 + 0.01 * static_cast<double>(i);
    state.radiation.flux_x_comoving[i] = 0.3 * state.radiation.energy_density_comoving[i];
  }
  // Photochemistry remainder: a mass per cell, so splits and merges keep the sum.
  auto& rem = state.radiation.species_remainder_mass_code;
  rem.resize(64U * 5U);
  for (std::size_t i = 0; i < rem.size(); ++i) rem[i] = (i % 2U == 0U ? 1.0 : -1.0) * 1.0e-20 * static_cast<double>(i + 1U);
  const core::RadiationMomentSoa original = state.radiation;
  auto species = [](const core::RadiationMomentSoa& r) {
    std::array<double, 5> sum{};
    for (std::size_t i = 0; i < r.species_remainder_mass_code.size(); ++i) sum[i % 5U] += r.species_remainder_mass_code[i];
    return sum;
  };
  const auto species_before = species(original);
  const auto before = integrals(state.radiation);
  // Refine: root becomes a covered parent; eight children leaves.
  state.resizePatches(9U);
  for (std::size_t c = 0; c < 8U; ++c) {
    setPatch(state, 1U + c, 10U + c, 1U, 1, {0.5 * (c & 1U), 0.5 * ((c >> 1U) & 1U), 0.5 * ((c >> 2U) & 1U)}, 0.5);
  }
  rad::remapRadiationAfterRegrid(state, 0U, nullptr);
  CHUI_REQUIRE(state.radiation.patches.size() == 8U);
  const auto refined = integrals(state.radiation);
  CHUI_REQUIRE(state.radiation.species_remainder_mass_code.size() == 8U * 64U * 5U);
  CHUI_REQUIRE(state.radiation.species_remainder_mass_code[0] == original.species_remainder_mass_code[0] / 8.0);
  for (std::size_t q = 0; q < 5U; ++q) {
    CHUI_REQUIRE(std::abs(species(state.radiation)[q] - species_before[q]) <= 1.0e-13 * std::abs(species_before[q]));
  }
  for (int q = 0; q < 4; ++q) CHUI_REQUIRE(std::abs(refined[q] - before[q]) <= 1.0e-13 * std::abs(before[q]) + 1e-300);
  for (std::size_t i = 0; i < state.radiation.energy_density_comoving.size(); ++i) {
    CHUI_REQUIRE(std::abs(state.radiation.flux_x_comoving[i]) <= state.radiation.energy_density_comoving[i]);
  }
  // Derefine back.
  state.resizePatches(1U);
  setPatch(state, 0, 1U, 0U, 0, {0.0, 0.0, 0.0}, 1.0);
  rad::remapRadiationAfterRegrid(state, 0U, nullptr);
  CHUI_REQUIRE(state.radiation.patches.size() == 1U);
  for (std::size_t i = 0; i < original.energy_density_comoving.size(); ++i) {
    CHUI_REQUIRE(std::abs(state.radiation.energy_density_comoving[i] - original.energy_density_comoving[i]) <=
                 1.0e-14 * original.energy_density_comoving[i]);
  }
  CHUI_REQUIRE(state.radiation.species_remainder_mass_code.size() == 64U * 5U);
  for (std::size_t i = 0; i < 64U * 5U; ++i) {
    CHUI_REQUIRE(std::abs(state.radiation.species_remainder_mass_code[i] - original.species_remainder_mass_code[i]) <=
                 1.0e-14 * std::abs(original.species_remainder_mass_code[i]));
  }
  // Uncovered leaf: a patch outside the old records is refused.
  state.resizePatches(2U);
  setPatch(state, 1, 99U, 0U, 0, {1.0, 0.0, 0.0}, 1.0);
  bool refused = false;
  try {
    rad::remapRadiationAfterRegrid(state, 0U, nullptr);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  return 0;
}

// BAR-H01: startup needs only the root patch specification, so the spec-only
// layout must not allocate a face or a row map per cell, and must accept and
// reject exactly what the full layout does.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "workflows/internal/cartesian_gas_cell_layout.hpp"

namespace {
bool g_track = false;
std::size_t g_largest = 0U;
}  // namespace

void* operator new(std::size_t bytes) {
  if (g_track) g_largest = std::max(g_largest, bytes);
  if (void* p = std::malloc(bytes == 0U ? 1U : bytes)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
  using cosmosim::workflows::internal::CartesianGasCellLayoutContent;
  using cosmosim::workflows::internal::buildCartesianGasCellRowLayout;
  constexpr std::uint32_t n = 16U;
  constexpr std::size_t cells = n * n * n;
  cosmosim::core::SimulationState state;
  state.resizeCells(cells);
  for (std::uint32_t row = 0; row < cells; ++row) {
    // Dense order deliberately differs from the geometric order.
    const std::uint32_t site = (row * 7U) % cells;
    state.cells.center_x_comoving[row] = 0.25 + 0.5 * (site % n);
    state.cells.center_y_comoving[row] = 0.25 + 0.5 * ((site / n) % n);
    state.cells.center_z_comoving[row] = 0.25 + 0.5 * (site / (n * n));
    state.gas_cells.gas_cell_id[row] = 100U + row;
    state.gas_cells.parent_particle_id[row] = 0U;
  }
  state.refreshGasCellIdentityMapFromSidecarLanes();
  const auto frozen = cosmosim::core::loadFrozenConfigFromString(
      "schema_version = 1\n\n[mode]\nmode = isolated_galaxy\n\n[numerics]\ntreepm_enable_window_deconvolution = false\n", "layout_spec");
  const cosmosim::core::SimulationConfig& config = frozen.config;

  const auto full = buildCartesianGasCellRowLayout(state, config);
  assert(full.ok());
  g_track = true;
  const auto lean = buildCartesianGasCellRowLayout(state, config, CartesianGasCellLayoutContent::kSpecOnly);
  g_track = false;
  assert(lean.ok());
  assert(g_largest <= cells * sizeof(double));
  assert(lean.layout.dense_row_by_geometry_row.empty() && lean.layout.geometry_row_by_dense_row.empty());
  const auto& a = full.layout.spec;
  const auto& b = lean.layout.spec;
  assert(a.nx == b.nx && a.ny == b.ny && a.nz == b.nz && a.nx == n);
  assert(a.origin_x_comoving == b.origin_x_comoving && a.origin_y_comoving == b.origin_y_comoving &&
         a.origin_z_comoving == b.origin_z_comoving);
  assert(a.cell_width_x_comoving == b.cell_width_x_comoving &&
         a.cell_width_y_comoving == b.cell_width_y_comoving &&
         a.cell_width_z_comoving == b.cell_width_z_comoving);

  // Two cells on one site (each axis stays complete): both contents refuse it.
  state.cells.center_x_comoving[0] = state.cells.center_x_comoving[1];
  state.cells.center_y_comoving[0] = state.cells.center_y_comoving[1];
  state.cells.center_z_comoving[0] = state.cells.center_z_comoving[1];
  const auto full_duplicate = buildCartesianGasCellRowLayout(state, config);
  const auto lean_duplicate =
      buildCartesianGasCellRowLayout(state, config, CartesianGasCellLayoutContent::kSpecOnly);
  assert(!full_duplicate.ok());
  assert(full_duplicate.diagnostic == lean_duplicate.diagnostic);
  return 0;
}

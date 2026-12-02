// CHUI RT/BH/AGN + RMHD corrective pass 02 benchmark driver (AUTHORED, NOT
// RUN; no performance claim). Measures, on a uniform periodic patch:
//  1. AGN radiation source planning + filling (A07/D01/D03 protocol) for a
//     kernel covering many recipient cells: deposits per second and the
//     exact planned deposit count (memory scale law: recipients x groups x
//     sizeof(RadiationSourceDeposit)), versus BH kernel radius;
//  2. the grey radiation-matter exchange on magnetized gas (RMHD profile):
//     cell updates per second and the RT interval workspace scale law
//     (radiationIntervalWorkspaceBytes) next to the face-flux bytes.
// Usage: bench_rmhd_source_exchange [n_cells_per_axis=32]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_sources.hpp"

namespace c = cosmosim::core;
namespace p = cosmosim::physics;
namespace r = cosmosim::radiation;

int main(int argc, char** argv) {
  const std::uint32_t n = argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 32U;
  c::SimulationState s;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.cell_count[0] = n * n * n;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = 1.0;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = static_cast<std::uint16_t>(n);
  s.resizeCells(n * n * n);
  const double dx = 1.0 / n;
  for (std::size_t row = 0; row < s.cells.size(); ++row) {
    s.cells.mass_code[row] = dx * dx * dx;
    s.gas_cells.density_code[row] = 1.0;
    s.gas_cells.internal_energy_code[row] = 1.0;
    s.gas_cells.temperature_code[row] = 1.0;
    s.gas_cells.velocity_x_peculiar[row] = 10.0;
    s.gas_cells.gas_cell_id[row] = 1U + row;
  }
  s.resizeParticles(1);
  s.particles.position_x_comoving[0] = s.particles.position_y_comoving[0] = s.particles.position_z_comoving[0] = 0.5;
  s.particles.mass_code[0] = 1.0;
  s.particle_sidecar.particle_id[0] = 7U;
  s.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  s.black_holes.resize(1);
  s.black_holes.particle_index[0] = 0U;
  r::SpectralShape flat;
  r::RadiationRuntimeSettings rs;
  rs.spectrum = r::buildRadiationSpectralDefinition("grey", 0.0, flat);
  rs.config.enabled = true;
  rs.coupling_model = r::RadiationCouplingModel::kGreyThermalReference;
  rs.coupling.c_code = rs.coupling.c_hat_code = rs.transport.c_hat_code = 1.0;
  rs.coupling.kappa_absorption_code = 1.0;
  rs.coupling.radiation_constant_code = 1.0e-2;
  rs.transport.domain_extent_comoving = {1.0, 1.0, 1.0};
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  const auto frame = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  p::PeriodicBox box;
  box.extent = {1.0, 1.0, 1.0};
  box.periodic = true;
  p::LocalBhSupportExchange exchange;
  const std::vector<double> frac{1.0};
  for (const double h : {0.05, 0.1, 0.2, 0.4}) {
    p::BlackHoleEngineStore store;
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = 1.0;
    rec.pending_radiation_energy_code = 1.0;
    rec.last_kernel_radius_proper_code = h;
    store.put(7U, rec);
    store.store(s);
    const auto t0 = std::chrono::steady_clock::now();
    const auto plan = r::planAgnRadiationSources(s, frac, frame, box, 1U, exchange);
    std::vector<r::RadiationSourceDeposit> deposits;
    deposits.reserve(plan.local_deposit_count);
    (void)r::fillAgnRadiationSources(s, plan, frac, frame, box, 0.01, exchange, deposits);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("agn_source_routing n=%u h=%.3f recipients=%llu deposit_bytes=%llu seconds=%.6e\n", n, h,
                static_cast<unsigned long long>(plan.local_deposit_count),
                static_cast<unsigned long long>(plan.local_deposit_count * sizeof(r::RadiationSourceDeposit)), sec);
  }
  const r::RadiationRuntime runtime(rs);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.05;
  in.frame_end = frame;
  const auto t0 = std::chrono::steady_clock::now();
  const auto rep = runtime.advanceInterval(s, in);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const std::uint64_t cells = static_cast<std::uint64_t>(n) * n * n;
  std::printf("rmhd_grey_exchange n=%u substeps=%u newton=%llu cell_updates_per_s=%.6e workspace_bytes=%llu "
              "face_flux_bytes=%llu\n",
              n, rep.substeps, static_cast<unsigned long long>(rep.newton_iterations),
              sec > 0.0 ? static_cast<double>(rep.substeps) * cells / sec : 0.0,
              static_cast<unsigned long long>(r::radiationIntervalWorkspaceBytes(
                  cells, cells, rs.coupling_model, 0U, 1U, 1U)),
              static_cast<unsigned long long>(3ULL * (n + 1ULL) * n * n * sizeof(double)));
  return 0;
}

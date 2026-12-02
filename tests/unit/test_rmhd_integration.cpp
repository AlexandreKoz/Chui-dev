// CHUI combined radiation-MHD (RMHD) integration sources, pass 02 (R02, R03,
// R08, R09, R10; labels rmhd, rt_bh_agn). AUTHORED, NOT RUN: nothing here has
// been compiled or executed. See
// docs/architecture/chui_rmhd_integration_specification_v01.md section 12.
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"

namespace c = cosmosim::core;
namespace p = cosmosim::physics;
namespace r = cosmosim::radiation;

namespace {

constexpr std::uint32_t k_n = 4U;
constexpr double k_extent = 1.0;

bool rejects(const std::string& text, const std::string& needle) {
  try {
    (void)c::loadFrozenConfigFromString(text, "rmhd_case");
  } catch (const c::ConfigError& error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}

// Uniform periodic 4^3 leaf with a magnetic face state (constant normal
// fluxes: divergence free) and gas of density 1 (isolated frame, a = 1).
c::SimulationState makeMagnetizedRadiationGas(double u, double vx) {
  c::SimulationState s;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = k_n * k_n * k_n;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_extent;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = static_cast<std::uint16_t>(k_n);
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(k_n * k_n * k_n);
  const double dx = k_extent / k_n;
  for (std::size_t row = 0; row < s.cells.size(); ++row) {
    s.cells.mass_code[row] = dx * dx * dx;
    s.gas_cells.density_code[row] = 1.0;
    s.gas_cells.internal_energy_code[row] = u;
    s.gas_cells.temperature_code[row] = u;  // T/u = 1 (test closure)
    s.gas_cells.velocity_x_peculiar[row] = vx;
    s.gas_cells.gas_cell_id[row] = 1U + row;
  }
  c::MagneticFacePatchRecord rec;
  rec.patch_id = 1U;
  rec.nx = rec.ny = rec.nz = k_n;
  rec.cell_width_x_comoving = rec.cell_width_y_comoving = rec.cell_width_z_comoving = dx;
  const std::size_t fx = static_cast<std::size_t>(k_n + 1U) * k_n * k_n;
  rec.flux_x_offset = 0U;
  rec.flux_y_offset = 0U;
  rec.flux_z_offset = 0U;
  s.magnetic_faces.patches.push_back(rec);
  s.magnetic_faces.face_flux_x_comoving.assign(fx, 0.3 * dx * dx);  // B_x = 0.3 (strong field, low beta)
  s.magnetic_faces.face_flux_y_comoving.assign(fx, 0.1 * dx * dx);
  s.magnetic_faces.face_flux_z_comoving.assign(fx, 0.0);
  return s;
}

r::RadiationRuntimeSettings greySettings(double kappa_absorption, double kappa_scattering, double c_hat_fraction) {
  r::SpectralShape flat;
  r::RadiationRuntimeSettings rs;
  rs.spectrum = r::buildRadiationSpectralDefinition("grey", 0.0, flat);
  rs.config.enabled = true;
  rs.config.spectral_profile = c::RtSpectralProfileConfig::kGrey;
  rs.config.opacity_model = c::RtOpacityModelConfig::kConstantReference;
  rs.coupling_model = r::RadiationCouplingModel::kGreyThermalReference;
  rs.coupling.c_code = 1.0;
  rs.coupling.c_hat_code = c_hat_fraction;
  rs.coupling.kappa_absorption_code = kappa_absorption;
  rs.coupling.kappa_scattering_code = kappa_scattering;
  rs.coupling.radiation_constant_code = 1.0e-2;
  rs.transport.c_hat_code = c_hat_fraction;
  rs.transport.boundary = c::RtBoundaryConfig::kPeriodic;
  rs.transport.domain_extent_comoving = {k_extent, k_extent, k_extent};
  return rs;
}

r::RadiationIntervalInputs isolatedInterval(double dt) {
  r::RadiationIntervalInputs in;
  in.dt_proper_code = dt;
  in.frame_end = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  return in;
}

double gasHydroEnergy(const c::SimulationState& s) {
  double e = 0.0;
  for (std::size_t row = 0; row < s.cells.size(); ++row) {
    const double vx = s.gas_cells.velocity_x_peculiar[row];
    const double vy = s.gas_cells.velocity_y_peculiar[row];
    const double vz = s.gas_cells.velocity_z_peculiar[row];
    e += s.cells.mass_code[row] * (s.gas_cells.internal_energy_code[row] + 0.5 * (vx * vx + vy * vy + vz * vz));
  }
  return e;
}

double radiationEnergy(const c::SimulationState& s) {
  const double vol = std::pow(k_extent / k_n, 3);
  double e = 0.0;
  for (const double v : s.radiation.energy_density_comoving) e += v * vol;
  return e;
}

// R08: schema capability table and run-wide write schema selection.
void testRestartSchemaCapabilities() {
  namespace io = cosmosim::io;
  CHUI_REQUIRE(io::restartSchemaHasMhd(26U) && !io::restartSchemaHasRadiation(26U));
  CHUI_REQUIRE(!io::restartSchemaHasMhd(27U) && io::restartSchemaHasRadiation(27U));
  CHUI_REQUIRE(io::restartSchemaHasMhd(28U) && io::restartSchemaHasRadiation(28U));
  CHUI_REQUIRE(!io::restartSchemaHasMhd(25U) && !io::restartSchemaHasRadiation(25U));
  CHUI_REQUIRE(io::restartWriteSchemaFor(true, true).name == "cosmosim_restart_v28");
  CHUI_REQUIRE(io::restartWriteSchemaFor(true, false).version == io::mhdRestartSchema().version);
  CHUI_REQUIRE(io::restartWriteSchemaFor(false, true).version == io::radiationRestartSchema().version);
  CHUI_REQUIRE(io::restartWriteSchemaFor(false, false).version == io::restartSchema().version);
  CHUI_REQUIRE(io::isRestartSchemaCompatible(28U));
}

// R09: a simultaneous enable flag is not an RMHD model; the coupling key is
// inert (refused) without MHD. (The MHD-enabled refusal case uses a deck
// whose MHD section must itself validate; see the ledger note R09.)
void testAdmissionMatrix() {
  const std::string grey =
      "mode.mode = isolated_galaxy\n"
      "physics.enable_cooling = false\n"
      "physics.rt_enabled = true\n"
      "physics.rt_spectral_profile = grey\n"
      "physics.rt_opacity_model = constant_reference\n"
      "physics.rt_constant_absorption_cm2_g = 0.4\n"
      "physics.rt_allow_reference_models = true\n";
  CHUI_REQUIRE(rejects(grey + "physics.rt_rmhd_coupling = ideal_reference\n", "requires mhd.enabled=true"));
  CHUI_REQUIRE(rejects(grey + "mhd.enabled = true\n", "explicit combined profile"));
  CHUI_REQUIRE(rejects(grey + "mhd.enabled = true\nphysics.rt_rmhd_coupling = ideal_reference\n"
                              "mhd_nonideal.enabled = true\n",
                       "non-ideal"));
}

// R03: magnetized gas with zero radiation and zero absorption: the exchange
// is the identity (standalone MHD equivalence of the gas lanes, bitwise).
void testZeroRadiationLimitIsIdentity() {
  auto s = makeMagnetizedRadiationGas(1.0, 0.5);
  const auto rs = greySettings(0.0, 3.0, 1.0);
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  const auto u0 = s.gas_cells.internal_energy_code;
  const auto v0 = s.gas_cells.velocity_x_peculiar;
  const r::RadiationRuntime runtime(rs);
  const auto rep = runtime.advanceInterval(s, isolatedInterval(0.05));
  CHUI_REQUIRE(rep.touched_gas_rows.empty());
  for (std::size_t row = 0; row < s.cells.size(); ++row) {
    CHUI_REQUIRE(s.gas_cells.internal_energy_code[row] == u0[row]);
    CHUI_REQUIRE(s.gas_cells.velocity_x_peculiar[row] == v0[row]);
  }
}

// R02/R03: cold, high-Mach, magnetically dominated gas absorbing radiation.
// Face flux bit-identical (dE_B = 0), thermal energy positive and the
// closed-cell invariant E_gas + (c/c_hat) E_rad conserved (RSLA profile).
void testMagnetizedColdHighMachExchange() {
  for (const double c_hat : {1.0, 0.25}) {
    auto s = makeMagnetizedRadiationGas(1.0e-6, 30.0);  // K/U ~ 4.5e8: E-K cancellation regime
    const auto rs = greySettings(5.0, 0.0, c_hat);
    r::allocateRadiationState(s, rs.spectrum, c_hat, 1.0, 0U);
    for (double& e : s.radiation.energy_density_comoving) e = 1.0e-3;
    const auto faces_x = s.magnetic_faces.face_flux_x_comoving;
    const auto faces_y = s.magnetic_faces.face_flux_y_comoving;
    const double invariant0 = gasHydroEnergy(s) + (1.0 / c_hat) * radiationEnergy(s);
    const r::RadiationRuntime runtime(rs);
    const auto rep = runtime.advanceInterval(s, isolatedInterval(0.01));
    CHUI_REQUIRE(rep.rsla_invariant_residual <= r::RadiationIntervalReport::k_rsla_invariant_gate);
    CHUI_REQUIRE(s.magnetic_faces.face_flux_x_comoving == faces_x);
    CHUI_REQUIRE(s.magnetic_faces.face_flux_y_comoving == faces_y);
    for (std::size_t row = 0; row < s.cells.size(); ++row) {
      CHUI_REQUIRE(s.gas_cells.internal_energy_code[row] > 0.0);
      CHUI_REQUIRE(std::isfinite(s.gas_cells.internal_energy_code[row]));
    }
    const double invariant1 = gasHydroEnergy(s) + (1.0 / c_hat) * radiationEnergy(s);
    CHUI_REQUIRE(std::abs(invariant1 - invariant0) <= 1.0e-9 * std::abs(invariant0));
  }
}

// R03: radiation pressure accelerates magnetized gas through the momentum
// exchange (scattering only, full c): sum m v + sum F V / (c c_hat) is
// conserved and the gas gains momentum along +x.
void testRadiationPressureOnMagnetizedGas() {
  auto s = makeMagnetizedRadiationGas(1.0, 0.0);
  const auto rs = greySettings(0.0, 10.0, 1.0);
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  for (std::size_t i = 0; i < s.radiation.energy_density_comoving.size(); ++i) {
    s.radiation.energy_density_comoving[i] = 1.0e-2;
    s.radiation.flux_x_comoving[i] = 0.5e-2;  // |F| = 0.5 c E (uniform beam-like field)
  }
  const double vol = std::pow(k_extent / k_n, 3);
  auto momentum = [&]() {
    double px = 0.0;
    for (std::size_t row = 0; row < s.cells.size(); ++row) px += s.cells.mass_code[row] * s.gas_cells.velocity_x_peculiar[row];
    for (const double f : s.radiation.flux_x_comoving) px += f * vol;  // F/(c c_hat), c = c_hat = 1
    return px;
  };
  const double p0 = momentum();
  const r::RadiationRuntime runtime(rs);
  (void)runtime.advanceInterval(s, isolatedInterval(0.02));
  CHUI_REQUIRE(s.gas_cells.velocity_x_peculiar[0] > 0.0);
  CHUI_REQUIRE(std::abs(momentum() - p0) <= 1.0e-9 * std::abs(p0));
}

}  // namespace

int main() {
  testRestartSchemaCapabilities();
  testAdmissionMatrix();
  testZeroRadiationLimitIsIdentity();
  testMagnetizedColdHighMachExchange();
  testRadiationPressureOnMagnetizedGas();
  return 0;
}

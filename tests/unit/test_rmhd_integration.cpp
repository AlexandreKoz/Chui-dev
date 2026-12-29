// CHUI combined radiation-MHD (RMHD) integration sources, pass 02 (R02, R03,
// R08, R09, R10; labels rmhd, rt_bh_agn). AUTHORED, NOT RUN: nothing here has
// been compiled or executed. See
// docs/architecture/chui_rmhd_integration_specification_v01.md section 12 and
// the pass 03 addendum chui_rmhd_integration_specification_v02_addendum.md.
//
// Pass 03 (E05) fixture repair: the reference speed of light is c = 100 code
// units and every gas speed is <= 1 (v/c <= 0.01, inside the O(v/c)
// mixed-frame formulation); high Mach is obtained by LOWERING the thermal
// energy (u = 1e-8, Mach ~ 1e4), never by v > c. Energy checks are scaled to
// the exchanged energy, not to the kinetic baseline. All three magnetic face
// arrays carry non-zero divergence-free flux and are checked bit-identical.
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <span>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/radiation/radiation_matter_coupling.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"

namespace c = cosmosim::core;
namespace p = cosmosim::physics;
namespace r = cosmosim::radiation;

namespace {

constexpr std::uint32_t k_n = 4U;
constexpr double k_extent = 1.0;
constexpr double k_c = 100.0;  // reference speed of light (code); all |v| <= 1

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
    s.cells.center_x_comoving[row] = dx * (static_cast<double>(row % k_n) + 0.5);
    s.cells.center_y_comoving[row] = dx * (static_cast<double>((row / k_n) % k_n) + 0.5);
    s.cells.center_z_comoving[row] = dx * (static_cast<double>(row / (k_n * k_n)) + 0.5);
    s.cells.patch_index[row] = 0U;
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
  // Three distinct face arrays: x faces (nx+1) ny nz, y faces nx (ny+1) nz,
  // z faces nx ny (nz+1). Constant normal flux per direction is divergence
  // free on the periodic leaf.
  const std::size_t fx = static_cast<std::size_t>(k_n + 1U) * k_n * k_n;
  const std::size_t fy = static_cast<std::size_t>(k_n) * (k_n + 1U) * k_n;
  const std::size_t fz = static_cast<std::size_t>(k_n) * k_n * (k_n + 1U);
  rec.flux_x_offset = 0U;  // single patch: offset 0 into each per-direction array
  rec.flux_y_offset = 0U;
  rec.flux_z_offset = 0U;
  s.magnetic_faces.patches.push_back(rec);
  s.magnetic_faces.face_flux_x_comoving.assign(fx, 0.3 * dx * dx);  // B_x = 0.3 (strong field, low beta)
  s.magnetic_faces.face_flux_y_comoving.assign(fy, 0.1 * dx * dx);  // B_y = 0.1
  s.magnetic_faces.face_flux_z_comoving.assign(fz, 0.2 * dx * dx);  // B_z = 0.2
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
  rs.coupling.c_code = k_c;
  rs.coupling.c_hat_code = c_hat_fraction * k_c;
  rs.coupling.kappa_absorption_code = kappa_absorption;
  rs.coupling.kappa_scattering_code = kappa_scattering;
  rs.coupling.radiation_constant_code = 1.0e-2;
  rs.transport.c_hat_code = c_hat_fraction * k_c;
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
  // Order C5: the joint ionization solve is not admitted with MHD (order C7).
  const std::string ionizing =
      "mode.mode = isolated_galaxy\n"
      "physics.enable_cooling = true\n"
      "physics.thermochemistry_backend = fixed_hybrid\n"
      "physics.metal_species_mode = core_elements\n"
      "physics.uv_background_model = none\n"
      "physics.thermochemistry_allow_unqualified_rates = true\n"
      "physics.rt_enabled = true\n"
      "physics.rt_opacity_model = photoionization\n"
      "physics.rt_spectrum_upper_edge_ev = 100\n"
      "physics.rt_source_shape = blackbody_reference\n"
      "physics.rt_allow_reference_models = true\n"
      "physics.rt_boundary = periodic\n";
  CHUI_REQUIRE(!rejects(ionizing, "joint ionization solve"));
  CHUI_REQUIRE(rejects(ionizing + "mhd.enabled = true\nphysics.rt_rmhd_coupling = ideal_reference\n",
                       "joint ionization solve"));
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

double gasThermalEnergy(const c::SimulationState& s) {
  double e = 0.0;
  for (std::size_t row = 0; row < s.cells.size(); ++row) e += s.cells.mass_code[row] * s.gas_cells.internal_energy_code[row];
  return e;
}

// Well-conditioned kinetic change: 1/2 m (v1 - v0).(v1 + v0) per cell.
double kineticChange(const c::SimulationState& s, std::span<const double> vx0, std::span<const double> vy0,
                     std::span<const double> vz0) {
  double d = 0.0;
  for (std::size_t row = 0; row < s.cells.size(); ++row) {
    const double dvx = s.gas_cells.velocity_x_peculiar[row] - vx0[row];
    const double dvy = s.gas_cells.velocity_y_peculiar[row] - vy0[row];
    const double dvz = s.gas_cells.velocity_z_peculiar[row] - vz0[row];
    d += 0.5 * s.cells.mass_code[row] *
        (dvx * (s.gas_cells.velocity_x_peculiar[row] + vx0[row]) + dvy * (s.gas_cells.velocity_y_peculiar[row] + vy0[row]) +
         dvz * (s.gas_cells.velocity_z_peculiar[row] + vz0[row]));
  }
  return d;
}

// R02/R03/E05: cold, high-Mach (u = 1e-8, |v| = 1, v/c = 0.01), magnetically
// dominated gas absorbing radiation. All three face arrays bit-identical
// (dE_B = 0), thermal energy positive, and the closed-cell invariant
// E_gas + (c/c_hat) E_rad conserved to 1e-9 of the EXCHANGED energy (not of
// the kinetic baseline, which is ~5e7 times the thermal energy).
void testMagnetizedColdHighMachExchange() {
  for (const double c_hat_fraction : {1.0, 0.25}) {
    auto s = makeMagnetizedRadiationGas(1.0e-8, 1.0);
    const auto rs = greySettings(5.0, 0.0, c_hat_fraction);
    r::allocateRadiationState(s, rs.spectrum, c_hat_fraction, 1.0, 0U);
    for (double& e : s.radiation.energy_density_comoving) e = 1.0e-3;
    const auto faces_x = s.magnetic_faces.face_flux_x_comoving;
    const auto faces_y = s.magnetic_faces.face_flux_y_comoving;
    const auto faces_z = s.magnetic_faces.face_flux_z_comoving;
    const auto vx0 = s.gas_cells.velocity_x_peculiar;
    const auto vy0 = s.gas_cells.velocity_y_peculiar;
    const auto vz0 = s.gas_cells.velocity_z_peculiar;
    const double thermal0 = gasThermalEnergy(s);
    const double rad0 = radiationEnergy(s);
    const r::RadiationRuntime runtime(rs);
    const auto rep = runtime.advanceInterval(s, isolatedInterval(1.0e-4));
    CHUI_REQUIRE(rep.rsla_invariant_residual <= r::RadiationIntervalReport::k_rsla_invariant_gate);
    CHUI_REQUIRE(s.magnetic_faces.face_flux_x_comoving == faces_x);
    CHUI_REQUIRE(s.magnetic_faces.face_flux_y_comoving == faces_y);
    CHUI_REQUIRE(s.magnetic_faces.face_flux_z_comoving == faces_z);
    for (std::size_t row = 0; row < s.cells.size(); ++row) {
      CHUI_REQUIRE(s.gas_cells.internal_energy_code[row] > 0.0);
      CHUI_REQUIRE(std::isfinite(s.gas_cells.internal_energy_code[row]));
    }
    const double d_thermal = gasThermalEnergy(s) - thermal0;
    const double d_kinetic = kineticChange(s, vx0, vy0, vz0);
    const double d_rad = (1.0 / c_hat_fraction) * (radiationEnergy(s) - rad0);
    const double exchanged = std::abs(d_rad);
    CHUI_REQUIRE(exchanged > 0.0);
    CHUI_REQUIRE(d_thermal > 0.0);  // absorption heats the cold gas
    CHUI_REQUIRE(std::abs(d_thermal + d_kinetic + d_rad) <= 1.0e-9 * exchanged);
  }
}

// E04/E05: direct-increment identities of the inner grey solve at high Mach.
// rho du == dE - (p0.dp/rho + |dp|^2/(2 rho)) exactly as returned, and the
// local radiation change satisfies dE_rad = -(c_hat/c) dE_gas (closed cell).
void testGreyIncrementIdentitiesHighMach() {
  r::RadiationCouplingConstants k;
  k.c_code = k_c;
  k.c_hat_code = 0.5 * k_c;
  k.kappa_absorption_code = 3.0;
  k.kappa_scattering_code = 1.0;
  k.radiation_constant_code = 1.0e-2;
  r::RadiationMatterCell cell;
  cell.density = 2.0;
  cell.specific_internal_energy = 1.0e-9;
  cell.temperature_per_specific_energy = 1.0;
  cell.velocity = {0.8, -0.3, 0.2};
  const auto v0 = cell.velocity;
  const double u0 = cell.specific_internal_energy;
  double e = 2.0e-4;
  std::array<double, 3> g{1.0e-6, 0.0, 0.0};
  const double e0 = e;
  const auto res = r::solveGreyThermalImplicit(cell, e, g, 1.0e-3, k);
  CHUI_REQUIRE(res.converged);
  const double rho = 2.0;
  const std::array<double, 3> p0{rho * v0[0], rho * v0[1], rho * v0[2]};
  const auto& dp = res.gas_momentum_change;
  const double dk = (p0[0] * dp[0] + p0[1] * dp[1] + p0[2] * dp[2]) / rho +
      (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]) / (2.0 * rho);
  const double scale = std::max(std::abs(res.gas_energy_change), 1.0e-300);
  CHUI_REQUIRE(std::abs(res.gas_internal_energy_change - (res.gas_energy_change - dk)) <= 1.0e-12 * scale);
  CHUI_REQUIRE(cell.specific_internal_energy == u0 + res.gas_internal_energy_change / rho);
  CHUI_REQUIRE(cell.specific_internal_energy > 0.0);
  CHUI_REQUIRE(res.radiation_energy_change == e - e0);
  CHUI_REQUIRE(std::abs(res.radiation_energy_change + (k.c_hat_code / k.c_code) * res.gas_energy_change) <=
               1.0e-9 * scale);
}

// E04: radiative drag in equilibrium radiation (E = aT^4, F = 0, kF = kP).
// To first order in alpha the gas momentum change is
//   dp = -(4/3) alpha kP aT^4 v / c          (O(v/c) mixed frame)
// The pass-02 transcription (-kF vE/c instead of -(kF-kP) vE/c) gave -7/3.
void testEquilibriumRadiativeDragCoefficient() {
  r::RadiationCouplingConstants k;
  k.c_code = k_c;
  k.c_hat_code = k_c;
  k.kappa_absorption_code = 1.0;
  k.kappa_scattering_code = 0.0;
  k.radiation_constant_code = 1.0e-2;
  r::RadiationMatterCell cell;
  cell.density = 1.0;
  cell.specific_internal_energy = 1.0;  // T = 1 (tpu = 1): aT^4 = 1e-2
  cell.temperature_per_specific_energy = 1.0;
  cell.velocity = {0.1, 0.0, 0.0};
  double e = 1.0e-2;
  std::array<double, 3> g{0.0, 0.0, 0.0};
  const double alpha = 1.0e-7;
  const auto res = r::solveGreyThermalImplicit(cell, e, g, alpha, k);
  CHUI_REQUIRE(res.converged);
  const double expected = -(4.0 / 3.0) * alpha * 1.0 * 1.0e-2 * 0.1 / k_c;
  CHUI_REQUIRE(std::abs(res.gas_momentum_change[0] - expected) <= 1.0e-3 * std::abs(expected));
  CHUI_REQUIRE(std::abs(res.gas_momentum_change[1]) <= 1.0e-12 * std::abs(expected));
}

// R03: radiation pressure accelerates magnetized gas through the momentum
// exchange (scattering only, full c): sum m v + sum G V / c_hat^2 is
// conserved and the gas gains momentum along +x.
void testRadiationPressureOnMagnetizedGas() {
  auto s = makeMagnetizedRadiationGas(1.0, 0.0);
  const auto rs = greySettings(0.0, 10.0, 1.0);
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  for (std::size_t i = 0; i < s.radiation.energy_density_comoving.size(); ++i) {
    s.radiation.energy_density_comoving[i] = 1.0e-2;
    s.radiation.flux_x_comoving[i] = 0.5 * k_c * 1.0e-2;  // |F| = 0.5 c E (stored reduced flux, c_hat = c)
  }
  const double vol = std::pow(k_extent / k_n, 3);
  const double ch = rs.coupling.c_hat_code;
  auto momentum = [&]() {
    double px = 0.0;
    for (std::size_t row = 0; row < s.cells.size(); ++row) px += s.cells.mass_code[row] * s.gas_cells.velocity_x_peculiar[row];
    for (const double f : s.radiation.flux_x_comoving) px += f * vol / (ch * ch);
    return px;
  };
  const double p0 = momentum();
  const r::RadiationRuntime runtime(rs);
  const auto rep = runtime.advanceInterval(s, isolatedInterval(2.0e-4));
  CHUI_REQUIRE(s.gas_cells.velocity_x_peculiar[0] > 0.0);
  CHUI_REQUIRE(s.gas_cells.velocity_x_peculiar[0] < 1.0e-2 * k_c);  // stays in the O(v/c) domain
  CHUI_REQUIRE(std::abs(momentum() - p0) <= 1.0e-9 * std::abs(p0));
  CHUI_REQUIRE(rep.global_ledger_gated);
}

// R09/E05: POSITIVE admission of the tracked combined reference profile
// (configs/rmhd/grey_rmhd_reference.param.txt) through the production
// typed config path.
void testPositiveCombinedProfileAdmission() {
#ifdef COSMOSIM_SOURCE_DIR
  std::ifstream in(std::string(COSMOSIM_SOURCE_DIR) + "/configs/rmhd/grey_rmhd_reference.param.txt");
  CHUI_REQUIRE(in.good());
  std::stringstream text;
  text << in.rdbuf();
  const c::FrozenConfig frozen = c::loadFrozenConfigFromString(text.str(), "grey_rmhd_reference");
  CHUI_REQUIRE(frozen.config.physics.rt.enabled);
  CHUI_REQUIRE(frozen.config.physics.rt.rmhd_coupling == c::RtRmhdCouplingConfig::kIdealReference);
  CHUI_REQUIRE(frozen.normalized_text.find("ideal_reference") != std::string::npos);
#endif
}

}  // namespace

int main() {
  testRestartSchemaCapabilities();
  testAdmissionMatrix();
  testZeroRadiationLimitIsIdentity();
  testMagnetizedColdHighMachExchange();
  testGreyIncrementIdentitiesHighMach();
  testEquilibriumRadiativeDragCoefficient();
  testRadiationPressureOnMagnetizedGas();
  testPositiveCombinedProfileAdmission();
  return 0;
}

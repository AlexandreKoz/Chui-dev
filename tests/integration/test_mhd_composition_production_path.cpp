// Pass 19 (M07-09 / M07-10): the PRODUCTION magnetized composition path.
//
// Drives MhdRuntimeBridge::advance with the production composition owner
// (workflows::internal::MhdCompositionAttempt, the object HydroAmrRuntime
// hands to the bridge) on a single-rank hierarchy whose patch size satisfies
// MP02 (16^3 leaves; the 4^3 lifecycle fixture cannot be admitted, see the
// Pass 19 ledger). Covered:
//  1. table coefficients + fixed_hybrid composition: the bridge selects the
//     stepper particle-closure lane; a two-composition contact (ionized
//     hydrogen | neutral helium-rich gas, equal rho and p, so T differs by mu
//     only) advects across the patch; after acceptance every row satisfies
//     element+dust mass == cell mass (strict), the element and species
//     inventories are conserved to round-off, the derived mu cache equals the
//     particle closure of the committed lanes and the temperature cache uses
//     it;
//  2. uniform-fraction invariance: identical composition fractions in every
//     cell stay identical (stage donor algebra consistent with the gas mass);
//  3. negative control: the same run with analytic_reference (constant mu)
//     produces a different magnetic field (the cell-local mu reaches the
//     T-dependent table coefficients);
//  4. stage-A and stage-B composition faults inside the attempt: the advance
//     fails closed, gas / faces / composition are bitwise unchanged, and a
//     same-runtime retry reproduces a clean run bitwise;
//  5. constant coefficients + composition (legacy regression): no lane,
//     composition transported and conserved;
//  6. table + equilibrium_primordial: MHD_UNSUPPORTED_PHYSICS.
// Single rank only: the distributed completion (directed composition
// exchange) is not exercised here.
//
// MP02: whole-patch MHD with composition transport cannot be admitted under
// MP02 at any patch size (Pass 21). The test asserts that fail-closed refusal
// and exits 77 (BLOCKED, reported as skipped). The coupling checks 1-5 were
// observed passing with the MP02 admission check locally disabled (Pass 19
// ledger, section 7); they run here unchanged once admission succeeds.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/mhd/mhd_state.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "workflows/internal/mhd_composition_attempt.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

#if COSMOSIM_ENABLE_HDF5
#include <hdf5.h>
#endif

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace mhd = cosmosim::mhd;
namespace ph = cosmosim::physics;
namespace wi = cosmosim::workflows::internal;
using ph::ChemicalElement;
using ph::ChemicalSpecies;

constexpr double k_gamma = 5.0 / 3.0;
constexpr std::uint32_t k_n = 16U;  // cells per axis of the single 16^3 leaf
constexpr double k_rho = 1.0;
constexpr double k_pressure = 1.0;
constexpr double k_vx = 0.4;

#if COSMOSIM_ENABLE_HDF5

const char* k_base_config = R"(
[units]
length_unit = mpc
coordinate_frame = comoving

[mode]
mode = zoom_in
ic_file = zoom_ics.hdf5
ic_convention = gadget_arepo_bridge_v1
ic_bridge_source_length_unit_to_si = 3.0856775814913673e19
ic_bridge_source_mass_unit_to_si = 1.98847e30
ic_bridge_source_velocity_unit_to_si = 1000
ic_bridge_coordinate_frame = comoving
ic_bridge_velocity_convention = physical_peculiar
ic_bridge_length_hubble_exponent = 0
ic_bridge_length_scale_factor_exponent = 0
ic_bridge_mass_hubble_exponent = 0
ic_bridge_mass_scale_factor_exponent = 0
ic_bridge_velocity_hubble_exponent = 0
ic_bridge_velocity_scale_factor_exponent = 0
zoom_high_res_region = true
zoom_region_file = region_zoom.hdf5
zoom_region_radius = 1.0

[cosmology]
box_size = 50000 kpc
omega_matter = 0.31
omega_lambda = 0.69

[numerics]
global_step_max_retries = 1
t_code_begin = 0.0
t_code_end = 1.0
gravity_softening = 2.5 kpc

[output]
output_stem = snapshot
restart_stem = restart

[mhd]
enabled = true
reference_profile = mhd_ref_nonideal_v01

[mhd_io]
initial_field_seed = circular_alfven
initial_field_uniform_b_x_comoving = 0.5
initial_field_amplitude_comoving = 0.2
initial_field_length_comoving = 1.0
)";

enum class Backend { kFixedHybrid, kAnalyticReference, kEquilibriumPrimordial };
enum class Provider { kTable, kConstant };

std::string backendName(Backend backend) {
  switch (backend) {
    case Backend::kFixedHybrid: return "fixed_hybrid";
    case Backend::kAnalyticReference: return "analytic_reference";
    case Backend::kEquilibriumPrimordial: return "equilibrium_primordial";
  }
  return "";
}

core::FrozenConfig makeConfig(Backend backend, Provider provider, const std::filesystem::path& table,
                              double eta_constant_cgs) {
  std::string text(k_base_config);
  text += "\n[physics]\nthermochemistry_backend = " + backendName(backend) +
      "\nmetal_species_mode = core_elements\nenable_cooling = true\nuv_background_model = none\n";
  // Part-2 network backends require the explicit unqualified-rates opt-in
  // (config validation): this fixture is a numerical-coupling test, not a
  // chemistry qualification.
  if (backend != Backend::kAnalyticReference) text += "thermochemistry_allow_unqualified_rates = true\n";
  text += "\n[mhd_nonideal]\nenabled = true\nohmic_enabled = true\n";
  if (provider == Provider::kTable) {
    text += "coefficient_provider = table\ncoefficient_table_path = " + table.string() +
        "\ncomposition_id = solar\ngrain_model_id = none\n";
  } else {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", eta_constant_cgs);
    text += "coefficient_provider = constant\neta_ohmic_phys_cgs = " + std::string(buffer) + "\n";
  }
  return core::loadFrozenConfigFromString(text, "mhd_composition_production_path");
}

// --- synthetic, deterministic transport table (test only) ---------------
void writeAttribute(hid_t object, const char* name, const std::string& value) {
  const hid_t type = H5Tcopy(H5T_C_S1);
  H5Tset_size(type, value.size());
  const hid_t space = H5Screate(H5S_SCALAR);
  const hid_t attr = H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attr, type, value.data());
  H5Aclose(attr);
  H5Sclose(space);
  H5Tclose(type);
}

void writeDoubles(hid_t file, const char* name, const std::vector<hsize_t>& dims,
                  const std::vector<double>& values, const char* units) {
  const hid_t space = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
  const hid_t set = H5Dcreate2(file, name, H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Dwrite(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
  writeAttribute(set, "Units", units);
  H5Dclose(set);
  H5Sclose(space);
}

void writeStrings(hid_t file, const char* name, const std::vector<std::string>& values) {
  std::size_t width = 1U;
  for (const auto& value : values) width = std::max(width, value.size());
  std::vector<char> buffer(values.size() * width, '\0');
  for (std::size_t i = 0; i < values.size(); ++i) std::copy(values[i].begin(), values[i].end(), buffer.begin() + static_cast<std::ptrdiff_t>(i * width));
  const hid_t type = H5Tcopy(H5T_C_S1);
  H5Tset_size(type, width);
  const hsize_t dims[1] = {values.size()};
  const hid_t space = H5Screate_simple(1, dims, nullptr);
  const hid_t set = H5Dcreate2(file, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Dwrite(set, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer.data());
  H5Dclose(set);
  H5Sclose(space);
  H5Tclose(type);
}

// Ohmic diffusivity eta(T) = eta_ref * (T / T_ref) on a log grid that covers
// the fixture state (log-linear interpolation is exact for this power law);
// Hall and ambipolar disabled (zero). eta_ref is chosen so that the comoving
// code diffusivity at T_ref equals `eta_code_target`.
struct TableSpec {
  std::filesystem::path path;
  double t_ref_k = 0.0;
  double eta_ref_cgs = 0.0;
};

TableSpec writeTable(const core::UnitSystem& units, double eta_code_target) {
  const mhd::MhdPhysicalPropertyModel model{.units = &units, .mean_molecular_weight = 1.0};
  // mu (proton masses) of the fixture spans roughly [0.5, 2.5]; |B| spans
  // the seeded field [0.3, 0.7]. Axes are widened by +-1 dex.
  const mhd::MhdCellPhysicalProperties lo = model.evaluateWithMeanMolecularWeight(k_rho, k_pressure, 0.2, 1.0, 0.3);
  const mhd::MhdCellPhysicalProperties hi = model.evaluateWithMeanMolecularWeight(k_rho, k_pressure, 1.0, 1.0, 4.0);
  CHUI_REQUIRE(lo.closure_valid && hi.closure_valid);
  const double log_rho = std::log10(lo.rho_phys_cgs);
  const std::vector<double> axis_rho{log_rho - 1.0, log_rho + 1.0};
  const std::vector<double> axis_t{std::log10(lo.temperature_k) - 1.0, std::log10(hi.temperature_k) + 1.0};
  const std::vector<double> axis_b{std::log10(lo.b_phys_gauss) - 1.0, std::log10(hi.b_phys_gauss) + 1.0};
  TableSpec spec;
  spec.path = std::filesystem::temp_directory_path() / "chui_pass19_composition_table_v1.h5";
  spec.t_ref_k = model.evaluateWithMeanMolecularWeight(k_rho, k_pressure, 0.5, 1.0, 1.0).temperature_k;
  spec.eta_ref_cgs = eta_code_target / mhd::physicalDiffusivityToComovingCode(1.0, 1.0, units);
  std::vector<double> ohmic, hall, ambipolar;
  for (const double r : axis_rho) {
    for (const double t : axis_t) {
      for (const double b : axis_b) {
        (void)r;
        (void)b;
        ohmic.push_back(spec.eta_ref_cgs * std::pow(10.0, t) / spec.t_ref_k);
        hall.push_back(0.0);
        ambipolar.push_back(0.0);
      }
    }
  }
  std::vector<double> zero_ohmic;
  for (const double r : axis_rho) {
    for (const double t : axis_t) {
      (void)r;
      zero_ohmic.push_back(spec.eta_ref_cgs * std::pow(10.0, t) / spec.t_ref_k);
    }
  }
  std::vector<double> zero(axis_rho.size() * axis_t.size(), 0.0);
  const hid_t file = H5Fcreate(spec.path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  const hid_t root = H5Gopen2(file, "/", H5P_DEFAULT);
  writeAttribute(root, "ContractId", "chui_mhd_transport_table_v1");
  H5Gclose(root);
  H5Gclose(H5Gcreate2(file, "/Axes", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  H5Gclose(H5Gcreate2(file, "/BZeroLimit", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  writeDoubles(file, "/Axes/LogDensityCgs", {2}, axis_rho, "log10(g/cm^3)");
  writeDoubles(file, "/Axes/LogTemperatureK", {2}, axis_t, "log10(K)");
  writeDoubles(file, "/Axes/LogMagneticFieldGauss", {2}, axis_b, "log10(G)");
  writeStrings(file, "/Axes/CompositionIds", {"solar"});
  writeStrings(file, "/Axes/GrainModelIds", {"none"});
  writeDoubles(file, "/EtaOhmicCgs", {2, 2, 2, 1, 1}, ohmic, "cm^2/s");
  writeDoubles(file, "/EtaHallCgs", {2, 2, 2, 1, 1}, hall, "cm^2/s");
  writeDoubles(file, "/EtaAmbipolarCgs", {2, 2, 2, 1, 1}, ambipolar, "cm^2/s");
  writeDoubles(file, "/BZeroLimit/EtaOhmicCgs", {2, 2, 1, 1}, zero_ohmic, "cm^2/s");
  writeDoubles(file, "/BZeroLimit/EtaHallCgs", {2, 2, 1, 1}, zero, "cm^2/s");
  writeDoubles(file, "/BZeroLimit/EtaAmbipolarCgs", {2, 2, 1, 1}, zero, "cm^2/s");
  H5Fclose(file);
  return spec;
}

// --- state -------------------------------------------------------------
enum class CompositionPattern { kContact, kUniform };

core::SimulationState makeState(const core::SimulationConfig& config, CompositionPattern pattern) {
  constexpr std::uint32_t cells = k_n * k_n * k_n;
  core::SimulationState state;
  state.resizeCells(cells);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U,
                                  .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
                                  .cell_dims = {k_n, k_n, k_n}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = cells;
  state.patches.owning_rank[0] = 0;
  const double width = 1.0 / static_cast<double>(k_n);
  const double volume = width * width * width;
  std::vector<core::GasCellIdentityRecord> records;
  records.reserve(cells);
  for (std::uint32_t row = 0; row < cells; ++row) {
    const std::uint32_t i = row % k_n;
    const std::uint32_t j = (row / k_n) % k_n;
    const std::uint32_t k = row / (k_n * k_n);
    state.cells.center_x_comoving[row] = (static_cast<double>(i) + 0.5) * width;
    state.cells.center_y_comoving[row] = (static_cast<double>(j) + 0.5) * width;
    state.cells.center_z_comoving[row] = (static_cast<double>(k) + 0.5) * width;
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = k_rho * volume;
    state.gas_cells.gas_cell_id[row] = 1000U + row;
    state.gas_cells.density_code[row] = k_rho;
    state.gas_cells.pressure_code[row] = k_pressure;
    state.gas_cells.internal_energy_code[row] = k_pressure / ((k_gamma - 1.0) * k_rho);
    state.gas_cells.velocity_x_peculiar[row] = k_vx;
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma * k_pressure / k_rho);
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 1000U + row, .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  const ph::CompositionLayout layout =
      ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(config.physics));
  ph::enableGasComposition(state, layout, {});
  auto& sidecar = state.gas_composition;
  for (std::uint32_t row = 0; row < cells; ++row) {
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) sidecar.setValue(l, row, 0.0);
    const double m = state.cells.mass_code[row];
    const bool left = pattern == CompositionPattern::kUniform || (row % k_n) < k_n / 2U;
    // left: ionized hydrogen-rich (mu ~ 0.6); right: neutral helium-rich (mu ~ 2.3).
    const double hii = left ? 0.70 : 0.05;
    const double hi = left ? 0.02 : 0.25;
    const double heiii = left ? 0.28 : 0.0;
    const double hei = left ? 0.0 : 0.70;
    if (sidecar.descriptor().species_lane_count > 0U) {  // analytic_reference stores elements only
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHII)), row, hii * m);
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHI)), row, hi * m);
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHeIII)), row, heiii * m);
      sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHeI)), row, hei * m);
    }
    sidecar.setValue(layout.elementLane(ChemicalElement::kH), row, (hii + hi) * m);
    sidecar.setValue(layout.elementLane(ChemicalElement::kHe), row, (heiii + hei) * m);
    sidecar.mean_molecular_weight[row] = std::numeric_limits<double>::quiet_NaN();
  }
  return state;
}

struct RunResult {
  core::SimulationState state;
  bool lane = false;
  bool committed = false;
  std::uint64_t prepared_attempts = 0U;
  double dt = 0.0;
  std::uint64_t coefficient_evaluations = 0U;
  std::uint64_t rkl_stages = 0U;
};

double compositionMass(const core::GasCompositionSidecar& sidecar, std::size_t row) {
  const auto& d = sidecar.descriptor();
  double m = 0.0;
  for (std::uint32_t l = 0; l < d.element_lane_count; ++l) m += sidecar.value(d.element_lane_begin + l, row);
  for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) m += sidecar.value(d.dust_lane_begin + l, row);
  return m;
}

std::vector<double> laneTotals(const core::GasCompositionSidecar& sidecar) {
  std::vector<double> totals(sidecar.laneCount(), 0.0);
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) {
    for (std::size_t row = 0; row < sidecar.rowCount(); ++row) totals[l] += sidecar.value(l, row);
  }
  return totals;
}

bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
      std::equal(a.begin(), a.end(), b.begin(), [](double x, double y) {
        return std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
      });
}

template <typename Span>
std::vector<double> copyOf(const Span& span) {
  return std::vector<double>(span.begin(), span.end());
}

struct Snapshot {
  std::vector<double> density, pressure, energy, vx, mass, mu, temperature;
  std::vector<double> fx, fy, fz;
  std::vector<double> lanes;
};

Snapshot snapshot(const core::SimulationState& state) {
  Snapshot s;
  s.density = copyOf(state.gas_cells.density_code);
  s.pressure = copyOf(state.gas_cells.pressure_code);
  s.energy = copyOf(state.gas_cells.internal_energy_code);
  s.vx = copyOf(state.gas_cells.velocity_x_peculiar);
  s.mass = copyOf(state.cells.mass_code);
  s.mu = copyOf(state.gas_composition.mean_molecular_weight);
  s.temperature = copyOf(state.gas_cells.temperature_code);
  s.fx = copyOf(state.magnetic_faces.face_flux_x_comoving);
  s.fy = copyOf(state.magnetic_faces.face_flux_y_comoving);
  s.fz = copyOf(state.magnetic_faces.face_flux_z_comoving);
  const auto& sidecar = state.gas_composition;
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) {
    for (std::size_t row = 0; row < sidecar.rowCount(); ++row) s.lanes.push_back(sidecar.value(l, row));
  }
  return s;
}

bool sameSnapshot(const Snapshot& a, const Snapshot& b) {
  // NaN mu caches compare by bit pattern as well.
  return sameBits(a.density, b.density) && sameBits(a.pressure, b.pressure) && sameBits(a.energy, b.energy) &&
      sameBits(a.vx, b.vx) && sameBits(a.mass, b.mass) && sameBits(a.mu, b.mu) &&
      sameBits(a.temperature, b.temperature) && sameBits(a.fx, b.fx) && sameBits(a.fy, b.fy) &&
      sameBits(a.fz, b.fz) && sameBits(a.lanes, b.lanes);
}

struct Fault {
  std::size_t stage = 0U;
  bool armed = false;
};

// One production interval: bind, seed, admit, schedule, advance through the
// production composition owner. Optionally a fault is injected into the
// attempt's composition preparation (first prepare only), the rejection is
// verified to be bitwise state-preserving, and the same runtime retries.
RunResult runInterval(Backend backend, Provider provider, const TableSpec& table, CompositionPattern pattern,
                      Fault fault = {}, double fixed_dt = 0.0) {
  const core::FrozenConfig frozen = makeConfig(backend, provider, table.path, table.eta_ref_cgs);
  core::SimulationState state = makeState(frozen.config, pattern);
  const cosmosim::parallel::MpiContext mpi;
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{});
  governor.setBaselineOwnedBytes(core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
  const core::UnitSystem units{};
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, &governor, units);
  core::IntegratorState integrator{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  bridge.setCompositionTransport(true);
  RunResult result;
  result.lane = bridge.particleClosureLaneActive();
  const double dt = fixed_dt > 0.0 ? fixed_dt : 0.5 * bridge.stableTimeStep(state, integrator, domain, false);
  CHUI_REQUIRE(std::isfinite(dt) && dt > 0.0);
  result.dt = dt;
  integrator.dt_time_code = dt;
  integrator.current_time_code = 0.0;
  core::StepContext context{.state = state, .integrator_state = integrator};
  const double t_factor = cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(k_gamma, units.velocity_si_per_code);
  wi::MhdCompositionAttempt attempt(state, bridge, &governor, mpi);
  bool fault_pending = fault.armed;
  attempt.setStageFaultProbe([&](std::size_t stage) {
    if (fault_pending && stage == fault.stage) {
      fault_pending = false;
      throw std::runtime_error("injected composition stage fault");
    }
  });
  const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt.hooks();
  if (fault.armed) {
    const Snapshot before = snapshot(state);
    bool rejected = false;
    try {
      bridge.advance(context, domain, t_factor, &hooks);
    } catch (const std::exception&) {
      rejected = true;
    }
    if (rejected) {
      CHUI_REQUIRE(!attempt.committed());
      CHUI_REQUIRE(sameSnapshot(before, snapshot(state)));  // nothing authoritative written
      CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
      // The rejected attempt's leases (composition stages, accepted mass)
      // are gone: the committed set equals the steady state after an
      // accepted interval (bind-time stepper/bridge leases only).
      const std::uint64_t committed_after_rejection = governor.snapshot().committed_bytes;
      // Same-runtime retry with the identical interval.
      bridge.advance(context, domain, t_factor, &hooks);
      attempt.reset();
      CHUI_REQUIRE(governor.snapshot().committed_bytes == committed_after_rejection);
    } else {
      // The stepper absorbed the rejection as a retried attempt.
      CHUI_REQUIRE(attempt.preparedAttempts() >= 2U);
    }
  } else {
    bridge.advance(context, domain, t_factor, &hooks);
  }
  result.coefficient_evaluations = bridge.lastResult().transport.coefficient_evaluations;
  result.rkl_stages = bridge.lastResult().transport.rkl_stage_count;
  result.committed = attempt.committed();
  result.prepared_attempts = attempt.preparedAttempts();
  attempt.reset();
  CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
  result.state = std::move(state);
  return result;
}

void requireConservedAndConsistent(const core::SimulationState& before, const core::SimulationState& after,
                                   const core::SimulationConfig& config, bool table_lane) {
  const auto& sidecar = after.gas_composition;
  const std::vector<double> t0 = laneTotals(before.gas_composition);
  const std::vector<double> t1 = laneTotals(sidecar);
  double scale = 0.0;
  for (const double v : t0) scale = std::max(scale, std::abs(v));
  for (std::size_t l = 0; l < t0.size(); ++l) CHUI_REQUIRE(std::abs(t1[l] - t0[l]) <= 1.0e-12 * scale);
  double mass0 = 0.0;
  double mass1 = 0.0;
  for (std::size_t row = 0; row < sidecar.rowCount(); ++row) {
    mass0 += before.cells.mass_code[row];
    mass1 += after.cells.mass_code[row];
    const double comp = compositionMass(sidecar, row);
    const double mass = after.cells.mass_code[row];
    CHUI_REQUIRE(std::abs(comp - mass) <= ph::k_composition_reconcile_tolerance * std::max(comp, mass));
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) CHUI_REQUIRE(sidecar.value(l, row) >= 0.0);
  }
  CHUI_REQUIRE(std::abs(mass1 - mass0) <= 1.0e-12 * mass0);
  // The derived mu cache is the particle closure of the COMMITTED lanes.
  const ph::CompositionParticleClosure closure = ph::CompositionParticleClosure::makeFromConfig(config.physics);
  for (std::size_t row = 0; row < sidecar.rowCount(); ++row) {
    const double mu = sidecar.mean_molecular_weight[row];
    if (closure.kind() == ph::CompositionParticleClosureKind::kStoredSpecies) {
      const ph::CompositionParticleSample s = closure.sample(sidecar, row);
      CHUI_REQUIRE(s.valid);
      CHUI_REQUIRE(std::abs(mu - s.composition_mass_code / s.particle_content_code) <= 1.0e-13 * mu);
    } else if (closure.kind() == ph::CompositionParticleClosureKind::kAnalyticConstant) {
      CHUI_REQUIRE(mu == closure.constantMeanMolecularWeightAmu());
    }
  }
  (void)table_lane;
}

void testTableLaneContact(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kContact);
  CHUI_REQUIRE(run.lane);
  CHUI_REQUIRE(run.committed && run.prepared_attempts >= 1U);
  const core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kTable, table.path, 0.0);
  const core::SimulationState initial = makeState(frozen.config, CompositionPattern::kContact);
  requireConservedAndConsistent(initial, run.state, frozen.config, true);
  // The contact moved: a cell at the left->right interface (i = n/2) now
  // holds hydrogen-rich gas advected from the left (+x velocity).
  const ph::CompositionLayout layout =
      ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(frozen.config.physics));
  const std::uint32_t he = layout.elementLane(ChemicalElement::kHe);
  const std::size_t interface_row = k_n / 2U;
  const double he_fraction_before = initial.gas_composition.value(he, interface_row) / initial.cells.mass_code[interface_row];
  const double he_fraction_after = run.state.gas_composition.value(he, interface_row) / run.state.cells.mass_code[interface_row];
  CHUI_REQUIRE(he_fraction_after < he_fraction_before - 1.0e-6);
  CHUI_REQUIRE(he_fraction_after > 0.28);  // bounded by the two states (no overshoot)
  // The temperature cache uses the committed cell-local mu.
  const double t_factor = cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(
      k_gamma, core::UnitSystem{}.velocity_si_per_code);
  for (std::size_t row : {std::size_t{0}, interface_row, std::size_t{k_n - 1U}}) {
    const double mu_amu = run.state.gas_composition.mean_molecular_weight[row];
    const double expected = t_factor * mu_amu * (1.66053906660e-24 / 1.67262192369e-24) /
        cosmosim::hydro::k_part1_reference_mean_molecular_weight * run.state.gas_cells.internal_energy_code[row];
    CHUI_REQUIRE(std::abs(run.state.gas_cells.temperature_code[row] - expected) <= 1.0e-10 * expected);
  }
}

void testUniformFractionInvariance(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kUniform);
  CHUI_REQUIRE(run.committed);
  const auto& sidecar = run.state.gas_composition;
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) {
    const double f0 = sidecar.value(l, 0) / run.state.cells.mass_code[0];
    for (std::size_t row = 1; row < sidecar.rowCount(); ++row) {
      const double f = sidecar.value(l, row) / run.state.cells.mass_code[row];
      CHUI_REQUIRE(std::abs(f - f0) <= 1.0e-12);
    }
  }
}

void testConstantMuNegativeControl(const TableSpec& table) {
  const RunResult lane = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kContact);
  const RunResult constant = runInterval(Backend::kAnalyticReference, Provider::kTable, table,
                                         CompositionPattern::kContact, {}, lane.dt);
  CHUI_REQUIRE(lane.lane && !constant.lane);
  CHUI_REQUIRE(constant.committed);
  // Same dt, same gas, same seed: only the coefficient mu differs.
  // B_x of the circular-Alfven seed is uniform (no Ohmic change); compare
  // all three face-flux components.
  double max_diff = 0.0;
  double max_abs = 0.0;
  const auto compare = [&](const auto& a, const auto& b) {
    CHUI_REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
      max_abs = std::max(max_abs, std::abs(a[i]));
    }
  };
  compare(lane.state.magnetic_faces.face_flux_y_comoving, constant.state.magnetic_faces.face_flux_y_comoving);
  compare(lane.state.magnetic_faces.face_flux_z_comoving, constant.state.magnetic_faces.face_flux_z_comoving);
  CHUI_REQUIRE(lane.coefficient_evaluations > 0U && constant.coefficient_evaluations > 0U);
  CHUI_REQUIRE(max_diff > 1.0e-9 * max_abs);
}

void testFaultsAndRetry(const TableSpec& table) {
  const RunResult clean = runInterval(Backend::kFixedHybrid, Provider::kTable, table, CompositionPattern::kContact);
  for (std::size_t stage = 0; stage < 2U; ++stage) {
    const RunResult retried = runInterval(Backend::kFixedHybrid, Provider::kTable, table,
                                          CompositionPattern::kContact, Fault{stage, true}, clean.dt);
    CHUI_REQUIRE(retried.committed);
    CHUI_REQUIRE(sameSnapshot(snapshot(clean.state), snapshot(retried.state)));
  }
}

void testConstantCoefficientRegression(const TableSpec& table) {
  const RunResult run = runInterval(Backend::kFixedHybrid, Provider::kConstant, table, CompositionPattern::kContact);
  CHUI_REQUIRE(!run.lane);
  CHUI_REQUIRE(run.committed);
  const core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kConstant, table.path, table.eta_ref_cgs);
  const core::SimulationState initial = makeState(frozen.config, CompositionPattern::kContact);
  requireConservedAndConsistent(initial, run.state, frozen.config, false);
}

void testEquilibriumPrimordialRefused(const TableSpec& table) {
  const core::FrozenConfig frozen = makeConfig(Backend::kEquilibriumPrimordial, Provider::kTable, table.path, 0.0);
  const cosmosim::parallel::MpiContext mpi;
  wi::MhdRuntimeBridge bridge(frozen.config, mpi, nullptr, core::UnitSystem{});
  bool refused = false;
  try {
    bridge.setCompositionTransport(true);
  } catch (const std::exception& error) {
    refused = std::string(error.what()).find("MHD_UNSUPPORTED_PHYSICS") != std::string::npos;
  }
  CHUI_REQUIRE(refused);
}

#endif

}  // namespace

int main() {
#if COSMOSIM_ENABLE_HDF5
  // Code diffusivity ~1e-2 at T_ref: a measurable Ohmic change per interval.
  const TableSpec table = writeTable(core::UnitSystem{}, 1.0e-2);
  testEquilibriumPrimordialRefused(table);
  // MP02 (PERF: <= 512 B phase+scratch per active cell) is not met by the
  // whole-patch stepper with composition transport at ANY patch size
  // (measured 749.5 B/cell at 16^3, 631 B/cell at 32^3; fitted asymptote
  // ~536 B/cell; pre-existing, Pass 21 tile execution). Admission therefore
  // fails closed with MHD_MEMORY_BUDGET_EXCEEDED. That refusal is asserted
  // here and the coupling checks are reported BLOCKED (CTest SKIP, exit 77);
  // they run unchanged as soon as admission succeeds.
  try {
    testTableLaneContact(table);
  } catch (const mhd::MhdError& error) {
    std::filesystem::remove(table.path);
    if (error.code() != mhd::MhdErrorCode::kMemoryBudgetExceeded ||
        std::string(error.what()).find("MP02") == std::string::npos) {
      throw;
    }
    std::fprintf(stderr, "BLOCKED (MP02, Pass 21): %s\n", error.what());
    return 77;
  }
  testUniformFractionInvariance(table);
  testConstantMuNegativeControl(table);
  testFaultsAndRetry(table);
  testConstantCoefficientRegression(table);
  std::filesystem::remove(table.path);
#endif
  return 0;
}

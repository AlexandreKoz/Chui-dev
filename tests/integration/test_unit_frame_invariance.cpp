// Unit, Hubble and frame conventions through the production path.
//
// One external GADGET/AREPO-style IC (coordinates in comoving kpc/h, masses in
// 1e10 Msun/h, velocities u = v_pec / sqrt(a)) at h = 0.674 and z = 9 is run
// with length_unit = mpc and length_unit = kpc. The three conversions are
// independent and each has a value here that is visibly not 1:
//   Hubble convention   x[Mpc]  = x[Mpc/h] / h
//   frame               x_phys  = a x_com
//   code normalization  x_code  = x_SI / L_SI(length_unit)
// Both runs describe one physical system, so every SI quantity must agree.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <hdf5.h>

#include "cosmosim/core/build_config.hpp"

#include "../support/multirank_snapshot_layout.hpp"
#include "../support/test_require.hpp"
#include "../support/test_temp_workspace.hpp"
#include "cosmosim/analysis/diagnostics.hpp"
#include "cosmosim/cosmosim.hpp"
#include "cosmosim/io/ic_reader.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"

#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#include "../support/mpi_test_workspace.hpp"
#endif

namespace {

namespace core = cosmosim::core;
namespace io = cosmosim::io;
namespace wf = cosmosim::workflows;

constexpr double k_h = 0.674;
double g_a = 0.1;  // z = 9; an isolated run has no expansion and uses 1
constexpr double k_kpc_si = 3.0856775814913673e19;
constexpr double k_msun_si = 1.98847e30;
constexpr double k_pi = 3.14159265358979323846;
constexpr double k_box_kpc_h = 5000.0;  // 5 comoving Mpc/h
constexpr std::uint32_t k_n = 4U;
constexpr std::uint32_t k_count = k_n * k_n * k_n;

double relativeError(double lhs, double rhs, double scale) {
  return std::abs(lhs - rhs) / scale;
}

struct H5 {
  hid_t id;
  herr_t (*close)(hid_t);
  H5(hid_t value, herr_t (*closer)(hid_t)) : id(value), close(closer) { CHUI_REQUIRE(id >= 0); }
  ~H5() { close(id); }
  H5(const H5&) = delete;
  H5& operator=(const H5&) = delete;
};

void attribute(hid_t group, const char* name, hid_t type, const void* data, hsize_t count = 1U) {
  const H5 space(count == 1U ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &count, nullptr), H5Sclose);
  const H5 attr(H5Acreate2(group, name, type, space.id, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  CHUI_REQUIRE(H5Awrite(attr.id, type, data) >= 0);
}

void dataset(hid_t group, const char* name, hid_t type, const void* data, hsize_t rows, hsize_t columns) {
  const hsize_t dims[2]{rows, columns};
  const H5 space(H5Screate_simple(columns == 1U ? 1 : 2, dims, nullptr), H5Sclose);
  const H5 set(H5Dcreate2(group, name, type, space.id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  CHUI_REQUIRE(H5Dwrite(set.id, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0);
}

double readHeader(const std::filesystem::path& path, const char* name) {
  const H5 file(H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  const H5 header(H5Gopen2(file.id, "/Header", H5P_DEFAULT), H5Gclose);
  const H5 attr(H5Aopen(header.id, name, H5P_DEFAULT), H5Aclose);
  double value = 0.0;
  CHUI_REQUIRE(H5Aread(attr.id, H5T_NATIVE_DOUBLE, &value) >= 0);
  return value;
}

// Truth in comoving kpc, Msun and km/s, all h-free.
struct Truth {
  std::array<double, 3> position_kpc{};
  std::array<double, 3> velocity_km_s{};
  double mass_msun = 0.0;
  double density_msun_kpc3 = 0.0;  // comoving
};

double boxKpc() { return k_box_kpc_h / k_h; }

// Mean matter density today [Msun / kpc^3] = comoving mean matter density.
double meanMatterDensity() {
  const double g = core::constants::k_newton_g_si;
  const double hubble0 = k_h * core::constants::k_hubble_100_km_s_mpc_si;
  return 0.315 * 3.0 * hubble0 * hubble0 / (8.0 * k_pi * g) * std::pow(k_kpc_si, 3.0) / k_msun_si;
}

Truth truthForId(std::uint64_t id, bool with_gas) {
  const bool gas = id <= k_count;
  const std::uint64_t cell = (id - 1U) % k_count;
  const std::array<double, 3> index{static_cast<double>(cell % k_n), static_cast<double>((cell / k_n) % k_n),
                                    static_cast<double>(cell / (k_n * k_n))};
  const double spacing = boxKpc() / k_n;
  Truth truth;
  const double phase = 2.0 * k_pi * (index[0] + 0.5) / k_n;
  for (std::size_t axis = 0; axis < 3U; ++axis) truth.position_kpc[axis] = (index[axis] + 0.5) * spacing;
  if (!gas) {
    truth.position_kpc[0] += 0.07 * spacing * std::sin(phase);
    truth.position_kpc[1] += 0.03 * spacing * std::cos(phase + index[2]);
    truth.position_kpc[2] += 0.05 * spacing;
  }
  truth.velocity_km_s = {(gas ? 12.0 : 15.0) * std::cos(phase), gas ? 3.0 : -4.0, 2.0 * std::sin(phase + index[1])};
  const double fraction = !with_gas ? 1.0 : (gas ? 0.155 : 0.845);
  const double cell_volume = spacing * spacing * spacing;
  truth.density_msun_kpc3 = fraction * meanMatterDensity() * (gas ? 1.0 + 0.2 * std::sin(phase) : 1.0);
  truth.mass_msun = truth.density_msun_kpc3 * cell_volume;
  return truth;
}

constexpr double k_internal_energy_km2_s2 = 40.0;

// `physical_frame` writes proper kpc/h lengths and densities instead.
void writeIc(const std::filesystem::path& path, bool with_gas, bool physical_frame) {
  const H5 file(H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose);
  const double length = k_h * (physical_frame ? g_a : 1.0);  // comoving kpc -> stored
  {
    const H5 header(H5Gcreate2(file.id, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
    const std::array<std::uint32_t, 6> counts{with_gas ? k_count : 0U, k_count, 0U, 0U, 0U, 0U};
    const std::array<std::int32_t, 6> local{static_cast<std::int32_t>(counts[0]), static_cast<std::int32_t>(k_count), 0, 0, 0, 0};
    const std::array<std::uint32_t, 6> high{};
    const std::array<double, 6> table{};
    attribute(header.id, "NumPart_ThisFile", H5T_NATIVE_INT32, local.data(), 6U);
    attribute(header.id, "NumPart_Total", H5T_NATIVE_UINT32, counts.data(), 6U);
    attribute(header.id, "NumPart_Total_HighWord", H5T_NATIVE_UINT32, high.data(), 6U);
    attribute(header.id, "MassTable", H5T_NATIVE_DOUBLE, table.data(), 6U);
    const auto real = [&](const char* name, double value) { attribute(header.id, name, H5T_NATIVE_DOUBLE, &value); };
    real("Time", g_a);
    real("Redshift", 1.0 / g_a - 1.0);
    real("BoxSize", boxKpc() * length);
    real("Omega0", 0.315);
    real("OmegaLambda", 0.685);
    real("HubbleParam", k_h);
    const std::int32_t files = 1;
    attribute(header.id, "NumFilesPerSnapshot", H5T_NATIVE_INT32, &files);
  }
  for (int type = with_gas ? 0 : 1; type < 2; ++type) {
    const H5 group(H5Gcreate2(file.id, type == 0 ? "/PartType0" : "/PartType1", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
    std::vector<double> x, v, m, rho, u(k_count, k_internal_energy_km2_s2), z(k_count, 0.0);
    std::vector<std::uint64_t> ids;
    for (std::uint32_t i = 0; i < k_count; ++i) {
      const std::uint64_t id = 1U + i + (type == 0 ? 0U : k_count);
      const Truth t = truthForId(id, with_gas);
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        x.push_back(t.position_kpc[axis] * length);
        v.push_back(t.velocity_km_s[axis] / std::sqrt(g_a));
      }
      m.push_back(t.mass_msun * k_h / 1.0e10);
      rho.push_back(t.density_msun_kpc3 * k_h / 1.0e10 / std::pow(length, 3.0));
      ids.push_back(id);
    }
    dataset(group.id, "Coordinates", H5T_NATIVE_DOUBLE, x.data(), k_count, 3U);
    dataset(group.id, "Velocities", H5T_NATIVE_DOUBLE, v.data(), k_count, 3U);
    dataset(group.id, "Masses", H5T_NATIVE_DOUBLE, m.data(), k_count, 1U);
    dataset(group.id, "ParticleIDs", H5T_NATIVE_UINT64, ids.data(), k_count, 1U);
    if (type == 0) {
      dataset(group.id, "InternalEnergy", H5T_NATIVE_DOUBLE, u.data(), k_count, 1U);
      dataset(group.id, "Density", H5T_NATIVE_DOUBLE, rho.data(), k_count, 1U);
      dataset(group.id, "Metallicity", H5T_NATIVE_DOUBLE, z.data(), k_count, 1U);
    }
  }
}

struct Deck {
  std::string length_unit = "mpc";
  std::string box = "";  // default: the box of the IC
  std::string variant = "dmo";
  std::string ic_frame = "comoving";
  std::string run_name = "run";
  double softening_scale = 1.0;
  int ranks = 1;
};

double kpcPerCode(const std::string& unit) { return unit == "mpc" ? 1.0e3 : 1.0; }

std::string configText(const Deck& deck, const std::filesystem::path& ic) {
  // Keys documented as code units are the same physical values in both decks:
  // density and pressure carry L^-3 at fixed mass and velocity units.
  const double per_volume = std::pow(kpcPerCode(deck.length_unit), 3.0);
  std::ostringstream s;
  s.precision(17);
  s << "schema_version = 1\n\n[units]\nlength_unit = " << deck.length_unit
    << "\nmass_unit = msun\nvelocity_unit = km_s\ncoordinate_frame = "
    << (deck.variant == "isolated" ? "physical" : "comoving") << "\n\n"
    << "[mode]\nmode = " << (deck.variant == "isolated" ? "isolated_galaxy" : deck.variant == "zoom" ? "zoom_in" : "cosmo_cube")
    << "\nic_file = " << ic.string() << "\nic_convention = gadget_arepo_bridge_v1\n"
    << "ic_bridge_source_length_unit_to_si = 3.0856775814913673e19\n"
    << "ic_bridge_source_mass_unit_to_si = 1.98847e40\nic_bridge_source_velocity_unit_to_si = 1000\n"
    << "ic_bridge_coordinate_frame = " << deck.ic_frame << "\n"
    << "ic_bridge_velocity_convention = gadget_arepo_stored_peculiar\n"
    << "ic_bridge_length_hubble_exponent = -1\nic_bridge_length_scale_factor_exponent = 0\n"
    << "ic_bridge_mass_hubble_exponent = -1\nic_bridge_mass_scale_factor_exponent = 0\n"
    << "ic_bridge_velocity_hubble_exponent = 0\nic_bridge_velocity_scale_factor_exponent = 0\n"
    << (deck.variant == "isolated" ? "hydro_boundary = open\ngravity_boundary = isolated_monopole\n"
                                   : "hydro_boundary = periodic\ngravity_boundary = periodic\n");
  if (deck.variant == "zoom") {
    // The region keys are unitless comoving Mpc whatever length_unit is.
    const double centre = 0.5 * boxKpc() / 1.0e3;
    s << "zoom_high_res_region = true\nzoom_region_file = " << (ic.parent_path() / "zoom_ids.txt").string()
      << "\nzoom_region_center_x = " << centre << "\nzoom_region_center_y = " << centre
      << "\nzoom_region_center_z = " << centre << "\nzoom_region_radius = " << 0.3 * boxKpc() / 1.0e3
      << "\nzoom_long_range_strategy = global_coarse_plus_focused_highres_correction\n"
      << "zoom_focused_pm_grid_nx = 16\nzoom_focused_pm_grid_ny = 16\nzoom_focused_pm_grid_nz = 16\n";
  }
  s << "\n"
    << "[cosmology]\nomega_matter = 0.315\nomega_lambda = 0.685\nomega_baryon = 0.049\nhubble_param = " << k_h
    << "\nbox_size = ";
  if (deck.box.empty()) {
    s << (deck.length_unit == "mpc" ? boxKpc() / 1.0e3 : boxKpc()) << ' ' << deck.length_unit;
  } else {
    s << deck.box;
  }
  s << "\n\n[numerics]\n";
  if (deck.variant == "isolated") {
    // One code time is L_code / (km/s): the same end time in both decks.
    s << "t_code_begin = 0\nt_code_end = " << 4.0 / kpcPerCode(deck.length_unit) << "\n";
  } else {
    s << "a_begin = " << g_a << "\na_end = 0.2\nintegrator_time_variable = scale_factor\n";
  }
  s << "max_global_steps = 4\nhierarchical_max_rung = 0\ncosmology_max_delta_ln_a = 0.01\n"
    << "global_step_max_retries = " << (deck.variant == "star_formation" ? 4 : 0) << "\ngravity_softening = " << 20.0 * deck.softening_scale
    << " kpc\ngravity_softening_dark_matter = " << 25.0 * deck.softening_scale << " kpc\n"
    << "hydro_density_floor_code = " << 1.0e-6 * per_volume << "\nhydro_pressure_floor_code = " << 1.0e-6 * per_volume
    << "\ntreepm_pm_grid = 16\ntreepm_asmth_cells = 1.25\ntreepm_rcut_cells = 6.25\n"
    << "treepm_tree_opening_criterion = com_distance\ntreepm_update_cadence_steps = 1\n"
    << "treepm_allow_diagnostic_naive_dft = true\ntreepm_enable_window_deconvolution = "
    << (deck.variant == "isolated" ? "false" : "true") << "\n\n[physics]\nenable_cooling = false\nenable_feedback = false\n"
    << "enable_stellar_evolution = false\n";
  if (deck.variant == "star_formation") {
    // Threshold between the comoving mean gas density (about 6 Msun/kpc^3) and the physical
    // one at z = 9 (1000 times larger): stars form only if rho_phys = rho_com / a^3 is used.
    s << "enable_star_formation = true\nstar_formation_model = legacy_schmidt_threshold\n"
      << "sf_density_threshold_code = " << 100.0 * per_volume << "\nsf_temperature_threshold_k = 1.0e6\n"
      << "sf_min_converging_flow_rate_code = 1.0e30\nsf_epsilon_ff = 0.5\nsf_stochastic_spawning = false\n"
      << "sf_star_particle_mass_policy = fixed\nsf_target_star_particle_mass_code = 1.0e3\n"
      << "sf_min_star_particle_mass_code = 1.0\nsf_max_star_particle_mass_code = 1.0e12\n"
      << "sf_max_spawn_particles_per_cell_step = 1\n";
  } else {
    s << "enable_star_formation = false\n";
  }
  if (deck.variant == "radiation") {
    // aT^4 is about 1e14 times the gas energy density here: this opacity makes
    // the exchanged energy a resolvable fraction of the gas energy.
    s << "rt_enabled = true\nrt_spectral_profile = grey\nrt_opacity_model = constant_reference\n"
      << "rt_constant_absorption_cm2_g = 1.0e-16\nrt_allow_reference_models = true\nrt_boundary = periodic\n";
  }
  s << "\n[output]\n" << cosmosim::test_support::k_multirank_snapshot_layout << "run_name = " << deck.run_name
    << "\noutput_directory = integration_outputs\noutput_stem = snapshot\nrestart_stem = restart\n"
    << "snapshot_interval_steps = 1\nwrite_restarts = true\n";
  // Output events bound the otherwise unconstrained steps of the static run.
  if (deck.variant == "isolated") s << "snapshot_interval_time_code = " << 1.0 / kpcPerCode(deck.length_unit) << "\n";
  s << "\n[parallel]\nmpi_ranks_expected = " << deck.ranks
    << "\nomp_threads = 1\ndeterministic_reduction = true\ndecomposition_runtime_rebalance_enabled = false\n";
  return s.str();
}

core::FrozenConfig load(const Deck& deck, const std::filesystem::path& ic) {
  return core::loadFrozenConfigFromString(configText(deck, ic), "unit_frame_invariance");
}

// ---------------------------------------------------------------------------

// Config box and header box are both reduced to comoving, h-free Mpc.
void testHeaderBoxIsComparedInComovingMpc(const std::filesystem::path& root) {
  // The numerical example of the contract: 50 comoving Mpc/h at h = 0.674, z = 9.
  CHUI_REQUIRE(std::abs(50.0 / k_h - 74.18397626112759) < 1.0e-12);
  CHUI_REQUIRE(std::abs(g_a * 50.0 / k_h - 7.418397626112759) < 1.0e-12);

  const auto comoving = root / "ic_header_comoving.hdf5";
  const auto physical = root / "ic_header_physical.hdf5";
  writeIc(comoving, true, false);
  writeIc(physical, true, true);
  const auto accepted = [&](const std::filesystem::path& ic, const std::string& frame, const std::string& unit,
                            const std::string& box) {
    const auto frozen = load(Deck{.length_unit = unit, .box = box, .ic_frame = frame, .softening_scale = 0.01}, ic);
    try {
      (void)io::readGadgetArepoHdf5Ic(ic, frozen.config);
      return true;
    } catch (const std::runtime_error& error) {
      CHUI_REQUIRE(std::string(error.what()).find("BoxSize") != std::string::npos);
      return false;
    }
  };
  std::ostringstream mpc, kpc;
  mpc.precision(17);
  kpc.precision(17);
  mpc << boxKpc() / 1.0e3 << " mpc";
  kpc << boxKpc() << " kpc";
  for (const std::string unit : {"mpc", "kpc"}) {
    for (const std::string& box : {mpc.str(), kpc.str()}) {
      CHUI_REQUIRE(accepted(comoving, "comoving", unit, box));
      CHUI_REQUIRE(accepted(physical, "physical", unit, box));
      CHUI_REQUIRE(!accepted(comoving, "physical", unit, box));  // a applied to a comoving file
      CHUI_REQUIRE(!accepted(physical, "comoving", unit, box));  // a not applied to a physical file
    }
    CHUI_REQUIRE(!accepted(comoving, "comoving", unit, "5 mpc"));             // h forgotten
    CHUI_REQUIRE(!accepted(comoving, "comoving", unit, "11.00655434586462 mpc"));  // h applied twice
    CHUI_REQUIRE(!accepted(comoving, "comoving", unit, "0.7418397626112759 mpc"));  // a applied to the config
  }
}

void requireImportedTruth(const core::SimulationState& state, const std::string& unit, bool with_gas) {
  const double code = kpcPerCode(unit);  // kpc per code length
  for (std::size_t i = 0; i < state.particles.size(); ++i) {
    const Truth t = truthForId(state.particle_sidecar.particle_id[i], with_gas);
    CHUI_REQUIRE(relativeError(state.particles.position_x_comoving[i] * code, t.position_kpc[0], boxKpc()) < 1.0e-14);
    CHUI_REQUIRE(relativeError(state.particles.position_y_comoving[i] * code, t.position_kpc[1], boxKpc()) < 1.0e-14);
    CHUI_REQUIRE(relativeError(state.particles.position_z_comoving[i] * code, t.position_kpc[2], boxKpc()) < 1.0e-14);
    CHUI_REQUIRE(relativeError(state.particles.velocity_x_peculiar[i], t.velocity_km_s[0], 15.0) < 1.0e-14);
    CHUI_REQUIRE(relativeError(state.particles.mass_code[i], t.mass_msun, t.mass_msun) < 1.0e-14);
  }
  for (std::size_t row = 0; row < state.cells.size(); ++row) {
    const Truth t = truthForId(state.gas_cells.parent_particle_id[row], with_gas);
    CHUI_REQUIRE(relativeError(state.gas_cells.density_code[row] / (code * code * code), t.density_msun_kpc3,
                               t.density_msun_kpc3) < 1.0e-13);
    CHUI_REQUIRE(relativeError(state.gas_cells.internal_energy_code[row], k_internal_energy_km2_s2,
                               k_internal_energy_km2_s2) < 1.0e-14);
  }
}

void testImportMatchesAnalyticState(const std::filesystem::path& root) {
  for (const bool physical : {false, true}) {
    const auto ic = root / (physical ? "ic_import_physical.hdf5" : "ic_import_comoving.hdf5");
    writeIc(ic, true, physical);
    for (const std::string unit : {"mpc", "kpc"}) {
      const auto frozen = load(Deck{.length_unit = unit, .ic_frame = physical ? "physical" : "comoving"}, ic);
      const auto result = io::readGadgetArepoHdf5Ic(ic, frozen.config);
      CHUI_REQUIRE(result.state.particles.size() == 2U * k_count && result.state.cells.size() == k_count);
      CHUI_REQUIRE(result.state.metadata.scale_factor == g_a);
      requireImportedTruth(result.state, unit, true);
    }
  }
}

// P(k) has dimension length^3 and k length^-1; both follow the box.
void testPowerSpectrumUnits(const std::filesystem::path& root) {
  const auto ic = root / "ic_power.hdf5";
  writeIc(ic, false, false);
  std::array<cosmosim::analysis::PowerSpectrumEstimate, 2> estimate;
  const std::array<std::string, 2> units{"mpc", "kpc"};
  for (std::size_t i = 0; i < 2U; ++i) {
    auto frozen = load(Deck{.length_unit = units[i]}, ic);
    const auto imported = io::readGadgetArepoHdf5Ic(ic, frozen.config);
    const cosmosim::analysis::DiagnosticsEngine engine(frozen.config);
    estimate[i] = engine.computePowerSpectrumEstimate(
        imported.state, cosmosim::analysis::PowerSpectrumEstimateOptions{.mesh_n = 16U, .bin_count = 8U});
    const double fundamental_per_kpc = 2.0 * k_pi / boxKpc();
    CHUI_REQUIRE(relativeError(estimate[i].k_fundamental_code / kpcPerCode(units[i]), fundamental_per_kpc,
                               fundamental_per_kpc) < 1.0e-14);
  }
  bool any = false;
  for (std::size_t bin = 0; bin < estimate[0].bins.size(); ++bin) {
    const auto& m = estimate[0].bins[bin];
    const auto& k = estimate[1].bins[bin];
    CHUI_REQUIRE(m.mode_count == k.mode_count && m.empty == k.empty);
    CHUI_REQUIRE(relativeError(k.k_center_code * 1.0e3, m.k_center_code, m.k_center_code) < 1.0e-14);
    if (m.empty) continue;
    any = true;
    const double volume = std::pow(boxKpc() / 1.0e3, 3.0);
    CHUI_REQUIRE(relativeError(k.power_code_volume * 1.0e-9, m.power_code_volume, volume) < 1.0e-14);
  }
  CHUI_REQUIRE(any);
}

// ---------------------------------------------------------------------------

struct Lane {
  std::array<double, 3> position{};
  std::array<double, 3> velocity{};
  double mass = 0.0;
  double softening = 0.0;
  double density = 0.0;
  double pressure = 0.0;
  double internal_energy = 0.0;
};

// Physical units: comoving kpc, km/s, Msun. Gas cells are keyed after particles.
std::map<std::uint64_t, Lane> physicalLanes(const core::SimulationState& state, const std::string& unit) {
  const double code = kpcPerCode(unit);
  std::map<std::uint64_t, Lane> lanes;
  for (std::size_t i = 0; i < state.particles.size(); ++i) {
    Lane lane;
    lane.position = {state.particles.position_x_comoving[i] * code, state.particles.position_y_comoving[i] * code,
                     state.particles.position_z_comoving[i] * code};
    lane.velocity = {state.particles.velocity_x_peculiar[i], state.particles.velocity_y_peculiar[i],
                     state.particles.velocity_z_peculiar[i]};
    lane.mass = state.particles.mass_code[i];
    if (i < state.particle_sidecar.gravity_softening_comoving.size()) {
      lane.softening = state.particle_sidecar.gravity_softening_comoving[i] * code;
    }
    lanes.emplace(state.particle_sidecar.particle_id[i], lane);
  }
  for (std::size_t i = 0; i < state.cells.size(); ++i) {
    Lane lane;
    lane.position = {state.cells.center_x_comoving[i] * code, state.cells.center_y_comoving[i] * code,
                     state.cells.center_z_comoving[i] * code};
    lane.velocity = {state.gas_cells.velocity_x_peculiar[i], state.gas_cells.velocity_y_peculiar[i],
                     state.gas_cells.velocity_z_peculiar[i]};
    lane.mass = state.cells.mass_code[i];
    lane.density = state.gas_cells.density_code[i] / (code * code * code);
    lane.pressure = state.gas_cells.pressure_code[i] / (code * code * code);
    lane.internal_energy = state.gas_cells.internal_energy_code[i];
    lanes.emplace((std::uint64_t{1} << 62U) + state.gas_cells.gas_cell_id[i], lane);
  }
  return lanes;
}

// Largest relative difference; positions relative to the box, velocities to the
// largest speed, everything else to its own value.
double largestDifference(const std::map<std::uint64_t, Lane>& lhs, const std::map<std::uint64_t, Lane>& rhs) {
  CHUI_REQUIRE(lhs.size() == rhs.size());
  double speed = 0.0;
  for (const auto& [id, lane] : lhs) {
    for (const double v : lane.velocity) speed = std::max(speed, std::abs(v));
  }
  double worst = 0.0;
  const char* worst_lane = "";
  const auto track = [&](const char* lane, double difference) {
    if (difference > worst) {
      worst = difference;
      worst_lane = lane;
    }
  };
  const auto own = [&](const char* lane, double a, double b) {
    if (a != b) track(lane, std::abs(a - b) / std::max(std::abs(a), std::abs(b)));
  };
  for (const auto& [id, a] : lhs) {
    const auto found = rhs.find(id);
    CHUI_REQUIRE(found != rhs.end());
    const Lane& b = found->second;
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      double dx = a.position[axis] - b.position[axis];
      dx -= boxKpc() * std::round(dx / boxKpc());
      track("position", std::abs(dx) / boxKpc());
      track("velocity", std::abs(a.velocity[axis] - b.velocity[axis]) / speed);
    }
    own("mass", a.mass, b.mass);
    own("softening", a.softening, b.softening);
    own("density", a.density, b.density);
    own("pressure", a.pressure, b.pressure);
    own("internal_energy", a.internal_energy, b.internal_energy);
  }
  if (worst > 0.0) std::cout << "largest difference is in " << worst_lane << '\n';
  return worst;
}

wf::ReferenceWorkflowReport run(const core::FrozenConfig& frozen, const std::filesystem::path& directory,
                                std::uint64_t steps, const io::RestartReadResult* restart = nullptr) {
  wf::ReferenceWorkflowRunner runner(frozen);
  auto report = runner.run(directory, wf::ReferenceWorkflowOptions{
      .write_outputs = true, .restart_state_override = restart, .max_steps_override = steps});
  CHUI_REQUIRE(report.restart_roundtrip_ok && report.snapshot_roundtrip_ok);
  return report;
}

void testEquivalentRuns(const std::filesystem::path& root, const std::filesystem::path& ic, const std::string& variant,
                        int ranks, int rank) {
  std::array<std::map<std::uint64_t, Lane>, 2> final_lanes;
  std::array<double, 2> final_a{};
  std::array<std::size_t, 2> stars{};
  const std::array<std::string, 2> units{"mpc", "kpc"};
  for (std::size_t i = 0; i < 2U; ++i) {
    const std::string& unit = units[i];
    const auto frozen = load(Deck{.length_unit = unit, .variant = variant, .run_name = variant + "_" + unit,
                                  .ranks = ranks}, ic);
    const auto whole = run(frozen, root / (variant + "_" + unit + "_whole"), 4U);
    CHUI_REQUIRE(whole.completed_steps == 4U);
    final_a[i] = whole.final_scale_factor;
    CHUI_REQUIRE(variant == "isolated" || final_a[i] > g_a);
    const auto end = io::readRestartCheckpointHdf5(whole.restart_path);
    final_lanes[i] = physicalLanes(end.state, unit);
    stars[i] = end.state.star_particles.size();

    // Restart: 2 + 2 steps reproduce 4 uninterrupted steps exactly.
    const auto half = run(frozen, root / (variant + "_" + unit + "_half"), 2U);
    const auto checkpoint = io::readRestartCheckpointHdf5(half.restart_path);
    const auto resumed = run(frozen, root / (variant + "_" + unit + "_resumed"), 2U, &checkpoint);
    CHUI_REQUIRE(resumed.final_scale_factor == whole.final_scale_factor);
    CHUI_REQUIRE(resumed.final_state_digest == whole.final_state_digest);

    // Snapshot: a cosmological run exports lengths in comoving code/h (AREPO
    // dialect), an isolated run in h-free code units (native dialect).
    const double stored_box = variant == "isolated" ? boxKpc() : k_box_kpc_h;
    CHUI_REQUIRE(relativeError(readHeader(whole.snapshot_path, "BoxSize") * kpcPerCode(unit), stored_box,
                               stored_box) < 1.0e-14);
    CHUI_REQUIRE(readHeader(whole.snapshot_path, "HubbleParam") == k_h);
    CHUI_REQUIRE(readHeader(whole.snapshot_path, "Time") == whole.final_scale_factor);
    if (ranks == 1) {
      const auto snapshot = io::readGadgetArepoSnapshotHdf5(whole.snapshot_path, frozen.config);
      CHUI_REQUIRE(relativeError(snapshot.report.header_box_size_x * 1.0e3, boxKpc(), boxKpc()) < 1.0e-14);
      const auto lanes = physicalLanes(snapshot.state, unit);
      for (const auto& [id, lane] : lanes) {
        if (id >= (std::uint64_t{1} << 62U)) continue;
        const auto reference = final_lanes[i].find(id);
        CHUI_REQUIRE(reference != final_lanes[i].end());
        for (std::size_t axis = 0; axis < 3U; ++axis) {
          CHUI_REQUIRE(relativeError(lane.position[axis], reference->second.position[axis], boxKpc()) < 1.0e-14);
          CHUI_REQUIRE(relativeError(lane.velocity[axis], reference->second.velocity[axis], 15.0) < 1.0e-13);
        }
        CHUI_REQUIRE(relativeError(lane.mass, reference->second.mass, lane.mass) < 1.0e-14);
      }
    }
  }
  const double worst = largestDifference(final_lanes[0], final_lanes[1]);
  // The runs must have moved: compare with the initial state.
  double moved = 0.0;
  for (const auto& [id, lane] : final_lanes[0]) {
    if (id > k_count && id <= 2U * k_count) {
      moved = std::max(moved, std::abs(lane.position[0] - truthForId(id, variant != "dmo").position_kpc[0]) / boxKpc());
    }
  }
  std::cout << "variant=" << variant << " rank=" << rank << " final_a=" << final_a[0] << " final_a_difference=" << final_a[1] - final_a[0] << " stars=" << stars[0]
            << '/' << stars[1] << " largest_displacement/box=" << moved << " largest_mpc_kpc_difference=" << worst << std::endl;
  CHUI_REQUIRE(moved > 1.0e-5);
  CHUI_REQUIRE(relativeError(final_a[1], final_a[0], final_a[0]) < 1.0e-12);
  CHUI_REQUIRE(stars[0] == stars[1]);
  if (variant == "star_formation") CHUI_REQUIRE(stars[0] > 0U);
  CHUI_REQUIRE(worst < 1.0e-10);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string variant = argc > 1 ? argv[1] : "conventions";
  int ranks = 1;
  int rank = 0;
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  {
  auto workspace = cosmosim::test_support::createMpiSharedWorkspace("cosmosim_unit_frame_" + variant);
#else
  {
  auto workspace = cosmosim::test_support::TestTempWorkspace::createUniqueDirectory("cosmosim_unit_frame_" + variant);
#endif
  const auto& root = workspace.root();
  if (variant == "conventions") {
    testHeaderBoxIsComparedInComovingMpc(root);
    testImportMatchesAnalyticState(root);
    testPowerSpectrumUnits(root);
  } else {
    const auto ic = root / "ic.hdf5";
    if (variant == "isolated") g_a = 1.0;
    if (rank == 0) {
      writeIc(ic, variant != "dmo", false);
      std::ofstream zoom_ids(root / "zoom_ids.txt");
      for (std::uint64_t id = k_count + 1U; id <= 2U * k_count; ++id) {
        const Truth t = truthForId(id, true);
        double r2 = 0.0;
        for (const double x : t.position_kpc) r2 += std::pow(x - 0.5 * boxKpc(), 2.0);
        if (std::sqrt(r2) < 0.3 * boxKpc()) zoom_ids << id << '\n';
      }
    }
#if COSMOSIM_ENABLE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    testEquivalentRuns(root, ic, variant, ranks, rank);
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  }
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return 0;
}

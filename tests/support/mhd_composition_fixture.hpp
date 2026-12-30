#pragma once

// Shared fixture of the magnetized-composition integration tests (extracted
// unchanged from the Pass 19 production-path test): configuration, a
// synthetic T-dependent Ohmic table, the two-composition contact on one 16^3
// leaf and bitwise state snapshots. Test only; requires HDF5.
//
// Pass 20A additions: a table-file tag (concurrent tests must not share the
// path), the mu range its temperature axis covers, the placement of the leaf
// along x for multi-rank hierarchies and two more state/backend variants.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <hdf5.h>

#include "test_require.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"

namespace mhd_composition_fixture {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace mhd = cosmosim::mhd;
namespace ph = cosmosim::physics;
using ph::ChemicalElement;
using ph::ChemicalSpecies;

constexpr double k_gamma = 5.0 / 3.0;
constexpr std::uint32_t k_n = 16U;  // cells per axis of the single 16^3 leaf
constexpr double k_rho = 1.0;
constexpr double k_pressure = 1.0;
constexpr double k_vx = 0.4;

inline constexpr const char* k_base_config = R"(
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

enum class Backend { kFixedHybrid, kAnalyticReference, kEquilibriumPrimordial, kAdaptiveDetailed };
enum class Provider { kTable, kConstant, kIdealOnly };

inline std::string backendName(Backend backend) {
  switch (backend) {
    case Backend::kFixedHybrid: return "fixed_hybrid";
    case Backend::kAnalyticReference: return "analytic_reference";
    case Backend::kEquilibriumPrimordial: return "equilibrium_primordial";
    case Backend::kAdaptiveDetailed: return "fixed_detailed\nchemistry_adaptive_selection = local_v1";
  }
  return "";
}

inline core::FrozenConfig makeConfig(Backend backend, Provider provider, const std::filesystem::path& table,
                              double eta_constant_cgs, const std::string& extra = {},
                              bool all_nonideal_terms = false,
                              const std::filesystem::path& uv_table = {}) {
  std::string text(k_base_config);
  text += "\n[physics]\nthermochemistry_backend = " + backendName(backend) +
      "\nmetal_species_mode = core_elements\nenable_cooling = true\nuv_background_model = " +
      (uv_table.empty() ? std::string("none") : "treecool_table\nuv_background_table_path = " + uv_table.string() +
                                "\nuv_background_table_sha256 = " + ph::sha256FileHex(uv_table.string())) +
      "\n";
  // Part-2 network backends require the explicit unqualified-rates opt-in
  // (config validation): this fixture is a numerical-coupling test, not a
  // chemistry qualification.
  if (backend != Backend::kAnalyticReference) text += "thermochemistry_allow_unqualified_rates = true\n";
  if (provider == Provider::kIdealOnly) {
    const std::string nonideal = "mhd_ref_nonideal_v01";
    text.replace(text.find(nonideal), nonideal.size(), "mhd_ref_ideal_v01");
    return core::loadFrozenConfigFromString(text, "mhd_composition_production_path");
  }
  text += "\n[mhd_nonideal]\nenabled = true\nohmic_enabled = true\n";
  if (all_nonideal_terms) text += "hall_enabled = true\nambipolar_enabled = true\n";
  if (provider == Provider::kTable) {
    text += "coefficient_provider = table\ncoefficient_table_path = " + table.string() +
        "\ncomposition_id = solar\ngrain_model_id = none\n";
  } else {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", eta_constant_cgs);
    text += "coefficient_provider = constant\neta_ohmic_phys_cgs = " + std::string(buffer) + "\n";
  }
  text += extra;
  return core::loadFrozenConfigFromString(text, "mhd_composition_production_path");
}

// --- synthetic, deterministic transport table (test only) ---------------
inline void writeAttribute(hid_t object, const char* name, const std::string& value) {
  const hid_t type = H5Tcopy(H5T_C_S1);
  H5Tset_size(type, value.size());
  const hid_t space = H5Screate(H5S_SCALAR);
  const hid_t attr = H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(attr, type, value.data());
  H5Aclose(attr);
  H5Sclose(space);
  H5Tclose(type);
}

inline void writeDoubles(hid_t file, const char* name, const std::vector<hsize_t>& dims,
                  const std::vector<double>& values, const char* units) {
  const hid_t space = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
  const hid_t set = H5Dcreate2(file, name, H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Dwrite(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
  writeAttribute(set, "Units", units);
  H5Dclose(set);
  H5Sclose(space);
}

inline void writeStrings(hid_t file, const char* name, const std::vector<std::string>& values) {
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

inline TableSpec writeTable(const core::UnitSystem& units, double eta_code_target,
                            const std::string& tag = "chui_pass19_composition_table_v1",
                            double mu_low = 0.3, double mu_high = 4.0, double log_t_margin = 1.0,
                            double hall_ratio = 0.0, double ambipolar_ratio = 0.0, double log_rho_above = 1.0) {
  const mhd::MhdPhysicalPropertyModel model{.units = &units, .mean_molecular_weight = 1.0};
  // mu (proton masses) of the fixture spans roughly [0.5, 2.5]; |B| spans
  // the seeded field [0.3, 0.7]. Axes are widened by +-1 dex.
  const mhd::MhdCellPhysicalProperties lo = model.evaluateWithMeanMolecularWeight(k_rho, k_pressure, 0.2, 1.0, mu_low);
  const mhd::MhdCellPhysicalProperties hi = model.evaluateWithMeanMolecularWeight(k_rho, k_pressure, 1.0, 1.0, mu_high);
  CHUI_REQUIRE(lo.closure_valid && hi.closure_valid);
  const double log_rho = std::log10(lo.rho_phys_cgs);
  const std::vector<double> axis_rho{log_rho - 1.0, log_rho + log_rho_above};
  const std::vector<double> axis_t{std::log10(lo.temperature_k) - log_t_margin,
                                   std::log10(hi.temperature_k) + log_t_margin};
  const std::vector<double> axis_b{std::log10(lo.b_phys_gauss) - 1.0, std::log10(hi.b_phys_gauss) + 1.0};
  TableSpec spec;
  spec.path = std::filesystem::temp_directory_path() / (tag + ".h5");
  spec.t_ref_k = model.evaluateWithMeanMolecularWeight(k_rho, k_pressure, 0.5, 1.0, 1.0).temperature_k;
  spec.eta_ref_cgs = eta_code_target / mhd::physicalDiffusivityToComovingCode(1.0, 1.0, units);
  std::vector<double> ohmic, hall, ambipolar;
  for (const double r : axis_rho) {
    for (const double t : axis_t) {
      for (const double b : axis_b) {
        (void)r;
        (void)b;
        ohmic.push_back(spec.eta_ref_cgs * std::pow(10.0, t) / spec.t_ref_k);
        hall.push_back(hall_ratio * ohmic.back());
        ambipolar.push_back(ambipolar_ratio * ohmic.back());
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
  std::vector<double> zero_hall = zero_ohmic;
  std::vector<double> zero_ambipolar = zero_ohmic;
  for (double& v : zero_hall) v *= hall_ratio;
  for (double& v : zero_ambipolar) v *= ambipolar_ratio;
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
  writeDoubles(file, "/BZeroLimit/EtaHallCgs", {2, 2, 1, 1}, zero_hall, "cm^2/s");
  writeDoubles(file, "/BZeroLimit/EtaAmbipolarCgs", {2, 2, 1, 1}, zero_ambipolar, "cm^2/s");
  H5Fclose(file);
  return spec;
}

// --- state -------------------------------------------------------------
// kUniform: the ionized (left) state everywhere; kUniformNeutral: the right one.
enum class CompositionPattern { kContact, kUniform, kUniformNeutral };

// n^3 leaves on [slab, slab + slabs] x [0,1]^2 owned by `rank`; the default is
// the single-rank unit cube. `z_fastest` orders each leaf's rows with z as the
// fastest index instead of x.
inline core::SimulationState makeState(const core::SimulationConfig& config, CompositionPattern pattern,
                                       std::uint32_t slab = 0U, std::uint32_t rank = 0U,
                                       std::uint32_t n = k_n, bool z_fastest = false, std::uint32_t slabs = 1U) {
  const std::uint64_t first_id = 1000U + static_cast<std::uint64_t>(slab) * n * n * n;
  const std::uint32_t patch_cells = n * n * n;
  const std::uint32_t cells = slabs * patch_cells;
  const auto side = static_cast<std::uint16_t>(n);
  core::SimulationState state;
  state.resizeCells(cells);
  state.resizePatches(slabs);
  for (std::uint32_t p = 0; p < slabs; ++p) {
    const std::uint64_t patch_id = 1U + slab + p;
    const amr::PatchDescriptor root{.patch_id = patch_id, .parent_patch_id = 0U, .level = 0U, .morton_key = patch_id,
                                    .origin_comov = {static_cast<double>(slab + p), 0.0, 0.0},
                                    .extent_comov = {1.0, 1.0, 1.0}, .cell_dims = {side, side, side}};
    amr::writePatchDescriptorToStateRow(state, p, root);
    state.patches.first_cell[p] = p * patch_cells;
    state.patches.cell_count[p] = patch_cells;
    state.patches.owning_rank[p] = rank;
  }
  const double width = 1.0 / static_cast<double>(n);
  const double volume = width * width * width;
  std::vector<core::GasCellIdentityRecord> records;
  records.reserve(cells);
  for (std::uint32_t row = 0; row < cells; ++row) {
    const std::uint32_t p = row / patch_cells;
    const std::uint32_t local = row % patch_cells;
    const std::uint32_t fast = local % n;
    const std::uint32_t slow = local / (n * n);
    const std::uint32_t i = z_fastest ? slow : fast;
    const std::uint32_t j = (local / n) % n;
    const std::uint32_t k = z_fastest ? fast : slow;
    state.cells.center_x_comoving[row] = static_cast<double>(slab + p) + (static_cast<double>(i) + 0.5) * width;
    state.cells.center_y_comoving[row] = (static_cast<double>(j) + 0.5) * width;
    state.cells.center_z_comoving[row] = (static_cast<double>(k) + 0.5) * width;
    state.cells.patch_index[row] = p;
    state.cells.mass_code[row] = k_rho * volume;
    state.gas_cells.gas_cell_id[row] = first_id + row;
    state.gas_cells.density_code[row] = k_rho;
    state.gas_cells.pressure_code[row] = k_pressure;
    state.gas_cells.internal_energy_code[row] = k_pressure / ((k_gamma - 1.0) * k_rho);
    state.gas_cells.velocity_x_peculiar[row] = k_vx;
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma * k_pressure / k_rho);
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = first_id + row, .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U + slab + p, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  const ph::CompositionLayout layout =
      ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(config.physics));
  ph::enableGasComposition(state, layout, {});
  auto& sidecar = state.gas_composition;
  for (std::uint32_t row = 0; row < cells; ++row) {
    for (std::size_t l = 0; l < sidecar.laneCount(); ++l) sidecar.setValue(l, row, 0.0);
    const double m = state.cells.mass_code[row];
    const bool left = pattern == CompositionPattern::kUniform ||
        (pattern == CompositionPattern::kContact &&
         (z_fastest ? (row % patch_cells) / (n * n) : row % n) < n / 2U);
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

inline double compositionMass(const core::GasCompositionSidecar& sidecar, std::size_t row) {
  const auto& d = sidecar.descriptor();
  double m = 0.0;
  for (std::uint32_t l = 0; l < d.element_lane_count; ++l) m += sidecar.value(d.element_lane_begin + l, row);
  for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) m += sidecar.value(d.dust_lane_begin + l, row);
  return m;
}

inline std::vector<double> laneTotals(const core::GasCompositionSidecar& sidecar) {
  std::vector<double> totals(sidecar.laneCount(), 0.0);
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) {
    for (std::size_t row = 0; row < sidecar.rowCount(); ++row) totals[l] += sidecar.value(l, row);
  }
  return totals;
}

inline bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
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

inline Snapshot snapshot(const core::SimulationState& state) {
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

inline bool sameSnapshot(const Snapshot& a, const Snapshot& b) {
  // NaN mu caches compare by bit pattern as well.
  return sameBits(a.density, b.density) && sameBits(a.pressure, b.pressure) && sameBits(a.energy, b.energy) &&
      sameBits(a.vx, b.vx) && sameBits(a.mass, b.mass) && sameBits(a.mu, b.mu) &&
      sameBits(a.temperature, b.temperature) && sameBits(a.fx, b.fx) && sameBits(a.fy, b.fy) &&
      sameBits(a.fz, b.fz) && sameBits(a.lanes, b.lanes);
}

}  // namespace mhd_composition_fixture

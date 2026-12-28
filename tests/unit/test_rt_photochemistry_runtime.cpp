// Pass 04 v03 (A05-01/02/03) regression, NOT RUN / NOT QUALIFIED.
//
// Exercises the actual RadiationRuntime interval with the coupled
// photochemistry stage on a real SimulationState (patch, gas rows and the
// hybrid composition sidecar), not the rate algebra:
//  * photons absorbed == ionizations committed to the composition lanes
//    (volume-weighted counts, residual gate 1e-9) in every interval;
//  * element and charge conservation of the committed lanes (H and He
//    nuclei per row unchanged, absorbers non-negative);
//  * photon-number budget of the radiation lanes: N_after - N_before =
//    emitted - absorbed (periodic box, isolated frame, no redshift);
//  * chronology without a cache: two consecutive intervals with DIFFERENT dt
//    and a changed source luminosity; the second interval reads the lanes
//    committed by the first (no stale rates exist to be consumed);
//  * reduced light speed: c_hat = 0.1 c changes nothing in the identity;
//  * the grey/uncoupled path reports no photochemistry exchange.
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/chemical_network.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"

namespace {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace ph = cosmosim::physics;
namespace r = cosmosim::radiation;

// Dense row of a lattice cell (x-fastest index i + 2j + 4k) when the rows are
// stored z-fastest; the same swap maps a row back to its lattice cell.
std::uint32_t zFastest(std::uint32_t lattice) { return ((lattice & 1U) << 2U) | (lattice & 2U) | (lattice >> 2U); }

core::SimulationState makeState(bool z_fastest = false) {
  core::SimulationState state;
  state.resizeCells(8U);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U,
                                  .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
                                  .cell_dims = {2U, 2U, 2U}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 8U;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < 8U; ++row) {
    const std::uint32_t at = z_fastest ? zFastest(row) : row;
    const double rho = 1.0 + 0.25 * static_cast<double>(at % 3U);
    state.cells.center_x_comoving[row] = 0.25 + 0.5 * static_cast<double>(at % 2U);
    state.cells.center_y_comoving[row] = 0.25 + 0.5 * static_cast<double>((at / 2U) % 2U);
    state.cells.center_z_comoving[row] = 0.25 + 0.5 * static_cast<double>(at / 4U);
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = rho * 0.125;
    state.gas_cells.gas_cell_id[row] = 100U + at;
    state.gas_cells.density_code[row] = rho;
    state.gas_cells.internal_energy_code[row] = 1.0;
    state.gas_cells.temperature_code[row] = 1.0e4;
    state.gas_cells.pressure_code[row] = (2.0 / 3.0) * rho;
    state.gas_cells.velocity_x_peculiar[row] = 0.01 * static_cast<double>(at);
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + at, .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  ph::enableGasComposition(state, ph::CompositionLayout::make({.network = ph::CompositionNetworkKind::kHybridLight}),
                           {});
  // Neutral start: all hydrogen in HI and all helium in HeI.
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  for (std::uint32_t row = 0; row < 8U; ++row) {
    const double h = state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kH), row);
    const double he = state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kHe), row);
    for (std::size_t s = 0; s < ph::k_hybrid_species_count; ++s) state.gas_composition.setValue(layout.speciesLane(s), row, 0.0);
    state.gas_composition.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHI)), row, h);
    state.gas_composition.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHeI)), row, he);
  }
  return state;
}

r::RadiationRuntimeSettings settings(double c_fraction) {
  r::RadiationRuntimeSettings s;
  r::SpectralShape bb;
  bb.kind = r::SpectralShapeKind::kBlackbody;
  bb.blackbody_temperature_k = 1.0e5;
  s.spectrum = r::buildRadiationSpectralDefinition("ionizing3", 100.0, bb);
  s.config.cfl = 0.3;
  s.config.max_retries = 8U;
  s.coupling.c_code = 1.0;
  s.coupling.c_hat_code = c_fraction;
  s.coupling.length_cm_per_code = 3.0856775814913673e21;
  s.coupling.density_cgs_per_code = 1.0e-24;
  s.coupling.energy_density_cgs_per_code = 1.0e-12;
  s.coupling.time_s_per_code = 3.15576e13;
  s.coupling.relative_tolerance = 1.0e-12;
  s.coupling.max_iterations = 64U;
  s.coupling_model = r::RadiationCouplingModel::kPhotoionization;
  s.transport.boundary = core::RtBoundaryConfig::kPeriodic;
  s.transport.domain_extent_comoving = {1.0, 1.0, 1.0};
  s.transport.c_hat_code = c_fraction;
  return s;
}

struct Nuclei {
  std::array<double, 8> h{};
  std::array<double, 8> he{};
};

Nuclei nuclei(const core::SimulationState& state) {
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  auto lane = [&](ph::ChemicalSpecies s, std::uint32_t row) {
    return state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(s)), row);
  };
  Nuclei n;
  for (std::uint32_t row = 0; row < 8U; ++row) {
    n.h[row] = lane(ph::ChemicalSpecies::kHI, row) + lane(ph::ChemicalSpecies::kHII, row);
    n.he[row] = lane(ph::ChemicalSpecies::kHeI, row) + lane(ph::ChemicalSpecies::kHeII, row) +
                lane(ph::ChemicalSpecies::kHeIII, row);
    CHUI_REQUIRE(lane(ph::ChemicalSpecies::kHI, row) >= 0.0 && lane(ph::ChemicalSpecies::kHeI, row) >= 0.0 &&
                 lane(ph::ChemicalSpecies::kHeII, row) >= 0.0);
  }
  return n;
}

// Total photons in the box (comoving count, a = 1): sum E V / eps.
double photonCount(const core::SimulationState& state, const r::RadiationRuntimeSettings& s) {
  double n = 0.0;
  const double length_cm3 = std::pow(s.coupling.length_cm_per_code, 3.0);
  for (const core::RadiationPatchRecord& rec : state.radiation.patches) {
    const std::size_t nc = static_cast<std::size_t>(rec.nx) * rec.ny * rec.nz;
    const double vol = rec.cell_width_x_comoving * rec.cell_width_y_comoving * rec.cell_width_z_comoving * length_cm3;
    for (std::size_t g = 0; g < s.spectrum.groupCount(); ++g) {
      const double eps = s.spectrum.groups[g].mean_photon_energy_ev * r::k_ev_erg;
      for (std::size_t c = 0; c < nc; ++c) {
        n += state.radiation.energy_density_comoving[rec.value_offset + g * nc + c] * s.coupling.energy_density_cgs_per_code *
             vol / eps;
      }
    }
  }
  return n;
}

void runInterval(core::SimulationState& state, const r::RadiationRuntime& rt, double dt, double luminosity) {
  const r::RadiationRuntimeSettings& s = rt.settings();
  const Nuclei before = nuclei(state);
  const double n_before = photonCount(state, s);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = dt;
  in.interval_index = 1U;
  double emitted = 0.0;
  const double length_cm3 = std::pow(s.coupling.length_cm_per_code, 3.0);
  const core::RadiationPatchRecord& rec = state.radiation.patches[0];
  const double vol = rec.cell_width_x_comoving * rec.cell_width_y_comoving * rec.cell_width_z_comoving;
  for (std::uint32_t g = 0; g < s.spectrum.groupCount(); ++g) {
    in.sources.push_back({0U, 3U, g, luminosity});
    emitted += luminosity * vol * dt * s.coupling.energy_density_cgs_per_code * length_cm3 /
               (s.spectrum.groups[g].mean_photon_energy_ev * r::k_ev_erg);
  }
  const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
  CHUI_REQUIRE(rep.photons_absorbed_count > 0.0);
  CHUI_REQUIRE(rep.photon_event_residual <= 1.0e-9);
  CHUI_REQUIRE(rep.photo_species_rows > 0U);
  const Nuclei after = nuclei(state);
  for (std::size_t row = 0; row < 8U; ++row) {
    CHUI_REQUIRE(std::abs(after.h[row] - before.h[row]) <= 1.0e-13 * before.h[row]);
    CHUI_REQUIRE(std::abs(after.he[row] - before.he[row]) <= 1.0e-13 * before.he[row]);
  }
  const double n_after = photonCount(state, s);
  // RSLA source contract (C02-12): the moments are credited with c_hat/c of
  // the physical emission; the absorbed count is the loss of the same moments.
  emitted *= s.coupling.c_hat_code / s.coupling.c_code;
  const double budget = n_after - n_before - emitted + rep.photons_absorbed_count;
  CHUI_REQUIRE(std::abs(budget) <= 1.0e-9 * (n_before + emitted));
  CHUI_REQUIRE(rep.photoheating_erg >= rep.photo_pressure_work_erg);
}

void testCoupledIntervalsAndChronology(double c_fraction) {
  core::SimulationState state = makeState();
  const r::RadiationRuntime rt(settings(c_fraction));
  r::allocateRadiationState(state, rt.settings().spectrum, c_fraction, 1.0, 0U);
  for (double& e : state.radiation.energy_density_comoving) e = 1.0;
  runInterval(state, rt, 0.02, 5.0);
  runInterval(state, rt, 0.005, 50.0);  // different dt, ten times the luminosity
}

void testGreyPathHasNoPhotoExchange() {
  core::SimulationState state = makeState();
  r::RadiationRuntimeSettings s = settings(1.0);
  s.coupling_model = r::RadiationCouplingModel::kNone;
  const r::RadiationRuntime rt(s);
  r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.01;
  const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
  CHUI_REQUIRE(rep.photons_absorbed_count == 0.0 && rep.photo_species_rows == 0U);
}

// Order C3 (RBA-F09 ledger, EXP-A06-01): joint recombination. Mostly ionized
// gas recombines while it absorbs, so the NET ionization change differs from
// the GROSS number of photo-events that absorbed photons must equal.
void ionize(core::SimulationState& state) {
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  auto lane = [&](ph::ChemicalSpecies s) { return layout.speciesLane(static_cast<std::size_t>(s)); };
  for (std::uint32_t row = 0; row < 8U; ++row) {
    const double h = state.gas_composition.value(lane(ph::ChemicalSpecies::kHI), row);
    const double he = state.gas_composition.value(lane(ph::ChemicalSpecies::kHeI), row);
    state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHI), row, 0.1 * h);
    state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHII), row, 0.9 * h);
    state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeI), row, 0.1 * he);
    state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeII), row, 0.5 * he);
    state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeIII), row, 0.4 * he);
  }
}

r::RadiationIntervalReport runJoint(double c_fraction, double dt, double initial_energy, double luminosity) {
  core::SimulationState state = makeState();
  ionize(state);
  r::RadiationRuntimeSettings s = settings(c_fraction);
  s.joint_recombination = true;
  const r::RadiationRuntime rt(s);
  r::allocateRadiationState(state, rt.settings().spectrum, c_fraction, 1.0, 0U);
  for (double& e : state.radiation.energy_density_comoving) e = initial_energy;
  r::RadiationIntervalInputs in;
  in.dt_proper_code = dt;
  in.interval_index = 1U;
  if (luminosity > 0.0) {
    for (std::uint32_t g = 0; g < s.spectrum.groupCount(); ++g) in.sources.push_back({0U, 3U, g, luminosity});
  }
  const Nuclei before = nuclei(state);
  const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
  const Nuclei after = nuclei(state);
  for (std::size_t row = 0; row < 8U; ++row) {
    CHUI_REQUIRE(std::abs(after.h[row] - before.h[row]) <= 1.0e-13 * before.h[row]);
    CHUI_REQUIRE(std::abs(after.he[row] - before.he[row]) <= 1.0e-13 * before.he[row]);
  }
  return rep;
}

void checkStoichiometry(const r::RadiationIntervalReport& rep) {
  const double scale = rep.photo_events_count + rep.photo_recombinations_count;
  CHUI_REQUIRE(scale > 0.0);
  CHUI_REQUIRE(std::abs(rep.photo_net_ionizations_count -
                        (rep.photo_events_count + rep.photo_collisional_ionizations_count -
                         rep.photo_recombinations_count)) <= 1.0e-9 * scale);
  CHUI_REQUIRE(rep.photo_species_residual <= 1.0e-9);
}

// EXP-A06-01 energy closure, checked here from the report terms. The gas term
// is taken from the reported exchange, not from the gate's own arithmetic.
void checkEnergy(const r::RadiationIntervalReport& rep, const r::RadiationRuntimeSettings& s) {
  const double gas = rep.gas_energy_exchange_code * s.coupling.energy_density_cgs_per_code *
                     std::pow(s.coupling.length_cm_per_code, 3.0);
  const double scale = std::abs(rep.photo_absorbed_energy_erg) + rep.photo_recombination_emission_erg;
  CHUI_REQUIRE(scale > 0.0);
  CHUI_REQUIRE(std::abs(rep.photo_absorbed_energy_erg -
                        (gas + rep.photo_chemical_energy_change_erg + rep.photo_recombination_emission_erg +
                         rep.photo_cooling_energy_erg + rep.photo_representation_energy_erg)) <= 1.0e-9 * scale);
  CHUI_REQUIRE(rep.photo_energy_residual <= 1.0e-9);
}

void testPhotochemistryEnergyClosure() {
  r::RadiationRuntimeSettings s = settings(1.0);
  s.joint_recombination = true;
  checkEnergy(runJoint(1.0, 0.02, 1.0, 5.0), s);
  const r::RadiationIntervalReport dark = runJoint(1.0, 0.02, 0.0, 0.0);
  CHUI_REQUIRE(dark.photo_absorbed_energy_erg == 0.0 && dark.photo_chemical_energy_change_erg < 0.0);
  checkEnergy(dark, s);
  checkEnergy(runJoint(1.0, 2.0, 100.0, 500.0), s);
  r::RadiationRuntimeSettings reduced = settings(0.1);
  reduced.joint_recombination = true;
  checkEnergy(runJoint(0.1, 2.0, 100.0, 500.0), reduced);
  // Recombination off (production default).
  core::SimulationState state = makeState();
  const r::RadiationRuntime rt(settings(1.0));
  r::allocateRadiationState(state, rt.settings().spectrum, 1.0, 1.0, 0U);
  for (double& e : state.radiation.energy_density_comoving) e = 1.0;
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.02;
  const r::RadiationIntervalReport plain = rt.advanceInterval(state, in);
  CHUI_REQUIRE(plain.photo_absorbed_energy_erg > 0.0);
  checkEnergy(plain, rt.settings());
}

// A rejected substep must leave no trace in any ledger: a very bright source in
// mostly ionized gas makes the local solve reject substeps and retry.
void testJointRecombinationRetry() {
  core::SimulationState state = makeState();
  ionize(state);
  r::RadiationRuntimeSettings s = settings(1.0);
  s.joint_recombination = true;
  s.config.max_retries = 16U;
  // Reject two attempts after their solves have written the stage copies and
  // the tallies: anything left behind would break the ledgers below.
  s.test_rejected_substeps = 2U;
  const r::RadiationRuntime rt(s);
  r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.5;
  for (std::uint32_t g = 0; g < s.spectrum.groupCount(); ++g) in.sources.push_back({0U, 3U, g, 5.0e4});
  const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
  CHUI_REQUIRE(rep.retries == 2U);
  CHUI_REQUIRE(rep.photon_event_residual <= 1.0e-9);
  checkStoichiometry(rep);
  checkEnergy(rep, s);
}

// Runtime intervals the joint solve used to abort: retries exhausted, species
// outside their totals, a negative transfer, and ignition by collisions.
void testJointStiffIntervals() {
  struct Case {
    double temperature_k, x_hii, source, dt;
  };
  for (const Case c : {Case{3.1446e4, 3.4910e-5, 6.0079e-1, 3.6611e-2}, Case{3.5534e2, 2.9043e-2, 1.5615e-3, 1.3247},
                       Case{1.9628e2, 9.9746e-1, 2.7269e-4, 4.6989e-3}, Case{7.8841e4, 0.0, 6.4494e-2, 7.0722e-2}}) {
    core::SimulationState state = makeState();
    const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
    auto lane = [&](ph::ChemicalSpecies sp) { return layout.speciesLane(static_cast<std::size_t>(sp)); };
    for (std::uint32_t row = 0; row < 8U; ++row) {
      const double h = state.gas_composition.value(lane(ph::ChemicalSpecies::kHI), row);
      const double he = state.gas_composition.value(lane(ph::ChemicalSpecies::kHeI), row);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHI), row, (1.0 - c.x_hii) * h);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHII), row, c.x_hii * h);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeI), row, (1.0 - c.x_hii) * he);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeII), row, c.x_hii * he);
      state.gas_cells.internal_energy_code[row] = c.temperature_k / 1.0e4;
    }
    r::RadiationRuntimeSettings s = settings(1.0);
    s.joint_recombination = true;
    s.config.max_retries = 16U;
    s.config.max_subcycles = 100000U;
    s.coupling.relative_tolerance = 1.0e-10;
    const r::RadiationRuntime rt(s);
    r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
    r::RadiationIntervalInputs in;
    in.dt_proper_code = c.dt;
    for (std::uint32_t g = 0; g < s.spectrum.groupCount(); ++g) in.sources.push_back({0U, 3U, g, c.source});
    for (int n = 1; n <= 5; ++n) {
      in.interval_index = n;
      const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
      CHUI_REQUIRE(rep.photon_event_residual <= 1.0e-9);
      CHUI_REQUIRE(rep.photo_species_residual <= 1.0e-9);
    }
  }
}

// He++ is hydrogenic, so its case B recombination cooling follows from
// hydrogen's: beta_Z(T) = Z^3 beta_H(T / Z^2). Hui & Gnedin 1997 print a factor
// 8 at unscaled T, four times this; the owner chose the scaling (2026-12-28).
// Their threshold temperatures differ from 4 x hydrogen's by 0.05%.
void testHeIIIRecombinationCoolingIsHydrogenic() {
  for (const double t : {5.0e3, 1.0e4, 2.0e4, 1.0e5}) {
    const double expected = 8.0 * ph::rates::recombinationCoolingHIICaseB(t / 4.0);
    CHUI_REQUIRE(std::abs(ph::rates::recombinationCoolingHeIIICaseB(t) / expected - 1.0) <= 2.0e-3);
  }
  // Thermal energy removed per recombination stays below 1.5 kT, the mean
  // thermal energy of an electron; the printed 8 gives about 3 kT.
  for (double t = 10.0; t <= 1.0e8; t *= 1.2) {
    const double per_recombination =
        ph::rates::recombinationCoolingHeIIICaseB(t) / ph::rates::recombinationHeIIICaseB(t);
    CHUI_REQUIRE(per_recombination < 1.5 * cosmosim::physics::k_boltzmann_erg_per_k * t);
  }
}

// Single cells over wide ranges of density, ionization, temperature, photon
// number and stage length: every one converges at the full stage length, with
// species inside the H and He totals.
void testJointSolveManyCells() {
  const r::RadiationRuntimeSettings s = settings(1.0);
  r::SpectralShape shape;
  shape.kind = r::SpectralShapeKind::kBlackbody;
  shape.blackbody_temperature_k = 1.0e5;
  const auto sp = r::buildRadiationSpectralDefinition("ionizing3", 100.0, shape);
  r::RadiationCouplingConstants k = s.coupling;
  k.c_code = k.c_hat_code = 2.99792458e10;
  k.length_cm_per_code = 1.0;
  k.time_s_per_code = 1.0;
  k.energy_density_cgs_per_code = 1.0e-12;
  k.density_cgs_per_code = 1.0;
  k.relative_tolerance = 1.0e-10;
  k.max_iterations = 64U;
  std::mt19937_64 rng(12345);
  auto uniform = [&]() { return static_cast<double>(rng() >> 11U) * 0x1.0p-53; };
  auto decade = [&](double lo, double hi) { return std::pow(10.0, lo + (hi - lo) * uniform()); };
  auto fraction = [&]() {
    const double v = uniform();
    if (v < 0.1) return 0.0;
    if (v < 0.2) return 1.0;
    return v < 0.6 ? decade(-8.0, 0.0) : 1.0 - decade(-8.0, 0.0);
  };
  for (int it = 0; it < 4000; ++it) {
    const double n_h = decade(-6.0, 2.0);
    const double n_he = 0.08 * n_h;
    const double x_hii = fraction();
    const double y_heii = fraction();
    const double y_heiii = uniform() * (1.0 - y_heii);
    const double temperature = decade(2.0, 5.0);
    const double photons = uniform() < 0.2 ? 0.0 : decade(-10.0, -2.0);
    const double dt = decade(9.0, 14.0);
    r::PhotochemistryCell cell;
    cell.joint_recombination = true;
    cell.density_code = n_h * 1.67e-24 / 0.76;
    cell.hydrogen_total_cm3 = n_h;
    cell.helium_total_cm3 = n_he;
    cell.absorber_cm3 = {n_h * (1.0 - x_hii), n_he * (1.0 - y_heii - y_heiii), n_he * y_heii};
    const double n_e = n_h - cell.absorber_cm3[0] + cell.absorber_cm3[2] + 2.0 * n_he * y_heiii;
    cell.thermal_energy_erg_cm3 = 1.5 * 1.380649e-16 * temperature * (n_h + n_he + n_e);
    std::vector<double> e(sp.groupCount());
    std::vector<std::array<double, 3>> g(sp.groupCount(), {0.0, 0.0, 0.0});
    std::vector<double> scratch(2U * sp.groupCount());
    for (std::size_t q = 0; q < e.size(); ++q) {
      e[q] = photons * sp.groups[q].mean_photon_energy_ev * 1.602176634e-12 / k.energy_density_cgs_per_code;
    }
    const r::PhotochemistryResult res = r::solvePhotochemistryImplicit(cell, sp, e, g, dt, k, scratch);
    CHUI_REQUIRE(res.converged);
    CHUI_REQUIRE(cell.absorber_cm3[0] >= 0.0 && cell.absorber_cm3[1] >= 0.0 && cell.absorber_cm3[2] >= 0.0);
    CHUI_REQUIRE(cell.absorber_cm3[0] <= n_h * (1.0 + 1.0e-12));
    CHUI_REQUIRE(cell.absorber_cm3[1] + cell.absorber_cm3[2] <= n_he * (1.0 + 1.0e-12));
    for (std::size_t a = 0; a < 3; ++a) {
      CHUI_REQUIRE(res.recombinations_cm3[a] >= 0.0 && res.collisions_cm3[a] >= 0.0);
    }
  }
}

// Rounding in the radiation lanes must not add up over many substeps: in highly
// ionized gas almost nothing is absorbed, and the interval must still be accepted.
void testEnergyClosureOverManySubsteps() {
  for (const double x_hi : {1.0e-4, 1.0e-10, 0.0}) {
    core::SimulationState state = makeState();
    const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
    auto lane = [&](ph::ChemicalSpecies sp) { return layout.speciesLane(static_cast<std::size_t>(sp)); };
    for (std::uint32_t row = 0; row < 8U; ++row) {
      const double h = state.gas_composition.value(lane(ph::ChemicalSpecies::kHI), row);
      const double he = state.gas_composition.value(lane(ph::ChemicalSpecies::kHeI), row);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHI), row, x_hi * h);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHII), row, (1.0 - x_hi) * h);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeI), row, x_hi * he);
      state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeIII), row, (1.0 - x_hi) * he);
    }
    const r::RadiationRuntime rt(settings(1.0));
    r::allocateRadiationState(state, rt.settings().spectrum, 1.0, 1.0, 0U);
    for (double& e : state.radiation.energy_density_comoving) e = 100.0;
    r::RadiationIntervalInputs in;
    in.dt_proper_code = 20.0;
    for (std::uint32_t g = 0; g < rt.settings().spectrum.groupCount(); ++g) in.sources.push_back({0U, 3U, g, 500.0});
    const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
    CHUI_REQUIRE(rep.substeps >= 300U);
    CHUI_REQUIRE(rep.photo_energy_residual <= 1.0e-9);
    if (x_hi > 0.0) checkEnergy(rep, rt.settings());
  }
}

void testJointRecombinationLedger() {
  const r::RadiationIntervalReport dim = runJoint(1.0, 0.02, 1.0, 5.0);
  CHUI_REQUIRE(dim.photons_absorbed_count > 0.0);
  CHUI_REQUIRE(dim.photon_event_residual <= 1.0e-9);
  checkStoichiometry(dim);
  CHUI_REQUIRE(dim.photo_net_ionizations_count < dim.photo_events_count);
  // Dark: no photons at all, pure recombination.
  const r::RadiationIntervalReport dark = runJoint(1.0, 0.02, 0.0, 0.0);
  CHUI_REQUIRE(dark.photo_events_count == 0.0 && dark.photons_absorbed_count == 0.0);
  CHUI_REQUIRE(dark.photo_recombinations_count > 0.0 && dark.photo_net_ionizations_count < 0.0);
  CHUI_REQUIRE(dark.photo_recombination_emission_erg > 0.0);
  checkStoichiometry(dark);
  // Stiff (many recombination times, strong field) and reduced light speed.
  for (const double c_fraction : {1.0, 0.1}) {
    const r::RadiationIntervalReport stiff = runJoint(c_fraction, 2.0, 100.0, 500.0);
    CHUI_REQUIRE(stiff.substeps > 1U && stiff.photo_recombinations_count > 0.0);
    CHUI_REQUIRE(stiff.photon_event_residual <= 1.0e-9);
    checkStoichiometry(stiff);
  }
  // Without recombination gross and net are the same number.
  core::SimulationState state = makeState();
  const r::RadiationRuntime rt(settings(1.0));
  r::allocateRadiationState(state, rt.settings().spectrum, 1.0, 1.0, 0U);
  for (double& e : state.radiation.energy_density_comoving) e = 1.0;
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.02;
  const r::RadiationIntervalReport plain = rt.advanceInterval(state, in);
  CHUI_REQUIRE(plain.photo_recombinations_count == 0.0 && plain.photo_recombination_emission_erg == 0.0);
  checkStoichiometry(plain);
  // Dark without recombination: nothing happens, so the residual stays finite.
  for (const bool ionized : {false, true}) {
    core::SimulationState quiet = makeState();
    if (ionized) ionize(quiet);
    r::allocateRadiationState(quiet, rt.settings().spectrum, 1.0, 1.0, 0U);
    const r::RadiationIntervalReport none = rt.advanceInterval(quiet, in);
    CHUI_REQUIRE(none.photo_events_count == 0.0 && none.photo_recombinations_count == 0.0);
    CHUI_REQUIRE(none.photo_species_residual == 0.0);
  }
}

// Very faint light: each interval ionizes fewer atoms than the last digit of the
// species lanes can hold. Every interval must be accepted, and lane plus
// remainder must add up to the absorbed photons over many intervals.
void testFaintLightAccumulates() {
  for (const double x : {0.0, 2.0e-4, 0.5}) {
    for (const double luminosity : {1.0e-6, 1.0e-12}) {
      core::SimulationState state = makeState();
      const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
      auto lane = [&](ph::ChemicalSpecies sp) { return layout.speciesLane(static_cast<std::size_t>(sp)); };
      for (std::uint32_t row = 0; row < 8U; ++row) {
        const double h = state.gas_composition.value(lane(ph::ChemicalSpecies::kHI), row);
        const double he = state.gas_composition.value(lane(ph::ChemicalSpecies::kHeI), row);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHI), row, (1.0 - x) * h);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHII), row, x * h);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeI), row, (1.0 - x) * he);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeII), row, 0.5 * x * he);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeIII), row, 0.5 * x * he);
      }
      const r::RadiationRuntime rt(settings(1.0));
      r::allocateRadiationState(state, rt.settings().spectrum, 1.0, 1.0, 0U);
      const std::array<ph::ChemicalSpecies, 3> ionized{ph::ChemicalSpecies::kHII, ph::ChemicalSpecies::kHeII,
                                                       ph::ChemicalSpecies::kHeIII};
      const std::array<std::size_t, 3> slot{1U, 3U, 4U};  // remainder order HI, HII, HeI, HeII, HeIII
      const std::array<double, 3> charges{1.0, 1.0, 2.0};
      std::array<std::array<double, 8>, 3> start{};
      for (std::size_t i = 0; i < 3U; ++i) {
        for (std::uint32_t row = 0; row < 8U; ++row) start[i][row] = state.gas_composition.value(lane(ionized[i]), row);
      }
      r::RadiationIntervalInputs in;
      in.dt_proper_code = 0.02;
      for (std::uint32_t g = 0; g < rt.settings().spectrum.groupCount(); ++g) {
        in.sources.push_back({0U, 3U, g, luminosity});
      }
      double absorbed = 0.0;
      for (std::uint64_t n = 1U; n <= 40U; ++n) {
        in.interval_index = n;
        const r::RadiationIntervalReport rep = rt.advanceInterval(state, in);
        CHUI_REQUIRE(rep.photon_event_residual <= 1.0e-9);
        absorbed += rep.photons_absorbed_count;
      }
      CHUI_REQUIRE(absorbed > 0.0);
      const auto& rem = state.radiation.species_remainder_mass_code;
      CHUI_REQUIRE(rem.size() == 40U);
      const double l = rt.settings().coupling.length_cm_per_code;
      double committed = 0.0;
      for (std::size_t i = 0; i < 3U; ++i) {
        const double per_mass = rt.settings().coupling.density_cgs_per_code * l * l * l /
                                (ph::chemicalSpeciesInfo(ionized[i]).mass_amu * 1.66053906660e-24);
        for (std::uint32_t row = 0; row < 8U; ++row) {
          committed += charges[i] * per_mass *
                       ((state.gas_composition.value(lane(ionized[i]), row) - start[i][row]) + rem[5U * row + slot[i]]);
        }
      }
      CHUI_REQUIRE(std::abs(committed - absorbed) <= 1.0e-9 * absorbed);
    }
  }
}

// Strong light on gas that ends fully ionized: the events become far smaller
// than the ionized species, so the recorded change has to be read from the side
// that can resolve it.
void testStrongLightToFullIonization() {
  for (const double x : {0.0, 1.0 - 1.0e-10}) {
    for (const double luminosity : {5.0, 500.0}) {
      core::SimulationState state = makeState();
      const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
      auto lane = [&](ph::ChemicalSpecies sp) { return layout.speciesLane(static_cast<std::size_t>(sp)); };
      for (std::uint32_t row = 0; row < 8U; ++row) {
        const double h = state.gas_composition.value(lane(ph::ChemicalSpecies::kHI), row);
        const double he = state.gas_composition.value(lane(ph::ChemicalSpecies::kHeI), row);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHI), row, (1.0 - x) * h);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHII), row, x * h);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeI), row, (1.0 - x) * he);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeII), row, 0.5 * x * he);
        state.gas_composition.setValue(lane(ph::ChemicalSpecies::kHeIII), row, 0.5 * x * he);
      }
      r::RadiationRuntimeSettings s = settings(1.0);
      s.config.max_subcycles = 1000000U;
      const r::RadiationRuntime rt(s);
      r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
      for (double& e : state.radiation.energy_density_comoving) e = 1.0;
      r::RadiationIntervalInputs in;
      in.dt_proper_code = 20.0;
      for (std::uint32_t g = 0; g < s.spectrum.groupCount(); ++g) in.sources.push_back({0U, 3U, g, luminosity});
      for (std::uint64_t n = 1U; n <= 20U; ++n) {
        in.interval_index = n;
        CHUI_REQUIRE(rt.advanceInterval(state, in).photon_event_residual <= 1.0e-9);
      }
    }
  }
}

// The order in which a patch stores its gas rows is not physics: the same gas
// stored z-fastest must end in the same state at every position.
void testRowOrderIndependence() {
  auto run = [](bool z_fastest) {
    core::SimulationState state = makeState(z_fastest);
    const r::RadiationRuntime rt(settings(1.0));
    r::allocateRadiationState(state, rt.settings().spectrum, 1.0, 1.0, 0U);
    r::RadiationIntervalInputs in;
    in.dt_proper_code = 0.02;
    for (std::uint32_t g = 0; g < rt.settings().spectrum.groupCount(); ++g) in.sources.push_back({0U, 1U, g, 50.0});
    for (std::uint64_t n = 1U; n <= 3U; ++n) {
      in.interval_index = n;
      (void)rt.advanceInterval(state, in);
    }
    return state;
  };
  const core::SimulationState x = run(false);
  const core::SimulationState z = run(true);
  const auto layout = ph::CompositionLayout::fromDescriptor(x.gas_composition.descriptor());
  const std::size_t hii = layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHII));
  for (std::uint32_t row = 0; row < 8U; ++row) {
    const std::uint32_t other = zFastest(row);
    CHUI_REQUIRE(x.gas_composition.value(hii, row) == z.gas_composition.value(hii, other));
    CHUI_REQUIRE(x.gas_cells.internal_energy_code[row] == z.gas_cells.internal_energy_code[other]);
    CHUI_REQUIRE(x.gas_cells.velocity_x_peculiar[row] == z.gas_cells.velocity_x_peculiar[other]);
  }
  CHUI_REQUIRE(x.radiation.energy_density_comoving == z.radiation.energy_density_comoving);
}

// A memory limit with room for the step but not for the new remainder lane
// refuses, and leaves the state without one.
void testRemainderIsAdmitted() {
  auto run = [](std::uint64_t limit, bool preallocated, std::uint64_t* peak) {
    core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = limit});
    r::RadiationRuntimeSettings s = settings(1.0);
    s.governor = &governor;
    core::SimulationState state = makeState();
    r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
    for (double& e : state.radiation.energy_density_comoving) e = 1.0;
    if (preallocated) state.radiation.species_remainder_mass_code.assign(40U, 0.0);
    r::RadiationIntervalInputs in;
    in.dt_proper_code = 0.02;
    bool accepted = true;
    {
      const r::RadiationRuntime rt(s);
      try {
        (void)rt.advanceInterval(state, in);
      } catch (const std::runtime_error&) {
        accepted = false;
      }
    }
    if (!accepted) CHUI_REQUIRE(state.radiation.species_remainder_mass_code.empty());
    if (peak != nullptr) *peak = governor.snapshot().peak_accounted_bytes;
    return accepted;
  };
  std::uint64_t with = 0U;
  std::uint64_t without = 0U;
  CHUI_REQUIRE(run(1ULL << 30U, true, &with));
  CHUI_REQUIRE(run(1ULL << 30U, false, &without));
  CHUI_REQUIRE(without >= with + 40U * sizeof(double));
  CHUI_REQUIRE(run(with, true, nullptr));
  CHUI_REQUIRE(!run(with, false, nullptr));
}

// True when publishing `candidate` terminates the process (checked in a child
// so this test survives).
bool publicationTerminates(core::SimulationState& state, r::RadiationIntervalCandidate& candidate) {
  const pid_t child = fork();
  CHUI_REQUIRE(child >= 0);
  if (child == 0) {
    r::RadiationRuntime::publishInterval(state, candidate);
    _exit(0);
  }
  int status = 0;
  CHUI_REQUIRE(waitpid(child, &status, 0) == child);
  return WIFSIGNALED(status);
}

// EXP-A06-06: a candidate stores dense rows. After a same-size reorder, or a
// change of the gas or radiation it was solved from, it must not be published.
void testStaleCandidateIsNeverPublished() {
  const r::RadiationRuntime rt(settings(1.0));
  auto prepared = [&] {
    core::SimulationState state = makeState();
    r::allocateRadiationState(state, rt.settings().spectrum, 1.0, 1.0, 0U);
    for (double& e : state.radiation.energy_density_comoving) e = 1.0;
    r::RadiationIntervalInputs in;
    in.dt_proper_code = 0.02;
    in.interval_index = 1U;
    r::RadiationIntervalCandidate candidate = rt.prepareInterval(state, in);
    return std::pair{std::move(state), std::move(candidate)};
  };
  {
    auto [state, candidate] = prepared();
    CHUI_REQUIRE(!publicationTerminates(state, candidate));  // untouched: publishes
  }
  {
    auto [state, candidate] = prepared();
    std::swap(state.gas_cells.gas_cell_id[0], state.gas_cells.gas_cell_id[1]);
    std::swap(state.cells.mass_code[0], state.cells.mass_code[1]);
    CHUI_REQUIRE(publicationTerminates(state, candidate));
  }
  {
    auto [state, candidate] = prepared();
    state.gas_cells.internal_energy_code[3] *= 2.0;
    CHUI_REQUIRE(publicationTerminates(state, candidate));
  }
  {
    auto [state, candidate] = prepared();
    state.radiation.energy_density_comoving[0] *= 2.0;
    CHUI_REQUIRE(publicationTerminates(state, candidate));
  }
}

// Order C5: a cell fed steadily for many recombination times must end in the
// case B equilibrium of the joint solve: the photons absorbed per interval pay
// for recombinations minus collisional ionizations (Hui & Gnedin 1997 case B
// fit, printed in their appendix A; collisional rates of the chemistry
// authority).
void testSteadySourceReachesCaseBEquilibrium() {
  core::SimulationState state = makeState();
  r::RadiationRuntimeSettings s = settings(1.0);
  s.joint_recombination = true;
  s.config.max_subcycles = 1000000U;
  s.config.max_retries = 16U;
  const r::RadiationRuntime rt(s);
  r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.5;  // several recombination times per interval
  for (std::uint32_t c = 0; c < 8U; ++c) in.sources.push_back({0U, c, 0U, 2.0});
  r::RadiationIntervalReport rep;
  for (std::uint64_t n = 1U; n <= 60U; ++n) {
    in.interval_index = n;
    rep = rt.advanceInterval(state, in);
  }
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  const double l = s.coupling.length_cm_per_code;
  double balance = 0.0;  // net recombinations per second in the box
  double t_first = 0.0;
  for (std::uint32_t row = 0; row < 8U; ++row) {
    auto n = [&](ph::ChemicalSpecies sp) {
      return state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(sp)), row) /
             ph::compositionGasMass(state.gas_composition, row) * state.gas_cells.density_code[row] *
             s.coupling.density_cgs_per_code / (ph::chemicalSpeciesInfo(sp).mass_amu * ph::k_amu_g);
    };
    using Sp = ph::ChemicalSpecies;
    using Sp = ph::ChemicalSpecies;
    // The temperature the solve used: thermal energy over all particles.
    const double n_e = n(Sp::kHII) + n(Sp::kHeII) + 2.0 * n(Sp::kHeIII);
    const double particles = n(Sp::kHI) + n(Sp::kHII) + n(Sp::kHeI) + n(Sp::kHeII) + n(Sp::kHeIII) + n_e;
    const double t = (2.0 / 3.0) * state.gas_cells.density_code[row] * state.gas_cells.internal_energy_code[row] *
                     s.coupling.energy_density_cgs_per_code / (ph::k_boltzmann_erg_per_k * particles);
    t_first = row == 0U ? t : t_first;
    const double lambda = 2.0 * 157807.0 / t;
    const double alpha_b = 2.753e-14 * std::pow(lambda, 1.5) * std::pow(1.0 + std::pow(lambda / 2.740, 0.407), -2.242);
    const double ne = n(Sp::kHII) + n(Sp::kHeII) + 2.0 * n(Sp::kHeIII);
    balance += (alpha_b * ne * n(Sp::kHII) - ph::rates::collisionalIonizationHI(t) * ne * n(Sp::kHI)) * 0.125 * l * l * l;
    // Helium takes part of the photons too; count its net recombinations.
    const double lambda_he = 2.0 * 285335.0 / t;
    const double alpha_he = 1.26e-14 * std::pow(lambda_he, 0.750) + ph::rates::dielectronicHeII(t);
    balance += (alpha_he * ne * n(Sp::kHeII) - ph::rates::collisionalIonizationHeI(t) * ne * n(Sp::kHeI)) * 0.125 * l * l * l;
  }
  const double rate = rep.photons_absorbed_count / (in.dt_proper_code * s.coupling.time_s_per_code);
  CHUI_REQUIRE(rate > 0.0);
  std::fprintf(stderr, "steady source: net recombinations %.6e /s, photons absorbed %.6e /s, T %.1f K\n", balance, rate, t_first);
  CHUI_REQUIRE(std::abs(balance - rate) <= 0.02 * rate);
}

// Order C5: ionization front of a central source in uniform neutral hydrogen
// (case B, on the spot): the ionized volume follows
// V(t) = Q / (alpha_B n_H) / n_H x (1 - exp(-t alpha_B n_H)).
void testStromgrenFront() {
  constexpr std::uint32_t k_n = 12U;
  constexpr std::uint32_t k_cells = k_n * k_n * k_n;
  r::RadiationRuntimeSettings s = settings(1.0);
  s.joint_recombination = true;
  s.config.max_subcycles = 1000000U;
  s.config.max_retries = 16U;
  s.coupling.relative_tolerance = 1.0e-10;
  const double l = s.coupling.length_cm_per_code;
  s.coupling.c_code = 2.99792458e10 * s.coupling.time_s_per_code / l;
  s.coupling.c_hat_code = 0.01 * s.coupling.c_code;
  s.transport.c_hat_code = s.coupling.c_hat_code;
  constexpr double k_density_code = 0.22;

  core::SimulationState state;
  state.resizeCells(k_cells);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U, .morton_key = 1U,
                                  .origin_comov = {0.0, 0.0, 0.0}, .extent_comov = {1.0, 1.0, 1.0},
                                  .cell_dims = {k_n, k_n, k_n}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = k_cells;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  const double dx = 1.0 / k_n;
  for (std::uint32_t row = 0; row < k_cells; ++row) {
    state.cells.center_x_comoving[row] = (row % k_n + 0.5) * dx;
    state.cells.center_y_comoving[row] = ((row / k_n) % k_n + 0.5) * dx;
    state.cells.center_z_comoving[row] = (row / (k_n * k_n) + 0.5) * dx;
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = k_density_code * dx * dx * dx;
    state.gas_cells.gas_cell_id[row] = 100U + row;
    state.gas_cells.density_code[row] = k_density_code;
    state.gas_cells.internal_energy_code[row] = 1.0e-3;
    state.gas_cells.temperature_code[row] = 100.0;
    state.gas_cells.pressure_code[row] = (2.0 / 3.0) * k_density_code * 1.0e-3;
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + row, .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  ph::enableGasComposition(state, ph::CompositionLayout::make({.network = ph::CompositionNetworkKind::kHybridLight}),
                           {});
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  const std::size_t h_lane = layout.elementLane(ph::ChemicalElement::kH);
  const std::size_t hi_lane = layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHI));
  const std::size_t hii_lane = layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHII));
  for (std::uint32_t row = 0; row < k_cells; ++row) {
    const double h = state.gas_composition.value(h_lane, row);
    for (std::size_t sp = 0; sp < ph::k_hybrid_species_count; ++sp) {
      state.gas_composition.setValue(layout.speciesLane(sp), row, 0.0);
    }
    state.gas_composition.setValue(hi_lane, row, h);
    state.gas_composition.setValue(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHeI)), row,
                                   state.gas_composition.value(layout.elementLane(ph::ChemicalElement::kHe), row));
  }
  const r::RadiationRuntime rt(s);
  r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);

  const double n_h = state.gas_composition.value(h_lane, 0U) / ph::compositionGasMass(state.gas_composition, 0U) *
                     k_density_code * s.coupling.density_cgs_per_code /
                     (ph::chemicalSpeciesInfo(ph::ChemicalSpecies::kHI).mass_amu * ph::k_amu_g);
  const double cell_cm3 = std::pow(dx * l, 3.0);
  const double eps = s.spectrum.groups[0].mean_photon_energy_ev * r::k_ev_erg;
  constexpr double k_q = 5.0e48;  // ionizing photons per second
  // Eight cells around the box center share the source; only the hydrogen group.
  const double luminosity = k_q * eps * s.coupling.time_s_per_code /
                            (8.0 * cell_cm3 * s.coupling.energy_density_cgs_per_code);
  r::RadiationIntervalInputs in;
  for (std::uint32_t k = k_n / 2U - 1U; k <= k_n / 2U; ++k) {
    for (std::uint32_t j = k_n / 2U - 1U; j <= k_n / 2U; ++j) {
      for (std::uint32_t i = k_n / 2U - 1U; i <= k_n / 2U; ++i) in.sources.push_back({0U, i + k_n * (j + k_n * k), 0U, luminosity});
    }
  }
  in.dt_proper_code = 0.6;  // Myr; t_rec is about 1.2 Myr
  double t_s = 0.0;
  for (std::uint64_t step = 1U; step <= 4U; ++step) {
    in.interval_index = step;
    rt.advanceInterval(state, in);
    t_s += in.dt_proper_code * s.coupling.time_s_per_code;
    double volume = 0.0;
    double t_volume = 0.0;  // volume-weighted temperature of the ionized gas
    for (std::uint32_t row = 0; row < k_cells; ++row) {
      const double hi = state.gas_composition.value(hi_lane, row);
      const double hii = state.gas_composition.value(hii_lane, row);
      const double x = hii / (hi + hii);
      const double particles = n_h * (1.0 + x) / 1.0;
      const double t = (2.0 / 3.0) * k_density_code * state.gas_cells.internal_energy_code[row] *
                       s.coupling.energy_density_cgs_per_code / (ph::k_boltzmann_erg_per_k * particles * 1.0795);
      volume += x * cell_cm3;
      t_volume += x * cell_cm3 * t;
    }
    const double t_ion = t_volume / volume;
    const double alpha_b = ph::rates::recombinationHIICaseBFerland1992(t_ion);
    const double expected = k_q / (alpha_b * n_h * n_h) * (1.0 - std::exp(-t_s * alpha_b * n_h));
    std::fprintf(stderr, "stromgren: t %.3e s, T %.0f K, R %.4f, expected R %.4f (box units)\n", t_s, t_ion,
                 std::cbrt(volume * 3.0 / (4.0 * 3.141592653589793)) / l,
                 std::cbrt(expected * 3.0 / (4.0 * 3.141592653589793)) / l);
    CHUI_REQUIRE(std::abs(std::cbrt(volume / expected) - 1.0) <= 0.05);
  }
}

// Order C5: the UV background is not transported; the joint solve applies it,
// its ionizations enter the species ledger and its energy the energy ledger
// (both gated inside advanceInterval), and the steady state balances
// recombinations against background plus collisional ionizations.
void testUvBackgroundInJointSolve() {
  core::SimulationState state = makeState();
  r::RadiationRuntimeSettings s = settings(1.0);
  s.joint_recombination = true;
  s.config.max_retries = 16U;
  const r::RadiationRuntime rt(s);
  r::allocateRadiationState(state, s.spectrum, 1.0, 1.0, 0U);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.5;
  in.background = {1.0e-12, 6.0e-13, 2.0e-15, 4.0e-24, 5.0e-24, 3.0e-26};
  r::RadiationIntervalReport rep;
  for (std::uint64_t n = 1U; n <= 40U; ++n) {
    in.interval_index = n;
    rep = rt.advanceInterval(state, in);
    if (n == 1U) {
      CHUI_REQUIRE(rep.photo_background_ionizations_count > 0.0);
      CHUI_REQUIRE(rep.photo_background_energy_erg > 0.0);
    }
  }
  CHUI_REQUIRE(rep.photons_absorbed_count == 0.0);
  const double ionized = rep.photo_background_ionizations_count + rep.photo_collisional_ionizations_count;
  CHUI_REQUIRE(std::abs(rep.photo_recombinations_count / ionized - 1.0) <= 0.02);
  const auto layout = ph::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  const double hi = state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHI)), 0U);
  const double hii =
      state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(ph::ChemicalSpecies::kHII)), 0U);
  CHUI_REQUIRE(hii > 0.5 * (hi + hii));  // neutral gas was ionized by the background alone
}

}  // namespace

int main() {
  testStromgrenFront();
  testUvBackgroundInJointSolve();
  testSteadySourceReachesCaseBEquilibrium();
  testStaleCandidateIsNeverPublished();
  testRowOrderIndependence();
  testFaintLightAccumulates();
  testStrongLightToFullIonization();
  testRemainderIsAdmitted();
  testJointRecombinationLedger();
  testPhotochemistryEnergyClosure();
  testJointRecombinationRetry();
  testJointStiffIntervals();
  testJointSolveManyCells();
  testHeIIIRecombinationCoolingIsHydrogenic();
  testEnergyClosureOverManySubsteps();
  testCoupledIntervalsAndChronology(1.0);
  testCoupledIntervalsAndChronology(0.1);
  testGreyPathHasNoPhotoExchange();
  return 0;
}

// C14: jet material tracer. A conserved lane in the gas composition sidecar,
// filled by the AGN jet deposit:
//  * momentum_entrainment jets add no mass, so the gas they push counts fully
//    as jet material (owner, 31 December 2026);
//  * mass_loaded_disk jets count the injected mass only.
#include "../support/test_require.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/agn/agn_injection.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"

namespace p = cosmosim::physics;
namespace c = cosmosim::core;

namespace {

constexpr std::uint32_t k_n = 8U;
constexpr double k_extent = 4.0;  // kpc (code length)

c::SimulationState makeState() {
  c::SimulationState s;
  const std::size_t cells = static_cast<std::size_t>(k_n) * k_n * k_n;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.level[0] = 0;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = static_cast<std::uint32_t>(cells);
  s.patches.parent_patch_id[0] = 0U;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = k_extent;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = k_n;
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(cells);
  const double dx = k_extent / k_n;
  for (std::uint32_t k = 0; k < k_n; ++k)
    for (std::uint32_t j = 0; j < k_n; ++j)
      for (std::uint32_t i = 0; i < k_n; ++i) {
        const std::size_t r = i + k_n * (j + k_n * k);
        s.cells.center_x_comoving[r] = (i + 0.5) * dx;
        s.cells.center_y_comoving[r] = (j + 0.5) * dx;
        s.cells.center_z_comoving[r] = (k + 0.5) * dx;
        s.cells.mass_code[r] = 1.0e7;
        s.cells.patch_index[r] = 0U;
        s.gas_cells.density_code[r] = 1.0e7 / (dx * dx * dx);
        s.gas_cells.internal_energy_code[r] = 1.0e4;     // (km/s)^2
        s.gas_cells.temperature_code[r] = 1.0e6;          // hot: Bondi phase
        s.gas_cells.sound_speed_code[r] = 1.0e2;
        s.gas_cells.velocity_x_peculiar[r] = 10.0;
        s.gas_cells.gas_cell_id[r] = 1U + r;
      }
  std::vector<c::GasCellIdentityRecord> ids(cells);
  for (std::uint32_t r = 0; r < cells; ++r) {
    ids[r].gas_cell_id = 1U + r;
    ids[r].local_cell_row = r;
    ids[r].owning_patch_id = 1U;
  }
  s.gas_cell_identity.assign(std::move(ids));
  s.synchronizeGasCellIdentityCompatibilityMirrors();
  s.resizeParticles(1);
  s.particles.position_x_comoving[0] = s.particles.position_y_comoving[0] = s.particles.position_z_comoving[0] = 2.0;
  s.particles.mass_code[0] = 1.0e7;
  s.particle_sidecar.particle_id[0] = 99U;
  s.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  s.black_holes.resize(1);
  s.black_holes.particle_index[0] = 0U;
  s.black_holes.subgrid_mass_code[0] = 1.0e7;
  s.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 1U;
  s.rebuildSpeciesIndex();
  return s;
}

p::CompositionLayout tracedLayout() {
  return p::CompositionLayout::make({.network = p::CompositionNetworkKind::kElementsOnly, .jet_tracer = true});
}

// The lane is appended; without it the manifest (name, signature) is unchanged.
void testLayout() {
  const auto plain = p::CompositionLayout::make({});
  const auto traced = tracedLayout();
  CHUI_REQUIRE(plain.descriptor().jet_tracer_lane == c::GasCompositionLayoutDescriptor::k_no_lane);
  CHUI_REQUIRE(plain.descriptor().layout_name == "chui_elements11");
  CHUI_REQUIRE(traced.descriptor().lane_count == plain.descriptor().lane_count + 1U);
  CHUI_REQUIRE(traced.descriptor().jet_tracer_lane == plain.descriptor().lane_count);
  CHUI_REQUIRE(traced.descriptor().layout_signature != plain.descriptor().layout_signature);
  CHUI_REQUIRE(p::CompositionLayout::fromDescriptor(traced.descriptor()).descriptor() == traced.descriptor());
}

struct Setup {
  c::SimulationState state = makeState();
  c::UnitSystem units = c::makeUnitSystem("kpc", "msun", "km_s");
  p::AgnInjectionContext ctx;
  p::LocalBhSupportExchange exchange;
};

// One black hole with a jet budget; its axis is +z.
void arm(Setup& s, double jet_energy, double jet_mass) {
  s.state = makeState();
  p::enableGasComposition(s.state, tracedLayout(), {});
  p::BlackHoleEngineRecord rec{};
  rec.horizon_mass_code = 1.0e7;
  rec.pending_jet_energy_code = jet_energy;
  rec.pending_wind_mass_code = jet_mass;
  for (std::size_t e = 0; e < p::k_chemical_element_count; ++e) {
    rec.pending_wind_element_mass_code[e] = jet_mass * p::solarElementMassFractions()[e];
  }
  rec.pending_wind_metal_mass_code = jet_mass * p::solarMetalMassFraction();
  rec.disk_angular_momentum_code = {0.0, 0.0, 1.0};
  rec.last_kernel_radius_proper_code = 1.5;
  rec.flags = p::kBhFlagInitialized;
  s.state.particles.mass_code[0] = rec.dynamicalMassCode();
  p::BlackHoleEngineStore store(s.state);
  store.put(99U, rec);
  store.store(s.state);
  s.ctx.frame = p::ProperFrameContext::isolated(s.units);
  s.ctx.time_end_code = 1.0e-3;
  s.ctx.interval_index = 1U;
  s.ctx.box = p::PeriodicBox{{k_extent, k_extent, k_extent}, true};
}

double tracer(const c::SimulationState& s, std::size_t row) {
  return s.gas_composition.value(s.gas_composition.descriptor().jet_tracer_lane, row);
}

void testEntrainmentJetTagsPushedGas() {
  Setup s;
  arm(s, 1.0e9, 0.0);
  c::AgnFeedbackConfig agn;
  agn.model = c::AgnFeedbackModelConfig::kChannelsV1;
  agn.jet_half_opening_deg = 40.0;  // this coarse grid has no cell centre within 15 degrees
  agn.jet_efficiency = 0.01;
  agn.jet_model = c::AgnJetModelConfig::kMomentumEntrainment;
  const auto report = p::AgnFeedbackInjector(agn).apply(s.state, s.ctx, s.exchange);
  CHUI_REQUIRE(report.jet_budget_injected_code > 0.0);
  std::size_t pushed = 0U;
  for (std::size_t r = 0; r < s.state.cells.size(); ++r) {
    const bool moved = s.state.gas_cells.velocity_z_peculiar[r] != 0.0 ||
        s.state.gas_cells.velocity_y_peculiar[r] != 0.0 || s.state.gas_cells.velocity_x_peculiar[r] != 10.0;
    const double mass = s.state.cells.mass_code[r];
    CHUI_REQUIRE(mass == 1.0e7);  // entrainment adds no mass
    CHUI_REQUIRE(tracer(s.state, r) == (moved ? mass : 0.0));
    pushed += moved ? 1U : 0U;
  }
  CHUI_REQUIRE(pushed > 0U && pushed < s.state.cells.size());
  // History: all tagged cells are above the cutoff and belong to the one hole.
  const double cell_volume = std::pow(k_extent / k_n, 3);
  double farthest = 0.0;
  for (std::size_t r = 0; r < s.state.cells.size(); ++r) {
    if (tracer(s.state, r) == 0.0) continue;
    farthest = std::max(farthest, std::hypot(s.state.cells.center_x_comoving[r] - 2.0,
        s.state.cells.center_y_comoving[r] - 2.0, s.state.cells.center_z_comoving[r] - 2.0));
  }
  CHUI_REQUIRE(report.source_history.size() == 1U);
  const auto& h = report.source_history.front();
  CHUI_REQUIRE(std::abs(h.jet_tracer_mass_code - 1.0e7 * pushed) <= 1.0e-12 * h.jet_tracer_mass_code);
  CHUI_REQUIRE(std::abs(h.jet_tracer_volume_code - cell_volume * pushed) <= 1.0e-12 * h.jet_tracer_volume_code);
  CHUI_REQUIRE(std::abs(h.jet_tracer_radius_code - farthest) <= 1.0e-12 * farthest);

  // A second push of the same gas keeps it at 1, never above.
  p::BlackHoleEngineStore store(s.state);
  auto rec = store.get(99U);
  rec.pending_jet_energy_code = 1.0e9;
  store.put(99U, rec);
  store.store(s.state);
  s.ctx.interval_index = 2U;
  (void)p::AgnFeedbackInjector(agn).apply(s.state, s.ctx, s.exchange);
  for (std::size_t r = 0; r < s.state.cells.size(); ++r) {
    CHUI_REQUIRE(tracer(s.state, r) <= s.state.cells.mass_code[r]);
  }
}

void testMassLoadedJetCountsInjectedMass() {
  Setup s;
  arm(s, 1.0e9, 1.0e5);
  c::AgnFeedbackConfig agn;
  agn.model = c::AgnFeedbackModelConfig::kChannelsV1;
  agn.jet_half_opening_deg = 40.0;  // this coarse grid has no cell centre within 15 degrees
  agn.jet_model = c::AgnJetModelConfig::kMassLoadedDisk;
  agn.jet_velocity_km_s = 1.0e4;
  const auto report = p::AgnFeedbackInjector(agn).apply(s.state, s.ctx, s.exchange);
  CHUI_REQUIRE(report.jet_mass_injected_code > 0.0);
  double total = 0.0;
  for (std::size_t r = 0; r < s.state.cells.size(); ++r) {
    const double gained = s.state.cells.mass_code[r] - 1.0e7;
    CHUI_REQUIRE(std::abs(tracer(s.state, r) - gained) <= 1.0e-11 * s.state.cells.mass_code[r]);
    total += tracer(s.state, r);
  }
  CHUI_REQUIRE(std::abs(total - report.jet_mass_injected_code) <= 1.0e-12 * report.jet_mass_injected_code);
}

// Two holes and nothing to release: cells go to the nearer hole across the
// periodic face, and a cell below 1% adds mass but no volume or radius.
void testHistorySplitsByNearestHole() {
  Setup s;
  arm(s, 0.0, 0.0);
  s.state.resizeParticles(2);
  s.state.black_holes.resize(2);
  for (std::size_t i = 0; i < 2; ++i) {
    s.state.particles.position_x_comoving[i] = i == 0U ? 0.5 : 2.5;
    s.state.particles.position_y_comoving[i] = s.state.particles.position_z_comoving[i] = 0.25;
    s.state.particles.mass_code[i] = 1.0e7;
    s.state.particle_sidecar.particle_id[i] = 99U + i;
    s.state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
    s.state.black_holes.particle_index[i] = static_cast<std::uint32_t>(i);
    s.state.black_holes.subgrid_mass_code[i] = 1.0e7;
  }
  s.state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 2U;
  s.state.rebuildSpeciesIndex();
  {
    p::BlackHoleEngineStore store(s.state);
    const p::BlackHoleEngineRecord rec = store.get(99U);
    store.put(100U, rec);
    store.store(s.state);
    s.state.particles.mass_code[0] = s.state.particles.mass_code[1] = rec.dynamicalMassCode();
  }
  const std::uint32_t lane = s.state.gas_composition.descriptor().jet_tracer_lane;
  // Row index = i on the first x line (centres at 0.25 + 0.5 i).
  s.state.gas_composition.setValue(lane, 7U, 2.0e6);  // x = 3.75: 0.75 from hole 99 across the face
  s.state.gas_composition.setValue(lane, 5U, 5.0e6);  // x = 2.75: hole 100
  s.state.gas_composition.setValue(lane, 3U, 1.0e4);  // x = 1.75: hole 100, 0.1%
  c::AgnFeedbackConfig agn;
  agn.model = c::AgnFeedbackModelConfig::kChannelsV1;
  const auto report = p::AgnFeedbackInjector(agn).apply(s.state, s.ctx, s.exchange);
  CHUI_REQUIRE(report.source_history.size() == 2U);
  const auto& a = report.source_history[0];
  const auto& b = report.source_history[1];
  const double cell_volume = std::pow(k_extent / k_n, 3);
  CHUI_REQUIRE(a.bh_id == 99U && a.jet_tracer_mass_code == 2.0e6);
  CHUI_REQUIRE(a.jet_tracer_volume_code == cell_volume);
  CHUI_REQUIRE(std::abs(a.jet_tracer_radius_code - 0.75) <= 1.0e-12);
  CHUI_REQUIRE(b.bh_id == 100U && b.jet_tracer_mass_code == 5.0e6 + 1.0e4);
  CHUI_REQUIRE(b.jet_tracer_volume_code == cell_volume);
  CHUI_REQUIRE(std::abs(b.jet_tracer_radius_code - 0.25) <= 1.0e-12);
}

// Adaptive sparse chemistry: a momentum jet adds no element mass, so it must
// commit with the tracer off (review of PR 350) and with it on.
void testMomentumJetWithSparseChemistry() {
  for (const bool traced : {false, true}) {
    Setup s;
    arm(s, 1.0e9, 0.0);
    s.state.gas_composition.clear();
    p::enableGasComposition(s.state, p::CompositionLayout::make(
        {.network = p::CompositionNetworkKind::kDetailedCarbonOxygen,
         .adaptive_sparse_detailed = true, .jet_tracer = traced}), {});
    CHUI_REQUIRE(s.state.gas_composition.sparseStorageEnabled());
    c::AgnFeedbackConfig agn;
    agn.model = c::AgnFeedbackModelConfig::kChannelsV1;
    agn.jet_half_opening_deg = 40.0;
    agn.jet_efficiency = 0.01;
    const auto report = p::AgnFeedbackInjector(agn).apply(s.state, s.ctx, s.exchange);
    CHUI_REQUIRE(report.jet_budget_injected_code > 0.0);
    CHUI_REQUIRE((report.source_history.front().jet_tracer_mass_code > 0.0) == traced);
  }
}

// The deck key: off leaves the normalized text unchanged; on selects the lane.
void testDeckKey() {
  const std::string base = "schema_version = 1\n[mode]\nmode = isolated_galaxy\n[physics]\n"
      "enable_black_hole_agn = true\nbh_engine_model = reference_v1\nbh_supply_model = bondi\n"
      "bh_kernel_radius_min_kpc_phys = 0.1\nbh_kernel_radius_max_kpc_phys = 1.0\n"
      "bh_kernel_target_gas_mass_code = 1.0e-3\nbh_disk_viscous_time_years = 1.0e6\n"
      "agn_feedback_model = channels_v1\nagn_jet_efficiency = 0.01\n"
      "thermochemistry_backend = equilibrium_primordial\nmetal_species_mode = core_elements\n"
      "thermochemistry_allow_unqualified_rates = true\nuv_background_model = none\n[numerics]\ntreepm_enable_window_deconvolution = false\n";
  const auto off = c::loadFrozenConfigFromString(base, "jet_tracer_off");
  CHUI_REQUIRE(off.normalized_text.find("agn_jet_tracer") == std::string::npos);
  CHUI_REQUIRE(p::compositionLayoutRequestFromConfig(off.config.physics).jet_tracer == false);
  const auto on = c::loadFrozenConfigFromString(base + "[physics]\nagn_jet_tracer = true\n", "jet_tracer_on");
  CHUI_REQUIRE(on.normalized_text.find("agn_jet_tracer = true") != std::string::npos);
  CHUI_REQUIRE(p::compositionLayoutRequestFromConfig(on.config.physics).jet_tracer == true);
}

}  // namespace

int main() {
  testLayout();
  testEntrainmentJetTagsPushedGas();
  testMassLoadedJetCountsInjectedMass();
  testHistorySplitsByNearestHole();
  testMomentumJetWithSparseChemistry();
  testDeckKey();
  return 0;
}

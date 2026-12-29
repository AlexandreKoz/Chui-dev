// Order C12 (RBA-K14): stellar and AGN spectral source tables.
// Every spectrum and table in this file is TEST-ONLY and synthetic.
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_sources.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"
#include "cosmosim/radiation/radiation_stellar_sources.hpp"

namespace c = cosmosim::core;
namespace p = cosmosim::physics;
namespace r = cosmosim::radiation;

namespace {

// A table spectrum that also emits below 13.6 eV and above the top edge may
// only put its in-band part into the radiation groups (RT companion / AGN
// specification: the spectrum integrates to 1 over ALL frequencies).
void testAgnGroupFractionsAreOfTheWholeSpectrum() {
  r::TabulatedSpectrum table;
  table.schema = "chui_agn_sed_table_v1";
  table.energy_ev = {1.0, 1000.0};
  table.l_nu = {1.0, 1.0};
  r::SpectralShape shape;
  shape.kind = r::SpectralShapeKind::kTable;
  shape.table = &table;
  const auto def = r::buildRadiationSpectralDefinition("ionizing3", 100.0, shape);
  const auto f = r::radiationGroupLuminosityFractions(def, shape);
  CHUI_REQUIRE(f.size() == 3U);
  const std::array<double, 4> edge{13.598434, 24.587389, 54.417765, 100.0};
  for (std::size_t g = 0; g < 3U; ++g) {
    CHUI_REQUIRE(std::abs(f[g] - (edge[g + 1U] - edge[g]) / 999.0) <= 1.0e-12);
  }
}

// Owner setting (2026-12-29): stars below Z = 1e-5 (including Z = 0) use the
// Z = 1e-5 values.
void testStellarMetallicityFloor() {
  r::SpectralShape flat;
  const auto def = r::buildRadiationSpectralDefinition("ionizing3", 100.0, flat);
  r::StellarLuminosityTable t;
  t.group_edges_ev = def.edges_ev;
  t.age_yr = {0.0, 2.0e10};
  t.metallicity = {1.0e-5, 0.02};
  // L: 4e33 at the floor, 1e33 at Z = 0.02, so a clamp to the wrong row shows.
  for (int age = 0; age < 2; ++age) {
    for (const double l : {4.0e33, 1.0e33}) {
      for (int g = 0; g < 3; ++g) {
        t.l_erg_s_per_msun.push_back(l);
        t.q_photons_s_per_msun.push_back(1.0e44);
      }
    }
  }
  c::SimulationState s;
  s.resizeParticles(2);
  s.star_particles.resize(2);
  for (std::uint32_t i = 0; i < 2U; ++i) {
    s.particles.position_x_comoving[i] = s.particles.position_y_comoving[i] = s.particles.position_z_comoving[i] = 1.0;
    s.star_particles.particle_index[i] = i;
    s.star_particles.formation_scale_factor[i] = 0.1;
    s.star_particles.birth_mass_code[i] = 1.0;
  }
  s.star_particles.metallicity_mass_fraction[0] = 0.0;
  s.star_particles.metallicity_mass_fraction[1] = 1.0e-5;
  r::allocateRadiationState(s, def, 1.0, 1.0, 0U);
  const c::LambdaCdmBackground background;
  r::StellarSourceInputs in;
  in.background = &background;
  in.units = c::makeUnitSystem("kpc", "msun", "km_s");
  in.scale_factor_begin = 0.2;
  in.scale_factor_end = 0.201;
  in.dt_proper_code = 1.0;
  std::vector<r::StellarEmissionRequest> requests;
  const auto report = r::buildStellarEmissionRequests(s, t, def, in, requests);
  CHUI_REQUIRE(requests.size() == 2U);
  for (std::size_t g = 0; g < 3U; ++g) {
    CHUI_REQUIRE(requests[0].group_energy_code[g] == requests[1].group_energy_code[g]);
    CHUI_REQUIRE(requests[0].group_energy_code[g] > 0.0);
  }
  CHUI_REQUIRE(report.sources == 2U);
  CHUI_REQUIRE(report.metallicity_floored == 1U);  // Z = 0 only; Z = 1e-5 is on the grid
}

// A black hole's whole quote is debited; only the in-band share is delivered to
// the groups, the rest is receipted as escaped radiation.
void testAgnReceiptSplitsDeliveredAndEscaped() {
  c::SimulationState s;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = 512U;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = 4.0;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = 8U;
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(512U);
  for (std::uint32_t row = 0; row < 512U; ++row) {
    s.cells.center_x_comoving[row] = (row % 8U + 0.5) * 0.5;
    s.cells.center_y_comoving[row] = (row / 8U % 8U + 0.5) * 0.5;
    s.cells.center_z_comoving[row] = (row / 64U + 0.5) * 0.5;
    s.cells.mass_code[row] = 0.125;
    s.gas_cells.density_code[row] = 1.0;
    s.gas_cells.internal_energy_code[row] = 1.0;
    s.gas_cells.temperature_code[row] = 1.0;
    s.gas_cells.gas_cell_id[row] = 1U + row;
  }
  s.resizeParticles(1);
  s.particles.position_x_comoving[0] = s.particles.position_y_comoving[0] = s.particles.position_z_comoving[0] = 2.0;
  s.particles.mass_code[0] = 1.0;
  s.particle_sidecar.particle_id[0] = 99U;
  s.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  s.black_holes.resize(1);
  s.black_holes.particle_index[0] = 0U;
  s.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kBlackHole)] = 1U;
  s.rebuildSpeciesIndex();
  {
    p::BlackHoleEngineStore store;
    p::BlackHoleEngineRecord rec{};
    rec.horizon_mass_code = 1.0;
    rec.pending_radiation_energy_code = 8.0;
    rec.last_kernel_radius_proper_code = 1.2;
    store.put(99U, rec);
    store.store(s);
  }
  r::SpectralShape flat;
  const auto spectrum = r::buildRadiationSpectralDefinition("ionizing3", 100.0, flat);
  r::allocateRadiationState(s, spectrum, 1.0, 1.0, 0U);
  const std::vector<double> frac{0.125, 0.0625, 0.0625};
  const auto frame = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  p::PeriodicBox box;
  box.extent = {4.0, 4.0, 4.0};
  box.periodic = true;
  p::LocalBhSupportExchange exchange;
  const auto plan = r::planAgnRadiationSources(s, frac, frame, box, 1U, exchange);
  std::vector<r::RadiationSourceDeposit> deposits;
  deposits.reserve(plan.local_deposit_count);
  (void)r::fillAgnRadiationSources(s, plan, frac, frame, box, 0.5, exchange, deposits);
  double deposited = 0.0;
  for (const auto& d : deposits) deposited += d.comoving_energy_rate * 0.125 * 0.5;
  CHUI_REQUIRE(std::abs(deposited - 2.0) <= 1.0e-12 * 2.0);
  const auto receipt = r::commitAgnRadiationReceipts(s, plan);
  const auto after = p::BlackHoleEngineStore(s).get(99U);
  CHUI_REQUIRE(receipt.debited_energy_code == 8.0 && receipt.escaped_energy_code == 6.0);
  CHUI_REQUIRE(after.pending_radiation_energy_code == 0.0);
  CHUI_REQUIRE(after.cumulative_rt_delivered_energy_code == 2.0);
  CHUI_REQUIRE(after.cumulative_escaped_radiation_energy_code == 6.0);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string which = argc > 1 ? argv[1] : "all";
  if (which == "all" || which == "fractions") testAgnGroupFractionsAreOfTheWholeSpectrum();
  if (which == "all" || which == "floor") testStellarMetallicityFloor();
  if (which == "all" || which == "receipt") testAgnReceiptSplitsDeliveredAndEscaped();
  std::puts("unit_rt_source_tables ok");
  return 0;
}

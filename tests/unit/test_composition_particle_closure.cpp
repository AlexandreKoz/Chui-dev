// Pass 19 (M07-09/M07-10): composition particle closure, bounded round-off
// normalization and the private stage-base composition accumulator.
//
//  * closure oracle: P and M_c of hybrid and detailed rows against an
//    independent per-particle count written from the species/element
//    definitions (one particle per nucleus or molecule plus its electrons),
//    including the C+/CO double-count regression (each C nucleus, O nucleus
//    and CO molecule counted exactly once);
//  * private delta: sample(row, delta) == sample of the applied state;
//  * T oracle: MhdPhysicalPropertyModel with the closure mu at several a;
//  * kinds: analytic constant, equilibrium_primordial refusal, legacy;
//  * undefined closure (no mass / no particles) is invalid, never defaulted;
//  * GasCompositionSidecar::normalizeRowWithinRoundoff: both directions,
//    dense and sparse lanes, rejection beyond the band without mutation;
//    scaleRow keeps its [0, 1] contract (1 + 2^-52 still throws);
//  * CompositionFluxAccumulator: stage-base donors (M^(1) = M^n + D_A
//    without a sidecar commit), accepted-mass strict validation, legacy
//    gain beyond the band ledgered instead of terminating.

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../support/test_require.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/baryonic_runtime_config.hpp"
#include "cosmosim/physics/composition_particle_closure.hpp"
#include "cosmosim/physics/composition_transport.hpp"

namespace {

namespace ph = cosmosim::physics;
namespace core = cosmosim::core;
using ph::ChemicalElement;
using ph::ChemicalSpecies;

bool close(double a, double b, double rel) {
  return std::abs(a - b) <= rel * std::max({std::abs(a), std::abs(b), 1.0e-300});
}

core::SimulationState makeState(std::size_t rows, const ph::CompositionLayout& layout) {
  core::SimulationState state;
  state.resizeCells(rows);
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < rows; ++row) {
    state.cells.mass_code[row] = 1.0;
    state.gas_cells.gas_cell_id[row] = 900U + row;
    state.gas_cells.density_code[row] = 1.0;
    records.push_back({.gas_cell_id = 900U + row, .parent_particle_id = std::nullopt,
                       .owning_patch_id = 1, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  ph::enableGasComposition(state, layout, {});
  return state;
}

core::PhysicsConfig physicsFor(core::ThermochemistryBackendMode backend) {
  core::PhysicsConfig physics{};
  physics.thermochemistry_backend = backend;
  return physics;
}

double speciesMass(ChemicalSpecies s) { return ph::chemicalSpeciesInfo(s).mass_amu; }
double elementMass(ChemicalElement e) { return ph::chemicalElementInfo(e).atomic_mass_amu; }

// Fill a row with H/He in species and the metal element lanes; returns the
// independent particle content (per amu) of the light species and metals.
struct RowOracle {
  double particles = 0.0;
  double mass = 0.0;
};
RowOracle fillLightRow(core::GasCompositionSidecar& sidecar, const ph::CompositionLayout& layout,
                       std::size_t row, double scale) {
  RowOracle o;
  // Light species masses (code units); every particle plus its free electrons.
  const struct { ChemicalSpecies s; double m; double particles_per_molecule; } light[] = {
      {ChemicalSpecies::kHI, 0.30, 1.0},   {ChemicalSpecies::kHII, 0.25, 2.0},
      {ChemicalSpecies::kHm, 1.0e-6, 0.0}, {ChemicalSpecies::kH2, 0.12, 1.0},
      {ChemicalSpecies::kH2p, 1.0e-5, 2.0}, {ChemicalSpecies::kHeI, 0.10, 1.0},
      {ChemicalSpecies::kHeII, 0.08, 2.0}, {ChemicalSpecies::kHeIII, 0.05, 3.0}};
  // H^- : one particle that HOLDS one extra electron -> 1 + (-1) = 0 net.
  double h_mass = 0.0;
  double he_mass = 0.0;
  for (const auto& entry : light) {
    const double m = scale * entry.m;
    sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(entry.s)), row, m);
    o.particles += entry.particles_per_molecule * m / speciesMass(entry.s);
    const auto& info = ph::chemicalSpeciesInfo(entry.s);
    (info.n_he > 0 ? he_mass : h_mass) += m;
  }
  sidecar.setValue(layout.elementLane(ChemicalElement::kH), row, h_mass);
  sidecar.setValue(layout.elementLane(ChemicalElement::kHe), row, he_mass);
  o.mass = h_mass + he_mass;
  for (std::size_t e = 2; e < ph::k_chemical_element_count; ++e) {
    const double m = scale * 1.0e-3 * static_cast<double>(e);
    const auto element = static_cast<ChemicalElement>(e);
    sidecar.setValue(layout.elementLane(element), row, m);
    o.particles += m / elementMass(element);  // one particle per metal nucleus
    o.mass += m;
  }
  return o;
}

void testHybridOracleAndDelta() {
  const core::PhysicsConfig physics = physicsFor(core::ThermochemistryBackendMode::kFixedHybrid);
  const ph::CompositionLayout layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(physics));
  core::SimulationState state = makeState(2, layout);
  auto& sidecar = state.gas_composition;
  const ph::CompositionParticleClosure closure = ph::CompositionParticleClosure::makeFromConfig(physics);
  CHUI_REQUIRE(closure.kind() == ph::CompositionParticleClosureKind::kStoredSpecies);
  CHUI_REQUIRE(closure.matchesLayout(sidecar.descriptor()));
  const RowOracle r0 = fillLightRow(sidecar, layout, 0, 1.0);
  const RowOracle r1 = fillLightRow(sidecar, layout, 1, 0.5);
  const ph::CompositionParticleSample s0 = closure.sample(sidecar, 0);
  CHUI_REQUIRE(s0.valid);
  CHUI_REQUIRE(close(s0.composition_mass_code, r0.mass, 1.0e-14));
  CHUI_REQUIRE(close(s0.particle_content_code, r0.particles, 1.0e-13));
  // mu is intensive: the half-scaled row has the same mu, and it is NOT the
  // arithmetic mean of anything (single closure per row).
  const ph::CompositionParticleSample s1 = closure.sample(sidecar, 1);
  CHUI_REQUIRE(close(s1.composition_mass_code / s1.particle_content_code,
                     r1.mass / r1.particles, 1.0e-13));
  CHUI_REQUIRE(close(s1.composition_mass_code / s1.particle_content_code,
                     s0.composition_mass_code / s0.particle_content_code, 1.0e-13));
  // Private delta (lanes x rows, row-major by lane): sample(row, delta) equals
  // the sample of the state with the delta applied; the sidecar is untouched.
  const std::size_t lanes = sidecar.laneCount();
  const std::size_t rows = sidecar.rowCount();
  std::vector<double> delta(lanes * rows, 0.0);
  const std::uint32_t hii = layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHII));
  const std::uint32_t hi = layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHI));
  delta[hii * rows + 0] = +0.1;  // ionize 0.1 of HI in row 0
  delta[hi * rows + 0] = -0.1;
  const ph::CompositionParticleSample private_sample = closure.sample(sidecar, 0, delta);
  CHUI_REQUIRE(sidecar.value(hii, 0) == 0.25);
  sidecar.addValue(hii, 0, 0.1);
  sidecar.addValue(hi, 0, -0.1);
  const ph::CompositionParticleSample applied = closure.sample(sidecar, 0);
  CHUI_REQUIRE(close(private_sample.particle_content_code, applied.particle_content_code, 1.0e-14));
  CHUI_REQUIRE(close(applied.particle_content_code - s0.particle_content_code,
                     0.1 / speciesMass(ChemicalSpecies::kHII) * 2.0 - 0.1 / speciesMass(ChemicalSpecies::kHI),
                     1.0e-10));
  // Wrong-size delta and empty rows are invalid (never a default mu).
  CHUI_REQUIRE(!closure.sample(sidecar, 0, std::vector<double>(3, 0.0)).valid);
  for (std::size_t l = 0; l < lanes; ++l) sidecar.setValue(l, 1, 0.0);
  CHUI_REQUIRE(!closure.sample(sidecar, 1).valid);
}

// NL97 detailed rows: C+ and CO. The physical particle count of carbon and
// oxygen is n_C+ (+ its electron) + n_C,neutral + n_CO + n_O,free; before
// pass 19 ThermochemistrySolver::particleDensity added n_C+ + n_CO on top of
// the element nuclei (double count).
void testDetailedCarbonOxygenNoDoubleCount() {
  const core::PhysicsConfig physics = physicsFor(core::ThermochemistryBackendMode::kFixedDetailed);
  const ph::CompositionLayout layout = ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(physics));
  core::SimulationState state = makeState(1, layout);
  auto& sidecar = state.gas_composition;
  const ph::CompositionParticleClosure closure = ph::CompositionParticleClosure::makeFromConfig(physics);
  CHUI_REQUIRE(closure.kind() == ph::CompositionParticleClosureKind::kStoredSpecies);
  const RowOracle light = fillLightRow(sidecar, layout, 0, 1.0);
  // Carbon: element lane holds ALL gas-phase C nuclei mass (incl. those in
  // C+ and CO); oxygen likewise. Choose explicit nuclei counts.
  const double a_c = elementMass(ChemicalElement::kC);
  const double a_o = elementMass(ChemicalElement::kO);
  const double n_c_total = 3.0e-4;   // nuclei per amu of mass unit
  const double n_o_total = 5.0e-4;
  const double n_cplus = 1.0e-4;
  const double n_co = 0.5e-4;
  sidecar.setValue(layout.elementLane(ChemicalElement::kC), 0, n_c_total * a_c);
  sidecar.setValue(layout.elementLane(ChemicalElement::kO), 0, n_o_total * a_o);
  sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kCII)), 0,
                   n_cplus * speciesMass(ChemicalSpecies::kCII));
  sidecar.setValue(layout.speciesLane(static_cast<std::size_t>(ChemicalSpecies::kCO)), 0,
                   n_co * speciesMass(ChemicalSpecies::kCO));
  // Independent count: replace the light-row C/O metal contribution by the
  // explicit molecule/ion census.
  const double old_c = 1.0e-3 * static_cast<double>(static_cast<int>(ChemicalElement::kC)) / a_c;
  const double old_o = 1.0e-3 * static_cast<double>(static_cast<int>(ChemicalElement::kO)) / a_o;
  const double census = (n_c_total - n_co) /* C nuclei not in CO, incl. C+ */ + n_cplus /* C+ electrons */ +
      (n_o_total - n_co) /* free O */ + n_co /* CO molecules */;
  const double expected = light.particles - old_c - old_o + census;
  const ph::CompositionParticleSample sample = closure.sample(sidecar, 0);
  CHUI_REQUIRE(sample.valid);
  CHUI_REQUIRE(close(sample.particle_content_code, expected, 1.0e-12));
  // The pre-pass-19 rule (species loop over C+ and CO in addition to the
  // nuclei) would exceed the census by n_C+ + n_CO particles.
  CHUI_REQUIRE(!close(sample.particle_content_code, expected + n_cplus + n_co, 1.0e-6));
}

void testKindsAndTemperature() {
  // Analytic reference: constant mu (0.59 amu), no lane closure needed.
  const auto analytic = ph::CompositionParticleClosure::makeFromConfig(
      physicsFor(core::ThermochemistryBackendMode::kAnalyticReference));
  CHUI_REQUIRE(analytic.kind() == ph::CompositionParticleClosureKind::kAnalyticConstant);
  CHUI_REQUIRE(analytic.constantMeanMolecularWeightAmu() == 0.59);
  // equilibrium_primordial: refused for temperature-dependent use.
  const auto equilibrium = ph::CompositionParticleClosure::makeFromConfig(
      physicsFor(core::ThermochemistryBackendMode::kEquilibriumPrimordial));
  CHUI_REQUIRE(equilibrium.kind() == ph::CompositionParticleClosureKind::kUnsupported);
  CHUI_REQUIRE(!equilibrium.refusal().empty());
  // Legacy cooling: no composition, Part-1 reference convention.
  const auto legacy = ph::CompositionParticleClosure::makeFromConfig(
      physicsFor(core::ThermochemistryBackendMode::kLegacyCooling));
  CHUI_REQUIRE(legacy.kind() == ph::CompositionParticleClosureKind::kReferenceNoComposition);
  // T = mu_amu m_u p_phys / (k_B rho_phys) with rho, p ~ a^-3 (comoving
  // inputs) at several scale factors, through the MHD property model.
  core::UnitSystem units{};
  units.length_unit = "cm";
  units.mass_unit = "g";
  units.velocity_unit = "cm/s";
  units.length_si_per_code = 1.0e-2;
  units.mass_si_per_code = 1.0e-3;
  units.velocity_si_per_code = 1.0e-2;
  cosmosim::mhd::MhdPhysicalPropertyModel model{};
  model.units = &units;
  model.mean_molecular_weight = 0.6;
  const double mu_amu = 1.23;
  const double mu_mp = mu_amu * 1.66053906660e-24 / 1.67262192369e-24;
  for (const double a : {1.0, 0.5, 0.125}) {
    const double rho_phys = 2.0e-3;
    const double p_phys = 3.0e-2;
    const double a3 = a * a * a;
    const auto props = model.evaluateWithMeanMolecularWeight(rho_phys * a3, p_phys * a3, 0.0, a, mu_mp);
    CHUI_REQUIRE(props.closure_valid);
    const double expected = mu_amu * 1.66053906660e-24 * p_phys / (1.380649e-16 * rho_phys);
    CHUI_REQUIRE(close(props.temperature_k, expected, 1.0e-12));
  }
  CHUI_REQUIRE(!model.evaluateWithMeanMolecularWeight(1.0, 1.0, 0.0, 1.0, std::numeric_limits<double>::quiet_NaN())
                    .closure_valid);
  CHUI_REQUIRE(!model.evaluateWithMeanMolecularWeight(1.0, 1.0, 0.0, 1.0, 0.0).closure_valid);
  // Legacy evaluate() is the model-mu special case, bit for bit.
  const auto legacy_props = model.evaluate(1.7, 0.4, 0.1, 0.8);
  const auto explicit_props = model.evaluateWithMeanMolecularWeight(1.7, 0.4, 0.1, 0.8, 0.6);
  CHUI_REQUIRE(legacy_props.temperature_k == explicit_props.temperature_k);
}

void testRoundoffNormalization() {
  const ph::CompositionLayout layout = ph::CompositionLayout::make(
      {.network = ph::CompositionNetworkKind::kHybridLight});
  core::SimulationState state = makeState(2, layout);
  auto& sidecar = state.gas_composition;
  const std::size_t lanes = sidecar.laneCount();
  for (std::size_t l = 0; l < lanes; ++l) sidecar.setValue(l, 0, 0.01 * static_cast<double>(l + 1));
  using Sidecar = core::GasCompositionSidecar;
  const double band = Sidecar::k_roundoff_normalization_band;
  CHUI_REQUIRE(band == ph::k_composition_normalization_band);
  CHUI_REQUIRE(Sidecar::roundoffNormalizationAdmissible(1.0 + 0.5 * band, band));
  CHUI_REQUIRE(Sidecar::roundoffNormalizationAdmissible(1.0 - 0.5 * band, band));
  CHUI_REQUIRE(!Sidecar::roundoffNormalizationAdmissible(1.0 + 2.0 * band, band));
  CHUI_REQUIRE(!Sidecar::roundoffNormalizationAdmissible(std::numeric_limits<double>::quiet_NaN(), band));
  CHUI_REQUIRE(!Sidecar::roundoffNormalizationAdmissible(0.0, band));
  CHUI_REQUIRE(!Sidecar::roundoffNormalizationAdmissible(-1.0, band));
  std::vector<double> before(lanes);
  for (std::size_t l = 0; l < lanes; ++l) before[l] = sidecar.value(l, 0);
  const double up = 1.0 + 0.5 * band;
  sidecar.normalizeRowWithinRoundoff(0, up, band);
  for (std::size_t l = 0; l < lanes; ++l) CHUI_REQUIRE(sidecar.value(l, 0) == before[l] * up);
  const double down = 1.0 / up;
  sidecar.normalizeRowWithinRoundoff(0, down, band);
  for (std::size_t l = 0; l < lanes; ++l) CHUI_REQUIRE(close(sidecar.value(l, 0), before[l], 1.0e-15));
  // Beyond the band: rejected, no mutation.
  std::vector<double> snapshot(lanes);
  for (std::size_t l = 0; l < lanes; ++l) snapshot[l] = sidecar.value(l, 0);
  bool rejected = false;
  try { sidecar.normalizeRowWithinRoundoff(0, 1.001, band); } catch (const std::invalid_argument&) { rejected = true; }
  CHUI_REQUIRE(rejected);
  rejected = false;
  try { sidecar.normalizeRowWithinRoundoff(7, 1.0, band); } catch (const std::out_of_range&) { rejected = true; }
  CHUI_REQUIRE(rejected);
  for (std::size_t l = 0; l < lanes; ++l) CHUI_REQUIRE(sidecar.value(l, 0) == snapshot[l]);
  // scaleRow keeps its withdrawal contract: the historical abort factor
  // (1 + 2^-52) is still refused by scaleRow itself.
  rejected = false;
  try { sidecar.scaleRow(0, 1.0000000000000002); } catch (const std::invalid_argument&) { rejected = true; }
  CHUI_REQUIRE(rejected);
  // Zero row: normalization is a no-op on zeros.
  for (std::size_t l = 0; l < lanes; ++l) sidecar.setValue(l, 1, 0.0);
  sidecar.normalizeRowWithinRoundoff(1, up, band);
  for (std::size_t l = 0; l < lanes; ++l) CHUI_REQUIRE(sidecar.value(l, 1) == 0.0);
}

// Two dense rows, one transfer row 0 -> row 1 of dm.
void testAccumulatorStageBaseAndLedger() {
  const ph::CompositionLayout layout = ph::CompositionLayout::make({});  // elements only
  core::SimulationState state = makeState(2, layout);
  auto& sidecar = state.gas_composition;
  const std::size_t lanes = sidecar.laneCount();
  const std::size_t rows = 2U;
  // Row 0: all hydrogen (mass 1); row 1: all helium (mass 1).
  for (std::size_t l = 0; l < lanes; ++l) {
    sidecar.setValue(l, 0, 0.0);
    sidecar.setValue(l, 1, 0.0);
  }
  const std::uint32_t h = layout.elementLane(ChemicalElement::kH);
  const std::uint32_t he = layout.elementLane(ChemicalElement::kHe);
  sidecar.setValue(h, 0, 1.0);
  sidecar.setValue(he, 1, 1.0);
  using Side = ph::CompositionFluxAccumulator::ResolvedSide;
  const double dm = 0.1;
  // Private stage-A state: row 0 becomes half helium (base delta), no commit.
  std::vector<double> base(lanes * rows, 0.0);
  base[h * rows + 0] = -0.5;
  base[he * rows + 0] = +0.5;
  ph::CompositionFluxAccumulator stage_b(state);
  stage_b.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, dm);
  stage_b.setStageBaseDelta(base);
  stage_b.prepareDeferred(state);
  // Donor fractions of M^(1): 0.5 H / 0.5 He (the sidecar alone says 1 H).
  // Validated as M^(1) + D_B (production adds +0.5 D_A and validates M^{n+1}).
  stage_b.addScaledDelta(base, 1.0);
  stage_b.setIntermediateCommit(true);  // validation only (no reconciliation)
  stage_b.validatePrepared(state);
  const auto delta = stage_b.preparedDelta();
  CHUI_REQUIRE(delta.size() == lanes * rows);
  CHUI_REQUIRE(close(delta[h * rows + 1], 0.5 * dm, 1.0e-14));
  CHUI_REQUIRE(close(delta[he * rows + 1], 0.5 * dm, 1.0e-14));
  CHUI_REQUIRE(close(delta[h * rows + 0], -0.5 - 0.5 * dm, 1.0e-14));
  CHUI_REQUIRE(close(delta[he * rows + 0], 0.5 - 0.5 * dm, 1.0e-14));
  CHUI_REQUIRE(sidecar.value(h, 0) == 1.0);  // nothing written
  // Strict final validation against the ACCEPTED mass (not cells.mass_code).
  ph::CompositionFluxAccumulator strict(state);
  strict.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, dm);
  strict.setStrictConservation(true);
  const std::vector<double> accepted{1.0 - dm, 1.0 + dm};
  strict.setAcceptedGasMass(accepted);
  strict.prepare(state);  // validates (strict) against accepted mass
  CHUI_REQUIRE(state.cells.mass_code[0] == 1.0);
  const ph::CompositionTransportCommitReport report = strict.commit(state);
  CHUI_REQUIRE(report.unreconciled_gain_rows == 0U);
  CHUI_REQUIRE(close(sidecar.value(h, 0), 1.0 - dm, 1.0e-14));
  CHUI_REQUIRE(close(sidecar.value(h, 1), dm, 1.0e-14));
  // Strict mode rejects an accepted mass inconsistent with the transport.
  ph::CompositionFluxAccumulator wrong(state);
  wrong.recordResolvedTransfer(Side{0U, 0U, true}, Side{1U, 0U, true}, dm);
  wrong.setStrictConservation(true);
  const std::vector<double> bad{1.0, 1.0};
  wrong.setAcceptedGasMass(bad);
  bool rejected = false;
  try { wrong.prepare(state); } catch (const std::runtime_error&) { rejected = true; }
  CHUI_REQUIRE(rejected);
  // Legacy (non-strict) commit with hydro mass created beyond the band
  // (density floor): no termination, no fabricated composition, ledgered.
  const double h0 = sidecar.value(h, 0);
  ph::CompositionFluxAccumulator legacy(state);
  legacy.prepare(state);  // no records: zero delta
  state.cells.mass_code[0] = 2.0 * (sidecar.value(h, 0) + sidecar.value(he, 0));
  const ph::CompositionTransportCommitReport ledger = legacy.commit(state);
  CHUI_REQUIRE(ledger.unreconciled_gain_rows >= 1U);
  CHUI_REQUIRE(ledger.unreconciled_gain_mass_code > 0.0);
  CHUI_REQUIRE(sidecar.value(h, 0) == h0);
  // Round-off gain inside the band (the historical unit_amr_production_regrid
  // abort, factor 1 + 2^-52): normalized, no throw.
  ph::CompositionFluxAccumulator roundoff(state);
  roundoff.prepare(state);
  const double comp0 = sidecar.value(h, 0) + sidecar.value(he, 0);
  state.cells.mass_code[0] = comp0 * 1.0000000000000002;
  const ph::CompositionTransportCommitReport normalized = roundoff.commit(state);
  CHUI_REQUIRE(normalized.unreconciled_gain_rows == 0U);
  CHUI_REQUIRE(close(sidecar.value(h, 0) + sidecar.value(he, 0), state.cells.mass_code[0], 1.0e-15));
}

}  // namespace

int main() {
  // cosmosim_physics references hydro symbols without a declared link edge
  // (pre-existing static-library order); one hydro call pulls the archive in.
  CHUI_REQUIRE(cosmosim::hydro::HydroPatchGeometry{}.cellCount() == 0U);
  testHybridOracleAndDelta();
  testDetailedCarbonOxygenNoDoubleCount();
  testKindsAndTemperature();
  testRoundoffNormalization();
  testAccumulatorStageBaseAndLedger();
  return 0;
}

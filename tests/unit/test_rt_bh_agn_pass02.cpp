// CHUI-RT-BH-AGN-REF-v1 corrective pass 02 regression sources (labels
// rt_bh_agn, pass02). AUTHORED, NOT RUN: nothing here has been compiled or
// executed. Each test names the audit finding whose defect it discriminates.
#include "../support/test_require.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/config_rt_bh_agn.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_lifecycle.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/source_transaction.hpp"
#include "cosmosim/radiation/radiation_runtime.hpp"
#include "cosmosim/radiation/radiation_sources.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"
#include "cosmosim/radiation/radiation_stellar_sources.hpp"

namespace c = cosmosim::core;
namespace p = cosmosim::physics;
namespace r = cosmosim::radiation;

namespace {

// Isolated gravity has no periodic assignment window (docs/configuration.md).
const std::string k_base = "mode.mode = isolated_galaxy\nnumerics.treepm_enable_window_deconvolution = false\n";

bool rejects(const std::string& text, const std::string& needle) {
  try {
    (void)c::loadFrozenConfigFromString(text, "pass02_case");
  } catch (const c::ConfigError& error) {
    return std::string(error.what()).find(needle) != std::string::npos;
  }
  return false;
}

std::string referenceEngine() {
  return k_base +
      "physics.enable_black_hole_agn = true\n"
      "physics.bh_engine_model = reference_v1\n"
      "physics.bh_supply_model = bondi\n"
      "physics.bh_kernel_radius_min_kpc_phys = 0.1\n"
      "physics.bh_kernel_radius_max_kpc_phys = 1.0\n"
      "physics.bh_kernel_target_gas_mass_code = 1.0e-3\n"
      "physics.bh_disk_viscous_time_years = 1.0e6\n"
      "physics.agn_feedback_model = channels_v1\n"
      "physics.agn_thermal_efficiency = 0.015\n";
}

std::string greyRt() {
  return k_base +
      "physics.enable_cooling = false\n"
      "physics.rt_enabled = true\n"
      "physics.rt_spectral_profile = grey\n"
      "physics.rt_opacity_model = constant_reference\n"
      "physics.rt_constant_absorption_cm2_g = 0.4\n"
      "physics.rt_allow_reference_models = true\n"
      "physics.rt_boundary = outflow\n";
}

// A01: the reference-engine normalized text must reparse to identical text
// and hash; the legacy text must still carry the legacy-only keys.
void testA01NormalizedRoundTripPerModel() {
  const auto ref = c::loadFrozenConfigFromString(referenceEngine(), "a01_reference");
  CHUI_REQUIRE(ref.normalized_text.find("bh_epsilon_f") == std::string::npos);
  CHUI_REQUIRE(ref.normalized_text.find("bh_feedback_coupling_efficiency") == std::string::npos);
  const auto again = c::loadFrozenConfigFromString(ref.normalized_text, "a01_reference_reload");
  CHUI_REQUIRE(again.normalized_text == ref.normalized_text);
  CHUI_REQUIRE(again.provenance.config_hash_hex == ref.provenance.config_hash_hex);
  const auto legacy = c::loadFrozenConfigFromString(k_base + "physics.enable_black_hole_agn = true\n", "a01_legacy");
  CHUI_REQUIRE(legacy.normalized_text.find("bh_epsilon_f = ") != std::string::npos);
  const auto legacy_again = c::loadFrozenConfigFromString(legacy.normalized_text, "a01_legacy_reload");
  CHUI_REQUIRE(legacy_again.normalized_text == legacy.normalized_text);
  // Disabled defaults: no new key appears (byte-compatible legacy dump).
  const auto disabled = c::loadFrozenConfigFromString(k_base, "a01_disabled");
  CHUI_REQUIRE(disabled.normalized_text.find("rt_rmhd_coupling") == std::string::npos);
  CHUI_REQUIRE(disabled.normalized_text.find("agn_jet_model") == std::string::npos);
  CHUI_REQUIRE(disabled.normalized_text.find("agn_unresolved_policy") == std::string::npos);
  // Explicit legacy keys with the reference engine stay refused (not inert).
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.bh_epsilon_f = 0.05\n", "legacy_host_cell-only"));
  // A grey RT reference deck round-trips too.
  const auto grey = c::loadFrozenConfigFromString(greyRt(), "a01_grey");
  CHUI_REQUIRE(c::loadFrozenConfigFromString(grey.normalized_text, "a01_grey_reload").normalized_text ==
               grey.normalized_text);
}

// A02: no implicit transparent mode; constant_reference is grey-only.
void testA02CapabilityMatrix() {
  c::RadiationTransportConfig rt;
  rt.spectral_profile = c::RtSpectralProfileConfig::kGrey;
  rt.opacity_model = c::RtOpacityModelConfig::kConstantReference;
  CHUI_REQUIRE(c::rtMatterCouplingCapability(rt) == c::RtMatterCouplingCapability::kGreyThermalReference);
  rt.spectral_profile = c::RtSpectralProfileConfig::kIonizing3;
  bool threw = false;
  try {
    (void)c::rtMatterCouplingCapability(rt);
  } catch (const c::ConfigError&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);  // the pass-01 loophole (ionizing3 + constant -> kNone) is closed
  rt.opacity_model = c::RtOpacityModelConfig::kPhotoionization;
  CHUI_REQUIRE(c::rtMatterCouplingCapability(rt) == c::RtMatterCouplingCapability::kPhotoionization);
  rt.spectral_profile = c::RtSpectralProfileConfig::kGrey;
  threw = false;
  try {
    (void)c::rtMatterCouplingCapability(rt);
  } catch (const c::ConfigError&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
  const std::string ionizing_constant = k_base +
      "physics.enable_cooling = false\n"
      "physics.rt_enabled = true\n"
      "physics.rt_spectral_profile = ionizing3\n"
      "physics.rt_spectrum_upper_edge_ev = 100\n"
      "physics.rt_opacity_model = constant_reference\n"
      "physics.rt_constant_absorption_cm2_g = 0.4\n"
      "physics.rt_allow_reference_models = true\n";
  CHUI_REQUIRE(rejects(ionizing_constant, "GREY thermal coupling only"));
}

// A11 / A14 / A15 admission.
void testA11A14A15Admission() {
  const std::string jet = referenceEngine() + "physics.agn_jet_efficiency = 0.01\n";
  CHUI_REQUIRE(rejects(jet + "physics.agn_jet_velocity_km_s = 1.0e4\n", "momentum_entrainment is energy-constrained"));
  const auto entrainment = c::loadFrozenConfigFromString(jet, "a11_entrainment");
  CHUI_REQUIRE(entrainment.normalized_text.find("agn_jet_model = momentum_entrainment") != std::string::npos);
  CHUI_REQUIRE(c::loadFrozenConfigFromString(entrainment.normalized_text, "a11_reload").normalized_text ==
               entrainment.normalized_text);
  const std::string loaded = jet + "physics.agn_jet_model = mass_loaded_disk\nphysics.agn_jet_velocity_km_s = 1.0e4\n";
  CHUI_REQUIRE(rejects(loaded, "bh_disk_wind_loading"));
  CHUI_REQUIRE(rejects(loaded + "physics.bh_disk_wind_loading = 1.0\nphysics.agn_wind_efficiency = 0.01\n"
                                "physics.agn_wind_velocity_km_s = 1000\n",
                       "exclusive"));
  CHUI_REQUIRE(rejects(jet + "physics.agn_jet_model = mass_loaded_disk\nphysics.bh_disk_wind_loading = 1.0\n"
                             "physics.agn_jet_velocity_km_s = 2.0e5\n",
                       "nonrelativistic"));
  // The coherent mass-loaded configuration is admitted and round-trips.
  const auto ml = c::loadFrozenConfigFromString(jet + "physics.agn_jet_model = mass_loaded_disk\n"
                                                      "physics.bh_disk_wind_loading = 1.0\n"
                                                      "physics.agn_jet_velocity_km_s = 1.0e4\n",
                                                "a11_mass_loaded");
  CHUI_REQUIRE(c::loadFrozenConfigFromString(ml.normalized_text, "a11_ml_reload").normalized_text == ml.normalized_text);
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_jet_model = mass_loaded_disk\n", "inert"));
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_refinement_enabled = true\n", "amr_regrid_mode=automatic"));
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.agn_unresolved_policy = hold_until_resolved\n",
                       "agn_refinement_enabled"));
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.bh_seed_max_per_cell = 2\n", "legacy_host_cell seeding key"));
  CHUI_REQUIRE(rejects(referenceEngine() + "physics.bh_newton_g_si = 7.0e-11\n", "legacy_host_cell constants"));
  // Order C6: distributed pair arbitration is implemented, so the former
  // multi-rank refusal is gone (rank-count equivalence is tested in
  // integration_rt_distributed_halo_mpi).
  CHUI_REQUIRE(c::loadFrozenConfigFromString(
                   referenceEngine() + "physics.bh_merger_model = bound_pair\nparallel.mpi_ranks_expected = 2\n",
                   "c6_merger_ranks")
                   .config.parallel.mpi_ranks_expected == 2);
}

c::SimulationState makeGas() {
  c::SimulationState s;
  s.resizeCells(2);
  for (std::size_t i = 0; i < 2; ++i) {
    s.cells.mass_code[i] = 2.0;
    s.gas_cells.density_code[i] = 1.0;
    s.gas_cells.internal_energy_code[i] = 3.0;
    s.gas_cells.velocity_x_peculiar[i] = 1.0;
    s.gas_cells.gas_cell_id[i] = 100U + i;
  }
  return s;
}

p::SourceTransactionPlan heating(const c::SimulationState& s, double q, std::uint64_t interval) {
  p::SourceTransactionPlan plan;
  plan.id = p::SourceTransactionId{7U, interval, p::SourceChannel::kAgnThermal, 0U};
  plan.topology_epoch = s.cellIndexGeneration();
  p::GasCellIncrement inc;
  inc.gas_cell_id = 100U;
  inc.local_row = 0U;
  inc.delta.total_energy_code = q;
  plan.cells.push_back(inc);
  plan.source_increment = inc.delta.negated();
  plan.owner_gated = true;  // cases without a donor image stand in for an owner-checked producer
  return plan;
}

// A09: independent donor image, overdraw, replay cursor, version, negative
// free element debits, no-allocation commit with recorded pre-commit u.
void testA09IndependentDonorAuthorization() {
  auto s = makeGas();
  // Donor image consistent with the declared debit: accepted.
  {
    p::SourceTransactionBatch batch;
    auto plan = heating(s, 1.0, 5U);
    plan.donor.declared = true;
    plan.donor.before.total_energy_code = 4.0;
    plan.donor.after.total_energy_code = 3.0;
    batch.add(plan);
    CHUI_REQUIRE(batch.prepare(s) && batch.validate() && batch.authorize(true));
    const double u_before = s.gas_cells.internal_energy_code[0];
    (void)batch.commit(s);
    CHUI_REQUIRE(batch.touchedRows().size() == 1U);
    CHUI_REQUIRE(batch.touchedRows()[0].internal_energy_before_code == u_before);
  }
  // Overdraw: the donor's own image goes negative -> rejected, no mutation.
  {
    auto t = makeGas();
    p::SourceTransactionBatch batch;
    auto plan = heating(t, 5.0, 6U);
    plan.donor.declared = true;
    plan.donor.before.total_energy_code = 4.0;
    plan.donor.after.total_energy_code = -1.0;
    batch.add(plan);
    CHUI_REQUIRE(batch.prepare(t));
    CHUI_REQUIRE(!batch.validate());
    CHUI_REQUIRE(t.gas_cells.internal_energy_code[0] == 3.0);
  }
  // Tautological closure is no longer enough: a donor image that does not
  // reproduce the source increment is rejected.
  {
    auto t = makeGas();
    p::SourceTransactionBatch batch;
    auto plan = heating(t, 1.0, 7U);
    plan.donor.declared = true;
    plan.donor.before.total_energy_code = 4.0;
    plan.donor.after.total_energy_code = 3.5;  // donor says 0.5 left, gas received 1.0
    batch.add(plan);
    CHUI_REQUIRE(batch.prepare(t));
    CHUI_REQUIRE(!batch.validate());
  }
  // Replay cursor: interval 5 already committed for (7, thermal) -> refused.
  {
    auto t = makeGas();
    p::SourceTransactionBatch batch;
    batch.setReplayCursorProvider([](std::uint64_t id, p::SourceChannel ch, std::uint64_t& last) {
      if (id == 7U && ch == p::SourceChannel::kAgnThermal) {
        last = 5U;
        return true;
      }
      return false;
    });
    batch.add(heating(t, 1.0, 5U));
    CHUI_REQUIRE(!batch.prepare(t));
    CHUI_REQUIRE(batch.report().failure.find("replayed") != std::string::npos);
  }
  // Stale donor version.
  {
    auto t = makeGas();
    p::SourceTransactionBatch batch;
    batch.setDonorVersionProvider([](std::uint64_t, std::uint64_t& v) {
      v = 9U;
      return true;
    });
    auto plan = heating(t, 1.0, 8U);
    plan.donor.declared = true;
    plan.donor.owner_version = 8U;
    plan.donor.before.total_energy_code = 4.0;
    plan.donor.after.total_energy_code = 3.0;
    batch.add(plan);
    CHUI_REQUIRE(!batch.prepare(t));
  }
  // A free negative element increment (no withdrawal fraction) is refused.
  {
    auto t = makeGas();
    p::SourceTransactionBatch batch;
    auto plan = heating(t, 0.0, 9U);
    plan.cells[0].delta.element_mass_code[0] = -1.0e-3;
    plan.source_increment = plan.cells[0].delta.negated();
    batch.add(plan);
    CHUI_REQUIRE(!batch.prepare(t));
  }
  // Element closure is validated like mass.
  {
    auto t = makeGas();
    p::SourceTransactionBatch batch;
    auto plan = heating(t, 0.1, 10U);
    plan.cells[0].delta.element_mass_code[0] = 1.0e-3;
    plan.source_increment = p::ConservedIncrement{};  // claims no element debit
    plan.source_increment.total_energy_code = -0.1;
    batch.add(plan);
    CHUI_REQUIRE(batch.prepare(t));
    CHUI_REQUIRE(!batch.validate());
  }
}

// A03: retired IDs are recorded once and never twice.
void testA03RetiredLineageLedger() {
  c::SimulationState s;
  CHUI_REQUIRE(p::retiredParticleIds(s).empty());
  const std::array<std::uint64_t, 2> first{42U, 7U};
  p::appendRetiredParticleIds(s, first);
  const auto ids = p::retiredParticleIds(s);
  CHUI_REQUIRE(ids.size() == 2U && ids[0] == 7U && ids[1] == 42U);
  bool threw = false;
  try {
    const std::array<std::uint64_t, 1> again{42U};
    p::appendRetiredParticleIds(s, again);
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// Schema-1 chui_bh_engine_v1 rows load zero-extended; the store writes schema 2.
void testBhRecordSchemaUpgrade() {
  c::SimulationState s;
  s.resizeParticles(1);
  s.particle_sidecar.particle_id[0] = 11U;
  s.particle_sidecar.species_tag[0] = static_cast<std::uint32_t>(c::ParticleSpecies::kBlackHole);
  s.particles.mass_code[0] = 5.0;
  s.black_holes.resize(1);
  s.black_holes.particle_index[0] = 0U;
  p::BlackHoleEngineRecord v1{};
  v1.horizon_mass_code = 5.0;
  v1.pending_radiation_energy_code = 2.5;
  c::ModuleSidecarBlock block;
  block.module_name = p::k_bh_engine_module;
  block.schema_version = p::k_bh_engine_schema_v1;
  block.particle_indexed = true;
  block.row_stride_bytes = static_cast<std::uint32_t>(p::k_bh_engine_record_v1_bytes);
  block.particle_id_by_row = {11U};
  block.payload.resize(p::k_bh_engine_record_v1_bytes);
  std::memcpy(block.payload.data(), &v1, p::k_bh_engine_record_v1_bytes);
  s.sidecars.upsert(std::move(block));
  p::BlackHoleEngineStore store(s);
  const auto rec = store.get(11U);
  CHUI_REQUIRE(rec.horizon_mass_code == 5.0 && rec.pending_radiation_energy_code == 2.5);
  CHUI_REQUIRE(rec.radiation_emission_cursor == 0U && rec.birth_time_code == 0.0);
  store.store(s);
  const c::ModuleSidecarBlock* written = s.sidecars.find(p::k_bh_engine_module);
  CHUI_REQUIRE(written != nullptr && written->schema_version == p::k_bh_engine_schema &&
               written->row_stride_bytes == sizeof(p::BlackHoleEngineRecord));
}

// N03: knot-exact photon integral across an interior age knot.
void testN03PhotonIntegralAcrossKnots() {
  r::StellarLuminosityTable t;
  t.group_edges_ev = {13.6, 24.6};
  t.age_yr = {0.0, 1.0e6, 2.0e6};
  t.metallicity = {0.02};
  // Q(age): 0 -> 10 -> 0 (tent); L arbitrary positive.
  t.q_photons_s_per_msun = {0.0, 10.0, 0.0};
  t.l_erg_s_per_msun = {1.0, 1.0, 1.0};
  const double year_s = 3.15576e7;
  // Interval [0.5, 1.5] Myr crosses the knot at 1 Myr: exact = 2 x trapezoid(5,10) x 0.5 Myr = 7.5 Myr*Q.
  const double exact = (0.5e6 * 0.5 * (5.0 + 10.0) * 2.0) * year_s;
  const double got = t.integratedPhotons(0, 0.5e6, 1.5e6, 0.02);
  CHUI_REQUIRE(std::abs(got - exact) <= 1.0e-12 * exact);
  // The pass-01 endpoint trapezoid would give 1 Myr x (5+5)/2 = 5 Myr*Q (wrong).
  const double endpoint = 1.0e6 * 0.5 * (5.0 + 5.0) * year_s;
  CHUI_REQUIRE(std::abs(got - endpoint) > 0.1 * exact);
}

c::SimulationState makeRadiationGas(std::uint32_t n, double extent) {
  c::SimulationState s;
  s.resizePatches(1);
  s.patches.patch_id[0] = 1U;
  s.patches.first_cell[0] = 0U;
  s.patches.cell_count[0] = n * n * n;
  s.patches.extent_x_comoving[0] = s.patches.extent_y_comoving[0] = s.patches.extent_z_comoving[0] = extent;
  s.patches.cell_dim_x[0] = s.patches.cell_dim_y[0] = s.patches.cell_dim_z[0] = static_cast<std::uint16_t>(n);
  s.patches.owning_rank[0] = 0U;
  s.resizeCells(n * n * n);
  const double dx = extent / n;
  for (std::uint32_t k = 0; k < n; ++k)
    for (std::uint32_t j = 0; j < n; ++j)
      for (std::uint32_t i = 0; i < n; ++i) {
        const std::size_t row = i + n * (j + n * k);
        s.cells.center_x_comoving[row] = (i + 0.5) * dx;
        s.cells.center_y_comoving[row] = (j + 0.5) * dx;
        s.cells.center_z_comoving[row] = (k + 0.5) * dx;
        s.cells.mass_code[row] = dx * dx * dx;
        s.gas_cells.density_code[row] = 1.0;
        s.gas_cells.internal_energy_code[row] = 1.0;
        s.gas_cells.temperature_code[row] = 1.0;
        s.gas_cells.gas_cell_id[row] = 1U + row;
      }
  return s;
}

// A07 / D01 / D03: quote -> fill -> receipt; no donor mutation before the
// receipt; exact deposit count; normalized weights; replay refused.
void testA07QuoteFillReceipt() {
  auto s = makeRadiationGas(8U, 4.0);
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
    rec.pending_radiation_energy_code = 3.0;
    rec.last_kernel_radius_proper_code = 1.2;
    store.put(99U, rec);
    store.store(s);
  }
  r::SpectralShape flat;
  const auto spectrum = r::buildRadiationSpectralDefinition("grey", 0.0, flat);
  r::allocateRadiationState(s, spectrum, 1.0, 1.0, 0U);
  const std::vector<double> frac{1.0};
  const auto frame = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  p::PeriodicBox box;
  box.extent = {4.0, 4.0, 4.0};
  box.periodic = true;
  p::LocalBhSupportExchange exchange;
  const auto plan = r::planAgnRadiationSources(s, frac, frame, box, 12U, exchange);
  CHUI_REQUIRE(plan.quotes.size() == 1U);
  CHUI_REQUIRE(plan.quotes[0].global_recipient_cells > 0U);
  CHUI_REQUIRE(plan.local_deposit_count == plan.quotes[0].global_recipient_cells);  // 1 positive group (D01)
  std::vector<r::RadiationSourceDeposit> deposits;
  deposits.reserve(plan.local_deposit_count);
  const auto report = r::fillAgnRadiationSources(s, plan, frac, frame, box, 0.5, exchange, deposits);
  CHUI_REQUIRE(deposits.size() == plan.local_deposit_count);
  CHUI_REQUIRE(std::abs(report.emitted_energy_code - 3.0) <= 1.0e-15);
  // Sum_i rate_i V_i dt == E (physical energy, a = 1).
  const double dx = 0.5;
  double integral = 0.0;
  for (const auto& d : deposits) integral += d.comoving_energy_rate * dx * dx * dx * 0.5;
  CHUI_REQUIRE(std::abs(integral - 3.0) <= 1.0e-12 * 3.0);
  // No donor mutation before the receipt (A07).
  CHUI_REQUIRE(p::BlackHoleEngineStore(s).get(99U).pending_radiation_energy_code == 3.0);
  const auto receipt = r::commitAgnRadiationReceipts(s, plan);
  CHUI_REQUIRE(receipt.receipts == 1U && std::abs(receipt.debited_energy_code - 3.0) <= 0.0);
  const auto after = p::BlackHoleEngineStore(s).get(99U);
  CHUI_REQUIRE(after.pending_radiation_energy_code == 0.0);
  CHUI_REQUIRE(after.radiation_emission_cursor == p::bhEventCursorFor(12U));
  CHUI_REQUIRE(after.cumulative_rt_delivered_energy_code == 3.0);
  // Replay of the same interval quotes nothing.
  {
    p::BlackHoleEngineStore store(s);
    auto rec = store.get(99U);
    rec.pending_radiation_energy_code = 1.0;  // new budget, same interval index
    store.put(99U, rec);
    store.store(s);
  }
  CHUI_REQUIRE(r::planAgnRadiationSources(s, frac, frame, box, 12U, exchange).quotes.empty());
  // Insufficient reservation is a hard error, not silent growth (D01).
  const auto plan2 = r::planAgnRadiationSources(s, frac, frame, box, 13U, exchange);
  std::vector<r::RadiationSourceDeposit> small;
  bool threw = false;
  try {
    (void)r::fillAgnRadiationSources(s, plan2, frac, frame, box, 0.5, exchange, small);
  } catch (const p::BhCollectiveFailure& failure) {
    // The rank-local length_error is agreed by the collective stage (E02).
    threw = std::string(failure.what()).find("capacity was not reserved") != std::string::npos;
  }
  CHUI_REQUIRE(threw && small.empty());
}

r::RadiationRuntimeSettings greyVacuumSettings(double extent, c::RtBoundaryConfig boundary, double c_hat_fraction) {
  r::SpectralShape flat;
  r::RadiationRuntimeSettings rs;
  rs.spectrum = r::buildRadiationSpectralDefinition("grey", 0.0, flat);
  rs.config.enabled = true;
  rs.config.spectral_profile = c::RtSpectralProfileConfig::kGrey;
  rs.coupling.c_code = 1.0;
  rs.coupling.c_hat_code = c_hat_fraction;
  rs.transport.c_hat_code = c_hat_fraction;
  rs.transport.boundary = boundary;
  rs.transport.domain_extent_comoving = {extent, extent, extent};
  return rs;
}

// D05: with an outflow boundary and no sources/coupling, the accepted
// boundary ledger equals the actual radiation energy lost (PD-ARS h/2 per stage).
void testD05AcceptedBoundaryLedger() {
  auto s = makeRadiationGas(16U, 1.0);
  const auto rs = greyVacuumSettings(1.0, c::RtBoundaryConfig::kOutflow, 1.0);
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  const double vol = std::pow(1.0 / 16.0, 3);
  double e0 = 0.0;
  for (std::size_t i = 0; i < s.radiation.energy_density_comoving.size(); ++i) {
    s.radiation.energy_density_comoving[i] = 1.0;
    // Radially diverging sub-luminal flux (|G| <= 0.87 c_hat E): with G = 0 the
    // zero-gradient ghosts leave a uniform field static and nothing is lost.
    s.radiation.flux_x_comoving[i] = s.cells.center_x_comoving[i] - 0.5;
    s.radiation.flux_y_comoving[i] = s.cells.center_y_comoving[i] - 0.5;
    s.radiation.flux_z_comoving[i] = s.cells.center_z_comoving[i] - 0.5;
    e0 += vol;
  }
  const r::RadiationRuntime runtime(rs);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.05;
  in.frame_end = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  const auto rep = runtime.advanceInterval(s, in);
  double e1 = 0.0;
  for (const double e : s.radiation.energy_density_comoving) e1 += e * vol;
  CHUI_REQUIRE(rep.boundary_outflow_comoving_energy > 0.0);
  // Pass-01 integrated BOTH stage rates with weight h (2x the loss).
  CHUI_REQUIRE(std::abs((e0 - e1) - rep.boundary_outflow_comoving_energy) <= 1.0e-12 * e0);
}

// A08: RSLA donor credit is (c_hat/c) of the physical emission.
void testA08RslaSourceCredit() {
  auto s = makeRadiationGas(4U, 1.0);
  const auto rs = greyVacuumSettings(1.0, c::RtBoundaryConfig::kPeriodic, 0.25);
  r::allocateRadiationState(s, rs.spectrum, 0.25, 1.0, 0U);
  const r::RadiationRuntime runtime(rs);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 0.02;
  in.frame_end = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  in.sources.push_back(r::RadiationSourceDeposit{0U, 0U, 0U, 2.0});
  const auto rep = runtime.advanceInterval(s, in);
  CHUI_REQUIRE(std::abs(rep.emitted_comoving_energy - 0.25 * rep.emitted_physical_comoving_energy) <=
               1.0e-15 * rep.emitted_physical_comoving_energy);
  double e = 0.0;
  for (const double v : s.radiation.energy_density_comoving) e += v / 64.0;
  CHUI_REQUIRE(std::abs(e - rep.emitted_comoving_energy) <= 1.0e-12 * e);  // closed periodic box
}

// Coupled grey exchange of moving gas over many substeps: each substep changes
// the momentum by a few ulp of rho v. Accumulating on the total momentum loses
// that change to round-off and the global momentum gate refuses the interval.
void testMomentumClosesForMovingGasOverManySubsteps() {
  auto s = makeRadiationGas(4U, 1.0);
  for (std::size_t row = 0; row < 64U; ++row) s.gas_cells.velocity_x_peculiar[row] = 10.0;
  auto rs = greyVacuumSettings(1.0, c::RtBoundaryConfig::kPeriodic, 1.0);
  rs.coupling_model = r::RadiationCouplingModel::kGreyThermalReference;
  rs.coupling.c_code = rs.coupling.c_hat_code = rs.transport.c_hat_code = 3.0e5;
  rs.coupling.radiation_constant_code = 0.5;
  rs.coupling.kappa_absorption_code = 1.0e-3;
  rs.config.max_subcycles = 1U << 17U;
  r::allocateRadiationState(s, rs.spectrum, 1.0, 1.0, 0U);
  const r::RadiationRuntime runtime(rs);
  r::RadiationIntervalInputs in;
  in.dt_proper_code = 2.0e-3;
  in.frame_end = p::ProperFrameContext::isolated(c::makeUnitSystem("kpc", "msun", "km_s"));
  const auto rep = runtime.advanceInterval(s, in);
  std::printf("substeps=%llu momentum_residual=%.3e\n", static_cast<unsigned long long>(rep.substeps),
              rep.global_momentum_invariant_residual);
  CHUI_REQUIRE(rep.substeps > 10000U);
  CHUI_REQUIRE(rep.global_ledger_gated);
  CHUI_REQUIRE(rep.global_momentum_invariant_residual <= r::RadiationIntervalReport::k_momentum_invariant_gate);
}

// D06: a same-ID record whose cell widths changed no longer matches.
void testD06GeometryIdentityIncludesWidths() {
  auto s = makeRadiationGas(4U, 1.0);
  r::SpectralShape flat;
  r::allocateRadiationState(s, r::buildRadiationSpectralDefinition("grey", 0.0, flat), 1.0, 1.0, 0U);
  CHUI_REQUIRE(r::radiationRecordsMatchPatches(s, 0U));
  s.patches.extent_x_comoving[0] = 2.0;  // same id/dims/origin/level, different width
  std::string reason;
  CHUI_REQUIRE(!r::radiationRecordsMatchPatches(s, 0U, &reason));
  CHUI_REQUIRE(!r::verifyRadiationState(s, 0U, &reason));
}

// D04: workspace scale law counts the 9 doubles/group scratch and record volumes.
void testD04WorkspaceScaleLaw() {
  const auto a = r::radiationIntervalWorkspaceBytes(64U, 64U, r::RadiationCouplingModel::kNone, 0U, 1U, 1U);
  const auto b = r::radiationIntervalWorkspaceBytes(64U, 64U, r::RadiationCouplingModel::kNone, 0U, 2U, 1U);
  CHUI_REQUIRE(b - a == 9U * sizeof(double));  // one more group at fixed nvalues: 9 scratch doubles (pass 01: 6)
}

}  // namespace

int main() {
  testA01NormalizedRoundTripPerModel();
  testA02CapabilityMatrix();
  testA11A14A15Admission();
  testA09IndependentDonorAuthorization();
  testA03RetiredLineageLedger();
  testBhRecordSchemaUpgrade();
  testN03PhotonIntegralAcrossKnots();
  testA07QuoteFillReceipt();
  testD05AcceptedBoundaryLedger();
  testA08RslaSourceCredit();
  testMomentumClosesForMovingGasOverManySubsteps();
  testD06GeometryIdentityIncludesWidths();
  testD04WorkspaceScaleLaw();
  return 0;
}

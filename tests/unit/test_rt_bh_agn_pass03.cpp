// CHUI RT/BH/AGN corrective pass 03 verification inventory (labels
// rt_bh_agn, unit). AUTHORED, NOT RUN: nothing here has been compiled or
// executed (source-only campaign). Each test names the finding / requirement
// it exercises; see docs/architecture/chui_rt_bh_agn_implementation_pass03_status.md.
#include "../support/test_require.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/agn/agn_refinement_queue.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/black_hole/bh_spin.hpp"

namespace c = cosmosim::core;
namespace p = cosmosim::physics;

namespace {

c::ModuleSidecarBlock blockNamed(const std::string& name, std::uint8_t byte) {
  c::ModuleSidecarBlock b;
  b.module_name = name;
  b.schema_version = 1U;
  b.payload.assign(8U, static_cast<std::byte>(byte));
  return b;
}

// E03: prepare() never mutates the registry; publish() inserts or replaces;
// a discarded PreparedBlock leaves the registry untouched.
void testSidecarPrepareIsSideEffectFree() {
  c::SimulationState s;
  s.sidecars.upsert(blockNamed("existing", 1U));
  {
    auto prepared = s.sidecars.prepare(blockNamed("existing", 2U));
    CHUI_REQUIRE(prepared.valid());
    CHUI_REQUIRE(s.sidecars.find("existing")->payload[0] == std::byte{1U});
    auto fresh = s.sidecars.prepare(blockNamed("fresh", 3U));
    CHUI_REQUIRE(s.sidecars.find("fresh") == nullptr);
    // Both discarded here: refusal path.
  }
  CHUI_REQUIRE(s.sidecars.find("existing")->payload[0] == std::byte{1U});
  CHUI_REQUIRE(s.sidecars.find("fresh") == nullptr);
  auto replace = s.sidecars.prepare(blockNamed("existing", 4U));
  auto insert = s.sidecars.prepare(blockNamed("fresh", 5U));
  s.sidecars.publish(replace);
  s.sidecars.publish(insert);
  CHUI_REQUIRE(s.sidecars.find("existing")->payload[0] == std::byte{4U});
  CHUI_REQUIRE(s.sidecars.find("fresh")->payload[0] == std::byte{5U});
}

// RBA-F06: blocks that must appear together. Two new modules cannot be
// published one by one (the second publish terminates), so they are prepared
// and published as one group; a discarded group leaves the registry untouched.
void testSidecarGroupPublication() {
  c::SimulationState s;
  s.sidecars.upsert(blockNamed("existing", 1U));
  { auto discarded = s.sidecars.prepareGroup({blockNamed("a", 2U), blockNamed("existing", 2U)}); }
  CHUI_REQUIRE(s.sidecars.size() == 1U && s.sidecars.find("existing")->payload[0] == std::byte{1U});
  auto group = s.sidecars.prepareGroup({blockNamed("a", 2U), blockNamed("existing", 3U), blockNamed("b", 4U)});
  CHUI_REQUIRE(group.valid() && s.sidecars.find("a") == nullptr);
  s.sidecars.publish(group);
  CHUI_REQUIRE(!group.valid() && s.sidecars.size() == 3U);
  CHUI_REQUIRE(s.sidecars.find("a")->payload[0] == std::byte{2U});
  CHUI_REQUIRE(s.sidecars.find("existing")->payload[0] == std::byte{3U});
  CHUI_REQUIRE(s.sidecars.find("b")->payload[0] == std::byte{4U});
  bool refused = false;
  try {
    (void)s.sidecars.prepareGroup({blockNamed("c", 1U), blockNamed("c", 2U)});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHUI_REQUIRE(refused && s.sidecars.size() == 3U);
}

// E02: an injected local failure inside a collective stage is agreed and
// rethrown as BhCollectiveFailure at the same protocol point; the stage body
// never runs, so nothing is published.
void testCollectiveStageFaultInjection() {
  p::LocalBhSupportExchange exchange;
  p::setBhCollectiveFaultInjectionForTesting(p::BhCollectiveFaultInjection{"test.phase", -1, 1U});
  bool ran = false;
  bool threw = false;
  try {
    p::collectiveStage(exchange, "test.phase", [&] { ran = true; });
  } catch (const p::BhCollectiveFailure& f) {
    threw = true;
    CHUI_REQUIRE(f.phase() == "test.phase");
    CHUI_REQUIRE(f.local());
  }
  CHUI_REQUIRE(threw);
  CHUI_REQUIRE(!ran);
  // The injection is consumed (remaining = 1): the next stage runs.
  const int v = p::collectiveStage(exchange, "test.phase", [] { return 7; });
  CHUI_REQUIRE(v == 7);
  p::setBhCollectiveFaultInjectionForTesting(std::nullopt);
}

// E03: buildBlock() validates the staged population without touching state;
// a live BH without a record is refused, extra (staged) IDs must have records.
void testBhBuildBlockStagedPopulation() {
  c::SimulationState s;
  p::BlackHoleEngineStore store(s);
  p::BlackHoleEngineRecord rec{};
  rec.horizon_mass_code = 1.0;
  store.put(42U, rec);
  const auto block = store.buildBlock(s, {42U});
  CHUI_REQUIRE(block.particle_id_by_row.size() == 1U && block.particle_id_by_row[0] == 42U);
  CHUI_REQUIRE(s.sidecars.find(p::k_bh_engine_module) == nullptr);
  bool refused = false;
  try {
    (void)store.buildBlock(s, {7U});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
}

// PR-SP-12: Madau et al. 2014 fit -- domain clamps flagged, monotone in mdot,
// sub-Eddington slope continues linearly below the fit floor.
void testMadauSlimFit() {
  bool clamped = false;
  const double l1 = p::madau2014SlimLuminosityRatio(1.0, 0.5, &clamped);
  CHUI_REQUIRE(!clamped && l1 > 0.0 && std::isfinite(l1));
  const double l10 = p::madau2014SlimLuminosityRatio(10.0, 0.5, &clamped);
  CHUI_REQUIRE(!clamped && l10 > l1);
  (void)p::madau2014SlimLuminosityRatio(1000.0, 0.5, &clamped);
  CHUI_REQUIRE(clamped);
  const double lo = p::madau2014SlimLuminosityRatio(1.0e-3, 0.5, &clamped);
  const double lo2 = p::madau2014SlimLuminosityRatio(5.0e-4, 0.5, &clamped);
  CHUI_REQUIRE(clamped && std::abs(lo2 - 0.5 * lo) <= 1.0e-12 * lo);
}

p::BhSpinIntervalInputs spinInputs() {
  p::BhSpinIntervalInputs in;
  in.mass_code = 1.0;
  in.newton_g_code = 1.0;
  in.speed_of_light_code = 1.0;
  in.eddington_luminosity_per_mass_code = 1.0;
  in.msun_per_mass_code = 1.0e6;
  in.myr_per_time_code = 1.0;
  in.dt_code = 1.0;
  return in;
}

// P1-BH02: aligned thin-disk accretion spins up a slowly rotating hole and
// the mass grows by dm0 minus the radiated binding energy (thin disk).
void testAlignedSpinUp() {
  auto in = spinInputs();
  in.spin_angular_momentum_code = {0.0, 0.0, 0.1};  // a = 0.1
  in.disk_angular_momentum_code = {0.0, 0.0, 1.0};
  in.inner_mass_code = 0.05;
  const auto out = p::evolveBhSpinInterval(in);
  CHUI_REQUIRE(!out.counter_aligned);
  CHUI_REQUIRE(out.spin_angular_momentum_code[2] / (out.mass_code * out.mass_code) > 0.1);
  CHUI_REQUIRE(std::abs(out.mass_code - (1.0 + 0.05 - out.radiated_energy_code)) <= 1.0e-12);
  CHUI_REQUIRE(out.radiated_energy_code > 0.0 && out.radiated_energy_code < 0.05 * 0.43);
  CHUI_REQUIRE(std::abs(out.advected_energy_code) <= 1.0e-12 * out.binding_energy_code);
}

// P1-BH02: King et al. criterion selects the retrograde ISCO for an
// anti-parallel disk carrying little angular momentum; the hole spins down.
void testCounterAlignedSpinDown() {
  auto in = spinInputs();
  in.spin_angular_momentum_code = {0.0, 0.0, 0.9};
  in.disk_angular_momentum_code = {0.0, 0.0, -0.01};  // |J_d| < 2 |J| -> counter-aligned
  in.inner_mass_code = 0.01;
  const auto out = p::evolveBhSpinInterval(in);
  CHUI_REQUIRE(out.counter_aligned);
  CHUI_REQUIRE(out.spin_angular_momentum_code[2] < 0.9);
}

// PR-SP-06: the alignment torque changes only the DIRECTION of J_bh; the
// disk receives the opposite torque (total J conserved by the torque).
void testAlignmentTorqueConservesMagnitude() {
  auto in = spinInputs();
  in.spin_angular_momentum_code = {0.5, 0.0, 0.0};
  in.disk_angular_momentum_code = {0.0, 0.0, 5.0};
  in.inner_mass_code = 1.0e-12;  // negligible accretion, finite mdot for tau_gm
  in.myr_per_time_code = 1.0e12;  // long interval: tau_gm ~ 1e10 Myr -> strong alignment over dt
  const auto out = p::evolveBhSpinInterval(in);
  const auto& j = out.spin_angular_momentum_code;
  const double jn = std::sqrt(j[0] * j[0] + j[1] * j[1] + j[2] * j[2]);
  CHUI_REQUIRE(std::abs(jn - 0.5) <= 1.0e-6);
  for (std::size_t k = 0; k < 3; ++k) {
    const double dj = j[k] - in.spin_angular_momentum_code[k];
    CHUI_REQUIRE(std::abs(dj + out.disk_torque_reaction_code[k]) <= 1.0e-6);
  }
}

// P1-AGN03: BZ extraction removes rotational energy without violating the
// horizon area theorem.
void testBzAreaTheorem() {
  auto in = spinInputs();
  in.spin_angular_momentum_code = {0.0, 0.0, 0.9};
  in.disk_angular_momentum_code = {0.0, 0.0, 1.0};
  in.inner_mass_code = 0.01;
  in.bz_jet = true;
  in.bz_phi = 47.0;
  const auto out = p::evolveBhSpinInterval(in);
  CHUI_REQUIRE(out.bz_energy_code > 0.0);
  CHUI_REQUIRE(out.area_theorem_satisfied);
}

// PR-MG-01/02: equal-mass non-spinning binary. BR2009 eq. 2 gives
// a_fin = sqrt(3)/2 + t2/16 + t3/64 = 0.68646; BMR2012 eq. 18 gives
// E_rad/M = (1 - sqrt(8/9))/4 + (4 p0 + sqrt(8/9) - 1)/4 ~ 0.0483.
void testEqualMassRemnant() {
  p::BhRemnantInputs in;
  in.mass1_code = 1.0;
  in.mass2_code = 1.0;
  in.orbital_axis = {0.0, 0.0, 1.0};
  in.newton_g_code = 1.0;
  in.speed_of_light_code = 1.0;
  const auto out = p::barausseRezzollaRemnant(in);
  CHUI_REQUIRE(out.valid);
  CHUI_REQUIRE(std::abs(out.final_spin - 0.68646) <= 2.0e-4);
  const double e_isco0 = std::sqrt(8.0 / 9.0);
  const double expected = (1.0 - e_isco0) * 0.25 + 0.25 * (4.0 * 0.04827 + e_isco0 - 1.0);
  CHUI_REQUIRE(std::abs(out.radiated_energy_code / 2.0 - expected) <= 1.0e-12);
  CHUI_REQUIRE(std::abs(out.mass_code - (2.0 - out.radiated_energy_code)) <= 1.0e-12);
  in.orbital_axis = {0.0, 0.0, 0.0};
  CHUI_REQUIRE(!p::barausseRezzollaRemnant(in).valid);  // head-on: no fit applies (refused)
}

p::AgnRefinementRequest refinementRequest(double x, double radius, double required) {
  p::AgnRefinementRequest r{};
  r.bh_id = 9U;
  r.position_stored = {x, 0.5, 0.5};
  r.support_radius_stored = radius;
  r.required_cell_width_stored = required;
  r.coarsest_cell_width_stored = 2.0 * required;
  r.required_cell_width_proper = required;
  r.current_cell_width_proper = 2.0 * required;
  r.interval_index = 3U;
  return r;
}

// A cubic leaf patch of one cell, so patch width and cell width coincide.
p::AgnRefinementPatch leaf(std::uint64_t id, double x, double y, double z, double w, int level) {
  p::AgnRefinementPatch out{};
  out.patch_id = id;
  out.origin_stored = {x, y, z};
  out.extent_stored = {w, w, w};
  out.cell_width_stored = w;
  out.level = level;
  return out;
}

bool has(const std::vector<std::uint64_t>& ids, std::uint64_t id) {
  return std::binary_search(ids.begin(), ids.end(), id);
}

constexpr std::array<double, 3> k_open{0.0, 0.0, 0.0};
constexpr auto k_refine = p::AgnRefinementPass::kRefine;
constexpr auto k_derefine = p::AgnRefinementPass::kDerefine;

// E06/E07: queue block round trip, including two ranks' payloads end to end.
void testRefinementQueueRoundTrip() {
  const auto r = refinementRequest(0.5, 0.1, 0.02);
  c::SimulationState s;
  s.sidecars.upsert(p::buildAgnRefinementQueueBlock(std::vector<p::AgnRefinementRequest>{r}));
  const auto loaded = p::loadAgnRefinementQueue(s);
  CHUI_REQUIRE(loaded.size() == 1U && loaded[0].bh_id == 9U && loaded[0].interval_index == 3U);
  CHUI_REQUIRE(loaded[0].required_cell_width_stored == 0.02);
  CHUI_REQUIRE(p::agnRefinementQueuePayload(s).size() == sizeof(p::AgnRefinementQueueRecord));
  CHUI_REQUIRE(p::agnRefinementQueuePayload(c::SimulationState{}).empty());
  auto bytes = s.sidecars.find(p::k_agn_refinement_queue_module)->payload;
  const auto one = bytes;
  bytes.insert(bytes.end(), one.begin(), one.end());
  CHUI_REQUIRE(p::decodeAgnRefinementQueue(bytes).size() == 2U);
  bytes.pop_back();
  bool threw = false;
  try {
    (void)p::decodeAgnRefinementQueue(bytes);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// RBA-F07: a large support with a fine target (more cells than the retired
// 4096-point budget could cover) selects every too-wide cell that touches it.
void testF07EveryCellFound() {
  const double w = 0.02;
  std::vector<p::AgnRefinementPatch> patches;
  for (int i = 0; i < 50; ++i) {
    for (int j = 0; j < 50; ++j) {
      for (int k = 0; k < 50; ++k) {
        patches.push_back(leaf(static_cast<std::uint64_t>(patches.size()), i * w, j * w, k * w, w, 0));
      }
    }
  }
  const std::vector<p::AgnRefinementRequest> requests{refinementRequest(0.5, 0.4, 0.01)};
  const auto selected = p::selectAgnRefinementPatches(requests, patches, k_open, k_refine, 4);
  for (const auto& patch : patches) {
    double d2 = 0.0;
    for (std::size_t a = 0; a < 3U; ++a) {
      const double d = patch.origin_stored[a] + 0.5 * w - 0.5;
      d2 += d * d;
    }
    if (d2 <= 0.4 * 0.4) CHUI_REQUIRE(has(selected, patch.patch_id));
    const double outer = 0.4 + 0.5 * std::sqrt(3.0) * w;
    if (d2 > outer * outer + 1.0e-12) CHUI_REQUIRE(!has(selected, patch.patch_id));
  }
}

// RBA-F07: with mixed widths only too-wide patches refine; a derefine pass
// keeps patches whose parent would exceed the target.
void testF07TargetWidthKept() {
  const std::vector<p::AgnRefinementPatch> patches{
      leaf(1U, 0.40, 0.45, 0.45, 0.1, 1),    // too wide
      leaf(2U, 0.50, 0.45, 0.45, 0.05, 2),   // at target
      leaf(3U, 0.50, 0.50, 0.50, 0.025, 3),  // finer than target
      leaf(4U, 0.90, 0.90, 0.90, 0.1, 1)};   // outside
  const std::vector<p::AgnRefinementRequest> requests{refinementRequest(0.5, 0.06, 0.05)};
  const auto refine = p::selectAgnRefinementPatches(requests, patches, k_open, k_refine, 6);
  CHUI_REQUIRE(refine == std::vector<std::uint64_t>{1U});
  const auto keep = p::selectAgnRefinementPatches(requests, patches, k_open, k_derefine, 6);
  CHUI_REQUIRE((keep == std::vector<std::uint64_t>{1U, 2U}));
  // At max_level the too-wide patch is left to the unresolved policy.
  CHUI_REQUIRE(p::selectAgnRefinementPatches(requests, patches, k_open, k_refine, 1).empty());
}

// RBA-F07: a face neighbour outside the support is refined when 2:1 balance
// would otherwise block the target for good, and then protected.
void testF07BalanceBuffer() {
  const std::vector<p::AgnRefinementPatch> patches{
      leaf(1U, 0.4, 0.4, 0.4, 0.1, 2),   // intersects, needs level 3
      leaf(2U, 0.2, 0.3, 0.3, 0.2, 1),   // face neighbour, outside
      leaf(3U, 0.0, 0.3, 0.3, 0.2, 1)};  // second neighbour, only kept unmerged
  const std::vector<p::AgnRefinementRequest> requests{refinementRequest(0.46, 0.05, 0.05)};
  const auto refine = p::selectAgnRefinementPatches(requests, patches, k_open, k_refine, 6);
  CHUI_REQUIRE((refine == std::vector<std::uint64_t>{1U, 2U}));
  const auto keep = p::selectAgnRefinementPatches(requests, patches, k_open, k_derefine, 6);
  // Patch 3 is not refined, but merging it would break 2:1 with refined patch 2.
  CHUI_REQUIRE((keep == std::vector<std::uint64_t>{1U, 2U, 3U}));
}

// RBA-F07: the support wraps across a periodic face.
void testF07PeriodicWrap() {
  const std::vector<p::AgnRefinementPatch> patches{leaf(1U, 0.9, 0.45, 0.45, 0.1, 0)};
  const std::vector<p::AgnRefinementRequest> requests{refinementRequest(0.02, 0.05, 0.05)};
  CHUI_REQUIRE(p::selectAgnRefinementPatches(requests, patches, k_open, k_refine, 4).empty());
  CHUI_REQUIRE(p::selectAgnRefinementPatches(requests, patches, {1.0, 1.0, 1.0}, k_refine, 4).size() == 1U);
}

}  // namespace

int main() {
  testSidecarPrepareIsSideEffectFree();
  testSidecarGroupPublication();
  testCollectiveStageFaultInjection();
  testBhBuildBlockStagedPopulation();
  testMadauSlimFit();
  testAlignedSpinUp();
  testCounterAlignedSpinDown();
  testAlignmentTorqueConservesMagnitude();
  testBzAreaTheorem();
  testEqualMassRemnant();
  testRefinementQueueRoundTrip();
  testF07EveryCellFound();
  testF07TargetWidthKept();
  testF07BalanceBuffer();
  testF07PeriodicWrap();
  return 0;
}

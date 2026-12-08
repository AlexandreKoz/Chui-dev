// CHUI-MHD-REF-v1 pass-02 contracts of the synchronized leaf-hierarchy
// stepper. NOT RUN in the source-only campaign (UNVALIDATED); see
// docs/architecture/chui_mhd_implementation_pass02_status.md.
//
//  * non-uniform patch extents, nonzero domain origin, batch-size invariance
//  * two-level leaf tiling: exact conservation, strict CT, interface-face
//    consistency, uniform-state invariance across the coarse/fine interface
//  * transactional atomicity: entry mirror mismatch (read-only refusal),
//    external retry (nothing committed), foreign failure in a late stage,
//    memory refusal before allocation, non-mutating estimator, attempted vs
//    accepted counters
//  * two-rank equivalence through an in-process collective transport (the
//    exact exchange protocol of MPI runs), including a zero-patch rank
//  * pass 05: positive governed admission (plan == measured == governor
//    charge, 32^3 PPM/PLM ideal/non-ideal, rectangular, multi-batch), tight
//    refusal, multi-peer bounded rounds with a zero-work rank, large
//    destination subdivision, one-rank preparation failure at every seam

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <exception>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../support/test_require.hpp"
#include "../unit/mhd/mhd_test_fixtures.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace {

using cosmosim::mhd::MhdBoundaryKind;
using cosmosim::mhd::MhdConservationBudget;
using cosmosim::mhd::MhdConservedState;
using cosmosim::mhd::MhdError;
using cosmosim::mhd::MhdErrorCode;
using cosmosim::mhd::MhdFaceFluxStorage;
using cosmosim::mhd::MhdGasStateSoa;
using cosmosim::mhd::MhdLevelAdvanceOptions;
using cosmosim::mhd::MhdLevelAdvanceResult;
using cosmosim::mhd::MhdLevelDomain;
using cosmosim::mhd::MhdLevelPatchBinding;
using cosmosim::mhd::MhdLevelStepper;
using cosmosim::mhd::MhdLevelStepperConfig;
using cosmosim::mhd::MhdNumericsPolicy;
using cosmosim::mhd::MhdPatchGeometry;
using cosmosim::mhd::MhdRemotePatchDescriptor;
using cosmosim::mhd::MhdRetryMode;
using cosmosim::mhd::MhdStageContext;
using cosmosim::mhd::test::GasPrimitive;
using cosmosim::mhd::test::GasProfile;

constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 6.283185307179586476925286766559;

struct PatchSpec {
  std::uint64_t id = 0U;
  std::int32_t level = 0;
  std::array<std::int64_t, 3> origin{};
  std::array<std::int64_t, 3> cells{};
  std::int32_t rank = 0;
};

// Explicit leaf hierarchy with caller-owned storage (stable addresses).
class Hierarchy {
 public:
  Hierarchy(MhdLevelDomain domain, std::array<double, 3> base_spacing, std::vector<PatchSpec> specs)
      : m_domain(domain), m_base_spacing(base_spacing), m_specs(std::move(specs)) {
    m_gas.reserve(m_specs.size());
    m_faces.reserve(m_specs.size());
    for (const PatchSpec& spec : m_specs) {
      MhdPatchGeometry geometry{};
      const double factor = std::ldexp(1.0, -(spec.level - domain.base_level));
      geometry.nx = static_cast<std::size_t>(spec.cells[0]);
      geometry.ny = static_cast<std::size_t>(spec.cells[1]);
      geometry.nz = static_cast<std::size_t>(spec.cells[2]);
      geometry.dx_comoving = base_spacing[0] * factor;
      geometry.dy_comoving = base_spacing[1] * factor;
      geometry.dz_comoving = base_spacing[2] * factor;
      geometry.origin_x_comoving =
          domain.origin_comoving[0] + static_cast<double>(spec.origin[0]) * geometry.dx_comoving;
      geometry.origin_y_comoving =
          domain.origin_comoving[1] + static_cast<double>(spec.origin[1]) * geometry.dy_comoving;
      geometry.origin_z_comoving =
          domain.origin_comoving[2] + static_cast<double>(spec.origin[2]) * geometry.dz_comoving;
      m_gas.emplace_back(geometry.cellCount());
      m_faces.emplace_back(geometry);
    }
  }

  void initialize(const GasProfile& profile, std::array<double, 3> uniform_b,
                  const cosmosim::mhd::MhdEdgePotential& potential) {
    for (std::size_t index = 0; index < m_specs.size(); ++index) {
      MhdFaceFluxStorage& faces = m_faces[index];
      const double divergence = cosmosim::mhd::seedFaceFlux(
          faces.geometry(), uniform_b, potential, faces.fluxX(), faces.fluxY(), faces.fluxZ());
      CHUI_REQUIRE(divergence < 1.0e-12);
      const MhdPatchGeometry& g = faces.geometry();
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            const std::array<double, 3> x{
                g.origin_x_comoving + (static_cast<double>(i) + 0.5) * g.dx_comoving,
                g.origin_y_comoving + (static_cast<double>(j) + 0.5) * g.dy_comoving,
                g.origin_z_comoving + (static_cast<double>(k) + 0.5) * g.dz_comoving};
            const GasPrimitive w = profile(x);
            const std::array<double, 3> b = faces.cellFieldComoving(i, j, k);
            MhdConservedState state{};
            state.rho_comoving = w.rho;
            state.momentum_density_x_comoving = w.rho * w.velocity[0];
            state.momentum_density_y_comoving = w.rho * w.velocity[1];
            state.momentum_density_z_comoving = w.rho * w.velocity[2];
            state.total_energy_density_comoving = w.pressure / (k_gamma - 1.0) +
                0.5 * w.rho *
                    (w.velocity[0] * w.velocity[0] + w.velocity[1] * w.velocity[1] +
                     w.velocity[2] * w.velocity[2]) +
                0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            state.metal_mass_density_comoving = w.rho * w.metal_fraction;
            m_gas[index].storeGas(g.cellIndex(i, j, k), state);
          }
        }
      }
    }
  }

  [[nodiscard]] std::vector<MhdLevelPatchBinding> bindings(std::int32_t rank) {
    std::vector<MhdLevelPatchBinding> out;
    for (std::size_t index = 0; index < m_specs.size(); ++index) {
      const PatchSpec& spec = m_specs[index];
      if (spec.rank != rank) {
        continue;
      }
      MhdLevelPatchBinding binding{};
      binding.patch_id = spec.id;
      binding.geometry_generation = 1U;
      binding.level = spec.level;
      binding.origin_cell = spec.origin;
      binding.geometry = m_faces[index].geometry();
      binding.gas = &m_gas[index];
      binding.faces = cosmosim::mhd::makeMutableFaceFluxView(m_faces[index], spec.id, 1U, spec.level);
      binding.owner_rank = rank;
      out.push_back(binding);
    }
    return out;
  }

  [[nodiscard]] std::vector<MhdRemotePatchDescriptor> remote(std::int32_t rank) const {
    std::vector<MhdRemotePatchDescriptor> out;
    for (const PatchSpec& spec : m_specs) {
      if (spec.rank == rank) {
        continue;
      }
      out.push_back({spec.id, 1U, spec.level, spec.origin, spec.cells, spec.rank});
    }
    return out;
  }

  // Exact sums over all leaves (independent of the stepper).
  [[nodiscard]] std::array<double, 5> totals() const {
    std::array<double, 5> sum{};
    for (std::size_t index = 0; index < m_specs.size(); ++index) {
      const MhdPatchGeometry& g = m_faces[index].geometry();
      const double volume = g.cellVolume();
      for (std::size_t cell = 0; cell < g.cellCount(); ++cell) {
        const MhdConservedState state = m_gas[index].loadGas(cell);
        sum[0] += state.rho_comoving * volume;
        sum[1] += state.momentum_density_x_comoving * volume;
        sum[2] += state.momentum_density_y_comoving * volume;
        sum[3] += state.momentum_density_z_comoving * volume;
        sum[4] += state.total_energy_density_comoving * volume;
      }
    }
    return sum;
  }

  [[nodiscard]] std::size_t size() const noexcept { return m_specs.size(); }
  [[nodiscard]] MhdGasStateSoa& gas(std::size_t index) { return m_gas[index]; }
  [[nodiscard]] MhdFaceFluxStorage& faces(std::size_t index) { return m_faces[index]; }
  [[nodiscard]] const MhdLevelDomain& domain() const noexcept { return m_domain; }

  // Bitwise snapshot of every lane (for atomicity checks).
  [[nodiscard]] std::vector<double> snapshot() const {
    std::vector<double> out;
    for (std::size_t index = 0; index < m_specs.size(); ++index) {
      for (std::size_t lane = 0; lane < MhdGasStateSoa::k_lane_count; ++lane) {
        const auto values = m_gas[index].lane(lane);
        out.insert(out.end(), values.begin(), values.end());
      }
      for (const auto values : {m_faces[index].fluxX(), m_faces[index].fluxY(), m_faces[index].fluxZ()}) {
        out.insert(out.end(), values.begin(), values.end());
      }
    }
    return out;
  }

 private:
  MhdLevelDomain m_domain;
  std::array<double, 3> m_base_spacing;
  std::vector<PatchSpec> m_specs;
  std::vector<MhdGasStateSoa> m_gas;
  std::vector<MhdFaceFluxStorage> m_faces;
};

GasPrimitive smoothProfile(std::array<double, 3> x) {
  GasPrimitive w{};
  w.rho = 1.0 + 0.2 * std::sin(k_two_pi * x[0]) * std::cos(k_two_pi * x[1]);
  w.velocity = {0.3, -0.1 * std::sin(k_two_pi * x[2]), 0.05};
  w.pressure = 0.6 + 0.1 * std::cos(k_two_pi * x[0]);
  w.metal_fraction = 0.01;
  return w;
}

MhdStageContext isolated(double t, double dt) {
  return cosmosim::mhd::test::isolatedInterval(t, dt);
}

double maxDifference(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  CHUI_REQUIRE(lhs.size() == rhs.size());
  double maximum = 0.0;
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    maximum = std::max(maximum, std::abs(lhs[i] - rhs[i]));
  }
  return maximum;
}

void runSteps(MhdLevelStepper& stepper, int steps, double dt) {
  double t = 0.0;
  for (int step = 0; step < steps; ++step) {
    const MhdLevelAdvanceResult result = stepper.advance(isolated(t, dt), {});
    CHUI_REQUIRE(result.accepted);
    CHUI_REQUIRE(result.divergence_max_normalized <= 1.0e-11);
    t += dt;
  }
}

// --- Non-uniform extents, nonzero origin, batch invariance -----------------

void testNonUniformExtentsAndOrigin() {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {16, 8, 8};
  const std::array<double, 3> spacing{1.0 / 16, 1.0 / 8, 1.0 / 8};
  Hierarchy single(domain, spacing, {{7, 0, {0, 0, 0}, {16, 8, 8}}});
  Hierarchy split(domain, spacing,
                  {{31, 0, {0, 0, 0}, {6, 8, 8}}, {5, 0, {6, 0, 0}, {4, 8, 8}},
                   {19, 0, {10, 0, 0}, {6, 8, 8}}});
  MhdLevelDomain shifted_domain = domain;
  shifted_domain.origin_comoving = {10.0, -3.0, 5.0};
  Hierarchy shifted(shifted_domain, spacing,
                    {{31, 0, {0, 0, 0}, {6, 8, 8}}, {5, 0, {6, 0, 0}, {4, 8, 8}},
                     {19, 0, {10, 0, 0}, {6, 8, 8}}});
  const auto potential = cosmosim::mhd::fieldLoopPotential(1.0e-3, 0.3, {0.5, 0.5, 0.5});
  single.initialize(smoothProfile, {0.05, 0.02, 0.0}, potential);
  split.initialize(smoothProfile, {0.05, 0.02, 0.0}, potential);
  // The shifted hierarchy carries identical cell data (profile evaluated at the
  // unshifted positions) so only the origin bookkeeping differs.
  shifted.initialize([](std::array<double, 3> x) {
                       return smoothProfile({x[0] - 10.0, x[1] + 3.0, x[2] - 5.0});
                     },
                     {0.05, 0.02, 0.0},
                     cosmosim::mhd::fieldLoopPotential(1.0e-3, 0.3, {10.5, -2.5, 5.5}));
  MhdLevelStepper a(MhdNumericsPolicy{}, domain, single.bindings(0));
  MhdLevelStepper b(MhdNumericsPolicy{}, domain, split.bindings(0));
  MhdLevelStepperConfig one_slot{};
  one_slot.batch_patches = 1U;
  MhdLevelStepper c(MhdNumericsPolicy{}, shifted_domain, shifted.bindings(0), {}, one_slot);
  const double dt = 0.5 * a.estimateStableTimeStep(isolated(0.0, 1.0), {});
  runSteps(a, 3, dt);
  runSteps(b, 3, dt);
  runSteps(c, 3, dt);
  const std::array<double, 5> ta = single.totals();
  const std::array<double, 5> tb = split.totals();
  for (std::size_t q = 0; q < 5U; ++q) {
    CHUI_REQUIRE(std::abs(ta[q] - tb[q]) <= 1.0e-12 * std::max(1.0, std::abs(ta[q])));
  }
  // Split vs shifted-origin split with one batch slot: identical arithmetic.
  CHUI_REQUIRE(maxDifference(split.snapshot(), shifted.snapshot()) <= 1.0e-12);
}

// --- Two-level leaf tiling ---------------------------------------------------

Hierarchy makeTwoLevel(std::int32_t fine_rank = 0, std::int32_t coarse_rank = 0) {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {16, 8, 8};
  // Level 0 leaves x in [0,4) and [12,16); level 1 leaf covers base x in [4,12).
  return Hierarchy(domain, {1.0 / 16, 1.0 / 8, 1.0 / 8},
                   {{40, 0, {0, 0, 0}, {4, 8, 8}, coarse_rank},
                    {11, 0, {12, 0, 0}, {4, 8, 8}, coarse_rank},
                    {23, 1, {8, 0, 0}, {16, 16, 16}, fine_rank}});
}

void testTwoLevelConservationAndCt() {
  Hierarchy h = makeTwoLevel();
  // Uniform field (exact interface consistency) plus a gas pulse crossing
  // the coarse/fine interfaces.
  h.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0));
  CHUI_REQUIRE(stepper.levelCount() == 2);
  CHUI_REQUIRE(stepper.coarseFineInterfaceFaceCount() > 0U);
  CHUI_REQUIRE(stepper.validateCanonicalConsistency() <= 1.0e-12);
  const std::array<double, 5> begin = h.totals();
  const double dt = 0.5 * stepper.estimateStableTimeStep(isolated(0.0, 1.0), {});
  runSteps(stepper, 4, dt);
  const std::array<double, 5> end = h.totals();
  for (std::size_t q = 0; q < 5U; ++q) {
    // G04: closed periodic conservation (no sources, no floors).
    CHUI_REQUIRE(std::abs(end[q] - begin[q]) <= 1.0e-12 * std::max(1.0, std::abs(begin[q])));
  }
  // Coarse interface faces equal the sum of the fine faces after every step.
  CHUI_REQUIRE(stepper.validateCanonicalConsistency() <= 1.0e-12);
}

void testTwoLevelUniformInvariance() {
  Hierarchy h = makeTwoLevel();
  h.initialize(
      [](std::array<double, 3>) {
        GasPrimitive w{};
        w.rho = 1.3;
        w.velocity = {0.2, -0.1, 0.05};
        w.pressure = 0.7;
        w.metal_fraction = 0.02;
        return w;
      },
      {0.1, -0.2, 0.3}, {});
  const std::vector<double> before = h.snapshot();
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0));
  const double dt = 0.5 * stepper.estimateStableTimeStep(isolated(0.0, 1.0), {});
  runSteps(stepper, 3, dt);
  // Restriction, prolongation and the interface overrides reproduce a
  // uniform state exactly up to roundoff.
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) <= 1.0e-12);
}

// --- Transactions -------------------------------------------------------------

void testEntryMirrorMismatchIsReadOnly() {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {16, 8, 8};
  Hierarchy h(domain, {1.0 / 16, 1.0 / 8, 1.0 / 8},
              {{3, 0, {0, 0, 0}, {8, 8, 8}}, {9, 0, {8, 0, 0}, {8, 8, 8}}});
  h.initialize(smoothProfile, {0.1, 0.0, 0.0}, {});
  // Corrupt one shared x-face mirror (lower plane of patch 9 = upper of 3).
  h.faces(1).fluxX()[0] += 1.0e-6;
  const std::vector<double> before = h.snapshot();
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0));
  bool refused = false;
  try {
    (void)stepper.advance(isolated(0.0, 1.0e-4), {});
  } catch (const MhdError& error) {
    refused = error.code() == MhdErrorCode::kInvalidField;
  }
  CHUI_REQUIRE(refused);
  // Validation is read-only: the mismatch was neither overwritten nor rolled.
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) == 0.0);
  // The estimator does not normalize mirrors either.
  (void)stepper.estimateStableTimeStep(isolated(0.0, 1.0), {});
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) == 0.0);
}

void testExternalRetryCommitsNothing() {
  Hierarchy h = makeTwoLevel();
  h.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  const std::vector<double> before = h.snapshot();
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0));
  const double cfl_dt = stepper.estimateStableTimeStep(isolated(0.0, 1.0), {});
  MhdLevelAdvanceResult result{};
  bool threw = false;
  try {
    result = stepper.advance(isolated(0.0, 200.0 * cfl_dt), {});
  } catch (const MhdError& error) {
    threw = true;
    CHUI_REQUIRE(error.code() == MhdErrorCode::kNonPositiveState);
  }
  if (!threw) {
    CHUI_REQUIRE(!result.accepted);
    CHUI_REQUIRE(result.dt_suggested_code == 0.5 * result.dt_requested_code);
    CHUI_REQUIRE(result.rejected_attempts == 1U);
    // Accepted-only physics counters stay empty; attempted counters record cost.
    CHUI_REQUIRE(result.ideal.faces_solved == 0U);
    CHUI_REQUIRE(result.ideal_attempted.faces_solved > 0U ||
                 result.ideal_stage_evaluations_attempted > 0U);
  }
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) == 0.0);
}

// Provider that throws a foreign (non-MHD) exception after `limit` queries:
// a late failure after successful earlier stages.
class FailingProvider final : public cosmosim::mhd::MhdCoefficientProvider {
 public:
  explicit FailingProvider(std::size_t limit) : m_limit(limit) {}
  [[nodiscard]] cosmosim::mhd::MhdCoefficientProviderKind kind() const noexcept override {
    return cosmosim::mhd::MhdCoefficientProviderKind::kConstant;
  }
  [[nodiscard]] std::string provenanceId() const override { return "test_failing_provider"; }
  void validateAdmission() const override {}
  [[nodiscard]] cosmosim::mhd::MhdTransportCoefficients evaluate(
      std::size_t, const cosmosim::mhd::MhdCellPhysicalProperties&) const override {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (++m_calls > m_limit) {
      throw std::runtime_error("injected provider failure");
    }
    cosmosim::mhd::MhdTransportCoefficients c{};
    c.eta_ohmic_phys_cgs = 1.0e-3;
    c.valid = true;
    return c;
  }

 private:
  std::size_t m_limit;
  mutable std::size_t m_calls = 0U;
  mutable std::mutex m_mutex;
};

cosmosim::core::UnitSystem cgsUnits() {
  cosmosim::core::UnitSystem units{};
  units.length_unit = "cm";
  units.mass_unit = "g";
  units.velocity_unit = "cm/s";
  units.length_si_per_code = 1.0e-2;
  units.mass_si_per_code = 1.0e-3;
  units.velocity_si_per_code = 1.0e-2;
  return units;
}

void testForeignLateFailureRollsBack() {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {16, 8, 8};
  Hierarchy h(domain, {1.0 / 16, 1.0 / 8, 1.0 / 8},
              {{3, 0, {0, 0, 0}, {8, 8, 8}}, {9, 0, {8, 0, 0}, {8, 8, 8}}});
  h.initialize(smoothProfile, {0.1, 0.05, 0.0},
               cosmosim::mhd::circularAlfvenPotential(0.01, 1.0));
  const std::vector<double> before = h.snapshot();
  const cosmosim::core::UnitSystem units = cgsUnits();
  cosmosim::mhd::MhdPhysicalPropertyModel properties{};
  properties.units = &units;
  properties.mean_molecular_weight = 0.6;
  // Enough queries for the forecast and the first D half, not for the rest.
  FailingProvider provider(3U * 10U * 10U * 10U * 2U);
  const cosmosim::mhd::MhdNonIdealRateOperator rate(&provider, properties,
                                                    cosmosim::mhd::MhdStiffnessLimits{}, true,
                                                    false, false);
  MhdLevelAdvanceOptions options{};
  options.nonideal = &rate;
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0));
  bool refused = false;
  try {
    (void)stepper.advance(isolated(0.0, 1.0e-4), options);
  } catch (const MhdError& error) {
    // A foreign exception is agreed as a non-retryable MHD failure (or the
    // provider adapter maps it to MHD_BAD_COEFFICIENT); never retried.
    refused = error.code() == MhdErrorCode::kInvalidField ||
        error.code() == MhdErrorCode::kBadCoefficient;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) == 0.0);
}

void testMemoryRefusalBeforeAllocation() {
  Hierarchy h = makeTwoLevel();
  h.initialize(smoothProfile, {0.1, 0.0, 0.0}, {});
  MhdLevelStepperConfig config{};
  config.require_memory_admission = true;
  // Pass 09 (M07-08): the governor outlives every lease holder.
  cosmosim::core::MemoryGovernorPolicy policy{};
  policy.hard_limit_bytes = 4096U;
  cosmosim::core::MemoryGovernor governor(policy);
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, config);
  bool refused = false;
  try {
    stepper.admitMemory(governor, {});
  } catch (const MhdError& error) {
    refused = error.code() == MhdErrorCode::kMemoryBudgetExceeded;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(stepper.ownedCapacityBytes() == 0U);
  // Without admission a production-configured stepper refuses to allocate.
  refused = false;
  try {
    (void)stepper.advance(isolated(0.0, 1.0e-4), {});
  } catch (const MhdError& error) {
    refused = error.code() == MhdErrorCode::kMemoryBudgetExceeded;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(stepper.ownedCapacityBytes() == 0U);
  // The honest plan separates level-resident state from batch scratch.
  const cosmosim::mhd::MhdLevelMemoryPlan plan = stepper.planMemory({});
  CHUI_REQUIRE(plan.level_resident_bytes > 0U && plan.batch_scratch_bytes > 0U);
  CHUI_REQUIRE(plan.active_cells == 2U * 4U * 8U * 8U + 16U * 16U * 16U);
}

// --- Two-rank equivalence through an in-process collective transport -------

// Pass 13 (M12-01/M12-03): in-process BOUNDED STREAMING exchange shared by
// the test hubs. Fragments are k_fragment_bytes (deliberately not a multiple
// of 8, so the stepper decoders cross value boundaries); a cap rejection or
// a consumer failure on any rank throws on every rank after the same barrier
// sequence. The receiver never sees a whole payload. NOT_RUN.
constexpr std::size_t k_fragment_bytes = 1000U;

template <class Hub>
void inProcessStreaming(Hub& hub, int rank, std::span<const std::span<const std::uint8_t>> send,
                        const cosmosim::mhd::MhdStreamingExchangeLimits& limits,
                        const cosmosim::mhd::MhdFragmentConsumer& consumer) {
  const auto me = static_cast<std::size_t>(rank);
  const auto agree_any = [&](bool local) {
    hub.m_flags[me] = local ? 1 : 0;
    hub.m_barrier.arrive_and_wait();
    bool any = false;
    for (const int flag : hub.m_flags) {
      any = any || flag != 0;
    }
    hub.m_barrier.arrive_and_wait();
    return any;
  };
  // The in-process transport keeps no round buffers of its own (fragments
  // are views into the sender's payload), so its live set is the caller's.
  std::uint64_t live = limits.coexisting_bytes + limits.consumer_staging_bytes;
  for (const auto& payload : send) {
    live += payload.size();
  }
  hub.m_views[me] = send;
  const bool over = send.size() != static_cast<std::size_t>(hub.m_size) ||
      (limits.communication_cap_bytes != 0U && live > limits.communication_cap_bytes);
  if (agree_any(over)) {
    throw std::runtime_error("in-process streaming exchange rejected (extent or cap) on a rank");
  }
  std::exception_ptr consumer_failure;
  for (int source = 0; source < hub.m_size; ++source) {
    if (source == rank) {
      continue;
    }
    const std::span<const std::uint8_t> payload =
        hub.m_views[static_cast<std::size_t>(source)][me];
    for (std::size_t offset = 0; offset < payload.size() && consumer_failure == nullptr;
         offset += k_fragment_bytes) {
      try {
        consumer(static_cast<std::size_t>(source), offset,
                 payload.subspan(offset, std::min(k_fragment_bytes, payload.size() - offset)));
      } catch (...) {
        consumer_failure = std::current_exception();
      }
    }
  }
  const bool any_failure = agree_any(consumer_failure != nullptr);  // views stay valid until here
  if (consumer_failure != nullptr) {
    std::rethrow_exception(consumer_failure);
  }
  if (any_failure) {
    throw std::runtime_error("in-process streaming exchange: consumer failure on a peer rank");
  }
}

class InProcessHub {
 public:
  explicit InProcessHub(int size) : m_size(size), m_barrier(size), m_outbox(size), m_u64(size),
                                    m_double(size), m_sums(size), m_views(size), m_flags(size, 0) {}
  int m_size;
  std::barrier<> m_barrier;
  std::vector<std::vector<std::vector<std::uint8_t>>> m_outbox;
  std::vector<std::uint64_t> m_u64;
  std::vector<double> m_double;
  std::vector<std::vector<double>> m_sums;
  std::vector<std::span<const std::span<const std::uint8_t>>> m_views;
  std::vector<int> m_flags;
};

class InProcessTransport final : public cosmosim::mhd::MhdHaloTransport {
 public:
  InProcessTransport(InProcessHub& hub, int rank) : m_hub(hub), m_rank(rank) {}
  [[nodiscard]] int rank() const noexcept override { return m_rank; }
  [[nodiscard]] int size() const noexcept override { return m_hub.m_size; }
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) override {
    m_hub.m_outbox[static_cast<std::size_t>(m_rank)] = send;
    m_hub.m_barrier.arrive_and_wait();
    std::vector<std::vector<std::uint8_t>> received(static_cast<std::size_t>(m_hub.m_size));
    for (int r = 0; r < m_hub.m_size; ++r) {
      if (r != m_rank) {
        received[static_cast<std::size_t>(r)] =
            m_hub.m_outbox[static_cast<std::size_t>(r)][static_cast<std::size_t>(m_rank)];
      }
    }
    m_hub.m_barrier.arrive_and_wait();
    return received;
  }
  void exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                         const cosmosim::mhd::MhdStreamingExchangeLimits& limits,
                         const cosmosim::mhd::MhdFragmentConsumer& consumer) override {
    inProcessStreaming(m_hub, m_rank, send, limits, consumer);
  }
  [[nodiscard]] std::uint64_t allreduceMaxUint64(std::uint64_t value) override {
    m_hub.m_u64[static_cast<std::size_t>(m_rank)] = value;
    m_hub.m_barrier.arrive_and_wait();
    const std::uint64_t result = *std::max_element(m_hub.m_u64.begin(), m_hub.m_u64.end());
    m_hub.m_barrier.arrive_and_wait();
    return result;
  }
  [[nodiscard]] double allreduceMinDouble(double value) override {
    m_hub.m_double[static_cast<std::size_t>(m_rank)] = value;
    m_hub.m_barrier.arrive_and_wait();
    const double result = *std::min_element(m_hub.m_double.begin(), m_hub.m_double.end());
    m_hub.m_barrier.arrive_and_wait();
    return result;
  }
  [[nodiscard]] double allreduceMaxDouble(double value) override {
    m_hub.m_double[static_cast<std::size_t>(m_rank)] = value;
    m_hub.m_barrier.arrive_and_wait();
    const double result = *std::max_element(m_hub.m_double.begin(), m_hub.m_double.end());
    m_hub.m_barrier.arrive_and_wait();
    return result;
  }
  void allreduceSumDoubles(std::span<double> values) override {
    m_hub.m_sums[static_cast<std::size_t>(m_rank)].assign(values.begin(), values.end());
    m_hub.m_barrier.arrive_and_wait();
    for (std::size_t i = 0; i < values.size(); ++i) {
      double sum = 0.0;
      for (int r = 0; r < m_hub.m_size; ++r) {
        sum += m_hub.m_sums[static_cast<std::size_t>(r)][i];  // rank order: deterministic
      }
      values[i] = sum;
    }
    m_hub.m_barrier.arrive_and_wait();
  }

 private:
  InProcessHub& m_hub;
  int m_rank;
};

void runTwoRanks(Hierarchy& h, double dt, int steps, std::uint64_t comm_budget_bytes = 0U,
                 std::array<std::uint64_t, 2>* rounds_out = nullptr,
                 std::array<std::uint64_t, 2>* phases_out = nullptr) {
  InProcessHub hub(2);
  std::array<std::exception_ptr, 2> failures{};
  std::array<std::thread, 2> threads;
  for (int rank = 0; rank < 2; ++rank) {
    threads[static_cast<std::size_t>(rank)] = std::thread([&, rank]() {
      try {
        InProcessTransport transport(hub, rank);
        MhdLevelStepperConfig config{};
        config.transport = &transport;
        // Pass 04 (M03-01): every rank receives the same (global) epoch.
        config.hierarchy_epoch = 0x5eedULL;
        if (comm_budget_bytes != 0U) {
          config.comm_budget_bytes = comm_budget_bytes;
        }
        MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank), h.remote(rank),
                                config);
        double t = 0.0;
        std::uint64_t rounds = 0U;
        std::uint64_t phases = 0U;
        for (int step = 0; step < steps; ++step) {
          const MhdLevelAdvanceResult result = stepper.advance(isolated(t, dt), {});
          CHUI_REQUIRE(result.accepted);
          rounds += result.exchange_rounds;
          phases += result.exchange_phases;
          t += dt;
        }
        if (rounds_out != nullptr) {
          (*rounds_out)[static_cast<std::size_t>(rank)] = rounds;
        }
        if (phases_out != nullptr) {
          (*phases_out)[static_cast<std::size_t>(rank)] = phases;
        }
      } catch (...) {
        failures[static_cast<std::size_t>(rank)] = std::current_exception();
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  for (const std::exception_ptr& failure : failures) {
    if (failure) {
      std::rethrow_exception(failure);
    }
  }
}

void testTwoRankEquivalence() {
  Hierarchy serial = makeTwoLevel();
  Hierarchy split = makeTwoLevel(/*fine_rank=*/1, /*coarse_rank=*/0);
  Hierarchy idle = makeTwoLevel(/*fine_rank=*/0, /*coarse_rank=*/0);  // rank 1 owns nothing
  for (Hierarchy* h : {&serial, &split, &idle}) {
    h->initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  }
  MhdLevelStepper reference(MhdNumericsPolicy{}, serial.domain(), serial.bindings(0));
  const double dt = 0.5 * reference.estimateStableTimeStep(isolated(0.0, 1.0), {});
  runSteps(reference, 2, dt);
  runTwoRanks(split, dt, 2);
  runTwoRanks(idle, dt, 2);
  // Same plan, same owners, same arithmetic order: bitwise agreement expected;
  // the gate tolerance is roundoff.
  CHUI_REQUIRE(maxDifference(serial.snapshot(), split.snapshot()) <= 1.0e-13);
  CHUI_REQUIRE(maxDifference(serial.snapshot(), idle.snapshot()) <= 1.0e-13);
}

// Pass 04 (M03-05, MP03): an artificially small per-rank communication
// budget forces every exchange phase into several deterministic destination
// rounds. The result must be BITWISE equal to the default-budget (single
// round) run, both ranks must execute the same round count, and the split
// run must use strictly more rounds. NOT_RUN.
void testBoundedExchangeRoundsMatchUnsplit() {
  Hierarchy unsplit = makeTwoLevel(/*fine_rank=*/1, /*coarse_rank=*/0);
  Hierarchy chunked = makeTwoLevel(/*fine_rank=*/1, /*coarse_rank=*/0);
  for (Hierarchy* h : {&unsplit, &chunked}) {
    h->initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  }
  Hierarchy serial = makeTwoLevel();
  serial.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  MhdLevelStepper probe(MhdNumericsPolicy{}, serial.domain(), serial.bindings(0));
  const double dt = 0.25 * probe.estimateStableTimeStep(isolated(0.0, 1.0), {});
  std::array<std::uint64_t, 2> unsplit_rounds{};
  std::array<std::uint64_t, 2> chunked_rounds{};
  std::array<std::uint64_t, 2> chunked_phases{};
  runTwoRanks(unsplit, dt, 2, 0U, &unsplit_rounds);
  // Campaign II WP06: pass 11/13 extended the MP03 check to the complete
  // round-PLANNING live set (proposals, flat payload, parsers, merge). With
  // the pass-04 budget of 4096 B that set alone is 12752 B on this fixture, so
  // the stepper correctly refuses before any round is formed. 8192 B is the
  // smallest power of two that admits planning here (fewer, larger rounds
  // shrink the proposal set) while still splitting every phase heavily
  // (measured: 112 chunked rounds vs 40 unsplit over 40 phases); the
  // round-split assertions below are unchanged.
  runTwoRanks(chunked, dt, 2, /*comm_budget_bytes=*/8192U, &chunked_rounds, &chunked_phases);
  CHUI_REQUIRE(maxDifference(unsplit.snapshot(), chunked.snapshot()) == 0.0);
  CHUI_REQUIRE(chunked_rounds[0] == chunked_rounds[1]);
  CHUI_REQUIRE(unsplit_rounds[0] == unsplit_rounds[1]);
  CHUI_REQUIRE(chunked_rounds[0] > unsplit_rounds[0]);
  CHUI_REQUIRE(chunked_rounds[0] > chunked_phases[0]);
}

// Pass 04 (M03-01): a payload whose header carries a stale hierarchy epoch
// (the two ranks were configured with different epochs, as a rank-local
// fingerprint would produce) is rejected coherently on BOTH ranks before the
// interval commits anything. NOT_RUN.
void testStaleEpochRejectedCollectively() {
  Hierarchy split = makeTwoLevel(/*fine_rank=*/1, /*coarse_rank=*/0);
  split.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  const auto before = split.snapshot();
  InProcessHub hub(2);
  std::array<bool, 2> rejected{false, false};
  std::array<std::thread, 2> threads;
  for (int rank = 0; rank < 2; ++rank) {
    threads[static_cast<std::size_t>(rank)] = std::thread([&, rank]() {
      InProcessTransport transport(hub, rank);
      MhdLevelStepperConfig config{};
      config.transport = &transport;
      config.hierarchy_epoch = rank == 0 ? 0x1111ULL : 0x2222ULL;  // deliberately stale peer
      MhdLevelStepper stepper(MhdNumericsPolicy{}, split.domain(), split.bindings(rank),
                              split.remote(rank), config);
      try {
        (void)stepper.advance(isolated(0.0, 1.0e-4), {});
      } catch (const MhdError& error) {
        rejected[static_cast<std::size_t>(rank)] =
            error.code() == MhdErrorCode::kMpiEpochMismatch ||
            std::string(error.what()).find("collective failure") != std::string::npos;
      } catch (...) {
        rejected[static_cast<std::size_t>(rank)] = true;
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  CHUI_REQUIRE(rejected[0] && rejected[1]);
  CHUI_REQUIRE(maxDifference(before, split.snapshot()) == 0.0);  // nothing committed
}


// ===========================================================================
// Pass 05 (M05-01): POSITIVE governed admission of the production level
// stepper. The plan, the measured retained capacity and the governor charge
// are compared independently; the twelve face-signal lanes (speed+/speed-/two
// R-UCT corrections per normal) are recomputed here from the lattice
// formula, not from the library descriptor. NOT_RUN.
// ===========================================================================

std::uint64_t testLane(std::uint64_t count) {
  return count == 0U ? 0U : ((count * 8U + 63U) / 64U) * 64U;
}

struct GovernedCase {
  std::array<std::int64_t, 3> cells{};
  std::int32_t patches_along_x = 1;
  cosmosim::mhd::MhdReconstructionMode reconstruction = cosmosim::mhd::MhdReconstructionMode::kPpm;
  bool hall = false;
  bool ohmic = false;
  std::uint32_t batch_patches = 1U;
  // Campaign II WP06: the shape's honest plan exceeds the 512 B/cell MP02 cap;
  // admission must refuse it (under an unlimited governor) before allocating.
  bool expect_mp02_refusal = false;
};

cosmosim::core::UnitSystem cgsTestUnits() {
  cosmosim::core::UnitSystem units{};
  units.length_unit = "cm";
  units.mass_unit = "g";
  units.velocity_unit = "cm/s";
  units.length_si_per_code = 1.0e-2;
  units.mass_si_per_code = 1.0e-3;
  units.velocity_si_per_code = 1.0e-2;
  return units;
}

Hierarchy makeRow(const std::array<std::int64_t, 3>& cells, std::int32_t count,
                  const std::vector<std::int32_t>& ranks = {}) {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {cells[0] * count, cells[1], cells[2]};
  std::vector<PatchSpec> specs;
  for (std::int32_t p = 0; p < count; ++p) {
    const std::int32_t rank = ranks.empty() ? 0 : ranks[static_cast<std::size_t>(p)];
    specs.push_back({static_cast<std::uint64_t>(100 + p), 0, {cells[0] * p, 0, 0}, cells, rank});
  }
  return Hierarchy(domain,
                   {1.0 / static_cast<double>(domain.cells[0]),
                    1.0 / static_cast<double>(domain.cells[1]),
                    1.0 / static_cast<double>(domain.cells[2])},
                   std::move(specs));
}

// Independent expected face-signal bytes of one batch slot (max over shapes).
std::uint64_t expectedSlotSignalBytes(const std::array<std::int64_t, 3>& c, bool nonideal) {
  std::array<std::uint64_t, 12> counts{};
  for (std::size_t a = 0; a < 3U; ++a) {
    const auto n = static_cast<std::uint64_t>(c[a]);
    const auto t1 = static_cast<std::uint64_t>(c[(a + 1U) % 3U]);
    const auto t2 = static_cast<std::uint64_t>(c[(a + 2U) % 3U]);
    for (std::size_t lane = 0; lane < 4U; ++lane) {
      counts[4U * a + lane] = (n + 1U) * (t1 + 2U) * (t2 + 2U);
    }
  }
  if (nonideal) {  // three x-normal donors also host the (n+2)^3 coefficients
    const auto padded = static_cast<std::uint64_t>((c[0] + 2) * (c[1] + 2) * (c[2] + 2));
    for (std::size_t lane = 0; lane < 3U; ++lane) {
      counts[lane] = std::max(counts[lane], padded);
    }
  }
  std::uint64_t bytes = 0U;
  for (const std::uint64_t count : counts) {
    bytes += testLane(count);
  }
  return bytes;
}

// Independent expected level-resident bytes of one patch (periodic domain:
// no boundary-flux integrals).
std::uint64_t expectedResidentBytes(const std::array<std::int64_t, 3>& c, bool nonideal,
                                    bool super, bool rkl_emf_in_slot) {
  const auto nx = static_cast<std::uint64_t>(c[0]);
  const auto ny = static_cast<std::uint64_t>(c[1]);
  const auto nz = static_cast<std::uint64_t>(c[2]);
  const std::uint64_t cells = nx * ny * nz;
  const std::uint64_t gas6 = 6U * testLane(cells);
  const std::uint64_t faces3 =
      testLane((nx + 1U) * ny * nz) + testLane(nx * (ny + 1U) * nz) + testLane(nx * ny * (nz + 1U));
  const std::uint64_t edges3 = testLane(nx * (ny + 1U) * (nz + 1U)) +
      testLane((nx + 1U) * ny * (nz + 1U)) + testLane((nx + 1U) * (ny + 1U) * nz);
  const std::array<std::uint64_t, 3> planes{ny * nz, nx * nz, nx * ny};
  std::uint64_t gas_records = 0U;
  std::uint64_t energy_records = 0U;
  for (const std::uint64_t plane : planes) {
    gas_records += 2U * testLane(6U * plane);
    energy_records += 2U * testLane(plane);
  }
  // rollback gas+faces, stage-0 faces, increment, EMF, records (+ stage-0 gas
  // only with a non-ideal operator).
  std::uint64_t bytes = (gas6 + faces3) + faces3 + gas6 + edges3 + gas_records;
  if (nonideal) {
    bytes += 2U * testLane(cells) + energy_records;  // pass 06: stage-0 energy lane + rate
  }
  if (super) {
    bytes += faces3 + 2U * testLane(cells) + (rkl_emf_in_slot ? 0U : edges3);
  }
  return bytes;
}

void runGovernedAdmission(const GovernedCase& c) {
  Hierarchy h = makeRow(c.cells, c.patches_along_x);
  h.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  const std::vector<double> before = h.snapshot();
  MhdNumericsPolicy policy{};
  policy.reconstruction = c.reconstruction;
  MhdLevelStepperConfig config{};
  config.require_memory_admission = true;
  config.batch_patches = c.batch_patches;
  // Pass 09 (M07-08): governor storage precedes the stepper (lease holder);
  // the finite limit depends on the stepper's plan, so it is emplaced later.
  std::optional<cosmosim::core::MemoryGovernor> governor_storage;
  MhdLevelStepper stepper(policy, h.domain(), h.bindings(0), {}, config);
  const cosmosim::core::UnitSystem units = cgsTestUnits();
  cosmosim::mhd::ConstantMhdCoefficientProvider provider(c.ohmic ? 1.0e-3 : 0.0,
                                                         c.hall ? 1.0e-4 : 0.0, 0.0);
  provider.validateAdmission();
  cosmosim::mhd::MhdPhysicalPropertyModel properties{};
  properties.units = &units;
  properties.mean_molecular_weight = 0.6;
  const cosmosim::mhd::MhdNonIdealRateOperator rate(&provider, properties,
                                                    cosmosim::mhd::MhdStiffnessLimits{}, c.ohmic,
                                                    c.hall, false);
  MhdLevelAdvanceOptions options{};
  const bool nonideal = c.hall || c.ohmic;
  if (nonideal) {
    options.nonideal = &rate;
  }
  const cosmosim::mhd::MhdLevelMemoryPlan plan = stepper.planMemory(options);
  // Plan vs independent lattice formulas.
  CHUI_REQUIRE(plan.slot_signal_bytes == expectedSlotSignalBytes(c.cells, nonideal));
  CHUI_REQUIRE(plan.level_resident_bytes ==
               static_cast<std::uint64_t>(c.patches_along_x) *
                   expectedResidentBytes(c.cells, nonideal, c.ohmic,
                                         static_cast<std::uint32_t>(c.patches_along_x) <=
                                             c.batch_patches));
  if (c.expect_mp02_refusal) {
    CHUI_REQUIRE(plan.bytesPerActiveCell() > 512.0);
    cosmosim::core::MemoryGovernor& unlimited =
        governor_storage.emplace(cosmosim::core::MemoryGovernorPolicy{});
    bool refused = false;
    try {
      stepper.admitMemory(unlimited, options);
    } catch (const MhdError& error) {
      refused = error.code() == MhdErrorCode::kMemoryBudgetExceeded &&
          std::string(error.what()).find("MP02") != std::string::npos;
    }
    CHUI_REQUIRE(refused);
    CHUI_REQUIRE(stepper.ownedCapacityBytes() == 0U);
    CHUI_REQUIRE(unlimited.snapshot().committed_bytes == 0U);
    CHUI_REQUIRE(unlimited.snapshot().reserved_bytes == 0U);
    CHUI_REQUIRE(maxDifference(before, h.snapshot()) == 0.0);
    return;
  }
  CHUI_REQUIRE(plan.bytesPerActiveCell() <= 512.0);  // MP02 cap, not raised
  const std::uint64_t required = plan.phasePlusScratchBytes() + plan.topology_bytes;
  cosmosim::core::MemoryGovernorPolicy governor_policy{};
  governor_policy.hard_limit_bytes = required + 4096U;
  cosmosim::core::MemoryGovernor& governor = governor_storage.emplace(governor_policy);
  const std::uint64_t committed_before = governor.snapshot().committed_bytes +
      governor.snapshot().reserved_bytes;
  stepper.admitMemory(governor, options);
  CHUI_REQUIRE(stepper.ownedCapacityBytes() == 0U);  // admission never allocates
  const double dt = 0.25 * stepper.estimateStableTimeStep(isolated(0.0, 1.0), options);
  const MhdLevelAdvanceResult first = stepper.advance(isolated(0.0, dt), options);
  CHUI_REQUIRE(first.accepted);
  const cosmosim::mhd::MhdLevelCapacityBreakdown measured = stepper.measuredCapacity();
  // Measured vs plan, family by family (MhdDoubleArray lanes are exact; the
  // two std::vector item buffers may only round up, never exceed the plan).
  CHUI_REQUIRE(measured.level_resident_bytes == plan.level_resident_bytes);
  CHUI_REQUIRE(measured.max_slot_signal_bytes == plan.slot_signal_bytes);
  CHUI_REQUIRE(measured.batch_scratch_bytes <= plan.batch_scratch_bytes);
  CHUI_REQUIRE(stepper.ownedCapacityBytes() <= plan.phasePlusScratchBytes());
  // Governor charge vs plan (phase + scratch + topology; no communication on
  // one rank).
  const cosmosim::core::MemoryGovernorSnapshot after = governor.snapshot();
  CHUI_REQUIRE(after.committed_bytes + after.reserved_bytes - committed_before == required);
  // A second interval never grows retained capacity.
  const std::uint64_t retained = stepper.ownedCapacityBytes();
  const MhdLevelAdvanceResult second = stepper.advance(isolated(dt, dt), options);
  CHUI_REQUIRE(second.accepted);
  CHUI_REQUIRE(stepper.ownedCapacityBytes() == retained);
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) > 0.0);  // it really advanced
}

void testGovernedLevelAdmissionPositive() {
  using cosmosim::mhd::MhdReconstructionMode;
  // 32^3 PPM / PLM ideal, one patch, one slot (formula: 443.7 / 425.6 B/cell).
  runGovernedAdmission({{32, 32, 32}, 1, MhdReconstructionMode::kPpm, false, false, 1U});
  runGovernedAdmission({{32, 32, 32}, 1, MhdReconstructionMode::kPlmMc, false, false, 1U});
  // 32^3 PPM Hall-only non-ideal (no super-stepping lanes): 503.5 B/cell.
  runGovernedAdmission({{32, 32, 32}, 1, MhdReconstructionMode::kPpm, true, false, 1U});
  // Pass 06: SINGLE-patch 32^3 PPM Ohmic RKL2 reference admission (formula
  // 504.3 B/cell: stage-0 energy-only image, L(Y0) EMF in the slot).
  runGovernedAdmission({{32, 32, 32}, 1, MhdReconstructionMode::kPpm, false, true, 1U});
  // Campaign II WP06: two PLM Ohmic RKL2 patches sharing ONE slot. With fewer
  // slots than patches the L(Y_0) EMF cannot be lent from the slots (pass 06),
  // so every patch carries level-resident edge lanes: at 32^3 the honest plan
  // is 520.75 B/cell and MP02 refuses it (this pass-06 source-only fixture was
  // never executed before WP06). The shared-slot path is exercised at
  // 64 x 32 x 32 per patch (503.2 B/cell); the 32^3 shape is a refusal case.
  runGovernedAdmission({{64, 32, 32}, 2, MhdReconstructionMode::kPlmMc, false, true, 1U});
  runGovernedAdmission({{32, 32, 32}, 2, MhdReconstructionMode::kPlmMc, false, true, 1U, true});
  // Rectangular 64 x 32 x 16 PPM ideal: 457.6 B/cell.
  runGovernedAdmission({{64, 32, 16}, 1, MhdReconstructionMode::kPpm, false, false, 1U});
  // Multibatch: four 32^3 PPM patches in two slots. Campaign II WP06: the
  // former 16^3 multibatch shape plans 568.6 B/cell; like the single 16^3
  // PPM patch refused in testGovernedLevelAdmissionTightRefusal (548 B/cell),
  // it exceeds MP02, so it is kept as a refusal case.
  runGovernedAdmission({{32, 32, 32}, 4, MhdReconstructionMode::kPpm, false, false, 2U});
  runGovernedAdmission({{16, 16, 16}, 4, MhdReconstructionMode::kPpm, false, false, 2U, true});
}

// Tight budget: one byte short of the honest requirement refuses BEFORE any
// allocation or mutation; the governor holds nothing afterwards. A shape
// whose corrected plan exceeds the 512 B/cell cap (one 16^3 PPM patch with
// its own slot: 548 B/cell by formula) is refused by MP02 under an unlimited
// governor - the cap is a contract, not a tunable.
void testGovernedLevelAdmissionTightRefusal() {
  Hierarchy h = makeRow({32, 32, 32}, 1);
  h.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  const std::vector<double> before = h.snapshot();
  MhdLevelStepperConfig config{};
  config.require_memory_admission = true;
  config.batch_patches = 1U;
  std::optional<cosmosim::core::MemoryGovernor> governor_storage;  // outlives the stepper
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, config);
  const cosmosim::mhd::MhdLevelMemoryPlan plan = stepper.planMemory({});
  cosmosim::core::MemoryGovernorPolicy policy{};
  policy.hard_limit_bytes = plan.phasePlusScratchBytes() + plan.topology_bytes - 1U;
  cosmosim::core::MemoryGovernor& governor = governor_storage.emplace(policy);
  bool refused = false;
  try {
    stepper.admitMemory(governor, {});
  } catch (const MhdError& error) {
    refused = error.code() == MhdErrorCode::kMemoryBudgetExceeded;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(stepper.ownedCapacityBytes() == 0U);
  CHUI_REQUIRE(governor.snapshot().committed_bytes == 0U);
  CHUI_REQUIRE(governor.snapshot().reserved_bytes == 0U);
  CHUI_REQUIRE(maxDifference(before, h.snapshot()) == 0.0);

  Hierarchy small = makeRow({16, 16, 16}, 1);
  small.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  cosmosim::core::MemoryGovernor unlimited(cosmosim::core::MemoryGovernorPolicy{});
  MhdLevelStepper over(MhdNumericsPolicy{}, small.domain(), small.bindings(0), {}, config);
  CHUI_REQUIRE(over.planMemory({}).bytesPerActiveCell() > 512.0);
  refused = false;
  try {
    over.admitMemory(unlimited, {});
  } catch (const MhdError& error) {
    refused = error.code() == MhdErrorCode::kMemoryBudgetExceeded &&
        std::string(error.what()).find("MP02") != std::string::npos;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(over.ownedCapacityBytes() == 0U);
}

// ===========================================================================
// Pass 05 (M05-02/M05-03): bounded retained communication and collective
// preparation safety through an in-process transport that VERIFIES every
// collective is the same operation on every rank (a mismatch is recorded and
// thrown on all ranks instead of silently mixing payloads). NOT_RUN.
// ===========================================================================

class CheckedHub {
 public:
  explicit CheckedHub(int size)
      : m_size(size), m_barrier(size), m_outbox(size), m_u64(size), m_double(size), m_sums(size),
        m_kind(size, 0), m_views(size), m_flags(size, 0) {}
  int m_size;
  std::barrier<> m_barrier;
  std::vector<std::vector<std::vector<std::uint8_t>>> m_outbox;
  std::vector<std::uint64_t> m_u64;
  std::vector<double> m_double;
  std::vector<std::vector<double>> m_sums;
  std::vector<int> m_kind;
  std::vector<std::span<const std::span<const std::uint8_t>>> m_views;
  std::vector<int> m_flags;
  std::atomic<bool> m_mismatch{false};
};

class CheckedTransport final : public cosmosim::mhd::MhdHaloTransport {
 public:
  CheckedTransport(CheckedHub& hub, int rank) : m_hub(hub), m_rank(rank) {}
  [[nodiscard]] int rank() const noexcept override { return m_rank; }
  [[nodiscard]] int size() const noexcept override { return m_hub.m_size; }
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) override {
    check(1);
    m_hub.m_outbox[static_cast<std::size_t>(m_rank)] = send;
    m_hub.m_barrier.arrive_and_wait();
    std::vector<std::vector<std::uint8_t>> received(static_cast<std::size_t>(m_hub.m_size));
    for (int r = 0; r < m_hub.m_size; ++r) {
      if (r != m_rank) {
        received[static_cast<std::size_t>(r)] =
            m_hub.m_outbox[static_cast<std::size_t>(r)][static_cast<std::size_t>(m_rank)];
      }
    }
    m_hub.m_barrier.arrive_and_wait();
    return received;
  }
  void exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                         const cosmosim::mhd::MhdStreamingExchangeLimits& limits,
                         const cosmosim::mhd::MhdFragmentConsumer& consumer) override {
    check(6);
    inProcessStreaming(m_hub, m_rank, send, limits, consumer);
  }
  [[nodiscard]] std::uint64_t allreduceMaxUint64(std::uint64_t value) override {
    check(2);
    m_hub.m_u64[static_cast<std::size_t>(m_rank)] = value;
    m_hub.m_barrier.arrive_and_wait();
    const std::uint64_t result = *std::max_element(m_hub.m_u64.begin(), m_hub.m_u64.end());
    m_hub.m_barrier.arrive_and_wait();
    return result;
  }
  [[nodiscard]] double allreduceMinDouble(double value) override {
    check(3);
    m_hub.m_double[static_cast<std::size_t>(m_rank)] = value;
    m_hub.m_barrier.arrive_and_wait();
    const double result = *std::min_element(m_hub.m_double.begin(), m_hub.m_double.end());
    m_hub.m_barrier.arrive_and_wait();
    return result;
  }
  [[nodiscard]] double allreduceMaxDouble(double value) override {
    check(4);
    m_hub.m_double[static_cast<std::size_t>(m_rank)] = value;
    m_hub.m_barrier.arrive_and_wait();
    const double result = *std::max_element(m_hub.m_double.begin(), m_hub.m_double.end());
    m_hub.m_barrier.arrive_and_wait();
    return result;
  }
  void allreduceSumDoubles(std::span<double> values) override {
    check(5);
    m_hub.m_sums[static_cast<std::size_t>(m_rank)].assign(values.begin(), values.end());
    m_hub.m_barrier.arrive_and_wait();
    for (std::size_t i = 0; i < values.size(); ++i) {
      double sum = 0.0;
      for (int r = 0; r < m_hub.m_size; ++r) {
        sum += m_hub.m_sums[static_cast<std::size_t>(r)][i];
      }
      values[i] = sum;
    }
    m_hub.m_barrier.arrive_and_wait();
  }

 private:
  void check(int kind) {
    m_hub.m_kind[static_cast<std::size_t>(m_rank)] = kind;
    m_hub.m_barrier.arrive_and_wait();
    bool same = true;
    for (const int other : m_hub.m_kind) {
      same = same && other == kind;
    }
    m_hub.m_barrier.arrive_and_wait();
    if (!same) {
      m_hub.m_mismatch = true;
      throw std::logic_error("collective operation mismatch between ranks");
    }
  }
  CheckedHub& m_hub;
  int m_rank;
};

// Runs `body(rank, transport)` on `world` threads; rethrows the first failure.
template <class Body>
void runRanks(int world, Body&& body, CheckedHub* hub_out = nullptr) {
  CheckedHub local_hub(world);
  CheckedHub& hub = hub_out != nullptr ? *hub_out : local_hub;
  std::vector<std::exception_ptr> failures(static_cast<std::size_t>(world));
  std::vector<std::thread> threads;
  for (int rank = 0; rank < world; ++rank) {
    threads.emplace_back([&, rank]() {
      try {
        CheckedTransport transport(hub, rank);
        body(rank, transport);
      } catch (...) {
        failures[static_cast<std::size_t>(rank)] = std::current_exception();
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  CHUI_REQUIRE(!hub.m_mismatch);
  for (const std::exception_ptr& failure : failures) {
    if (failure) {
      std::rethrow_exception(failure);
    }
  }
}

struct DistributedRun {
  std::vector<std::uint64_t> rounds;
  std::vector<std::uint64_t> phases;
  std::vector<std::uint64_t> peak;
  std::vector<std::uint64_t> comm_capacity;
  std::vector<std::uint64_t> reservation;
};

// Governed (when `governed`) distributed run of `steps` intervals.
DistributedRun runDistributed(Hierarchy& h, int world, double dt, int steps,
                              std::uint64_t comm_budget_bytes, bool governed) {
  DistributedRun run;
  run.rounds.assign(static_cast<std::size_t>(world), 0U);
  run.phases.assign(static_cast<std::size_t>(world), 0U);
  run.peak.assign(static_cast<std::size_t>(world), 0U);
  run.comm_capacity.assign(static_cast<std::size_t>(world), 0U);
  run.reservation.assign(static_cast<std::size_t>(world), 0U);
  runRanks(world, [&](int rank, CheckedTransport& transport) {
    MhdLevelStepperConfig config{};
    config.transport = &transport;
    config.hierarchy_epoch = 0xfeedULL;
    config.comm_budget_bytes = comm_budget_bytes;
    config.require_memory_admission = governed;
    config.batch_patches = 2U;
    cosmosim::core::MemoryGovernor governor(cosmosim::core::MemoryGovernorPolicy{});
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank), h.remote(rank),
                            config);
    cosmosim::mhd::MhdResourceLimits limits{};
    limits.scratch_bytes_per_active_cell = 1U << 20U;  // MP02 is not under test here
    if (governed) {
      stepper.admitMemory(governor, {}, limits);
      run.reservation[static_cast<std::size_t>(rank)] = stepper.planMemory({}).communication_bytes;
    }
    double t = 0.0;
    for (int step = 0; step < steps; ++step) {
      const MhdLevelAdvanceResult result = stepper.advance(isolated(t, dt), {});
      CHUI_REQUIRE(result.accepted);
      run.rounds[static_cast<std::size_t>(rank)] += result.exchange_rounds;
      run.phases[static_cast<std::size_t>(rank)] += result.exchange_phases;
      run.peak[static_cast<std::size_t>(rank)] =
          std::max(run.peak[static_cast<std::size_t>(rank)], result.communication_peak_bytes);
      t += dt;
    }
    run.comm_capacity[static_cast<std::size_t>(rank)] =
        stepper.measuredCapacity().communication_bytes;
  });
  return run;
}

// Multi-peer alternation: four 16^3 patches on ranks {0, 1, 2, 0} plus a
// fourth, zero-work rank. Rank 0 exchanges with rank 1 through one patch and
// with rank 2 through the other, so successive rounds are dominated by
// different peers. Under a budget that forces many rounds: (a) bitwise
// agreement with the serial and the unsplit run, (b) identical round counts on
// every rank (zero-work rank included), (c) per-round high water within the
// budget and within the admitted reservation on every rank, (d) retained
// communication capacity after the run within the budget. NOT_RUN.
void testMultiPeerBoundedCommunication() {
  const std::array<std::int64_t, 3> cells{16, 16, 16};
  Hierarchy serial = makeRow(cells, 4);
  Hierarchy unsplit = makeRow(cells, 4, {0, 1, 2, 0});
  Hierarchy chunked = makeRow(cells, 4, {0, 1, 2, 0});
  for (Hierarchy* h : {&serial, &unsplit, &chunked}) {
    h->initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  }
  MhdLevelStepper reference(MhdNumericsPolicy{}, serial.domain(), serial.bindings(0));
  const double dt = 0.25 * reference.estimateStableTimeStep(isolated(0.0, 1.0), {});
  runSteps(reference, 2, dt);
  const DistributedRun full =
      runDistributed(unsplit, 4, dt, 2, cosmosim::mhd::k_mhd_default_comm_budget_bytes_per_rank,
                     /*governed=*/true);
  // One 16^3 PPM ghost slab: 3 x 16 x 16 x 9 values -> 110,592 model bytes;
  // 192 KiB admits every single item but splits every phase.
  constexpr std::uint64_t k_budget = 192U * 1024U;
  const DistributedRun split = runDistributed(chunked, 4, dt, 2, k_budget, /*governed=*/true);
  CHUI_REQUIRE(maxDifference(serial.snapshot(), unsplit.snapshot()) <= 1.0e-13);
  CHUI_REQUIRE(maxDifference(unsplit.snapshot(), chunked.snapshot()) == 0.0);
  for (int rank = 0; rank < 4; ++rank) {
    const auto r = static_cast<std::size_t>(rank);
    CHUI_REQUIRE(split.rounds[r] == split.rounds[0]);
    CHUI_REQUIRE(full.rounds[r] == full.rounds[0]);
    CHUI_REQUIRE(split.peak[r] <= k_budget);
    CHUI_REQUIRE(split.peak[r] <= split.reservation[r]);
    CHUI_REQUIRE(split.reservation[r] <= k_budget);
    CHUI_REQUIRE(split.comm_capacity[r] <= k_budget);
  }
  CHUI_REQUIRE(split.rounds[0] > full.rounds[0]);
  CHUI_REQUIRE(split.rounds[0] > split.phases[0]);
}

// One large destination: a 48 x 16 x 16 patch on rank 0 receives the ghost
// slabs of two 16^3 neighbours on rank 1 (both x sides, periodic). Its total
// per-destination demand exceeds the budget while every single item fits, so
// the pass-04 destination partition refused it as irreducible; the pass-05
// item partition subdivides inside the destination, is admitted, and is
// bitwise identical to the unsplit exchange. NOT_RUN.
void testLargeDestinationSubdivision() {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {80, 16, 16};
  const std::vector<PatchSpec> specs{{7, 0, {0, 0, 0}, {48, 16, 16}, 0},
                                     {8, 0, {48, 0, 0}, {16, 16, 16}, 1},
                                     {9, 0, {64, 0, 0}, {16, 16, 16}, 1}};
  const std::array<double, 3> spacing{1.0 / 80.0, 1.0 / 16.0, 1.0 / 16.0};
  Hierarchy unsplit(domain, spacing, specs);
  Hierarchy chunked(domain, spacing, specs);
  for (Hierarchy* h : {&unsplit, &chunked}) {
    h->initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  }
  Hierarchy serial(domain, spacing, specs);
  serial.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  std::vector<MhdLevelPatchBinding> all = serial.bindings(0);
  for (MhdLevelPatchBinding& binding : serial.bindings(1)) {
    binding.owner_rank = 0;
    all.push_back(binding);
  }
  MhdLevelStepper reference(MhdNumericsPolicy{}, serial.domain(), std::move(all));
  const double dt = 0.25 * reference.estimateStableTimeStep(isolated(0.0, 1.0), {});
  constexpr std::uint64_t k_budget = 160U * 1024U;
  const DistributedRun full = runDistributed(
      unsplit, 2, dt, 1, cosmosim::mhd::k_mhd_default_comm_budget_bytes_per_rank, true);
  const DistributedRun split = runDistributed(chunked, 2, dt, 1, k_budget, true);
  CHUI_REQUIRE(maxDifference(unsplit.snapshot(), chunked.snapshot()) == 0.0);
  CHUI_REQUIRE(split.rounds[0] == split.rounds[1]);
  CHUI_REQUIRE(split.rounds[0] > full.rounds[0]);
  for (std::size_t r = 0; r < 2U; ++r) {
    CHUI_REQUIRE(split.peak[r] <= k_budget);
  }
}

// M05-03: a fallible LOCAL preparation step fails on rank 1 only, at every
// seam that precedes a collective (round planning inside admitMemory, packing
// and receive inside an interval). Every rank must refuse with an MhdError,
// no collective may be mismatched (CheckedTransport), nothing is committed to
// the hierarchy, and the governed stepper allocates nothing before
// admission succeeds. NOT_RUN.
void testOneRankPreparationFailureAgreed() {
  // Pass 13: "rounds.consume" / "exchange.consume" fail INSIDE the streaming
  // collective (first fragment of a source on rank 1); CheckedTransport
  // proves every rank still executes the identical collective sequence.
  for (const std::string seam : {"rounds.proposals", "rounds.staging", "rounds.union",
                                 "rounds.consume", "exchange.packing", "exchange.consume",
                                 "exchange.receive"}) {
    Hierarchy split = makeTwoLevel(/*fine_rank=*/1, /*coarse_rank=*/0);
    split.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
    const std::vector<double> before = split.snapshot();
    const bool planning = seam.rfind("rounds.", 0) == 0;
    std::array<bool, 2> refused{false, false};
    std::array<std::uint64_t, 2> owned{1U, 1U};
    CheckedHub hub(2);
    runRanks(
        2,
        [&](int rank, CheckedTransport& transport) {
          MhdLevelStepperConfig config{};
          config.transport = &transport;
          config.hierarchy_epoch = 0xabcULL;
          config.require_memory_admission = planning;
          if (rank == 1) {
            config.test_fault_injection = [seam](std::string_view at) {
              if (at == seam) {
                throw std::runtime_error("injected rank-local preparation failure");
              }
            };
          }
          cosmosim::core::MemoryGovernor governor(cosmosim::core::MemoryGovernorPolicy{});
          MhdLevelStepper stepper(MhdNumericsPolicy{}, split.domain(), split.bindings(rank),
                                  split.remote(rank), config);
          cosmosim::mhd::MhdResourceLimits limits{};
          limits.scratch_bytes_per_active_cell = 1U << 20U;
          try {
            if (planning) {
              stepper.admitMemory(governor, {}, limits);
            }
            (void)stepper.advance(isolated(0.0, 1.0e-4), {});
          } catch (const MhdError&) {
            refused[static_cast<std::size_t>(rank)] = true;
          }
          owned[static_cast<std::size_t>(rank)] = planning ? stepper.ownedCapacityBytes() : 0U;
        },
        &hub);
    CHUI_REQUIRE(refused[0] && refused[1]);
    CHUI_REQUIRE(owned[0] == 0U && owned[1] == 0U);
    CHUI_REQUIRE(maxDifference(before, split.snapshot()) == 0.0);
  }
}


// Pass 05/06 (M03-02): the accepted per-stage face mass integrals are the
// exact mass bookkeeping of the gas update (rho^{n+1} - rho^n = -div(I0/2 + I1)). For every cell of every leaf of the
// two-level hierarchy, (rho_new - rho_old) V equals the net I_f A_f through
// its six faces from the leaf's own integral lanes (interior faces from the
// sweep, boundary faces from the reconciled records, coarse faces covered by
// fine leaves carrying the fine sum). A rejected attempt leaves zero lanes.
// NOT_RUN.
void testFaceMassIntegralsMatchGasUpdate() {
  Hierarchy h = makeTwoLevel();
  h.initialize(smoothProfile, {0.1, 0.05, 0.02}, {});
  std::vector<std::vector<double>> rho_before;
  for (std::size_t p = 0; p < h.size(); ++p) {
    const auto lane = h.gas(p).lane(0);
    rho_before.emplace_back(lane.begin(), lane.end());
  }
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0));
  MhdLevelAdvanceOptions options{};
  options.produce_face_mass_integrals = true;
  const double dt = 0.5 * stepper.estimateStableTimeStep(isolated(0.0, 1.0), options);
  const MhdLevelAdvanceResult result = stepper.advance(isolated(0.0, dt), options);
  CHUI_REQUIRE(result.accepted);
  for (std::size_t p = 0; p < h.size(); ++p) {
    const MhdPatchGeometry& g = h.faces(p).geometry();
    const std::array<std::size_t, 3> n{g.nx, g.ny, g.nz};
    const std::array<double, 3> area{g.faceAreaX(), g.faceAreaY(), g.faceAreaZ()};
    const auto& stage0 = stepper.faceMassIntegral(p, 0U);  // dt F0 / a
    const auto& stage1 = stepper.faceMassIntegral(p, 1U);  // (dt/2) F1 / a
    const auto rho = h.gas(p).lane(0);
    for (std::size_t k = 0; k < n[2]; ++k) {
      for (std::size_t j = 0; j < n[1]; ++j) {
        for (std::size_t i = 0; i < n[0]; ++i) {
          double net = 0.0;
          for (std::size_t axis = 0; axis < 3U; ++axis) {
            std::array<std::size_t, 3> lo{i, j, k};
            std::array<std::size_t, 3> hi = lo;
            hi[axis] += 1U;
            const auto index = [&](const std::array<std::size_t, 3>& c) {
              return axis == 0U ? g.faceIndexX(c[0], c[1], c[2])
                                : (axis == 1U ? g.faceIndexY(c[0], c[1], c[2])
                                              : g.faceIndexZ(c[0], c[1], c[2]));
            };
            const auto mass = [&](const std::array<std::size_t, 3>& c) {
              return 0.5 * stage0[axis][index(c)] + stage1[axis][index(c)];  // SSPRK2
            };
            net += (mass(lo) - mass(hi)) * area[axis];
          }
          const std::size_t cell = g.cellIndex(i, j, k);
          const double change = (rho[cell] - rho_before[p][cell]) * g.cellVolume();
          CHUI_REQUIRE(std::abs(change - net) <= 1.0e-13 * g.cellVolume());
        }
      }
    }
  }
}


// Pass 05 (M03-10/M05-05): composite two-level stochastic seed. The seed is
// applied leaf by leaf WITHOUT the finest-lattice wrapper; the closed-form
// edge integrals must still give coarse/fine interface consistency within
// the strict entry tolerance (validateCanonicalConsistency), bitwise
// reproducibility for one random seed, a different field for another seed,
// roundoff additivity of a split edge, the exact Hermitian mode count and a
// saturating work forecast. The magnetized shock reverses B_y exactly.
// NOT_RUN.
void testCompositeStochasticSeedAndShock() {
  using cosmosim::mhd::MhdAxis;
  const std::array<double, 3> box{1.0, 1.0, 1.0};
  const auto potential = cosmosim::mhd::stochasticSeedPotential(box, 4, 0.05, -1.5, 77U);
  Hierarchy a = makeTwoLevel();
  Hierarchy b = makeTwoLevel();
  Hierarchy c = makeTwoLevel();
  a.initialize(smoothProfile, {0.1, 0.0, 0.0}, potential);
  b.initialize(smoothProfile, {0.1, 0.0, 0.0}, potential);
  c.initialize(smoothProfile, {0.1, 0.0, 0.0},
               cosmosim::mhd::stochasticSeedPotential(box, 4, 0.05, -1.5, 78U));
  CHUI_REQUIRE(maxDifference(a.snapshot(), b.snapshot()) == 0.0);
  CHUI_REQUIRE(maxDifference(a.snapshot(), c.snapshot()) > 0.0);
  MhdLevelStepper stepper(MhdNumericsPolicy{}, a.domain(), a.bindings(0));
  CHUI_REQUIRE(stepper.validateCanonicalConsistency() <= 1.0e-12);
  // Additivity of the closed form on a split edge.
  for (const MhdAxis axis : {MhdAxis::kX, MhdAxis::kY, MhdAxis::kZ}) {
    const std::array<double, 3> start{0.125, 0.375, 0.6875};
    std::array<double, 3> mid = start;
    mid[static_cast<std::size_t>(axis)] += 0.0625;
    const double whole = potential(axis, start, 0.125);
    const double halves = potential(axis, start, 0.0625) + potential(axis, mid, 0.0625);
    CHUI_REQUIRE(std::abs(whole - halves) <= 1.0e-14 * std::max(1.0, std::abs(whole)));
  }
  CHUI_REQUIRE(cosmosim::mhd::stochasticSeedModeCount(1) == 3U);
  CHUI_REQUIRE(cosmosim::mhd::stochasticSeedModeCount(2) == 16U);
  CHUI_REQUIRE(cosmosim::mhd::stochasticSeedWork(64, std::numeric_limits<std::uint64_t>::max()) ==
               std::numeric_limits<std::uint64_t>::max());
  // Magnetized shock: B_y = +0.75 left of x = 0.5, -0.75 right of it.
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {8, 4, 4};
  Hierarchy shock(domain, {1.0 / 8.0, 0.25, 0.25}, {{1, 0, {0, 0, 0}, {8, 4, 4}, 0}});
  shock.initialize(smoothProfile, {1.0, 0.0, 0.0},
                   cosmosim::mhd::magnetizedShockPotential(0.75, 0.5));
  const MhdPatchGeometry& g = shock.faces(0).geometry();
  for (std::size_t i = 0; i < g.nx; ++i) {
    const std::array<double, 3> b_cell = shock.faces(0).cellFieldComoving(i, 1, 1);
    const double expected = (static_cast<double>(i) + 0.5) / 8.0 < 0.5 ? 0.75 : -0.75;
    CHUI_REQUIRE(std::abs(b_cell[1] - expected) <= 1.0e-13);
    CHUI_REQUIRE(std::abs(b_cell[0] - 1.0) <= 1.0e-13);
  }
}

}  // namespace

int main() {
  testNonUniformExtentsAndOrigin();
  testTwoLevelConservationAndCt();
  testTwoLevelUniformInvariance();
  testEntryMirrorMismatchIsReadOnly();
  testExternalRetryCommitsNothing();
  testForeignLateFailureRollsBack();
  testMemoryRefusalBeforeAllocation();
  testTwoRankEquivalence();
  testBoundedExchangeRoundsMatchUnsplit();
  testStaleEpochRejectedCollectively();
  // Pass 05 (M05-01/02/03).
  testGovernedLevelAdmissionPositive();
  testGovernedLevelAdmissionTightRefusal();
  testMultiPeerBoundedCommunication();
  testLargeDestinationSubdivision();
  testOneRankPreparationFailureAgreed();
  testFaceMassIntegralsMatchGasUpdate();
  testCompositeStochasticSeedAndShock();
  return 0;
}

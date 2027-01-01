// Source-only Pass 13B MPI fixtures with the workflow's actual transport,
// finite governors and MhdLevelStepper::admitMemory. NOT_RUN.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <mpi.h>

#include "../support/test_require.hpp"
#include "../unit/mhd/mhd_test_fixtures.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"
#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/mhd/mhd_geometry.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace {

using namespace cosmosim::mhd;
using cosmosim::mhd::test::GasPrimitive;

constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_two_pi = 6.283185307179586476925286766559;

using cosmosim::core::MemoryClass;
using cosmosim::core::MemoryGovernor;
using cosmosim::core::MemoryGovernorPolicy;
using cosmosim::parallel::MpiContext;
using cosmosim::workflows::internal::MpiMhdHaloTransport;

constexpr std::uint64_t k_small_budget = 64U * 1024U;
constexpr std::uint64_t k_governor_limit = 256U * 1024U * 1024U;
constexpr std::size_t k_communication_class = static_cast<std::size_t>(MemoryClass::kCommunication);

void requireAll(const MpiContext& mpi, bool condition, const char* message) {
  if (mpi.allreduceMaxUint64(condition ? 0U : 1U) != 0U) throw std::runtime_error(message);
}

GasPrimitive profile(std::array<double, 3> x) {
  GasPrimitive w{};
  w.rho = 1.0 + 0.2 * std::sin(k_two_pi * x[0]) * std::cos(k_two_pi * x[1]);
  w.velocity = {0.3, -0.1 * std::sin(k_two_pi * x[2]), 0.05};
  w.pressure = 0.6 + 0.1 * std::cos(k_two_pi * x[0]);
  w.metal_fraction = 0.01;
  return w;
}

// Each rank stores a fixture copy of every leaf but binds only its own.
struct PatchSpec {
  std::int32_t owner;
  std::int32_t level;
  std::array<std::int64_t, 3> origin;
  std::array<std::int64_t, 3> cells;
};

struct Row {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  std::vector<PatchSpec> patches;
  std::vector<MhdGasStateSoa> gas;
  std::vector<MhdFaceFluxStorage> faces;

  // `current` adds B_y = a sin(2 pi x) (from A_z) so Ohmic diffusion acts.
  explicit Row(std::array<std::int32_t, 4> owners, bool mixed = false, bool current = false) {
    if (mixed) {
      domain.cells = {80, 24, 24};
      // The level-1 region covers base cells [32,48), with one coarse leaf on
      // each side. It is tiled by four leaves of the coarse leaf size: a batch
      // slot is sized by the largest local leaf, so equal leaves keep every
      // ownership split (including one rank owning all of them) within the
      // default MP02 per-cell budget.
      patches = {{owners[0], 0, {0, 0, 0}, {32, 24, 24}},
                 {owners[1], 1, {64, 0, 0}, {32, 24, 24}},
                 {owners[0], 0, {48, 0, 0}, {32, 24, 24}},
                 {owners[1], 1, {64, 24, 0}, {32, 24, 24}},
                 {owners[1], 1, {64, 0, 24}, {32, 24, 24}},
                 {owners[1], 1, {64, 24, 24}, {32, 24, 24}}};
    } else {
      domain.cells = {128, 24, 24};
      for (std::size_t p = 0; p < owners.size(); ++p) {
        patches.push_back({owners[p], 0, {static_cast<std::int64_t>(32U * p), 0, 0}, {32, 24, 24}});
      }
    }
    fill(current);
  }
  // B15: a 16^3 box cut into `slabs` x-slabs, one per rank. This is the root
  // layout of a 16^3 cube run on 1, 2 and 4 ranks.
  explicit Row(std::int32_t slabs) {
    domain.cells = {16, 16, 16};
    for (std::int32_t p = 0; p < slabs; ++p) {
      patches.push_back({p, 0, {16 / slabs * p, 0, 0}, {16 / slabs, 16, 16}});
    }
    fill(false);
  }
  void fill(bool current) {
    gas.reserve(patches.size());
    faces.reserve(patches.size());
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const auto& spec = patches[p];
      MhdPatchGeometry g{};
      g.nx = static_cast<std::size_t>(spec.cells[0]);
      g.ny = static_cast<std::size_t>(spec.cells[1]);
      g.nz = static_cast<std::size_t>(spec.cells[2]);
      const auto refinement = static_cast<double>(1U << spec.level);
      g.dx_comoving = 1.0 / (refinement * static_cast<double>(domain.cells[0]));
      g.dy_comoving = 1.0 / (refinement * static_cast<double>(domain.cells[1]));
      g.dz_comoving = 1.0 / (refinement * static_cast<double>(domain.cells[2]));
      g.origin_x_comoving = static_cast<double>(spec.origin[0]) * g.dx_comoving;
      g.origin_y_comoving = static_cast<double>(spec.origin[1]) * g.dy_comoving;
      g.origin_z_comoving = static_cast<double>(spec.origin[2]) * g.dz_comoving;
      gas.emplace_back(g.cellCount());
      faces.emplace_back(g);
      MhdEdgePotential potential{};
      if (current) {
        potential = [](MhdAxis axis, std::array<double, 3> start, double length) {
          return axis == MhdAxis::kZ ? 0.2 * std::cos(k_two_pi * start[0]) / k_two_pi * length : 0.0;
        };
      }
      (void)seedFaceFlux(g, {0.1, 0.05, 0.02}, potential, faces[p].fluxX(), faces[p].fluxY(),
                         faces[p].fluxZ());
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            const std::array<double, 3> x{g.origin_x_comoving + (i + 0.5) * g.dx_comoving,
                                          g.origin_y_comoving + (j + 0.5) * g.dy_comoving,
                                          g.origin_z_comoving + (k + 0.5) * g.dz_comoving};
            const GasPrimitive w = profile(x);
            const std::array<double, 3> b = faces[p].cellFieldComoving(i, j, k);
            MhdConservedState state{};
            state.rho_comoving = w.rho;
            state.momentum_density_x_comoving = w.rho * w.velocity[0];
            state.momentum_density_y_comoving = w.rho * w.velocity[1];
            state.momentum_density_z_comoving = w.rho * w.velocity[2];
            state.total_energy_density_comoving =
                w.pressure / (k_gamma - 1.0) +
                0.5 * w.rho * (w.velocity[0] * w.velocity[0] + w.velocity[1] * w.velocity[1] +
                               w.velocity[2] * w.velocity[2]) +
                0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            state.metal_mass_density_comoving = w.rho * w.metal_fraction;
            gas[p].storeGas(g.cellIndex(i, j, k), state);
          }
        }
      }
    }
  }
  // Dual energy: the same flow with thermal energy at about 1e-6 of the total,
  // and the entropy lane rho s = p rho^(1 - gamma).
  void makeColdDualEnergy(bool streams = false) {
    constexpr double cold_pressure = 6.0e-7;
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const MhdPatchGeometry g = faces[p].geometry();
      gas[p].resize(g.cellCount(), true);
      for (std::size_t k = 0; k < g.nz; ++k) {
        for (std::size_t j = 0; j < g.ny; ++j) {
          for (std::size_t i = 0; i < g.nx; ++i) {
            const std::array<double, 3> x{g.origin_x_comoving + (i + 0.5) * g.dx_comoving,
                                          g.origin_y_comoving + (j + 0.5) * g.dy_comoving,
                                          g.origin_z_comoving + (k + 0.5) * g.dz_comoving};
            const std::size_t cell = g.cellIndex(i, j, k);
            double pressure = cold_pressure;
            if (streams) {
              // A strong shock of speed 1 at x = 0.5 running into cold gas,
              // carried at 10: each step's heat is below eta of E, so only the
              // sensor keeps it.
              const bool behind = x[0] < 0.5;
              const double rho = behind ? 4.0 : 1.0;
              const double speed = behind ? 10.75 : 10.0;
              pressure = behind ? 0.75 : cold_pressure;
              const std::array<double, 3> b = faces[p].cellFieldComoving(i, j, k);
              gas[p].rho()[cell] = rho;
              gas[p].momentumX()[cell] = rho * speed;
              gas[p].momentumY()[cell] = 0.0;
              gas[p].momentumZ()[cell] = 0.0;
              gas[p].totalEnergy()[cell] = pressure / (k_gamma - 1.0) + 0.5 * rho * speed * speed +
                  0.5 * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
              gas[p].metalMass()[cell] = 0.02 * rho;
            } else {
              gas[p].totalEnergy()[cell] += (cold_pressure - profile(x).pressure) / (k_gamma - 1.0);
            }
            gas[p].entropy()[cell] = pressure * std::pow(gas[p].rho()[cell], 1.0 - k_gamma);
          }
        }
      }
    }
  }
  [[nodiscard]] std::vector<MhdLevelPatchBinding> bindings(std::int32_t rank, bool all = false) {
    std::vector<MhdLevelPatchBinding> out;
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const auto& spec = patches[p];
      if (!all && spec.owner != rank) {
        continue;
      }
      MhdLevelPatchBinding binding{};
      binding.patch_id = 200U + p;
      binding.geometry_generation = 1U;
      binding.level = spec.level;
      binding.origin_cell = spec.origin;
      binding.geometry = faces[p].geometry();
      binding.gas = &gas[p];
      binding.faces = makeMutableFaceFluxView(faces[p], binding.patch_id, 1U, spec.level);
      binding.owner_rank = all ? 0 : rank;
      out.push_back(binding);
    }
    return out;
  }
  [[nodiscard]] std::vector<MhdRemotePatchDescriptor> remote(std::int32_t rank) const {
    std::vector<MhdRemotePatchDescriptor> out;
    for (std::size_t p = 0; p < patches.size(); ++p) {
      const auto& spec = patches[p];
      if (spec.owner != rank) {
        out.push_back({200U + p, 1U, spec.level, spec.origin, spec.cells, spec.owner});
      }
    }
    return out;
  }
  [[nodiscard]] std::vector<double> leaf(std::size_t p) const {
    std::vector<double> out;
    for (std::size_t lane = 0; lane < gas[p].laneCount(); ++lane) {
      const auto values = gas[p].lane(lane);
      out.insert(out.end(), values.begin(), values.end());
    }
    for (const auto values : {faces[p].fluxX(), faces[p].fluxY(), faces[p].fluxZ()}) {
      out.insert(out.end(), values.begin(), values.end());
    }
    return out;
  }
};

double maxDifference(const std::vector<double>& a, const std::vector<double>& b) {
  CHUI_REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<double>::infinity();
    }
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

std::array<std::int32_t, 4> ownersFor(int world) {
  if (world == 1) return {0, 0, 0, 0};
  if (world == 2) return {0, 1, 1, 1};  // unequal ownership
  return {0, 1, 2, 0};                  // rank 3 (and beyond) owns nothing
}

double localDifference(const Row& a, const Row& b, int rank) {
  double difference = 0.0;
  for (std::size_t p = 0; p < a.patches.size(); ++p) {
    if (a.patches[p].owner == rank) {
      difference = std::max(difference, maxDifference(a.leaf(p), b.leaf(p)));
    }
  }
  return difference;
}

MhdLevelStepperConfig configFor(MpiMhdHaloTransport& transport, MemoryGovernor& governor,
                                 std::uint64_t budget) {
  MhdLevelStepperConfig config{};
  config.transport = &transport;
  config.topology_governor = &governor;
  config.require_memory_admission = true;
  config.hierarchy_epoch = 0x6d68645f6d7069ULL;
  config.comm_budget_bytes = budget;
  return config;
}

void testBudgets(const MpiContext& mpi, MpiMhdHaloTransport& transport, bool mixed) {
  const int rank = transport.rank();
  const int world = transport.size();
  const auto owners = ownersFor(world);
  Row reference(owners, mixed);
  MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true));
  const auto probe = cosmosim::mhd::test::isolatedInterval(0.0, 1.0);
  const double dt = 0.25 * serial.estimateStableTimeStep(probe, {});
  const auto interval = cosmosim::mhd::test::isolatedInterval(0.0, dt);
  CHUI_REQUIRE(serial.advance(interval, {}).accepted);
  const auto serial_budget = serial.levelBudget(1.0);
  const auto slab_bytes = sizeof(double) * 9U *
      static_cast<std::uint64_t>(MhdNumericsPolicy{}.ghostCells()) * 24U * 24U;
  if (!mixed) CHUI_REQUIRE(slab_bytes > k_small_budget);  // logical bytes, excluding the header

  std::uint64_t full_rounds = 0U;
  for (const auto budget : {k_mhd_default_comm_budget_bytes_per_rank, std::uint64_t{192U * 1024U},
                            k_small_budget}) {
    if (mixed && budget == 192U * 1024U) continue;
    MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
    {
      Row row(owners, mixed);
      const auto config = configFor(transport, governor, budget);
      MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), config);
      stepper.admitMemory(governor, {});
      const auto plan = stepper.planMemory({});
      const auto admitted = governor.snapshot();
      requireAll(mpi, admitted.committed_by_class[k_communication_class] == plan.communication_pool_bytes,
                 "peer-table capacity must be committed at admission");
      constexpr std::uint64_t constrained_credit = 24U * 1024U;
      const bool constrain_host = world > 1 && rank == 0 && budget == 192U * 1024U;
      requireAll(mpi, !constrain_host || governor.availableAdmissionBytes() > constrained_credit,
                 "constrained rank lacks fixture headroom");
      if (constrain_host) {
        governor.setBaselineOwnedBytes(governor.availableAdmissionBytes() - constrained_credit);
      }
      const auto result = stepper.advance(interval, {});
      requireAll(mpi, result.accepted, "governed interval was not accepted");
      requireAll(mpi, world == 1 || (result.communication_peak_bytes > 0U &&
                                     result.communication_peak_bytes <= budget),
                 "combined communication high water outside the profile cap");
      const auto settled = governor.snapshot();
      requireAll(mpi, !constrain_host || result.communication_peak_bytes <=
          plan.communication_pool_bytes + constrained_credit, "rank ignored current governor credit");
      requireAll(mpi,
          settled.committed_by_class[k_communication_class] == stepper.measuredCapacity().communication_bytes &&
              settled.reserved_by_class[k_communication_class] == 0U &&
              settled.peak_accounted_bytes - settled.accounted_bytes == result.communication_peak_bytes -
                  settled.committed_by_class[k_communication_class],
          "reservation high water must match simultaneously live communication capacity");
      requireAll(mpi, localDifference(row, reference, rank) <= 1.0e-13,
                 "owned-leaf difference from serial exceeds 1e-13");
      const auto global = stepper.levelBudget(1.0);
      requireAll(mpi, std::abs(global.mass - serial_budget.mass) <= 1.0e-8 * serial_budget.mass &&
          std::abs(global.energy_total - serial_budget.energy_total) <=
              1.0e-8 * std::abs(serial_budget.energy_total), "rank-global conservation differs");
      requireAll(mpi, result.exchange_rounds == mpi.allreduceMaxUint64(result.exchange_rounds),
                 "ranks used different exchange-round counts");
      if (budget == k_mhd_default_comm_budget_bytes_per_rank) full_rounds = result.exchange_rounds;
      if (!mixed && world > 1 && budget == k_small_budget) {
        requireAll(mpi, result.exchange_rounds > full_rounds, "oversized halo was not subdivided");
      }
      // Re-admission of the same mode must reuse the existing coverage.
      stepper.admitMemory(governor, {});
      requireAll(mpi, governor.snapshot().accounted_bytes == settled.accounted_bytes,
                 "re-admission altered coverage of retained arrays");
    }
    governor.setBaselineOwnedBytes(0U);
    requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "stepper leaked reservations");
  }
}

// B15 (MHD-MP02): the thin slabs of a 16^3 box on 4 ranks (4 x 16 x 16, more
// imported halo cells than owned cells) are admitted within the unchanged
// 512 B per active cell, with what the production bridge adds (face mass
// integrals for composition transport and its six-lane gas staging), and every
// rank count reproduces the one-patch run.
void testThinSlabs(const MpiContext& mpi, MpiMhdHaloTransport& transport) {
  const int rank = transport.rank();
  const std::int32_t world = transport.size();
  MhdLevelAdvanceOptions options{};
  options.produce_face_mass_integrals = true;

  Row whole(std::int32_t{1});
  MhdLevelStepper serial(MhdNumericsPolicy{}, whole.domain, whole.bindings(0, true));
  const double dt = 0.25 *
      serial.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);

  MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  {
    Row row(world);
    auto config = configFor(transport, governor, k_mhd_default_comm_budget_bytes_per_rank);
    config.tiled_execution = true;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank),
                            config);
    const MhdPatchGeometry local = row.faces[static_cast<std::size_t>(rank)].geometry();
    MhdResourceLimits limits{};
    limits.external_phase_resident_bytes = 6U * mhdAlignedLaneBytes(local.cellCount());
    std::string refusal;
    try {
      stepper.admitMemory(governor, options, limits);
    } catch (const MhdError& error) {
      refusal = error.what();
    }
    if (rank == 0 && !refusal.empty()) std::cout << "refused: " << refusal << '\n';
    requireAll(mpi, refusal.empty(), "thin slab refused");
    const MhdLevelMemoryPlan plan = stepper.planMemory(options, limits);
    if (rank == 0) {
      std::cout << "thin slab np" << world << ": " << plan.bytesPerActiveCell()
                << " B per active cell, tile " << plan.tile_cells << '\n';
    }
    requireAll(mpi, plan.bytesPerActiveCell() <=
                   static_cast<double>(limits.scratch_bytes_per_active_cell),
               "admitted plan exceeds the per-cell limit");

    for (int step = 0; step < 3; ++step) {
      const auto interval = cosmosim::mhd::test::isolatedInterval(step * dt, dt);
      const bool expected = serial.advance(interval, options).accepted;
      const bool accepted = stepper.advance(interval, options).accepted;
      requireAll(mpi, expected && accepted, "thin-slab interval not accepted");
    }

    // Owned cells and faces (and the accepted face mass integrals) against the
    // same region of the one-patch run.
    const std::size_t p = static_cast<std::size_t>(rank);
    const std::size_t x0 = static_cast<std::size_t>(row.patches[p].origin[0]);
    const MhdPatchGeometry global = whole.faces[0].geometry();
    double difference = 0.0;
    const auto compare = [&](double a, double b) {
      difference = std::max(difference, std::isfinite(a) ? std::abs(a - b)
                                                         : std::numeric_limits<double>::infinity());
    };
    for (std::size_t k = 0; k < local.nz; ++k) {
      for (std::size_t j = 0; j < local.ny; ++j) {
        for (std::size_t i = 0; i < local.nx; ++i) {
          for (std::size_t lane = 0; lane < row.gas[p].laneCount(); ++lane) {
            compare(row.gas[p].lane(lane)[local.cellIndex(i, j, k)],
                    whole.gas[0].lane(lane)[global.cellIndex(x0 + i, j, k)]);
          }
        }
      }
    }
    const auto compareFaces = [&](std::size_t axis, std::span<const double> mine,
                                  std::span<const double> all) {
      const std::array<std::size_t, 3> n{local.nx + (axis == 0U ? 1U : 0U),
                                         local.ny + (axis == 1U ? 1U : 0U),
                                         local.nz + (axis == 2U ? 1U : 0U)};
      for (std::size_t k = 0; k < n[2]; ++k) {
        for (std::size_t j = 0; j < n[1]; ++j) {
          for (std::size_t i = 0; i < n[0]; ++i) {
            const std::size_t a = axis == 0U ? local.faceIndexX(i, j, k)
                : axis == 1U ? local.faceIndexY(i, j, k) : local.faceIndexZ(i, j, k);
            const std::size_t b = axis == 0U ? global.faceIndexX(x0 + i, j, k)
                : axis == 1U ? global.faceIndexY(x0 + i, j, k) : global.faceIndexZ(x0 + i, j, k);
            compare(mine[a], all[b]);
          }
        }
      }
    };
    compareFaces(0U, row.faces[p].fluxX(), whole.faces[0].fluxX());
    compareFaces(1U, row.faces[p].fluxY(), whole.faces[0].fluxY());
    compareFaces(2U, row.faces[p].fluxZ(), whole.faces[0].fluxZ());
    for (std::size_t stage = 0; stage < 2U; ++stage) {
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        compareFaces(axis, stepper.faceMassIntegral(0, stage)[axis].span(),
                     serial.faceMassIntegral(0, stage)[axis].span());
      }
    }
    if (rank == 0) std::cout << "thin slab np" << world << " difference " << difference << '\n';
    requireAll(mpi, difference <= 1.0e-13, "thin slabs differ from the one-patch run");
  }
  governor.setBaselineOwnedBytes(0U);
  requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "stepper leaked reservations");
}

// Dual-energy contract acceptance 7: ranks and refinement give the serial
// answer, within the admitted memory, and the ledger closes the total energy.
void testDualEnergy(const MpiContext& mpi, MpiMhdHaloTransport& transport, bool mixed,
                    bool nonideal, bool shock = false) {
  const int rank = transport.rank();
  const auto owners = ownersFor(transport.size());
  // entropy_shock_v1: the cold flow gets cold colliding streams along x, so the
  // sensor fires and reads across patch, rank and level faces.
  MhdDualEnergyThresholds thresholds{};
  thresholds.shock_sensor = shock;
  MhdLevelStepperConfig serial_config{};
  serial_config.dual_energy = thresholds;
  cosmosim::core::UnitSystem units{};
  units.length_unit = "cm";
  units.mass_unit = "g";
  units.velocity_unit = "cm/s";
  units.length_si_per_code = 1.0e-2;
  units.mass_si_per_code = 1.0e-3;
  units.velocity_si_per_code = 1.0e-2;
  MhdPhysicalPropertyModel model{};
  model.units = &units;
  model.mean_molecular_weight = 0.6;
  ConstantMhdCoefficientProvider provider(1.0e-3, 0.0, 1.0e-3);
  const MhdNonIdealRateOperator rate(&provider, model, MhdStiffnessLimits{}, true, false, true);
  MhdLevelAdvanceOptions options{};
  options.nonideal = nonideal ? &rate : nullptr;
  Row reference(owners, mixed, nonideal);
  reference.makeColdDualEnergy(shock);
  MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true), {},
                         serial_config);
  // The same flow without the sensor: it must differ, or nothing was sensed.
  Row blind(owners, mixed, nonideal);
  blind.makeColdDualEnergy(shock);
  MhdLevelStepperConfig blind_config{};
  blind_config.dual_energy = MhdDualEnergyThresholds{};
  MhdLevelStepper unsensed(MhdNumericsPolicy{}, blind.domain, blind.bindings(0, true), {},
                           blind_config);
  MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  {
    Row row(owners, mixed, nonideal);
    row.makeColdDualEnergy(shock);
    auto config = configFor(transport, governor, k_mhd_default_comm_budget_bytes_per_rank);
    config.dual_energy = thresholds;
    // As in production: the stepper picks tiles that fit MP02 (512 B/cell).
    config.tiled_execution = true;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank),
                            config);
    stepper.admitMemory(governor, options);
    // Shock case: steps small enough that entropy_v1 drops the shock heat.
    const double dt = (shock ? 0.005 : 0.25) *
        serial.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
    const double energy_begin = serial.levelBudget(1.0).energy_total;
    double booked = 0.0;
    std::uint64_t entropy_cells = 0U;
    for (int step = 0; step < 3; ++step) {
      const auto interval = cosmosim::mhd::test::isolatedInterval(step * dt, dt);
      const auto expected = serial.advance(interval, options);
      const auto result = stepper.advance(interval, options);
      requireAll(mpi, expected.accepted && result.accepted, "dual-energy interval not accepted");
      const double scale = std::abs(expected.dual_energy.absolute_kinetic_dominated);
      requireAll(mpi,
                 result.dual_energy.entropy_cells == expected.dual_energy.entropy_cells &&
                     std::abs(result.dual_energy.signed_kinetic_dominated -
                              expected.dual_energy.signed_kinetic_dominated) <= 1.0e-8 * scale,
                 "dual-energy ledger differs from serial");
      booked += result.dual_energy.signed_kinetic_dominated +
          result.dual_energy.signed_magnetic_dominated;
      entropy_cells += result.dual_energy.entropy_cells;
      if (shock) {
        requireAll(mpi, unsensed.advance(interval, options).accepted, "blind interval refused");
      }
    }
    if (shock) {
      double changed = 0.0;
      for (std::size_t p = 0; p < blind.patches.size(); ++p) {
        for (std::size_t c = 0; c < blind.faces[p].geometry().cellCount(); ++c) {
          changed = std::max(changed, std::abs(blind.gas[p].entropy()[c] -
                                               reference.gas[p].entropy()[c]));
        }
      }
      requireAll(mpi, changed > 1.0e-5, "the shock sensor never changed the state");
    }
    requireAll(mpi, entropy_cells > 0U, "cold flow never selected the entropy");
    // Cold flow amplifies round-off by about 1 / (thermal / E).
    requireAll(mpi, localDifference(row, reference, rank) <= 1.0e-8,
               "dual-energy owned-leaf difference from serial exceeds 1e-8");
    const double energy_end = stepper.levelBudget(1.0).energy_total;
    const double drift = energy_end - energy_begin;
    if (rank == 0) {
      std::cout << "dual energy shock=" << shock << " mixed=" << mixed << " nonideal=" << nonideal << " drift " << drift << " booked " << booked
                << " total " << energy_begin << '\n';
    }
    requireAll(mpi, std::abs(drift - booked) <= 1.0e-11 * energy_begin,
               "total energy does not close with the dual-energy ledger");
  }
  governor.setBaselineOwnedBytes(0U);
  requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "stepper leaked reservations");
}

void testRefusalAndRetry(const MpiContext& mpi, MpiMhdHaloTransport& transport) {
  if (transport.size() == 1) return;
  const int rank = transport.rank();
  const auto owners = ownersFor(transport.size());
  Row row(owners);
  const Row before(owners);
  Row reference(owners);
  MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true));
  const auto probe = cosmosim::mhd::test::isolatedInterval(0.0, 1.0);
  const auto interval = cosmosim::mhd::test::isolatedInterval(
      0.0, 0.25 * serial.estimateStableTimeStep(probe, {}));
  CHUI_REQUIRE(serial.advance(interval, {}).accepted);

  MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  auto config = configFor(transport, governor, k_small_budget);
  std::string_view fail_at;
  bool reached_later_halo = false;
  config.test_fault_injection = [&](std::string_view seam) {
    if (rank == 0 && seam == fail_at) {
      reached_later_halo = reached_later_halo || seam == "exchange.halo.consume_later";
      throw std::runtime_error("injected rank-local exchange failure");
    }
  };
  MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), config);
  const auto plan = stepper.planMemory({});
  const auto topology_charge = governor.snapshot().accounted_bytes;
  const auto needed = plan.level_resident_bytes + plan.batch_scratch_bytes + plan.communication_pool_bytes;
  requireAll(mpi, rank != 0 || needed + topology_charge < k_governor_limit,
             "admission-refusal fixture needs room for the original state");
  if (rank == 0) {
    // Phase and peer allocations fit exactly. The first transport metadata
    // claim then fails on only this rank.
    governor.setBaselineOwnedBytes(k_governor_limit - topology_charge - needed);
  }
  bool rejected = false;
  try {
    stepper.admitMemory(governor, {});
  } catch (const MhdError& error) {
    rejected = error.code() == MhdErrorCode::kMemoryBudgetExceeded;
  }
  requireAll(mpi, rejected && !stepper.memoryAdmitted(), "asymmetric minimum transport refusal was not atomic");
  governor.setBaselineOwnedBytes(0U);
  requireAll(mpi, governor.snapshot().accounted_bytes == topology_charge, "failed admission leaked coverage");
  stepper.admitMemory(governor, {});

  for (const auto seam : {"exchange.transport_entry", "exchange.halo.consume_later"}) {
    fail_at = seam;
    rejected = false;
    try {
      (void)stepper.advance(interval, {});
    } catch (const MhdError&) {
      rejected = true;
    }
    requireAll(mpi, rejected && localDifference(row, before, rank) == 0.0,
               "communication failure changed canonical state or stranded a rank");
    requireAll(mpi, governor.snapshot().committed_by_class[k_communication_class] == plan.communication_pool_bytes,
               "failed exchange retained wire storage");
  }
  requireAll(mpi, rank != 0 || reached_later_halo, "fault did not occur after an earlier halo fragment");
  fail_at = {};
  const auto result = stepper.advance(interval, {});
  requireAll(mpi, result.accepted && localDifference(row, reference, rank) <= 1.0e-13,
             "same-stepper retry carried stale halo or reconciliation state");

  // Receiver-side header mismatch on one participant is collective.
  MemoryGovernor epoch_governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  Row stale(owners);
  auto wrong_epoch = configFor(transport, epoch_governor, k_small_budget);
  wrong_epoch.hierarchy_epoch += rank == 0 ? 1U : 0U;
  MhdLevelStepper epoch_stepper(MhdNumericsPolicy{}, stale.domain, stale.bindings(rank),
                                stale.remote(rank), wrong_epoch);
  epoch_stepper.admitMemory(epoch_governor, {});
  rejected = false;
  try {
    (void)epoch_stepper.advance(interval, {});
  } catch (const MhdError&) {
    rejected = true;
  }
  requireAll(mpi, rejected && localDifference(stale, before, rank) == 0.0,
             "epoch mismatch failed to reject collectively");
}

// Pass 19 gap G3: real-MPI particle-closure lane. A temperature-dependent
// Ohmic provider (eta proportional to T) makes the per-cell closure mu enter
// the induction update; patches alternate between two compositions so every
// rank boundary (and, in the mixed row, the coarse/fine interface) carries
// the closure through the halo. Owned leaves must match a serial lane run.
class TemperatureOhmicProvider final : public MhdCoefficientProvider {
 public:
  [[nodiscard]] MhdCoefficientProviderKind kind() const noexcept override {
    return MhdCoefficientProviderKind::kConstant;
  }
  [[nodiscard]] std::string provenanceId() const override { return "test_temperature_ohmic"; }
  void validateAdmission() const override {}
  [[nodiscard]] MhdTransportCoefficients evaluate(std::size_t,
                                                  const MhdCellPhysicalProperties& p) const override {
    MhdTransportCoefficients c{};
    c.eta_ohmic_phys_cgs = 1.0e-3 * p.temperature_k / m_reference_temperature_k;
    c.valid = true;
    return c;
  }
  double m_reference_temperature_k = 1.0;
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

struct LaneFixture {
  cosmosim::core::UnitSystem units = cgsUnits();
  TemperatureOhmicProvider provider;
  MhdPhysicalPropertyModel properties{};
  std::unique_ptr<MhdNonIdealRateOperator> rate;
  LaneFixture() {
    // T of the mean state (rho = 1, p = 0.6) at mu = 1 amu, so eta ~ 1e-3.
    provider.m_reference_temperature_k = 1.66053906660e-24 * 0.6 / 1.380649e-16;
    properties.units = &units;
    properties.mean_molecular_weight = 0.6;
    rate = std::make_unique<MhdNonIdealRateOperator>(&provider, properties, MhdStiffnessLimits{},
                                                     true, false, false);
  }
};

// Patch 200 + 2k: mu = 0.6 amu (P = 1, M_c = 0.6); odd ids: mu = 1.25 amu.
MhdLevelAdvanceOptions laneOptions(const LaneFixture& f, MhdLevelStepper& stepper, bool lane) {
  MhdLevelAdvanceOptions options{};
  options.nonideal = f.rate.get();
  if (lane) {
    options.particle_closure_start = [&stepper](std::size_t index, std::span<double> p,
                                                std::span<double> m) {
      const bool even = (stepper.binding(index).patch_id % 2U) == 0U;
      std::fill(p.begin(), p.end(), even ? 1.0 : 0.8);
      std::fill(m.begin(), m.end(), even ? 0.6 : 1.0);
    };
  }
  return options;
}

void testClosureLane(const MpiContext& mpi, MpiMhdHaloTransport& transport, bool mixed) {
  const int rank = transport.rank();
  const int world = transport.size();
  if (world == 1) return;  // the serial lane run is the reference
  const auto owners = ownersFor(world);
  const LaneFixture f;
  MhdLevelStepperConfig serial_config{};
  serial_config.particle_closure_lane = true;
  Row reference(owners, mixed, true);
  MhdLevelStepper serial(MhdNumericsPolicy{}, reference.domain, reference.bindings(0, true), {},
                         serial_config);
  const auto serial_options = laneOptions(f, serial, true);
  const double dt = 0.25 * serial.estimateStableTimeStep(
      cosmosim::mhd::test::isolatedInterval(0.0, 1.0), serial_options);
  const auto interval = cosmosim::mhd::test::isolatedInterval(0.0, dt);
  CHUI_REQUIRE(serial.advance(interval, serial_options).accepted);

  // Non-vacuity: the same interval with the frozen model mu differs.
  Row frozen(owners, mixed, true);
  MhdLevelStepper frozen_stepper(MhdNumericsPolicy{}, frozen.domain, frozen.bindings(0, true));
  CHUI_REQUIRE(frozen_stepper.advance(interval, laneOptions(f, frozen_stepper, false)).accepted);
  double lane_effect = 0.0;
  for (std::size_t p = 0; p < reference.patches.size(); ++p) {
    lane_effect = std::max(lane_effect, maxDifference(reference.leaf(p), frozen.leaf(p)));
  }
  requireAll(mpi, lane_effect > 1.0e-10, "closure lane has no effect on the induction update");
  if (rank == 0) std::cout << "lane effect vs frozen mu: " << lane_effect << '\n';

  MemoryGovernor governor(MemoryGovernorPolicy{.hard_limit_bytes = k_governor_limit});
  {
    // MP02 admission of the lane + non-ideal mode on these 32 x 24 x 24
    // leaves: report the plan and whether the collective admission passes.
    // Refusal is the documented whole-patch MP02 blocker (Pass 21), so the
    // numerical comparison below runs on an unadmitted stepper.
    Row row(owners, mixed, true);
    auto config = configFor(transport, governor, k_small_budget);
    config.particle_closure_lane = true;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), config);
    const auto options = laneOptions(f, stepper, true);
    auto off_config = configFor(transport, governor, k_small_budget);
    MhdLevelStepper off(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), off_config);
    const auto plan_on = stepper.planMemory(options);
    const auto plan_off = off.planMemory(laneOptions(f, off, false));
    std::uint64_t cells = 0U;
    for (std::size_t p = 0; p < row.patches.size(); ++p) {
      if (row.patches[p].owner == rank) cells += row.faces[p].geometry().cellCount();
    }
    bool refused = false;
    try {
      stepper.admitMemory(governor, options);
    } catch (const MhdError& error) {
      refused = error.code() == MhdErrorCode::kMemoryBudgetExceeded;
    }
    requireAll(mpi, refused == (mpi.allreduceMaxUint64(refused ? 1U : 0U) != 0U),
               "lane admission outcome differs between ranks");
    if (rank == 0 && cells > 0U) {
      const auto per_cell = [&](const MhdLevelMemoryPlan& plan) {
        return static_cast<double>(plan.level_resident_bytes + plan.batch_scratch_bytes) /
               static_cast<double>(cells);
      };
      std::cout << "lane MP02 (" << (mixed ? "mixed" : "uniform") << ", np" << world
                << "): resident+scratch B/cell lane-off " << per_cell(plan_off) << ", lane-on "
                << per_cell(plan_on) << ", admission " << (refused ? "REFUSED" : "ADMITTED") << '\n';
    }
  }
  governor.setBaselineOwnedBytes(0U);
  requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "refused lane admission leaked coverage");
  {
    Row row(owners, mixed, true);
    const Row before(owners, mixed, true);
    auto config = configFor(transport, governor, k_small_budget);
    config.require_memory_admission = false;
    config.particle_closure_lane = true;
    bool inject = false;
    config.test_fault_injection = [&](std::string_view seam) {
      if (inject && rank == 0 && seam == "exchange.halo.consume_later") {
        throw std::runtime_error("injected lane halo failure");
      }
    };
    MhdLevelStepper stepper(MhdNumericsPolicy{}, row.domain, row.bindings(rank), row.remote(rank), config);
    const auto options = laneOptions(f, stepper, true);
    // A rank-local halo failure after earlier fragments rejects on every
    // rank and leaves canonical state bitwise unchanged.
    inject = true;
    bool rejected = false;
    try {
      (void)stepper.advance(interval, options);
    } catch (const MhdError&) {
      rejected = true;
    }
    requireAll(mpi, rejected && localDifference(row, before, rank) == 0.0,
               "lane halo failure changed canonical state or stranded a rank");
    inject = false;
    const auto result = stepper.advance(interval, options);
    requireAll(mpi, result.accepted, "lane interval was not accepted after retry");
    requireAll(mpi, localDifference(row, reference, rank) <= 1.0e-13,
               "distributed lane owned-leaf difference from serial exceeds 1e-13");
  }
  governor.setBaselineOwnedBytes(0U);
  requireAll(mpi, governor.snapshot().accounted_bytes == 0U, "lane stepper leaked reservations");
}

// MHD-F1: constrained dynamic regrid on non-cubic cells through the production
// bridge. The root is split into eight leaves spread over the ranks, one leaf is
// refined, then its x neighbour on another rank, which has to receive the
// existing fine faces. Every owned leaf must match the one-rank run.
namespace regrid {

namespace amr = cosmosim::amr;
namespace core = cosmosim::core;
namespace wi = cosmosim::workflows::internal;

constexpr std::uint16_t k_leaf = 32U;
constexpr std::uint64_t k_cells = 32U * 32U * 32U;
constexpr std::array<double, 3> k_extent{1.0, 0.7, 1.9};

const char* k_config = R"(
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

[physics]
enable_cooling = false

[mhd]
enabled = true

[mhd_io]
initial_field_seed = uniform
initial_field_uniform_b_x_comoving = 0.4
)";

core::SimulationState makeRoot() {
  core::SimulationState state;
  state.resizeCells(k_cells);
  state.resizePatches(1U);
  const amr::PatchDescriptor root{.patch_id = 1U, .parent_patch_id = 0U, .level = 0U,
                                  .morton_key = 1U, .origin_comov = {0.0, 0.0, 0.0},
                                  .extent_comov = {k_extent[0], k_extent[1], k_extent[2]},
                                  .cell_dims = {k_leaf, k_leaf, k_leaf}};
  amr::writePatchDescriptorToStateRow(state, 0U, root);
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = k_cells;
  state.patches.owning_rank[0] = 0;
  std::vector<core::GasCellIdentityRecord> records;
  for (std::uint32_t row = 0; row < k_cells; ++row) {
    const std::array<std::size_t, 3> c{row % k_leaf, (row / k_leaf) % k_leaf,
                                       row / (k_leaf * k_leaf)};
    state.cells.center_x_comoving[row] = k_extent[0] * (c[0] + 0.5) / k_leaf;
    state.cells.center_y_comoving[row] = k_extent[1] * (c[1] + 0.5) / k_leaf;
    state.cells.center_z_comoving[row] = k_extent[2] * (c[2] + 0.5) / k_leaf;
    state.cells.patch_index[row] = 0U;
    state.cells.mass_code[row] = 1.0 / static_cast<double>(k_cells);
    state.gas_cells.gas_cell_id[row] = 100U + row;
    state.gas_cells.density_code[row] = 1.0;
    state.gas_cells.pressure_code[row] = 1.0;
    state.gas_cells.internal_energy_code[row] = 1.0 / (k_gamma - 1.0);
    state.gas_cells.sound_speed_code[row] = std::sqrt(k_gamma);
    records.push_back(core::GasCellIdentityRecord{.gas_cell_id = 100U + row,
                                                  .parent_particle_id = std::nullopt,
                                                  .owning_patch_id = 1U, .local_cell_row = row});
  }
  state.gas_cell_identity.assign(std::move(records));
  return state;
}

// A periodic, fully three-dimensional solenoidal field.
void setTwistedField(core::SimulationState& state) {
  const auto record = state.magnetic_faces.patches.at(0U);
  const MhdPatchGeometry g = magneticPatchGeometry(record);
  const MhdEdgePotential potential = [](MhdAxis axis, std::array<double, 3> x, double length) {
    x[static_cast<std::size_t>(axis)] += 0.5 * length;
    const std::array<double, 3> t{k_two_pi * x[0] / k_extent[0], k_two_pi * x[1] / k_extent[1],
                                  k_two_pi * x[2] / k_extent[2]};
    const std::size_t a = static_cast<std::size_t>(axis);
    return 0.02 * (a + 1U) * std::sin(t[0] + 0.3 * a) * std::cos(t[1] + a) *
           std::sin(t[2] + 0.7) * length;
  };
  const auto lane = [](auto& values, std::size_t offset, std::size_t count) {
    return std::span<double>(values).subspan(offset, count);
  };
  (void)seedFaceFlux(g, {0.4, 0.05, 0.02}, potential,
                     lane(state.magnetic_faces.face_flux_x_comoving, record.flux_x_offset, g.faceCountX()),
                     lane(state.magnetic_faces.face_flux_y_comoving, record.flux_y_offset, g.faceCountY()),
                     lane(state.magnetic_faces.face_flux_z_comoving, record.flux_z_offset, g.faceCountZ()));
}

// Lattice position of a patch, independent of rank-striped IDs.
std::array<double, 4> key(const core::SimulationState& state, std::size_t p) {
  const auto d = amr::patchDescriptorFromStateRow(state, static_cast<std::uint32_t>(p));
  return {static_cast<double>(d.level), d.origin_comov[0], d.origin_comov[1], d.origin_comov[2]};
}

std::size_t find(const core::SimulationState& state, const std::array<double, 4>& wanted) {
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (key(state, p) == wanted) return p;
  }
  return state.patches.size();
}

std::array<std::vector<double>, 3> faceLanes(const core::SimulationState& state, std::size_t p) {
  for (const auto& r : state.magnetic_faces.patches) {
    if (r.patch_id != state.patches.patch_id[p]) continue;
    const MhdPatchGeometry g = magneticPatchGeometry(r);
    const auto copy = [](const auto& values, std::size_t offset, std::size_t count) {
      return std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(offset),
                                 values.begin() + static_cast<std::ptrdiff_t>(offset + count));
    };
    return {copy(state.magnetic_faces.face_flux_x_comoving, r.flux_x_offset, g.faceCountX()),
            copy(state.magnetic_faces.face_flux_y_comoving, r.flux_y_offset, g.faceCountY()),
            copy(state.magnetic_faces.face_flux_z_comoving, r.flux_z_offset, g.faceCountZ())};
  }
  throw std::runtime_error("patch has no magnetic record");
}

std::vector<double> gasValues(const core::SimulationState& state, std::size_t p) {
  std::vector<double> out;
  const std::uint32_t first = state.patches.first_cell[p];
  for (std::uint32_t row = first; row < first + state.patches.cell_count[p]; ++row) {
    out.push_back(state.gas_cells.density_code[row]);
    out.push_back(state.gas_cells.internal_energy_code[row]);
  }
  return out;
}

// Collective over `mpi`; only the rank holding `target` lists an operation.
void refine(const MpiContext& mpi, wi::MhdRuntimeBridge& bridge, core::SimulationState& state,
            MemoryGovernor& governor, const std::array<double, 4>& target) {
  std::uint64_t max_patch = 0U;
  std::uint64_t max_cell = 0U;
  for (const auto id : state.patches.patch_id) max_patch = std::max(max_patch, id);
  for (const auto id : state.gas_cells.gas_cell_id) max_cell = std::max(max_cell, id);
  max_patch = mpi.allreduceMaxUint64(max_patch);
  max_cell = mpi.allreduceMaxUint64(max_cell);
  amr::ProductionAmrRegridPlan plan{};
  const std::size_t p = find(state, target);
  if (p < state.patches.size()) {
    amr::ProductionAmrRegridOperation op{};
    op.kind = amr::AmrRegridOperationKind::kRefine;
    op.patch = amr::patchDescriptorFromStateRow(state, static_cast<std::uint32_t>(p));
    op.new_patch_ids = 8U;
    op.new_gas_cell_ids = 8U * k_cells;
    plan.operations.push_back(op);
    plan.required_patch_ids = 8U;
    plan.required_gas_cell_ids = 8U * k_cells;
  }
  amr::ProductionAmrHydroOptions options{};
  options.adiabatic_index = k_gamma;
  options.regrid_memory_governor = &governor;
  const auto window = amr::rankStripedAmrRegridIdWindow(
      max_patch, max_cell, mpi.worldRank(), mpi.worldSize(), 8U, 8U * k_cells);
  (void)bridge.applyMagnetizedRegridPlan(state, plan, window, options, 1.0);
}

struct Run {
  core::SimulationState state;
  MemoryGovernor governor{MemoryGovernorPolicy{}};
  std::unique_ptr<wi::MhdRuntimeBridge> bridge;
  core::IntegratorState integrator{};
  wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, k_extent, core::BoundaryCondition::kPeriodic};
  std::array<std::array<double, 4>, 2> targets{};
  std::array<std::vector<double>, 3> parent_of_second;

  // `mpi` is the communicator of the two constrained refinements.
  Run(const core::FrozenConfig& frozen, const MpiContext& mpi) : state(makeRoot()) {
    const MpiContext serial(false, 1, 0);
    const auto baseline = [this] {
      return core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
    };
    governor.setBaselineOwnedBytes(baseline());
    {
      // Replicated on every rank: seed and split the root into eight leaves.
      wi::MhdRuntimeBridge setup(frozen.config, serial, &governor, core::UnitSystem{});
      setup.ensureMagneticState(state, integrator, domain, true);
      setTwistedField(state);
      refine(serial, setup, state, governor, key(state, 0U));
    }
    CHUI_REQUIRE(state.patches.size() == 8U);
    targets = {std::array<double, 4>{1.0, 0.0, 0.0, 0.0},
               std::array<double, 4>{1.0, 0.5 * k_extent[0], 0.0, 0.0}};
    parent_of_second = faceLanes(state, find(state, targets[1]));
    // Keep only the owned leaves: octant index modulo the world size.
    core::AmrPatchMigrationCommit commit{};
    commit.world_rank = mpi.worldRank();
    commit.magnetic_identity = wi::agreeMagneticMigrationIdentity(state, frozen.config, mpi);
    for (std::size_t p = 0; p < state.patches.size(); ++p) {
      const auto k = key(state, p);
      const int octant = (k[1] > 0.0 ? 1 : 0) + (k[2] > 0.0 ? 2 : 0) + (k[3] > 0.0 ? 4 : 0);
      state.patches.owning_rank[p] = static_cast<std::uint32_t>(mpi.worldRank());
      if (octant % mpi.worldSize() != mpi.worldRank()) {
        commit.outbound_local_patch_indices.push_back(static_cast<std::uint32_t>(p));
      }
    }
    if (mpi.worldSize() > 1) state.commitAmrPatchMigration(commit);
    governor.setBaselineOwnedBytes(baseline());
    bridge = std::make_unique<wi::MhdRuntimeBridge>(frozen.config, mpi, &governor, core::UnitSystem{});
    bridge->ensureMagneticState(state, integrator, domain, false);
    for (const auto& target : targets) {
      refine(mpi, *bridge, state, governor, target);
      (void)bridge->stableTimeStep(state, integrator, domain, false);  // rebind
    }
  }
};

void testNonCubicRegrid(const MpiContext& mpi) {
  const core::FrozenConfig frozen = core::loadFrozenConfigFromString(k_config, "mhd_regrid_mpi");
  const Run reference(frozen, MpiContext(false, 1, 0));
  const Run run(frozen, mpi);
  CHUI_REQUIRE(reference.state.patches.size() == 6U + 16U);
  requireAll(mpi, mpi.allreduceSumUint64(run.state.patches.size()) == 6U + 16U,
             "distributed regrid produced a different leaf count");
  double face_difference = 0.0;
  double gas_difference = 0.0;
  double divergence = 0.0;
  double sum_error = 0.0;
  std::uint64_t checked_subfaces = 0U;
  for (std::size_t p = 0; p < run.state.patches.size(); ++p) {
    const auto k = key(run.state, p);
    const std::size_t q = find(reference.state, k);
    CHUI_REQUIRE(q < reference.state.patches.size());
    const auto lanes = faceLanes(run.state, p);
    const auto expected = faceLanes(reference.state, q);
    for (std::size_t a = 0; a < 3U; ++a) {
      face_difference = std::max(face_difference, maxDifference(lanes[a], expected[a]));
    }
    gas_difference = std::max(gas_difference,
                              maxDifference(gasValues(run.state, p), gasValues(reference.state, q)));
    for (const auto& r : run.state.magnetic_faces.patches) {
      if (r.patch_id != run.state.patches.patch_id[p]) continue;
      const MhdPatchGeometry g = magneticPatchGeometry(r);
      divergence = std::max(divergence, maxNormalizedFaceDivergence(
          g, lanes[0], lanes[1], lanes[2],
          magneticDivergenceNormalizer(g, lanes[0], lanes[1], lanes[2])));
    }
    // Children of the second refinement: each parent x face is its four subfaces.
    const auto& origin = run.targets[1];
    const bool child = k[0] == 2.0 && k[1] >= origin[1] && k[1] < origin[1] + 0.5 * k_extent[0] &&
                       k[2] < 0.5 * k_extent[1] && k[3] < 0.5 * k_extent[2];
    if (!child) continue;
    const std::size_t n = k_leaf;
    const std::array<std::size_t, 3> offset{(k[1] > origin[1] ? n / 2U : 0U),
                                            (k[2] > 0.0 ? n / 2U : 0U), (k[3] > 0.0 ? n / 2U : 0U)};
    for (std::size_t kk = 0; kk < n / 2U; ++kk) {
      for (std::size_t j = 0; j < n / 2U; ++j) {
        for (std::size_t i = 0; i <= n / 2U; ++i) {
          double sum = 0.0;
          for (std::size_t s = 0; s < 4U; ++s) {
            sum += lanes[0][2U * i + (n + 1U) * ((2U * j + (s & 1U)) + n * (2U * kk + (s >> 1U)))];
          }
          const double parent = run.parent_of_second[0][(offset[0] + i) +
              (n + 1U) * ((offset[1] + j) + n * (offset[2] + kk))];
          sum_error = std::max(sum_error, std::abs(sum - parent) / std::abs(parent));
          checked_subfaces += 4U;
        }
      }
    }
  }
  std::cout << "rank " << mpi.worldRank() << " regrid: face diff " << face_difference
            << ", gas diff " << gas_difference << ", divergence " << divergence
            << ", parent-sum error " << sum_error << '\n';
  requireAll(mpi, mpi.allreduceSumUint64(checked_subfaces) == 8U * 16U * 16U * 17U * 4U,
             "parent face sum check did not cover the refined leaf");
  requireAll(mpi, divergence <= 1.0e-12, "regrid divergence exceeds 1e-12");
  requireAll(mpi, sum_error <= 1.0e-12, "children do not sum to the parent face flux");
  requireAll(mpi, face_difference <= 1.0e-13 && gas_difference <= 1.0e-13,
             "distributed regrid differs from the one-rank run by more than 1e-13");
}

}  // namespace regrid

}  // namespace

int main(int argc, char** argv) {
  // A non-word-aligned round limit exercises carry bytes and late failures.
  setenv("COSMOSIM_MPI_TEST_TRANSPORT_LIMIT_BYTES", "3996", 1);
  MPI_Init(&argc, &argv);
  int exit_code = 0;
  {
    const MpiContext mpi;
    MpiMhdHaloTransport transport(mpi);
    try {
      // The dual-energy cases are separate ctest entries (same binary), so each
      // stays inside the suite's per-test time limit.
      const std::string_view selected = argc > 1 ? argv[1] : "";
      if (selected == "dual-ideal" || selected == "dual-nonideal") {
        const bool nonideal = selected == "dual-nonideal";
        testDualEnergy(mpi, transport, false, nonideal);
        testDualEnergy(mpi, transport, true, nonideal);
      } else if (selected == "dual-shock") {
        testDualEnergy(mpi, transport, false, false, true);
        testDualEnergy(mpi, transport, true, false, true);
      } else if (selected == "thin-slabs") {
        testThinSlabs(mpi, transport);
      } else if (selected.empty()) {
        testBudgets(mpi, transport, false);
        testBudgets(mpi, transport, true);
        testRefusalAndRetry(mpi, transport);
        testClosureLane(mpi, transport, false);
        testClosureLane(mpi, transport, true);
        regrid::testNonCubicRegrid(mpi);
      } else {
        throw std::runtime_error("unknown test selection");
      }
    } catch (const std::exception& error) {
      std::cerr << "rank " << transport.rank() << ": " << error.what() << '\n';
      exit_code = 1;
    }
    int global_code = exit_code;
    MPI_Allreduce(&exit_code, &global_code, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    exit_code = global_code;
  }
  MPI_Finalize();
  return exit_code;
}

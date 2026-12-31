// Pass 19 (M07-09): stage-consistent composition particle closure through
// the MHD level stepper (MhdLevelStepperConfig::particle_closure_lane).
//
// A temperature-RECORDING coefficient provider sees every coefficient sample
// (interior cells and the one-layer padded ghosts). With uniform rho, p and
// B the sampled temperature depends only on the cell-local mu = M_c / P, so
// the multiset of sampled temperatures is an exact oracle of the halo
// mapping of the closure:
//   * same-level local and periodic ghosts, faces/edges/corners (exact
//     counts for a two-patch periodic split);
//   * coarse<-fine ghosts use the EXTENSIVE restriction sum P / sum M_c
//     (distinct from the arithmetic mean of mu or of 1/mu);
//   * fine<-coarse ghosts use the coarse centre value (piecewise constant);
//   * open / reflecting physical ghosts mirror their source cell;
//   * two in-process ranks reproduce the serial sample multiset exactly
//     (remote halo layout of 10 values per cell);
//   * frozen-mu negative control: without the lane every sample uses the
//     single model mu (the pre-pass-19 behaviour that A03-04 refused);
//   * the post-ideal hook's closure is sampled by the second H/D halves and
//     every attempt / estimate restarts from the interval-start closure;
//   * memory: the lane-free plan is unchanged and the lane adds exactly two
//     level-resident lanes per cell plus the padded slot lane and the tenth
//     sample value.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../support/test_require.hpp"
#include "../unit/mhd/mhd_test_fixtures.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/mhd/mhd_initial_conditions.hpp"
#include "cosmosim/mhd/mhd_level_stepper.hpp"
#include "cosmosim/mhd/mhd_transport.hpp"

namespace {

using cosmosim::mhd::MhdBoundaryKind;
using cosmosim::mhd::MhdConservedState;
using cosmosim::mhd::MhdError;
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
using cosmosim::mhd::MhdStageContext;
// Counts every global allocation of this test binary (testIdealStageAllocations).
std::atomic<std::uint64_t> g_allocations{0U};

using cosmosim::mhd::test::GasPrimitive;
using cosmosim::mhd::test::GasProfile;

constexpr double k_gamma = 5.0 / 3.0;
constexpr double k_proton_mass_g = 1.67262192369e-24;
constexpr double k_amu_g = 1.66053906660e-24;
constexpr double k_boltzmann = 1.380649e-16;
constexpr double k_rho = 1.3;
constexpr double k_pressure = 0.7;
constexpr double k_model_mu_mp = 0.6;

}  // namespace

void* operator new(std::size_t size) {
  g_allocations.fetch_add(1U, std::memory_order_relaxed);
  if (void* memory = std::malloc(size == 0U ? 1U : size)) return memory;
  throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

namespace {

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


// --- Two-rank equivalence through an in-process collective transport -------

// Pass 13 (M12-01/M12-03): in-process BOUNDED STREAMING exchange shared by
// the test hubs. Fragments are k_fragment_bytes (deliberately not a multiple
// of 8, so the stepper decoders cross value boundaries); a cap rejection or
// a consumer failure on any rank throws on every rank after the same barrier
// sequence. The receiver never sees a whole payload. NOT_RUN.
constexpr std::size_t k_fragment_bytes = 1000U;

template <class Hub>
std::uint64_t inProcessStreaming(Hub& hub, int rank, std::span<const std::span<const std::uint8_t>> send,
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
  const auto live = limits.coexisting_bytes + limits.span_storage_bytes;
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
  return live;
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
  std::uint64_t exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                         const cosmosim::mhd::MhdStreamingExchangeLimits& limits,
                         const cosmosim::mhd::MhdFragmentConsumer& consumer) override {
    return inProcessStreaming(m_hub, m_rank, send, limits, consumer);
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


GasPrimitive uniformGas(std::array<double, 3>) {
  GasPrimitive w{};
  w.rho = k_rho;
  w.pressure = k_pressure;
  w.metal_fraction = 0.02;
  return w;
}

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

// Independent oracle: T of the uniform state for a mean molecular weight in amu.
double temperatureForMuAmu(double mu_amu) {
  return mu_amu * k_amu_g * k_pressure / (k_boltzmann * k_rho);
}
double temperatureForMuProton(double mu_mp) {
  return mu_mp * k_proton_mass_g * k_pressure / (k_boltzmann * k_rho);
}

// Records every sampled temperature (thread-safe; ranks share it).
class RecordingProvider final : public cosmosim::mhd::MhdCoefficientProvider {
 public:
  [[nodiscard]] cosmosim::mhd::MhdCoefficientProviderKind kind() const noexcept override {
    return cosmosim::mhd::MhdCoefficientProviderKind::kConstant;
  }
  [[nodiscard]] std::string provenanceId() const override { return "test_recording_provider"; }
  void validateAdmission() const override {}
  [[nodiscard]] cosmosim::mhd::MhdTransportCoefficients evaluate(
      std::size_t, const cosmosim::mhd::MhdCellPhysicalProperties& properties) const override {
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_temperatures.push_back(properties.temperature_k);
    }
    cosmosim::mhd::MhdTransportCoefficients c{};
    c.eta_ohmic_phys_cgs = 1.0e-6;
    c.valid = true;
    return c;
  }
  void clear() {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_temperatures.clear();
  }
  // Number of samples within 1e-12 relative of `t`.
  [[nodiscard]] std::size_t count(double t) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return static_cast<std::size_t>(std::count_if(m_temperatures.begin(), m_temperatures.end(),
        [&](double v) { return std::abs(v - t) <= 1.0e-12 * t; }));
  }
  [[nodiscard]] std::size_t total() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_temperatures.size();
  }

 private:
  mutable std::mutex m_mutex;
  mutable std::vector<double> m_temperatures;
};

struct Fixture {
  cosmosim::core::UnitSystem units = cgsUnits();
  RecordingProvider provider;
  cosmosim::mhd::MhdPhysicalPropertyModel properties{};
  std::unique_ptr<cosmosim::mhd::MhdNonIdealRateOperator> rate;
  Fixture() {
    properties.units = &units;
    properties.mean_molecular_weight = k_model_mu_mp;
    rate = std::make_unique<cosmosim::mhd::MhdNonIdealRateOperator>(
        &provider, properties, cosmosim::mhd::MhdStiffnessLimits{}, true, false, false);
  }
};

// Closure (P, M_c) per cell from a function of (patch id, cell index).
using ClosureFn = std::function<std::pair<double, double>(std::uint64_t, std::size_t)>;

MhdLevelAdvanceOptions closureOptions(const Fixture& f, MhdLevelStepper& stepper, ClosureFn closure) {
  MhdLevelAdvanceOptions options{};
  options.nonideal = f.rate.get();
  options.particle_closure_start = [&stepper, closure](std::size_t index, std::span<double> p,
                                                       std::span<double> m) {
    const std::uint64_t id = stepper.binding(index).patch_id;
    for (std::size_t cell = 0; cell < p.size(); ++cell) {
      const auto pm = closure(id, cell);
      p[cell] = pm.first;
      m[cell] = pm.second;
    }
  };
  return options;
}

MhdLevelStepperConfig laneConfig(bool lane) {
  MhdLevelStepperConfig config{};
  config.particle_closure_lane = lane;
  return config;
}

Hierarchy makeTwoPatch(MhdLevelDomain domain, std::int32_t rank_b = 0) {
  domain.cells = {16, 8, 8};
  return Hierarchy(domain, {1.0 / 16, 1.0 / 8, 1.0 / 8},
                   {{1, 0, {0, 0, 0}, {8, 8, 8}, 0}, {2, 0, {8, 0, 0}, {8, 8, 8}, rank_b}});
}

// mu_A = 1.25 amu in patch 1, mu_B = 0.6 amu in patch 2 (two compositions).
std::pair<double, double> twoComposition(std::uint64_t id, std::size_t) {
  return id == 1U ? std::pair<double, double>{0.8, 1.0} : std::pair<double, double>{1.0, 0.6};
}

// Same-level periodic halo incl. corners: exact sample counts per forecast.
void testSameLevelPeriodicCounts() {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain());
  h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
  Fixture f;
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(true));
  CHUI_REQUIRE(stepper.particleClosureLane());
  const MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
  (void)stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
  const double t_a = temperatureForMuAmu(1.25);
  const double t_b = temperatureForMuAmu(0.6);
  const std::size_t total = f.provider.total();
  // Each patch samples (n+2)^3 = 1000 padded cells per evaluation: its own
  // 8 x 10 x 10 slab and the two x ghost planes (10 x 10, corners included)
  // from the other patch (periodic in x; y, z periodic images of itself).
  CHUI_REQUIRE(total > 0U && total % 2000U == 0U);
  const std::size_t passes = total / 2000U;
  CHUI_REQUIRE(f.provider.count(t_a) == passes * (800U + 200U));
  CHUI_REQUIRE(f.provider.count(t_b) == passes * (800U + 200U));
  // Frozen-mu negative control: no lane -> every sample uses the model mu.
  Fixture g;
  MhdLevelStepper frozen(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(false));
  CHUI_REQUIRE(!frozen.particleClosureLane());
  MhdLevelAdvanceOptions frozen_options{};
  frozen_options.nonideal = g.rate.get();
  (void)frozen.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), frozen_options);
  CHUI_REQUIRE(g.provider.total() == total);
  CHUI_REQUIRE(g.provider.count(temperatureForMuProton(k_model_mu_mp)) == total);
  CHUI_REQUIRE(g.provider.count(t_a) == 0U && g.provider.count(t_b) == 0U);
  // A lane stepper without a provider of the start closure fails closed.
  MhdLevelAdvanceOptions missing{};
  missing.nonideal = f.rate.get();
  bool refused = false;
  try {
    (void)stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), missing);
  } catch (const MhdError&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  // An undefined closure (P = 0) is refused by the coefficient evaluation.
  bool undefined = false;
  try {
    (void)stepper.estimateStableTimeStep(
        cosmosim::mhd::test::isolatedInterval(0.0, 1.0),
        closureOptions(f, stepper, [](std::uint64_t, std::size_t) { return std::pair<double, double>{0.0, 1.0}; }));
  } catch (const MhdError&) {
    undefined = true;
  }
  CHUI_REQUIRE(undefined);
}

// Open and reflecting physical boundaries: ghosts mirror their source cell.
void testPhysicalBoundaries() {
  for (const MhdBoundaryKind kind : {MhdBoundaryKind::kOpen, MhdBoundaryKind::kReflectingConductingWall}) {
    Hierarchy h = makeTwoPatch(cosmosim::mhd::test::uniformDomain(kind));
    h.initialize(uniformGas, {0.0, 0.0, 0.0}, {});
    Fixture f;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(true));
    const MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
    (void)stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
    const std::size_t total = f.provider.total();
    CHUI_REQUIRE(total > 0U && total % 2000U == 0U);
    const std::size_t passes = total / 2000U;
    // Patch 1: own 8 x 10 x 10 + low-x physical ghost plane (mirror of
    // itself, 10 x 10) = 900 at mu_A; high-x ghost plane from patch 2 = 100.
    CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(1.25)) == passes * (900U + 100U));
    CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(0.6)) == passes * (900U + 100U));
  }
}

Hierarchy makeTwoLevel() {
  MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  domain.cells = {16, 8, 8};
  return Hierarchy(domain, {1.0 / 16, 1.0 / 8, 1.0 / 8},
                   {{40, 0, {0, 0, 0}, {4, 8, 8}, 0},
                    {11, 0, {12, 0, 0}, {4, 8, 8}, 0},
                    {23, 1, {8, 0, 0}, {16, 16, 16}, 0}});
}

// Coarse/fine: restriction is extensive, prolongation piecewise constant.
void testCoarseFineMapping() {
  Hierarchy h = makeTwoLevel();
  h.initialize(uniformGas, {0.1, -0.2, 0.3}, {});
  Fixture f;
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(true));
  // Coarse cells: mu_C = 1.0 amu. Fine cells alternate by parity of the
  // linear cell index (i even/odd along x within a 2x2x2 block):
  // (P = 2, M_c = 1) mu = 0.5 and (P = 1, M_c = 3) mu = 3, so a restricted
  // coarse ghost has mu = sum M_c / sum P = 16 / 12 = 4/3, distinct from the
  // arithmetic mean of mu (1.75) and of 1/mu (mu = 6/7).
  const auto closure = [](std::uint64_t id, std::size_t cell) {
    if (id != 23U) return std::pair<double, double>{1.0, 1.0};
    return (cell % 2U) == 0U ? std::pair<double, double>{2.0, 1.0} : std::pair<double, double>{1.0, 3.0};
  };
  const MhdLevelAdvanceOptions options = closureOptions(f, stepper, closure);
  (void)stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
  const std::size_t restricted = f.provider.count(temperatureForMuAmu(4.0 / 3.0));
  CHUI_REQUIRE(restricted > 0U);
  CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(1.75)) == 0U);
  CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(6.0 / 7.0)) == 0U);
  const std::size_t coarse = f.provider.count(temperatureForMuAmu(1.0));
  const std::size_t fine_a = f.provider.count(temperatureForMuAmu(0.5));
  const std::size_t fine_b = f.provider.count(temperatureForMuAmu(3.0));
  // Every sample is one of the four exact closures (no slope, no average).
  CHUI_REQUIRE(coarse + fine_a + fine_b + restricted == f.provider.total());
  // Coarse patches (two 4x8x8): each samples 6 x 10 x 10 padded cells; the
  // x ghost plane facing the fine leaf (10 x 10 incl. corners) is restricted.
  // The fine leaf (18 x 18 x 18 padded) has its two x ghost planes
  // (18 x 18 each) prolonged from the coarse centres (mu_C); its interior
  // alternates between the two fine closures and its y/z periodic ghosts
  // mirror its own cells.
  const std::size_t per_pass = 2U * 600U + 18U * 18U * 18U;
  CHUI_REQUIRE(f.provider.total() % per_pass == 0U);
  const std::size_t passes = f.provider.total() / per_pass;
  CHUI_REQUIRE(restricted == passes * 2U * 100U);
  CHUI_REQUIRE(coarse == passes * (2U * 500U + 2U * 18U * 18U));
  CHUI_REQUIRE(fine_a + fine_b == passes * 16U * 18U * 18U);
}

// Post-ideal hook: the second H/D halves sample its closure; every attempt
// and every estimate restarts from the interval-start closure.
void testPostIdealHookAndRestart() {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain());
  h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
  Fixture f;
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(true));
  MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
  std::size_t hook_calls = 0U;
  options.post_ideal_stage = [&]() {
    ++hook_calls;
    for (std::size_t index = 0; index < stepper.patchCount(); ++index) {
      const auto lanes = stepper.particleClosureLanes(index);
      for (std::size_t cell = 0; cell < lanes.first.size(); ++cell) {
        lanes.first[cell] = 0.5;   // mu = 2 amu after the "ideal stage"
        lanes.second[cell] = 1.0;
      }
    }
  };
  const double dt = 0.25 * stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
  f.provider.clear();
  const MhdLevelAdvanceResult result =
      stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, dt), options);
  CHUI_REQUIRE(result.accepted);
  CHUI_REQUIRE(hook_calls == static_cast<std::size_t>(result.rejected_attempts) + 1U);
  const std::size_t post = f.provider.count(temperatureForMuAmu(2.0));
  const std::size_t pre = f.provider.count(temperatureForMuAmu(1.25)) +
      f.provider.count(temperatureForMuAmu(0.6));
  CHUI_REQUIRE(post > 0U && pre > 0U);
  CHUI_REQUIRE(post + pre == f.provider.total());
  f.provider.clear();
  (void)stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(dt, 1.0), options);
  CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(2.0)) == 0U);
  // A failing hook rejects the attempt with exact rollback (nothing written).
  const std::vector<double> before = h.snapshot();
  options.post_ideal_stage = []() { throw std::runtime_error("injected post-ideal composition failure"); };
  bool refused = false;
  try {
    (void)stepper.advance(cosmosim::mhd::test::isolatedInterval(dt, dt), options);
  } catch (const MhdError&) {
    refused = true;
  }
  CHUI_REQUIRE(refused);
  CHUI_REQUIRE(before == h.snapshot());
}

// Memory: the lane-free plan is unchanged; the lane adds exactly its lanes.
void testMemoryPlan() {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain());
  h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
  Fixture f;
  MhdLevelStepper off(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(false));
  MhdLevelStepper on(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, laneConfig(true));
  MhdLevelAdvanceOptions mode{};
  mode.nonideal = f.rate.get();
  const auto plan_off = off.planMemory(mode);
  const auto plan_on = on.planMemory(mode);
  const std::uint64_t lane512 = cosmosim::mhd::mhdAlignedLaneBytes(512U);
  CHUI_REQUIRE(plan_on.level_resident_bytes == plan_off.level_resident_bytes + 2U * 2U * lane512);
  CHUI_REQUIRE(plan_on.batch_scratch_bytes > plan_off.batch_scratch_bytes);
  // Measured retained capacity after allocation stays within the plan.
  const MhdLevelAdvanceOptions options = closureOptions(f, on, twoComposition);
  (void)on.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
  const auto measured = on.measuredCapacity();
  CHUI_REQUIRE(measured.level_resident_bytes <= plan_on.level_resident_bytes);
  CHUI_REQUIRE(measured.batch_scratch_bytes <= plan_on.batch_scratch_bytes);
}

// Two in-process ranks reproduce the serial sample multiset exactly.
void testTwoRankEquivalence() {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain(), 1);
  h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
  Fixture f;
  InProcessHub hub(2);
  std::array<std::exception_ptr, 2> failures{};
  std::array<std::thread, 2> threads;
  for (int rank = 0; rank < 2; ++rank) {
    threads[static_cast<std::size_t>(rank)] = std::thread([&, rank]() {
      try {
        InProcessTransport transport(hub, rank);
        MhdLevelStepperConfig config = laneConfig(true);
        config.transport = &transport;
        config.hierarchy_epoch = 0x19ULL;
        MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank), h.remote(rank), config);
        const MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
        (void)stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), options);
      } catch (...) {
        failures[static_cast<std::size_t>(rank)] = std::current_exception();
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  for (const std::exception_ptr& failure : failures) {
    if (failure) std::rethrow_exception(failure);
  }
  const std::size_t total = f.provider.total();
  CHUI_REQUIRE(total > 0U && total % 2000U == 0U);
  const std::size_t passes = total / 2000U;
  CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(1.25)) == passes * 1000U);
  CHUI_REQUIRE(f.provider.count(temperatureForMuAmu(0.6)) == passes * 1000U);
}

// Pass 20A (R20-02): a transport whose n-th communication call reports a
// broken communicator. Both in-process ranks fail at the same call, before
// its barrier, so any later vote, exchange or reduction is counted instead of
// deadlocking.
class TerminalTransport final : public cosmosim::mhd::MhdHaloTransport {
 public:
  TerminalTransport(InProcessHub& hub, int rank) : m_inner(hub, rank) {}
  static constexpr std::uint64_t k_never = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t fail_at = k_never;
  std::uint64_t calls = 0U;
  std::uint64_t calls_after_fault = 0U;
  // The owner's own exchange (outside this transport) broke the communicator.
  void markBroken() noexcept { m_failed = true; }

  [[nodiscard]] int rank() const noexcept override { return m_inner.rank(); }
  [[nodiscard]] int size() const noexcept override { return m_inner.size(); }
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> exchange(
      const std::vector<std::vector<std::uint8_t>>& send) override {
    count();
    return m_inner.exchange(send);
  }
  std::uint64_t exchangeStreaming(std::span<const std::span<const std::uint8_t>> send,
                                  const cosmosim::mhd::MhdStreamingExchangeLimits& limits,
                                  const cosmosim::mhd::MhdFragmentConsumer& consumer) override {
    count();
    return m_inner.exchangeStreaming(send, limits, consumer);
  }
  [[nodiscard]] std::uint64_t allreduceMaxUint64(std::uint64_t value) override {
    count();
    return m_inner.allreduceMaxUint64(value);
  }
  [[nodiscard]] double allreduceMinDouble(double value) override {
    count();
    return m_inner.allreduceMinDouble(value);
  }
  [[nodiscard]] double allreduceMaxDouble(double value) override {
    count();
    return m_inner.allreduceMaxDouble(value);
  }
  void allreduceSumDoubles(std::span<double> values) override {
    count();
    m_inner.allreduceSumDoubles(values);
  }

 private:
  void count() {
    if (m_failed) {
      ++calls_after_fault;
      throw cosmosim::core::TerminalCommunicatorFault("mock communicator used after its fault");
    }
    if (calls++ == fail_at) {
      m_failed = true;
      throw cosmosim::core::TerminalCommunicatorFault("mock terminal communicator fault");
    }
  }
  InProcessTransport m_inner;
  bool m_failed = false;
};

void onTwoRanks(const std::function<void(int)>& body) {
  std::array<std::exception_ptr, 2> failures{};
  std::array<std::thread, 2> threads;
  for (int rank = 0; rank < 2; ++rank) {
    threads[static_cast<std::size_t>(rank)] = std::thread([&, rank]() {
      try {
        body(rank);
      } catch (...) {
        failures[static_cast<std::size_t>(rank)] = std::current_exception();
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  for (const std::exception_ptr& failure : failures) {
    if (failure) std::rethrow_exception(failure);
  }
}

// One advance of the two-rank hierarchy; returns the communication calls of
// the advance. With fail_at the fault must keep its type through halo
// transport, stage votes and retry logic, enter no further collective and
// leave every rank's gas and faces bitwise at the interval start.
std::uint64_t advanceWithFaultAt(std::uint64_t fail_at) {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain(), 1);
  h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
  const std::vector<double> before = h.snapshot();
  Fixture f;
  InProcessHub hub(2);
  std::array<std::uint64_t, 2> used{};
  onTwoRanks([&](int rank) {
    TerminalTransport transport(hub, rank);
    MhdLevelStepperConfig config = laneConfig(true);
    config.transport = &transport;
    config.hierarchy_epoch = 0x20ULL;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank), h.remote(rank), config);
    MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
    options.post_ideal_stage = []() {};
    options.pre_accept_stage = []() {};
    const std::uint64_t first = transport.calls;
    if (fail_at != TerminalTransport::k_never) transport.fail_at = first + fail_at;
    bool terminal = false;
    try {
      const MhdLevelAdvanceResult result =
          stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, 1.0e-3), options);
      CHUI_REQUIRE(result.accepted);
    } catch (const cosmosim::core::TerminalCommunicatorFault&) {
      terminal = true;
    }
    CHUI_REQUIRE(terminal == (fail_at != TerminalTransport::k_never));
    CHUI_REQUIRE(transport.calls_after_fault == 0U);
    used[static_cast<std::size_t>(rank)] = transport.calls - first;
  });
  CHUI_REQUIRE(used[0] == used[1]);
  if (fail_at != TerminalTransport::k_never) CHUI_REQUIRE(before == h.snapshot());
  return used[0];
}

void testTerminalFaultEntersNoFurtherCollective() {
  const std::uint64_t calls = advanceWithFaultAt(TerminalTransport::k_never);
  CHUI_REQUIRE(calls > 8U);
  // First, last and evenly spaced calls: halo exchanges, stage votes, the
  // post-ideal and pre-accept votes and the final reductions.
  const std::uint64_t stride = std::max<std::uint64_t>(1U, calls / 12U);
  for (std::uint64_t n = 0; n < calls; n += stride) (void)advanceWithFaultAt(n);
  (void)advanceWithFaultAt(calls - 1U);
}

// A fault raised INSIDE an owner stage (the donor exchange of the composition,
// the publication vote) reaches the stepper's phase vote as a local failure: it
// must leave without that vote.
void testTerminalFaultInOwnerStages() {
  for (const bool in_pre_accept : {false, true}) {
    Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain(), 1);
    h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
    const std::vector<double> before = h.snapshot();
    Fixture f;
    InProcessHub hub(2);
    onTwoRanks([&](int rank) {
      TerminalTransport transport(hub, rank);
      MhdLevelStepperConfig config = laneConfig(true);
      config.transport = &transport;
      config.hierarchy_epoch = 0x22ULL;
      MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank), h.remote(rank), config);
      MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
      const auto stage = [&transport](bool fails) {
        return [&transport, fails]() {
          if (!fails) return;
          transport.markBroken();
          throw cosmosim::core::TerminalCommunicatorFault("mock terminal fault in an owner stage");
        };
      };
      options.post_ideal_stage = stage(!in_pre_accept);
      options.pre_accept_stage = stage(in_pre_accept);
      bool terminal = false;
      try {
        (void)stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, 1.0e-3), options);
      } catch (const cosmosim::core::TerminalCommunicatorFault&) {
        terminal = true;
      }
      CHUI_REQUIRE(terminal && transport.calls_after_fault == 0U);
    });
    CHUI_REQUIRE(before == h.snapshot());
  }
}

// Pass 20A (R20-03): the pre-accept stage is the last fallible step. A refusal
// on ONE rank rejects the attempt on every rank with the refusing rank's
// error code, both ranks' states restored bitwise; the next advance succeeds.
void testPreAcceptRefusalOnOneRank() {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain(), 1);
  h.initialize(uniformGas, {0.1, 0.05, 0.02}, {});
  const std::vector<double> before = h.snapshot();
  Fixture f;
  InProcessHub hub(2);
  std::vector<double> after_refusal;
  std::barrier<> sync(2);
  onTwoRanks([&](int rank) {
    InProcessTransport transport(hub, rank);
    MhdLevelStepperConfig config = laneConfig(true);
    config.transport = &transport;
    config.hierarchy_epoch = 0x21ULL;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank), h.remote(rank), config);
    MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
    int post_ideal = 0;
    int pre_accept = 0;
    bool refuse = true;
    options.post_ideal_stage = [&]() { ++post_ideal; };
    options.pre_accept_stage = [&]() {
      ++pre_accept;
      CHUI_REQUIRE(post_ideal == pre_accept);  // after the ideal update of the same attempt
      if (refuse && rank == 1) {
        cosmosim::mhd::MhdFailureContext context{};
        context.detail = "injected publication refusal";
        throw MhdError(cosmosim::mhd::MhdErrorCode::kDivergenceContract, std::move(context));
      }
    };
    bool refused = false;
    try {
      (void)stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, 1.0e-3), options);
    } catch (const MhdError& error) {
      refused = error.code() == cosmosim::mhd::MhdErrorCode::kDivergenceContract;
    }
    CHUI_REQUIRE(refused);
    sync.arrive_and_wait();
    if (rank == 0) after_refusal = h.snapshot();
    sync.arrive_and_wait();
    refuse = false;
    CHUI_REQUIRE(stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, 1.0e-3), options).accepted);
  });
  CHUI_REQUIRE(before == after_refusal);
}

}  // namespace

// --- Grey cosmic ray energy lane (order D3) --------------------------------

GasPrimitive movingGas(std::array<double, 3> x) {
  GasPrimitive w = uniformGas(x);
  w.velocity = {0.4, -0.3, 0.2};
  return w;
}

double waveCosmicRays(std::array<double, 3> x) {
  return 0.2 * (1.0 + 0.5 * std::sin(6.283185307179586 * x[0]) * std::cos(6.283185307179586 * x[1]));
}
double uniformCosmicRays(std::array<double, 3>) { return 0.2; }
// So weak that its own force and compression work stay below 1e-12 relative.
double faintCosmicRays(std::array<double, 3> x) { return 1.0e-12 * waveCosmicRays(x); }
double noCosmicRays(std::array<double, 3>) { return 0.0; }

void seedCosmicRays(Hierarchy& h, double (*profile)(std::array<double, 3>)) {
  for (std::size_t index = 0; index < h.size(); ++index) {
    const MhdPatchGeometry& g = h.faces(index).geometry();
    h.gas(index).resize(g.cellCount(), false, true);
    for (std::size_t k = 0; k < g.nz; ++k) {
      for (std::size_t j = 0; j < g.ny; ++j) {
        for (std::size_t i = 0; i < g.nx; ++i) {
          h.gas(index).cosmicRayEnergy()[g.cellIndex(i, j, k)] =
              profile({g.origin_x_comoving + (static_cast<double>(i) + 0.5) * g.dx_comoving,
                       g.origin_y_comoving + (static_cast<double>(j) + 0.5) * g.dy_comoving,
                       g.origin_z_comoving + (static_cast<double>(k) + 0.5) * g.dz_comoving});
        }
      }
    }
  }
}

double totalCosmicRays(Hierarchy& h) {
  double sum = 0.0;
  for (std::size_t index = 0; index < h.size(); ++index) {
    for (const double e : h.gas(index).cosmicRayEnergy()) {
      sum += e * h.faces(index).geometry().cellVolume();
    }
  }
  return sum;
}

MhdLevelStepperConfig cosmicRayConfig() {
  MhdLevelStepperConfig config{};
  config.cosmic_ray_lane = true;
  return config;
}

void advanceSteps(MhdLevelStepper& stepper, double dt, int steps, double hubble = 0.0,
                  const MhdLevelAdvanceOptions& options = {}) {
  for (int step = 0; step < steps; ++step) {
    MhdStageContext context = cosmosim::mhd::test::isolatedInterval(step * dt, dt);
    context.hubble_rate_code = hubble;
    context.hubble_rate_end_code = hubble;
    context.comoving_coordinates = hubble != 0.0;
    CHUI_REQUIRE(stepper.advance(context, options).accepted);
  }
}

std::array<double, 3> k_b{0.1, -0.2, 0.3};

// Coarse/fine advection: conservative (reflux), positive, and a uniform
// cosmic ray density stays uniform through restriction and prolongation.
void testCosmicRayTwoLevel() {
  Hierarchy uniform = makeTwoLevel();
  uniform.initialize(movingGas, k_b, {});
  seedCosmicRays(uniform, uniformCosmicRays);
  MhdLevelStepper a(MhdNumericsPolicy{}, uniform.domain(), uniform.bindings(0), {}, cosmicRayConfig());
  advanceSteps(a, 0.004, 5);
  for (std::size_t index = 0; index < uniform.size(); ++index) {
    for (const double e : uniform.gas(index).cosmicRayEnergy()) {
      CHUI_REQUIRE(std::abs(e - 0.2) <= 1.0e-12);
    }
  }
  Hierarchy wave = makeTwoLevel();
  wave.initialize(movingGas, k_b, {});
  seedCosmicRays(wave, faintCosmicRays);
  const double before = totalCosmicRays(wave);
  const std::vector<double> initial(wave.gas(2).cosmicRayEnergy().begin(), wave.gas(2).cosmicRayEnergy().end());
  MhdLevelStepper b(MhdNumericsPolicy{}, wave.domain(), wave.bindings(0), {}, cosmicRayConfig());
  advanceSteps(b, 0.004, 10);
  CHUI_REQUIRE(std::abs(totalCosmicRays(wave) - before) <= 1.0e-12 * before);
  double moved = 0.0;
  for (std::size_t index = 0; index < wave.size(); ++index) {
    for (const double e : wave.gas(index).cosmicRayEnergy()) {
      CHUI_REQUIRE(e > 0.0);
    }
  }
  for (std::size_t cell = 0; cell < initial.size(); ++cell) {
    moved = std::max(moved, std::abs(wave.gas(2).cosmicRayEnergy()[cell] - initial[cell]));
  }
  CHUI_REQUIRE(moved > 1.0e-3 * 1.0e-12);
  // Tile-by-tile execution carries the lane through its own halo path.
  Hierarchy tiles = makeTwoLevel();
  tiles.initialize(movingGas, k_b, {});
  seedCosmicRays(tiles, waveCosmicRays);
  MhdLevelStepperConfig config = cosmicRayConfig();
  config.tiled_execution = true;
  config.tile_cells = 4U;
  MhdLevelStepper c(MhdNumericsPolicy{}, tiles.domain(), tiles.bindings(0), {}, config);
  advanceSteps(c, 0.004, 10);
  Hierarchy whole = makeTwoLevel();
  whole.initialize(movingGas, k_b, {});
  seedCosmicRays(whole, waveCosmicRays);
  MhdLevelStepper d(MhdNumericsPolicy{}, whole.domain(), whole.bindings(0), {}, cosmicRayConfig());
  advanceSteps(d, 0.004, 10);
  CHUI_REQUIRE(c.planMemory({}).tile_cells == 4U);
  for (std::size_t index = 0; index < whole.size(); ++index) {
    for (std::size_t cell = 0; cell < whole.gas(index).size(); ++cell) {
      CHUI_REQUIRE(std::abs(tiles.gas(index).cosmicRayEnergy()[cell] -
                            whole.gas(index).cosmicRayEnergy()[cell]) <= 1.0e-13);
    }
  }
}

// A lane holding zero energy leaves the gas and field bit for bit unchanged.
void testCosmicRayOffIdentical() {
  Hierarchy off = makeTwoLevel();
  off.initialize(movingGas, k_b, {});
  Hierarchy on = makeTwoLevel();
  on.initialize(movingGas, k_b, {});
  seedCosmicRays(on, noCosmicRays);
  MhdLevelStepper a(MhdNumericsPolicy{}, off.domain(), off.bindings(0));
  MhdLevelStepper b(MhdNumericsPolicy{}, on.domain(), on.bindings(0), {}, cosmicRayConfig());
  advanceSteps(a, 0.004, 3);
  advanceSteps(b, 0.004, 3);
  CHUI_REQUIRE(off.snapshot() == on.snapshot());
}

// Static uniform gas: comoving-volume e_c (gamma 4/3) falls as 1/a, that is
// de_c/dt = -H e_c, here integrated by SSPRK2 at constant H.
void testCosmicRayExpansion() {
  Hierarchy h = makeTwoPatch(cosmosim::mhd::test::periodicDomain());
  h.initialize(uniformGas, {0.0, 0.0, 0.0}, {});
  seedCosmicRays(h, uniformCosmicRays);
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
  const double dt = 1.0e-3;
  const double hubble = 2.0;
  advanceSteps(stepper, dt, 4, hubble);
  const double factor = 1.0 - hubble * dt + 0.5 * hubble * dt * hubble * dt;
  for (std::size_t index = 0; index < h.size(); ++index) {
    for (const double e : h.gas(index).cosmicRayEnergy()) {
      CHUI_REQUIRE(std::abs(e - 0.2 * std::pow(factor, 4)) <= 1.0e-14);
    }
  }
}

// Two ranks across the coarse/fine boundary (closure lane on as well, so both
// optional halo values are exercised) reproduce the serial result bit for bit,
// and a refused step leaves every cosmic ray value unchanged.
void testCosmicRayRanksAndRefusal() {
  Fixture f;
  const auto run = [&](Hierarchy& h, int ranks) {
    InProcessHub hub(ranks);
    std::vector<std::exception_ptr> failures(static_cast<std::size_t>(ranks));
    std::vector<std::thread> threads;
    for (int rank = 0; rank < ranks; ++rank) {
      threads.emplace_back([&, rank]() {
        try {
          InProcessTransport transport(hub, rank);
          MhdLevelStepperConfig config = laneConfig(true);
          config.cosmic_ray_lane = true;
          if (ranks > 1) {
            config.transport = &transport;
            config.hierarchy_epoch = 0xD3ULL;
          }
          MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(rank),
                                  ranks > 1 ? h.remote(rank) : std::vector<MhdRemotePatchDescriptor>{}, config);
          MhdLevelAdvanceOptions options = closureOptions(f, stepper, twoComposition);
          advanceSteps(stepper, 0.001, 3, 0.0, options);
          const std::vector<double> before = rank == 0 ? h.snapshot() : std::vector<double>{};
          std::vector<double> cosmic_before;
          for (std::size_t index = 0; index < stepper.patchCount(); ++index) {
            const auto e = stepper.binding(index).gas->cosmicRayEnergy();
            cosmic_before.insert(cosmic_before.end(), e.begin(), e.end());
          }
          options.pre_accept_stage = []() { throw std::runtime_error("injected refusal"); };
          bool refused = false;
          try {
            (void)stepper.advance(cosmosim::mhd::test::isolatedInterval(0.003, 0.001), options);
          } catch (const MhdError&) {
            refused = true;
          }
          CHUI_REQUIRE(refused);
          std::size_t cursor = 0;
          for (std::size_t index = 0; index < stepper.patchCount(); ++index) {
            for (const double e : stepper.binding(index).gas->cosmicRayEnergy()) {
              CHUI_REQUIRE(e == cosmic_before[cursor++]);
            }
          }
        } catch (...) {
          failures[static_cast<std::size_t>(rank)] = std::current_exception();
        }
      });
    }
    for (std::thread& thread : threads) thread.join();
    for (const std::exception_ptr& failure : failures) {
      if (failure) std::rethrow_exception(failure);
    }
  };
  const auto build = [](std::int32_t ranks) {
    MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
    domain.cells = {16, 8, 8};
    Hierarchy h(domain, {1.0 / 16, 1.0 / 8, 1.0 / 8},
                {{40, 0, {0, 0, 0}, {4, 8, 8}, 0},
                 {11, 0, {12, 0, 0}, {4, 8, 8}, ranks - 1},
                 {23, 1, {8, 0, 0}, {16, 16, 16}, ranks - 1}});
    h.initialize(movingGas, k_b, {});
    seedCosmicRays(h, waveCosmicRays);
    return h;
  };
  Hierarchy serial = build(1);
  Hierarchy parallel = build(2);
  run(serial, 1);
  run(parallel, 2);
  for (std::size_t index = 0; index < serial.size(); ++index) {
    const auto a = serial.gas(index).cosmicRayEnergy();
    const auto b = parallel.gas(index).cosmicRayEnergy();
    CHUI_REQUIRE(std::equal(a.begin(), a.end(), b.begin()));
  }
}

// The lane adds to the plan, and the allocation stays within it.
void testCosmicRayMemoryPlan() {
  Hierarchy off = makeTwoLevel();
  off.initialize(uniformGas, k_b, {});
  Hierarchy on = makeTwoLevel();
  on.initialize(uniformGas, k_b, {});
  seedCosmicRays(on, uniformCosmicRays);
  MhdLevelStepper a(MhdNumericsPolicy{}, off.domain(), off.bindings(0));
  MhdLevelStepper b(MhdNumericsPolicy{}, on.domain(), on.bindings(0), {}, cosmicRayConfig());
  const auto plan_a = a.planMemory({});
  const auto plan_b = b.planMemory({});
  CHUI_REQUIRE(plan_b.level_resident_bytes > plan_a.level_resident_bytes);
  CHUI_REQUIRE(plan_b.batch_scratch_bytes > plan_a.batch_scratch_bytes);
  advanceSteps(b, 0.001, 1);
  const auto measured = b.measuredCapacity();
  CHUI_REQUIRE(measured.level_resident_bytes <= plan_b.level_resident_bytes);
  CHUI_REQUIRE(measured.batch_scratch_bytes <= plan_b.batch_scratch_bytes);
}

double slopeSign = 1.0;  // set by testCosmicRayFineGhosts
double linearCosmicRays(std::array<double, 3> x) { return 0.2 + slopeSign * 0.1 * (x[0] - 0.5); }
GasPrimitive streamingGas(std::array<double, 3> x) {
  GasPrimitive w = uniformGas(x);
  w.velocity = {0.4, 0.0, 0.0};
  return w;
}
double heavyCosmicRays(std::array<double, 3>) { return 5.0; }
// Pressure waves: a pure contact would be resolved whatever the signal speeds.
GasPrimitive wavyGas(std::array<double, 3> x) {
  GasPrimitive w = movingGas(x);
  w.pressure *= 1.0 + 0.2 * std::sin(6.283185307179586 * x[0]) * std::cos(6.283185307179586 * x[1]);
  w.rho *= 1.0 + 0.1 * std::sin(6.283185307179586 * x[0]);
  return w;
}

// Coarse cosmic ray values reach the fine ghosts, including the restricted
// value that feeds their minmod slope. e linear in x, uniform flow, one step:
// the first fine column must be e(x) - vx dt de/dx. What remains (1.3e-6, from
// the reflux of the neighbouring coarse cell) is far below the 7.8e-5 that a
// wrong ghost value or a lost slope gives for at least one of the two slopes.
void testCosmicRayFineGhosts() {
  for (const double sign : {1.0, -1.0}) {
    slopeSign = sign;
    Hierarchy h = makeTwoLevel();
    h.initialize(streamingGas, {0.0, 0.0, 0.0}, {});
    seedCosmicRays(h, linearCosmicRays);
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
    const double dt = 0.004;
    advanceSteps(stepper, dt, 1);
    const MhdPatchGeometry& g = h.faces(2).geometry();
    const double expected =
        linearCosmicRays({g.origin_x_comoving + 0.5 * g.dx_comoving, 0.0, 0.0}) - 0.4 * dt * sign * 0.1;
    for (std::size_t k = 0; k < g.nz; ++k) {
      for (std::size_t j = 0; j < g.ny; ++j) {
        CHUI_REQUIRE(std::abs(h.gas(2).cosmicRayEnergy()[g.cellIndex(0, j, k)] - expected) <= 1.0e-5);
      }
    }
  }
}

// Cosmic ray pressure shortens the stable step.
void testCosmicRayStableStep() {
  std::array<double, 2> stable{};
  const std::array<double (*)(std::array<double, 3>), 2> profile{noCosmicRays, heavyCosmicRays};
  for (std::size_t run = 0; run < 2U; ++run) {
    Hierarchy h = makeTwoLevel();
    h.initialize(wavyGas, k_b, {});
    seedCosmicRays(h, profile[run]);
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
    stable[run] = stepper.estimateStableTimeStep(cosmosim::mhd::test::isolatedInterval(0.0, 1.0), {});
  }
  CHUI_REQUIRE(stable[1] < 0.8 * stable[0]);
}

// CR01 force and work on a periodic grid over one small step, on every axis:
// du/dt = -dP/dx / rho, de/dt = -(e + e/3) du/dx, and the gas energy gains
// -u . grad P.
std::size_t g_axis = 0U;  // set by testCosmicRayCoupling
double axisWaveCosmicRays(std::array<double, 3> x) { return 0.3 + 0.1 * std::sin(6.283185307179586 * x[g_axis]); }
GasPrimitive axisFlowGas(std::array<double, 3> x) {
  GasPrimitive w = uniformGas(x);
  w.velocity[g_axis] = 0.4;
  return w;
}
GasPrimitive axisSqueezeGas(std::array<double, 3> x) {
  GasPrimitive w = uniformGas(x);
  w.velocity[g_axis] = 0.2 * std::sin(6.283185307179586 * x[g_axis]);
  return w;
}

void testCosmicRayCoupling() {
  constexpr double k_two_pi = 6.283185307179586;
  const double dt = 1.0e-7;
  const auto run = [&](const GasProfile& profile, double (*cosmic)(std::array<double, 3>), Hierarchy& h) {
    h.initialize(profile, {0.0, 0.0, 0.0}, {});
    seedCosmicRays(h, cosmic);
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
    advanceSteps(stepper, dt, 1);
  };
  const MhdLevelDomain domain = cosmosim::mhd::test::periodicDomain();
  for (g_axis = 0U; g_axis < 3U; ++g_axis) {
    const double dx = g_axis == 0U ? 1.0 / 16 : 1.0 / 8;
    // d/dx of sin(2 pi x) as the central difference at cell i.
    const auto slope = [&](std::size_t i) {
      const double x = (static_cast<double>(i) + 0.5) * dx;
      return (std::sin(k_two_pi * (x + dx)) - std::sin(k_two_pi * (x - dx))) / (2.0 * dx);
    };
    const auto cellAt = [&](Hierarchy& h, std::size_t i) {
      std::array<std::size_t, 3> c{3U, 3U, 3U};
      c[g_axis] = i;
      return h.faces(0).geometry().cellIndex(c[0], c[1], c[2]);
    };
    // Force and gas work: uniform flow, wavy cosmic rays.
    Hierarchy force = makeTwoPatch(domain);
    run(axisFlowGas, axisWaveCosmicRays, force);
    for (std::size_t i = 0; i < 8U; ++i) {
      const MhdConservedState state = force.gas(0).loadGas(cellAt(force, i));
      const std::array<double, 3> momentum{state.momentum_density_x_comoving, state.momentum_density_y_comoving,
                                           state.momentum_density_z_comoving};
      const double gradient = 0.1 * slope(i) / 3.0;
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        const double expected = axis == g_axis ? -gradient : 0.0;
        CHUI_REQUIRE(std::abs((momentum[axis] - (axis == g_axis ? 0.4 * k_rho : 0.0)) / dt - expected) <= 1.0e-4);
      }
      const double work = state.total_energy_density_comoving -
          (k_pressure / (k_gamma - 1.0) + 0.5 * k_rho * 0.16);
      CHUI_REQUIRE(std::abs(work / dt + 0.4 * gradient) <= 1.0e-4);
    }
    // Total momentum is that of the initial flow; gas plus cosmic ray energy too
    // (uniform velocity: -u . grad P sums to zero on the periodic grid).
    CHUI_REQUIRE(std::abs(force.totals()[1U + g_axis] - 0.4 * k_rho) <= 1.0e-12);
    const double initial_energy = k_pressure / (k_gamma - 1.0) + 0.5 * k_rho * 0.16 + 0.3;
    CHUI_REQUIRE(std::abs(force.totals()[4] + totalCosmicRays(force) - initial_energy) <= 1.0e-12);
    // Compression: uniform cosmic rays in a velocity wave.
    Hierarchy compression = makeTwoPatch(domain);
    run(axisSqueezeGas, uniformCosmicRays, compression);
    for (std::size_t i = 0; i < 8U; ++i) {
      CHUI_REQUIRE(std::abs((compression.gas(0).cosmicRayEnergy()[cellAt(compression, i)] - 0.2) / dt +
                            (4.0 / 3.0) * 0.2 * 0.2 * slope(i)) <= 1.0e-4);
    }
  }
}

// Cold supersonic gas (p/p0 = 1e-6, Mach about 1000) crossing refinement levels
// through a cosmic ray wave: the gas work uses the refluxed face pressure of
// the force, so no coarse cell loses its thermal energy to the mismatch.
void testCosmicRayColdGasAcrossLevels() {
  const auto cold = [](std::array<double, 3> x) {
    GasPrimitive w = uniformGas(x);
    w.pressure = 1.0e-6 * k_pressure;
    w.velocity = {1.0, 0.0, 0.0};
    return w;
  };
  Hierarchy h = makeTwoLevel();
  h.initialize(cold, {0.0, 0.0, 0.0}, {});
  seedCosmicRays(h, waveCosmicRays);
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
  advanceSteps(stepper, 2.0e-3, 40);
}

// Coarse-fine faces carry the cosmic ray force as a refluxed flux, so total
// momentum is conserved across levels with both pressure and cosmic ray waves.
void testCosmicRayMomentumAcrossLevels() {
  Hierarchy h = makeTwoLevel();
  h.initialize(wavyGas, k_b, {});
  seedCosmicRays(h, waveCosmicRays);
  const auto before = h.totals();
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
  advanceSteps(stepper, 0.002, 5);
  const auto after = h.totals();
  for (std::size_t axis = 1; axis <= 3U; ++axis) {
    CHUI_REQUIRE(std::abs(after[axis] - before[axis]) <= 1.0e-12);
  }
}

// A negative cosmic ray energy is refused: in the state handed in, and in the
// candidate end state (injected after the ideal stage), which rolls back.
void testCosmicRayNegativeRefused() {
  const auto refuses = [](MhdLevelStepper& stepper, const MhdLevelAdvanceOptions& options) {
    try {
      return !stepper.advance(cosmosim::mhd::test::isolatedInterval(0.0, 0.001), options).accepted;
    } catch (const MhdError&) {
      return true;
    }
  };
  Hierarchy h = makeTwoLevel();
  h.initialize(movingGas, k_b, {});
  seedCosmicRays(h, waveCosmicRays);
  // Ideal advance: after the post-ideal hook nothing but the end-state check
  // reads the value (a non-ideal half would already refuse it while recovering).
  MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, cosmicRayConfig());
  MhdLevelAdvanceOptions options{};
  const std::vector<double> before(h.gas(0).cosmicRayEnergy().begin(), h.gas(0).cosmicRayEnergy().end());
  std::size_t injected = 0U;
  options.post_ideal_stage = [&]() {
    h.gas(0).cosmicRayEnergy()[5] = -1.0e-3;
    ++injected;
  };
  CHUI_REQUIRE(refuses(stepper, options));
  CHUI_REQUIRE(injected > 0U);
  CHUI_REQUIRE(std::equal(before.begin(), before.end(), h.gas(0).cosmicRayEnergy().begin()));
  options.post_ideal_stage = {};
  h.gas(0).cosmicRayEnergy()[5] = -1.0e-3;
  CHUI_REQUIRE(refuses(stepper, options));
}

// Tiles add ideal-stage work but no heap allocation: a step with dozens of
// tiles allocates about as often as a whole-patch step.
void testIdealStageAllocations() {
  const auto perStep = [](bool tiled) {
    Hierarchy h = makeTwoLevel();
    h.initialize(movingGas, k_b, {});
    MhdLevelStepperConfig config{};
    config.tiled_execution = tiled;
    config.tile_cells = tiled ? 4U : 0U;
    MhdLevelStepper stepper(MhdNumericsPolicy{}, h.domain(), h.bindings(0), {}, config);
    advanceSteps(stepper, 0.001, 2);
    const std::uint64_t before = g_allocations.load();
    advanceSteps(stepper, 0.001, 1);
    return g_allocations.load() - before;
  };
  const std::uint64_t whole = perStep(false);
  const std::uint64_t tiled = perStep(true);
  CHUI_REQUIRE(tiled <= whole + 16U);
}

int main() {
  testIdealStageAllocations();
  testCosmicRayFineGhosts();
  testCosmicRayStableStep();
  testCosmicRayCoupling();
  testCosmicRayColdGasAcrossLevels();
  testCosmicRayMomentumAcrossLevels();
  testCosmicRayNegativeRefused();
  testCosmicRayTwoLevel();
  testCosmicRayOffIdentical();
  testCosmicRayExpansion();
  testCosmicRayRanksAndRefusal();
  testCosmicRayMemoryPlan();
  testSameLevelPeriodicCounts();
  testPhysicalBoundaries();
  testCoarseFineMapping();
  testPostIdealHookAndRestart();
  testMemoryPlan();
  testTwoRankEquivalence();
  testTerminalFaultEntersNoFurtherCollective();
  testTerminalFaultInOwnerStages();
  testPreAcceptRefusalOnOneRank();
  return 0;
}

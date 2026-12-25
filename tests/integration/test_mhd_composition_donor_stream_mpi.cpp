// Pass 20B (R20-06): the bounded donor phase of magnetized composition
// transport, driven through a real MHD attempt exactly as HydroAmrRuntime
// drives it (completeBoundedCompositionTransport). One 16^3 leaf per rank on a
// periodic slab (at most three: with four ranks one has no gas), two-mu
// contact, so the leaf faces need remote donors and receive remote
// corrections.
//
// Oracle: an independent allgather completion (no windows, no cap). The
// bounded result must equal it bit for bit on every rank, under a generous
// cap and under a cap so small that every phase takes many rounds. A cap below
// one entry per peer, faults in each phase and corrupted requests, responses
// and corrections reject the interval on every rank with nothing published;
// the same runtime then repeats the interval and matches the oracle.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#if COSMOSIM_ENABLE_HDF5
#include "support/mhd_composition_fixture.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "workflows/internal/composition_donor_stream.hpp"
#include "workflows/internal/mhd_composition_attempt.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

namespace {

using namespace mhd_composition_fixture;
namespace parallel = cosmosim::parallel;
namespace wi = cosmosim::workflows::internal;

int leafCount(const parallel::MpiContext& mpi) { return std::min(mpi.worldSize(), 3); }

void requireEverywhere(const parallel::MpiContext& mpi, bool ok, const std::string& what) {
  const std::uint64_t failed = mpi.allreduceSumUint64(ok ? 0U : 1U);
  if (failed != 0U) {
    std::fprintf(stderr, "rank %d: %s (%llu rank(s) failed, here %s)\n", mpi.worldRank(), what.c_str(),
                 static_cast<unsigned long long>(failed), ok ? "ok" : "FAILED");
    throw std::runtime_error(what);
  }
}

std::vector<double> gatherDoubles(const parallel::MpiContext& mpi, const std::vector<double>& local) {
  std::vector<std::uint8_t> bytes(local.size() * sizeof(double));
  if (!bytes.empty()) std::memcpy(bytes.data(), local.data(), bytes.size());
  const std::vector<std::uint8_t> all = mpi.allgatherBytesBounded(bytes);
  std::vector<double> out(all.size() / sizeof(double));
  if (!out.empty()) std::memcpy(out.data(), all.data(), all.size());
  return out;
}

// Independent reference completion over plain allgathers: records [id, lanes...].
void referenceStage(core::SimulationState& state, const parallel::MpiContext& mpi,
                    ph::CompositionFluxAccumulator* flux, std::span<const double> stage_a_delta,
                    bool intermediate) {
  const auto& sidecar = state.gas_composition;
  const std::size_t rows = sidecar.enabled() ? sidecar.rowCount() : 0U;
  std::vector<double> ids;
  if (flux != nullptr) {
    for (const std::uint64_t id : flux->requiredRemoteDonorIds()) ids.push_back(static_cast<double>(id));
  }
  const std::vector<double> requested = gatherDoubles(mpi, ids);
  const std::size_t lanes = static_cast<std::size_t>(
      mpi.allreduceMaxUint64(sidecar.enabled() ? sidecar.laneCount() : 0U));
  std::vector<double> answers;
  const auto& d = sidecar.descriptor();
  for (const double id : requested) {
    const auto row = state.rowForGasCellId(static_cast<std::uint64_t>(id));
    if (!row.has_value()) continue;
    const auto value = [&](std::size_t l) {
      return sidecar.value(l, *row) + (stage_a_delta.empty() ? 0.0 : stage_a_delta[l * rows + *row]);
    };
    double mass = 0.0;
    for (std::uint32_t l = 0; l < d.element_lane_count; ++l) mass += value(d.element_lane_begin + l);
    for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) mass += value(d.dust_lane_begin + l);
    answers.push_back(id);
    for (std::size_t l = 0; l < lanes; ++l) answers.push_back(value(l) / mass);
  }
  const std::vector<double> fractions = gatherDoubles(mpi, answers);
  std::vector<double> outbound;
  if (flux != nullptr) {
    std::vector<std::pair<std::uint64_t, std::size_t>> index;
    for (std::size_t at = 0; at < fractions.size(); at += lanes + 1U) {
      index.emplace_back(static_cast<std::uint64_t>(fractions[at]), at + 1U);
    }
    std::sort(index.begin(), index.end());
    std::vector<std::uint64_t> donor_ids;
    std::vector<double> table;
    for (const std::uint64_t id : flux->requiredRemoteDonorIds()) {
      const auto it = std::lower_bound(index.begin(), index.end(), std::pair<std::uint64_t, std::size_t>{id, 0U});
      CHUI_REQUIRE(it != index.end() && it->first == id);
      donor_ids.push_back(id);
      table.insert(table.end(), fractions.begin() + static_cast<std::ptrdiff_t>(it->second),
                   fractions.begin() + static_cast<std::ptrdiff_t>(it->second + lanes));
    }
    flux->setRemoteDonorFractions(donor_ids, table, lanes);
    flux->prepareDeferred(state);
    for (const auto& correction : flux->outboundRemoteCorrections()) {
      outbound.push_back(static_cast<double>(correction.gas_cell_id));
      outbound.insert(outbound.end(), correction.lane_delta_code.begin(), correction.lane_delta_code.end());
    }
  }
  const std::vector<double> corrections = gatherDoubles(mpi, outbound);
  if (flux == nullptr) return;
  for (std::size_t at = 0; at < corrections.size(); at += lanes + 1U) {
    const auto id = static_cast<std::uint64_t>(corrections[at]);
    if (!state.rowForGasCellId(id).has_value()) continue;
    flux->addInboundCorrection(state, id, std::span<const double>(corrections).subspan(at + 1U, lanes));
  }
  if (!stage_a_delta.empty()) flux->addScaledDelta(stage_a_delta, +0.5);
  flux->validatePrepared(state);
  if (!intermediate) wi::admitCompositionSparseActivation(state, *flux, nullptr, "test.sparse_rows");
}

struct StreamSetup {
  bool reference = false;
  std::uint64_t cap = 64ULL << 20U;
  std::function<void(wi::CompositionStreamKind, std::span<std::uint8_t>)> tamper{};
};

struct Rig {
  const parallel::MpiContext& mpi;
  core::FrozenConfig frozen;
  core::SimulationState state;
  core::UnitSystem units{};
  core::MemoryGovernor governor{core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 31U}};
  std::unique_ptr<wi::MhdRuntimeBridge> bridge;
  std::unique_ptr<wi::MhdCompositionAttempt> attempt;
  core::IntegratorState integrator{};
  wi::MhdDomainSpec domain{};
  StreamSetup setup{};
  wi::CompositionDonorStreamStats stats{};

  Rig(const parallel::MpiContext& context, core::FrozenConfig config) : mpi(context), frozen(std::move(config)) {
    const int leaves = leafCount(mpi);
    if (mpi.worldRank() < leaves) {
      state = makeState(frozen.config, CompositionPattern::kContact, static_cast<std::uint32_t>(mpi.worldRank()),
                        static_cast<std::uint32_t>(mpi.worldRank()));
    }
    domain = {{0.0, 0.0, 0.0}, {static_cast<double>(leaves), 1.0, 1.0}, core::BoundaryCondition::kPeriodic};
    bridge = std::make_unique<wi::MhdRuntimeBridge>(frozen.config, mpi, nullptr, units);
    wi::MhdCompositionAttempt::DistributedCompletion completion =
        [this](ph::CompositionFluxAccumulator* flux, const wi::MhdCompositionAttempt::RemoteOwnerMap& owners,
               std::span<const double> stage_a_delta, bool intermediate) {
          if (setup.reference) {
            referenceStage(state, mpi, flux, stage_a_delta, intermediate);
            return;
          }
          wi::CompositionDonorStreamOptions options;
          options.governor = &governor;
          options.communication_cap_bytes = setup.cap;
          options.coexisting_bytes = owners.capacity() * sizeof(owners[0]);
          options.sequence = 7U;
          options.stage = intermediate ? 0U : 1U;
          options.epoch = 11U;
          options.tamper = setup.tamper;
          wi::completeBoundedCompositionTransport(mpi, state, flux, owners, stage_a_delta, intermediate, options,
                                                  stats);
        };
    attempt = std::make_unique<wi::MhdCompositionAttempt>(state, *bridge, nullptr, mpi, std::move(completion));
  }
  double seedAndForecast() {
    bridge->ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
    return bridge->stableTimeStep(state, integrator, domain, false);
  }
  void advance(double dt) {
    integrator.dt_time_code = dt;
    integrator.current_time_code = 0.0;
    core::StepContext context{.state = state, .integrator_state = integrator};
    const wi::MhdRuntimeBridge::CompositionAttemptHooks hooks = attempt->hooks();
    bridge->advance(context, domain,
                    cosmosim::hydro::temperatureKelvinPerInternalEnergyCode(k_gamma, units.velocity_si_per_code),
                    &hooks);
  }
  [[nodiscard]] bool released() const {
    const auto s = governor.snapshot();
    return s.committed_bytes == 0U && s.reserved_bytes == 0U;
  }
};

struct Oracle {
  Snapshot start;
  Snapshot end;
  double dt = 0.0;
};

Oracle referenceRun(const parallel::MpiContext& mpi, const core::FrozenConfig& config) {
  Rig rig(mpi, config);
  rig.setup.reference = true;
  Oracle oracle;
  oracle.dt = 0.5 * rig.seedAndForecast();
  oracle.start = snapshot(rig.state);
  rig.advance(oracle.dt);
  oracle.end = snapshot(rig.state);
  requireEverywhere(mpi, rig.attempt->committed() == rig.state.gas_composition.enabled(), "reference committed");
  return oracle;
}

void boundedMatches(const parallel::MpiContext& mpi, const core::FrozenConfig& config, const Oracle& oracle,
                    std::uint64_t cap, bool many_rounds) {
  Rig rig(mpi, config);
  rig.setup.cap = cap;
  requireEverywhere(mpi, rig.seedAndForecast() == 2.0 * oracle.dt, "same forecast");
  requireEverywhere(mpi, sameSnapshot(oracle.start, snapshot(rig.state)), "same start state");
  rig.advance(oracle.dt);
  const std::string label = "cap " + std::to_string(cap);
  requireEverywhere(mpi, sameSnapshot(oracle.end, snapshot(rig.state)), label + ": bitwise equals the reference");
  requireEverywhere(mpi, rig.released(), label + ": stream leases released");
  requireEverywhere(mpi, rig.stats.peak_attempted_bytes <= cap, label + ": attempted peak within the cap");
  // Every check is collective: a rank without gas passes it trivially.
  const bool gas = rig.state.gas_composition.enabled();
  // Same-level leaves: both owners compute the shared face, so only donors
  // cross ranks here; corrections are covered by directCases().
  requireEverywhere(mpi, !gas || (rig.stats.logical_sent_bytes > 0U && rig.stats.donor_rounds > 0U),
                    label + ": donors crossed ranks");
  if (mpi.worldRank() == 0) {
    std::printf("  %s: window donor %llu correction %llu entries, rounds %llu/%llu, buffers %llu, peak %llu, "
                "sent %llu\n",
                label.c_str(), static_cast<unsigned long long>(rig.stats.donor_window_entries),
                static_cast<unsigned long long>(rig.stats.correction_window_entries),
                static_cast<unsigned long long>(rig.stats.donor_rounds),
                static_cast<unsigned long long>(rig.stats.correction_rounds),
                static_cast<unsigned long long>(rig.stats.peak_stream_buffer_bytes),
                static_cast<unsigned long long>(rig.stats.peak_attempted_bytes),
                static_cast<unsigned long long>(rig.stats.logical_sent_bytes));
  }
  if (many_rounds) {
    // Two stages, each with many windows.
    requireEverywhere(mpi, !gas || rig.stats.donor_rounds > 4U,
                      label + ": the window is bounded by the cap");
  }
}

// Rejects, publishes nothing, then the same rig repeats the clean interval.
void rejectedThenRetried(const parallel::MpiContext& mpi, const core::FrozenConfig& config, const Oracle& oracle,
                         const std::string& label, const std::function<void(Rig&)>& arm,
                         const std::string& expected_on_reporting_rank) {
  Rig rig(mpi, config);
  (void)rig.seedAndForecast();
  arm(rig);
  std::string message;
  try {
    rig.advance(oracle.dt);
  } catch (const std::exception& error) {
    message = error.what();
  }
  unsetenv("COSMOSIM_MPI_TEST_FAULT");
  requireEverywhere(mpi, !message.empty(), label + ": rejected everywhere");
  requireEverywhere(mpi, mpi.allreduceMaxUint64(message.find(expected_on_reporting_rank) != std::string::npos) == 1U,
                    label + ": diagnostic '" + message + "'");
  requireEverywhere(mpi, sameSnapshot(oracle.start, snapshot(rig.state)) && !rig.attempt->committed(),
                    label + ": nothing published");
  requireEverywhere(mpi, rig.released(), label + ": stream leases released");
  rig.setup = StreamSetup{};
  rig.advance(oracle.dt);
  requireEverywhere(mpi, sameSnapshot(oracle.end, snapshot(rig.state)), label + ": retry equals the clean run");
}

// Window payload layout (composition_donor_stream.cpp): a 64-byte header
// {magic, kind, stage, layout, lanes, sequence, epoch, count, total}, records
// of [id] (request) or [id, lanes...] after it.
void corruptAt(std::span<std::uint8_t> payload, std::size_t offset, std::uint64_t value) {
  if (offset + sizeof(value) <= payload.size()) std::memcpy(payload.data() + offset, &value, sizeof(value));
}

// ---------------------------------------------------------------------------
// Direct accumulator records with remote update targets (the coarse/fine
// shape): every leaf mirrors onto the x = 0 cells of both neighbour slabs, so
// with three slabs each such cell receives two sources.
// ---------------------------------------------------------------------------

struct DirectRun {
  const parallel::MpiContext& mpi;
  core::SimulationState state;
  std::vector<std::pair<std::uint64_t, int>> owners;

  DirectRun(const parallel::MpiContext& context, const core::SimulationConfig& config) : mpi(context) {
    const int leaves = leafCount(mpi);
    const int me = mpi.worldRank();
    if (me >= leaves) return;
    state = makeState(config, CompositionPattern::kContact, static_cast<std::uint32_t>(me),
                      static_cast<std::uint32_t>(me));
    for (int slab = 0; slab < leaves; ++slab) {
      if (slab == me) continue;
      for (std::uint32_t row = 0; row < k_n * k_n * k_n; ++row) {
        owners.emplace_back(1000U + static_cast<std::uint64_t>(slab) * k_n * k_n * k_n + row, slab);
      }
    }
    std::sort(owners.begin(), owners.end());
  }

  [[nodiscard]] std::unique_ptr<ph::CompositionFluxAccumulator> records() const {
    if (!state.gas_composition.enabled()) return nullptr;
    auto flux = std::make_unique<ph::CompositionFluxAccumulator>(state);
    flux->setIntermediateCommit(true);
    const int leaves = leafCount(mpi);
    const int me = mpi.worldRank();
    using Side = ph::CompositionFluxAccumulator::ResolvedSide;
    for (const int dir : {+1, -1}) {
      const auto target = static_cast<std::uint64_t>((me + dir + leaves) % leaves);
      for (std::uint32_t k = 0; k < k_n; ++k) {
        for (std::uint32_t j = 0; j < k_n; ++j) {
          const std::uint32_t local = (dir > 0 ? k_n - 1U : 0U) + k_n * (j + k_n * k);
          const std::uint64_t remote = 1000U + target * k_n * k_n * k_n + k_n * (j + k_n * k);
          const double sign = (j + k) % 2U == 0U ? 1.0 : -1.0;  // local and remote donors
          const double mass = sign * (dir > 0 ? 1.0e-3 : 0.7e-3) * state.cells.mass_code[local];
          flux->recordResolvedTransfer(Side{local, 0U, true},
                                       Side{ph::CompositionFluxAccumulator::k_unresolved, remote, true}, mass);
        }
      }
    }
    return flux;
  }

  // Returns the prepared delta; `stats` receives the bounded run's telemetry.
  std::vector<double> run(const StreamSetup& setup, core::MemoryGovernor& governor,
                          wi::CompositionDonorStreamStats& stats) {
    auto flux = records();
    if (setup.reference) {
      referenceStage(state, mpi, flux.get(), {}, /*intermediate=*/true);
    } else {
      wi::CompositionDonorStreamOptions options;
      options.governor = &governor;
      options.communication_cap_bytes = setup.cap;
      options.sequence = 7U;
      options.epoch = 11U;
      options.tamper = setup.tamper;
      wi::completeBoundedCompositionTransport(mpi, state, flux.get(), owners, {}, /*intermediate=*/true,
                                              options, stats);
    }
    return flux == nullptr ? std::vector<double>{} : copyOf(flux->preparedDelta());
  }
};

void directCases(const parallel::MpiContext& mpi, const core::FrozenConfig& config) {
  DirectRun direct(mpi, config.config);
  core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 31U});
  const auto released = [&]() {
    const auto snap = governor.snapshot();
    return snap.committed_bytes == 0U && snap.reserved_bytes == 0U;
  };
  wi::CompositionDonorStreamStats unused;
  const std::vector<double> expected = direct.run(StreamSetup{.reference = true}, governor, unused);
  for (const std::uint64_t cap : {64ULL << 20U, 128ULL << 10U}) {
    wi::CompositionDonorStreamStats stats;
    const std::vector<double> got = direct.run(StreamSetup{.cap = cap}, governor, stats);
    const std::string label = "direct cap " + std::to_string(cap);
    requireEverywhere(mpi, sameBits(expected, got), label + ": delta bitwise equals the reference");
    requireEverywhere(mpi, released() && stats.peak_attempted_bytes <= cap, label + ": released, within cap");
    const bool gas = direct.state.gas_composition.enabled();
    if (mpi.worldRank() == 0) {
      std::printf("  %s: rounds donor %llu correction %llu, windows %llu/%llu, peak %llu\n", label.c_str(),
                  static_cast<unsigned long long>(stats.donor_rounds),
                  static_cast<unsigned long long>(stats.correction_rounds),
                  static_cast<unsigned long long>(stats.donor_window_entries),
                  static_cast<unsigned long long>(stats.correction_window_entries),
                  static_cast<unsigned long long>(stats.peak_attempted_bytes));
    }
    requireEverywhere(mpi, !gas || (stats.donor_rounds > 0U && stats.correction_rounds > 0U),
                      label + ": donors and corrections crossed ranks");
    if (cap < (1ULL << 20U)) {
      requireEverywhere(mpi, !gas || stats.correction_rounds > 2U, label + ": correction window bounded by the cap");
    }
  }
  const auto refused = [&](const std::string& label, StreamSetup setup, const std::string& fault,
                           const std::string& expected_text) {
    if (!fault.empty()) setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1);
    std::string message;
    wi::CompositionDonorStreamStats stats;
    try {
      (void)direct.run(setup, governor, stats);
    } catch (const std::exception& error) {
      message = error.what();
    }
    unsetenv("COSMOSIM_MPI_TEST_FAULT");
    requireEverywhere(mpi, !message.empty(), label + ": rejected everywhere");
    requireEverywhere(mpi, mpi.allreduceMaxUint64(message.find(expected_text) != std::string::npos) == 1U,
                      label + ": diagnostic '" + message + "'");
    requireEverywhere(mpi, released(), label + ": leases released");
    wi::CompositionDonorStreamStats clean;
    requireEverywhere(mpi, sameBits(expected, direct.run(StreamSetup{}, governor, clean)),
                      label + ": repeat equals the reference");
  };
  // B2 (MHD-C20-02): a cap that cannot hold the donor exchange is refused before
  // the donor table exists. 256 B holds nothing; 8 KiB holds the borrowed ids
  // but not the table.
  for (const std::uint64_t cap : {std::uint64_t{256U}, std::uint64_t{8192U}}) {
    auto flux = direct.records();
    const std::uint64_t before = flux == nullptr ? 0U : flux->ownedCapacityBytes();
    wi::CompositionDonorStreamOptions options;
    options.governor = &governor;
    options.communication_cap_bytes = cap;
    options.sequence = 7U;
    options.epoch = 11U;
    wi::CompositionDonorStreamStats stats;
    std::string message;
    try {
      wi::streamCompositionDonorFractions(mpi, direct.state, flux.get(), direct.owners, {}, options, stats);
    } catch (const std::exception& error) {
      message = error.what();
    }
    const std::string label = "donor cap " + std::to_string(cap);
    requireEverywhere(mpi, mpi.allreduceMaxUint64(message.find("communication cap") != std::string::npos) == 1U,
                      label + ": refused '" + message + "'");
    requireEverywhere(mpi, flux == nullptr || flux->ownedCapacityBytes() == before,
                      label + ": refused before the donor table was allocated");
    requireEverywhere(mpi, released(), label + ": leases released");
  }
  refused("correction fault", StreamSetup{}, "composition_correction:" + std::to_string(std::min(1, mpi.worldSize() - 1)),
          "composition_correction");
  const auto corrupt = [&](std::size_t offset, std::uint64_t value) {
    StreamSetup setup;
    if (mpi.worldRank() == 0) {
      setup.tamper = [offset, value](wi::CompositionStreamKind kind, std::span<std::uint8_t> payload) {
        if (kind == wi::CompositionStreamKind::kCorrection) corruptAt(payload, offset, value);
      };
    }
    return setup;
  };
  refused("non-finite correction",
          corrupt(72U, std::bit_cast<std::uint64_t>(std::numeric_limits<double>::quiet_NaN())), "",
          "non-finite inbound remote correction");
  // The second record repeats the first record's cell.
  StreamSetup duplicate;
  if (mpi.worldRank() == 0) {
    const std::size_t record = sizeof(std::uint64_t) + direct.state.gas_composition.laneCount() * sizeof(double);
    duplicate.tamper = [record](wi::CompositionStreamKind kind, std::span<std::uint8_t> payload) {
      std::uint64_t first = 0U;
      if (kind != wi::CompositionStreamKind::kCorrection || payload.size() < 64U + record + sizeof(first)) return;
      std::memcpy(&first, payload.data() + 64U, sizeof(first));
      corruptAt(payload, 64U + record, first);
    };
  }
  refused("duplicate correction", duplicate, "", "duplicate or unordered correction");
  refused("foreign cell correction", corrupt(64U, std::numeric_limits<std::uint64_t>::max()), "",
          "non-local cell");
  refused("wrong section", corrupt(8U, 2U), "", "wrong section");
}

int run(const parallel::MpiContext& mpi) {
  const TableSpec table = writeTable(core::UnitSystem{}, 1.0e-2,
                                     "chui_pass20b_donor_np" + std::to_string(mpi.worldSize()) + "_rank" +
                                         std::to_string(mpi.worldRank()));
  const core::FrozenConfig config =
      makeConfig(Backend::kFixedHybrid, Provider::kConstant, table.path, table.eta_ref_cgs);
  const Oracle oracle = referenceRun(mpi, config);
  boundedMatches(mpi, config, oracle, 64ULL << 20U, false);
  boundedMatches(mpi, config, oracle, 224ULL << 10U, true);

  const int last = mpi.worldSize() - 1;
  rejectedThenRetried(mpi, config, oracle, "cap below one entry per peer",
                      [](Rig& rig) { rig.setup.cap = 256U; }, "communication cap cannot hold one entry");
  const std::vector<std::pair<std::string, int>> faults{
      {"composition_donor_request", std::min(1, last)},
      {"composition_donor_response", 0}};
  for (const auto& [phase, rank] : faults) {
    const std::string fault = phase + ":" + std::to_string(rank);
    rejectedThenRetried(mpi, config, oracle, "fault " + fault,
                        [&fault](Rig&) { setenv("COSMOSIM_MPI_TEST_FAULT", fault.c_str(), 1); }, phase);
  }
  // Corruption from rank 0 only; the receiving rank detects it.
  struct Corruption {
    std::string name;
    wi::CompositionStreamKind kind;
    std::function<void(std::span<std::uint8_t>)> mutate;
    std::string expected;
  };
  const std::vector<Corruption> corruptions{
      {"duplicate request", wi::CompositionStreamKind::kRequest,
       [](std::span<std::uint8_t> p) {
         std::uint64_t first = 0U;
         if (p.size() >= 80U) {
           std::memcpy(&first, p.data() + 64U, sizeof(first));
           corruptAt(p, 72U, first);
         }
       },
       "duplicate or unordered donor request"},
      {"stale sequence", wi::CompositionStreamKind::kRequest,
       [](std::span<std::uint8_t> p) { corruptAt(p, 32U, 6U); }, "stale or foreign step"},
      {"foreign layout", wi::CompositionStreamKind::kResponse,
       [](std::span<std::uint8_t> p) { corruptAt(p, 16U, 1234U); }, "layout differs"},
      {"wrong response cell", wi::CompositionStreamKind::kResponse,
       [](std::span<std::uint8_t> p) { corruptAt(p, 64U, 1U); }, "wrong cell"},
      {"overlong window", wi::CompositionStreamKind::kResponse,
       [](std::span<std::uint8_t> p) { corruptAt(p, 48U, 1ULL << 40U); }, "window count out of range"},
  };
  for (const Corruption& corruption : corruptions) {
    rejectedThenRetried(
        mpi, config, oracle, corruption.name,
        [&](Rig& rig) {
          if (mpi.worldRank() != 0) return;
          rig.setup.tamper = [&corruption](wi::CompositionStreamKind kind, std::span<std::uint8_t> payload) {
            if (kind == corruption.kind) corruption.mutate(payload);
          };
        },
        corruption.expected);
  }
  directCases(mpi, config);
  std::filesystem::remove(table.path);
  if (mpi.worldRank() == 0) std::printf("test_mhd_composition_donor_stream_mpi: PASS\n");
  return 0;
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#endif
  (void)argc;
  (void)argv;
  int status = 77;
#if COSMOSIM_ENABLE_HDF5
  try {
    const parallel::MpiContext mpi;
    if (mpi.worldSize() < 2) {
      std::fprintf(stderr, "SKIPPED: the donor stream needs at least two ranks\n");
    } else {
      status = run(mpi);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "test_mhd_composition_donor_stream_mpi: %s\n", error.what());
    status = 1;
#if COSMOSIM_ENABLE_MPI
    MPI_Abort(MPI_COMM_WORLD, status);
#endif
  }
#endif
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return status;
}

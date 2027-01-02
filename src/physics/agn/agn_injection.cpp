#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/physics/agn/agn_injection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_supply.hpp"
#include "cosmosim/physics/agn/agn_refinement_queue.hpp"
#include "cosmosim/physics/source_transaction.hpp"

namespace cosmosim::physics {
namespace {

using Vec3 = std::array<double, 3>;
[[nodiscard]] double dot(const Vec3& a, const Vec3& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
[[nodiscard]] double norm(const Vec3& a) noexcept { return std::sqrt(dot(a, a)); }

// Statistics accumulator slots (round kAgnStatistics). "max" slots merge by max.
enum Acc : std::size_t {
  kSumOmega = 0,
  kSumWeightMass = 1,
  kSumWeightMassCv = 2,
  kKickNet = 3,  // 3..5
  kKickB = 6,
  kKickC = 7,
  kLobePlusOmega = 8,
  kLobePlusB = 9,
  kLobePlusC = 10,
  kLobeMinusOmega = 11,
  kLobeMinusB = 12,
  kLobeMinusC = 13,
  kWindDirection = 14,  // 14..16: sum w m r_hat
  kCells = 17,
  kMaxOmegaOverMass = 18,         // max slot
  kMaxLobeOmegaOverMass = 19,     // max slot
  kMinCellWidth = 20,             // min slot (stored as -width for max merge)
  // Commit-round replies.
  kGasEnergy = 24,
  kGasMomentum = 25,  // 25..27
  kGasMass = 28,
  kThermalShare = 29,
  kKickShare = 30,
  kJetShare = 31,
  kWindShare = 32,
  kMomentumTermScale = 33,  // sum |dp_a| ((2|p_a| + |dp_a|) / 2m + |v_bh,a|), kick and entrainment
  // Pass 02 statistics slots.
  kLobePlusX = 35,         // sum_lobe+  omega^2 (r.n) / m   (kick-jet cross term)
  kLobeMinusX = 36,        // sum_lobe- -omega^2 (r.n) / m
  kMaxCellWidth = 37,      // max slot: coarsest recipient full width (A14)
  kLobePlusWm = 38,        // sum_lobe+ w m (mass-loaded jets)
  kLobeMinusWm = 39,
  kOverlapDeferred = 40,   // cells where a higher-priority momentum source wins (A05)
  kUnresolvedMass = 41,    // sum w m over cells wider than the required width (A14)
  kSumWeightMassT = 42,    // sum w m T (source history)
};
// Commit parameters.
enum Par : std::size_t {
  kCosHalfAngle = 0,
  kThermalQ = 1,
  kThermalReservoir = 2,
  kThermalNorm = 3,
  kKickA = 4,
  kJetA = 5,
  kLobePlusNorm = 6,
  kLobeMinusNorm = 7,
  kWindMass = 8,
  kWindVelocity = 9,
  kWindSpecificThermal = 10,
  kWindNorm = 11,
  kWindElementFraction = 12,  // 12..22
  kWindMetalFraction = 23,
  // Pass 02 parameter slots (k_bh_query_parameter_count = 32).
  kJetMassLoaded = 24,
  kJetMass = 25,
  kJetVelocity = 26,
  kLobePlusWmNorm = 27,
  kLobeMinusWmNorm = 28,
  kMomentumFlag = 29,      // statistics round: source carries momentum channels
  kPriority = 30,          // statistics round: interval-rotated priority (exact in double: 52-bit)
  kRequiredWidth = 31,     // statistics round: required cell width (proper) or 0
};

[[nodiscard]] std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}
// 52-bit priority: exactly representable in the double parameter lane; ties
// are broken by the BH id.
[[nodiscard]] double overlapPriority(std::uint64_t bh_id, std::uint64_t interval) noexcept {
  return static_cast<double>(splitmix64(bh_id ^ splitmix64(interval)) >> 12U);
}

struct Pending {
  std::uint32_t bh_row = 0U;
  std::uint32_t particle_row = 0U;
  std::uint64_t id = 0U;
  Vec3 position{};
  Vec3 velocity{};
  BlackHoleEngineRecord record{};
  std::array<double, k_bh_reply_accumulator_count> stats{};
  double thermal_q = 0.0;
  double kick_q = 0.0;
  double jet_q = 0.0;
  double wind_q = 0.0;
  double wind_mass = 0.0;
  double jet_mass = 0.0;        // pass 02 (A11): mass-loaded jet release
  double kick_amplitude = 0.0;  // pass 02 (A05): staged for the jet cross term
  std::size_t history_row = 0U;
};

void mergeStats(std::array<double, k_bh_reply_accumulator_count>& into,
                const std::array<double, k_bh_reply_accumulator_count>& from, bool first) {
  for (std::size_t k = 0; k < k_bh_reply_accumulator_count; ++k) {
    if (k == kMaxOmegaOverMass || k == kMaxLobeOmegaOverMass || k == kMinCellWidth || k == kMaxCellWidth) {
      into[k] = first ? from[k] : std::max(into[k], from[k]);
    } else {
      into[k] += from[k];
    }
  }
}

// Size of the products inside a kinetic change before any of them cancel:
// sum_a |d_a| (2 |x_a| + |d_a|).
[[nodiscard]] double kineticTermScale(const Vec3& x, const Vec3& d) noexcept {
  double scale = 0.0;
  for (std::size_t a = 0; a < 3U; ++a) scale += std::abs(d[a]) * (2.0 * std::abs(x[a]) + std::abs(d[a]));
  return scale;
}

// The same for one cell's momentum change, plus the term it leaves in the black
// hole's frame: the owner's sums carry dp . v_bh, also when the recoil cancels.
[[nodiscard]] double momentumTermScale(double m, const Vec3& p, const Vec3& dp, const Vec3& v_bh) noexcept {
  double scale = kineticTermScale(p, dp) / (2.0 * m);
  for (std::size_t a = 0; a < 3U; ++a) scale += std::abs(dp[a] * v_bh[a]);
  return scale;
}

}  // namespace

bool solveEnergyConsistentAmplitude(double c, double b, double q, double& a) noexcept {
  a = 0.0;
  if (!(q >= 0.0) || !(c >= 0.0) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(q)) return false;
  if (q == 0.0) return true;
  if (c == 0.0) {
    if (b > 0.0) {
      a = q / b;
      return true;
    }
    return false;
  }
  const double disc = b * b + 4.0 * c * q;  // >= b^2 >= 0
  const double root = std::sqrt(disc);
  // Cancellation-free form of the nonnegative root.
  a = b >= 0.0 ? 2.0 * q / (b + root) : (root - b) / (2.0 * c);
  return std::isfinite(a) && a >= 0.0;
}

double cellKineticIncrement(double m, const std::array<double, 3>& p, double dm, const std::array<double, 3>& dp) noexcept {
  // |p + dp|^2 / (2 (m + dm)) - |p|^2 / (2 m), rearranged so the two kinetic
  // energies are never subtracted: a fast cell's is far larger than the change,
  // and the round-off of their difference alone would fail the energy closure.
  const Vec3 two_p_dp{2.0 * p[0] + dp[0], 2.0 * p[1] + dp[1], 2.0 * p[2] + dp[2]};
  return (dot(dp, two_p_dp) - dm * dot(p, p) / m) / (2.0 * (m + dm));
}

AgnFeedbackInjector::AgnFeedbackInjector(core::AgnFeedbackConfig config) : m_config(std::move(config)) {
  if (m_config.model != core::AgnFeedbackModelConfig::kChannelsV1) {
    throw std::invalid_argument("AgnFeedbackInjector requires physics.agn_feedback_model=channels_v1");
  }
}

AgnInjectionReport AgnFeedbackInjector::apply(core::SimulationState& state, const AgnInjectionContext& ctx,
                                              BhSupportExchange& exchange) const {
  ctx.frame.validate();
  AgnInjectionReport report;
  BlackHoleEngineStore store(state);
  const std::uint32_t rank = exchange.worldRank();
  const double c_light = ctx.frame.speedOfLightCode();
  const double v_max = m_config.max_velocity_c_fraction * c_light;
  const double cos_half = std::cos(m_config.jet_half_opening_deg * core::constants::k_pi / 180.0);
  const double km_s_code = 1.0e3 / ctx.frame.velocity_si_per_code;

  // Exchange buffers are admitted by the exchange itself.
  core::MemoryReservation owner_lists_lease;
  core::MemoryReservation queue_lease;
  collectiveStage(exchange, "agn.owner_lists.admission", [&] {
    if (ctx.memory_governor == nullptr) return;
    constexpr std::size_t k_owner_bytes = sizeof(Pending) + sizeof(BhSupportQuery) + sizeof(AgnRefinementRequest) +
        sizeof(ConservedIncrement) + sizeof(std::array<double, 4>) + sizeof(Vec3) + sizeof(double) +
        sizeof(BlackHoleEngineRecord) + sizeof(std::uint8_t) + sizeof(AgnSourceHistory);
    owner_lists_lease = ctx.memory_governor->reserve(core::MemoryClass::kPhaseResident,
        state.black_holes.size() * k_owner_bytes, "bh.agn_injection.owner_lists");
    owner_lists_lease.commit();
    if (m_config.refinement_enabled) {
      // The persisted refinement queue block, at most one row per black hole.
      queue_lease = ctx.memory_governor->reserve(core::MemoryClass::kPhaseResident,
          state.black_holes.size() * sizeof(AgnRefinementQueueRecord), "bh.agn_injection.refinement_queue");
      queue_lease.commit();
    }
  });
  // C14: every black hole takes part in the nearest-hole split of the jet
  // tracer. Gathered and admitted before any mutation.
  struct TracerCentre {
    std::uint64_t id = 0U;
    Vec3 position{};
  };
  struct TracerShare {
    double mass = 0.0;
    double volume = 0.0;
    double radius = 0.0;
  };
  const std::uint32_t tracer_lane = state.gas_composition.enabled()
      ? state.gas_composition.descriptor().jet_tracer_lane
      : core::GasCompositionLayoutDescriptor::k_no_lane;
  // A rank may hold no gas: the split runs when any rank carries the lane.
  const bool tracer = !exchange.allAgree(tracer_lane == core::GasCompositionLayoutDescriptor::k_no_lane);
  std::vector<TracerCentre> centres;
  std::vector<TracerShare> shares_local;
  core::MemoryReservation tracer_lease;
  if (tracer) {
    std::vector<TracerCentre> local;
    collectiveStage(exchange, "agn.jet_tracer.centres", [&] {
      local.reserve(state.black_holes.size());
      for (std::size_t b = 0; b < state.black_holes.size(); ++b) {
        const std::size_t p = state.black_holes.particle_index[b];
        local.push_back({state.particle_sidecar.particle_id[p],
                         {state.particles.position_x_comoving[p], state.particles.position_y_comoving[p],
                          state.particles.position_z_comoving[p]}});
      }
    });
    const std::vector<std::uint8_t> all = exchange.allgatherBytes(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(local.data()), local.size() * sizeof(TracerCentre)));
    collectiveStage(exchange, "agn.jet_tracer.admission", [&] {
      const std::size_t count = all.size() / sizeof(TracerCentre);
      if (ctx.memory_governor != nullptr) {
        tracer_lease = ctx.memory_governor->reserve(core::MemoryClass::kPhaseResident,
            count * (sizeof(TracerCentre) + (exchange.worldSize() + 1U) * sizeof(TracerShare)),
            "bh.agn_injection.jet_tracer");
        tracer_lease.commit();
      }
      centres.resize(count);
      if (count > 0U) std::memcpy(centres.data(), all.data(), count * sizeof(TracerCentre));
      std::sort(centres.begin(), centres.end(),
                [](const TracerCentre& a, const TracerCentre& b) { return a.id < b.id; });
      shares_local.resize(count);
    });
  }
  std::vector<Pending> sources;
  sources.reserve(state.black_holes.size());
  report.source_history.reserve(state.black_holes.size());
  for (std::size_t b = 0; b < state.black_holes.size(); ++b) {
    Pending s;
    s.bh_row = static_cast<std::uint32_t>(b);
    s.particle_row = state.black_holes.particle_index[b];
    s.id = state.particle_sidecar.particle_id[s.particle_row];
    if (!store.has(s.id)) continue;
    s.record = store.get(s.id);
    {
      std::uint64_t last = 0U;
      if (bhEventCursorInterval(s.record.mechanical_event_cursor, last) && last >= ctx.interval_index) {
        ++report.replay_skipped;  // exactly-once: this interval was already committed
        continue;
      }
    }
    s.position = {state.particles.position_x_comoving[s.particle_row], state.particles.position_y_comoving[s.particle_row],
                  state.particles.position_z_comoving[s.particle_row]};
    s.velocity = {state.particles.velocity_x_peculiar[s.particle_row], state.particles.velocity_y_peculiar[s.particle_row],
                  state.particles.velocity_z_peculiar[s.particle_row]};
    // Radiation channel disposition (exactly once).
    BlackHoleEngineRecord& r = s.record;
    AgnSourceHistory history;
    history.bh_id = s.id;
    history.eddington_rate_ratio = r.last_eddington_rate_ratio;
    history.accretion_flags = r.flags;
    history.kernel_radius_proper = r.last_kernel_radius_proper_code;
    const double escaped_before = report.radiation_escaped_code;
    const double coupled_before = report.radiation_locally_coupled_code;
    switch (m_config.radiation_coupling) {
      case core::AgnRadiationCouplingConfig::kNone:
        r.cumulative_escaped_radiation_energy_code += r.pending_radiation_energy_code;
        report.radiation_escaped_code += r.pending_radiation_energy_code;
        r.pending_radiation_energy_code = 0.0;
        break;
      case core::AgnRadiationCouplingConfig::kLocalEmpirical: {
        const double coupled = m_config.local_empirical_fraction * r.pending_radiation_energy_code;
        const double escaped = r.pending_radiation_energy_code - coupled;
        r.pending_thermal_energy_code += coupled;
        r.cumulative_escaped_radiation_energy_code += escaped;
        report.radiation_locally_coupled_code += coupled;
        report.radiation_escaped_code += escaped;
        r.pending_radiation_energy_code = 0.0;
        break;
      }
      case core::AgnRadiationCouplingConfig::kRtTransport:
        break;  // consumed by the RT AGN source provider
    }
    const bool any = r.pending_thermal_energy_code > 0.0 || r.pending_kick_energy_code > 0.0 ||
        r.pending_jet_energy_code > 0.0 || r.pending_wind_energy_code > 0.0 || r.pending_wind_mass_code > 0.0;
    history.radiation_escaped_code = report.radiation_escaped_code - escaped_before;
    history.radiation_coupled_code = report.radiation_locally_coupled_code - coupled_before;
    if (!any) {
      store.put(s.id, r);
      if (history.radiation_escaped_code > 0.0 || history.radiation_coupled_code > 0.0) {
        report.source_history.push_back(history);
      }
      continue;
    }
    s.history_row = report.source_history.size();
    report.source_history.push_back(history);
    sources.push_back(s);
  }
  std::sort(sources.begin(), sources.end(), [](const Pending& a, const Pending& b) { return a.id < b.id; });
  report.sources = sources.size();

  // Round A: support statistics.
  std::vector<BhSupportQuery> queries;
  queries.reserve(sources.size());
  if (m_config.refinement_enabled) report.refinement_requests.reserve(sources.size());
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const Pending& s = sources[i];
    BhSupportQuery q;
    q.bh_id = s.id;
    q.query_index = i;
    q.origin_rank = rank;
    q.round = BhSupportRound::kAgnStatistics;
    q.position_stored = s.position;
    q.velocity_peculiar = s.velocity;
    q.kernel_radius_proper = s.record.last_kernel_radius_proper_code;
    q.support_radius_stored = ctx.frame.storedLength(q.kernel_radius_proper);
    const double jn = norm(s.record.disk_angular_momentum_code);
    const double sn = norm(s.record.spin_angular_momentum_code);
    const Vec3& j = sn > 0.0 ? s.record.spin_angular_momentum_code : s.record.disk_angular_momentum_code;
    const double n = sn > 0.0 ? sn : jn;
    q.axis = n > 0.0 ? Vec3{j[0] / n, j[1] / n, j[2] / n} : Vec3{0.0, 0.0, 0.0};
    q.bh_mass_code = state.particles.mass_code[s.particle_row];
    q.parameters[kCosHalfAngle] = cos_half;
    const BlackHoleEngineRecord& rr = s.record;
    q.parameters[kMomentumFlag] = (rr.pending_kick_energy_code > 0.0 || rr.pending_jet_energy_code > 0.0 ||
                                   rr.pending_wind_energy_code > 0.0 || rr.pending_wind_mass_code > 0.0)
        ? 1.0 : 0.0;
    q.parameters[kPriority] = overlapPriority(s.id, ctx.interval_index);
    q.parameters[kRequiredWidth] = m_config.refinement_enabled
        ? 2.0 * q.kernel_radius_proper / m_config.refinement_injection_cells : 0.0;
    queries.push_back(q);
  }
  // Support cells per routed query on this rank, from the statistics round.
  std::vector<std::size_t> recipient_counts;
  auto evaluate = [&](std::span<const BhSupportQuery> routed, bool commit_round,
                      SourceTransactionBatch* batch) -> std::vector<BhSupportReply> {
    std::vector<BhSupportReply> replies(routed.size());
    std::vector<SourceTransactionPlan> plans(routed.size());
    for (std::size_t i = 0; i < routed.size(); ++i) {
      replies[i].bh_id = routed[i].bh_id;
      replies[i].query_index = routed[i].query_index;
      replies[i].round = routed[i].round;
      replies[i].responder_rank = rank;
      replies[i].accumulators[kMinCellWidth] = -std::numeric_limits<double>::max();
      plans[i].id = SourceTransactionId{routed[i].bh_id, ctx.interval_index, SourceChannel::kAgnThermal, rank};
      plans[i].topology_epoch = state.cellIndexGeneration();
      plans[i].owner_rank = routed[i].origin_rank;
      plans[i].intended_time_code = ctx.time_end_code;
      plans[i].owner_gated = true;  // the owner closure gate below runs before the vote
      if (commit_round) plans[i].cells.reserve(recipient_counts[i]);
    }
    if (!routed.empty()) {
      const BhProximityFilter filter(routed, ctx.box);
      std::vector<std::uint32_t> hits;
      for (std::size_t row = 0; row < state.cells.size(); ++row) {
        if (!ctx.leaves.owned(row)) continue;
        const Vec3 x{state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
                     state.cells.center_z_comoving[row]};
        filter.matches(x, hits);
        if (hits.empty()) continue;
        std::array<double, 3> hw_s{};
        if (!bhCellHalfWidthStored(state, static_cast<std::uint32_t>(row), hw_s)) continue;
        const Vec3 hw{ctx.frame.properLength(hw_s[0]), ctx.frame.properLength(hw_s[1]), ctx.frame.properLength(hw_s[2])};
        const double volume = 8.0 * hw[0] * hw[1] * hw[2];
        const double m = state.cells.mass_code[row];
        const Vec3 v{state.gas_cells.velocity_x_peculiar[row], state.gas_cells.velocity_y_peculiar[row],
                     state.gas_cells.velocity_z_peculiar[row]};
        const double u = state.gas_cells.internal_energy_code[row];
        const double t = state.gas_cells.temperature_code[row];
        const double cv = t > 0.0 ? u / t : 0.0;
        const double coarse_width = 2.0 * std::max({hw[0], hw[1], hw[2]});
        // Pass 02 (A05): at most one momentum-carrying source per cell and
        // interval. The winner (smallest priority, ties by id) is the same on
        // every rank because the cell's owner sees all routed sources.
        std::uint32_t momentum_hits = 0U;
        std::uint32_t winner = std::numeric_limits<std::uint32_t>::max();
        if (!commit_round) {
          for (const std::uint32_t qi : hits) {
            const BhSupportQuery& q = routed[qi];
            if (!(q.parameters[kMomentumFlag] > 0.5)) continue;
            const Vec3 dq = ctx.box.delta(q.position_stored, x);
            const Vec3 rq{ctx.frame.properLength(dq[0]), ctx.frame.properLength(dq[1]), ctx.frame.properLength(dq[2])};
            if (norm(rq) > q.kernel_radius_proper || !(bhCellKernelWeight(rq, hw, q.kernel_radius_proper) > 0.0)) continue;
            ++momentum_hits;
            if (winner == std::numeric_limits<std::uint32_t>::max() ||
                q.parameters[kPriority] < routed[winner].parameters[kPriority] ||
                (q.parameters[kPriority] == routed[winner].parameters[kPriority] && q.bh_id < routed[winner].bh_id)) {
              winner = qi;
            }
          }
        }
        for (const std::uint32_t qi : hits) {
          const BhSupportQuery& q = routed[qi];
          const Vec3 d = ctx.box.delta(q.position_stored, x);
          const Vec3 r{ctx.frame.properLength(d[0]), ctx.frame.properLength(d[1]), ctx.frame.properLength(d[2])};
          const double rn = norm(r);
          if (rn > q.kernel_radius_proper || !(m > 0.0)) continue;
          const double w = bhCellKernelWeight(r, hw, q.kernel_radius_proper);
          if (!(w > 0.0)) continue;
          const double omega = w * volume;
          const Vec3 rhat = rn > 0.0 ? Vec3{r[0] / rn, r[1] / rn, r[2] / rn} : Vec3{0.0, 0.0, 0.0};
          const double mu = norm(q.axis) > 0.0 && rn > 0.0 ? dot(rhat, q.axis) : 0.0;
          const bool lobe_plus = norm(q.axis) > 0.0 && mu >= q.parameters[kCosHalfAngle];
          const bool lobe_minus = norm(q.axis) > 0.0 && -mu >= q.parameters[kCosHalfAngle];
          auto& acc = replies[qi].accumulators;
          if (!commit_round) {
            acc[kSumOmega] += omega;
            acc[kSumWeightMass] += w * m;
            acc[kSumWeightMassCv] += w * m * cv;
            acc[kSumWeightMassT] += w * m * t;
            for (std::size_t a = 0; a < 3; ++a) {
              acc[kKickNet + a] += omega * rhat[a];
              acc[kWindDirection + a] += w * m * rhat[a];
            }
            acc[kKickB] += omega * dot(v, rhat);
            acc[kKickC] += omega * omega / (2.0 * m);
            if (lobe_plus) {
              acc[kLobePlusOmega] += omega;
              acc[kLobePlusB] += omega * dot(v, q.axis);
              acc[kLobePlusC] += omega * omega / (2.0 * m);
            }
            if (lobe_minus) {
              acc[kLobeMinusOmega] += omega;
              acc[kLobeMinusB] -= omega * dot(v, q.axis);
              acc[kLobeMinusC] += omega * omega / (2.0 * m);
            }
            acc[kCells] += 1.0;
            acc[kMaxOmegaOverMass] = std::max(acc[kMaxOmegaOverMass], omega / m);
            if (lobe_plus || lobe_minus) acc[kMaxLobeOmegaOverMass] = std::max(acc[kMaxLobeOmegaOverMass], omega / m);
            acc[kMinCellWidth] = std::max(acc[kMinCellWidth], -2.0 * std::min({hw[0], hw[1], hw[2]}));
            acc[kMaxCellWidth] = std::max(acc[kMaxCellWidth], coarse_width);
            if (q.parameters[kRequiredWidth] > 0.0 && coarse_width > q.parameters[kRequiredWidth]) {
              acc[kUnresolvedMass] += w * m;
            }
            if (lobe_plus) {
              acc[kLobePlusX] += omega * omega * dot(rhat, q.axis) / m;
              acc[kLobePlusWm] += w * m;
            }
            if (lobe_minus) {
              acc[kLobeMinusX] -= omega * omega * dot(rhat, q.axis) / m;
              acc[kLobeMinusWm] += w * m;
            }
            if (momentum_hits >= 2U && q.parameters[kMomentumFlag] > 0.5 && qi != winner) {
              acc[kOverlapDeferred] += 1.0;
            }
            continue;
          }
          // Commit round: build the combined per-cell increment of all channels.
          const auto& par = q.parameters;
          GasCellIncrement inc;
          inc.gas_cell_id = state.gas_cells.gas_cell_id[row];
          inc.local_row = static_cast<std::uint32_t>(row);
          const Vec3 p{m * v[0], m * v[1], m * v[2]};
          double de = 0.0;
          Vec3 dp{};
          double dm = 0.0;
          // Thermal.
          if (par[kThermalQ] > 0.0 && par[kThermalNorm] > 0.0) {
            const double share = par[kThermalReservoir] > 0.5 ? w * m * cv / par[kThermalNorm] : omega / par[kThermalNorm];
            de += share * par[kThermalQ];
            acc[kThermalShare] += share * par[kThermalQ];
          }
          // Kicks (radial pattern): momentum-only, energy = actual kinetic change.
          if (par[kKickA] > 0.0) {
            const Vec3 dpk{par[kKickA] * omega * rhat[0], par[kKickA] * omega * rhat[1], par[kKickA] * omega * rhat[2]};
            const double dk = cellKineticIncrement(m, p, 0.0, dpk);
            for (std::size_t a = 0; a < 3; ++a) dp[a] += dpk[a];
            de += dk;
            acc[kKickShare] += dk;
            acc[kMomentumTermScale] += momentumTermScale(m, p, dpk, q.velocity_peculiar);
          }
          // Mass-loaded jets (A11): equal masses per lobe at +-v_j along the
          // axis in the BH rest frame, boosted with the post-kick BH velocity.
          if (par[kJetMassLoaded] > 0.5 && par[kJetMass] > 0.0 && (lobe_plus || lobe_minus)) {
            const double lobe_wm = lobe_plus ? par[kLobePlusWmNorm] : par[kLobeMinusWmNorm];
            const double sign = lobe_plus ? 1.0 : -1.0;
            if (lobe_wm > 0.0) {
              const double dmj = 0.5 * par[kJetMass] * w * m / lobe_wm;
              const double vj = par[kJetVelocity];
              const Vec3 dp_rest{sign * dmj * vj * q.axis[0], sign * dmj * vj * q.axis[1], sign * dmj * vj * q.axis[2]};
              const Vec3& vb = q.velocity_peculiar;
              const double e = dmj * 0.5 * vj * vj + dot(vb, dp_rest) + 0.5 * dmj * dot(vb, vb);
              for (std::size_t a = 0; a < 3; ++a) dp[a] += dp_rest[a] + dmj * vb[a];
              dm += dmj;
              de += e;
              acc[kJetShare] += e;
              for (std::size_t el = 0; el < k_chemical_element_count; ++el) {
                inc.delta.element_mass_code[el] += dmj * par[kWindElementFraction + el];
              }
              inc.delta.metal_mass_code += dmj * par[kWindMetalFraction];
              inc.delta.jet_tracer_mass_code += dmj;
            }
          }
          // Jets: balanced lobes (momentum entrainment, A05 staged after kicks).
          if (par[kJetMassLoaded] < 0.5 && par[kJetA] > 0.0 && (lobe_plus || lobe_minus)) {
            const double norm_lobe = lobe_plus ? par[kLobePlusNorm] : par[kLobeMinusNorm];
            const double sign = lobe_plus ? 1.0 : -1.0;
            if (norm_lobe > 0.0) {
              const double s = par[kJetA] * omega / norm_lobe * sign;
              const Vec3 dpj{s * q.axis[0], s * q.axis[1], s * q.axis[2]};
              const Vec3 p_now{p[0] + dp[0], p[1] + dp[1], p[2] + dp[2]};
              const double dk = cellKineticIncrement(m, p_now, 0.0, dpj);
              for (std::size_t a = 0; a < 3; ++a) dp[a] += dpj[a];
              de += dk;
              acc[kJetShare] += dk;
              acc[kMomentumTermScale] += momentumTermScale(m, p_now, dpj, q.velocity_peculiar);
              inc.tag_jet_material = s != 0.0 && state.gas_composition.enabled() &&
                  state.gas_composition.descriptor().jet_tracer_lane != core::GasCompositionLayoutDescriptor::k_no_lane;
            }
          }
          // Mass-loaded wind (BH rest frame radial at v_w, Galilean boost).
          if (par[kWindMass] > 0.0 && par[kWindNorm] > 0.0) {
            const double dmw = par[kWindMass] * w * m / par[kWindNorm];
            const double vw = par[kWindVelocity];
            const Vec3 dp_rest{dmw * vw * rhat[0], dmw * vw * rhat[1], dmw * vw * rhat[2]};
            const Vec3& vb = q.velocity_peculiar;
            const double e_rest = dmw * (par[kWindSpecificThermal] + 0.5 * vw * vw);
            const double e = e_rest + dot(vb, dp_rest) + 0.5 * dmw * dot(vb, vb);
            for (std::size_t a = 0; a < 3; ++a) dp[a] += dp_rest[a] + dmw * vb[a];
            dm += dmw;
            de += e;
            acc[kWindShare] += e;
            for (std::size_t el = 0; el < k_chemical_element_count; ++el) {
              inc.delta.element_mass_code[el] += dmw * par[kWindElementFraction + el];
            }
            inc.delta.metal_mass_code += dmw * par[kWindMetalFraction];
          }
          if (de == 0.0 && dm == 0.0 && dp[0] == 0.0 && dp[1] == 0.0 && dp[2] == 0.0) continue;
          inc.delta.mass_code = dm;
          inc.delta.momentum_code = dp;
          inc.delta.total_energy_code = de;
          acc[kGasEnergy] += de;
          for (std::size_t a = 0; a < 3; ++a) acc[kGasMomentum + a] += dp[a];
          acc[kGasMass] += dm;
          ++replies[qi].rows;
          plans[qi].cells.push_back(inc);
        }
      }
    }
    if (commit_round) {
      for (std::size_t qi = 0; qi < routed.size(); ++qi) {
        if (plans[qi].cells.empty()) continue;
        ConservedIncrement gas{};
        for (const GasCellIncrement& c : plans[qi].cells) gas += c.delta;
        plans[qi].source_increment = gas.negated();  // the source (BH engine budgets) supplies the increment
        replies[qi].transferred = gas;
        batch->add(std::move(plans[qi]));
      }
    }
    return replies;
  };

  {
    // Pass 03 (E02): rank-local evaluation and reduction are agreed stages.
    const auto routed = exchange.routeQueries(queries);
    const auto local_replies =
        collectiveStage(exchange, "agn.stats.evaluate", [&] { return evaluate(routed, false, nullptr); });
    recipient_counts.reserve(local_replies.size());
    for (const BhSupportReply& r : local_replies) {
      recipient_counts.push_back(static_cast<std::size_t>(r.accumulators[kCells]));
    }
    const auto replies = exchange.returnReplies(local_replies);
    collectiveStage(exchange, "agn.stats.reduce", [&] {
      std::vector<std::uint8_t> seen(sources.size(), 0U);
      for (const BhSupportReply& r : replies) {
        if (r.query_index >= sources.size() || sources[r.query_index].id != r.bh_id) {
          throw std::runtime_error("AgnFeedbackInjector: statistics reply does not match its query");
        }
        mergeStats(sources[r.query_index].stats, r.accumulators, seen[r.query_index] == 0U);
        seen[r.query_index] = 1U;
      }
    });
  }

  // Owner: channel amplitudes, staged in the fixed order thermal -> kick ->
  // jet -> wind on the evolving source/gas state (A05/A06).
  const bool mass_loaded_jet = m_config.jet_model == core::AgnJetModelConfig::kMassLoadedDisk;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    Pending& s = sources[i];
    BlackHoleEngineRecord& r = s.record;
    const auto& st = s.stats;
    BhSupportQuery& q = queries[i];
    q.round = BhSupportRound::kAgnCommit;
    q.parameters.fill(0.0);
    q.parameters[kCosHalfAngle] = cos_half;
    r.flags &= ~kBhFlagPendingFeedbackHeld;
    // Refinement adequacy (A14): COARSEST recipient width vs injection
    // diameter / N_j, plus the kernel-weighted unresolved mass fraction.
    // RBA-F07: every active source keeps its request, resolved or not, so a
    // later derefine pass cannot merge the support above the target width. It
    // is written before the support check: a support smaller than its coarse
    // host cell has no recipient at all and still needs refinement.
    const bool has_support = st[kCells] > 0.0 && st[kSumOmega] > 0.0;
    double required = 0.0;
    double coarsest = 0.0;
    if (m_config.refinement_enabled) {
      required = 2.0 * q.kernel_radius_proper / m_config.refinement_injection_cells;
      coarsest = st[kMaxCellWidth];
      const double unresolved_fraction = st[kSumWeightMass] > 0.0 ? st[kUnresolvedMass] / st[kSumWeightMass] : 0.0;
      report.max_unresolved_mass_fraction = std::max(report.max_unresolved_mass_fraction, unresolved_fraction);
      AgnRefinementRequest request{s.id, s.position, q.support_radius_stored, required, coarsest, unresolved_fraction};
      request.interval_index = ctx.interval_index;
      request.required_cell_width_stored = ctx.frame.storedLength(required);
      request.coarsest_cell_width_stored = ctx.frame.storedLength(coarsest);
      report.refinement_requests.push_back(request);
    }
    if (!has_support) {
      r.flags |= kBhFlagPendingFeedbackHeld;
      ++report.held_no_support;
      continue;
    }
    const double m_bh = q.bh_mass_code;
    if (m_config.refinement_enabled && coarsest > required) {
      ++report.unresolved_injection;
      report.source_history[s.history_row].resolution_inadequate = 1U;
      if (m_config.unresolved_policy == core::AgnUnresolvedPolicyConfig::kHoldUntilResolved) {
        r.flags |= kBhFlagPendingFeedbackHeld;
        ++report.held_unresolved;
        continue;  // every mechanical budget retained until the support is resolved
      }
    }
    // Thermal (no momentum: never part of the overlap rule).
    if (r.pending_thermal_energy_code > 0.0) {
      if (m_config.thermal_mode == core::AgnThermalModeConfig::kContinuous) {
        q.parameters[kThermalQ] = r.pending_thermal_energy_code;
        q.parameters[kThermalNorm] = st[kSumOmega];
        s.thermal_q = r.pending_thermal_energy_code;
      } else {
        const double capacity = m_config.thermal_delta_t_k * st[kSumWeightMassCv];
        if (capacity > 0.0 && r.pending_thermal_energy_code >= capacity) {
          q.parameters[kThermalQ] = capacity;
          q.parameters[kThermalReservoir] = 1.0;
          q.parameters[kThermalNorm] = st[kSumWeightMassCv];
          s.thermal_q = capacity;
        } else {
          ++report.reservoir_waiting;
        }
      }
    }
    // A05: a source sharing support cells with a higher-priority momentum
    // source keeps every momentum budget this interval (no stacked impulses).
    if (st[kOverlapDeferred] > 0.0) {
      if (r.pending_kick_energy_code > 0.0 || r.pending_jet_energy_code > 0.0 || r.pending_wind_mass_code > 0.0) {
        r.flags |= kBhFlagPendingFeedbackHeld;
        ++report.held_overlap;
      }
      q.velocity_peculiar = s.velocity;
      continue;
    }
    // Kick (stage 1) with BH recoil in the same budget.
    const Vec3 net{st[kKickNet], st[kKickNet + 1], st[kKickNet + 2]};
    if (r.pending_kick_energy_code > 0.0) {
      const double b = st[kKickB] - dot(net, s.velocity);
      const double c = st[kKickC] + dot(net, net) / (2.0 * m_bh);
      double a = 0.0;
      if (solveEnergyConsistentAmplitude(c, b, r.pending_kick_energy_code, a) &&
          a * st[kMaxOmegaOverMass] <= v_max) {
        q.parameters[kKickA] = a;
        s.kick_q = r.pending_kick_energy_code;
        s.kick_amplitude = a;
      } else {
        r.flags |= kBhFlagPendingFeedbackHeld;
        ++report.held_velocity_domain;
      }
    }
    // BH velocity after the kick recoil (fixed dynamical mass): the frame of
    // every subsequent mass-loaded release (A06).
    const Vec3 v_after_kick{s.velocity[0] - s.kick_amplitude * net[0] / m_bh,
                            s.velocity[1] - s.kick_amplitude * net[1] / m_bh,
                            s.velocity[2] - s.kick_amplitude * net[2] / m_bh};
    q.velocity_peculiar = v_after_kick;
    // Jets (stage 2).
    if (r.pending_jet_energy_code > 0.0) {
      const double wp = st[kLobePlusOmega];
      const double wm = st[kLobeMinusOmega];
      if (norm(q.axis) == 0.0) {
        r.flags |= kBhFlagPendingFeedbackHeld;
        ++report.held_axis_undefined;
      } else if (!(wp > 0.0) || !(wm > 0.0) || (mass_loaded_jet && (!(st[kLobePlusWm] > 0.0) || !(st[kLobeMinusWm] > 0.0)))) {
        r.flags |= kBhFlagPendingFeedbackHeld;
        ++report.held_lobe_imbalance;
      } else if (!mass_loaded_jet) {
        // Momentum entrainment, energy-constrained: B_eff includes the kick
        // cross term A_k X evaluated on the staged (post-kick) gas state.
        const double cross = st[kLobePlusX] / wp + st[kLobeMinusX] / wm;
        const double b = st[kLobePlusB] / wp + st[kLobeMinusB] / wm + s.kick_amplitude * cross;
        const double c = st[kLobePlusC] / (wp * wp) + st[kLobeMinusC] / (wm * wm);
        double a = 0.0;
        if (solveEnergyConsistentAmplitude(c, b, r.pending_jet_energy_code, a) &&
            a * st[kMaxLobeOmegaOverMass] / std::min(wp, wm) <= v_max) {
          q.parameters[kJetA] = a;
          q.parameters[kLobePlusNorm] = wp;
          q.parameters[kLobeMinusNorm] = wm;
          s.jet_q = r.pending_jet_energy_code;
          report.max_lobe_imbalance = std::max(report.max_lobe_imbalance, std::abs(wp - wm) / (wp + wm));
          report.source_history[s.history_row].lobe_imbalance = std::abs(wp - wm) / (wp + wm);
          report.max_jet_effective_velocity_code =
              std::max(report.max_jet_effective_velocity_code, a * st[kMaxLobeOmegaOverMass] / std::min(wp, wm));
        } else {
          r.flags |= kBhFlagPendingFeedbackHeld;
          ++report.held_velocity_domain;
        }
      } else {
        // Mass-loaded (velocity-constrained): m_j = 2 E_j / v_j^2 from the
        // disk-wind reservoir; a mass-limited release keeps the energy that
        // could not be launched at v_j pending (speed never reinterpreted).
        const double vj = m_config.jet_velocity_km_s * km_s_code;
        const double m_request = 2.0 * r.pending_jet_energy_code / (vj * vj);
        const double m_j = std::min(m_request, r.pending_wind_mass_code);
        if (m_j > 0.0 && m_bh - m_j > 0.0) {
          q.parameters[kJetMassLoaded] = 1.0;
          q.parameters[kJetMass] = m_j;
          q.parameters[kJetVelocity] = vj;
          q.parameters[kLobePlusWmNorm] = st[kLobePlusWm];
          q.parameters[kLobeMinusWmNorm] = st[kLobeMinusWm];
          const double inv = 1.0 / r.pending_wind_mass_code;
          for (std::size_t el = 0; el < k_chemical_element_count; ++el) {
            q.parameters[kWindElementFraction + el] = r.pending_wind_element_mass_code[el] * inv;
          }
          q.parameters[kWindMetalFraction] = r.pending_wind_metal_mass_code * inv;
          s.jet_mass = m_j;
          s.jet_q = 0.5 * m_j * vj * vj;  // rest-frame net momentum 0: no recoil term
          if (m_j < m_request) r.flags |= kBhFlagPendingFeedbackHeld;
        } else {
          r.flags |= kBhFlagPendingFeedbackHeld;
        }
      }
    }
    // Mass-loaded wind (stage 3), boosted with v_after_kick. Budget:
    // E_rest + |P|^2 / (2 M') (A06; no v_b.P term).
    if (!mass_loaded_jet && r.pending_wind_mass_code > 0.0 && st[kSumWeightMass] > 0.0) {
      const double vw = m_config.wind_velocity_km_s * km_s_code;
      double m_launch = r.pending_wind_mass_code;
      const double e_avail = r.pending_wind_energy_code;
      const Vec3 dir{st[kWindDirection] / st[kSumWeightMass], st[kWindDirection + 1] / st[kSumWeightMass],
                     st[kWindDirection + 2] / st[kSumWeightMass]};
      double m_after = m_bh - m_launch;
      double recoil_ke = 0.0;
      for (int iteration = 0; iteration < 8; ++iteration) {
        const Vec3 recoil{m_launch * vw * dir[0], m_launch * vw * dir[1], m_launch * vw * dir[2]};
        m_after = m_bh - m_launch;
        recoil_ke = m_after > 0.0 ? dot(recoil, recoil) / (2.0 * m_after) : 0.0;
        if (!(vw > 0.0) || 0.5 * m_launch * vw * vw + recoil_ke <= e_avail) break;
        // The required energy is increasing in m: shrink to the launchable mass.
        const double per_mass = 0.5 * vw * vw + (m_after > 0.0 ? recoil_ke / m_launch : 0.0);
        m_launch = std::max(0.0, e_avail / per_mass) * (1.0 - 1.0e-12);
      }
      const double thermal_total = e_avail - 0.5 * m_launch * vw * vw - recoil_ke;
      if (m_launch > 0.0 && m_after > 0.0 && thermal_total >= 0.0) {
        q.parameters[kWindMass] = m_launch;
        q.parameters[kWindVelocity] = vw;
        q.parameters[kWindSpecificThermal] = thermal_total / m_launch;
        q.parameters[kWindNorm] = st[kSumWeightMass];
        const double inv = 1.0 / r.pending_wind_mass_code;
        for (std::size_t el = 0; el < k_chemical_element_count; ++el) {
          q.parameters[kWindElementFraction + el] = r.pending_wind_element_mass_code[el] * inv;
        }
        q.parameters[kWindMetalFraction] = r.pending_wind_metal_mass_code * inv;
        s.wind_q = e_avail;
        s.wind_mass = m_launch;
        if (m_launch < r.pending_wind_mass_code) r.flags |= kBhFlagPendingFeedbackHeld;
      } else {
        r.flags |= kBhFlagPendingFeedbackHeld;
      }
    }
  }

  // Round B: plan on the recipients, return the planned gas totals to the
  // owners, gate the owner closure, vote, then commit (prepare -> owner gate
  // -> unanimous vote -> commit). Nothing is mutated before the vote.
  // The recipient cells are the one list here that grows with the gas, not with
  // the black holes: admitted before the plans are built, and held while the
  // batch lives. A refusal rejects on every rank with nothing changed.
  core::MemoryReservation recipients_lease;
  collectiveStage(exchange, "agn.recipients.admission", [&] {
    if (ctx.memory_governor == nullptr) return;
    std::size_t recipients = 0U;
    for (const std::size_t count : recipient_counts) recipients += count;
    if (recipients == 0U) return;
    recipients_lease = ctx.memory_governor->reserve(core::MemoryClass::kPhaseResident,
        recipients * SourceTransactionBatch::bytesPerRecipient(), "bh.agn_injection.recipients");
    recipients_lease.commit();
  });
  SourceTransactionBatch batch(TransactionFloors{ctx.mass_floor_code, ctx.specific_internal_energy_floor_code});
  std::vector<BhSupportReply> commit_replies;
  bool local_ok = true;
  std::string failure;
  {
    const auto routed = exchange.routeQueries(queries);
    std::vector<BhSupportReply> local = collectiveStage(exchange, "agn.commit.plan", [&] {
      if (routed.size() != recipient_counts.size()) {
        throw std::runtime_error("AgnFeedbackInjector: commit queries do not match the statistics queries");
      }
      std::vector<BhSupportReply> out = evaluate(routed, true, &batch);
      if (batch.size() > 0U) {
        local_ok = batch.prepare(state) && batch.validate();
        if (!local_ok) failure = batch.report().failure;
      }
      return out;
    });
    commit_replies = exchange.returnReplies(local);
  }
  std::vector<ConservedIncrement> gas_by_source(sources.size());
  std::vector<std::array<double, 4>> shares(sources.size(), {0.0, 0.0, 0.0, 0.0});
  std::vector<double> term_scale_by_source(sources.size(), 0.0);
  for (const BhSupportReply& r : commit_replies) {
    if (r.query_index >= sources.size() || sources[r.query_index].id != r.bh_id) {
      local_ok = false;  // agreed below (E02): never a rank-local throw before the vote
      failure = "AgnFeedbackInjector: commit reply does not match its query";
      continue;
    }
    gas_by_source[r.query_index] += r.transferred;
    shares[r.query_index][0] += r.accumulators[kThermalShare];
    shares[r.query_index][1] += r.accumulators[kKickShare];
    shares[r.query_index][2] += r.accumulators[kJetShare];
    shares[r.query_index][3] += r.accumulators[kWindShare];
    term_scale_by_source[r.query_index] += r.accumulators[kMomentumTermScale];
  }
  // Owner closure gate (A05/A09) and staged owner POSTIMAGE (pass 03
  // E03/E09). The owner independently authorizes, from its own record and
  // the globally summed recipient increments of each event:
  //  * energy: planned gas energy + BH kinetic change == released budget;
  //  * mass: released wind/jet mass <= pending reservoir, BH mass > 0;
  //  * elements and metals: gas element increments == the proportional debit
  //    of the pending element reservoir (no free metals, no negative lanes);
  //  * momentum: BH momentum change == -(gas momentum increment) exactly
  //    (v_new is solved from it), so total momentum closes;
  //  * exactly-once: mechanical cursor older than this interval and owner
  //    version unchanged since the quote (stale/replayed event refused).
  // The complete owner postimage (records, particle mass/velocity, serialized
  // sidecar with reserved bucket) is built here, BEFORE the vote; after the
  // vote only noexcept assignments and the no-allocation batch commit run.
  std::vector<Vec3> v_new_by_source(sources.size());
  std::vector<double> m_new_by_source(sources.size(), 0.0);
  std::vector<double> energy_residual_by_source(sources.size(), 0.0);
  std::vector<double> momentum_residual_by_source(sources.size(), 0.0);
  std::vector<BlackHoleEngineRecord> staged(sources.size());
  core::ModuleSidecarRegistry::PreparedGroup prepared_sidecars;  // engine records + refinement queue
  try {
    for (std::size_t i = 0; i < sources.size() && local_ok; ++i) {
      const Pending& s = sources[i];
      const BlackHoleEngineRecord& r = s.record;
      const ConservedIncrement& gas = gas_by_source[i];
      const double m_old = state.particles.mass_code[s.particle_row];
      const double m_new = m_old - gas.mass_code;
      if (!(m_new > 0.0)) {
        local_ok = false;
        failure = "AGN release would make a BH dynamical mass non-positive";
        break;
      }
      const Vec3 v_new{(m_old * s.velocity[0] - gas.momentum_code[0]) / m_new,
                       (m_old * s.velocity[1] - gas.momentum_code[1]) / m_new,
                       (m_old * s.velocity[2] - gas.momentum_code[2]) / m_new};
      v_new_by_source[i] = v_new;
      m_new_by_source[i] = m_new;
      {
        double difference = 0.0;
        double scale = 0.0;
        for (std::size_t a = 0; a < 3U; ++a) {
          const double change = m_new * v_new[a] - m_old * s.velocity[a];
          difference = std::max(difference, std::abs(change + gas.momentum_code[a]));
          scale = std::max({scale, std::abs(change), std::abs(gas.momentum_code[a])});
        }
        momentum_residual_by_source[i] = scale > 0.0 ? difference / scale : 0.0;
      }
      // m' v'^2 / 2 - m v^2 / 2 from the velocity change, for the same reason as
      // cellKineticIncrement: a moving black hole's kinetic energy can dwarf
      // the release. v' - v = (gas.mass v - gas.momentum) / m'.
      Vec3 dv{};
      Vec3 two_v_dv{};
      for (std::size_t a = 0; a < 3U; ++a) {
        dv[a] = (gas.mass_code * s.velocity[a] - gas.momentum_code[a]) / m_new;
        two_v_dv[a] = 2.0 * s.velocity[a] + dv[a];
      }
      const double dk_bh = 0.5 * m_new * dot(dv, two_v_dv) - 0.5 * gas.mass_code * dot(s.velocity, s.velocity);
      const double released = s.thermal_q + s.kick_q + s.jet_q + s.wind_q;
      const double mass_released = s.wind_mass + s.jet_mass;
      const bool overdraw = s.thermal_q > r.pending_thermal_energy_code * (1.0 + 1.0e-12) ||
          s.kick_q > r.pending_kick_energy_code * (1.0 + 1.0e-12) ||
          s.jet_q > r.pending_jet_energy_code * (1.0 + 1.0e-12) ||
          s.wind_q > r.pending_wind_energy_code * (1.0 + 1.0e-12) ||
          mass_released > r.pending_wind_mass_code * (1.0 + 1.0e-12);
      if (overdraw) {
        local_ok = false;
        failure = "AGN release overdraws a pending budget of BH " + std::to_string(s.id);
        break;
      }
      if (released > 0.0) {
        const double residual = std::abs(gas.total_energy_code + dk_bh - released) / released;
        report.max_energy_closure_residual = std::max(report.max_energy_closure_residual, residual);
        energy_residual_by_source[i] = residual;
        // Round-off room, kicks and momentum jets (owner, 1 January 2027). A
        // kick's momentum need not shrink with its energy, and in fast gas the
        // jet lobes' v . dp terms dwarf the release: kinetic terms far larger
        // than it cancel down to it, and their round-off alone can exceed 1e-10
        // of the release. The room is the first-order bound of a sum of n terms
        // of total size S: n eps S, with n the support cells plus 16 for the
        // operations inside each term.
        double roundoff_room = 0.0;
        if (s.kick_q > 0.0 || (s.jet_q > 0.0 && s.jet_mass == 0.0)) {
          const double bh_scale = 0.5 * m_new * kineticTermScale(s.velocity, dv);
          roundoff_room = (s.stats[kCells] + 16.0) * std::numeric_limits<double>::epsilon() *
              (term_scale_by_source[i] + bh_scale);
        }
        if (!(std::abs(gas.total_energy_code + dk_bh - released) <= 1.0e-10 * released + roundoff_room)) {
          local_ok = false;
          failure = "AGN energy closure fails before commit for BH " + std::to_string(s.id) + " (residual " +
                    std::to_string(residual) + ")";
          break;
        }
        std::uint64_t last = 0U;
        if (bhEventCursorInterval(r.mechanical_event_cursor, last) && last >= ctx.interval_index) {
          local_ok = false;
          failure = "AGN mechanical event of BH " + std::to_string(s.id) + " replays an already committed interval";
          break;
        }
      }
      // Independent mass closure: the gas mass gained equals the reservoir debit.
      const double mass_scale = std::max({std::abs(mass_released), std::abs(gas.mass_code), 1.0e-300});
      if (std::abs(gas.mass_code - mass_released) > 1.0e-10 * mass_scale) {
        local_ok = false;
        failure = "AGN mass closure fails for BH " + std::to_string(s.id);
        break;
      }
      // Independent element/metal closure (E09): proportional debit only.
      const double frac = r.pending_wind_mass_code > 0.0 ? std::min(mass_released / r.pending_wind_mass_code, 1.0)
                                                         : 0.0;
      for (std::size_t el = 0; el < k_chemical_element_count && local_ok; ++el) {
        const double debit = frac * r.pending_wind_element_mass_code[el];
        const double scale = std::max({std::abs(debit), std::abs(gas.element_mass_code[el]), 1.0e-300});
        if (gas.element_mass_code[el] < -1.0e-14 * scale || std::abs(gas.element_mass_code[el] - debit) > 1.0e-10 * scale) {
          local_ok = false;
          failure = "AGN element closure fails for BH " + std::to_string(s.id) + " (element lane " +
                    std::to_string(el) + ")";
        }
      }
      if (!local_ok) break;
      {
        const double debit = frac * r.pending_wind_metal_mass_code;
        const double scale = std::max({std::abs(debit), std::abs(gas.metal_mass_code), 1.0e-300});
        if (std::abs(gas.metal_mass_code - debit) > 1.0e-10 * scale) {
          local_ok = false;
          failure = "AGN metal closure fails for BH " + std::to_string(s.id);
          break;
        }
      }
      // Staged owner postimage.
      BlackHoleEngineRecord post = r;
      if (s.thermal_q > 0.0) post.pending_thermal_energy_code = std::max(post.pending_thermal_energy_code - s.thermal_q, 0.0);
      if (s.kick_q > 0.0) post.pending_kick_energy_code = 0.0;
      if (s.jet_q > 0.0) post.pending_jet_energy_code = std::max(post.pending_jet_energy_code - s.jet_q, 0.0);
      if (mass_released > 0.0) {
        for (std::size_t el = 0; el < k_chemical_element_count; ++el) post.pending_wind_element_mass_code[el] *= (1.0 - frac);
        post.pending_wind_metal_mass_code *= (1.0 - frac);
        post.pending_wind_mass_code = std::max(post.pending_wind_mass_code - mass_released, 0.0);
        if (s.wind_mass > 0.0) post.pending_wind_energy_code = std::max(post.pending_wind_energy_code - s.wind_q, 0.0);
      }
      post.cumulative_deposited_energy_code += gas.total_energy_code + dk_bh;
      if (released > 0.0) {
        post.mechanical_event_cursor = bhEventCursorFor(ctx.interval_index);
        ++post.event_sequence;
      }
      if (std::abs(post.dynamicalMassCode() - m_new) > 1.0e-10 * std::max(m_new, 1.0e-300)) {
        local_ok = false;
        failure = "AGN staged owner postimage: dynamical mass and particle mass disagree for BH " + std::to_string(s.id);
        break;
      }
      staged[i] = post;
      store.put(s.id, post);
    }
    if (local_ok) {
      std::vector<core::ModuleSidecarBlock> blocks;
      blocks.push_back(store.buildBlock(state));
      // Pass 03 (E06/E07): the refinement queue is part of the AGN postimage
      // (replaced by every evaluation, restored by rollback, persisted).
      if (m_config.refinement_enabled) {
        std::sort(report.refinement_requests.begin(), report.refinement_requests.end(),
                  [](const AgnRefinementRequest& a, const AgnRefinementRequest& b) { return a.bh_id < b.bh_id; });
        blocks.push_back(buildAgnRefinementQueueBlock(report.refinement_requests));
      }
      prepared_sidecars = state.sidecars.prepareGroup(std::move(blocks));
      report.thermodynamic_touches.reserve(batch.size() > 0U ? batch.preparedRowCount() : 0U);
    }
  } catch (const std::exception& e) {
    local_ok = false;
    failure = std::string("AGN owner postimage preparation failed: ") + e.what();
  }
  if (!exchange.allAgree(local_ok)) {
    throw std::runtime_error("AGN injection transaction rejected collectively (no state mutated)" +
                             (failure.empty() ? std::string() : ": " + failure));
  }
  // ---------------- publication: no allocation, no validation, no collective
  if (batch.size() > 0U) {
    if (!batch.authorize(true)) std::terminate();  // phase contract only (prepared+validated above)
    report.touched_gas_rows = batch.commit(state);
    const auto touched = batch.touchedRows();
    report.thermodynamic_touches.assign(touched.begin(), touched.end());  // capacity reserved before the vote
    report.gas_mutated = !report.touched_gas_rows.empty();
  }
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const Pending& s = sources[i];
    const std::size_t p = s.particle_row;
    const Vec3& v_new = v_new_by_source[i];
    state.particles.velocity_x_peculiar[p] = v_new[0];
    state.particles.velocity_y_peculiar[p] = v_new[1];
    state.particles.velocity_z_peculiar[p] = v_new[2];
    state.particles.mass_code[p] = staged[i].dynamicalMassCode();
    report.thermal_injected_code += shares[i][0];
    report.kinetic_budget_injected_code += s.kick_q;
    report.jet_budget_injected_code += s.jet_q;
    report.wind_budget_injected_code += s.wind_q;
    report.wind_mass_injected_code += s.wind_mass;
    report.jet_mass_injected_code += s.jet_mass;
    AgnSourceHistory& history = report.source_history[s.history_row];
    history.thermal_code = shares[i][0];
    history.kinetic_budget_code = s.kick_q;
    history.jet_budget_code = s.jet_q;
    history.wind_budget_code = s.wind_q;
    history.wind_mass_code = s.wind_mass;
    history.jet_mass_code = s.jet_mass;
    history.pending_thermal_code = staged[i].pending_thermal_energy_code;
    history.pending_kick_code = staged[i].pending_kick_energy_code;
    history.pending_jet_code = staged[i].pending_jet_energy_code;
    history.pending_wind_code = staged[i].pending_wind_energy_code;
    history.pending_wind_mass_code = staged[i].pending_wind_mass_code;
    history.recoil_velocity_x = v_new[0] - s.velocity[0];
    history.recoil_velocity_y = v_new[1] - s.velocity[1];
    history.recoil_velocity_z = v_new[2] - s.velocity[2];
    history.support_cells = s.stats[kCells];
    history.coarsest_cell_width_proper = s.stats[kMaxCellWidth];
    history.support_temperature =
        s.stats[kSumWeightMass] > 0.0 ? s.stats[kSumWeightMassT] / s.stats[kSumWeightMass] : 0.0;
    history.energy_residual = energy_residual_by_source[i];
    history.momentum_residual = momentum_residual_by_source[i];
    history.held = (staged[i].flags & kBhFlagPendingFeedbackHeld) != 0U ? 1U : 0U;
    // No recipient cell at all is inadequate too.
    if (m_config.refinement_enabled && !(s.stats[kCells] > 0.0)) history.resolution_inadequate = 1U;
  }
  if (prepared_sidecars.valid()) state.sidecars.publish(prepared_sidecars);
  if (tracer && !centres.empty()) {
    if (tracer_lane != core::GasCompositionLayoutDescriptor::k_no_lane) {
      for (std::size_t row = 0; row < state.cells.size(); ++row) {
        if (!ctx.leaves.owned(row)) continue;
        const double jet = state.gas_composition.value(tracer_lane, row);
        if (!(jet > 0.0)) continue;
        const Vec3 x{state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
                     state.cells.center_z_comoving[row]};
        std::size_t nearest = 0U;
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < centres.size(); ++i) {
          const Vec3 d = ctx.box.delta(centres[i].position, x);
          const double d2 = dot(d, d);
          if (d2 < best) {
            best = d2;
            nearest = i;
          }
        }
        TracerShare& share = shares_local[nearest];
        share.mass += jet;
        if (!(jet >= k_agn_jet_tracer_cutoff * state.cells.mass_code[row])) continue;
        std::array<double, 3> hw_s{};
        if (!bhCellHalfWidthStored(state, static_cast<std::uint32_t>(row), hw_s)) continue;
        share.volume += 8.0 * ctx.frame.properLength(hw_s[0]) * ctx.frame.properLength(hw_s[1]) *
            ctx.frame.properLength(hw_s[2]);
        share.radius = std::max(share.radius, ctx.frame.properLength(std::sqrt(best)));
      }
    }
    const std::vector<std::uint8_t> all = exchange.allgatherBytes(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(shares_local.data()), shares_local.size() * sizeof(TracerShare)));
    for (std::size_t b = 0; b < state.black_holes.size(); ++b) {
      const std::uint64_t id = state.particle_sidecar.particle_id[state.black_holes.particle_index[b]];
      const auto centre = std::lower_bound(centres.begin(), centres.end(), id,
          [](const TracerCentre& a, std::uint64_t value) { return a.id < value; });
      const std::size_t index = static_cast<std::size_t>(centre - centres.begin());
      TracerShare total;
      for (std::size_t at = index; at < all.size() / sizeof(TracerShare); at += centres.size()) {
        TracerShare part;
        std::memcpy(&part, all.data() + at * sizeof(TracerShare), sizeof(TracerShare));
        total.mass += part.mass;
        total.volume += part.volume;
        total.radius = std::max(total.radius, part.radius);
      }
      auto history = std::find_if(report.source_history.begin(), report.source_history.end(),
                                  [id](const AgnSourceHistory& h) { return h.bh_id == id; });
      if (history == report.source_history.end()) {
        // A hole with nothing to release still reports where its jet gas is.
        if (!(total.mass > 0.0)) continue;
        AgnSourceHistory row;
        row.bh_id = id;
        if (store.has(id)) {
          const BlackHoleEngineRecord record = store.get(id);
          row.eddington_rate_ratio = record.last_eddington_rate_ratio;
          row.accretion_flags = record.flags;
          row.kernel_radius_proper = record.last_kernel_radius_proper_code;
        }
        report.source_history.push_back(row);
        history = std::prev(report.source_history.end());
      }
      history->jet_tracer_mass_code = total.mass;
      history->jet_tracer_volume_code = total.volume;
      history->jet_tracer_radius_code = total.radius;
    }
  }
  std::sort(report.source_history.begin(), report.source_history.end(),
            [](const AgnSourceHistory& a, const AgnSourceHistory& b) { return a.bh_id < b.bh_id; });
  if (!sources.empty()) state.notifyParticleMassMutation();
  return report;
}

}  // namespace cosmosim::physics

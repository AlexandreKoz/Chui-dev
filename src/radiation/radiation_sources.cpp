#include "cosmosim/radiation/radiation_sources.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "cosmosim/physics/black_hole/bh_engine_state.hpp"
#include "cosmosim/physics/black_hole/bh_supply.hpp"
#include "cosmosim/physics/source_transaction.hpp"

namespace cosmosim::radiation {
namespace {

// Accumulator / parameter slots of the routing rounds.
constexpr std::size_t k_acc_weight = 0U;
constexpr std::size_t k_acc_cells = 1U;
constexpr std::size_t k_par_weight_sum = 0U;
constexpr std::size_t k_par_luminosity = 1U;
constexpr std::size_t k_acc_found = 0U;
constexpr std::size_t k_par_chosen_rank = 0U;
constexpr std::size_t k_par_group_energy = 1U;  // 1 .. 1 + G

// Visit the positive-weight kernel cells of one BH query among this rank's
// radiation records. `visit(record, cell, omega, volume_comoving)`.
template <typename Visit>
void forEachKernelCell(const core::RadiationMomentSoa& rad, const physics::BhSupportQuery& q,
                       const physics::ProperFrameContext& frame, const physics::PeriodicBox& box, Visit&& visit) {
  const double h = q.kernel_radius_proper;
  if (!(h > 0.0)) return;
  const std::array<double, 3>& x = q.position_stored;
  for (std::uint32_t r = 0; r < rad.patches.size(); ++r) {
    const core::RadiationPatchRecord& rr = rad.patches[r];
    const std::array<double, 3> w{rr.cell_width_x_comoving, rr.cell_width_y_comoving, rr.cell_width_z_comoving};
    // Coarse record rejection: skip records whose box is farther than h.
    const std::array<double, 3> centre{rr.origin_x_comoving + 0.5 * w[0] * rr.nx,
                                       rr.origin_y_comoving + 0.5 * w[1] * rr.ny,
                                       rr.origin_z_comoving + 0.5 * w[2] * rr.nz};
    const auto dc = box.delta(x, centre);
    const double half_diag =
        0.5 * std::sqrt(std::pow(w[0] * rr.nx, 2) + std::pow(w[1] * rr.ny, 2) + std::pow(w[2] * rr.nz, 2));
    if (frame.properLength(std::sqrt(dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]) - half_diag) > h) continue;
    const std::array<double, 3> hw{frame.properLength(0.5 * w[0]), frame.properLength(0.5 * w[1]),
                                   frame.properLength(0.5 * w[2])};
    const double vol_c = w[0] * w[1] * w[2];
    for (std::uint32_t k = 0; k < rr.nz; ++k) {
      for (std::uint32_t j = 0; j < rr.ny; ++j) {
        for (std::uint32_t i = 0; i < rr.nx; ++i) {
          const std::array<double, 3> cc{rr.origin_x_comoving + (i + 0.5) * w[0],
                                         rr.origin_y_comoving + (j + 0.5) * w[1],
                                         rr.origin_z_comoving + (k + 0.5) * w[2]};
          const auto d = box.delta(x, cc);
          const std::array<double, 3> off{frame.properLength(d[0]), frame.properLength(d[1]),
                                          frame.properLength(d[2])};
          const double wk = physics::bhCellKernelWeight(off, hw, h);
          if (!(wk > 0.0)) continue;
          visit(r, i + rr.nx * (j + rr.ny * k), wk * frame.properVolume(vol_c), vol_c);
        }
      }
    }
  }
}

[[nodiscard]] std::uint32_t positiveGroups(const std::vector<double>& frac) {
  std::uint32_t n = 0U;
  for (const double f : frac) {
    if (!(f >= 0.0) || !std::isfinite(f)) throw std::invalid_argument("AGN radiation group fraction is invalid");
    if (f > 0.0) ++n;
  }
  return n;
}

}  // namespace

bool locateRadiationCell(const core::RadiationMomentSoa& rad, const std::array<double, 3>& x, std::uint32_t& record,
                         std::uint32_t& cell) {
  // Half-open [lo, hi) cells: a position on a shared face belongs to exactly
  // one record of a non-overlapping leaf tiling.
  for (std::uint32_t r = 0; r < rad.patches.size(); ++r) {
    const core::RadiationPatchRecord& rr = rad.patches[r];
    const std::array<double, 3> lo{rr.origin_x_comoving, rr.origin_y_comoving, rr.origin_z_comoving};
    const std::array<double, 3> w{rr.cell_width_x_comoving, rr.cell_width_y_comoving, rr.cell_width_z_comoving};
    const std::array<std::uint32_t, 3> n{rr.nx, rr.ny, rr.nz};
    std::array<std::uint32_t, 3> ijk{};
    bool inside = true;
    for (std::size_t a = 0; a < 3U && inside; ++a) {
      const double t = (x[a] - lo[a]) / w[a];
      inside = t >= 0.0 && t < static_cast<double>(n[a]);
      if (inside) ijk[a] = std::min(static_cast<std::uint32_t>(t), n[a] - 1U);
    }
    if (!inside) continue;
    record = r;
    cell = ijk[0] + rr.nx * (ijk[1] + rr.ny * ijk[2]);
    return true;
  }
  return false;
}

AgnRadiationSourcePlan planAgnRadiationSources(const core::SimulationState& state, const std::vector<double>& frac,
                                               const physics::ProperFrameContext& frame,
                                               const physics::PeriodicBox& box, std::uint64_t interval_index,
                                               physics::BhSupportExchange& exchange) {
  AgnRadiationSourcePlan plan;
  plan.interval_index = interval_index;
  const core::RadiationMomentSoa& rad = state.radiation;
  if (frac.size() != rad.group_count) throw std::invalid_argument("planAgnRadiationSources: group fraction mismatch");
  plan.positive_groups = positiveGroups(frac);
  const physics::BlackHoleEngineStore store(state);
  std::vector<physics::BhSupportQuery> queries;
  for (std::size_t b = 0; b < state.black_holes.size(); ++b) {
    const std::uint32_t p = state.black_holes.particle_index[b];
    const std::uint64_t id = state.particle_sidecar.particle_id[p];
    if (!store.has(id)) continue;
    const physics::BlackHoleEngineRecord rec = store.get(id);
    if (!(rec.pending_radiation_energy_code > 0.0)) continue;
    std::uint64_t last = 0U;
    if (physics::bhEventCursorInterval(rec.radiation_emission_cursor, last) && last >= interval_index) {
      continue;  // already receipted for this interval: replay refused (no duplicate injection)
    }
    AgnEmissionQuote quote;
    quote.bh_id = id;
    quote.interval_index = interval_index;
    quote.owner_version = rec.event_sequence;
    quote.pending_energy_before = rec.pending_radiation_energy_code;
    quote.quoted_energy_code = rec.pending_radiation_energy_code;
    quote.position_stored = {state.particles.position_x_comoving[p], state.particles.position_y_comoving[p],
                             state.particles.position_z_comoving[p]};
    quote.kernel_radius_proper = rec.last_kernel_radius_proper_code;
    physics::BhSupportQuery q;
    q.bh_id = id;
    q.query_index = plan.quotes.size();
    q.origin_rank = exchange.worldRank();
    q.round = physics::BhSupportRound::kRtAgnStatistics;
    q.position_stored = quote.position_stored;
    q.kernel_radius_proper = quote.kernel_radius_proper;
    q.support_radius_stored = frame.storedLength(quote.kernel_radius_proper);
    queries.push_back(q);
    plan.quotes.push_back(quote);
  }
  const std::vector<physics::BhSupportQuery> routed = exchange.routeQueries(queries);
  std::vector<physics::BhSupportReply> replies(routed.size());
  for (std::size_t i = 0; i < routed.size(); ++i) {
    replies[i].bh_id = routed[i].bh_id;
    replies[i].query_index = routed[i].query_index;
    replies[i].round = routed[i].round;
    replies[i].responder_rank = exchange.worldRank();
    double sum = 0.0;
    std::uint64_t cells = 0U;
    forEachKernelCell(rad, routed[i], frame, box, [&](std::uint32_t, std::uint32_t, double omega, double) {
      sum += omega;
      ++cells;
    });
    replies[i].accumulators[k_acc_weight] = sum;
    replies[i].accumulators[k_acc_cells] = static_cast<double>(cells);
    replies[i].rows = cells;
    plan.local_deposit_count += cells * plan.positive_groups;  // exact recipient-side count (D01)
  }
  const std::vector<physics::BhSupportReply> back = exchange.returnReplies(replies);
  for (const physics::BhSupportReply& r : back) {
    if (r.query_index >= plan.quotes.size() || plan.quotes[r.query_index].bh_id != r.bh_id) {
      throw std::runtime_error("planAgnRadiationSources: statistics reply does not match its quote");
    }
    plan.quotes[r.query_index].global_weight_sum += r.accumulators[k_acc_weight];
    plan.quotes[r.query_index].global_recipient_cells += r.rows;
  }
  for (AgnEmissionQuote& q : plan.quotes) q.held_no_support = !(q.global_weight_sum > 0.0);
  return plan;
}

AgnRadiationSourceReport fillAgnRadiationSources(const core::SimulationState& state, const AgnRadiationSourcePlan& plan,
                                                 const std::vector<double>& frac,
                                                 const physics::ProperFrameContext& frame,
                                                 const physics::PeriodicBox& box, double dt,
                                                 physics::BhSupportExchange& exchange,
                                                 std::vector<RadiationSourceDeposit>& deposits) {
  AgnRadiationSourceReport report;
  if (!(dt > 0.0)) throw std::invalid_argument("fillAgnRadiationSources: dt must be > 0");
  const core::RadiationMomentSoa& rad = state.radiation;
  if (deposits.capacity() - deposits.size() < plan.local_deposit_count) {
    throw std::length_error("fillAgnRadiationSources: deposit capacity was not reserved for the planned count");
  }
  const double a = frame.scale_factor;
  const double a4 = a * a * a * a;
  std::vector<physics::BhSupportQuery> queries;
  queries.reserve(plan.quotes.size());
  for (std::size_t i = 0; i < plan.quotes.size(); ++i) {
    const AgnEmissionQuote& quote = plan.quotes[i];
    if (quote.held_no_support) {
      ++report.held_no_support;
      continue;  // budget retained; no deposit, no receipt debit
    }
    physics::BhSupportQuery q;
    q.bh_id = quote.bh_id;
    q.query_index = i;
    q.origin_rank = exchange.worldRank();
    q.round = physics::BhSupportRound::kRtAgnDeposit;
    q.position_stored = quote.position_stored;
    q.kernel_radius_proper = quote.kernel_radius_proper;
    q.support_radius_stored = frame.storedLength(quote.kernel_radius_proper);
    q.parameters[k_par_weight_sum] = quote.global_weight_sum;
    q.parameters[k_par_luminosity] = quote.quoted_energy_code / dt;
    queries.push_back(q);
    ++report.sources;
    report.emitted_energy_code += quote.quoted_energy_code;
  }
  const std::vector<physics::BhSupportQuery> routed = exchange.routeQueries(queries);
  std::vector<physics::BhSupportReply> replies(routed.size());
  const std::size_t capacity_limit = deposits.size() + plan.local_deposit_count;
  for (std::size_t i = 0; i < routed.size(); ++i) {
    const physics::BhSupportQuery& q = routed[i];
    replies[i].bh_id = q.bh_id;
    replies[i].query_index = q.query_index;
    replies[i].round = q.round;
    replies[i].responder_rank = exchange.worldRank();
    const double sum = q.parameters[k_par_weight_sum];
    const double luminosity = q.parameters[k_par_luminosity];
    if (!(sum > 0.0) || !(luminosity >= 0.0) || !std::isfinite(luminosity)) {
      throw std::runtime_error("fillAgnRadiationSources: invalid routed normalization");
    }
    double weight_local = 0.0;
    forEachKernelCell(rad, q, frame, box, [&](std::uint32_t r, std::uint32_t c, double omega, double vol_c) {
      const double v_phys = frame.properVolume(vol_c);
      weight_local += omega / sum;
      for (std::uint32_t g = 0; g < rad.group_count; ++g) {
        const double rate_phys = luminosity * frac[g] * (omega / sum) / v_phys;
        if (!(rate_phys > 0.0)) continue;
        if (deposits.size() >= capacity_limit) {
          throw std::length_error("fillAgnRadiationSources: deposit count exceeds the planned (reserved) count");
        }
        deposits.push_back(RadiationSourceDeposit{r, c, g, rate_phys * a4});
      }
    });
    replies[i].accumulators[k_acc_weight] = weight_local;
  }
  // Returned weights let the owner verify that the routed supports form a
  // partition of unity (sum over ranks of w_i == 1) before the RT commit.
  const std::vector<physics::BhSupportReply> back = exchange.returnReplies(replies);
  std::vector<double> total(plan.quotes.size(), 0.0);
  for (const physics::BhSupportReply& r : back) {
    if (r.query_index >= plan.quotes.size() || plan.quotes[r.query_index].bh_id != r.bh_id) {
      throw std::runtime_error("fillAgnRadiationSources: deposit reply does not match its quote");
    }
    total[r.query_index] += r.accumulators[k_acc_weight];
  }
  for (std::size_t i = 0; i < plan.quotes.size(); ++i) {
    if (plan.quotes[i].held_no_support) continue;
    if (!(std::abs(total[i] - 1.0) <= 1.0e-12)) {
      throw std::runtime_error("fillAgnRadiationSources: routed kernel weights of BH " +
                               std::to_string(plan.quotes[i].bh_id) + " sum to " + std::to_string(total[i]) +
                               " instead of 1 (support changed between rounds?)");
    }
  }
  return report;
}

AgnRadiationReceiptReport commitAgnRadiationReceipts(core::SimulationState& state, const AgnRadiationSourcePlan& plan) {
  AgnRadiationReceiptReport report;
  if (plan.quotes.empty()) return report;
  physics::BlackHoleEngineStore store(state);
  // Validate every receipt first (pure), then apply: either all quotes of
  // this rank are receipted or none (the RT commit already succeeded; a
  // failure here is an internal inconsistency that the caller treats as
  // fatal -> recover from the last checkpoint, never continue partially).
  std::vector<physics::BlackHoleEngineRecord> updated;
  updated.reserve(plan.quotes.size());
  for (const AgnEmissionQuote& quote : plan.quotes) {
    if (!store.has(quote.bh_id)) {
      throw std::runtime_error("commitAgnRadiationReceipts: quoted BH " + std::to_string(quote.bh_id) +
                               " has no engine record (donor missing)");
    }
    physics::BlackHoleEngineRecord rec = store.get(quote.bh_id);
    if (rec.event_sequence != quote.owner_version) {
      throw std::runtime_error("commitAgnRadiationReceipts: BH record changed between quote and receipt (stale)");
    }
    if (quote.held_no_support) {
      rec.flags |= physics::kBhFlagPendingFeedbackHeld;
      ++report.held;
      updated.push_back(rec);
      continue;
    }
    physics::DonorImage donor;
    donor.declared = true;
    donor.owner_version = quote.owner_version;
    donor.before.total_energy_code = rec.pending_radiation_energy_code;
    donor.after.total_energy_code = rec.pending_radiation_energy_code - quote.quoted_energy_code;
    physics::ConservedIncrement received{};
    received.total_energy_code = -quote.quoted_energy_code;
    double residual = 0.0;
    std::string failure;
    if (!physics::donorImageCloses(donor, received, 1.0e-12, &residual, &failure)) {
      throw std::runtime_error("commitAgnRadiationReceipts: " + failure);
    }
    report.max_donor_residual = std::max(report.max_donor_residual, residual);
    rec.pending_radiation_energy_code = donor.after.total_energy_code;
    if (std::abs(rec.pending_radiation_energy_code) <= 1.0e-12 * quote.pending_energy_before) {
      rec.pending_radiation_energy_code = 0.0;  // exact zero for an exhausted budget (fully emitted quote)
    }
    rec.cumulative_rt_delivered_energy_code += quote.quoted_energy_code;
    rec.radiation_emission_cursor = physics::bhEventCursorFor(quote.interval_index);
    rec.flags &= ~physics::kBhFlagPendingFeedbackHeld;
    ++rec.event_sequence;
    updated.push_back(rec);
    ++report.receipts;
    report.debited_energy_code += quote.quoted_energy_code;
  }
  for (std::size_t i = 0; i < plan.quotes.size(); ++i) store.put(plan.quotes[i].bh_id, updated[i]);
  store.store(state);
  return report;
}

StellarRoutingPlan planStellarRadiationSources(const core::SimulationState& state,
                                               std::vector<StellarEmissionRequest> requests,
                                               const physics::PeriodicBox& box,
                                               physics::BhSupportExchange& exchange) {
  StellarRoutingPlan plan;
  plan.requests = std::move(requests);
  plan.chosen_rank.assign(plan.requests.size(), std::numeric_limits<std::uint32_t>::max());
  const core::RadiationMomentSoa& rad = state.radiation;
  std::vector<physics::BhSupportQuery> queries;
  queries.reserve(plan.requests.size());
  for (std::size_t i = 0; i < plan.requests.size(); ++i) {
    const StellarEmissionRequest& rq = plan.requests[i];
    if (rq.group_energy_code.size() != rad.group_count ||
        rq.group_energy_code.size() + k_par_group_energy > physics::k_bh_query_parameter_count) {
      throw std::invalid_argument("planStellarRadiationSources: group energy count exceeds the routing record");
    }
    physics::BhSupportQuery q;
    q.bh_id = state.particle_sidecar.particle_id[state.star_particles.particle_index[rq.star_row]];
    q.query_index = i;
    q.origin_rank = exchange.worldRank();
    q.round = physics::BhSupportRound::kRtStellarLocate;
    q.position_stored = box.wrap(rq.position_stored);
    q.support_radius_stored = 0.0;  // point query: ranks whose owned box contains the star
    queries.push_back(q);
  }
  const std::vector<physics::BhSupportQuery> routed = exchange.routeQueries(queries);
  std::vector<physics::BhSupportReply> replies(routed.size());
  std::uint64_t located = 0U;
  for (std::size_t i = 0; i < routed.size(); ++i) {
    replies[i].bh_id = routed[i].bh_id;
    replies[i].query_index = routed[i].query_index;
    replies[i].round = routed[i].round;
    replies[i].responder_rank = exchange.worldRank();
    std::uint32_t r = 0U;
    std::uint32_t c = 0U;
    const bool found = locateRadiationCell(rad, routed[i].position_stored, r, c);
    replies[i].accumulators[k_acc_found] = found ? 1.0 : 0.0;
    if (found) ++located;
  }
  // Upper bound on this rank's deposits (exact unless a star lies on a face
  // shared with another rank and the lower rank wins the tie-break).
  plan.local_deposit_count = located * rad.group_count;
  const std::vector<physics::BhSupportReply> back = exchange.returnReplies(replies);
  for (const physics::BhSupportReply& r : back) {
    if (r.query_index >= plan.requests.size()) throw std::runtime_error("stellar locate reply out of range");
    if (r.accumulators[k_acc_found] > 0.5) {
      plan.chosen_rank[r.query_index] = std::min(plan.chosen_rank[r.query_index], r.responder_rank);
    }
  }
  for (const std::uint32_t rank : plan.chosen_rank) {
    if (rank == std::numeric_limits<std::uint32_t>::max()) ++plan.outside_domain;
  }
  return plan;
}

void fillStellarRadiationSources(const core::SimulationState& state, const StellarRoutingPlan& plan,
                                 const physics::ProperFrameContext& frame, const physics::PeriodicBox& box, double dt,
                                 physics::BhSupportExchange& exchange, std::vector<RadiationSourceDeposit>& deposits) {
  if (!(dt > 0.0)) throw std::invalid_argument("fillStellarRadiationSources: dt must be > 0");
  if (deposits.capacity() - deposits.size() < plan.local_deposit_count) {
    throw std::length_error("fillStellarRadiationSources: deposit capacity was not reserved");
  }
  const core::RadiationMomentSoa& rad = state.radiation;
  const double a = frame.scale_factor;
  const double a4 = a * a * a * a;
  std::vector<physics::BhSupportQuery> queries;
  queries.reserve(plan.requests.size());
  for (std::size_t i = 0; i < plan.requests.size(); ++i) {
    if (plan.chosen_rank[i] == std::numeric_limits<std::uint32_t>::max()) continue;
    const StellarEmissionRequest& rq = plan.requests[i];
    physics::BhSupportQuery q;
    q.bh_id = state.particle_sidecar.particle_id[state.star_particles.particle_index[rq.star_row]];
    q.query_index = i;
    q.origin_rank = exchange.worldRank();
    q.round = physics::BhSupportRound::kRtStellarDeposit;
    q.position_stored = box.wrap(rq.position_stored);
    q.support_radius_stored = 0.0;
    q.parameters[k_par_chosen_rank] = static_cast<double>(plan.chosen_rank[i]);
    for (std::size_t g = 0; g < rq.group_energy_code.size(); ++g) {
      q.parameters[k_par_group_energy + g] = rq.group_energy_code[g];
    }
    queries.push_back(q);
  }
  const std::vector<physics::BhSupportQuery> routed = exchange.routeQueries(queries);
  const std::size_t capacity_limit = deposits.size() + plan.local_deposit_count;
  std::vector<physics::BhSupportReply> replies(routed.size());
  for (std::size_t i = 0; i < routed.size(); ++i) {
    const physics::BhSupportQuery& q = routed[i];
    replies[i].bh_id = q.bh_id;
    replies[i].query_index = q.query_index;
    replies[i].round = q.round;
    replies[i].responder_rank = exchange.worldRank();
    if (static_cast<std::uint32_t>(q.parameters[k_par_chosen_rank]) != exchange.worldRank()) continue;
    std::uint32_t r = 0U;
    std::uint32_t c = 0U;
    if (!locateRadiationCell(rad, q.position_stored, r, c)) {
      throw std::runtime_error("fillStellarRadiationSources: the chosen rank no longer contains the star");
    }
    const core::RadiationPatchRecord& rr = rad.patches[r];
    const double v_phys =
        frame.properVolume(rr.cell_width_x_comoving * rr.cell_width_y_comoving * rr.cell_width_z_comoving);
    for (std::uint32_t g = 0; g < rad.group_count; ++g) {
      const double energy = q.parameters[k_par_group_energy + g];
      if (!(energy > 0.0)) continue;
      if (deposits.size() >= capacity_limit) {
        throw std::length_error("fillStellarRadiationSources: deposit count exceeds the reserved count");
      }
      deposits.push_back(RadiationSourceDeposit{r, c, g, energy / dt / v_phys * a4});
    }
    replies[i].accumulators[k_acc_found] = 1.0;
  }
  (void)exchange.returnReplies(replies);
}

}  // namespace cosmosim::radiation

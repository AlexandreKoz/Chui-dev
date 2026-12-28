#include "cosmosim/physics/black_hole/bh_merger.hpp"

#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"

#include "cosmosim/physics/black_hole/bh_spin.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace cosmosim::physics {

bool bhPairMergeEligible(const BhMergerCandidate& a, const BhMergerCandidate& b, const BhMergerCriteria& c,
                         const ProperFrameContext& frame, const PeriodicBox& box, double* energy_out,
                         double* separation_out) noexcept {
  if (a.particle_id == b.particle_id || !(a.dynamical_mass_code > 0.0) || !(b.dynamical_mass_code > 0.0)) {
    return false;
  }
  const std::array<double, 3> d_stored = box.delta(a.position_stored, b.position_stored);
  const std::array<double, 3> dr{frame.properLength(d_stored[0]), frame.properLength(d_stored[1]),
                                 frame.properLength(d_stored[2])};
  // Peculiar velocity difference plus Hubble flow across the proper separation.
  const double h = frame.hubbleCode();
  const std::array<double, 3> dv{b.velocity_peculiar[0] - a.velocity_peculiar[0] + h * dr[0],
                                 b.velocity_peculiar[1] - a.velocity_peculiar[1] + h * dr[1],
                                 b.velocity_peculiar[2] - a.velocity_peculiar[2] + h * dr[2]};
  const double r = std::sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
  const double eps = std::max(a.softening_proper, b.softening_proper);
  if (!(eps > 0.0) || !(r < c.radius_softening_factor * eps)) return false;
  const double m1 = a.dynamical_mass_code;
  const double m2 = b.dynamical_mass_code;
  const double mu = m1 * m2 / (m1 + m2);
  const double v2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
  const double energy = 0.5 * mu * v2 - c.newton_g_code * m1 * m2 / std::sqrt(r * r + eps * eps);
  if (!(energy < 0.0)) return false;
  const double radial = dr[0] * dv[0] + dr[1] * dv[1] + dr[2] * dv[2];
  if (!(radial < 0.0) && !(r < eps)) return false;
  if (energy_out != nullptr) *energy_out = energy;
  if (separation_out != nullptr) *separation_out = r;
  return true;
}

std::vector<BhMergerPair> selectDisjointMergerPairs(std::span<const BhMergerCandidate> cand,
                                                    const BhMergerCriteria& c, const ProperFrameContext& frame,
                                                    const PeriodicBox& box) {
  std::vector<BhMergerPair> all;
  for (std::size_t i = 0; i < cand.size(); ++i) {
    for (std::size_t j = i + 1; j < cand.size(); ++j) {
      double e = 0.0;
      double r = 0.0;
      if (!bhPairMergeEligible(cand[i], cand[j], c, frame, box, &e, &r)) continue;
      const bool i_survives = cand[i].dynamical_mass_code > cand[j].dynamical_mass_code ||
          (cand[i].dynamical_mass_code == cand[j].dynamical_mass_code && cand[i].particle_id < cand[j].particle_id);
      BhMergerPair pair;
      pair.survivor_index = static_cast<std::uint32_t>(i_survives ? i : j);
      pair.absorbed_index = static_cast<std::uint32_t>(i_survives ? j : i);
      pair.survivor_id = cand[pair.survivor_index].particle_id;
      pair.absorbed_id = cand[pair.absorbed_index].particle_id;
      pair.binding_energy_code = e;
      pair.separation_proper = r;
      all.push_back(pair);
    }
  }
  std::sort(all.begin(), all.end(), [](const BhMergerPair& x, const BhMergerPair& y) {
    const auto kx = std::make_tuple(x.binding_energy_code, std::min(x.survivor_id, x.absorbed_id),
                                    std::max(x.survivor_id, x.absorbed_id));
    const auto ky = std::make_tuple(y.binding_energy_code, std::min(y.survivor_id, y.absorbed_id),
                                    std::max(y.survivor_id, y.absorbed_id));
    return kx < ky;
  });
  std::vector<std::uint8_t> used(cand.size(), 0U);
  std::vector<BhMergerPair> chosen;
  for (const BhMergerPair& p : all) {
    if (used[p.survivor_index] != 0U || used[p.absorbed_index] != 0U) continue;
    used[p.survivor_index] = 1U;
    used[p.absorbed_index] = 1U;
    chosen.push_back(p);
  }
  return chosen;
}

std::vector<BhDistributedMergerMatch> selectDistributedMergerPairs(std::span<const BhMergerCandidate> local,
                                                                   const BhMergerCriteria& criteria,
                                                                   const ProperFrameContext& frame,
                                                                   const PeriodicBox& box,
                                                                   BhSupportExchange& exchange) {
  struct Matched {
    std::uint64_t id = 0U;
  };
  struct Proposal {
    std::uint64_t from = 0U;
    std::uint64_t to = 0U;
  };
  struct Edge {
    double energy = 0.0;
    std::uint64_t partner_id = 0U;
    std::uint32_t partner_rank = 0U;
    bool local_survives = false;
  };
  const std::uint32_t rank = exchange.worldRank();
  const std::uint32_t world = exchange.worldSize();
  BhRankBox mine;
  for (const BhMergerCandidate& c : local) mine.add(c.position_stored);
  const std::vector<BhRankBox> boxes = allgatherRecord(exchange, mine);

  std::vector<std::vector<BhMergerCandidate>> outgoing(world);
  std::vector<std::vector<std::uint32_t>> sent_to(local.size());
  collectiveStage(exchange, "bh.merger.route", [&] {
    for (std::size_t i = 0; i < local.size(); ++i) {
      // Slightly wider than the eligibility test, which decides.
      const double radius = criteria.radius_softening_factor * frame.storedLength(local[i].softening_proper) *
          (1.0 + 1.0e-9);
      for (std::uint32_t r = 0; r < world; ++r) {
        if (r == rank || !bhSphereIntersectsBox(local[i].position_stored, radius, boxes[r], box)) continue;
        outgoing[r].push_back(local[i]);
        sent_to[i].push_back(r);
      }
    }
  });
  const auto incoming = exchangeRecords(exchange, "bh.merger.candidates", outgoing);

  std::vector<std::vector<Edge>> edges(local.size());
  collectiveStage(exchange, "bh.merger.edges", [&] {
    std::vector<BhMergerCandidate> pool(local.begin(), local.end());
    for (std::uint32_t r = 0; r < world; ++r) {
      for (BhMergerCandidate c : incoming[r]) {
        c.owner_rank = r;
        pool.push_back(c);
      }
    }
    for (std::size_t i = 0; i < local.size(); ++i) {
      for (std::size_t j = 0; j < pool.size(); ++j) {
        const BhMergerCandidate& a = local[i];
        const BhMergerCandidate& b = pool[j];
        if (a.particle_id == b.particle_id) continue;
        const bool a_first = a.particle_id < b.particle_id;
        double energy = 0.0;
        if (!bhPairMergeEligible(a_first ? a : b, a_first ? b : a, criteria, frame, box, &energy, nullptr)) continue;
        const bool survives = a.dynamical_mass_code > b.dynamical_mass_code ||
            (a.dynamical_mass_code == b.dynamical_mass_code && a.particle_id < b.particle_id);
        edges[i].push_back(Edge{energy, b.particle_id, j < local.size() ? rank : b.owner_rank, survives});
      }
      const std::uint64_t id = local[i].particle_id;
      std::sort(edges[i].begin(), edges[i].end(), [id](const Edge& x, const Edge& y) {
        return std::make_tuple(x.energy, std::min(id, x.partner_id), std::max(id, x.partner_id)) <
            std::make_tuple(y.energy, std::min(id, y.partner_id), std::max(id, y.partner_id));
      });
    }
  });

  std::vector<BhDistributedMergerMatch> matches;
  std::unordered_set<std::uint64_t> taken;
  std::vector<std::uint8_t> done(local.size(), 0U);
  for (;;) {
    std::vector<std::vector<Proposal>> proposals(world);
    std::vector<const Edge*> best(local.size(), nullptr);
    collectiveStage(exchange, "bh.merger.propose", [&] {
      for (std::size_t i = 0; i < local.size(); ++i) {
        if (done[i] != 0U) continue;
        for (const Edge& e : edges[i]) {
          if (taken.contains(e.partner_id)) continue;
          best[i] = &e;
          proposals[e.partner_rank].push_back(Proposal{local[i].particle_id, e.partner_id});
          break;
        }
      }
    });
    const auto received = exchangeRecords(exchange, "bh.merger.proposals", proposals);
    std::vector<std::vector<Matched>> notices(world);
    bool progressed = false;
    collectiveStage(exchange, "bh.merger.accept", [&] {
      std::unordered_set<std::uint64_t> mutual;  // local ids proposed to by their own choice
      std::unordered_map<std::uint64_t, std::size_t> index;
      for (std::size_t i = 0; i < local.size(); ++i) index.emplace(local[i].particle_id, i);
      for (const auto& list : received) {
        for (const Proposal& p : list) {
          const auto at = index.find(p.to);
          if (at != index.end() && best[at->second] != nullptr && best[at->second]->partner_id == p.from) {
            mutual.insert(p.to);
          }
        }
      }
      for (std::size_t i = 0; i < local.size(); ++i) {
        if (!mutual.contains(local[i].particle_id)) continue;
        const Edge& e = *best[i];
        matches.push_back(BhDistributedMergerMatch{local[i].particle_id, e.partner_id, static_cast<std::uint32_t>(i),
                                                   e.partner_rank, e.local_survives});
        done[i] = 1U;
        taken.insert(local[i].particle_id);
        taken.insert(e.partner_id);
        for (const std::uint32_t r : sent_to[i]) notices[r].push_back(Matched{local[i].particle_id});
        progressed = true;
      }
    });
    const auto matched = exchangeRecords(exchange, "bh.merger.notices", notices);
    collectiveStage(exchange, "bh.merger.taken", [&] {
      for (const auto& list : matched) {
        for (const Matched& m : list) taken.insert(m.id);
      }
    });
    if (exchange.allAgree(!progressed)) break;  // no rank matched a pair this round
  }
  std::sort(matches.begin(), matches.end(), [](const auto& a, const auto& b) {
    return std::min(a.local_id, a.partner_id) < std::min(b.local_id, b.partner_id);
  });
  return matches;
}

BlackHoleEngineRecord mergeBlackHoleEngineRecords(const BlackHoleEngineRecord& s, const BlackHoleEngineRecord& a,
                                                  std::uint64_t absorbed_id) {
  BlackHoleEngineRecord m = s;
  m.horizon_mass_code += a.horizon_mass_code;
  m.disk_mass_code += a.disk_mass_code;
  m.disk_metal_mass_code += a.disk_metal_mass_code;
  m.pending_wind_metal_mass_code += a.pending_wind_metal_mass_code;
  for (std::size_t e = 0; e < m.disk_element_mass_code.size(); ++e) {
    m.disk_element_mass_code[e] += a.disk_element_mass_code[e];
    m.pending_wind_element_mass_code[e] += a.pending_wind_element_mass_code[e];
    m.captured_element_mass_code[e] += a.captured_element_mass_code[e];
  }
  m.captured_metal_mass_code += a.captured_metal_mass_code;
  // Internal angular momenta of the components; the ORBITAL angular momentum
  // of the pair is NOT added to the horizon spin (that needs an NR remnant
  // fit; P1). It is accounted in the merger diagnostic by the caller.
  for (std::size_t k = 0; k < 3; ++k) {
    m.disk_angular_momentum_code[k] += a.disk_angular_momentum_code[k];
    m.spin_angular_momentum_code[k] += a.spin_angular_momentum_code[k];
  }
  auto addVector = [](std::array<double, 3>& to, const std::array<double, 3>& from) {
    for (std::size_t k = 0; k < 3; ++k) to[k] += from[k];
  };
  addVector(m.radiated_angular_momentum_code, a.radiated_angular_momentum_code);
  addVector(m.jet_angular_momentum_code, a.jet_angular_momentum_code);
  addVector(m.wind_angular_momentum_code, a.wind_angular_momentum_code);
  addVector(m.untracked_angular_momentum_code, a.untracked_angular_momentum_code);
  addVector(m.merger_unresolved_angular_momentum_code, a.merger_unresolved_angular_momentum_code);
  addVector(m.gw_momentum_code, a.gw_momentum_code);
  addVector(m.mass_defect_momentum_code, a.mass_defect_momentum_code);
  m.gw_energy_code += a.gw_energy_code;
  m.low_accretion_mass_code += a.low_accretion_mass_code;
  m.low_accretion_time_code += a.low_accretion_time_code;
  m.held_inflow_mass_code += a.held_inflow_mass_code;
  m.pending_thermal_energy_code += a.pending_thermal_energy_code;
  m.pending_kick_energy_code += a.pending_kick_energy_code;
  m.pending_wind_energy_code += a.pending_wind_energy_code;
  m.pending_wind_mass_code += a.pending_wind_mass_code;
  m.pending_jet_energy_code += a.pending_jet_energy_code;
  m.pending_radiation_energy_code += a.pending_radiation_energy_code;
  m.pending_magnetic_energy_code += a.pending_magnetic_energy_code;
  m.cumulative_supply_requested_mass_code += a.cumulative_supply_requested_mass_code;
  m.cumulative_withdrawn_mass_code += a.cumulative_withdrawn_mass_code;
  m.cumulative_unmet_supply_mass_code += a.cumulative_unmet_supply_mass_code;
  m.cumulative_inner_inflow_mass_code += a.cumulative_inner_inflow_mass_code;
  m.cumulative_disk_wind_mass_code += a.cumulative_disk_wind_mass_code;
  m.cumulative_mass_defect_code += a.cumulative_mass_defect_code;
  m.cumulative_radiated_energy_code += a.cumulative_radiated_energy_code;
  m.cumulative_mechanical_energy_code += a.cumulative_mechanical_energy_code;
  m.cumulative_deposited_energy_code += a.cumulative_deposited_energy_code;
  m.cumulative_escaped_radiation_energy_code += a.cumulative_escaped_radiation_energy_code;
  m.cumulative_captured_gas_energy_code += a.cumulative_captured_gas_energy_code;
  m.cumulative_capture_dissipation_code += a.cumulative_capture_dissipation_code;
  m.cumulative_df_reservoir_energy_code += a.cumulative_df_reservoir_energy_code;
  m.cumulative_spin_extracted_energy_code += a.cumulative_spin_extracted_energy_code;
  m.merger_count = s.merger_count + a.merger_count + 1U;
  m.last_merged_partner_id = absorbed_id;
  m.flags |= kBhFlagMergedRemnant;
  return m;
}

BhBinaryMergerResult mergeBlackHoleBinary(const BhBinaryMergerInputs& in) {
  const double g = in.newton_g_code;
  const double c = in.speed_of_light_code;
  const double ms = in.survivor_mass_code;
  const double ma = in.absorbed_mass_code;
  if (!(g > 0.0) || !(c > 0.0) || !(ms > 0.0) || !(ma > 0.0) || !std::isfinite(ms + ma)) {
    throw std::domain_error("mergeBlackHoleBinary: non-positive mass or missing constant");
  }
  for (std::size_t k = 0; k < 3; ++k) {
    if (!std::isfinite(in.relative_position_proper[k]) || !std::isfinite(in.relative_velocity[k]) ||
        !std::isfinite(in.centre_of_mass_velocity[k])) {
      throw std::domain_error("mergeBlackHoleBinary: non-finite kinematics");
    }
  }
  validateBlackHoleEngineRecord(in.survivor, g, c);
  validateBlackHoleEngineRecord(in.absorbed, g, c);

  const auto& r = in.relative_position_proper;
  const auto& v = in.relative_velocity;
  const std::array<double, 3> rxv{r[1] * v[2] - r[2] * v[1], r[2] * v[0] - r[0] * v[2], r[0] * v[1] - r[1] * v[0]};
  auto norm3 = [](const std::array<double, 3>& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); };
  const double mu = ms * ma / (ms + ma);

  BhBinaryMergerResult out;
  out.head_on = !(norm3(rxv) > 1.0e-12 * norm3(r) * norm3(v));
  out.record = mergeBlackHoleEngineRecords(in.survivor, in.absorbed, in.absorbed_id);
  BlackHoleEngineRecord& m = out.record;
  std::array<double, 3> orbital{mu * rxv[0], mu * rxv[1], mu * rxv[2]};
  std::array<double, 3> total_in{};
  for (std::size_t k = 0; k < 3; ++k) {
    total_in[k] = in.survivor.spin_angular_momentum_code[k] + in.absorbed.spin_angular_momentum_code[k] + orbital[k];
  }
  m.flags &= ~(kBhFlagNrRemnant | kBhFlagHeadOnMerger);
  std::array<double, 3> capped_excess{};
  if (out.head_on) {
    m.flags |= kBhFlagHeadOnMerger;  // spins summed; no fit applies, no GW energy booked
  } else if (in.apply_remnant_fit) {
    BhRemnantInputs rin;
    rin.mass1_code = in.survivor.horizon_mass_code;
    rin.mass2_code = in.absorbed.horizon_mass_code;
    rin.spin1_code = in.survivor.spin_angular_momentum_code;
    rin.spin2_code = in.absorbed.spin_angular_momentum_code;
    rin.orbital_axis = rxv;
    rin.newton_g_code = g;
    rin.speed_of_light_code = c;
    const BhRemnantResult rem = barausseRezzollaRemnant(rin);
    if (!rem.valid) throw std::domain_error("mergeBlackHoleBinary: invalid remnant fit result");
    out.nr_remnant = true;
    out.radiated_energy_code = rem.radiated_energy_code;
    m.horizon_mass_code = rem.mass_code;
    m.spin_angular_momentum_code = rem.spin_angular_momentum_code;
    capped_excess = rem.capped_angular_momentum_code;
    m.flags |= kBhFlagNrRemnant;
  }
  // Spin cap: the excess over 0.998 is booked as radiated, whether it was
  // clipped inside the fit or here (no fit).
  const double jn = norm3(m.spin_angular_momentum_code);
  const double jmax = 0.998 * g * m.horizon_mass_code * m.horizon_mass_code / c;
  if (jn > jmax) {
    for (std::size_t k = 0; k < 3; ++k) {
      const double excess = m.spin_angular_momentum_code[k] * (1.0 - jmax / jn);
      capped_excess[k] += excess;
      m.spin_angular_momentum_code[k] -= excess;
    }
  }
  const double gw_mass = out.radiated_energy_code / (c * c);
  m.cumulative_mass_defect_code += gw_mass;
  m.gw_energy_code += out.radiated_energy_code;
  for (std::size_t k = 0; k < 3; ++k) {
    m.gw_momentum_code[k] += gw_mass * in.centre_of_mass_velocity[k];
    m.radiated_angular_momentum_code[k] += capped_excess[k];
    m.merger_unresolved_angular_momentum_code[k] +=
        total_in[k] - m.spin_angular_momentum_code[k] - capped_excess[k];
  }
  // Relative kinetic energy dissipated by the inelastic merger (plus the share
  // carried off with the GW mass-energy).
  double v2_rel = 0.0;
  double v2_cm = 0.0;
  for (std::size_t k = 0; k < 3; ++k) {
    v2_rel += v[k] * v[k];
    v2_cm += in.centre_of_mass_velocity[k] * in.centre_of_mass_velocity[k];
  }
  m.cumulative_capture_dissipation_code += 0.5 * mu * v2_rel + 0.5 * gw_mass * v2_cm;
  return out;
}

double petersCircularInspiralTime(double a, double m1, double m2, double g, double c) noexcept {
  if (!(a > 0.0) || !(m1 > 0.0) || !(m2 > 0.0) || !(g > 0.0) || !(c > 0.0)) return 0.0;
  const double c5 = c * c * c * c * c;
  const double a4 = a * a * a * a;
  return 5.0 / 256.0 * c5 * a4 / (g * g * g * m1 * m2 * (m1 + m2));
}

}  // namespace cosmosim::physics

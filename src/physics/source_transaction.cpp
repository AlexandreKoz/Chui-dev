#include "cosmosim/physics/source_transaction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::physics {

const char* sourceChannelLabel(SourceChannel channel) noexcept {
  switch (channel) {
    case SourceChannel::kBhAccretionWithdrawal: return "bh_accretion_withdrawal";
    case SourceChannel::kBhSeedConversion: return "bh_seed_conversion";
    case SourceChannel::kBhMerger: return "bh_merger";
    case SourceChannel::kBhDynamicalFrictionReaction: return "bh_dynamical_friction_reaction";
    case SourceChannel::kAgnThermal: return "agn_thermal";
    case SourceChannel::kAgnKinetic: return "agn_kinetic";
    case SourceChannel::kAgnWind: return "agn_wind";
    case SourceChannel::kAgnJet: return "agn_jet";
    case SourceChannel::kAgnMagnetic: return "agn_magnetic";
    case SourceChannel::kAgnNozzle: return "agn_nozzle";
    case SourceChannel::kRtMatterExchange: return "rt_matter_exchange";
  }
  return "unknown";
}

ConservedIncrement& ConservedIncrement::operator+=(const ConservedIncrement& rhs) {
  mass_code += rhs.mass_code;
  for (std::size_t a = 0; a < 3; ++a) {
    momentum_code[a] += rhs.momentum_code[a];
    angular_momentum_code[a] += rhs.angular_momentum_code[a];
  }
  total_energy_code += rhs.total_energy_code;
  for (std::size_t e = 0; e < k_chemical_element_count; ++e) element_mass_code[e] += rhs.element_mass_code[e];
  metal_mass_code += rhs.metal_mass_code;
  jet_tracer_mass_code += rhs.jet_tracer_mass_code;
  return *this;
}

ConservedIncrement ConservedIncrement::negated() const {
  ConservedIncrement out;
  out.mass_code = -mass_code;
  for (std::size_t a = 0; a < 3; ++a) {
    out.momentum_code[a] = -momentum_code[a];
    out.angular_momentum_code[a] = -angular_momentum_code[a];
  }
  out.total_energy_code = -total_energy_code;
  for (std::size_t e = 0; e < k_chemical_element_count; ++e) out.element_mass_code[e] = -element_mass_code[e];
  out.metal_mass_code = -metal_mass_code;
  out.jet_tracer_mass_code = -jet_tracer_mass_code;
  return out;
}

namespace {

[[nodiscard]] bool finiteIncrement(const ConservedIncrement& d) noexcept {
  if (!std::isfinite(d.mass_code) || !std::isfinite(d.total_energy_code) || !std::isfinite(d.metal_mass_code)) {
    return false;
  }
  for (std::size_t a = 0; a < 3; ++a) {
    if (!std::isfinite(d.momentum_code[a]) || !std::isfinite(d.angular_momentum_code[a])) return false;
  }
  for (double v : d.element_mass_code) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

// Relative closure residual of a scalar ledger: |sum| / max(sum |terms|, floor).
[[nodiscard]] double closureResidual(double a, double b, double c) noexcept {
  const double scale = std::max(std::abs(a) + std::abs(b) + std::abs(c), 1.0e-300);
  return std::abs(a + b - c) / scale;
}

}  // namespace

bool donorImageCloses(const DonorImage& donor, const ConservedIncrement& received_by_source, double relative_tolerance,
                      double* residual, std::string* failure) {
  double r = 0.0;
  if (!finiteIncrement(donor.before) || !finiteIncrement(donor.after) || !finiteIncrement(received_by_source)) {
    if (failure != nullptr) *failure = "donor image or source increment is not finite";
    if (residual != nullptr) *residual = std::numeric_limits<double>::infinity();
    return false;
  }
  const ConservedIncrement& b = donor.before;
  const ConservedIncrement& a = donor.after;
  const ConservedIncrement& d = received_by_source;
  r = std::max(r, closureResidual(a.mass_code, -b.mass_code, d.mass_code));
  r = std::max(r, closureResidual(a.total_energy_code, -b.total_energy_code, d.total_energy_code));
  for (std::size_t k = 0; k < 3; ++k) {
    r = std::max(r, closureResidual(a.momentum_code[k], -b.momentum_code[k], d.momentum_code[k]));
    r = std::max(r, closureResidual(a.angular_momentum_code[k], -b.angular_momentum_code[k],
                                    d.angular_momentum_code[k]));
  }
  for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
    r = std::max(r, closureResidual(a.element_mass_code[e], -b.element_mass_code[e], d.element_mass_code[e]));
  }
  if (residual != nullptr) *residual = r;
  if (r > relative_tolerance) {
    if (failure != nullptr) {
      std::ostringstream msg;
      msg << "donor image does not reproduce the source increment (residual " << r << ")";
      *failure = msg.str();
    }
    return false;
  }
  const double mass_scale = std::max(std::abs(b.mass_code), 1.0e-300);
  const double energy_scale = std::max(std::abs(b.total_energy_code), 1.0e-300);
  bool overdraw = (donor.nonnegative_mass && a.mass_code < -relative_tolerance * mass_scale) ||
      (donor.nonnegative_energy && a.total_energy_code < -relative_tolerance * energy_scale);
  if (donor.nonnegative_elements) {
    for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
      overdraw = overdraw ||
          a.element_mass_code[e] < -relative_tolerance * std::max(std::abs(b.element_mass_code[e]), 1.0e-300);
    }
  }
  if (overdraw) {
    if (failure != nullptr) *failure = "source transaction overdraws its donor reservoir";
    return false;
  }
  return true;
}

SourceTransactionBatch::SourceTransactionBatch(TransactionFloors floors) : m_floors(floors) {}

std::size_t SourceTransactionBatch::bytesPerRecipient() noexcept {
  return sizeof(GasCellIncrement) + 2U * sizeof(RowAggregate) + sizeof(std::uint32_t) + sizeof(SourceTouchedRow);
}

void SourceTransactionBatch::add(SourceTransactionPlan plan) {
  if (m_phase != TransactionPhase::kPlanned) {
    throw std::logic_error("SourceTransactionBatch: plans may only be added before prepare()");
  }
  m_plans.push_back(std::move(plan));
}

void SourceTransactionBatch::reject(std::string reason) {
  m_phase = TransactionPhase::kRejected;
  m_report.phase = m_phase;
  m_report.failure = std::move(reason);
}

bool SourceTransactionBatch::prepare(const core::SimulationState& state) {
  if (m_phase != TransactionPhase::kPlanned) {
    throw std::logic_error("SourceTransactionBatch: prepare() called twice");
  }
  // Deterministic plan order: by transaction identity.
  std::sort(m_plans.begin(), m_plans.end(),
            [](const SourceTransactionPlan& a, const SourceTransactionPlan& b) { return a.id < b.id; });
  for (std::size_t i = 1; i < m_plans.size(); ++i) {
    if (m_plans[i].id == m_plans[i - 1].id) {
      reject("duplicate source transaction identity (event replay)");
      return false;
    }
  }
  const std::uint64_t epoch = state.cellIndexGeneration();
  std::size_t recipients = 0U;
  for (const SourceTransactionPlan& plan : m_plans) recipients += plan.cells.size();
  std::vector<RowAggregate> rows;
  rows.reserve(recipients);
  for (const SourceTransactionPlan& plan : m_plans) {
    // Pass 02 (A09): persistent exactly-once semantics. A plan whose interval
    // is not newer than the source's last committed interval for the channel
    // is a replay (restart re-execution, duplicated message) and is refused.
    if (m_cursor) {
      std::uint64_t last = 0U;
      if (m_cursor(plan.id.source_id, plan.id.channel, last) && plan.id.interval_index <= last) {
        std::ostringstream msg;
        msg << "replayed source event (channel " << sourceChannelLabel(plan.id.channel) << ", source "
            << plan.id.source_id << ", interval " << plan.id.interval_index << " <= committed cursor " << last << ")";
        reject(msg.str());
        return false;
      }
    }
    if (plan.donor.declared && m_version) {
      std::uint64_t current = 0U;
      if (!m_version(plan.id.source_id, current)) {
        reject("source transaction donor is missing (no live owner record for source " +
               std::to_string(plan.id.source_id) + ")");
        return false;
      }
      if (current != plan.donor.owner_version) {
        reject("source transaction donor version is stale (planned against version " +
               std::to_string(plan.donor.owner_version) + ", current " + std::to_string(current) + ")");
        return false;
      }
    }
    if (plan.donor.declared && (!finiteIncrement(plan.donor.before) || !finiteIncrement(plan.donor.after))) {
      reject("source transaction donor image is not finite");
      return false;
    }
    if (plan.topology_epoch != epoch) {
      reject("source transaction topology epoch is stale (planned against a different cell index generation)");
      return false;
    }
    if (!finiteIncrement(plan.source_increment) || !finiteIncrement(plan.external_increment)) {
      reject("source transaction carries a non-finite source/external increment");
      return false;
    }
    for (const GasCellIncrement& cell : plan.cells) {
      if (cell.local_row >= state.cells.size() || cell.local_row >= state.gas_cells.size()) {
        reject("source transaction recipient row is out of range");
        return false;
      }
      if (state.gas_cells.gas_cell_id[cell.local_row] != cell.gas_cell_id || cell.gas_cell_id == 0U) {
        reject("source transaction recipient identity does not match the stable gas_cell_id");
        return false;
      }
      if (!finiteIncrement(cell.delta) || !(cell.withdrawal_fraction >= 0.0) || cell.withdrawal_fraction > 1.0) {
        reject("source transaction carries a non-finite delta or invalid withdrawal fraction");
        return false;
      }
      // Pass 02 (A09): element/metal debits exist only as lane-derived
      // withdrawals; commit() never applies a free negative element delta, so
      // accepting one would silently break element conservation.
      if (cell.withdrawal_fraction == 0.0) {
        bool negative = cell.delta.metal_mass_code < 0.0;
        for (const double e : cell.delta.element_mass_code) negative = negative || e < 0.0;
        if (negative) {
          reject("source transaction carries a negative element/metal increment without a withdrawal fraction "
                 "(element debits must be lane-derived)");
          return false;
        }
      }
      rows.push_back(RowAggregate{cell.gas_cell_id, cell.local_row, cell.delta, 1.0 - cell.withdrawal_fraction,
                                  cell.tag_jet_material});
    }
  }
  std::sort(rows.begin(), rows.end(),
            [](const RowAggregate& a, const RowAggregate& b) { return a.gas_cell_id < b.gas_cell_id; });
  m_rows.clear();
  m_rows.reserve(rows.size());
  for (const RowAggregate& r : rows) {
    if (!m_rows.empty() && m_rows.back().gas_cell_id == r.gas_cell_id) {
      m_rows.back().delta += r.delta;
      m_rows.back().tag_jet_material = m_rows.back().tag_jet_material || r.tag_jet_material;
      // Withdrawal fractions are all evaluated against the same pre-state,
      // so they add: retained = 1 - sum f.
      m_rows.back().retained_fraction -= (1.0 - r.retained_fraction);
    } else {
      m_rows.push_back(r);
    }
  }
  // Admissibility on the aggregated image (no mutation).
  for (const RowAggregate& r : m_rows) {
    const std::uint32_t row = r.row;
    const double m = state.cells.mass_code[row];
    const double vx = state.gas_cells.velocity_x_peculiar[row];
    const double vy = state.gas_cells.velocity_y_peculiar[row];
    const double vz = state.gas_cells.velocity_z_peculiar[row];
    const double u = state.gas_cells.internal_energy_code[row];
    if (!(r.retained_fraction >= 0.0)) {
      std::ostringstream msg;
      msg << "overlapping withdrawals exceed the available mass of gas_cell_id " << r.gas_cell_id;
      reject(msg.str());
      return false;
    }
    const double m_new = m + r.delta.mass_code;
    if (!(m_new >= m_floors.mass_floor_code) || !std::isfinite(m_new)) {
      std::ostringstream msg;
      msg << "transaction would violate the mass floor of gas_cell_id " << r.gas_cell_id;
      reject(msg.str());
      return false;
    }
    const double px = m * vx + r.delta.momentum_code[0];
    const double py = m * vy + r.delta.momentum_code[1];
    const double pz = m * vz + r.delta.momentum_code[2];
    const double e_total = m * (u + 0.5 * (vx * vx + vy * vy + vz * vz)) + r.delta.total_energy_code;
    const double u_new = (e_total - (px * px + py * py + pz * pz) / (2.0 * m_new)) / m_new;
    if (!std::isfinite(u_new) || u_new < m_floors.specific_internal_energy_floor_code) {
      std::ostringstream msg;
      msg << "transaction would produce an inadmissible specific internal energy (" << u_new
          << ") in gas_cell_id " << r.gas_cell_id;
      reject(msg.str());
      return false;
    }
  }
  // Pass 03 (E03): commit() writes composition through addValue/scaleRow; a
  // SPARSE lane could activate a sparse row (allocation) after authorization.
  // Every composition lane a committed row can touch must therefore be stored
  // densely; otherwise the batch is refused here, before the vote.
  // (The C14 jet tracer lane is outside every sparse range, so a momentum jet
  // tag alone needs nothing from the other lanes.)
  if (state.gas_composition.enabled()) {
    bool composition_touched = false;
    for (const RowAggregate& r : m_rows) {
      if (r.retained_fraction < 1.0 || r.delta.metal_mass_code != 0.0) composition_touched = true;
      for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
        if (r.delta.element_mass_code[e] != 0.0) composition_touched = true;
      }
    }
    if (composition_touched) {
      for (std::size_t lane = 0; lane < state.gas_composition.laneCount(); ++lane) {
        if (!state.gas_composition.laneStoredDensely(lane)) {
          reject("composition lane " + std::to_string(lane) +
                 " is sparse: an atomic (no-allocation) source commit requires dense composition lanes");
          return false;
        }
      }
    }
  }
  // No-fail commit (A09): every container commit() writes is sized here.
  m_touched.clear();
  m_touched.reserve(m_rows.size());
  m_touched_rows.clear();
  m_touched_rows.reserve(m_rows.size());
  m_layout.reset();
  if (state.gas_composition.enabled()) {
    m_layout = CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
  }
  m_phase = TransactionPhase::kPrepared;
  m_report.phase = m_phase;
  m_report.plans = m_plans.size();
  return true;
}

bool SourceTransactionBatch::validate() {
  if (m_phase != TransactionPhase::kPrepared) {
    throw std::logic_error("SourceTransactionBatch: validate() requires a prepared batch");
  }
  double worst = 0.0;
  for (const SourceTransactionPlan& plan : m_plans) {
    if (!plan.donor.declared && !plan.owner_gated) {
      reject("source transaction has no independent donor image and no owner-side check (channel " +
             std::string(sourceChannelLabel(plan.id.channel)) + ", source " + std::to_string(plan.id.source_id) + ")");
      return false;
    }
    ConservedIncrement gas{};
    for (const GasCellIncrement& c : plan.cells) gas += c.delta;
    double r = closureResidual(gas.mass_code, plan.source_increment.mass_code, plan.external_increment.mass_code);
    for (std::size_t a = 0; a < 3; ++a) {
      r = std::max(r, closureResidual(gas.momentum_code[a], plan.source_increment.momentum_code[a],
                                      plan.external_increment.momentum_code[a]));
    }
    r = std::max(r, closureResidual(gas.total_energy_code, plan.source_increment.total_energy_code,
                                    plan.external_increment.total_energy_code));
    // Pass 02 (A09): element and metal closure (withdrawal rows derive their
    // element increments from the lanes; those plans close through the donor
    // image below instead, so lane-derived rows are excluded here).
    bool lane_derived = false;
    for (const GasCellIncrement& c : plan.cells) lane_derived = lane_derived || c.withdrawal_fraction > 0.0;
    if (!lane_derived) {
      for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
        r = std::max(r, closureResidual(gas.element_mass_code[e], plan.source_increment.element_mass_code[e],
                                        plan.external_increment.element_mass_code[e]));
      }
      r = std::max(r, closureResidual(gas.metal_mass_code, plan.source_increment.metal_mass_code,
                                      plan.external_increment.metal_mass_code));
    }
    if (plan.check_angular_momentum) {
      for (std::size_t a = 0; a < 3; ++a) {
        r = std::max(r, closureResidual(gas.angular_momentum_code[a], plan.source_increment.angular_momentum_code[a],
                                        plan.external_increment.angular_momentum_code[a]));
      }
    }
    // Independent donor image: the donor owner's own before/after totals must
    // reproduce the declared source increment (no tautological -gas closure)
    // and no declared non-negative reservoir may be overdrawn.
    if (plan.donor.declared) {
      std::string failure;
      double donor_residual = 0.0;
      if (!donorImageCloses(plan.donor, plan.source_increment, plan.relative_tolerance, &donor_residual, &failure)) {
        std::ostringstream msg;
        msg << failure << " (channel " << sourceChannelLabel(plan.id.channel) << ", source " << plan.id.source_id
            << ")";
        reject(msg.str());
        m_report.max_relative_closure_residual = std::max({worst, r, donor_residual});
        return false;
      }
      r = std::max(r, donor_residual);
    }
    worst = std::max(worst, r);
    if (r > plan.relative_tolerance) {
      std::ostringstream msg;
      msg << "source transaction ledger does not close (channel " << sourceChannelLabel(plan.id.channel)
          << ", source " << plan.id.source_id << ", residual " << r << ")";
      reject(msg.str());
      m_report.max_relative_closure_residual = worst;
      return false;
    }
  }
  m_report.max_relative_closure_residual = worst;
  m_phase = TransactionPhase::kValidated;
  m_report.phase = m_phase;
  return true;
}

bool SourceTransactionBatch::authorize(bool participants_agree) {
  if (m_phase != TransactionPhase::kValidated && m_phase != TransactionPhase::kRejected) {
    throw std::logic_error("SourceTransactionBatch: authorize() requires a validated batch");
  }
  if (m_phase == TransactionPhase::kRejected) return false;
  if (!participants_agree) {
    reject("a participant rank rejected the distributed source transaction");
    return false;
  }
  m_phase = TransactionPhase::kAuthorized;
  m_report.phase = m_phase;
  return true;
}

std::vector<std::uint32_t> SourceTransactionBatch::commit(core::SimulationState& state) {
  if (m_phase != TransactionPhase::kAuthorized) {
    throw std::logic_error("SourceTransactionBatch: commit() requires an authorized, not yet committed batch");
  }
  // Mark committed first: a second commit can never replay this batch even if
  // an internal error escapes below (the workflow then aborts to checkpoint).
  m_phase = TransactionPhase::kCommitted;
  m_report.phase = m_phase;
  const bool composition = state.gas_composition.enabled();
  const std::optional<CompositionLayout>& layout = m_layout;
  // Containers were sized in prepare(): no allocation after authorization.
  std::vector<std::uint32_t>& touched = m_touched;
  touched.clear();
  m_touched_rows.clear();
  for (const RowAggregate& r : m_rows) {
    const std::uint32_t row = r.row;
    const double m = state.cells.mass_code[row];
    const double vx = state.gas_cells.velocity_x_peculiar[row];
    const double vy = state.gas_cells.velocity_y_peculiar[row];
    const double vz = state.gas_cells.velocity_z_peculiar[row];
    const double u = state.gas_cells.internal_energy_code[row];
    const double m_new = m + r.delta.mass_code;
    const double px = m * vx + r.delta.momentum_code[0];
    const double py = m * vy + r.delta.momentum_code[1];
    const double pz = m * vz + r.delta.momentum_code[2];
    const double e_total = m * (u + 0.5 * (vx * vx + vy * vy + vz * vz)) + r.delta.total_energy_code;
    const double u_new = (e_total - (px * px + py * py + pz * pz) / (2.0 * m_new)) / m_new;
    m_touched_rows.push_back(SourceTouchedRow{row, u});
    state.gas_cells.velocity_x_peculiar[row] = px / m_new;
    state.gas_cells.velocity_y_peculiar[row] = py / m_new;
    state.gas_cells.velocity_z_peculiar[row] = pz / m_new;
    state.gas_cells.internal_energy_code[row] = u_new;
    state.gas_cells.density_code[row] *= m_new / m;
    state.cells.mass_code[row] = m_new;
    if (composition) {
      if (r.retained_fraction < 1.0) state.gas_composition.scaleRow(row, std::clamp(r.retained_fraction, 0.0, 1.0));
      for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
        if (r.delta.element_mass_code[e] > 0.0) {
          state.gas_composition.addValue(layout->elementLane(static_cast<ChemicalElement>(e)), row,
                                         r.delta.element_mass_code[e]);
        }
      }
      if (const std::uint32_t jet = state.gas_composition.descriptor().jet_tracer_lane;
          jet != core::GasCompositionLayoutDescriptor::k_no_lane) {
        // m is the pre-deposit gas mass; any withdrawal is already scaled in.
        if (r.tag_jet_material) {
          state.gas_composition.setValue(jet, row, m * std::clamp(r.retained_fraction, 0.0, 1.0));
        }
        if (r.delta.jet_tracer_mass_code > 0.0) {
          state.gas_composition.addValue(jet, row, r.delta.jet_tracer_mass_code);
        }
      }
      // Injected material enters as neutral atoms (convention of the stellar
      // mechanical feedback commit); thermochemistry re-solves the species.
      const std::size_t species = state.gas_composition.descriptor().species_lane_count;
      if (species >= k_hybrid_species_count) {
        if (r.delta.element_mass_code[0] > 0.0) {
          state.gas_composition.addValue(layout->speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHI)), row,
                                         r.delta.element_mass_code[0]);
        }
        if (r.delta.element_mass_code[1] > 0.0) {
          state.gas_composition.addValue(layout->speciesLane(static_cast<std::size_t>(ChemicalSpecies::kHeI)), row,
                                         r.delta.element_mass_code[1]);
        }
      }
    } else {
      const double metal_before = state.gas_cells.metal_mass_code[row];
      double metal = metal_before * std::clamp(r.retained_fraction, 0.0, 1.0);
      if (r.delta.metal_mass_code > 0.0) metal += r.delta.metal_mass_code;
      state.gas_cells.metal_mass_code[row] = std::max(metal, 0.0);
    }
    m_report.committed_to_gas += r.delta;
    touched.push_back(row);
  }
  for (const SourceTransactionPlan& plan : m_plans) m_report.committed_to_sources += plan.source_increment;
  if (composition && !touched.empty()) (void)synchronizeMetalMirrorFromComposition(state, touched);
  if (!touched.empty()) state.notifyGasThermodynamicMutation();
  std::sort(touched.begin(), touched.end());
  std::sort(m_touched_rows.begin(), m_touched_rows.end(),
            [](const SourceTouchedRow& a, const SourceTouchedRow& b) { return a.row < b.row; });
  m_report.touched_rows = touched.size();
  // Hand the prepared storage to the caller (move: no allocation); the
  // per-row thermodynamic record stays in touchedRows().
  return std::move(m_touched);
}

}  // namespace cosmosim::physics

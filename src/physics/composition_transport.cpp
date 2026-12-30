#include "cosmosim/physics/composition_transport.hpp"

#include <exception>
#include <limits>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/baryon_composition.hpp"

#include <algorithm>
#include <map>

namespace cosmosim::physics {

CompositionFluxAccumulator::CompositionFluxAccumulator(const core::SimulationState& state)
    : m_state(state) {}

void CompositionFluxAccumulator::beginAdvance(
    const hydro::HydroPatchGeometry& geometry,
    std::span<const std::uint32_t> dense_row_by_real_cell,
    std::span<const std::uint64_t> ghost_origin_gas_cell_id_by_slot) {
  if (dense_row_by_real_cell.size() < geometry.cellCount()) {
    throw std::invalid_argument(
        "CompositionFluxAccumulator: dense-row map does not cover every real geometry row");
  }
  m_geometry = &geometry;
  m_dense_row_by_real_cell = dense_row_by_real_cell;
  m_ghost_origin_by_slot = ghost_origin_gas_cell_id_by_slot;
}

void CompositionFluxAccumulator::endAdvance() noexcept {
  m_geometry = nullptr;
  m_dense_row_by_real_cell = {};
  m_ghost_origin_by_slot = {};
}

std::uint32_t CompositionFluxAccumulator::resolveRow(std::size_t storage_row, bool& is_real,
                                                     std::uint64_t& remote_id) const {
  is_real = false;
  remote_id = 0U;
  if (storage_row == hydro::k_invalid_cell_index) return k_unresolved;
  if (storage_row < m_geometry->cellCount()) {
    is_real = true;
    return m_dense_row_by_real_cell[storage_row];
  }
  // M01: ghost storage rows are normally cellCount() + slot (Cartesian and
  // AMR geometries); take that slot directly and keep the linear search only
  // as the fallback for custom layouts, instead of O(ghosts) per face.
  const std::size_t direct_slot = storage_row - m_geometry->cellCount();
  const bool direct = direct_slot < m_geometry->ghost_cells.size() &&
      m_geometry->ghost_cells[direct_slot].ghost_cell == storage_row;
  for (std::size_t slot = direct ? direct_slot : 0U; slot < m_geometry->ghost_cells.size(); ++slot) {
    const hydro::HydroGhostCell& ghost = m_geometry->ghost_cells[slot];
    if (ghost.ghost_cell != storage_row) continue;
    std::uint64_t origin = slot < m_ghost_origin_by_slot.size() ? m_ghost_origin_by_slot[slot] : 0U;
    if (origin == 0U) origin = ghost.origin_gas_cell_id;
    if (origin != 0U) {
      const auto row = m_state.rowForGasCellId(origin);
      if (!row.has_value()) {
        // CHUI Part 3: remote ghost source, resolved by stable id through the
        // donor-fraction exchange before prepare (fail closed there if absent).
        remote_id = origin;
        return k_unresolved;
      }
      return *row;
    }
    if (ghost.boundary_kind == hydro::HydroBoundaryKind::kImportedMpi) {
      throw std::runtime_error(
          "composition transport: imported MPI ghost has no stable source gas_cell_id (fail closed)");
    }
    // Open/reflective physical boundary ghosts copy the owner state: the
    // inflow composition is the owner's (zero-gradient boundary).
    if (ghost.owner_real_cell < m_geometry->cellCount()) {
      return m_dense_row_by_real_cell[ghost.owner_real_cell];
    }
    return k_unresolved;
  }
  return k_unresolved;
}

void CompositionFluxAccumulator::recordFaceMassTransfer(
    std::size_t face_index, std::size_t owner_cell, std::size_t neighbor_cell,
    double mass_transfer_code) {
  if (m_geometry == nullptr) {
    throw std::logic_error("CompositionFluxAccumulator: face recorded outside beginAdvance/endAdvance");
  }
  if (mass_transfer_code == 0.0) return;
  if (!std::isfinite(mass_transfer_code)) {
    throw std::runtime_error("composition transport: non-finite face mass transfer");
  }
  const hydro::HydroFace& face = m_geometry->faces.at(face_index);
  hydro::HydroFluxRegisterFaceRole role = hydro::HydroFluxRegisterFaceRole::kNone;
  std::uint64_t coarse_gas_cell_id = 0U;
  if (face_index < m_geometry->flux_register_faces.size()) {
    role = m_geometry->flux_register_faces[face_index].role;
    coarse_gas_cell_id = m_geometry->flux_register_faces[face_index].coarse_gas_cell_id;
  }
  bool owner_real = false;
  bool neighbor_real = false;
  Record record;
  record.mass = mass_transfer_code;
  record.owner_row = resolveRow(owner_cell, owner_real, record.owner_remote_id);
  // neighbor_cell is the conservative TARGET (periodic wrap already
  // resolved by the solver). When it is invalid, the donor for inflow is the
  // face's stencil neighbour (ghost) — resolve it for the donor fraction.
  const std::size_t donor_neighbor =
      neighbor_cell != hydro::k_invalid_cell_index ? neighbor_cell : face.neighbor_cell;
  record.neighbor_row = resolveRow(donor_neighbor, neighbor_real, record.neighbor_remote_id);
  if (neighbor_cell == hydro::k_invalid_cell_index) neighbor_real = false;

  record.update_owner = owner_real ? 1U : 0U;
  record.update_neighbor = neighbor_real ? 1U : 0U;
  if (role == hydro::HydroFluxRegisterFaceRole::kCoarse) {
    // Coarse side of a coarse/fine interface: fine faces own the update.
    record.update_owner = 0U;
    record.update_neighbor = 0U;
  } else if (role == hydro::HydroFluxRegisterFaceRole::kFine) {
    // Fine side: mirror the transfer onto the coarse cell.
    const auto coarse_row = m_state.rowForGasCellId(coarse_gas_cell_id);
    if (!coarse_row.has_value() && coarse_gas_cell_id == 0U) {
      throw std::runtime_error(
          "composition transport: coarse register cell has no stable identity (fail closed)");
    }
    // A remote coarse cell (CHUI Part 3) receives its mirrored update as an
    // owner-targeted correction; the donor fraction for inflow from it comes
    // from the donor exchange (same stable id).
    const std::uint32_t coarse = coarse_row.has_value() ? *coarse_row : k_unresolved;
    const std::uint64_t coarse_remote = coarse_row.has_value() ? 0U : coarse_gas_cell_id;
    if (owner_real) {
      record.neighbor_row = coarse;
      record.neighbor_remote_id = coarse_remote;
      record.update_neighbor = 1U;
    } else {
      record.owner_row = coarse;
      record.owner_remote_id = coarse_remote;
      record.update_owner = 1U;
    }
  }
  if (record.update_owner == 0U && record.update_neighbor == 0U) return;
  // A periodic axis one cell wide connects a cell to itself: the transfer
  // leaves and re-enters the same row, an exact null for every lane.
  if (record.update_owner != 0U && record.update_neighbor != 0U && record.owner_row != k_unresolved &&
      record.owner_row == record.neighbor_row) {
    return;
  }
  const std::uint32_t donor = mass_transfer_code >= 0.0 ? record.owner_row : record.neighbor_row;
  const std::uint64_t donor_remote = mass_transfer_code >= 0.0 ? record.owner_remote_id : record.neighbor_remote_id;
  if (donor == k_unresolved && donor_remote == 0U) {
    throw std::runtime_error(
        "composition transport: donor cell of a face could not be resolved to local stable identity");
  }
  m_records.push_back(record);
}

void CompositionFluxAccumulator::recordResolvedTransfer(const ResolvedSide& owner,
                                                        const ResolvedSide& neighbor,
                                                        double mass_owner_to_neighbor_code) {
  if (!std::isfinite(mass_owner_to_neighbor_code)) {
    throw std::runtime_error("composition transport: non-finite resolved face mass transfer");
  }
  if (mass_owner_to_neighbor_code == 0.0 || (!owner.update && !neighbor.update)) {
    return;
  }
  for (const ResolvedSide* side : {&owner, &neighbor}) {
    if ((side->row == k_unresolved) == (side->remote_id == 0U)) {
      throw std::invalid_argument(
          "composition transport: a resolved side must be exactly one of a local row or a "
          "remote stable id");
    }
  }
  Record record;
  record.mass = mass_owner_to_neighbor_code;
  record.owner_row = owner.row;
  record.owner_remote_id = owner.remote_id;
  record.neighbor_row = neighbor.row;
  record.neighbor_remote_id = neighbor.remote_id;
  record.update_owner = owner.update ? 1U : 0U;
  record.update_neighbor = neighbor.update ? 1U : 0U;
  m_records.push_back(record);
}

std::uint64_t CompositionFluxAccumulator::ownedCapacityBytes() const noexcept {
  std::uint64_t bytes = static_cast<std::uint64_t>(m_records.capacity()) * sizeof(Record) +
      static_cast<std::uint64_t>(m_delta.capacity()) * sizeof(double) +
      static_cast<std::uint64_t>(m_retained.capacity()) * sizeof(double) +
      static_cast<std::uint64_t>(m_remote_ids.capacity()) * sizeof(std::uint64_t) +
      static_cast<std::uint64_t>(m_remote_fractions.capacity()) * sizeof(double) +
      static_cast<std::uint64_t>(m_outbound.capacity()) * sizeof(RemoteCorrection) +
      static_cast<std::uint64_t>(m_element_change.capacity()) * sizeof(double);
  for (const RemoteCorrection& correction : m_outbound) {
    bytes += static_cast<std::uint64_t>(correction.lane_delta_code.capacity()) * sizeof(double);
  }
  return bytes;
}

void CompositionFluxAccumulator::releaseRecordStorage() noexcept {
  std::vector<Record>().swap(m_records);
  m_record_reservation = core::MemoryReservation{};
}

void CompositionFluxAccumulator::reserveFaceRecords(std::size_t maximum_new_records,
                                                    core::MemoryGovernor* governor) {
  const std::size_t capacity =
      core::checkedSizeAdd(m_records.size(), maximum_new_records, "composition face records");
  if (capacity <= m_records.capacity()) {
    return;
  }
  // The old buffer stays covered by the old reservation while the new one is
  // allocated; the assignment releases the old bytes afterwards.
  core::MemoryReservation reservation;
  if (governor != nullptr) {
    reservation = governor->reserve(
        core::MemoryClass::kScratchArena,
        core::checkedSizeMultiply(capacity, sizeof(Record), "composition face record bytes"),
        "hydro.composition.face_records");
    reservation.commit();
  }
  m_records.reserve(capacity);
  m_record_reservation = std::move(reservation);
}

void CompositionFluxAccumulator::releaseRemoteStorage() noexcept {
  std::vector<std::uint64_t>().swap(m_remote_ids);
  std::vector<double>().swap(m_remote_fractions);
  m_remote_lanes = 0U;
  std::vector<RemoteCorrection>().swap(m_outbound);
}

std::size_t CompositionFluxAccumulator::remoteDonorReferenceCount() const noexcept {
  std::size_t count = 0U;
  for (const Record& record : m_records) {
    count += (record.owner_remote_id != 0U ? 1U : 0U) + (record.neighbor_remote_id != 0U ? 1U : 0U);
  }
  return count;
}

std::vector<std::uint64_t> CompositionFluxAccumulator::requiredRemoteDonorIds() const {
  std::vector<std::uint64_t> ids;
  ids.reserve(remoteDonorReferenceCount());
  for (const Record& record : m_records) {
    if (record.owner_remote_id != 0U) ids.push_back(record.owner_remote_id);
    if (record.neighbor_remote_id != 0U) ids.push_back(record.neighbor_remote_id);
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

std::vector<std::uint64_t> CompositionFluxAccumulator::requiredRemoteDonorIds(
    std::size_t remote_cell_count) const {
  const std::size_t references = remoteDonorReferenceCount();
  const std::size_t capacity = std::min(references, core::checkedSizeMultiply(2U, remote_cell_count,
                                                                              "composition donor list"));
  std::vector<std::uint64_t> ids;
  ids.reserve(capacity);
  const auto compact = [&]() {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() > remote_cell_count) {
      throw std::runtime_error("composition transport: face records name more remote donors than remote cells");
    }
  };
  for (const Record& record : m_records) {
    for (const std::uint64_t id : {record.owner_remote_id, record.neighbor_remote_id}) {
      if (id == 0U) continue;
      if (ids.size() == capacity) {
        compact();
        if (ids.size() == capacity) {
          throw std::runtime_error("composition transport: face records name more remote donors than remote cells");
        }
      }
      ids.push_back(id);
    }
  }
  compact();
  return ids;
}

std::uint64_t CompositionFluxAccumulator::remoteDonorListBytes(std::size_t references, std::size_t remote_cell_count,
                                                               std::size_t lanes, std::size_t request_record_bytes) {
  if (references == 0U) return 0U;
  constexpr const char* k_what = "composition donor list bytes";
  const std::uint64_t donors = std::min<std::uint64_t>(references, remote_cell_count);
  const std::uint64_t entries =
      std::min<std::uint64_t>(references, core::checkedMemoryBytesMultiply(2U, remote_cell_count, k_what));
  return core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(entries, sizeof(std::uint64_t), k_what),
      core::checkedMemoryBytesAdd(
          core::checkedMemoryBytesMultiply(
              donors, core::checkedMemoryBytesAdd(request_record_bytes, remoteCellBytes(lanes), k_what), k_what),
          laneScratchBytes(lanes), k_what),
      k_what);
}

core::MemoryReservation CompositionFluxAccumulator::admitRemoteDonorList(
    std::size_t remote_cell_count, std::size_t lanes, std::size_t request_record_bytes, std::uint64_t limit_bytes,
    core::MemoryGovernor* governor) const {
  const std::uint64_t need =
      remoteDonorListBytes(remoteDonorReferenceCount(), remote_cell_count, lanes, request_record_bytes);
  if (need > limit_bytes) {
    throw std::runtime_error("composition transport donor list: need " + std::to_string(need) + " > limit " +
                             std::to_string(limit_bytes) + " bytes (remote cells " +
                             std::to_string(remote_cell_count) + ", lanes " + std::to_string(lanes) + ")");
  }
  core::MemoryReservation reservation;
  if (governor != nullptr && need != 0U) {
    reservation = governor->reserve(core::MemoryClass::kCommunication, need,
                                    "hydro.distributed_amr.composition_donor_list");
    reservation.commit();
  }
  return reservation;
}

void CompositionFluxAccumulator::setRemoteDonorFractions(
    std::span<const std::uint64_t> sorted_ids, std::span<const double> fractions_row_major, std::size_t lanes) {
  if (!std::is_sorted(sorted_ids.begin(), sorted_ids.end()) ||
      std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) != sorted_ids.end() ||
      fractions_row_major.size() != sorted_ids.size() * lanes) {
    throw std::invalid_argument("composition transport: remote donor table is unsorted, duplicated or mis-sized");
  }
  m_remote_ids.assign(sorted_ids.begin(), sorted_ids.end());
  m_remote_fractions.assign(fractions_row_major.begin(), fractions_row_major.end());
  m_remote_lanes = lanes;
}

std::span<double> CompositionFluxAccumulator::beginRemoteDonorFractions(
    std::vector<std::uint64_t> sorted_ids, std::size_t lanes) {
  if (!std::is_sorted(sorted_ids.begin(), sorted_ids.end()) ||
      std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) != sorted_ids.end()) {
    throw std::invalid_argument("composition transport: remote donor ids are unsorted or duplicated");
  }
  m_remote_ids = std::move(sorted_ids);
  m_remote_fractions.assign(m_remote_ids.size() * lanes, std::numeric_limits<double>::quiet_NaN());
  m_remote_lanes = lanes;
  return m_remote_fractions;
}

const double* CompositionFluxAccumulator::remoteFractions(std::uint64_t gas_cell_id) const {
  const auto it = std::lower_bound(m_remote_ids.begin(), m_remote_ids.end(), gas_cell_id);
  if (it == m_remote_ids.end() || *it != gas_cell_id) {
    return nullptr;
  }
  return m_remote_fractions.data() + static_cast<std::size_t>(it - m_remote_ids.begin()) * m_remote_lanes;
}

void CompositionFluxAccumulator::accumulateDeltas(const core::SimulationState& state) {
  const auto& sidecar = state.gas_composition;
  m_prepared = false;
  m_delta.clear();
  m_outbound.clear();
  if (!sidecar.enabled()) {
    m_records.clear();
    return;
  }
  sidecar.requireAlignedWith(state.gas_cells.gas_cell_id, "CompositionFluxAccumulator::prepare");
  const auto& d = sidecar.descriptor();
  const std::size_t lanes = sidecar.laneCount();
  const std::size_t rows = sidecar.rowCount();
  // Deltas are accumulated against the UNMODIFIED step-start sidecar, so the
  // result is independent of patch / record order.
  m_delta.assign(lanes * rows, 0.0);
  if (!m_base.empty() && m_base.size() != lanes * rows) {
    throw std::invalid_argument("composition transport: stage base delta does not match lanes x rows");
  }
  // Pass 19: donor state = sidecar (+ private stage-A delta when set).
  const auto donor_value = [&](std::size_t lane, std::uint32_t row) {
    const double base = sidecar.value(lane, row);
    return m_base.empty() ? base : base + m_base[lane * rows + row];
  };
  const auto gas_mass_of = [&](std::uint32_t row) {
    double m = 0.0;
    for (std::uint32_t l = 0; l < d.element_lane_count; ++l) m += donor_value(d.element_lane_begin + l, row);
    for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) m += donor_value(d.dust_lane_begin + l, row);
    return m;
  };
  // Remote corrections accumulated by stable id (sorted map => deterministic).
  std::map<std::uint64_t, std::vector<double>> outbound;
  std::vector<double> fraction(lanes, 0.0);
  for (const Record& record : m_records) {
    const bool donor_is_owner = record.mass >= 0.0;
    const std::uint32_t donor = donor_is_owner ? record.owner_row : record.neighbor_row;
    const std::uint64_t donor_remote = donor_is_owner ? record.owner_remote_id : record.neighbor_remote_id;
    if (donor_remote != 0U) {
      const double* remote = remoteFractions(donor_remote);
      if (remote == nullptr || m_remote_lanes != lanes) {
        throw std::runtime_error(
            "composition transport: remote donor " + std::to_string(donor_remote) +
            " has no exchanged composition fractions (fail closed; no species may be dropped)");
      }
      std::copy(remote, remote + lanes, fraction.begin());
    } else {
      if (donor >= rows) {
        throw std::runtime_error("composition transport: record row outside the composition sidecar");
      }
      const double donor_mass = gas_mass_of(donor);
      if (!(donor_mass > 0.0)) {
        throw std::runtime_error(
            "composition transport: donor cell has no composition mass but hydro moved mass out of it");
      }
      for (std::size_t l = 0; l < lanes; ++l) fraction[l] = donor_value(l, donor) / donor_mass;
    }
    const auto apply = [&](bool update, std::uint32_t row, std::uint64_t remote_id, double sign) {
      if (!update) return;
      if (remote_id != 0U) {
        auto& delta = outbound[remote_id];
        delta.resize(lanes, 0.0);
        for (std::size_t l = 0; l < lanes; ++l) delta[l] += sign * record.mass * fraction[l];
        return;
      }
      if (row >= rows) {
        throw std::runtime_error("composition transport: record row outside the composition sidecar");
      }
      for (std::size_t l = 0; l < lanes; ++l) m_delta[l * rows + row] += sign * record.mass * fraction[l];
    };
    apply(record.update_owner != 0U, record.owner_row, record.owner_remote_id, -1.0);
    apply(record.update_neighbor != 0U, record.neighbor_row, record.neighbor_remote_id, +1.0);
  }
  m_outbound.reserve(outbound.size());
  for (auto& [id, delta] : outbound) {
    m_outbound.push_back(RemoteCorrection{.gas_cell_id = id, .lane_delta_code = std::move(delta)});
  }
  m_records.clear();
}

void CompositionFluxAccumulator::addInboundCorrection(
    const core::SimulationState& state, std::uint64_t gas_cell_id, std::span<const double> lane_delta_code) {
  const auto& sidecar = state.gas_composition;
  if (!sidecar.enabled()) {
    throw std::logic_error("composition transport: inbound correction without composition sidecar");
  }
  const auto row = state.rowForGasCellId(gas_cell_id);
  if (!row.has_value() || lane_delta_code.size() != sidecar.laneCount()) {
    throw std::runtime_error(
        "composition transport: inbound remote correction targets a non-local cell or has a lane mismatch (fail closed)");
  }
  const std::size_t rows = sidecar.rowCount();
  for (std::size_t l = 0; l < lane_delta_code.size(); ++l) {
    if (!std::isfinite(lane_delta_code[l])) {
      throw std::runtime_error("composition transport: non-finite inbound remote correction");
    }
    m_delta[l * rows + *row] += lane_delta_code[l];
  }
}

void CompositionFluxAccumulator::addScaledDelta(std::span<const double> delta, double scale) {
  if (delta.size() != m_delta.size() || !std::isfinite(scale)) {
    throw std::invalid_argument(
        "composition transport: stage delta does not match the prepared lane x row layout");
  }
  for (std::size_t i = 0; i < delta.size(); ++i) {
    m_delta[i] += scale * delta[i];
  }
}

void CompositionFluxAccumulator::validatePrepared(const core::SimulationState& state) {
  const auto& sidecar = state.gas_composition;
  if (!sidecar.enabled()) {
    m_prepared = true;
    return;
  }
  const std::size_t lanes = sidecar.laneCount();
  const std::size_t rows = sidecar.rowCount();
  for (std::size_t l = 0; l < lanes; ++l) {
    for (std::size_t row = 0; row < rows; ++row) {
      const double updated = sidecar.value(l, row) + m_delta[l * rows + row];
      const double scale = std::max(acceptedMass(state, row), 1.0e-300);
      if (updated < -k_composition_clip_tolerance * scale || !std::isfinite(updated)) {
        throw std::runtime_error(
            "composition transport produced a negative/non-finite lane " + std::to_string(l) +
            " at row " + std::to_string(row) + "; hydro CFL/positivity contract violated");
      }
    }
  }
  // Pass 09 (M07-10): STRICT conservation check before any mutation. At a
  // final commit the transported element + dust mass of every row must agree
  // with the accepted hydro cell mass to round-off; a larger mismatch is a
  // transport/stage inconsistency or an unbudgeted floor and is rejected
  // here instead of being normalized away in commit().
  const auto& d = sidecar.descriptor();
  m_element_change.assign(static_cast<std::size_t>(d.element_lane_count + d.dust_lane_count), 0.0);
  if (!m_intermediate && m_strict) {
    // Pass 11 (M10-06): EVERY row is classified; no row is skipped. The
    // admissible states are
    //   mass finite >= 0 and comp finite >= 0, and
    //   zero/zero (an evacuated row carrying no tracked mass), or
    //   |comp - mass| <= tol * max(comp, mass) for positive rows.
    // zero/positive and positive/zero have relative discrepancy 1 under the
    // symmetric normalisation and are therefore rejected: no physical
    // composition exists to scale a floor-created mass with, and tracked
    // mass in a massless row cannot be reconciled without fabricating
    // composition or destroying elements. Accumulated positivity clipping is
    // bounded by the same round-off tolerance over the whole local row set.
    double clipped_total = 0.0;
    double mass_total = 0.0;
    for (std::size_t row = 0; row < rows; ++row) {
      double comp = 0.0;
      const auto add = [&](std::size_t lane) {
        const double v = sidecar.value(lane, row) + m_delta[lane * rows + row];
        if (v < 0.0) clipped_total += -v;
        comp += std::max(v, 0.0);
      };
      for (std::uint32_t l = 0; l < d.element_lane_count; ++l) add(d.element_lane_begin + l);
      for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) add(d.dust_lane_begin + l);
      const double mass = acceptedMass(state, row);
      if (!std::isfinite(mass) || mass < 0.0 || !std::isfinite(comp)) {
        throw std::runtime_error(
            "composition transport: row " + std::to_string(row) +
            " has a negative/non-finite accepted gas mass or tracked composition (strict)");
      }
      mass_total += mass;
      if (mass == 0.0 && comp == 0.0) continue;  // evacuated row, exactly consistent
      const double rel = std::abs(comp - mass) / std::max(comp, mass);
      if (!(rel <= k_composition_reconcile_tolerance)) {
        throw std::runtime_error(
            "composition transport: element+dust mass of row " + std::to_string(row) +
            " disagrees with the accepted gas mass beyond round-off (relative " + std::to_string(rel) +
            (mass == 0.0 ? ", zero gas mass with positive tracked mass"
                         : (comp == 0.0 ? ", positive gas mass with zero tracked composition" : "")) +
            "); stage mass fluxes are inconsistent or a floor was not budgeted");
      }
    }
    if (!(clipped_total <= k_composition_reconcile_tolerance * std::max(mass_total, 1.0e-300))) {
      throw std::runtime_error(
          "composition transport: accumulated positivity clipping exceeds the round-off budget (strict)");
    }
  } else if (!m_intermediate) {
    // Pass 19 (M07-10): legacy (non-strict) mode keeps its historical
    // withdrawal reconciliation (scaleRow, factor < 1) but a GAIN beyond the
    // round-off band - accepted hydro mass created without composition - is
    // refused HERE, before any mutation, instead of reaching the noexcept
    // commit (where scaleRow(> 1) used to terminate the process). The
    // comparison uses exactly the commit's row mass (clipped lanes) and the
    // accepted gas mass, so commit() can never see an inadmissible gain
    // unless the caller changes the accepted mass in between (contract).
    for (std::size_t row = 0; row < rows; ++row) {
      double comp = 0.0;
      for (std::uint32_t l = 0; l < d.element_lane_count; ++l) {
        comp += std::max(sidecar.value(d.element_lane_begin + l, row) + m_delta[(d.element_lane_begin + l) * rows + row], 0.0);
      }
      for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) {
        comp += std::max(sidecar.value(d.dust_lane_begin + l, row) + m_delta[(d.dust_lane_begin + l) * rows + row], 0.0);
      }
      const double mass = acceptedMass(state, row);
      if (!(comp > 0.0) || !(mass > 0.0)) continue;  // historical legacy skip (commit skips identically)
      const double factor = mass / comp;
      if (factor > 1.0 && !core::GasCompositionSidecar::roundoffNormalizationAdmissible(
                              factor, k_composition_normalization_band)) {
        throw std::runtime_error(
            "composition transport: accepted gas mass of row " + std::to_string(row) +
            " exceeds the transported element+dust mass beyond the round-off band (factor " +
            std::to_string(factor) + "); mass created without composition is not budgeted (fail closed)");
      }
    }
  }
  m_prepared = true;
}

double CompositionFluxAccumulator::acceptedMass(const core::SimulationState& state,
                                                std::size_t row) const noexcept {
  if (!m_accepted_mass.empty()) {
    return row < m_accepted_mass.size() ? m_accepted_mass[row] : std::numeric_limits<double>::quiet_NaN();
  }
  return row < state.cells.mass_code.size() ? state.cells.mass_code[row]
                                            : std::numeric_limits<double>::quiet_NaN();
}

std::size_t CompositionFluxAccumulator::sparseRowsToActivate(
    const core::SimulationState& state) const {
  const auto& sidecar = state.gas_composition;
  if (!m_prepared || !sidecar.sparseStorageEnabled()) return 0U;
  const std::size_t rows = sidecar.rowCount();
  std::size_t count = 0U;
  for (std::size_t row = 0; row < rows; ++row) {
    if (sidecar.hasExplicitSparseRow(row)) continue;
    bool needs_explicit = false;
    for (std::size_t lane = sidecar.sparseLaneBegin();
         lane < static_cast<std::size_t>(sidecar.sparseLaneBegin()) + sidecar.sparseLaneCount();
         ++lane) {
      const double transported = sidecar.value(lane, row) + m_delta[lane * rows + row];
      const std::uint32_t source = sidecar.sparseDefaultSourceLane(lane);
      const double implicit_after = source == core::GasCompositionLayoutDescriptor::k_no_lane
          ? 0.0
          : sidecar.value(source, row) +
              m_delta[static_cast<std::size_t>(source) * rows + row];
      if (transported != implicit_after) {
        needs_explicit = true;
        break;
      }
    }
    if (needs_explicit) ++count;
  }
  return count;
}

void CompositionFluxAccumulator::prepareDeferred(const core::SimulationState& state) {
  accumulateDeltas(state);
}

void CompositionFluxAccumulator::prepare(const core::SimulationState& state) {
  accumulateDeltas(state);
  if (!m_outbound.empty()) {
    throw std::runtime_error(
        "composition transport: remote corrections pending but the single-rank prepare() was used (fail closed)");
  }
  validatePrepared(state);
}

CompositionTransportCommitReport CompositionFluxAccumulator::commit(core::SimulationState& state) noexcept {
  CompositionTransportCommitReport report;
  auto& sidecar = state.gas_composition;
  if (!m_prepared || !sidecar.enabled() || m_delta.empty()) {
    m_prepared = false;
    return report;
  }
  const auto& d = sidecar.descriptor();
  const std::size_t rows = sidecar.rowCount();
  if (sidecar.sparseStorageEnabled()) {
    for (std::size_t row = 0; row < rows; ++row) {
      if (sidecar.hasExplicitSparseRow(row)) continue;
      bool needs_explicit = false;
      for (std::size_t lane = sidecar.sparseLaneBegin();
           lane < static_cast<std::size_t>(sidecar.sparseLaneBegin()) + sidecar.sparseLaneCount();
           ++lane) {
        const double transported = sidecar.value(lane, row) + m_delta[lane * rows + row];
        const std::uint32_t source = sidecar.sparseDefaultSourceLane(lane);
        const double implicit_after = source == core::GasCompositionLayoutDescriptor::k_no_lane
            ? 0.0
            : sidecar.value(source, row) +
                m_delta[static_cast<std::size_t>(source) * rows + row];
        needs_explicit = needs_explicit || transported != implicit_after;
      }
      if (needs_explicit) sidecar.activateSparseRow(row);
    }
  }
  const auto budget_slot = [&](std::size_t lane) -> double* {
    if (lane >= d.element_lane_begin && lane < d.element_lane_begin + d.element_lane_count &&
        lane - d.element_lane_begin < m_element_change.size()) {
      return &m_element_change[lane - d.element_lane_begin];
    }
    if (lane >= d.dust_lane_begin && lane < d.dust_lane_begin + d.dust_lane_count &&
        d.element_lane_count + (lane - d.dust_lane_begin) < m_element_change.size()) {
      return &m_element_change[d.element_lane_count + (lane - d.dust_lane_begin)];
    }
    return nullptr;
  };
  for (std::size_t l = 0; l < sidecar.laneCount(); ++l) {
    for (std::size_t row = 0; row < rows; ++row) {
      // A still-implicit sparse row was proven above to equal its updated
      // dense projection. Re-reading it after the dense source lane changed
      // and adding the old delta again would double-count the transport.
      if (!sidecar.laneStoredDensely(l) && !sidecar.hasExplicitSparseRow(row)) {
        continue;
      }
      const double before = sidecar.value(l, row);
      const double updated = before + m_delta[l * rows + row];
      // Pass 09 (M07-10): round-off negatives (bounded by validatePrepared)
      // are clipped and LEDGERED, never silently dropped.
      if (updated < 0.0) {
        report.positivity_clipped_mass_code += -updated;
        ++report.positivity_clipped_values;
      }
      const double stored = std::max(updated, 0.0);
      sidecar.setValue(l, row, stored);
      if (double* slot = budget_slot(l); slot != nullptr) {
        *slot += stored - before;
      }
    }
  }
  if (m_intermediate) {
    // Stage-A state of the stage-consistent SSPRK2 update: the hydro cell
    // mass is the END-of-interval mass, so no reconciliation here; the
    // applied delta is retained for the stage-B half reversal.
    m_retained.swap(m_delta);
    m_delta.clear();
    m_prepared = false;
    return report;
  }
  // Reconcile with the hydro cell mass. Differences arise only from the
  // hydro density floor (mass created) or round-off; the correction adds or
  // removes mass WITH THE CELL'S OWN COMPOSITION and is ledgered.
  for (std::size_t row = 0; row < rows; ++row) {
    double comp = 0.0;
    for (std::uint32_t l = 0; l < d.element_lane_count; ++l) comp += sidecar.value(d.element_lane_begin + l, row);
    for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) comp += sidecar.value(d.dust_lane_begin + l, row);
    const double mass = acceptedMass(state, row);
    // Pass 11 (M10-06): in strict mode validatePrepared() admitted only
    // zero/zero or positive/positive rows within round-off, so this skip is
    // exactly the zero/zero case. Legacy (non-strict) mode retains the
    // historical behaviour for pathological rows and is not admitted by the
    // MHD reference profile.
    if (!(comp > 0.0) || !(mass > 0.0)) continue;
    const double rel = std::abs(comp - mass) / mass;
    report.max_relative_mismatch = std::max(report.max_relative_mismatch, rel);
    // Pass 09 (M07-10): only the round-off band admitted by validatePrepared
    // is reconciled (with the row's own composition, ledgered per element);
    // a larger mismatch was rejected before this noexcept commit.
    if (rel > 0.0 && (rel <= k_composition_reconcile_tolerance || !m_strict)) {
      const double factor = mass / comp;
      // Pass 19 (M07-10): factor <= 1 is the scaleRow withdrawal ([0, 1]
      // contract unchanged); factor > 1 is admitted only as the bounded
      // round-off normalization. validatePrepared() refused every larger
      // gain (strict: reconcile tolerance; legacy: the band) against the
      // same accepted mass, so reaching an inadmissible gain here means the
      // caller changed the accepted mass after validation: a contract
      // violation that must not be published or normalized away.
      if (!(factor <= 1.0) &&
          !core::GasCompositionSidecar::roundoffNormalizationAdmissible(factor, k_composition_normalization_band)) {
        std::terminate();  // contract violation: accepted mass changed after validatePrepared()
      }
      for (std::uint32_t l = 0; l < d.element_lane_count; ++l) {
        if (l < m_element_change.size()) {
          m_element_change[l] += sidecar.value(d.element_lane_begin + l, row) * (factor - 1.0);
        }
      }
      for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) {
        const std::size_t slot = d.element_lane_count + l;
        if (slot < m_element_change.size()) {
          m_element_change[slot] += sidecar.value(d.dust_lane_begin + l, row) * (factor - 1.0);
        }
      }
      for (std::uint32_t l = 0; l < d.species_lane_count; ++l) {
        report.reconciled_species_mass_code += sidecar.value(d.species_lane_begin + l, row) * (factor - 1.0);
      }
      if (factor <= 1.0) {
        sidecar.scaleRow(row, factor);
        report.withdrawn_mass_code += mass - comp;
      } else {
        sidecar.normalizeRowWithinRoundoff(row, factor, k_composition_normalization_band);
        report.roundoff_normalized_mass_code += mass - comp;
        ++report.roundoff_normalized_rows;
      }
      report.reconciled_mass_code += mass - comp;
      if (rel > k_composition_reconcile_tolerance) ++report.reconciled_rows;  // legacy ledger
    } else if (rel > k_composition_reconcile_tolerance) {
      ++report.reconciled_rows;  // strict: unreachable after a successful validatePrepared
    }
  }
  m_delta.clear();
  m_prepared = false;
  return report;
}

}  // namespace cosmosim::physics

#include "workflows/internal/rt_bh_agn_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include "cosmosim/analysis/halo_workflow.hpp"
#include "cosmosim/core/constants.hpp"
#include "cosmosim/physics/black_hole/bh_seed_provider.hpp"
#include "cosmosim/physics/star_formation.hpp"
#include "cosmosim/radiation/radiation_sources.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/mhd/mhd_runtime_adapter.hpp"

namespace cosmosim::workflows::internal {
namespace {

template <typename T>
void appendRecord(std::vector<std::uint8_t>& out, const T& record) {
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(&record);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T>
std::vector<T> decodeRecords(const std::vector<std::uint8_t>& bytes) {
  if (bytes.size() % sizeof(T) != 0U) throw std::runtime_error("BH support exchange: truncated wire payload");
  std::vector<T> out(bytes.size() / sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

[[nodiscard]] double kpcToCode(double kpc, const core::UnitSystem& units) {
  return kpc * core::constants::k_kiloparsec_si / units.length_si_per_code;
}

}  // namespace

MpiBhSupportExchange::MpiBhSupportExchange(const parallel::MpiContext& mpi, const core::SimulationState& state,
                                           std::span<const std::uint8_t> mask, const physics::PeriodicBox& box)
    : m_mpi(mpi), m_box(box) {
  // Pass 03 (E02): local box evaluation and decoding are guarded stages.
  const std::vector<std::uint8_t> bytes = physics::collectiveStage(*this, "support.boxes.local", [&] {
    std::array<double, 7> local{std::numeric_limits<double>::max(), std::numeric_limits<double>::max(),
                                std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
                                -std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(), 0.0};
    const physics::BhOwnedLeafView leaves{mask};
    for (std::size_t row = 0; row < state.cells.size(); ++row) {
      if (!leaves.owned(row)) continue;
      std::array<double, 3> hw{};
      if (!physics::bhCellHalfWidthStored(state, static_cast<std::uint32_t>(row), hw)) continue;
      const double x[3] = {state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
                           state.cells.center_z_comoving[row]};
      for (int a = 0; a < 3; ++a) {
        local[a] = std::min(local[a], x[a] - hw[a]);
        local[3 + a] = std::max(local[3 + a], x[a] + hw[a]);
      }
      local[6] = 1.0;
    }
    // Stars contribute to the torque decomposition: include them in the box.
    for (std::size_t s = 0; s < state.star_particles.size(); ++s) {
      const std::uint32_t p = state.star_particles.particle_index[s];
      if (p >= state.particles.size()) continue;
      const double x[3] = {state.particles.position_x_comoving[p], state.particles.position_y_comoving[p],
                           state.particles.position_z_comoving[p]};
      for (int a = 0; a < 3; ++a) {
        local[a] = std::min(local[a], x[a]);
        local[3 + a] = std::max(local[3 + a], x[a]);
      }
      local[6] = 1.0;
    }
    std::vector<std::uint8_t> out;
    appendRecord(out, local);
    return out;
  });
  const std::vector<std::uint8_t> all = m_mpi.allgatherBytesBounded(bytes);
  m_rank_boxes = physics::collectiveStage(*this, "support.boxes.decode", [&] {
    auto boxes = decodeRecords<std::array<double, 7>>(all);
    if (boxes.size() != static_cast<std::size_t>(m_mpi.worldSize())) {
      throw std::runtime_error("BH support exchange: rank box allgather size mismatch");
    }
    return boxes;
  });
}

bool MpiBhSupportExchange::sphereIntersectsRank(const physics::BhSupportQuery& q, int rank) const {
  const auto& b = m_rank_boxes[static_cast<std::size_t>(rank)];
  if (b[6] == 0.0) return false;
  double d2 = 0.0;
  for (int a = 0; a < 3; ++a) {
    const double lo = b[a];
    const double hi = b[3 + a];
    double best = std::numeric_limits<double>::max();
    const int images = (m_box.periodic && m_box.extent[a] > 0.0) ? 1 : 0;
    for (int img = -images; img <= images; ++img) {
      const double x = q.position_stored[a] + img * m_box.extent[a];
      const double d = x < lo ? lo - x : (x > hi ? x - hi : 0.0);
      best = std::min(best, d);
    }
    d2 += best * best;
  }
  return d2 <= q.support_radius_stored * q.support_radius_stored;
}

core::MemoryReservation MpiBhSupportExchange::reserveBytes(std::uint64_t bytes, core::MemoryClass memory_class,
                                                           const char* label) const {
  core::MemoryReservation reservation;
  if (m_governor != nullptr && bytes != 0U) {
    reservation = m_governor->reserve(memory_class, bytes, label);
    reservation.commit();
  }
  return reservation;
}

MpiBhSupportExchange::ReceivedRecords MpiBhSupportExchange::exchangeRecords(
    const std::vector<std::vector<std::uint8_t>>& send) const {
  ReceivedRecords out;
  if (m_governor == nullptr) {
    out.plain = parallel::exchangeBoundedAlltoallBytes(m_mpi, send);
    out.peers.assign(out.plain.begin(), out.plain.end());
    return out;
  }
  // The transport admits its wire buffers and the received payloads.
  out.governed = parallel::exchangeGovernedAlltoallBytes(m_mpi, send, {.governor = m_governor});
  for (std::size_t peer = 0U; peer < out.governed.payloads.size(); ++peer) {
    out.peers.push_back(std::as_const(out.governed.payloads)[peer]);
  }
  return out;
}

std::vector<physics::BhSupportQuery> MpiBhSupportExchange::routeQueries(std::span<const physics::BhSupportQuery> q) {
  // Pass 03 (E02): pack -> agree -> bounded all-to-all (itself count-agreed)
  // -> decode -> agree. A local failure in packing or decoding is agreed by
  // every rank before the next collective; no rank is stranded.
  const int world = m_mpi.worldSize();
  core::MemoryReservation send_lease;
  std::vector<std::vector<std::uint8_t>> send = physics::collectiveStage(*this, "support.route.pack", [&] {
    std::vector<std::size_t> counts(static_cast<std::size_t>(world), 0U);
    std::size_t copies = 0U;
    for (const physics::BhSupportQuery& query : q) {
      for (int r = 0; r < world; ++r) {
        if (!sphereIntersectsRank(query, r)) continue;
        ++counts[static_cast<std::size_t>(r)];
        ++copies;
      }
    }
    // Each per-peer buffer is sized exactly once, so the packed size is the peak.
    send_lease = reserveBytes(copies * sizeof(physics::BhSupportQuery) +
                                  counts.size() * sizeof(std::vector<std::uint8_t>),
                              core::MemoryClass::kCommunication, "bh.support_exchange.send");
    std::vector<std::vector<std::uint8_t>> out(static_cast<std::size_t>(world));
    for (std::size_t r = 0; r < out.size(); ++r) out[r].reserve(counts[r] * sizeof(physics::BhSupportQuery));
    for (const physics::BhSupportQuery& query : q) {
      for (int r = 0; r < world; ++r) {
        if (sphereIntersectsRank(query, r)) appendRecord(out[static_cast<std::size_t>(r)], query);
      }
    }
    return out;
  });
  const ReceivedRecords received = exchangeRecords(send);
  send.clear();
  send.shrink_to_fit();  // release the packed copies before decoding (E08 peak)
  send_lease = core::MemoryReservation{};
  return physics::collectiveStage(*this, "support.route.decode", [&] {
    std::size_t total = 0U;
    for (const std::span<const std::uint8_t> bytes : received.peers) {
      if (bytes.size() % sizeof(physics::BhSupportQuery) != 0U) {
        throw std::runtime_error("BH support exchange: truncated query payload");
      }
      total += bytes.size() / sizeof(physics::BhSupportQuery);
    }
    // The returned records and the copy kept for returnReplies.
    m_leases.push_back(reserveBytes(2U * total * sizeof(physics::BhSupportQuery),
                                    core::MemoryClass::kPhaseResident, "bh.support_exchange.queries"));
    std::vector<physics::BhSupportQuery> routed;
    routed.reserve(total);
    for (const std::span<const std::uint8_t> bytes : received.peers) {
      const std::size_t n = bytes.size() / sizeof(physics::BhSupportQuery);
      const std::size_t first = routed.size();
      routed.resize(first + n);
      if (n > 0U) std::memcpy(routed.data() + first, bytes.data(), bytes.size());
    }
    std::sort(routed.begin(), routed.end(), [](const auto& a, const auto& b) {
      return std::tie(a.origin_rank, a.query_index) < std::tie(b.origin_rank, b.query_index);
    });
    for (const auto& query : routed) {
      if (query.origin_rank >= static_cast<std::uint32_t>(world)) {
        throw std::runtime_error("BH support exchange: routed query with an invalid origin rank");
      }
    }
    m_last_routed = routed;  // kept for returnReplies; copied inside the agreed stage
    return routed;
  });
}

std::vector<physics::BhSupportReply> MpiBhSupportExchange::returnReplies(std::span<const physics::BhSupportReply> r) {
  core::MemoryReservation send_lease;
  std::vector<std::vector<std::uint8_t>> send = physics::collectiveStage(*this, "support.reply.pack", [&] {
    if (r.size() != m_last_routed.size()) {
      throw std::logic_error("BH support exchange: reply count differs from the routed query count");
    }
    send_lease = reserveBytes(r.size() * sizeof(physics::BhSupportReply) +
                                  static_cast<std::size_t>(m_mpi.worldSize()) *
                                      (sizeof(std::vector<std::uint8_t>) + sizeof(std::size_t)),
                              core::MemoryClass::kCommunication, "bh.support_exchange.send");
    std::vector<std::vector<std::uint8_t>> out(static_cast<std::size_t>(m_mpi.worldSize()));
    std::vector<std::size_t> counts(out.size(), 0U);
    for (const physics::BhSupportQuery& query : m_last_routed) ++counts.at(query.origin_rank);
    for (std::size_t peer = 0; peer < out.size(); ++peer) {
      out[peer].reserve(counts[peer] * sizeof(physics::BhSupportReply));
    }
    for (std::size_t i = 0; i < r.size(); ++i) appendRecord(out[m_last_routed[i].origin_rank], r[i]);
    return out;
  });
  const ReceivedRecords received = exchangeRecords(send);
  send.clear();
  send.shrink_to_fit();
  send_lease = core::MemoryReservation{};
  m_last_routed.clear();
  return physics::collectiveStage(*this, "support.reply.decode", [&] {
    std::size_t total = 0U;
    for (const std::span<const std::uint8_t> bytes : received.peers) {
      if (bytes.size() % sizeof(physics::BhSupportReply) != 0U) {
        throw std::runtime_error("BH support exchange: truncated reply payload");
      }
      total += bytes.size() / sizeof(physics::BhSupportReply);
    }
    m_leases.push_back(reserveBytes(total * sizeof(physics::BhSupportReply),
                                    core::MemoryClass::kPhaseResident, "bh.support_exchange.replies"));
    std::vector<physics::BhSupportReply> out;
    out.reserve(total);
    for (const std::span<const std::uint8_t> bytes : received.peers) {
      const std::size_t n = bytes.size() / sizeof(physics::BhSupportReply);
      const std::size_t first = out.size();
      out.resize(first + n);
      if (n > 0U) std::memcpy(out.data() + first, bytes.data(), bytes.size());
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
      return std::tie(a.query_index, a.responder_rank) < std::tie(b.query_index, b.responder_rank);
    });
    return out;
  });
}

bool MpiBhSupportExchange::allAgree(bool local_ok) { return m_mpi.allreduceMinUint64(local_ok ? 1U : 0U) == 1U; }

std::uint32_t MpiBhSupportExchange::worldRank() const noexcept {
  return static_cast<std::uint32_t>(m_mpi.worldRank());
}

std::uint32_t MpiBhSupportExchange::worldSize() const noexcept {
  return static_cast<std::uint32_t>(m_mpi.worldSize());
}

std::vector<std::vector<std::uint8_t>> MpiBhSupportExchange::exchangeBytes(
    std::vector<std::vector<std::uint8_t>> send) {
  return parallel::exchangeBoundedAlltoallBytes(m_mpi, send);
}

std::vector<std::uint8_t> MpiBhSupportExchange::allgatherBytes(std::span<const std::uint8_t> local) {
  return m_mpi.allgatherBytesBounded(local);
}

RtBhAgnSourceBridge::RtBhAgnSourceBridge(const core::SimulationConfig& config, const core::UnitSystem& units,
                                         const parallel::MpiContext& mpi, std::array<double, 3> box, bool periodic)
    : m_config(config), m_units(units), m_mpi(mpi) {
  m_box.extent = box;
  m_box.periodic = periodic;
  const core::PhysicsConfig& p = config.physics;
  if (p.bh_engine.model == core::BhEngineModelConfig::kReferenceV1) {
    const double soft_kpc = config.numerics.gravity_softening_black_hole_kpc_comoving > 0.0
        ? config.numerics.gravity_softening_black_hole_kpc_comoving
        : config.numerics.gravity_softening_kpc_comoving;
    m_engine.emplace(physics::makeBlackHoleEngineParameters(p, units, kpcToCode(soft_kpc, units), m_box, 1.0e-20));
  }
  if (p.agn.model == core::AgnFeedbackModelConfig::kChannelsV1) m_agn.emplace(p.agn);
  if (p.rt.enabled) {
    radiation::RadiationRuntimeSettings rs;
    rs.config = p.rt;
    radiation::SpectralShape shape;
    switch (p.rt.source_shape) {
      case core::RtSourceShapeConfig::kSedTable:
        // Corrective pass 04 (A01-11): the group spectral authority (group
        // mean photon energies used by the photon-number/chemistry coupling)
        // is the SED of the configured source population: the AGN SED for
        // AGN sources, the stellar SED (physics.rt_stellar_sed_table_*, no
        // longer inert) for stellar sources. Both populations with sed_table
        // are refused at admission (one group definition cannot carry two
        // spectral shapes without photon-number transport, F02).
        if (p.rt.agn_sources) {
          m_agn_sed = std::make_unique<radiation::TabulatedSpectrum>(radiation::loadTabulatedSpectrum(
              p.rt.agn_sed_table_path, p.rt.agn_sed_table_sha256, "chui_agn_sed_table_v1"));
          shape.kind = radiation::SpectralShapeKind::kTable;
          shape.table = m_agn_sed.get();
        } else if (p.rt.stellar_sources) {
          m_stellar_sed = std::make_unique<radiation::TabulatedSpectrum>(radiation::loadTabulatedSpectrum(
              p.rt.stellar_sed_table_path, p.rt.stellar_sed_table_sha256, "chui_ssp_sed_table_v1"));
          shape.kind = radiation::SpectralShapeKind::kTable;
          shape.table = m_stellar_sed.get();
        } else {
          shape.kind = radiation::SpectralShapeKind::kFlat;  // no sources: shape only sets quadrature weights
        }
        break;
      case core::RtSourceShapeConfig::kBlackbodyReference:
        shape.kind = radiation::SpectralShapeKind::kBlackbody;
        shape.blackbody_temperature_k = p.rt.source_blackbody_temperature_k;
        break;
      case core::RtSourceShapeConfig::kPowerLawReference:
        shape.kind = radiation::SpectralShapeKind::kPowerLaw;
        shape.power_law_index = p.rt.source_power_law_index;
        break;
    }
    const std::string profile = core::rtSpectralProfileConfigToString(p.rt.spectral_profile);
    rs.spectrum = radiation::buildRadiationSpectralDefinition(profile, p.rt.spectrum_upper_edge_ev, shape);
    m_agn_group_fractions = radiation::radiationGroupLuminosityFractions(rs.spectrum, shape);
    if (p.rt.stellar_sources) {
      // F02: versioned SSP group luminosities; edges must equal the RT groups.
      m_stellar_table = std::make_unique<radiation::StellarLuminosityTable>(radiation::loadStellarLuminosityTable(
          p.rt.stellar_luminosity_table_path, p.rt.stellar_luminosity_table_sha256));
      radiation::requireMatchingGroupEdges(*m_stellar_table, rs.spectrum);
      m_background = std::make_unique<core::LambdaCdmBackground>(core::cosmologyBackgroundConfigFromSimulation(config));
    }
    const double c_code = core::constants::k_speed_of_light_si / units.velocity_si_per_code;
    rs.coupling.c_code = c_code;
    rs.coupling.c_hat_code = p.rt.c_fraction * c_code;
    const double mass_g = units.mass_si_per_code * 1.0e3;
    const double length_cm = units.length_si_per_code * 1.0e2;
    rs.coupling.kappa_absorption_code = p.rt.constant_absorption_cm2_g * mass_g / (length_cm * length_cm);
    rs.coupling.kappa_scattering_code = p.rt.constant_scattering_cm2_g * mass_g / (length_cm * length_cm);
    const double energy_density_si_per_code = units.mass_si_per_code * units.velocity_si_per_code *
        units.velocity_si_per_code / std::pow(units.length_si_per_code, 3.0);
    rs.coupling.radiation_constant_code = physics::k_radiation_constant_si / energy_density_si_per_code;
    rs.coupling.length_cm_per_code = length_cm;
    rs.coupling.energy_density_cgs_per_code = energy_density_si_per_code * 10.0;
    rs.coupling.time_s_per_code = units.timeSiPerCode();  // F02 photon-conserving rates
    rs.coupling.density_cgs_per_code = units.densityCodeToCgs(1.0);
    rs.coupling.relative_tolerance = p.rt.newton_relative_tolerance;
    rs.coupling.max_iterations = p.rt.newton_max_iterations;
    rs.transport.riemann = p.rt.riemann_solver;
    rs.transport.reconstruction = p.rt.reconstruction;
    rs.transport.boundary = p.rt.boundary;
    rs.transport.mpi = &mpi;  // F01 distributed halo/reflux (single rank: no-op)
    rs.transport.domain_extent_comoving = box;
    rs.transport.c_hat_code = rs.coupling.c_hat_code;
    // Pass 02 (A02): the runtime coupling is DERIVED from the validated
    // capability matrix (no fallthrough to kNone: every admitted RT run is
    // coupled; an unsupported pairing throws here as well as at admission).
    switch (core::rtMatterCouplingCapability(p.rt)) {
      case core::RtMatterCouplingCapability::kGreyThermalReference:
        if (!rs.spectrum.grey) throw std::logic_error("RT bridge: grey coupling selected for a non-grey spectrum");
        rs.coupling_model = radiation::RadiationCouplingModel::kGreyThermalReference;
        break;
      case core::RtMatterCouplingCapability::kPhotoionization:
        rs.coupling_model = radiation::RadiationCouplingModel::kPhotoionization;
        // Order C5: the radiation stage is the only H/He chemistry owner.
        rs.joint_recombination = true;
        break;
    }
    m_radiation.emplace(std::move(rs));
  }
}

std::uint64_t RtBhAgnSourceBridge::radiationPeakEstimateBytes(const core::SimulationState& state) const {
  if (!m_radiation.has_value()) return 0U;
  const std::uint32_t groups = static_cast<std::uint32_t>(m_radiation->settings().spectrum.groupCount());
  std::uint64_t cells = 0U;
  for (std::size_t patch = 0; patch < state.patches.size(); ++patch) {
    cells = core::checkedMemoryBytesAdd(cells, state.patches.cell_count[patch], "RT estimate cells");
  }
  const std::uint64_t values = core::checkedMemoryBytesMultiply(cells, groups, "RT estimate values");
  std::uint64_t bytes = radiation::radiationIntervalWorkspaceBytes(
      static_cast<std::size_t>(values), static_cast<std::size_t>(cells), m_radiation->settings().coupling_model, 0U,
      groups, state.patches.size());
  if (!state.radiation.initialized()) {
    bytes = core::checkedMemoryBytesAdd(bytes, radiation::radiationCanonicalBytes(cells, groups),
                                        "RT estimate canonical");
  }
  return bytes;
}

namespace {

struct FofGhost {
  std::uint64_t id = 0U;
  std::array<double, 3> position{};
  double mass = 0.0;
};

// Gas cell, star or black hole asking a rank for its nearest dark matter
// particle, and the answer.
struct FofNearQuery {
  std::array<double, 3> position{};
  double distance2 = 0.0;  // best so far
  std::uint64_t element = 0U;
};

struct FofNearReply {
  std::uint64_t element = 0U;
  double distance2 = 0.0;
  std::uint64_t id = 0U;     // the dark matter particle
  std::uint64_t label = 0U;  // its group
};

// One rank's share of a group.
struct FofPartial {
  std::uint64_t label = 0U;
  std::uint64_t dark_matter_count = 0U;
  double mass = 0.0;  // every assigned member
  double donor_density = -1.0;
  std::uint64_t donor_cell_id = 0U;
  std::array<double, 3> donor_position{};
  std::uint32_t source_rank = 0U;
  std::uint32_t has_black_hole = 0U;
};

// How many particles of one remembered seed core a group holds.
struct FofCoreHit {
  std::uint64_t label = 0U;
  std::uint64_t record = 0U;
  std::uint64_t count = 0U;
};

struct FofCoreRequest {
  std::uint64_t label = 0U;
  std::array<double, 3> seed_site{};
};

struct FofCoreMember {
  std::uint64_t label = 0U;
  double distance2 = 0.0;
  std::uint64_t id = 0U;
};

// Bucketed local dark matter positions for periodic nearest-particle searches.
class FofBuckets {
 public:
  FofBuckets(double box, std::size_t side) : m_width(box / static_cast<double>(side)), m_box(box), m_side(side) {}
  [[nodiscard]] double width() const { return m_width; }
  [[nodiscard]] std::size_t coordinate(double x) const {
    double w = std::fmod(x, m_box);
    if (w < 0.0) w += m_box;
    return std::min(m_side - 1U, static_cast<std::size_t>(w / m_width));
  }
  [[nodiscard]] std::size_t cell(const std::array<double, 3>& x) const {
    return (coordinate(x[2]) * m_side + coordinate(x[1])) * m_side + coordinate(x[0]);
  }
  // Calls visit(cell) for each bucket within `reach` of x until it returns true.
  template <typename Visit>
  void around(const std::array<double, 3>& x, std::size_t reach, Visit&& visit) const {
    const std::size_t span = std::min(2U * reach + 1U, m_side);
    const std::size_t shift = m_side - reach % m_side;
    for (std::size_t dz = 0; dz < span; ++dz) {
      const std::size_t z = (coordinate(x[2]) + shift + dz) % m_side;
      for (std::size_t dy = 0; dy < span; ++dy) {
        const std::size_t y = (coordinate(x[1]) + shift + dy) % m_side;
        for (std::size_t dx = 0; dx < span; ++dx) {
          if (visit((z * m_side + y) * m_side + (coordinate(x[0]) + shift + dx) % m_side)) return;
        }
      }
    }
  }

 private:
  double m_width;
  double m_box;
  std::size_t m_side;
};

// k-d tree over the local dark matter for nearest-particle searches. Its cost
// does not depend on how clustered the particles are. visit() is offered every
// particle that can be as near as `bound`, which the caller lowers as it goes,
// so the result is the exact minimum of the caller's own distance and tie rule.
class FofKdTree {
 public:
  FofKdTree(std::vector<std::array<double, 3>> positions, const physics::PeriodicBox& box) : m_box(box) {
    // Bounds are built from wrapped positions; the slack covers that rounding.
    m_entries.reserve(positions.size());
    for (std::uint32_t slot = 0; slot < positions.size(); ++slot) {
      m_entries.push_back(Entry{m_box.wrap(positions[slot]), slot});
    }
    for (std::size_t a = 0; a < 3; ++a) m_scale = std::max(m_scale, std::abs(m_box.extent[a]));
    if (!m_entries.empty()) {
      m_nodes.reserve(2U * (m_entries.size() / k_leaf + 1U));
      build(0U, static_cast<std::uint32_t>(m_entries.size()));
    }
  }

  template <typename Visit>
  void nearest(const std::array<double, 3>& x, const double& bound, Visit&& visit) const {
    if (m_nodes.empty()) return;
    const std::array<double, 3> at = m_box.wrap(x);
    const auto limit = [&] { return bound * (1.0 + 1.0e-9) + 1.0e-18 * m_scale * m_scale; };
    std::array<std::pair<double, std::uint32_t>, 128> stack;  // depth is below 2 * 32
    std::size_t top = 0U;
    stack[top++] = {distance2(m_nodes[0], at), 0U};
    while (top > 0U) {
      const auto [near, index] = stack[--top];
      if (near > limit()) continue;
      const Node& node = m_nodes[index];
      if (node.right == 0U) {
        for (std::uint32_t i = node.begin; i < node.end; ++i) visit(m_entries[i].slot);
        continue;
      }
      std::pair<double, std::uint32_t> first{distance2(m_nodes[index + 1U], at), index + 1U};
      std::pair<double, std::uint32_t> second{distance2(m_nodes[node.right], at), node.right};
      if (second.first < first.first) std::swap(first, second);
      stack[top++] = second;
      stack[top++] = first;  // the nearer child is visited first
    }
  }

 private:
  static constexpr std::uint32_t k_leaf = 8U;
  struct Entry {
    std::array<double, 3> position;
    std::uint32_t slot;
  };
  struct Node {
    std::array<double, 3> low;
    std::array<double, 3> high;
    std::uint32_t begin;
    std::uint32_t end;
    std::uint32_t right;  // 0: leaf; the left child follows its parent
  };

  std::uint32_t build(std::uint32_t begin, std::uint32_t end) {
    Node node{m_entries[begin].position, m_entries[begin].position, begin, end, 0U};
    for (std::uint32_t i = begin + 1U; i < end; ++i) {
      for (std::size_t a = 0; a < 3; ++a) {
        node.low[a] = std::min(node.low[a], m_entries[i].position[a]);
        node.high[a] = std::max(node.high[a], m_entries[i].position[a]);
      }
    }
    const auto index = static_cast<std::uint32_t>(m_nodes.size());
    m_nodes.push_back(node);
    if (end - begin <= k_leaf) return index;
    std::size_t axis = 0U;
    for (std::size_t a = 1; a < 3; ++a) {
      if (node.high[a] - node.low[a] > node.high[axis] - node.low[axis]) axis = a;
    }
    const std::uint32_t middle = begin + (end - begin) / 2U;
    std::nth_element(m_entries.begin() + begin, m_entries.begin() + middle, m_entries.begin() + end,
                     [axis](const Entry& l, const Entry& r) { return l.position[axis] < r.position[axis]; });
    build(begin, middle);
    const std::uint32_t right = build(middle, end);
    m_nodes[index].right = right;
    return index;
  }

  // Squared distance from a point to a node's bounds, minimum image if periodic.
  [[nodiscard]] double distance2(const Node& node, const std::array<double, 3>& at) const {
    double sum = 0.0;
    for (std::size_t a = 0; a < 3; ++a) {
      if (at[a] >= node.low[a] && at[a] <= node.high[a]) continue;
      double d = at[a] < node.low[a] ? node.low[a] - at[a] : at[a] - node.high[a];
      const double length = m_box.extent[a];
      if (m_box.periodic && length > 0.0) {
        d = std::min(d, at[a] < node.low[a] ? at[a] + length - node.high[a] : node.low[a] + length - at[a]);
        d = std::max(d, 0.0);
      }
      sum += d * d;
    }
    return sum;
  }

  physics::PeriodicBox m_box;
  double m_scale = 0.0;
  std::vector<Entry> m_entries;
  std::vector<Node> m_nodes;
};

}  // namespace

std::vector<physics::BhHaloSeedCandidate> RtBhAgnSourceBridge::haloSeedCandidates(
    const core::SimulationState& state, const RtBhAgnEpochInputs& in, physics::BhSupportExchange& exchange,
    std::vector<physics::BhSeedCoreRecord>& halo_cores) const {
  using physics::allgatherRecord;
  using physics::collectiveStage;
  using physics::exchangeRecords;
  const std::uint32_t rank = exchange.worldRank();
  const std::uint32_t world = exchange.worldSize();
  analysis::FofConfig fof;
  fof.linking_length_factor_mean_interparticle = m_config.analysis.halo_fof_linking_length_factor;
  fof.min_group_size = 1U;  // the global minimum is applied to the merged groups
  fof.include_gas = false;  // only dark matter links (b in mean dark matter spacings)
  fof.include_stars = false;
  const std::uint64_t min_group_size =
      static_cast<std::uint64_t>(std::max(m_config.analysis.halo_fof_min_group_size, 1));
  const auto positionOf = [&](std::uint32_t p) {
    return std::array<double, 3>{state.particles.position_x_comoving[p], state.particles.position_y_comoving[p],
                                 state.particles.position_z_comoving[p]};
  };
  std::vector<std::uint32_t> owned;     // dark matter rows: the linking particles
  std::vector<std::uint32_t> attached;  // star and black hole rows
  std::vector<std::uint32_t> gas;       // owned leaf cell rows
  core::MemoryReservation particle_lease;
  collectiveStage(exchange, "bh.seed.fof.local", [&] {
    if (state.particles.size() > std::numeric_limits<std::uint32_t>::max() ||
        state.cells.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("halo_fof: local element count exceeds uint32");
    }
    if (m_governor != nullptr) {
      // Index, label, group, bucket and view arrays of the owned elements.
      particle_lease = m_governor->reserve(
          core::MemoryClass::kPhaseResident,
          core::checkedMemoryBytesMultiply(core::checkedMemoryBytesAdd(state.particles.size(), state.cells.size(),
                                                                       "halo_fof elements"),
                                           160U, "halo_fof"),
          "bh.seed.halo_fof");
    }
    for (std::uint32_t p = 0; p < state.particles.size(); ++p) {
      if (state.particleOwningRank(p) != rank) continue;
      const auto species = static_cast<core::ParticleSpecies>(state.particleSpeciesTag(p));
      if (species == core::ParticleSpecies::kDarkMatter) {
        owned.push_back(p);
      } else if (species == core::ParticleSpecies::kBlackHole || species == core::ParticleSpecies::kStar) {
        attached.push_back(p);
      }  // gas particles mirror the cells; neutrinos and tracers are not members
    }
    // The seeding threshold is on the total group mass, so the catalogue's
    // analysis.halo_include_* choices do not apply here.
    const physics::BhOwnedLeafView leaves{in.owned_leaf_mask};
    for (std::uint32_t row = 0; row < state.cells.size(); ++row) {
      if (leaves.owned(row)) gas.push_back(row);
    }
  });
  std::uint64_t global_count = 0U;
  for (const std::uint64_t n : allgatherRecord(exchange, static_cast<std::uint64_t>(owned.size()))) global_count += n;
  if (global_count == 0U) return {};

  const double box = core::comovingMpcToCode(m_config, m_config.cosmology.box_size_mpc_comoving);
  double linking = 0.0;
  std::size_t buckets = 1U;
  collectiveStage(exchange, "bh.seed.fof.length", [&] {
    if (!std::isfinite(box) || box <= 0.0 || !(fof.linking_length_factor_mean_interparticle > 0.0)) {
      throw std::invalid_argument("halo_fof requires a positive box size and linking-length factor");
    }
    const double mean_spacing = box / std::cbrt(static_cast<double>(global_count));
    linking = fof.linking_length_factor_mean_interparticle * mean_spacing;
    // Bucket width >= linking length, so a partner is in the 27-neighbourhood.
    buckets = static_cast<std::size_t>(std::clamp(std::floor(box / linking), 1.0, 64.0));
  });
  fof.linking_length_comov_override = linking;
  const auto bucketOf = [&](double x) {
    double w = std::fmod(x, box);
    if (w < 0.0) w += box;
    return std::min(buckets - 1U, static_cast<std::size_t>(w / box * static_cast<double>(buckets)));
  };
  const std::size_t occupancy_bytes = (buckets * buckets * buckets + 7U) / 8U;
  std::vector<std::uint8_t> occupancy;
  collectiveStage(exchange, "bh.seed.fof.occupancy", [&] {
    occupancy.assign(occupancy_bytes, 0U);
    for (const std::uint32_t p : owned) {
      const auto x = positionOf(p);
      const std::size_t cell = (bucketOf(x[2]) * buckets + bucketOf(x[1])) * buckets + bucketOf(x[0]);
      occupancy[cell / 8U] |= static_cast<std::uint8_t>(1U << (cell % 8U));
    }
  });
  const std::vector<std::uint8_t> all_occupancy = exchange.allgatherBytes(occupancy);

  // Boundary particles: each goes to every rank that holds a particle within
  // one bucket of it.
  std::vector<std::vector<std::uint32_t>> sent(world);  // owned slots, per destination
  std::vector<std::vector<FofGhost>> ghost_send(world);
  collectiveStage(exchange, "bh.seed.fof.boundary", [&] {
    if (all_occupancy.size() != occupancy_bytes * world) throw std::runtime_error("halo_fof: occupancy size mismatch");
    std::array<std::size_t, 27> near{};
    for (std::uint32_t slot = 0; slot < owned.size(); ++slot) {
      const std::uint32_t p = owned[slot];
      const auto x = positionOf(p);
      const std::array<std::size_t, 3> c{bucketOf(x[0]), bucketOf(x[1]), bucketOf(x[2])};
      std::size_t k = 0U;
      for (std::size_t dz = 0; dz < 3U; ++dz) {
        for (std::size_t dy = 0; dy < 3U; ++dy) {
          for (std::size_t dx = 0; dx < 3U; ++dx) {
            near[k++] = (((c[2] + buckets + dz - 1U) % buckets) * buckets + (c[1] + buckets + dy - 1U) % buckets) *
                            buckets + (c[0] + buckets + dx - 1U) % buckets;
          }
        }
      }
      for (std::uint32_t r = 0; r < world; ++r) {
        if (r == rank) continue;
        const std::uint8_t* bits = all_occupancy.data() + r * occupancy_bytes;
        const bool wanted = std::any_of(near.begin(), near.end(), [&](std::size_t cell) {
          return (bits[cell / 8U] & (1U << (cell % 8U))) != 0U;
        });
        if (!wanted) continue;
        sent[r].push_back(slot);
        ghost_send[r].push_back(FofGhost{state.particle_sidecar.particle_id[p], x, state.particles.mass_code[p]});
      }
    }
  });
  const auto ghosts = exchangeRecords(exchange, "bh.seed.fof.ghosts", ghost_send);
  ghost_send.clear();

  // Local groups over owned (first) and ghost particles.
  std::vector<std::uint32_t> group;       // per view row
  std::vector<std::uint64_t> label;       // per view row
  std::vector<std::uint64_t> group_label;
  core::MemoryReservation ghost_lease;
  collectiveStage(exchange, "bh.seed.fof.groups", [&] {
    std::size_t total = owned.size();
    for (const auto& list : ghosts) total += list.size();
    if (m_governor != nullptr) {
      ghost_lease = m_governor->reserve(core::MemoryClass::kPhaseResident,
                                        core::checkedMemoryBytesMultiply(total, 120U, "halo_fof view"),
                                        "bh.seed.halo_fof.view");
    }
    std::vector<double> x, y, z, mass;
    std::vector<std::uint64_t> ids;
    for (auto* v : {&x, &y, &z, &mass}) v->reserve(total);
    ids.reserve(total);
    const auto add = [&](std::uint64_t id, const std::array<double, 3>& at, double m) {
      ids.push_back(id);
      x.push_back(at[0]);
      y.push_back(at[1]);
      z.push_back(at[2]);
      mass.push_back(m);
    };
    for (const std::uint32_t p : owned) {
      add(state.particle_sidecar.particle_id[p], positionOf(p), state.particles.mass_code[p]);
    }
    for (const auto& list : ghosts) {
      for (const FofGhost& g : list) add(g.id, g.position, g.mass);
    }
    const std::vector<double> zero(total, 0.0);
    analysis::HaloParticleView view;
    view.position_x_comoving = x;
    view.position_y_comoving = y;
    view.position_z_comoving = z;
    view.velocity_x_peculiar = zero;
    view.velocity_y_peculiar = zero;
    view.velocity_z_peculiar = zero;
    view.mass_code = mass;
    view.homogeneous_dmo_species = true;  // species were filtered above
    view.particle_id = ids;
    const analysis::HaloCatalog catalog =
        analysis::FofHaloFinder(fof).buildCatalogFromView(view, m_config, in.step_index, in.scale_factor_end);
    std::unordered_map<std::uint64_t, std::uint32_t> group_of;
    for (std::uint32_t g = 0; g < catalog.halos.size(); ++g) group_of.emplace(catalog.halos[g].halo_id, g);
    group.resize(total);
    for (std::size_t i = 0; i < total; ++i) group[i] = group_of.at(catalog.halo_id_by_particle[i]);
    label = std::move(ids);
    group_label.assign(catalog.halos.size(), std::numeric_limits<std::uint64_t>::max());
  });

  // Minimum particle ID over each connected group, across ranks.
  for (bool converged = false; !converged;) {
    bool changed = false;
    const auto lower = [&](std::uint64_t& target, std::uint64_t value) {
      if (value < target) {
        target = value;
        changed = true;
      }
    };
    std::vector<std::vector<std::uint64_t>> back(world);
    collectiveStage(exchange, "bh.seed.fof.label", [&] {
      for (std::size_t i = 0; i < label.size(); ++i) lower(group_label[group[i]], label[i]);
      for (std::size_t i = 0; i < label.size(); ++i) lower(label[i], group_label[group[i]]);
      std::size_t row = owned.size();
      for (std::uint32_t r = 0; r < world; ++r) {
        back[r].assign(label.begin() + static_cast<std::ptrdiff_t>(row),
                       label.begin() + static_cast<std::ptrdiff_t>(row + ghosts[r].size()));
        row += ghosts[r].size();
      }
    });
    const auto from_holders = exchangeRecords(exchange, "bh.seed.fof.label.back", back);
    std::vector<std::vector<std::uint64_t>> forward(world);
    collectiveStage(exchange, "bh.seed.fof.label.owner", [&] {
      for (std::uint32_t r = 0; r < world; ++r) {
        if (from_holders[r].size() != sent[r].size()) throw std::runtime_error("halo_fof: label count mismatch");
        for (std::size_t i = 0; i < sent[r].size(); ++i) lower(label[sent[r][i]], from_holders[r][i]);
      }
      for (std::uint32_t r = 0; r < world; ++r) {
        forward[r].reserve(sent[r].size());
        for (const std::uint32_t slot : sent[r]) forward[r].push_back(label[slot]);
      }
    });
    const auto from_owners = exchangeRecords(exchange, "bh.seed.fof.label.forward", forward);
    collectiveStage(exchange, "bh.seed.fof.label.ghost", [&] {
      std::size_t row = owned.size();
      for (std::uint32_t r = 0; r < world; ++r) {
        if (from_owners[r].size() != ghosts[r].size()) throw std::runtime_error("halo_fof: label count mismatch");
        for (const std::uint64_t value : from_owners[r]) lower(label[row++], value);
      }
    });
    converged = exchange.allAgree(!changed);
  }

  // Every gas cell, star and black hole joins the group of its nearest dark
  // matter particle (equal distances: the smaller particle ID).
  const std::size_t attached_count = attached.size() + gas.size();
  const auto elementPosition = [&](std::size_t i) {
    if (i < attached.size()) return positionOf(attached[i]);
    const std::uint32_t row = gas[i - attached.size()];
    return std::array<double, 3>{state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
                                 state.cells.center_z_comoving[row]};
  };
  const auto side = static_cast<std::size_t>(
      std::clamp(std::floor(std::cbrt(static_cast<double>(global_count))), 1.0, 64.0));
  constexpr double k_far = std::numeric_limits<double>::max();
  std::optional<FofBuckets> buckets_near;
  std::optional<FofKdTree> tree;
  core::MemoryReservation tree_lease;
  std::vector<std::uint8_t> dark_buckets;
  const std::size_t dark_bytes = (side * side * side + 7U) / 8U + 1U;  // last byte: any dark matter
  collectiveStage(exchange, "bh.seed.fof.attach.index", [&] {
    buckets_near.emplace(box, side);
    dark_buckets.assign(dark_bytes, 0U);
    if (m_governor != nullptr) {
      // Tree entries, nodes and the positions handed to the tree.
      tree_lease = m_governor->reserve(core::MemoryClass::kPhaseResident,
                                       core::checkedMemoryBytesMultiply(owned.size(), 80U, "halo_fof tree"),
                                       "bh.seed.halo_fof.tree");
    }
    std::vector<std::array<double, 3>> positions;
    positions.reserve(owned.size());
    for (std::uint32_t slot = 0; slot < owned.size(); ++slot) {
      const auto x = positionOf(owned[slot]);
      positions.push_back(x);
      const std::size_t cell = buckets_near->cell(x);
      dark_buckets[cell / 8U] |= static_cast<std::uint8_t>(1U << (cell % 8U));
    }
    dark_buckets.back() = owned.empty() ? 0U : 1U;
    tree.emplace(std::move(positions), m_box);
  });
  const std::vector<std::uint8_t> all_dark_buckets = exchange.allgatherBytes(dark_buckets);
  const auto squared = [&](const std::array<double, 3>& a, const std::array<double, 3>& b) {
    const auto d = m_box.delta(a, b);
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  };
  // Improves (distance2, id, label) with the local dark matter.
  const auto nearestLocal = [&](const std::array<double, 3>& x, FofNearReply& best) {
    tree->nearest(x, best.distance2, [&](std::uint32_t slot) {
      const std::uint32_t p = owned[slot];
      const double r2 = squared(x, positionOf(p));
      const std::uint64_t id = state.particle_sidecar.particle_id[p];
      if (r2 < best.distance2 || (r2 == best.distance2 && id < best.id)) {
        best.distance2 = r2;
        best.id = id;
        best.label = label[slot];
      }
    });
  };
  std::vector<FofNearReply> nearest(attached_count);
  std::vector<std::vector<FofNearQuery>> near_send(world);
  collectiveStage(exchange, "bh.seed.fof.attach.query", [&] {
    if (all_dark_buckets.size() != dark_bytes * world) throw std::runtime_error("halo_fof: bucket size mismatch");
    for (std::size_t i = 0; i < attached_count; ++i) {
      const auto x = elementPosition(i);
      FofNearReply& best = nearest[i];
      best = FofNearReply{i, k_far, std::numeric_limits<std::uint64_t>::max(), 0U};
      nearestLocal(x, best);
      std::size_t reach = side;
      if (best.distance2 < k_far) {
        reach = static_cast<std::size_t>(std::sqrt(best.distance2) / buckets_near->width()) + 1U;
      }
      for (std::uint32_t r = 0; r < world; ++r) {
        const std::uint8_t* bits = all_dark_buckets.data() + r * dark_bytes;
        if (r == rank || bits[dark_bytes - 1U] == 0U) continue;
        bool wanted = 2U * reach + 1U >= side;
        if (!wanted) {
          buckets_near->around(x, reach, [&](std::size_t cell) {
            wanted = (bits[cell / 8U] & (1U << (cell % 8U))) != 0U;
            return wanted;
          });
        }
        if (wanted) near_send[r].push_back(FofNearQuery{x, best.distance2, i});
      }
    }
  });
  const auto near_queries = exchangeRecords(exchange, "bh.seed.fof.attach.queries", near_send);
  near_send.clear();
  std::vector<std::vector<FofNearReply>> near_reply(world);
  collectiveStage(exchange, "bh.seed.fof.attach.evaluate", [&] {
    for (std::uint32_t r = 0; r < world; ++r) {
      for (const FofNearQuery& q : near_queries[r]) {
        FofNearReply best{q.element, q.distance2, std::numeric_limits<std::uint64_t>::max(), 0U};
        nearestLocal(q.position, best);
        if (best.id != std::numeric_limits<std::uint64_t>::max()) near_reply[r].push_back(best);
      }
    }
  });
  const auto near_answers = exchangeRecords(exchange, "bh.seed.fof.attach.replies", near_reply);

  // Each halo is summed on the rank label % world.
  std::map<std::uint64_t, FofPartial> local_partials;
  std::vector<std::vector<FofPartial>> partial_send(world);
  collectiveStage(exchange, "bh.seed.fof.partial", [&] {
    for (const auto& list : near_answers) {
      for (const FofNearReply& a : list) {
        FofNearReply& best = nearest.at(a.element);
        if (a.distance2 < best.distance2 || (a.distance2 == best.distance2 && a.id < best.id)) best = a;
      }
    }
    const auto at = [&](std::uint64_t group_key) -> FofPartial& {
      auto [it, inserted] = local_partials.try_emplace(group_key);
      if (inserted) {
        it->second.label = group_key;
        it->second.source_rank = rank;
      }
      return it->second;
    };
    for (std::uint32_t slot = 0; slot < owned.size(); ++slot) {
      FofPartial& h = at(label[slot]);
      h.mass += state.particles.mass_code[owned[slot]];
      ++h.dark_matter_count;
    }
    for (std::size_t i = 0; i < attached_count; ++i) {
      FofPartial& h = at(nearest[i].label);  // global_count > 0: always found
      if (i < attached.size()) {
        const std::uint32_t p = attached[i];
        h.mass += state.particles.mass_code[p];
        if (state.particleSpeciesTag(p) == static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole)) {
          h.has_black_hole = 1U;
        }
        continue;
      }
      const std::uint32_t row = gas[i - attached.size()];
      h.mass += state.cells.mass_code[row];
      // Donor: densest gas cell of the group (ties: lower cell ID).
      const double rho = state.gas_cells.density_code[row];
      const std::uint64_t id = state.gas_cells.gas_cell_id[row];
      if (rho > h.donor_density || (rho == h.donor_density && id < h.donor_cell_id)) {
        h.donor_density = rho;
        h.donor_cell_id = id;
        h.donor_position = elementPosition(i);
      }
    }
    for (const auto& [key, h] : local_partials) partial_send[key % world].push_back(h);
  });
  const auto partials = exchangeRecords(exchange, "bh.seed.fof.partials", partial_send);

  // Remembered seed cores: count how many of each are in each group. The
  // registry is the same on every rank.
  std::vector<physics::BhSeedCoreRecord> registry;
  std::vector<std::vector<FofCoreHit>> hit_send(world);
  collectiveStage(exchange, "bh.seed.fof.core.count", [&] {
    registry = physics::bhSeedCoreRecords(state);
    std::unordered_multimap<std::uint64_t, std::size_t> remembered;
    for (std::size_t r = 0; r < registry.size(); ++r) {
      for (const std::uint64_t id : registry[r].particle_ids) remembered.emplace(id, r);
    }
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> hits;
    for (std::uint32_t slot = 0; slot < owned.size() && !remembered.empty(); ++slot) {
      const auto range = remembered.equal_range(state.particle_sidecar.particle_id[owned[slot]]);
      for (auto it = range.first; it != range.second; ++it) ++hits[{label[slot], it->second}];
    }
    for (const auto& [key, count] : hits) {
      hit_send[key.first % world].push_back(FofCoreHit{key.first, key.second, count});
    }
  });
  const auto core_hits = exchangeRecords(exchange, "bh.seed.fof.core.hits", hit_send);

  struct Halo {
    FofPartial sum;
    physics::BhHaloSeedCandidate candidate;
    std::vector<std::uint32_t> sources;  // ranks holding dark matter of it
    std::vector<FofCoreMember> core;
  };
  std::map<std::uint64_t, Halo> halos;  // homed on this rank, by label
  std::vector<std::vector<FofCoreRequest>> request_send(world);
  const double retention = m_config.physics.bh_engine.seed_core_retention;
  const std::size_t core_size = m_config.physics.bh_engine.seed_core_particles;
  collectiveStage(exchange, "bh.seed.fof.halos", [&] {
    for (const auto& list : partials) {
      for (const FofPartial& part : list) {
        auto [it, inserted] = halos.try_emplace(part.label);
        Halo& h = it->second;
        if (part.dark_matter_count > 0U) h.sources.push_back(part.source_rank);
        if (inserted) {
          h.sum = part;
          h.candidate.owner_rank = part.source_rank;
          continue;
        }
        h.sum.mass += part.mass;
        h.sum.dark_matter_count += part.dark_matter_count;
        h.sum.has_black_hole |= part.has_black_hole;
        if (part.donor_density > h.sum.donor_density ||
            (part.donor_density == h.sum.donor_density && part.donor_cell_id < h.sum.donor_cell_id)) {
          h.sum.donor_density = part.donor_density;
          h.sum.donor_cell_id = part.donor_cell_id;
          h.sum.donor_position = part.donor_position;
          h.candidate.owner_rank = part.source_rank;
        }
      }
    }
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> held;  // (label, record)
    for (const auto& list : core_hits) {
      for (const FofCoreHit& hit : list) held[{hit.label, hit.record}] += hit.count;
    }
    for (auto it = halos.begin(); it != halos.end();) {
      Halo& h = it->second;
      if (h.sum.dark_matter_count < min_group_size) {
        it = halos.erase(it);
        continue;
      }
      h.candidate.halo_key = h.sum.label;
      h.candidate.halo_mass_code = h.sum.mass;
      h.candidate.center_stored = h.sum.donor_position;
      h.candidate.donor_gas_cell_id = h.sum.donor_cell_id;
      h.candidate.occupied = h.sum.has_black_hole != 0U;
      for (auto at = held.lower_bound({it->first, 0U}); at != held.end() && at->first.first == it->first; ++at) {
        const std::size_t size = registry.at(at->first.second).particle_ids.size();
        if (at->second >= physics::bhSeedCoreRequiredCount(size, retention)) h.candidate.occupied = true;
      }
      if (!h.candidate.occupied && h.sum.donor_density >= 0.0 &&
          h.sum.mass >= m_config.physics.bh_seed_halo_mass_threshold_code) {
        for (const std::uint32_t r : h.sources) {
          request_send[r].push_back(FofCoreRequest{it->first, h.sum.donor_position});
        }
      }
      ++it;
    }
  });
  const auto requests = exchangeRecords(exchange, "bh.seed.fof.core.requests", request_send);

  // Core of a halo that may seed: its dark matter particles nearest the
  // seeding site. Binding energies are not known here.
  std::vector<std::vector<FofCoreMember>> member_send(world);
  collectiveStage(exchange, "bh.seed.fof.core.select", [&] {
    std::map<std::uint64_t, std::pair<std::uint32_t, std::array<double, 3>>> wanted;  // label -> (home, site)
    for (std::uint32_t r = 0; r < world; ++r) {
      for (const FofCoreRequest& q : requests[r]) wanted.emplace(q.label, std::pair{r, q.seed_site});
    }
    std::map<std::uint64_t, std::vector<std::pair<double, std::uint64_t>>> members;
    for (std::uint32_t slot = 0; slot < owned.size() && !wanted.empty(); ++slot) {
      const auto it = wanted.find(label[slot]);
      if (it == wanted.end()) continue;
      members[label[slot]].emplace_back(squared(it->second.second, positionOf(owned[slot])),
                                        state.particle_sidecar.particle_id[owned[slot]]);
    }
    for (auto& [key, list] : members) {
      const std::size_t keep = std::min(core_size, list.size());
      std::partial_sort(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(keep), list.end());
      for (std::size_t i = 0; i < keep; ++i) {
        member_send[wanted.at(key).first].push_back(FofCoreMember{key, list[i].first, list[i].second});
      }
    }
  });
  const auto members = exchangeRecords(exchange, "bh.seed.fof.core.members", member_send);
  std::vector<std::uint8_t> core_bytes;
  std::vector<std::vector<physics::BhHaloSeedCandidate>> candidate_send(world);
  collectiveStage(exchange, "bh.seed.fof.core.merge", [&] {
    for (const auto& list : members) {
      for (const FofCoreMember& m : list) halos.at(m.label).core.push_back(m);
    }
    for (auto& [key, h] : halos) {
      (void)key;
      std::sort(h.core.begin(), h.core.end(), [](const FofCoreMember& a, const FofCoreMember& b) {
        return std::tie(a.distance2, a.id) < std::tie(b.distance2, b.id);
      });
      if (h.core.size() > core_size) h.core.resize(core_size);
      const std::size_t old = core_bytes.size();
      core_bytes.resize(old + h.core.size() * sizeof(FofCoreMember));
      if (!h.core.empty()) {
        std::memcpy(core_bytes.data() + old, h.core.data(), h.core.size() * sizeof(FofCoreMember));
      }
      candidate_send[h.candidate.owner_rank].push_back(h.candidate);
    }
  });
  const std::vector<std::uint8_t> all_cores = exchange.allgatherBytes(core_bytes);
  const auto received = exchangeRecords(exchange, "bh.seed.fof.candidates", candidate_send);
  return collectiveStage(exchange, "bh.seed.fof.collect", [&] {
    halo_cores.clear();
    for (std::size_t at = 0; at + sizeof(FofCoreMember) <= all_cores.size(); at += sizeof(FofCoreMember)) {
      FofCoreMember m;
      std::memcpy(&m, all_cores.data() + at, sizeof(FofCoreMember));
      if (halo_cores.empty() || halo_cores.back().halo_key != m.label) {
        halo_cores.push_back(physics::BhSeedCoreRecord{m.label, 0U, {}});
      }
      halo_cores.back().particle_ids.push_back(m.id);
    }
    std::vector<physics::BhHaloSeedCandidate> out;
    for (const auto& list : received) out.insert(out.end(), list.begin(), list.end());
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.halo_key < b.halo_key; });
    return out;
  });
}

RtBhAgnEpochReport RtBhAgnSourceBridge::executeDiscreteEpoch(core::SimulationState& state, const RtBhAgnEpochInputs& in) {
  RtBhAgnEpochReport report;
  std::unique_ptr<physics::BhSupportExchange> exchange;
  if (m_mpi.isEnabled() && m_mpi.worldSize() > 1) {
    auto distributed = std::make_unique<MpiBhSupportExchange>(m_mpi, state, in.owned_leaf_mask, m_box);
    distributed->setMemoryGovernor(m_governor);
    exchange = std::move(distributed);
  } else {
    exchange = std::make_unique<physics::LocalBhSupportExchange>();
  }
  const physics::ProperFrameContext frame = in.cosmological
      ? physics::ProperFrameContext::cosmological(m_units, in.scale_factor_end, in.hubble_end_si)
      : physics::ProperFrameContext::isolated(m_units);
  const double dt_proper = in.physical_seconds / m_units.timeSiPerCode();
  if (!(dt_proper > 0.0)) throw std::runtime_error("RT/BH/AGN epoch requires a positive physical interval");
  const physics::BhOwnedLeafView leaves{in.owned_leaf_mask};
  auto merge_rows = [&](const std::vector<std::uint32_t>& rows) {
    report.touched_gas_rows.insert(report.touched_gas_rows.end(), rows.begin(), rows.end());
  };
  if (m_engine.has_value()) {
    physics::BhIntervalContext ctx;
    ctx.frame = frame;
    ctx.time_begin_code = in.time_begin_code;
    ctx.time_end_code = in.time_end_code;
    ctx.dt_proper_code = dt_proper;
    ctx.interval_index = in.interval_index;
    ctx.leaves = leaves;
    ctx.particle_scheduler = in.particle_scheduler;
    ctx.memory_governor = m_governor;
    report.engine = m_engine->advanceInterval(state, ctx, *exchange);
    report.gas_mutated = report.gas_mutated || report.engine.gas_mutated;
    report.particle_mass_mutated = report.particle_mass_mutated || report.engine.particle_mass_mutated;
    merge_rows(report.engine.touched_gas_rows);
    report.removed_particle_ids = report.engine.removed_particle_ids;
    const core::BlackHoleEngineConfig& bh = m_config.physics.bh_engine;
    if (bh.seed_model != core::BhSeedModelConfig::kNone && bh.seed_cadence_steps > 0U &&
        in.step_index % bh.seed_cadence_steps == 0U) {
      // halo_fof_serial is the same provider, admitted on one rank only.
      if (bh.seed_model == core::BhSeedModelConfig::kHaloFofSerial && exchange->worldSize() > 1U) {
        throw std::runtime_error("halo_fof_serial seeding is a single-rank provider (use halo_fof)");
      }
      std::vector<physics::BhSeedCoreRecord> halo_cores;
      const auto candidates = haloSeedCandidates(state, in, *exchange, halo_cores);
      physics::BhSeedingParameters sp;
      sp.halo_mass_threshold_code = m_config.physics.bh_seed_halo_mass_threshold_code;
      sp.seed_mass_code = m_config.physics.bh_seed_mass_code;
      sp.event_scale_factor = in.scale_factor_end;  // A04: the committed epoch
      physics::LocalParticleIdRegistry local_registry;
      physics::ParticleIdPrecommit& ids = in.id_precommit != nullptr ? *in.id_precommit : local_registry;
      physics::PreparedHaloSeeding prepared =
          physics::prepareHaloSeeding(state, candidates, sp, in.step_index, in.interval_index, in.time_end_code, ids,
                                      *exchange, in.particle_scheduler, halo_cores);
      report.seeded_particles_scheduled = prepared.scheduler.has_value();
      physics::publishHaloSeeding(state, prepared, in.particle_scheduler);
      const physics::BhSeedingReport& seeds = prepared.report;
      report.seeded = seeds.seeded;
      report.seeded_particle_ids = seeds.seeded_particle_ids;
      merge_rows(seeds.touched_gas_rows);
      if (seeds.seeded > 0U) {
        report.gas_mutated = true;
        report.particle_mass_mutated = true;
      }
    }
  }
  if (m_agn.has_value()) {
    physics::AgnInjectionContext actx;
    actx.frame = frame;
    actx.time_end_code = in.time_end_code;
    actx.interval_index = in.interval_index;
    actx.leaves = leaves;
    actx.box = m_box;
    actx.memory_governor = m_governor;
    report.agn = m_agn->apply(state, actx, *exchange);
    report.gas_mutated = report.gas_mutated || report.agn.gas_mutated;
    report.particle_mass_mutated = true;
    merge_rows(report.agn.touched_gas_rows);
  }
  // Pass 02 (A10): rows whose specific internal energy the AGN commit changed
  // are refreshed through the single refresh contract (temperature rescaled
  // with u_new/u_before at fixed composition) before RT reads T/u.
  // Pass 03 (E02): the refresh is rank-local but is followed by collective
  // RT rounds, so its verdict is agreed by every rank (including ranks with
  // no touched rows) before the next collective. It refreshes derived
  // caches of an already committed AGN epoch; a failure is fatal on all
  // ranks (recover from the last checkpoint), never a stranded collective.
  if (in.thermodynamic_refresh != nullptr && m_radiation.has_value()) {
    physics::collectiveStage(*exchange, "rt.pre_refresh", [&] {
      if (report.agn.thermodynamic_touches.empty()) return;
      std::vector<hydro::GasThermodynamicTouch> touches;
      touches.reserve(report.agn.thermodynamic_touches.size());
      for (const physics::SourceTouchedRow& t : report.agn.thermodynamic_touches) {
        touches.push_back(hydro::GasThermodynamicTouch{.cell_row = t.row,
                                                       .internal_energy_before_code = t.internal_energy_before_code});
      }
      const hydro::GasThermodynamicRefreshReport refreshed =
          hydro::refreshGasThermodynamics(state, touches, *in.thermodynamic_refresh);
      report.thermodynamic_refreshed_rows = refreshed.refreshed_cells;
    });
  }
  if (m_radiation.has_value()) {
    const std::uint32_t rank = static_cast<std::uint32_t>(m_mpi.worldRank());
    const bool distributed = m_mpi.isEnabled() && m_mpi.worldSize() > 1;
    // Pass 02 (D02): collective PREPARE. Every rank-local step that can fail
    // (first allocation, record identity, SED/table consistency, governor
    // reservations, provider evaluation) runs inside a local try block whose
    // verdict is agreed by ALL ranks before the next collective; a local
    // failure therefore never strands a peer inside a collective, and no
    // donor (BH pending budget) is mutated before the RT commit succeeded.
    const auto agree = [&](const std::string& local_error, const char* phase) {
      const bool ok = local_error.empty();
      const bool all = distributed ? m_mpi.allreduceMaxUint64(ok ? 0U : 1U) == 0U : ok;
      if (!all) {
        throw std::runtime_error(std::string("RT/BH/AGN collective ") + phase + " refused on " +
                                 (ok ? std::string("a peer rank") : "this rank: " + local_error) +
                                 " (no radiation donor or moment state was mutated)");
      }
    };
    std::string local_error;
    radiation::RadiationIntervalInputs rin;
    std::optional<core::RadiationMomentSoa> staged_radiation;  // E02: published by move after agreement
    core::MemoryReservation staged_radiation_reservation;
    std::uint64_t staged_baseline_before = 0U;
    // Photochemistry remainder of an already initialized state that holds none
    // (version 1 checkpoint): admitted and staged like the moments.
    core::AlignedVector<double> staged_remainder;
    core::MemoryReservation remainder_reservation;
    const bool photochemistry =
        m_radiation->settings().coupling_model == radiation::RadiationCouplingModel::kPhotoionization;
    try {
      // A05-07: allocation keys on the RT identity, not on local emptiness: a
      // zero-work rank is initialized once (metadata, zero records) and keeps
      // that identity when it later receives or loses patches.
      if (!state.radiation.initialized()) {
        // Corrective pass 04 (A01-10): the canonical persistent moments are
        // admitted before allocation and handed to the process baseline.
        // Pass 03 (E02): built into a STAGED object; state.radiation is only
        // assigned (noexcept move) after every rank agreed.
        if (m_governor != nullptr) {
          std::uint64_t cells = 0U;
          for (std::size_t patch = 0; patch < state.patches.size(); ++patch) {
            cells = core::checkedMemoryBytesAdd(cells, state.patches.cell_count[patch], "RT cells");
          }
          const std::uint64_t values = core::checkedMemoryBytesMultiply(
              cells, m_radiation->settings().spectrum.groupCount(), "RT values");
          const std::uint64_t bytes = core::checkedMemoryBytesAdd(
              core::checkedMemoryBytesAdd(
                  core::checkedMemoryBytesMultiply(values, 4U * sizeof(double), "RT moments"),
                  core::checkedMemoryBytesMultiply(photochemistry ? cells : 0U,
                      core::RadiationMomentSoa::k_species_remainder_count * sizeof(double), "RT species remainder"),
                  "RT canonical state"),
              core::checkedMemoryBytesMultiply(state.patches.size(), sizeof(core::RadiationPatchRecord), "RT records"),
              "RT canonical state");
          staged_baseline_before = m_governor->snapshot().baseline_owned_bytes;
          staged_radiation_reservation = m_governor->reserve(core::MemoryClass::kCanonicalPersistent, bytes,
                                                             "radiation.canonical_moments");
          staged_radiation_reservation.commit();
        }
        staged_radiation = radiation::buildRadiationState(state, m_radiation->settings().spectrum,
                                                          m_config.physics.rt.c_fraction, in.scale_factor_begin, rank);
        staged_radiation->speed_of_light_code = m_radiation->settings().coupling.c_code;  // A05-08 cone mirror
        if (photochemistry) {
          staged_radiation->species_remainder_mass_code.assign(
              staged_radiation->energy_density_comoving.size() / staged_radiation->group_count *
                  core::RadiationMomentSoa::k_species_remainder_count, 0.0);
        }
        if (staged_radiation->spectral_definition_sha256 != m_radiation->settings().spectrum.sha256) {
          throw std::runtime_error("staged spectral definition hash differs from the configured RT spectrum");
        }
      } else {
        std::string reason;
        if (!radiation::radiationRecordsMatchPatches(state, rank, &reason)) {
          throw std::runtime_error("RT records no longer match the leaf patch tiling: " + reason +
                                   " (geometry identity incl. widths/generation; remap must run at the regrid "
                                   "transaction)");
        }
        if (state.radiation.spectral_definition_sha256 != m_radiation->settings().spectrum.sha256) {
          throw std::runtime_error("stored spectral definition hash differs from the configured RT spectrum");
        }
        if (state.radiation.speed_of_light_code != 0.0 &&
            state.radiation.speed_of_light_code != m_radiation->settings().coupling.c_code) {
          throw std::runtime_error("stored RT speed of light mirror differs from the configured c (refused; "
                                   "never silently re-scaled)");
        }
        if (photochemistry && state.radiation.species_remainder_mass_code.empty() &&
            !state.radiation.energy_density_comoving.empty()) {
          const std::size_t count = state.radiation.energy_density_comoving.size() / state.radiation.group_count *
              core::RadiationMomentSoa::k_species_remainder_count;
          if (m_governor != nullptr) {
            staged_baseline_before = m_governor->snapshot().baseline_owned_bytes;
            remainder_reservation = m_governor->reserve(core::MemoryClass::kCanonicalPersistent,
                core::checkedMemoryBytesMultiply(count, sizeof(double), "RT species remainder"),
                "radiation.species_remainder");
            remainder_reservation.commit();
          }
          staged_remainder.assign(count, 0.0);
        }
      }
      rin.dt_proper_code = dt_proper;
      rin.scale_factor_begin = in.scale_factor_begin;
      rin.scale_factor_end = in.scale_factor_end;
      rin.hubble_begin_code = in.hubble_begin_si * m_units.timeSiPerCode();
      rin.hubble_end_code = in.hubble_end_si * m_units.timeSiPerCode();
      rin.interval_index = in.interval_index;
      rin.frame_end = frame;
      if (m_uv_background != nullptr && m_radiation->settings().joint_recombination) {
        const double a_mid = 0.5 * (in.scale_factor_begin + in.scale_factor_end);
        rin.background = m_uv_background->ratesAtRedshift(in.cosmological ? std::max(0.0, 1.0 / a_mid - 1.0) : 0.0);
        rin.background_self_shielding = m_uv_self_shielding;
      }
    } catch (const std::exception& e) {
      local_error = e.what();
    }
    agree(local_error, "RT preparation");
    // Derived cone-mirror refresh (A05-08) after authorization only.
    if (state.radiation.initialized()) state.radiation.speed_of_light_code = m_radiation->settings().coupling.c_code;
    if (staged_radiation.has_value()) {
      // Authorized fresh initialization (vacuum moments), published by move.
      state.radiation = std::move(*staged_radiation);
      staged_radiation.reset();
      if (staged_radiation_reservation.valid()) {
        const std::uint64_t owned = core::checkedMemoryBytesAdd(
            core::checkedMemoryBytesMultiply(
                static_cast<std::uint64_t>(state.radiation.energy_density_comoving.capacity()) +
                    state.radiation.flux_x_comoving.capacity() + state.radiation.flux_y_comoving.capacity() +
                    state.radiation.flux_z_comoving.capacity(),
                sizeof(double), "RT moments") +
                core::checkedMemoryBytesMultiply(state.radiation.species_remainder_mass_code.capacity(),
                                                 sizeof(double), "RT species remainder"),
            core::checkedMemoryBytesMultiply(state.radiation.patches.capacity(), sizeof(core::RadiationPatchRecord),
                                             "RT records"),
            "RT canonical state");
        staged_radiation_reservation.reconcileBaselineOwnedAndRelease(
            core::checkedMemoryBytesAdd(staged_baseline_before, owned, "RT baseline"));
      }
    }

    if (!staged_remainder.empty()) {
      state.radiation.species_remainder_mass_code = std::move(staged_remainder);
      if (remainder_reservation.valid()) {
        remainder_reservation.reconcileBaselineOwnedAndRelease(core::checkedMemoryBytesAdd(
            staged_baseline_before,
            core::checkedMemoryBytesMultiply(state.radiation.species_remainder_mass_code.capacity(), sizeof(double),
                                             "RT species remainder"),
            "RT baseline"));
      }
    }

    // Source planning: collective routing rounds (every rank, every round).
    radiation::AgnRadiationSourcePlan agn_plan;
    radiation::StellarRoutingPlan stellar_plan;
    if (m_config.physics.rt.agn_sources) {
      agn_plan = radiation::planAgnRadiationSources(state, m_agn_group_fractions, frame, m_box, in.interval_index,
                                                    *exchange);
    }
    if (m_stellar_table != nullptr) {
      std::vector<radiation::StellarEmissionRequest> requests;
      local_error.clear();
      try {
        radiation::StellarSourceInputs sin;
        sin.background = m_background.get();
        sin.units = m_units;
        sin.scale_factor_begin = in.scale_factor_begin;
        sin.scale_factor_end = in.scale_factor_end;
        sin.dt_proper_code = dt_proper;
        report.stellar_sources = radiation::buildStellarEmissionRequests(
            state, *m_stellar_table, m_radiation->settings().spectrum, sin, requests);
      } catch (const std::exception& e) {
        local_error = e.what();
        requests.clear();
      }
      agree(local_error, "stellar emission evaluation");
      stellar_plan = radiation::planStellarRadiationSources(state, std::move(requests), m_box, *exchange);
      const std::uint64_t outside = distributed ? m_mpi.allreduceSumUint64(stellar_plan.outside_domain)
                                                : stellar_plan.outside_domain;
      if (outside != 0U) {
        throw std::runtime_error("RT stellar sources: " + std::to_string(outside) +
                                 " star(s) lie in no radiation leaf on any rank (outside the gas domain); refused");
      }
    }
    // D01: exact deposit capacity (recipient cells x positive groups, plus
    // located stars x groups) admitted before the list grows.
    core::MemoryReservation deposit_reservation;
    local_error.clear();
    try {
      const std::uint64_t count = core::checkedMemoryBytesAdd(agn_plan.local_deposit_count,
                                                              stellar_plan.local_deposit_count, "RT deposits");
      const std::uint64_t bytes =
          core::checkedMemoryBytesMultiply(count, sizeof(radiation::RadiationSourceDeposit), "RT deposit bytes");
      if (m_governor != nullptr && bytes > 0U) {
        deposit_reservation = m_governor->reserve(core::MemoryClass::kPhaseResident, bytes,
                                                  "radiation.source_deposits");
        deposit_reservation.commit();
      }
      rin.sources.reserve(static_cast<std::size_t>(count));
    } catch (const std::exception& e) {
      local_error = e.what();
    }
    agree(local_error, "RT source deposit reservation");
    if (m_config.physics.rt.agn_sources) {
      report.agn_sources = radiation::fillAgnRadiationSources(state, agn_plan, m_agn_group_fractions, frame, m_box,
                                                              dt_proper, *exchange, rin.sources);
    }
    if (m_stellar_table != nullptr) {
      radiation::fillStellarRadiationSources(state, stellar_plan, frame, m_box, dt_proper, *exchange, rin.sources);
    }
    // Pass 02 (R02/R03): in the combined RMHD profile the radiation-matter
    // exchange changes gas momentum and total energy at FIXED magnetic face
    // flux (CT owns B; no Lorentz force or magnetic work is added by RT). The
    // magnetic energy of this rank is captured before and must be bit-
    // identical after the RT commit; a difference is an authority violation.
    const bool rmhd = m_config.physics.rt.rmhd_coupling != core::RtRmhdCouplingConfig::kNone;
    double magnetic_energy_before = 0.0;
    if (rmhd) {
      for (std::size_t i = 0; i < state.magnetic_faces.patches.size(); ++i) {
        magnetic_energy_before += mhd::patchMagneticEnergy(state.magnetic_faces, i, in.scale_factor_end);
      }
    }
    // Pass 03 (E03): JOINT two-sided transaction. (1) The RT interval is
    // prepared collectively and returned as an unpublished candidate (its
    // global ledger already agreed); (2) the donor postimage (BH pending
    // budgets, cursors, event sequence, serialized sidecar, reserved bucket)
    // is prepared locally; (3) ONE collective vote authorizes both; (4) both
    // are published by noexcept operations with no allocation, validation or
    // collective in between. A failure at (1)-(3) on any rank leaves gas,
    // radiation, composition, BH budgets, cursors and event IDs unchanged on
    // every rank (no double emission on retry: the quote cursor is unchanged).
    radiation::RadiationIntervalCandidate rt_candidate = m_radiation->prepareInterval(state, rin);
    radiation::AgnRadiationReceiptStage receipt_stage;
    local_error.clear();
    try {
      physics::bhMaybeInjectCollectiveFault("rt.receipt.prepare", rank);
      receipt_stage = radiation::prepareAgnRadiationReceipts(state, agn_plan);
      if (!radiation::RadiationRuntime::candidateIsCurrent(state, rt_candidate)) {
        throw std::runtime_error("RT candidate is stale: geometry, radiation or gas changed since it was solved");
      }
      // RBA-F06: nothing may allocate after the vote, so the step's row list
      // is sized for the radiation rows here.
      report.touched_gas_rows.reserve(report.touched_gas_rows.size() + rt_candidate.report.touched_gas_rows.size());
    } catch (const std::exception& e) {
      local_error = e.what();
    }
    agree(local_error, "RT + AGN donor receipt authorization");
    radiation::RadiationRuntime::publishInterval(state, rt_candidate);
    radiation::publishAgnRadiationReceipts(state, receipt_stage);
    report.radiation = std::move(rt_candidate.report);
    report.agn_receipts = receipt_stage.report;
    if (rmhd) {
      // Post-publication invariant (fatal logic assertion, not a fallible
      // step of the transaction): publication never writes magnetic lanes.
      double magnetic_energy_after = 0.0;
      for (std::size_t i = 0; i < state.magnetic_faces.patches.size(); ++i) {
        magnetic_energy_after += mhd::patchMagneticEnergy(state.magnetic_faces, i, in.scale_factor_end);
      }
      if (magnetic_energy_after != magnetic_energy_before) {
        throw std::logic_error("RMHD: the radiation-matter exchange changed the magnetic energy (face flux is MHD "
                               "truth; fatal authority violation, recover from the last checkpoint)");
      }
      report.rmhd_magnetic_energy_comoving = magnetic_energy_after;
    }
    // Pass 04 v03 (A05-01): the photochemistry exchange of this interval was
    // applied to the composition lanes inside the RT commit (photons and
    // ionizations from the same numbers); no rate cache is published and the
    // smooth chemistry never receives transported photo-rates.
    merge_rows(report.radiation.touched_gas_rows);
    report.gas_mutated = report.gas_mutated || !report.radiation.touched_gas_rows.empty();
  }
  std::sort(report.touched_gas_rows.begin(), report.touched_gas_rows.end());
  report.touched_gas_rows.erase(std::unique(report.touched_gas_rows.begin(), report.touched_gas_rows.end()),
                                report.touched_gas_rows.end());
  return report;
}

}  // namespace cosmosim::workflows::internal

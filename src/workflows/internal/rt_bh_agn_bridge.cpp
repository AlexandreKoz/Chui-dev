#include "workflows/internal/rt_bh_agn_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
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

std::vector<physics::BhSupportQuery> MpiBhSupportExchange::routeQueries(std::span<const physics::BhSupportQuery> q) {
  // Pass 03 (E02): pack -> agree -> bounded all-to-all (itself count-agreed)
  // -> decode -> agree. A local failure in packing or decoding is agreed by
  // every rank before the next collective; no rank is stranded.
  const int world = m_mpi.worldSize();
  std::vector<std::vector<std::uint8_t>> send = physics::collectiveStage(*this, "support.route.pack", [&] {
    std::vector<std::vector<std::uint8_t>> out(static_cast<std::size_t>(world));
    for (const physics::BhSupportQuery& query : q) {
      for (int r = 0; r < world; ++r) {
        if (sphereIntersectsRank(query, r)) appendRecord(out[static_cast<std::size_t>(r)], query);
      }
    }
    return out;
  });
  const auto received = parallel::exchangeBoundedAlltoallBytes(m_mpi, send);
  send.clear();
  send.shrink_to_fit();  // release the packed copies before decoding (E08 peak)
  return physics::collectiveStage(*this, "support.route.decode", [&] {
    std::size_t total = 0U;
    for (const auto& bytes : received) {
      if (bytes.size() % sizeof(physics::BhSupportQuery) != 0U) {
        throw std::runtime_error("BH support exchange: truncated query payload");
      }
      total += bytes.size() / sizeof(physics::BhSupportQuery);
    }
    std::vector<physics::BhSupportQuery> routed;
    routed.reserve(total);
    for (const auto& bytes : received) {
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
  std::vector<std::vector<std::uint8_t>> send = physics::collectiveStage(*this, "support.reply.pack", [&] {
    if (r.size() != m_last_routed.size()) {
      throw std::logic_error("BH support exchange: reply count differs from the routed query count");
    }
    std::vector<std::vector<std::uint8_t>> out(static_cast<std::size_t>(m_mpi.worldSize()));
    for (std::size_t i = 0; i < r.size(); ++i) appendRecord(out[m_last_routed[i].origin_rank], r[i]);
    return out;
  });
  const auto received = parallel::exchangeBoundedAlltoallBytes(m_mpi, send);
  send.clear();
  send.shrink_to_fit();
  m_last_routed.clear();
  return physics::collectiveStage(*this, "support.reply.decode", [&] {
    std::size_t total = 0U;
    for (const auto& bytes : received) {
      if (bytes.size() % sizeof(physics::BhSupportReply) != 0U) {
        throw std::runtime_error("BH support exchange: truncated reply payload");
      }
      total += bytes.size() / sizeof(physics::BhSupportReply);
    }
    std::vector<physics::BhSupportReply> out;
    out.reserve(total);
    for (const auto& bytes : received) {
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

std::vector<physics::BhHaloSeedCandidate> RtBhAgnSourceBridge::serialHaloCandidates(const core::SimulationState& state,
                                                                                   const RtBhAgnEpochInputs& in) const {
  if (m_mpi.isEnabled() && m_mpi.worldSize() > 1) {
    throw std::runtime_error("halo_fof_serial seeding is a single-rank provider (distributed seeding FAIL_CLOSED)");
  }
  analysis::FofConfig fof;
  fof.linking_length_factor_mean_interparticle = m_config.analysis.halo_fof_linking_length_factor;
  fof.min_group_size = static_cast<std::uint64_t>(std::max(m_config.analysis.halo_fof_min_group_size, 1));
  fof.include_gas = m_config.analysis.halo_include_gas;
  fof.include_stars = m_config.analysis.halo_include_stars;
  fof.include_black_holes = true;  // occupancy needs BH membership
  const analysis::FofHaloFinder finder(fof);
  const analysis::HaloCatalog catalog = finder.buildCatalog(state, m_config, in.step_index, in.scale_factor_end);
  std::unordered_map<std::uint64_t, std::size_t> index;
  std::vector<physics::BhHaloSeedCandidate> out;
  std::vector<double> radius2;
  for (const analysis::HaloCatalogEntry& h : catalog.halos) {
    physics::BhHaloSeedCandidate c;
    c.halo_key = h.min_particle_id;
    c.halo_mass_code = h.total_mass_code;
    c.center_stored = h.center_of_mass_comov;
    index[h.halo_id] = out.size();
    out.push_back(c);
    radius2.push_back(0.0);
  }
  for (std::size_t pi = 0; pi < catalog.halo_id_by_particle.size() && pi < state.particles.size(); ++pi) {
    const auto it = index.find(catalog.halo_id_by_particle[pi]);
    if (it == index.end()) continue;
    physics::BhHaloSeedCandidate& c = out[it->second];
    if (state.particleSpeciesTag(pi) == static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole)) c.occupied = true;
    const auto d = m_box.delta(c.center_stored, {state.particles.position_x_comoving[pi],
                                                  state.particles.position_y_comoving[pi],
                                                  state.particles.position_z_comoving[pi]});
    radius2[it->second] = std::max(radius2[it->second], d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  }
  // Donor: densest owned leaf gas cell within the member radius (ties: lower id).
  std::vector<physics::BhSupportQuery> queries(out.size());
  for (std::size_t i = 0; i < out.size(); ++i) {
    queries[i].position_stored = out[i].center_stored;
    queries[i].support_radius_stored = std::sqrt(radius2[i]);
    queries[i].query_index = i;
  }
  std::vector<double> best(out.size(), -1.0);
  if (!queries.empty()) {
    const physics::BhProximityFilter filter(queries, m_box);
    const physics::BhOwnedLeafView leaves{in.owned_leaf_mask};
    std::vector<std::uint32_t> hits;
    for (std::size_t row = 0; row < state.cells.size(); ++row) {
      if (!leaves.owned(row)) continue;
      filter.matches({state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
                      state.cells.center_z_comoving[row]}, hits);
      for (const std::uint32_t qi : hits) {
        const double rho = state.gas_cells.density_code[row];
        const std::uint64_t id = state.gas_cells.gas_cell_id[row];
        if (rho > best[qi] || (rho == best[qi] && id < out[qi].donor_gas_cell_id)) {
          best[qi] = rho;
          out[qi].donor_gas_cell_id = id;
        }
      }
    }
  }
  return out;
}

RtBhAgnEpochReport RtBhAgnSourceBridge::executeDiscreteEpoch(core::SimulationState& state, const RtBhAgnEpochInputs& in) {
  RtBhAgnEpochReport report;
  std::unique_ptr<physics::BhSupportExchange> exchange;
  if (m_mpi.isEnabled() && m_mpi.worldSize() > 1) {
    exchange = std::make_unique<MpiBhSupportExchange>(m_mpi, state, in.owned_leaf_mask, m_box);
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
    report.engine = m_engine->advanceInterval(state, ctx, *exchange);
    report.gas_mutated = report.gas_mutated || report.engine.gas_mutated;
    report.particle_mass_mutated = report.particle_mass_mutated || report.engine.particle_mass_mutated;
    merge_rows(report.engine.touched_gas_rows);
    report.removed_particle_ids = report.engine.removed_particle_ids;
    const core::BlackHoleEngineConfig& bh = m_config.physics.bh_engine;
    if (bh.seed_model == core::BhSeedModelConfig::kHaloFofSerial && bh.seed_cadence_steps > 0U &&
        in.step_index % bh.seed_cadence_steps == 0U) {
      const auto candidates = serialHaloCandidates(state, in);
      physics::BhSeedingParameters sp;
      sp.halo_mass_threshold_code = m_config.physics.bh_seed_halo_mass_threshold_code;
      sp.seed_mass_code = m_config.physics.bh_seed_mass_code;
      sp.event_scale_factor = in.scale_factor_end;  // A04: the committed epoch
      physics::LocalParticleIdRegistry local_registry;
      physics::ParticleIdPrecommit& ids = in.id_precommit != nullptr ? *in.id_precommit : local_registry;
      const physics::BhSeedingReport seeds =
          physics::applyHaloSeeding(state, candidates, sp, in.step_index, in.interval_index, in.time_end_code, ids);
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

#include "cosmosim/radiation/radiation_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/source_transaction.hpp"
#include "cosmosim/radiation/radiation_closure.hpp"
#include "cosmosim/radiation/radiation_cosmology.hpp"

namespace cosmosim::radiation {
namespace {

[[nodiscard]] std::vector<std::uint32_t> ownedLeafPatches(const core::SimulationState& state, std::uint32_t rank) {
  std::vector<std::uint64_t> parents;
  parents.reserve(state.patches.size());
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (state.patches.parent_patch_id[p] != 0U) parents.push_back(state.patches.parent_patch_id[p]);
  }
  std::sort(parents.begin(), parents.end());
  std::vector<std::uint32_t> leaves;
  for (std::size_t p = 0; p < state.patches.size(); ++p) {
    if (std::binary_search(parents.begin(), parents.end(), state.patches.patch_id[p])) continue;  // covered parent
    if (state.patches.owning_rank.size() == state.patches.size() && state.patches.owning_rank[p] != rank) continue;
    leaves.push_back(static_cast<std::uint32_t>(p));
  }
  return leaves;
}

[[nodiscard]] core::RadiationPatchRecord recordFor(const core::SimulationState& state, std::uint32_t p) {
  core::RadiationPatchRecord r;
  r.patch_id = state.patches.patch_id[p];
  r.geometry_generation = state.patches.morton_key[p];
  r.level = state.patches.level[p];
  r.nx = state.patches.cell_dim_x[p];
  r.ny = state.patches.cell_dim_y[p];
  r.nz = state.patches.cell_dim_z[p];
  r.origin_x_comoving = state.patches.origin_x_comoving[p];
  r.origin_y_comoving = state.patches.origin_y_comoving[p];
  r.origin_z_comoving = state.patches.origin_z_comoving[p];
  if (r.nx == 0U || r.ny == 0U || r.nz == 0U) {
    throw std::runtime_error("radiation: leaf patch without explicit geometry (production RT needs patch lanes)");
  }
  r.cell_width_x_comoving = state.patches.extent_x_comoving[p] / r.nx;
  r.cell_width_y_comoving = state.patches.extent_y_comoving[p] / r.ny;
  r.cell_width_z_comoving = state.patches.extent_z_comoving[p] / r.nz;
  if (static_cast<std::uint64_t>(r.nx) * r.ny * r.nz != state.patches.cell_count[p]) {
    throw std::runtime_error("radiation: patch cell_count disagrees with its dimensions");
  }
  return r;
}

struct GasWork {
  std::vector<std::uint32_t> row;   // per record cell (flattened like one group of the lanes)
  std::vector<double> density;      // proper code
  std::vector<double> tpu;          // K per code specific energy
  std::vector<double> etot;         // proper code energy density
  std::vector<double> px, py, pz;   // proper code momentum density
  // Continuation (F02): absorbed photons [cm^-3] and photoheating
  // [erg cm^-3] per absorber (HI, HeI, HeII), staged with the gas lanes.
  std::array<std::vector<double>, 3> photons;
  std::array<std::vector<double>, 3> heat;
};

}  // namespace

std::uint64_t radiationCanonicalBytes(std::uint64_t cells, std::uint32_t groups) {
  return 4ULL * groups * 8ULL * cells;
}

void allocateRadiationState(core::SimulationState& state, const RadiationSpectralDefinition& sp, double c_hat_over_c,
                            double a, std::uint32_t rank) {
  core::RadiationMomentSoa rad;
  rad.spectral_profile = sp.profile;
  rad.spectral_definition_sha256 = sp.sha256;
  rad.group_count = static_cast<std::uint32_t>(sp.groupCount());
  rad.group_edges_ev = sp.edges_ev;
  rad.c_hat_over_c = c_hat_over_c;
  rad.scale_factor = a;
  std::uint64_t offset = 0U;
  for (const std::uint32_t p : ownedLeafPatches(state, rank)) {
    core::RadiationPatchRecord r = recordFor(state, p);
    r.value_offset = offset;
    offset += static_cast<std::uint64_t>(r.nx) * r.ny * r.nz * rad.group_count;
    rad.patches.push_back(r);
  }
  rad.energy_density_comoving.assign(offset, 0.0);
  rad.flux_x_comoving.assign(offset, 0.0);
  rad.flux_y_comoving.assign(offset, 0.0);
  rad.flux_z_comoving.assign(offset, 0.0);
  if (!rad.isConsistent()) throw std::logic_error("allocateRadiationState produced an inconsistent state");
  state.radiation = std::move(rad);
}

void remapRadiationAfterRegrid(core::SimulationState& state, std::uint32_t rank, core::MemoryGovernor* governor) {
  // Continuation (F03): conservative geometric remap of the M1 moments onto
  // the regridded leaf tiling. For every new cell the moments are the exact
  // volume average of the overlapping old cells (old records are disjoint
  // leaves): for ratio-2 refinement this copies the parent density into its
  // children, for derefinement it averages the eight children. Hence
  //   sum_cells E V and sum_cells F V are conserved exactly (to roundoff),
  //   and realizability |F| <= c E is preserved (convex combination);
  // the reconstruction is first order (piecewise constant, declared).
  core::RadiationMomentSoa& old = state.radiation;
  if (old.empty()) return;
  if (!old.isConsistent()) throw std::runtime_error("remapRadiationAfterRegrid: inconsistent radiation state");
  core::RadiationMomentSoa out;
  out.contract = old.contract;
  out.spectral_profile = old.spectral_profile;
  out.spectral_definition_sha256 = old.spectral_definition_sha256;
  out.group_count = old.group_count;
  out.group_edges_ev = old.group_edges_ev;
  out.c_hat_over_c = old.c_hat_over_c;
  out.scale_factor = old.scale_factor;
  const std::uint32_t ng = old.group_count;
  std::uint64_t offset = 0U;
  const std::vector<std::uint32_t> leaves = ownedLeafPatches(state, rank);
  for (const std::uint32_t p : leaves) {
    core::RadiationPatchRecord r = recordFor(state, p);
    r.value_offset = offset;
    offset += static_cast<std::uint64_t>(r.nx) * r.ny * r.nz * ng;
    out.patches.push_back(r);
  }
  core::MemoryReservation reservation;
  std::uint64_t baseline_before = 0U;
  if (governor != nullptr) {
    baseline_before = governor->snapshot().baseline_owned_bytes;
    reservation = governor->reserve(core::MemoryClass::kCanonicalPersistent,
                                    core::checkedMemoryBytesMultiply(offset, 4U * sizeof(double), "RT regrid lanes"),
                                    "radiation.regrid_moments");
    reservation.commit();
  }
  out.energy_density_comoving.assign(offset, 0.0);
  out.flux_x_comoving.assign(offset, 0.0);
  out.flux_y_comoving.assign(offset, 0.0);
  out.flux_z_comoving.assign(offset, 0.0);
  const auto lo = [](const core::RadiationPatchRecord& r, int d) {
    return d == 0 ? r.origin_x_comoving : (d == 1 ? r.origin_y_comoving : r.origin_z_comoving);
  };
  const auto w = [](const core::RadiationPatchRecord& r, int d) {
    return d == 0 ? r.cell_width_x_comoving : (d == 1 ? r.cell_width_y_comoving : r.cell_width_z_comoving);
  };
  const auto n = [](const core::RadiationPatchRecord& r, int d) { return d == 0 ? r.nx : (d == 1 ? r.ny : r.nz); };
  for (const core::RadiationPatchRecord& nr : out.patches) {
    const std::size_t ncells = static_cast<std::size_t>(nr.nx) * nr.ny * nr.nz;
    std::vector<double> covered(ncells, 0.0);  // overlap volume per new cell (must equal the cell volume)
    const double new_volume = w(nr, 0) * w(nr, 1) * w(nr, 2);
    for (const core::RadiationPatchRecord& orr : old.patches) {
      bool overlaps = true;
      for (int d = 0; d < 3 && overlaps; ++d) {
        overlaps = lo(orr, d) < lo(nr, d) + w(nr, d) * n(nr, d) && lo(nr, d) < lo(orr, d) + w(orr, d) * n(orr, d);
      }
      if (!overlaps) continue;
      const std::size_t onc = static_cast<std::size_t>(orr.nx) * orr.ny * orr.nz;
      for (std::uint32_t k = 0; k < nr.nz; ++k) {
        for (std::uint32_t j = 0; j < nr.ny; ++j) {
          for (std::uint32_t i = 0; i < nr.nx; ++i) {
            const std::array<std::uint32_t, 3> ijk{i, j, k};
            std::array<std::uint32_t, 3> o_lo{};
            std::array<std::uint32_t, 3> o_hi{};
            bool inside = true;
            for (int d = 0; d < 3 && inside; ++d) {
              const double a0 = lo(nr, d) + ijk[d] * w(nr, d);
              const double a1 = a0 + w(nr, d);
              const double t0 = (a0 - lo(orr, d)) / w(orr, d);
              const double t1 = (a1 - lo(orr, d)) / w(orr, d);
              const double first = std::max(0.0, std::floor(t0 + 1.0e-9));
              const double last = std::min(static_cast<double>(n(orr, d)) - 1.0, std::ceil(t1 - 1.0e-9) - 1.0);
              inside = last >= first;
              o_lo[d] = static_cast<std::uint32_t>(first);
              o_hi[d] = static_cast<std::uint32_t>(std::max(first, last));
            }
            if (!inside) continue;
            const std::size_t nc = i + static_cast<std::size_t>(nr.nx) * (j + static_cast<std::size_t>(nr.ny) * k);
            for (std::uint32_t ok = o_lo[2]; ok <= o_hi[2]; ++ok) {
              for (std::uint32_t oj = o_lo[1]; oj <= o_hi[1]; ++oj) {
                for (std::uint32_t oi = o_lo[0]; oi <= o_hi[0]; ++oi) {
                  const std::array<std::uint32_t, 3> o{oi, oj, ok};
                  double overlap = 1.0;
                  for (int d = 0; d < 3; ++d) {
                    const double a0 = std::max(lo(nr, d) + ijk[d] * w(nr, d), lo(orr, d) + o[d] * w(orr, d));
                    const double a1 = std::min(lo(nr, d) + (ijk[d] + 1) * w(nr, d), lo(orr, d) + (o[d] + 1) * w(orr, d));
                    overlap *= std::max(0.0, a1 - a0);
                  }
                  if (!(overlap > 0.0)) continue;
                  covered[nc] += overlap;
                  const double weight = overlap / new_volume;
                  const std::size_t oc = oi + static_cast<std::size_t>(orr.nx) * (oj + static_cast<std::size_t>(orr.ny) * ok);
                  for (std::uint32_t g = 0; g < ng; ++g) {
                    const std::size_t src = orr.value_offset + static_cast<std::size_t>(g) * onc + oc;
                    const std::size_t dst = nr.value_offset + static_cast<std::size_t>(g) * ncells + nc;
                    out.energy_density_comoving[dst] += weight * old.energy_density_comoving[src];
                    out.flux_x_comoving[dst] += weight * old.flux_x_comoving[src];
                    out.flux_y_comoving[dst] += weight * old.flux_y_comoving[src];
                    out.flux_z_comoving[dst] += weight * old.flux_z_comoving[src];
                  }
                }
              }
            }
          }
        }
      }
    }
    for (std::size_t c = 0; c < ncells; ++c) {
      if (std::abs(covered[c] - new_volume) > 1.0e-9 * new_volume) {
        throw std::runtime_error(
            "remapRadiationAfterRegrid: a new leaf cell is not exactly covered by old radiation records "
            "(regrid across rank ownership without radiation migration?)");
      }
    }
  }
  if (!out.isConsistent()) throw std::logic_error("remapRadiationAfterRegrid produced an inconsistent state");
  const std::uint64_t old_owned = core::checkedMemoryBytesMultiply(
      static_cast<std::uint64_t>(old.energy_density_comoving.capacity()) + old.flux_x_comoving.capacity() +
          old.flux_y_comoving.capacity() + old.flux_z_comoving.capacity(),
      sizeof(double), "RT old lanes");
  state.radiation = std::move(out);
  if (reservation.valid()) {
    const std::uint64_t new_owned = core::checkedMemoryBytesMultiply(
        static_cast<std::uint64_t>(state.radiation.energy_density_comoving.capacity()) +
            state.radiation.flux_x_comoving.capacity() + state.radiation.flux_y_comoving.capacity() +
            state.radiation.flux_z_comoving.capacity(),
        sizeof(double), "RT new lanes");
    const std::uint64_t base = baseline_before >= old_owned ? baseline_before - old_owned : 0U;
    reservation.reconcileBaselineOwnedAndRelease(core::checkedMemoryBytesAdd(base, new_owned, "RT regrid baseline"));
  }
}

bool radiationRecordsMatchPatches(const core::SimulationState& state, std::uint32_t rank, std::string* reason) {
  const std::vector<std::uint32_t> leaves = ownedLeafPatches(state, rank);
  if (leaves.size() != state.radiation.patches.size()) {
    if (reason != nullptr) *reason = "leaf patch count changed (regrid/migration without radiation transfer)";
    return false;
  }
  // Continuation (F03/I03): records are matched by patch identity (patch
  // migration appends inbound records; order carries no meaning because the
  // runtime addresses records through value_offset and patch_id).
  std::unordered_map<std::uint64_t, std::size_t> by_id;
  for (std::size_t i = 0; i < state.radiation.patches.size(); ++i) {
    if (!by_id.emplace(state.radiation.patches[i].patch_id, i).second) {
      if (reason != nullptr) *reason = "duplicate radiation record";
      return false;
    }
  }
  for (std::size_t i = 0; i < leaves.size(); ++i) {
    const core::RadiationPatchRecord expected = recordFor(state, leaves[i]);
    const auto found = by_id.find(expected.patch_id);
    if (found == by_id.end()) {
      if (reason != nullptr) *reason = "leaf patch " + std::to_string(expected.patch_id) + " has no radiation record";
      return false;
    }
    const core::RadiationPatchRecord& got = state.radiation.patches[found->second];
    if (expected.patch_id != got.patch_id || expected.nx != got.nx || expected.ny != got.ny || expected.nz != got.nz ||
        expected.level != got.level || expected.origin_x_comoving != got.origin_x_comoving ||
        expected.origin_y_comoving != got.origin_y_comoving || expected.origin_z_comoving != got.origin_z_comoving) {
      if (reason != nullptr) *reason = "radiation record does not match leaf patch " + std::to_string(expected.patch_id);
      return false;
    }
  }
  return true;
}

RadiationRuntime::RadiationRuntime(RadiationRuntimeSettings settings) : m_settings(std::move(settings)) {
  if (m_settings.spectrum.groupCount() == 0U) throw std::invalid_argument("RadiationRuntime: no radiation groups");
  if (!(m_settings.coupling.c_code > 0.0) || !(m_settings.coupling.c_hat_code > 0.0) ||
      m_settings.coupling.c_hat_code > m_settings.coupling.c_code * (1.0 + 1.0e-15)) {
    throw std::invalid_argument("RadiationRuntime: requires 0 < c_hat <= c");
  }
  if (m_settings.coupling_model == RadiationCouplingModel::kGreyThermalReference && !m_settings.spectrum.grey) {
    throw std::invalid_argument("RadiationRuntime: grey thermal coupling requires the grey profile");
  }
}

RadiationIntervalReport RadiationRuntime::advanceInterval(core::SimulationState& state,
                                                          const RadiationIntervalInputs& in) const {
  RadiationIntervalReport report;
  core::RadiationMomentSoa& rad = state.radiation;
  if (!rad.isConsistent() || rad.group_count != m_settings.spectrum.groupCount()) {
    throw std::runtime_error("RadiationRuntime: canonical radiation state is inconsistent with the spectrum");
  }
  if (rad.spectral_definition_sha256 != m_settings.spectrum.sha256) {
    throw std::runtime_error("RadiationRuntime: stored spectral definition hash differs from the configured one");
  }
  if (!(in.dt_proper_code > 0.0)) throw std::invalid_argument("RadiationRuntime: dt must be > 0");
  const double c = m_settings.coupling.c_code;
  const double ch = m_settings.coupling.c_hat_code;
  const std::uint32_t ng = rad.group_count;
  const std::size_t nvalues = rad.energy_density_comoving.size();
  // F01 / corrective pass 04 (A01-10): the topology (ghost slabs, bucket
  // index, coarse/fine keys), the interval work copies, the source lane, the
  // record offsets and the per-cell group scratch are ALL admitted before the
  // first of them is allocated.
  core::MemoryReservation workspace_reservation;
  if (m_settings.governor != nullptr) {
    std::size_t record_cells = 0;
    for (const core::RadiationPatchRecord& record : rad.patches) {
      record_cells += static_cast<std::size_t>(record.nx) * record.ny * record.nz;
    }
    const std::uint64_t work = radiationIntervalWorkspaceBytes(
        nvalues, record_cells, m_settings.coupling_model != RadiationCouplingModel::kNone);
    std::uint64_t topology_bytes = RadiationTopology::constructionBytes(rad);
    if (m_settings.transport.mpi != nullptr && m_settings.transport.mpi->isEnabled() &&
        m_settings.transport.mpi->worldSize() > 1) {
      const std::uint64_t global_records = m_settings.transport.mpi->allreduceSumUint64(rad.patches.size());
      std::uint64_t local_ghosts = 0U;
      for (const core::RadiationPatchRecord& r : rad.patches) {
        local_ghosts += 4ULL * (static_cast<std::uint64_t>(r.nx) * r.ny + static_cast<std::uint64_t>(r.ny) * r.nz +
                                static_cast<std::uint64_t>(r.nx) * r.nz);
      }
      topology_bytes = core::checkedMemoryBytesAdd(
          topology_bytes, RadiationTopology::distributedBytesBound(global_records, local_ghosts, ng), "RT halo");
    }
    const std::uint64_t small = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesMultiply(rad.patches.size() + 1U, sizeof(std::size_t), "RT record offsets"),
        core::checkedMemoryBytesMultiply(ng, 4U * sizeof(double), "RT per-cell group scratch"), "RT scratch");
    workspace_reservation = m_settings.governor->reserve(
        core::MemoryClass::kPhaseResident,
        core::checkedMemoryBytesAdd(core::checkedMemoryBytesAdd(work, topology_bytes, "RT interval"), small,
                                    "RT interval"),
        "radiation_interval_workspace");
    workspace_reservation.commit();
  }
  const RadiationTopology topology(rad, m_settings.transport);
  const RadiationLevelSolver solver(rad, topology, m_settings.transport);

  // Working state (E, G = F c_hat/c), comoving.
  RadiationWorkState u;
  u.resize(nvalues);
  for (std::size_t i = 0; i < nvalues; ++i) {
    u.e[i] = rad.energy_density_comoving[i];
    u.gx[i] = rad.flux_x_comoving[i] * ch / c;
    u.gy[i] = rad.flux_y_comoving[i] * ch / c;
    u.gz[i] = rad.flux_z_comoving[i] * ch / c;
  }
  // Source rates (comoving energy density per proper time).
  std::vector<double> source(nvalues, 0.0);
  for (const RadiationSourceDeposit& d : in.sources) {
    if (d.record >= rad.patches.size() || d.group >= ng) throw std::out_of_range("RadiationRuntime: bad source deposit");
    const core::RadiationPatchRecord& r = rad.patches[d.record];
    const std::size_t nc = static_cast<std::size_t>(r.nx) * r.ny * r.nz;
    if (d.cell >= nc || !(d.comoving_energy_rate >= 0.0)) throw std::out_of_range("RadiationRuntime: bad source cell");
    source[r.value_offset + static_cast<std::size_t>(d.group) * nc + d.cell] += d.comoving_energy_rate;
  }
  // Gas work arrays (one entry per record cell).
  std::unordered_map<std::uint64_t, std::uint32_t> patch_by_id;
  for (std::size_t p = 0; p < state.patches.size(); ++p) patch_by_id[state.patches.patch_id[p]] = static_cast<std::uint32_t>(p);
  std::vector<std::size_t> cell_base(rad.patches.size() + 1U, 0U);
  for (std::size_t r = 0; r < rad.patches.size(); ++r) {
    cell_base[r + 1U] = cell_base[r] + static_cast<std::size_t>(rad.patches[r].nx) * rad.patches[r].ny * rad.patches[r].nz;
  }
  const std::size_t ncells = cell_base.back();
  GasWork gas;
  const bool coupled = m_settings.coupling_model != RadiationCouplingModel::kNone;
  if (coupled) {
    gas.row.resize(ncells);
    gas.density.resize(ncells);
    gas.tpu.resize(ncells);
    gas.etot.resize(ncells);
    gas.px.resize(ncells);
    gas.py.resize(ncells);
    gas.pz.resize(ncells);
    for (int a = 0; a < 3; ++a) {
      gas.photons[a].assign(ncells, 0.0);
      gas.heat[a].assign(ncells, 0.0);
    }
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      const auto it = patch_by_id.find(rad.patches[r].patch_id);
      if (it == patch_by_id.end()) throw std::runtime_error("RadiationRuntime: record without hydro patch");
      const std::uint32_t first = state.patches.first_cell[it->second];
      for (std::size_t c0 = 0; c0 < cell_base[r + 1U] - cell_base[r]; ++c0) {
        const std::size_t k = cell_base[r] + c0;
        const std::uint32_t row = first + static_cast<std::uint32_t>(c0);
        gas.row[k] = row;
        const double rho = in.frame_end.properDensity(state.gas_cells.density_code[row]);
        const double uu = state.gas_cells.internal_energy_code[row];
        const double tt = state.gas_cells.temperature_code[row];
        if (!(rho > 0.0) || !(uu > 0.0) || !(tt > 0.0)) {
          throw std::runtime_error("RadiationRuntime: coupled cell has non-positive density/energy/temperature cache");
        }
        gas.density[k] = rho;
        gas.tpu[k] = tt / uu;
        const double vx = state.gas_cells.velocity_x_peculiar[row];
        const double vy = state.gas_cells.velocity_y_peculiar[row];
        const double vz = state.gas_cells.velocity_z_peculiar[row];
        gas.etot[k] = rho * (uu + 0.5 * (vx * vx + vy * vy + vz * vz));
        gas.px[k] = rho * vx;
        gas.py[k] = rho * vy;
        gas.pz[k] = rho * vz;
      }
    }
  }
  const GasWork gas_initial = gas;
  const double gas_energy_initial = [&] {
    double s = 0.0;
    for (std::size_t r = 0; r < rad.patches.size() && coupled; ++r) {
      const double v = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
          rad.patches[r].cell_width_z_comoving;
      for (std::size_t k = cell_base[r]; k < cell_base[r + 1U]; ++k) s += gas.etot[k] * in.frame_end.properVolume(v);
    }
    return s;
  }();

  auto value_index = [&](std::size_t r, std::uint32_t g, std::size_t c0) {
    const std::size_t nc = cell_base[r + 1U] - cell_base[r];
    return static_cast<std::size_t>(rad.patches[r].value_offset) + static_cast<std::size_t>(g) * nc + c0;
  };
  // Implicit local solve U - alpha S(U) = U_rhs at scale factor a.
  auto solveLocal = [&](RadiationWorkState& w, GasWork& gw, double alpha, double a) -> bool {
    if (!coupled) return true;
    const double a4 = a * a * a * a;
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      for (std::size_t c0 = 0; c0 < cell_base[r + 1U] - cell_base[r]; ++c0) {
        const std::size_t k = cell_base[r] + c0;
        RadiationMatterCell cell;
        cell.density = gw.density[k];
        cell.temperature_per_specific_energy = gw.tpu[k];
        cell.velocity = {gw.px[k] / gw.density[k], gw.py[k] / gw.density[k], gw.pz[k] / gw.density[k]};
        const double ke = 0.5 * (gw.px[k] * gw.px[k] + gw.py[k] * gw.py[k] + gw.pz[k] * gw.pz[k]) / gw.density[k];
        cell.specific_internal_energy = (gw.etot[k] - ke) / gw.density[k];
        if (!(cell.specific_internal_energy > 0.0)) return false;
        if (m_settings.coupling_model == RadiationCouplingModel::kGreyThermalReference) {
          const std::size_t vi = value_index(r, 0U, c0);
          double e = w.e[vi] / a4;
          std::array<double, 3> gv{w.gx[vi] / a4, w.gy[vi] / a4, w.gz[vi] / a4};
          const RadiationLocalResult res = solveGreyThermalImplicit(cell, e, gv, alpha, m_settings.coupling);
          report.newton_iterations += res.iterations;
          if (!res.converged) return false;
          w.e[vi] = e * a4;
          w.gx[vi] = gv[0] * a4;
          w.gy[vi] = gv[1] * a4;
          w.gz[vi] = gv[2] * a4;
          gw.etot[k] += res.gas_energy_change;
          gw.px[k] += res.gas_momentum_change[0];
          gw.py[k] += res.gas_momentum_change[1];
          gw.pz[k] += res.gas_momentum_change[2];
        } else {
          std::vector<double> e(ng);
          std::vector<std::array<double, 3>> gv(ng);
          for (std::uint32_t g = 0; g < ng; ++g) {
            const std::size_t vi = value_index(r, g, c0);
            e[g] = w.e[vi] / a4;
            gv[g] = {w.gx[vi] / a4, w.gy[vi] / a4, w.gz[vi] / a4};
          }
          const auto row = gw.row[k];
          if (state.gas_composition.enabled()) {
            const auto layout = physics::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
            const double mass = state.cells.mass_code[row];
            const double rho_cgs = gw.density[k] * m_settings.coupling.density_cgs_per_code;
            constexpr double k_amu_g = 1.66053906660e-24;
            const physics::ChemicalSpecies species[3] = {physics::ChemicalSpecies::kHI, physics::ChemicalSpecies::kHeI,
                                                         physics::ChemicalSpecies::kHeII};
            for (int s = 0; s < 3; ++s) {
              const double lane = state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(species[s])), row);
              const double amu = physics::chemicalSpeciesInfo(species[s]).mass_amu;
              cell.absorber_number_density_cgs[static_cast<std::size_t>(s)] = lane / mass * rho_cgs / (amu * k_amu_g);
            }
          }
          const RadiationLocalResult res = solvePhotoionizationImplicit(cell, m_settings.spectrum, e, gv, alpha,
                                                                        m_settings.coupling);
          for (std::uint32_t g = 0; g < ng; ++g) {
            const std::size_t vi = value_index(r, g, c0);
            w.e[vi] = e[g] * a4;
            w.gx[vi] = gv[g][0] * a4;
            w.gy[vi] = gv[g][1] * a4;
            w.gz[vi] = gv[g][2] * a4;
          }
          gw.px[k] += res.gas_momentum_change[0];
          gw.py[k] += res.gas_momentum_change[1];
          gw.pz[k] += res.gas_momentum_change[2];
          for (int a = 0; a < 3; ++a) {
            gw.photons[a][k] += res.absorbed_photons_cm3[static_cast<std::size_t>(a)];
            gw.heat[a][k] += res.photoheating_erg_cm3[static_cast<std::size_t>(a)];
          }
        }
      }
    }
    return true;
  };
  auto add = [](RadiationWorkState& out, const RadiationWorkState& a, double wa, const RadiationWorkState& b, double wb) {
    for (std::size_t i = 0; i < out.size(); ++i) {
      out.e[i] = a.e[i] + wa * b.e[i];
      out.gx[i] = a.gx[i] + wa * b.gx[i];
      out.gy[i] = a.gy[i] + wa * b.gy[i];
      out.gz[i] = a.gz[i] + wa * b.gz[i];
    }
    (void)wb;
  };
  auto rateWithSources = [&](const RadiationWorkState& w, double inv_a, bool first_order, RadiationWorkState& rate,
                             RadiationStageDiagnostics& diag) {
    if (!solver.transportRate(w, inv_a, first_order, rate, diag)) return false;
    for (std::size_t i = 0; i < nvalues; ++i) rate.e[i] += source[i];
    return true;
  };

  // Continuation (F01): every decision that gates a (collective) transport
  // rate evaluation is agreed on all ranks, so the halo/reflux exchanges of
  // transportRate are entered in the same sequence everywhere.
  const parallel::MpiContext* mpi = m_settings.transport.mpi;
  const bool distributed = mpi != nullptr && mpi->isEnabled() && mpi->worldSize() > 1;
  const auto agree = [&](bool local_ok) {
    if (!distributed) return local_ok;
    return mpi->allreduceMaxUint64(local_ok ? 0U : 1U) == 0U;
  };
  const double total = in.dt_proper_code;
  double t = 0.0;
  std::uint32_t retries_left = m_settings.config.max_retries;
  double h_next = 0.0;
  RadiationWorkState t0, t1, tmp, ustar, unew;
  t0.resize(nvalues);
  t1.resize(nvalues);
  tmp.resize(nvalues);
  ustar.resize(nvalues);
  unew.resize(nvalues);
  if (workspace_reservation.pending()) workspace_reservation.commit();
  while (t < total * (1.0 - 1.0e-14)) {
    if (report.substeps >= m_settings.config.max_subcycles) {
      throw std::runtime_error("RadiationRuntime: physics.rt_max_subcycles exhausted before the interval end");
    }
    const double frac0 = t / total;
    const double a0 = in.scale_factor_begin + frac0 * (in.scale_factor_end - in.scale_factor_begin);
    double h = std::min(solver.stableTimeStep(m_settings.config.cfl, a0), total - t);
    if (h_next > 0.0) h = std::min(h, h_next);
    if (distributed) h = mpi->allreduceMinDouble(h);
    const double frac1 = (t + h) / total;
    const double a1 = in.scale_factor_begin + frac1 * (in.scale_factor_end - in.scale_factor_begin);
    const GasWork gas_saved = gas;
    RadiationStageDiagnostics diag;
    bool ok = rateWithSources(u, 1.0 / a0, false, t0, diag);
    add(tmp, u, h, t0, 0.0);
    GasWork gas_stage = gas;
    ok = agree(ok);
    if (ok && m_settings.config.integrator == core::RtIntegratorConfig::kExplicitReference) {
      unew = tmp;
      ok = solveLocal(unew, gas_stage, h, a1);
    } else if (ok) {
      ustar = tmp;
      ok = agree(solveLocal(ustar, gas_stage, h, a1));
      if (ok) {
        // S(U*) from the stage-1 solve: (U* - U_rhs)/h (radiation and gas).
        GasWork gas_s1 = gas_stage;
        ok = agree(rateWithSources(ustar, 1.0 / a1, false, t1, diag));
        for (std::size_t i = 0; i < nvalues && ok; ++i) {
          const double s_e = (ustar.e[i] - tmp.e[i]) / h;
          const double s_x = (ustar.gx[i] - tmp.gx[i]) / h;
          const double s_y = (ustar.gy[i] - tmp.gy[i]) / h;
          const double s_z = (ustar.gz[i] - tmp.gz[i]) / h;
          unew.e[i] = u.e[i] + 0.5 * h * (t0.e[i] + t1.e[i]) + 0.5 * h * s_e;
          unew.gx[i] = u.gx[i] + 0.5 * h * (t0.gx[i] + t1.gx[i]) + 0.5 * h * s_x;
          unew.gy[i] = u.gy[i] + 0.5 * h * (t0.gy[i] + t1.gy[i]) + 0.5 * h * s_y;
          unew.gz[i] = u.gz[i] + 0.5 * h * (t0.gz[i] + t1.gz[i]) + 0.5 * h * s_z;
        }
        if (ok && coupled) {
          for (std::size_t k = 0; k < gas.etot.size(); ++k) {
            gas_stage.etot[k] = gas_saved.etot[k] + 0.5 * (gas_s1.etot[k] - gas_saved.etot[k]);
            gas_stage.px[k] = gas_saved.px[k] + 0.5 * (gas_s1.px[k] - gas_saved.px[k]);
            gas_stage.py[k] = gas_saved.py[k] + 0.5 * (gas_s1.py[k] - gas_saved.py[k]);
            gas_stage.pz[k] = gas_saved.pz[k] + 0.5 * (gas_s1.pz[k] - gas_saved.pz[k]);
            // F02: the photon/heating ledger follows the same Heun weights.
            for (int a = 0; a < 3; ++a) {
              gas_stage.photons[a][k] = gas_saved.photons[a][k] + 0.5 * (gas_s1.photons[a][k] - gas_saved.photons[a][k]);
              gas_stage.heat[a][k] = gas_saved.heat[a][k] + 0.5 * (gas_s1.heat[a][k] - gas_saved.heat[a][k]);
            }
          }
        }
        if (ok) ok = solveLocal(unew, gas_stage, 0.5 * h, a1);
      }
    }
    ok = agree(ok);
    std::uint64_t bad = 0U;
    if (ok && !agree(solver.admissible(unew, bad))) {
      // Whole-stage first-order GLF fallback (explicit part), then re-solve
      // (taken by every rank when any rank is inadmissible).
      ++report.first_order_fallbacks;
      gas_stage = gas_saved;
      RadiationStageDiagnostics fdiag;
      ok = agree(rateWithSources(u, 1.0 / a0, true, t0, fdiag));
      if (ok) {
        add(unew, u, h, t0, 0.0);
        ok = solveLocal(unew, gas_stage, h, a1) && solver.admissible(unew, bad);
      }
      ok = agree(ok);
    }
    if (!ok) {
      if (retries_left == 0U) {
        std::ostringstream msg;
        msg << "RadiationRuntime: substep failed after " << m_settings.config.max_retries
            << " retries (inadmissible cells " << bad << ", local implicit solve or transport failure); nothing "
            << "was committed";
        throw std::runtime_error(msg.str());
      }
      --retries_left;
      ++report.retries;
      gas = gas_saved;
      h_next = 0.5 * h;
      continue;
    }
    // Cosmological edge transfer (exact exponential, H at the substep midpoint).
    const double hubble = in.hubble_begin_code + 0.5 * (frac0 + frac1) * (in.hubble_end_code - in.hubble_begin_code);
    if (hubble > 0.0 && !m_settings.spectrum.grey) {
      RadiationRedshiftLedger ledger;
      std::vector<double> e(ng), gx(ng), gy(ng), gz(ng);
      for (std::size_t r = 0; r < rad.patches.size(); ++r) {
        const double vol = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
            rad.patches[r].cell_width_z_comoving;
        for (std::size_t c0 = 0; c0 < cell_base[r + 1U] - cell_base[r]; ++c0) {
          for (std::uint32_t g = 0; g < ng; ++g) {
            const std::size_t vi = value_index(r, g, c0);
            e[g] = unew.e[vi];
            gx[g] = unew.gx[vi];
            gy[g] = unew.gy[vi];
            gz[g] = unew.gz[vi];
          }
          applyFrequencyRedshiftCell(m_settings.spectrum, hubble, h, e, gx, gy, gz, vol, ledger);
          for (std::uint32_t g = 0; g < ng; ++g) {
            const std::size_t vi = value_index(r, g, c0);
            unew.e[vi] = e[g];
            unew.gx[vi] = gx[g];
            unew.gy[vi] = gy[g];
            unew.gz[vi] = gz[g];
          }
        }
      }
      report.redshift_leaked_comoving_energy += ledger.leaked_comoving_energy;
    }
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      const std::size_t nc = cell_base[r + 1U] - cell_base[r];
      const double vol = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
          rad.patches[r].cell_width_z_comoving;
      for (std::uint32_t g = 0; g < ng; ++g) {
        for (std::size_t c0 = 0; c0 < nc; ++c0) report.emitted_comoving_energy += source[value_index(r, g, c0)] * vol * h;
      }
    }
    report.boundary_outflow_comoving_energy += diag.boundary_energy_outflow_code * h;
    report.hll_fallback_faces += diag.hll_fallback_faces;
    u = unew;
    gas = gas_stage;
    t += h;
    h_next = 0.0;
    ++report.substeps;
  }

  // Ledger: radiation energy change and RSLA invariant (isolated frames).
  double e_before = 0.0;
  double e_after = 0.0;
  for (std::size_t r = 0; r < rad.patches.size(); ++r) {
    const double vol = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
        rad.patches[r].cell_width_z_comoving;
    const std::size_t nc = cell_base[r + 1U] - cell_base[r];
    for (std::uint32_t g = 0; g < ng; ++g) {
      for (std::size_t c0 = 0; c0 < nc; ++c0) {
        const std::size_t vi = value_index(r, g, c0);
        e_before += rad.energy_density_comoving[vi] * vol;
        e_after += u.e[vi] * vol;
      }
    }
  }
  report.radiation_energy_change_comoving = e_after - e_before;

  // Stage the atomic commit: gas exchange through a transaction, then lanes.
  physics::SourceTransactionBatch batch(physics::TransactionFloors{1.0e-300, 0.0});
  if (coupled) {
    physics::SourceTransactionPlan plan;
    plan.id = physics::SourceTransactionId{0U, in.interval_index, physics::SourceChannel::kRtMatterExchange, 0U};
    plan.topology_epoch = state.cellIndexGeneration();
    double gas_energy_final = 0.0;
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      const double vol = in.frame_end.properVolume(rad.patches[r].cell_width_x_comoving *
                                                   rad.patches[r].cell_width_y_comoving *
                                                   rad.patches[r].cell_width_z_comoving);
      for (std::size_t k = cell_base[r]; k < cell_base[r + 1U]; ++k) {
        physics::GasCellIncrement inc;
        inc.local_row = gas.row[k];
        inc.gas_cell_id = state.gas_cells.gas_cell_id[gas.row[k]];
        inc.delta.total_energy_code = (gas.etot[k] - gas_initial.etot[k]) * vol;
        inc.delta.momentum_code = {(gas.px[k] - gas_initial.px[k]) * vol, (gas.py[k] - gas_initial.py[k]) * vol,
                                   (gas.pz[k] - gas_initial.pz[k]) * vol};
        gas_energy_final += gas.etot[k] * vol;
        if (inc.delta.total_energy_code != 0.0 || inc.delta.momentum_code[0] != 0.0 ||
            inc.delta.momentum_code[1] != 0.0 || inc.delta.momentum_code[2] != 0.0) {
          plan.cells.push_back(inc);
        }
      }
    }
    physics::ConservedIncrement total_gas{};
    for (const auto& cinc : plan.cells) total_gas += cinc.delta;
    plan.source_increment = total_gas.negated();  // supplied by the radiation field
    report.gas_energy_exchange_code = gas_energy_final - gas_energy_initial;
    if (in.scale_factor_begin == in.scale_factor_end && in.hubble_begin_code == 0.0 &&
        in.hubble_end_code == 0.0) {
      const double a = in.scale_factor_end;
      const double vol_scale = a * a * a / (a * a * a * a);  // comoving E V_comov -> physical E V_phys
      const double invariant_change = report.gas_energy_exchange_code +
          (c / ch) * vol_scale * (report.radiation_energy_change_comoving - report.emitted_comoving_energy +
                                  report.boundary_outflow_comoving_energy);
      const double scale = std::max({std::abs(report.gas_energy_exchange_code),
                                     (c / ch) * vol_scale * std::abs(e_after) + 1.0e-300});
      report.rsla_invariant_residual = std::abs(invariant_change) / scale;
    }
    if (!plan.cells.empty()) batch.add(std::move(plan));
  }
  if (batch.size() > 0U) {
    if (!batch.prepare(state) || !batch.validate() || !batch.authorize(true)) {
      throw std::runtime_error("RadiationRuntime: matter exchange commit rejected: " + batch.report().failure);
    }
  }
  // Both validated: commit radiation lanes and gas together.
  for (std::size_t i = 0; i < nvalues; ++i) {
    rad.energy_density_comoving[i] = u.e[i];
    rad.flux_x_comoving[i] = u.gx[i] * c / ch;
    rad.flux_y_comoving[i] = u.gy[i] * c / ch;
    rad.flux_z_comoving[i] = u.gz[i] * c / ch;
  }
  rad.scale_factor = in.scale_factor_end;
  if (batch.size() > 0U) report.touched_gas_rows = batch.commit(state);
  // Continuation (F02): photon-conserving transported rates per gas row for
  // the chemistry of this synchronized interval (photoionization coupling).
  if (coupled && m_settings.coupling_model == RadiationCouplingModel::kPhotoionization &&
      state.gas_composition.enabled()) {
    const auto layout = physics::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
    const double dt_s = in.dt_proper_code * m_settings.coupling.time_s_per_code;
    constexpr double k_amu_g = 1.66053906660e-24;
    const physics::ChemicalSpecies species[3] = {physics::ChemicalSpecies::kHI, physics::ChemicalSpecies::kHeI,
                                                 physics::ChemicalSpecies::kHeII};
    report.photo_rates.reserve(gas.row.size());
    for (std::size_t k = 0; k < gas.row.size(); ++k) {
      const std::uint32_t row = gas.row[k];
      const double mass = state.cells.mass_code[row];
      const double rho_cgs = gas.density[k] * m_settings.coupling.density_cgs_per_code;
      physics::TransportedPhotoRates rates;
      rates.present = true;
      double* gamma[3] = {&rates.gamma_hi_s, &rates.gamma_hei_s, &rates.gamma_heii_s};
      double* heating[3] = {&rates.heat_hi_erg_s, &rates.heat_hei_erg_s, &rates.heat_heii_erg_s};
      for (int a = 0; a < 3; ++a) {
        const double lane = state.gas_composition.value(layout.speciesLane(static_cast<std::size_t>(species[a])), row);
        const double n_cm3 = lane / mass * rho_cgs / (physics::chemicalSpeciesInfo(species[a]).mass_amu * k_amu_g);
        if (n_cm3 > 0.0 && dt_s > 0.0) {
          *gamma[a] = gas.photons[a][k] / (n_cm3 * dt_s);
          *heating[a] = gas.heat[a][k] / (n_cm3 * dt_s);
        }
        report.absorbed_photons_cm3_volume += gas.photons[a][k];
      }
      report.photo_rates.emplace_back(row, rates);
    }
  }
  return report;
}

std::uint64_t radiationIntervalWorkspaceBytes(std::size_t nvalues, std::size_t ncells, bool coupled) {
  const std::uint64_t work = (6U * 4U + 1U) * static_cast<std::uint64_t>(nvalues) * sizeof(double);
  const std::uint64_t gas = coupled ? 5U * static_cast<std::uint64_t>(ncells) * (sizeof(std::uint32_t) + 12U * sizeof(double))
                                    : 0U;
  return work + gas;
}

}  // namespace cosmosim::radiation

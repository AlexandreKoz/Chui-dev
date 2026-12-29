#include "cosmosim/radiation/radiation_runtime.hpp"

#include "cosmosim/radiation/radiation_remainder.hpp"

#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "cosmosim/amr/amr_hydro_orchestrator.hpp"
#include "cosmosim/amr/amr_patch_indexing.hpp"
#include "cosmosim/core/terminal_fault.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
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
  leaves.reserve(state.patches.size());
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

// Pass 04 v03 (M02): interval-invariant gas data are held ONCE (GasConst);
// only the evolving lanes (GasVar) are duplicated, and only twice (accepted
// substep state + working stage). The photochemistry lanes exist only for the
// photochemistry coupling; grey/uncoupled modes allocate none of them.
struct GasConst {
  std::vector<std::uint32_t> row;   // per record cell (flattened like one group of the lanes)
  std::vector<double> density;      // proper code (frame_end)
  std::vector<double> tpu;          // K per code specific energy (grey thermal only)
};

struct GasVar {
  // Pass 02 (R02): material total-energy INCREMENT density since the opening
  // of the interval (proper code), not the absolute total. The thermal energy
  // is recovered as rho u0 + dE - (p0.dp + |dp|^2/2)/rho, well conditioned
  // for cold high-Mach gas (no difference of two large kinetic terms) and
  // independent of the magnetic energy, which the exchange never changes
  // (magnetic face flux is MHD truth; u is the thermal-only lane).
  std::vector<double> etot;  // dE density since interval opening
  // Momentum density INCREMENT since the opening (proper code). One substep
  // changes it by a few ulp of rho v, which a running total would round away.
  std::vector<double> px, py, pz;
  // Photochemistry: absorber densities HI, HeI, HeII and the ionization
  // events of the interval, both COMOVING (proper cm^-3 x a^3, so a count per
  // comoving cell volume is scale-factor independent), the photoheating
  // [erg per comoving cm^3] and the radiation-side absorbed photons.
  std::array<std::vector<double>, 3> absorber;
  std::array<std::vector<double>, 3> events;
  // Gross recombinations into HI, HeI, HeII (comoving, like events); sized
  // only for joint recombination. Net ionization = events - recombinations.
  std::array<std::vector<double>, 3> recombinations;
  // Joint chemistry: collisional ionizations out of HI, HeI, HeII (comoving,
  // like events) and radiated thermal energy [erg per comoving cm^3].
  std::array<std::vector<double>, 3> collisions;
  std::array<std::vector<double>, 3> background;  // ionizations by the UV background
  std::vector<double> cooling;
  std::vector<double> heat;
  std::vector<double> photons;
  void resize(std::size_t n, bool photo, bool joint) {
    etot.assign(n, 0.0);
    px.assign(n, 0.0);
    py.assign(n, 0.0);
    pz.assign(n, 0.0);
    for (int a = 0; a < 3; ++a) {
      absorber[a].assign(photo ? n : 0U, 0.0);
      events[a].assign(photo ? n : 0U, 0.0);
      recombinations[a].assign(joint ? n : 0U, 0.0);
      collisions[a].assign(joint ? n : 0U, 0.0);
      background[a].assign(joint ? n : 0U, 0.0);
    }
    cooling.assign(joint ? n : 0U, 0.0);
    heat.assign(photo ? n : 0U, 0.0);
    photons.assign(photo ? n : 0U, 0.0);
  }
  // this = saved + 0.5 (this - saved) on every lane (PD-ARS matter blend).
  void blendHalfWith(const GasVar& saved) {
    auto blend = [](std::vector<double>& x, const std::vector<double>& s) {
      for (std::size_t i = 0; i < x.size(); ++i) x[i] = s[i] + 0.5 * (x[i] - s[i]);
    };
    blend(etot, saved.etot);
    blend(px, saved.px);
    blend(py, saved.py);
    blend(pz, saved.pz);
    for (int a = 0; a < 3; ++a) {
      blend(absorber[a], saved.absorber[a]);
      blend(events[a], saved.events[a]);
      blend(recombinations[a], saved.recombinations[a]);
      blend(collisions[a], saved.collisions[a]);
      blend(background[a], saved.background[a]);
    }
    blend(cooling, saved.cooling);
    blend(heat, saved.heat);
    blend(photons, saved.photons);
  }
  // Copy values without reallocating (both sides were sized once).
  void assignFrom(const GasVar& o) {
    auto cp = [](std::vector<double>& x, const std::vector<double>& s) { std::copy(s.begin(), s.end(), x.begin()); };
    cp(etot, o.etot);
    cp(px, o.px);
    cp(py, o.py);
    cp(pz, o.pz);
    for (int a = 0; a < 3; ++a) {
      cp(absorber[a], o.absorber[a]);
      cp(events[a], o.events[a]);
      cp(recombinations[a], o.recombinations[a]);
      cp(collisions[a], o.collisions[a]);
      cp(background[a], o.background[a]);
    }
    cp(cooling, o.cooling);
    cp(heat, o.heat);
    cp(photons, o.photons);
  }
};

// Pass 03 (E01): Neumaier-compensated accumulator for signed ledger sums.
struct CompensatedSum {
  double sum = 0.0;
  double carry = 0.0;
  void add(double x) noexcept {
    const double t = sum + x;
    if (std::abs(sum) >= std::abs(x)) {
      carry += (sum - t) + x;
    } else {
      carry += (x - t) + sum;
    }
    sum = t;
  }
  [[nodiscard]] double value() const noexcept { return sum + carry; }
};

// Order C3: every buffer of the global ledger sum is allocated before the last
// collective vote, so no rank can fail locally between the ledger collectives.
struct GlobalSumBuffers {
  std::vector<std::uint8_t> bytes;
  std::vector<CompensatedSum> acc;
  std::vector<double> out;
  void prepare(std::size_t lanes) {
    bytes.assign(lanes * sizeof(double), 0U);
    acc.assign(lanes, CompensatedSum{});
    out.assign(lanes, 0.0);
  }
};

// Pass 03 (E01): deterministic global sum of a small vector of local signed
// ledger terms. COLLECTIVE when distributed: every rank (including ranks with
// no cells) calls it once with the same lane count. The partials are
// all-gathered and summed in rank order with compensation, so every rank
// obtains bitwise the same result for a fixed rank count, independent of the
// MPI reduction tree.
[[nodiscard]] const std::vector<double>& orderedGlobalSum(const parallel::MpiContext* mpi, bool distributed,
                                                          const std::vector<double>& local,
                                                          GlobalSumBuffers& buffers) {
  if (!distributed) return local;
  std::vector<std::uint8_t>& bytes = buffers.bytes;
  if (!bytes.empty()) std::memcpy(bytes.data(), local.data(), bytes.size());
  const std::vector<std::uint8_t> all = mpi->allgatherBytesBounded(bytes);
  const std::size_t world = static_cast<std::size_t>(mpi->worldSize());
  if (all.size() != world * bytes.size()) {
    throw std::runtime_error("RadiationRuntime: global ledger all-gather size mismatch");
  }
  std::vector<CompensatedSum>& acc = buffers.acc;
  for (std::size_t r = 0; r < world; ++r) {
    for (std::size_t i = 0; i < local.size(); ++i) {
      double v = 0.0;
      std::memcpy(&v, all.data() + (r * local.size() + i) * sizeof(double), sizeof(double));
      acc[i].add(v);
    }
  }
  std::vector<double>& out = buffers.out;
  for (std::size_t i = 0; i < local.size(); ++i) out[i] = acc[i].value();
  return out;
}

constexpr double k_amu_g = 1.66053906660e-24;
constexpr std::array<physics::ChemicalSpecies, 3> k_absorber_species{
    physics::ChemicalSpecies::kHI, physics::ChemicalSpecies::kHeI, physics::ChemicalSpecies::kHeII};

// Adds one cell's net ionization masses (HI, HeI, HeII) to the five species
// (HI, HII, HeI, HeII, HeIII), each held as lane plus remainder. Returns the
// recorded change of value plus remainder for each of the three ionizations.
// HeII -> HeIII is read from HeIII, unless HeIII is the largest helium lane: a
// large lane cannot resolve a small change, so it is then read from HeI and HeII.
[[nodiscard]] std::array<double, 3> applyPhotoEvents(std::array<double, 5>& value, std::array<double, 5>& rest,
                                                     const std::array<double, 3>& event_mass) noexcept {
  auto add = [&](std::size_t s, double delta) { return addWithRemainder(value[s], rest[s], delta); };
  const bool mostly_heiii = value[4] > value[2] && value[4] > value[3];
  const double h = -add(0U, -event_mass[0]);
  (void)add(1U, event_mass[0]);
  const double he1 = -add(2U, -event_mass[1]);
  const double heii_gain = add(3U, event_mass[1]);
  const double heii_loss = add(3U, -event_mass[2]);
  const double heiii_gain = add(4U, event_mass[2]);
  return {h, he1, mostly_heiii ? he1 - (heii_gain + heii_loss) : heiii_gain};
}

}  // namespace

std::uint64_t radiationCanonicalBytes(std::uint64_t cells, std::uint32_t groups) {
  return 4ULL * groups * 8ULL * cells;
}

void allocateRadiationState(core::SimulationState& state, const RadiationSpectralDefinition& sp, double c_hat_over_c,
                            double a, std::uint32_t rank) {
  state.radiation = buildRadiationState(state, sp, c_hat_over_c, a, rank);
}

core::RadiationMomentSoa buildRadiationState(const core::SimulationState& state, const RadiationSpectralDefinition& sp,
                                             double c_hat_over_c, double a, std::uint32_t rank) {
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
  if (!rad.isConsistent()) throw std::logic_error("buildRadiationState produced an inconsistent state");
  return rad;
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
  // Continuation v03 (A05-09/M04):
  //  * an unchanged tiling returns immediately (no allocation, no scan), so
  //    ranks without local regrid operations do no remap work;
  //  * records whose identity and geometry are unchanged are copied bitwise
  //    (identity lookup O(P log P)); only CHANGED new records are remapped,
  //    and only against the old records that were not carried over, so the
  //    overlap scan is O(changed_new x changed_old), never all-pairs P x P;
  //  * every owner (new lanes, new record table, coverage scratch) is
  //    reserved BEFORE allocation and the baseline is reconciled with the
  //    actual capacity of lanes AND record tables (old out, new in).
  core::RadiationMomentSoa& old = state.radiation;
  if (!old.initialized()) return;
  if (!old.isConsistent()) throw std::runtime_error("remapRadiationAfterRegrid: inconsistent radiation state");
  core::MemoryReservation planning;
  if (governor != nullptr) {
    // Parent and leaf indices, the match/overlap lookup, the reuse flags and
    // carried indices. The output record table has its own lease below.
    const auto new_rows = core::checkedMemoryBytesMultiply(state.patches.size(),
        sizeof(std::uint64_t) + sizeof(std::uint32_t) + sizeof(std::int64_t),
        "RT regrid planning rows");
    const auto old_rows = core::checkedMemoryBytesMultiply(old.patches.size(),
        sizeof(std::pair<std::uint64_t, std::size_t>) + sizeof(std::uint8_t) + 8U * sizeof(void*),
        "RT regrid lookup rows");
    planning = governor->reserve(core::MemoryClass::kPhaseResident,
        core::checkedMemoryBytesAdd(new_rows, old_rows, "RT regrid planning"),
        "radiation.regrid_plan");
    planning.commit();
  }
  if (radiationRecordsMatchPatches(state, rank, nullptr)) return;
  const std::uint32_t ng = old.group_count;
  const std::vector<std::uint32_t> leaves = ownedLeafPatches(state, rank);
  std::vector<std::pair<std::uint64_t, std::size_t>> old_by_id;
  old_by_id.reserve(old.patches.size());
  for (std::size_t i = 0; i < old.patches.size(); ++i) old_by_id.emplace_back(old.patches[i].patch_id, i);
  std::sort(old_by_id.begin(), old_by_id.end());
  const auto same_geometry = [](const core::RadiationPatchRecord& x, const core::RadiationPatchRecord& y) {
    return x.patch_id == y.patch_id && x.geometry_generation == y.geometry_generation && x.level == y.level &&
           x.nx == y.nx && x.ny == y.ny && x.nz == y.nz && x.origin_x_comoving == y.origin_x_comoving &&
           x.origin_y_comoving == y.origin_y_comoving && x.origin_z_comoving == y.origin_z_comoving &&
           x.cell_width_x_comoving == y.cell_width_x_comoving && x.cell_width_y_comoving == y.cell_width_y_comoving &&
           x.cell_width_z_comoving == y.cell_width_z_comoving;
  };
  core::MemoryReservation record_planning;
  if (governor != nullptr) {
    record_planning = governor->reserve(core::MemoryClass::kPhaseResident,
        core::checkedMemoryBytesMultiply(leaves.size(), sizeof(core::RadiationPatchRecord),
                                         "RT regrid record planning"),
        "radiation.regrid_records");
    record_planning.commit();
  }
  std::vector<core::RadiationPatchRecord> new_records;
  std::vector<std::int64_t> carried;           // per new record: old record index or -1
  std::vector<std::uint8_t> old_reused(old.patches.size(), 0U);
  new_records.reserve(leaves.size());
  carried.reserve(leaves.size());
  std::uint64_t offset = 0U;
  std::uint64_t max_changed_cells = 0U;
  for (const std::uint32_t p : leaves) {
    core::RadiationPatchRecord r = recordFor(state, p);
    r.value_offset = offset;
    const std::uint64_t cells = static_cast<std::uint64_t>(r.nx) * r.ny * r.nz;
    offset = core::checkedMemoryBytesAdd(offset, core::checkedMemoryBytesMultiply(cells, ng, "RT regrid values"),
                                         "RT regrid values");
    std::int64_t from = -1;
    const auto it = std::lower_bound(old_by_id.begin(), old_by_id.end(), std::make_pair(r.patch_id, std::size_t{0}));
    if (it != old_by_id.end() && it->first == r.patch_id && same_geometry(old.patches[it->second], r)) {
      from = static_cast<std::int64_t>(it->second);
      old_reused[it->second] = 1U;
    } else {
      max_changed_cells = std::max(max_changed_cells, cells);
    }
    new_records.push_back(r);
    carried.push_back(from);
  }
  core::MemoryReservation reservation;
  std::uint64_t baseline_before = 0U;
  if (governor != nullptr) {
    baseline_before = governor->snapshot().baseline_owned_bytes;
    std::uint64_t bytes = core::checkedMemoryBytesMultiply(offset, 4U * sizeof(double), "RT regrid lanes");
    bytes = core::checkedMemoryBytesAdd(
        bytes, core::checkedMemoryBytesMultiply(new_records.size(), sizeof(core::RadiationPatchRecord), "RT records"),
        "RT regrid records");
    bytes = core::checkedMemoryBytesAdd(
        bytes, core::checkedMemoryBytesMultiply(max_changed_cells, sizeof(double), "RT coverage"), "RT coverage");
    if (!old.species_remainder_mass_code.empty()) {
      bytes = core::checkedMemoryBytesAdd(bytes, core::checkedMemoryBytesMultiply(offset / ng,
          core::RadiationMomentSoa::k_species_remainder_count * sizeof(double), "RT regrid remainder"),
          "RT regrid remainder");
    }
    bytes = core::checkedMemoryBytesAdd(
        bytes, core::checkedMemoryBytesMultiply(old.group_edges_ev.size(), sizeof(double), "RT edges"), "RT edges");
    reservation = governor->reserve(core::MemoryClass::kCanonicalPersistent, bytes, "radiation.regrid_moments");
    reservation.commit();
  }
  core::RadiationMomentSoa out;
  out.contract = old.contract;
  out.spectral_profile = old.spectral_profile;
  out.spectral_definition_sha256 = old.spectral_definition_sha256;
  out.group_count = old.group_count;
  out.group_edges_ev = old.group_edges_ev;
  out.c_hat_over_c = old.c_hat_over_c;
  out.scale_factor = old.scale_factor;
  out.speed_of_light_code = old.speed_of_light_code;
  out.patches = std::move(new_records);
  record_planning.release();
  out.energy_density_comoving.assign(offset, 0.0);
  out.flux_x_comoving.assign(offset, 0.0);
  out.flux_y_comoving.assign(offset, 0.0);
  out.flux_z_comoving.assign(offset, 0.0);
  std::vector<double> covered(static_cast<std::size_t>(max_changed_cells), 0.0);
  const auto lo = [](const core::RadiationPatchRecord& r, int d) {
    return d == 0 ? r.origin_x_comoving : (d == 1 ? r.origin_y_comoving : r.origin_z_comoving);
  };
  const auto w = [](const core::RadiationPatchRecord& r, int d) {
    return d == 0 ? r.cell_width_x_comoving : (d == 1 ? r.cell_width_y_comoving : r.cell_width_z_comoving);
  };
  const auto n = [](const core::RadiationPatchRecord& r, int d) { return d == 0 ? r.nx : (d == 1 ? r.ny : r.nz); };
  // The photochemistry remainder is a mass per cell (extensive): a split
  // divides it among the children by volume, a merge sums it.
  constexpr std::size_t k_rem = core::RadiationMomentSoa::k_species_remainder_count;
  const bool remainder = !old.species_remainder_mass_code.empty();
  if (remainder) out.species_remainder_mass_code.assign(offset / ng * k_rem, 0.0);
  for (std::size_t ri = 0; ri < out.patches.size(); ++ri) {
    const core::RadiationPatchRecord& nr = out.patches[ri];
    const std::size_t ncells = static_cast<std::size_t>(nr.nx) * nr.ny * nr.nz;
    if (carried[ri] >= 0) {
      const core::RadiationPatchRecord& orr = old.patches[static_cast<std::size_t>(carried[ri])];
      const std::size_t count = ncells * ng;
      std::copy_n(old.energy_density_comoving.begin() + static_cast<std::ptrdiff_t>(orr.value_offset), count,
                  out.energy_density_comoving.begin() + static_cast<std::ptrdiff_t>(nr.value_offset));
      std::copy_n(old.flux_x_comoving.begin() + static_cast<std::ptrdiff_t>(orr.value_offset), count,
                  out.flux_x_comoving.begin() + static_cast<std::ptrdiff_t>(nr.value_offset));
      std::copy_n(old.flux_y_comoving.begin() + static_cast<std::ptrdiff_t>(orr.value_offset), count,
                  out.flux_y_comoving.begin() + static_cast<std::ptrdiff_t>(nr.value_offset));
      std::copy_n(old.flux_z_comoving.begin() + static_cast<std::ptrdiff_t>(orr.value_offset), count,
                  out.flux_z_comoving.begin() + static_cast<std::ptrdiff_t>(nr.value_offset));
      if (remainder) {
        std::copy_n(old.species_remainder_mass_code.begin() +
                        static_cast<std::ptrdiff_t>(old.speciesRemainderOffset(orr)),
                    ncells * k_rem,
                    out.species_remainder_mass_code.begin() +
                        static_cast<std::ptrdiff_t>(out.speciesRemainderOffset(nr)));
      }
      continue;
    }
    std::fill_n(covered.begin(), ncells, 0.0);
    const double new_volume = w(nr, 0) * w(nr, 1) * w(nr, 2);
    for (std::size_t oi_rec = 0; oi_rec < old.patches.size(); ++oi_rec) {
      if (old_reused[oi_rec] != 0U) continue;  // carried records cannot overlap a changed region
      const core::RadiationPatchRecord& orr = old.patches[oi_rec];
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
                  if (remainder) {
                    const double share = overlap / (w(orr, 0) * w(orr, 1) * w(orr, 2));
                    for (std::size_t q = 0; q < k_rem; ++q) {
                      out.species_remainder_mass_code[out.speciesRemainderOffset(nr) + nc * k_rem + q] +=
                          share * old.species_remainder_mass_code[old.speciesRemainderOffset(orr) + oc * k_rem + q];
                    }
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
  const std::uint64_t old_owned = core::checkedMemoryBytesAdd(
      core::checkedMemoryBytesMultiply(
          static_cast<std::uint64_t>(old.energy_density_comoving.capacity()) + old.flux_x_comoving.capacity() +
              old.flux_y_comoving.capacity() + old.flux_z_comoving.capacity() + old.group_edges_ev.capacity() +
              old.species_remainder_mass_code.capacity(),
          sizeof(double), "RT old lanes"),
      core::checkedMemoryBytesMultiply(old.patches.capacity(), sizeof(core::RadiationPatchRecord), "RT old records"),
      "RT old owned");
  std::optional<core::PreparedBaselineCommit> publication;
  if (reservation.valid()) {
    const core::RadiationMomentSoa& nw = out;
    const std::uint64_t new_owned = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesMultiply(
            static_cast<std::uint64_t>(nw.energy_density_comoving.capacity()) + nw.flux_x_comoving.capacity() +
                nw.flux_y_comoving.capacity() + nw.flux_z_comoving.capacity() + nw.group_edges_ev.capacity() +
                nw.species_remainder_mass_code.capacity(),
            sizeof(double), "RT new lanes"),
        core::checkedMemoryBytesMultiply(nw.patches.capacity(), sizeof(core::RadiationPatchRecord), "RT new records"),
        "RT new owned");
    if (old_owned > baseline_before) throw std::logic_error("RT regrid baseline is stale");
    publication.emplace(governor->prepareBaselineTransfer(
        core::checkedMemoryBytesAdd(baseline_before - old_owned, new_owned, "RT regrid baseline"), reservation));
  }
  state.radiation = std::move(out);
  if (publication) publication->publish();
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
    // Pass 02 (D06/A13): the complete geometric identity (incl. cell widths
    // and the mesh geometry generation), not only id/dims/level/origin: a
    // same-ID record whose widths or generation changed must be remapped.
    if (expected.patch_id != got.patch_id || expected.nx != got.nx || expected.ny != got.ny || expected.nz != got.nz ||
        expected.level != got.level || expected.origin_x_comoving != got.origin_x_comoving ||
        expected.origin_y_comoving != got.origin_y_comoving || expected.origin_z_comoving != got.origin_z_comoving ||
        expected.cell_width_x_comoving != got.cell_width_x_comoving ||
        expected.cell_width_y_comoving != got.cell_width_y_comoving ||
        expected.cell_width_z_comoving != got.cell_width_z_comoving ||
        expected.geometry_generation != got.geometry_generation) {
      if (reason != nullptr) *reason = "radiation record does not match leaf patch " + std::to_string(expected.patch_id);
      return false;
    }
  }
  return true;
}

namespace {

// FNV-1a over 64-bit words: a change detector for the candidate seal, not a
// cryptographic hash.
struct SealDigest {
  std::uint64_t value = 1469598103934665603ULL;
  void add(std::uint64_t word) noexcept { value = (value ^ word) * 1099511628211ULL; }
  void add(double x) noexcept { add(std::bit_cast<std::uint64_t>(x)); }
};

struct CandidateSeal {
  std::uint64_t geometry = 0U;
  std::uint64_t radiation = 0U;
  std::uint64_t matter = 0U;
};

[[nodiscard]] CandidateSeal sealRadiationInputs(const core::SimulationState& state) noexcept {
  const core::RadiationMomentSoa& rad = state.radiation;
  SealDigest geometry;
  geometry.add(static_cast<std::uint64_t>(rad.group_count));
  for (const char ch : rad.spectral_definition_sha256) geometry.add(static_cast<std::uint64_t>(ch));
  for (const core::RadiationPatchRecord& p : rad.patches) {
    geometry.add(p.patch_id);
    geometry.add(p.geometry_generation);
    geometry.add(static_cast<std::uint64_t>(p.level));
    geometry.add(static_cast<std::uint64_t>(p.nx));
    geometry.add(static_cast<std::uint64_t>(p.ny));
    geometry.add(static_cast<std::uint64_t>(p.nz));
    for (const double x : {p.origin_x_comoving, p.origin_y_comoving, p.origin_z_comoving, p.cell_width_x_comoving,
                           p.cell_width_y_comoving, p.cell_width_z_comoving}) {
      geometry.add(x);
    }
    geometry.add(p.value_offset);
  }
  SealDigest radiation;
  radiation.add(rad.scale_factor);
  for (const auto* lane : {&rad.energy_density_comoving, &rad.flux_x_comoving, &rad.flux_y_comoving,
                           &rad.flux_z_comoving, &rad.species_remainder_mass_code}) {
    radiation.add(static_cast<std::uint64_t>(lane->size()));
    for (const double x : *lane) radiation.add(x);
  }
  SealDigest matter;
  const std::size_t rows = std::min(state.cells.size(), state.gas_cells.size());
  matter.add(static_cast<std::uint64_t>(state.cells.size()));
  const std::size_t lanes = state.gas_composition.enabled() ? state.gas_composition.laneCount() : 0U;
  for (std::size_t row = 0; row < rows; ++row) {
    matter.add(state.gas_cells.gas_cell_id[row]);
    matter.add(state.cells.mass_code[row]);
    matter.add(state.gas_cells.velocity_x_peculiar[row]);
    matter.add(state.gas_cells.velocity_y_peculiar[row]);
    matter.add(state.gas_cells.velocity_z_peculiar[row]);
    matter.add(state.gas_cells.internal_energy_code[row]);
    for (std::size_t lane = 0; lane < lanes; ++lane) matter.add(state.gas_composition.value(lane, row));
  }
  return CandidateSeal{geometry.value, radiation.value, matter.value};
}

}  // namespace

bool RadiationRuntime::candidateIsCurrent(const core::SimulationState& state,
                                          const RadiationIntervalCandidate& candidate) noexcept {
  if (!candidate.ready || candidate.cell_index_generation != state.cellIndexGeneration()) return false;
  const CandidateSeal seal = sealRadiationInputs(state);
  return seal.geometry == candidate.radiation_geometry_digest && seal.radiation == candidate.radiation_input_digest &&
      seal.matter == candidate.matter_digest;
}

bool verifyRadiationState(const core::SimulationState& state, std::uint32_t rank, std::string* reason) {
  const core::RadiationMomentSoa& rad = state.radiation;
  if (!rad.initialized()) return true;  // RT disabled: nothing to verify
  if (!rad.isConsistent()) {
    if (reason != nullptr) *reason = "radiation lanes/records are inconsistent";
    return false;
  }
  if (!radiationRecordsMatchPatches(state, rank, reason)) return false;
  const double c = rad.speed_of_light_code;
  for (std::size_t i = 0; i < rad.energy_density_comoving.size(); ++i) {
    const double e = rad.energy_density_comoving[i];
    const double fx = rad.flux_x_comoving[i];
    const double fy = rad.flux_y_comoving[i];
    const double fz = rad.flux_z_comoving[i];
    if (!std::isfinite(e) || !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz) || e < 0.0) {
      if (reason != nullptr) *reason = "non-finite or negative radiation moment at value " + std::to_string(i);
      return false;
    }
    if (c > 0.0 && std::sqrt(fx * fx + fy * fy + fz * fz) > c * e * (1.0 + 1.0e-12) + 1.0e-300) {
      if (reason != nullptr) *reason = "unrealizable radiation moment (|F| > c E) at value " + std::to_string(i);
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
  RadiationIntervalCandidate candidate = prepareInterval(state, in);
  publishInterval(state, candidate);
  return std::move(candidate.report);
}

RadiationIntervalCandidate RadiationRuntime::prepareInterval(const core::SimulationState& state,
                                                             const RadiationIntervalInputs& in) const {
  RadiationIntervalCandidate candidate;
  RadiationIntervalReport& report = candidate.report;
  const core::RadiationMomentSoa& rad = state.radiation;
  const double c = m_settings.coupling.c_code;
  const double ch = m_settings.coupling.c_hat_code;
  const std::uint32_t ng = rad.group_count;
  const std::size_t nvalues = rad.energy_density_comoving.size();
  const bool coupled = m_settings.coupling_model != RadiationCouplingModel::kNone;
  const bool photo = m_settings.coupling_model == RadiationCouplingModel::kPhotoionization;
  const bool joint = photo && m_settings.joint_recombination;
  const double a_end = in.scale_factor_end;
  const double a_end3 = a_end * a_end * a_end;

  // Continuation v03 (A05-05): every rank-local admission/validation step
  // that precedes the first collective (topology discovery allgather, halo
  // exchange) runs inside one local PREPARE phase whose verdict is agreed by
  // all ranks before any collective is entered. A local failure therefore
  // never leaves a peer blocked inside a collective, and nothing is mutated.
  const parallel::MpiContext* mpi = m_settings.transport.mpi;
  const bool distributed = mpi != nullptr && mpi->isEnabled() && mpi->worldSize() > 1;
  const auto agree = [&](bool local_ok) {
    if (!distributed) return local_ok;
    return mpi->allreduceMaxUint64(local_ok ? 0U : 1U) == 0U;
  };

  core::MemoryReservation& workspace_reservation = candidate.workspace;  // held until publication
  std::vector<std::size_t> cell_base;
  std::vector<std::pair<std::size_t, double>> source_terms;  // (value index, comoving energy rate)
  double emitted_rate_volume = 0.0;                          // sum moment-credit rate x comoving cell volume
  double emitted_physical_rate_volume = 0.0;                 // sum donor physical rate x comoving cell volume
  GasConst gas_const;
  GasVar gas;
  GasVar gas_stage;
  RadiationWorkState u;
  RadiationWorkState ustar;
  RadiationWorkState rate;
  std::vector<double> group_scratch;
  std::vector<std::array<double, 3>> flux_scratch;
  std::optional<physics::CompositionLayout> layout;
  std::vector<double> cell_volume_cm3;
  std::vector<double> energy_change;  // group energies entering the current solve
  enum Lane : std::size_t {
    kDEgas, kAbsDEgas, kDErad, kEradAfter, kEmitted, kBoundary, kDPx, kDPy, kDPz, kAbsDP, kDGx, kDGy, kDGz,
    kBGx, kBGy, kBGz, kEvents, kPhotons, kRecombinations, kNet, kAbsorbers,
    kAbsorbed, kChemical, kEmission, kRepresentation, kEnergyScale, kSolverNet, kCollisions, kCooling,
    kBackground, kBackgroundEnergy, kLaneCount
  };
  std::vector<double> ledger_local;
  GlobalSumBuffers ledger_buffers;
  const std::uint32_t rank = mpi != nullptr ? static_cast<std::uint32_t>(mpi->worldRank()) : 0U;
  std::string local_error;
  try {
    physics::bhMaybeInjectCollectiveFault("radiation.interval.prepare", rank);
    if (!rad.isConsistent() || rad.group_count != m_settings.spectrum.groupCount()) {
      throw std::runtime_error("RadiationRuntime: canonical radiation state is inconsistent with the spectrum");
    }
    if (rad.spectral_definition_sha256 != m_settings.spectrum.sha256) {
      throw std::runtime_error("RadiationRuntime: stored spectral definition hash differs from the configured one");
    }
    if (!(in.dt_proper_code > 0.0)) throw std::invalid_argument("RadiationRuntime: dt must be > 0");
    ledger_local.assign(kLaneCount, 0.0);
    ledger_buffers.prepare(kLaneCount);
    cell_volume_cm3.assign(rad.patches.size(), 0.0);
    energy_change.assign(ng, 0.0);
    if (photo) {
      if (!state.gas_composition.enabled() ||
          state.gas_composition.descriptor().species_lane_count < physics::k_hybrid_species_count) {
        throw std::runtime_error("RadiationRuntime: photochemistry coupling requires the H/He species lanes "
                                 "(HI, HII, HeI, HeII, HeIII) of the composition sidecar");
      }
      layout = physics::CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
    }
    cell_base.assign(rad.patches.size() + 1U, 0U);
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      cell_base[r + 1U] = cell_base[r] + static_cast<std::size_t>(rad.patches[r].nx) * rad.patches[r].ny *
                                             rad.patches[r].nz;
    }
    const std::size_t ncells = cell_base.back();
    // F01 / A01-10 / M01: the topology, the interval work states, the sparse
    // source list, the gas lanes and the per-cell scratch are ALL admitted
    // before the first of them is allocated.
    if (m_settings.governor != nullptr) {
      std::uint64_t work = radiationIntervalWorkspaceBytes(nvalues, ncells, m_settings.coupling_model,
                                                           in.sources.size(), ng, state.patches.size());
      if (joint) {
        // Three recombination, three collision, three background and one
        // cooling lane in each of the two GasVar copies.
        work = core::checkedMemoryBytesAdd(
            work, core::checkedMemoryBytesMultiply(ncells, 2U * 10U * sizeof(double), "RT joint chemistry lanes"),
            "RT joint chemistry lanes");
      }
      if (photo && rad.species_remainder_mass_code.empty()) {
        work = core::checkedMemoryBytesAdd(work, core::checkedMemoryBytesMultiply(ncells,
            core::RadiationMomentSoa::k_species_remainder_count * sizeof(double), "RT species remainder"),
            "RT species remainder");
      }
      // The topology admits its own phases (expanded remote CSR, ghosts,
      // slots, halo/reflux payloads: A05-06) through the same governor and
      // holds those leases for its lifetime; it is not double charged here.
      workspace_reservation = m_settings.governor->reserve(core::MemoryClass::kPhaseResident, work,
                                                           "radiation_interval_workspace");
      workspace_reservation.commit();
    }
    // Sparse source list (M02): no dense source lane.
    source_terms.reserve(in.sources.size());
    for (const RadiationSourceDeposit& d : in.sources) {
      if (d.record >= rad.patches.size() || d.group >= ng) {
        throw std::out_of_range("RadiationRuntime: bad source deposit");
      }
      const core::RadiationPatchRecord& r = rad.patches[d.record];
      const std::size_t nc = static_cast<std::size_t>(r.nx) * r.ny * r.nz;
      if (d.cell >= nc || !(d.comoving_energy_rate >= 0.0) || !std::isfinite(d.comoving_energy_rate)) {
        throw std::out_of_range("RadiationRuntime: bad source cell");
      }
      // Pass 02 (A08): physical donor emission -> RSLA moment credit (c_hat/c).
      const double credit = d.comoving_energy_rate * (ch / c);
      source_terms.emplace_back(r.value_offset + static_cast<std::size_t>(d.group) * nc + d.cell, credit);
      const double vol = r.cell_width_x_comoving * r.cell_width_y_comoving * r.cell_width_z_comoving;
      emitted_rate_volume += credit * vol;
      emitted_physical_rate_volume += d.comoving_energy_rate * vol;
    }
    u.resize(nvalues);
    for (std::size_t i = 0; i < nvalues; ++i) {
      u.e[i] = rad.energy_density_comoving[i];
      u.gx[i] = rad.flux_x_comoving[i] * ch / c;
      u.gy[i] = rad.flux_y_comoving[i] * ch / c;
      u.gz[i] = rad.flux_z_comoving[i] * ch / c;
    }
    ustar.resize(nvalues);
    rate.resize(nvalues);
    group_scratch.assign(6U * static_cast<std::size_t>(ng), 0.0);
    flux_scratch.assign(ng, std::array<double, 3>{});
    if (coupled) {
      std::unordered_map<std::uint64_t, std::uint32_t> patch_by_id;
      patch_by_id.reserve(state.patches.size());
      for (std::size_t p = 0; p < state.patches.size(); ++p) {
        patch_by_id[state.patches.patch_id[p]] = static_cast<std::uint32_t>(p);
      }
      gas_const.row.resize(ncells);
      gas_const.density.resize(ncells);
      if (!photo) gas_const.tpu.resize(ncells);
      gas.resize(ncells, photo, joint);
      gas_stage.resize(ncells, photo, joint);
      for (std::size_t r = 0; r < rad.patches.size(); ++r) {
        const auto it = patch_by_id.find(rad.patches[r].patch_id);
        if (it == patch_by_id.end()) throw std::runtime_error("RadiationRuntime: record without hydro patch");
        // Radiation cells are x-fastest lattice positions; the patch's gas rows
        // may be stored in any order, so each row is placed by its geometry.
        const std::uint32_t first = state.patches.first_cell[it->second];
        const std::size_t count = cell_base[r + 1U] - cell_base[r];
        if (std::size_t{first} + count > state.gas_cells.size() || std::size_t{first} + count > state.cells.size()) {
          throw std::out_of_range("RadiationRuntime: gas row out of range");
        }
        const amr::PatchDescriptor patch = amr::patchDescriptorFromStateRow(state, it->second);
        const auto unset = std::numeric_limits<std::uint32_t>::max();
        const auto placed = gas_const.row.begin() + static_cast<std::ptrdiff_t>(cell_base[r]);
        std::fill_n(placed, count, unset);
        for (std::uint32_t row = first; row < first + count; ++row) {
          const std::size_t at = amr::patchLocalCellForRow(state, patch, row, "RadiationRuntime").linear_index;
          if (at >= count || placed[static_cast<std::ptrdiff_t>(at)] != unset) {
            throw std::runtime_error("RadiationRuntime: gas rows do not cover the patch lattice once");
          }
          placed[static_cast<std::ptrdiff_t>(at)] = row;
        }
        for (std::size_t c0 = 0; c0 < count; ++c0) {
          const std::size_t k = cell_base[r] + c0;
          const std::uint32_t row = gas_const.row[k];
          const double rho = in.frame_end.properDensity(state.gas_cells.density_code[row]);
          const double uu = state.gas_cells.internal_energy_code[row];
          const double tt = state.gas_cells.temperature_code[row];
          if (!(rho > 0.0) || !(uu > 0.0) || (!photo && !(tt > 0.0))) {
            throw std::runtime_error("RadiationRuntime: coupled cell has non-positive density/energy/temperature cache");
          }
          gas_const.density[k] = rho;
          if (!photo) gas_const.tpu[k] = tt / uu;
          const double vx = state.gas_cells.velocity_x_peculiar[row];
          const double vy = state.gas_cells.velocity_y_peculiar[row];
          const double vz = state.gas_cells.velocity_z_peculiar[row];
          gas.etot[k] = 0.0;  // R02: increment lane (opening state read from the canonical row)
          gas.px[k] = 0.0;
          gas.py[k] = 0.0;
          gas.pz[k] = 0.0;
          if (photo) {
            const double mass = physics::compositionGasMass(state.gas_composition, row);
            const double rho_cgs = rho * m_settings.coupling.density_cgs_per_code;
            if (!(mass > 0.0)) throw std::runtime_error("RadiationRuntime: photochemistry cell without gas mass");
            for (std::size_t a = 0; a < 3; ++a) {
              const double lane = state.gas_composition.value(
                  layout->speciesLane(static_cast<std::size_t>(k_absorber_species[a])), row);
              if (!(lane >= 0.0) || !std::isfinite(lane)) {
                throw std::runtime_error("RadiationRuntime: negative or non-finite absorber lane");
              }
              const double amu = physics::chemicalSpeciesInfo(k_absorber_species[a]).mass_amu;
              gas.absorber[a][k] = lane / mass * rho_cgs / (amu * k_amu_g) * a_end3;  // comoving cm^-3
            }
          }
        }
      }
    }
  } catch (const std::exception& e) {
    local_error = e.what();
  }
  if (!agree(local_error.empty())) {
    throw std::runtime_error("RadiationRuntime: collective interval admission refused before any exchange: " +
                             (local_error.empty() ? std::string("refused on a peer rank") : local_error));
  }
  RadiationTransportSettings transport = m_settings.transport;
  transport.governor = m_settings.governor;
  const RadiationTopology topology(rad, transport);  // collective, phase-agreed (A05-05)
  const RadiationLevelSolver solver(rad, topology, transport);

  auto value_index = [&](std::size_t r, std::uint32_t g, std::size_t c0) {
    const std::size_t nc = cell_base[r + 1U] - cell_base[r];
    return static_cast<std::size_t>(rad.patches[r].value_offset) + static_cast<std::size_t>(g) * nc + c0;
  };
  std::span<double> sc_e(group_scratch.data(), ng);
  std::span<std::array<double, 3>> sc_g(flux_scratch.data(), ng);
  std::span<double> sc_work(group_scratch.data() + 4U * ng, 2U * ng);
  std::uint64_t capped_solves = 0U;
  // Scalar photochemistry energy tallies of the current substep, carried
  // with the same PD-ARS weights as the cell lanes (stage 1 halved by the
  // blend), added to the report only when the substep is accepted.
  struct PhotoTally {
    double ionization_erg = 0.0;
    double representation_erg = 0.0;
    double pressure_work_erg = 0.0;
    double recombination_emission_erg = 0.0;
    double cooling_erg = 0.0;
    double background_erg = 0.0;  // heating plus ionization energy from the UV background
    double absorbed_erg = 0.0;  // measured on the radiation lanes around each solve
    double rounding_erg = 0.0;  // carried: lane difference minus the solver's exchange
    void halve() noexcept {
      absorbed_erg *= 0.5;
      rounding_erg *= 0.5;
      recombination_emission_erg *= 0.5;
      cooling_erg *= 0.5;
      background_erg *= 0.5;
      ionization_erg *= 0.5;
      representation_erg *= 0.5;
      pressure_work_erg *= 0.5;
    }
  } tally;
  {
    const double length_cm3 = std::pow(m_settings.coupling.length_cm_per_code, 3.0);
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      cell_volume_cm3[r] = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
                           rad.patches[r].cell_width_z_comoving * length_cm3;  // comoving cm^3
    }
  }
  // Opening momentum density, from the unmutated canonical rows.
  auto openingMomentum = [&](std::size_t k) {
    const std::uint32_t row = gas_const.row[k];
    const double rho = gas_const.density[k];
    return std::array<double, 3>{rho * state.gas_cells.velocity_x_peculiar[row],
                                 rho * state.gas_cells.velocity_y_peculiar[row],
                                 rho * state.gas_cells.velocity_z_peculiar[row]};
  };
  // Pass 02 (R02): thermal energy density of work cell k from the increment
  // lanes and the unmutated canonical opening row (no cancellation between
  // large kinetic terms; magnetic energy never enters).
  auto thermalDensity = [&](const GasVar& gw, std::size_t k) {
    const std::uint32_t row = gas_const.row[k];
    const double rho = gas_const.density[k];
    const auto [p0x, p0y, p0z] = openingMomentum(k);
    const double dpx = gw.px[k];
    const double dpy = gw.py[k];
    const double dpz = gw.pz[k];
    const double dk = (p0x * dpx + p0y * dpy + p0z * dpz + 0.5 * (dpx * dpx + dpy * dpy + dpz * dpz)) / rho;
    return rho * state.gas_cells.internal_energy_code[row] + gw.etot[k] - dk;
  };
  // Implicit local solve U - alpha S(U) = U_rhs at scale factor a (pure
  // local: no collective inside).
  bool stage_inadmissible = false;  // this rank, current substep attempt
  auto solveLocal = [&](RadiationWorkState& w, GasVar& gw, double alpha, double a) -> bool {
    if (!coupled) return true;
    const double a3 = a * a * a;
    const double a4 = a3 * a;
    for (std::size_t r = 0; r < rad.patches.size(); ++r) {
      for (std::size_t c0 = 0; c0 < cell_base[r + 1U] - cell_base[r]; ++c0) {
        const std::size_t k = cell_base[r] + c0;
        const double rho = gas_const.density[k];
        if (!photo) {
          RadiationMatterCell cell;
          cell.density = rho;
          cell.temperature_per_specific_energy = gas_const.tpu[k];
          const std::array<double, 3> p0 = openingMomentum(k);
          cell.velocity = {(p0[0] + gw.px[k]) / rho, (p0[1] + gw.py[k]) / rho, (p0[2] + gw.pz[k]) / rho};
          cell.specific_internal_energy = thermalDensity(gw, k) / rho;
          if (!(cell.specific_internal_energy > 0.0)) return false;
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
          continue;
        }
        bool negative_energy = false;
        for (std::uint32_t g = 0; g < ng; ++g) {
          const std::size_t vi = value_index(r, g, c0);
          // A transport stage can leave a negative energy below the smallest
          // normal double (underflow far from any source); it is zero.
          if (w.e[vi] < 0.0 && -w.e[vi] < std::numeric_limits<double>::min()) {
            w.e[vi] = w.gx[vi] = w.gy[vi] = w.gz[vi] = 0.0;
          }
          sc_e[g] = w.e[vi] / a4;
          sc_g[g] = {w.gx[vi] / a4, w.gy[vi] / a4, w.gz[vi] / a4};
          negative_energy = negative_energy || sc_e[g] < 0.0;
        }
        // An unsplit transport stage can leave a round-off negative energy
        // ahead of a front. The local solve cannot take it: mark the stage
        // inadmissible so the first-order fallback replaces it.
        if (negative_energy) {
          stage_inadmissible = true;
          continue;
        }
        PhotochemistryCell cell;
        cell.density_code = rho;
        const std::array<double, 3> p0 = openingMomentum(k);
        cell.momentum_code = {p0[0] + gw.px[k], p0[1] + gw.py[k], p0[2] + gw.pz[k]};
        const std::array<double, 3> p_in = cell.momentum_code;
        for (std::size_t a = 0; a < 3; ++a) cell.absorber_cm3[a] = gw.absorber[a][k] / a3;
        if (m_settings.joint_recombination) {
          // Nuclei and the species outside the H/He ions are read from the
          // opening composition; the stage conserves them.
          const std::uint32_t row = gas_const.row[k];
          const double mass = physics::compositionGasMass(state.gas_composition, row);
          const double rho_cgs = rho * m_settings.coupling.density_cgs_per_code;
          auto number = [&](physics::ChemicalSpecies sp) {
            const double lane = state.gas_composition.value(layout->speciesLane(static_cast<std::size_t>(sp)), row);
            return lane / mass * rho_cgs / (physics::chemicalSpeciesInfo(sp).mass_amu * k_amu_g);
          };
          using Sp = physics::ChemicalSpecies;
          cell.joint_recombination = true;
          // The absorbers are comoving counts seen at this stage's a; the
          // composition-derived totals are at the end of the interval.
          const double to_stage = a_end3 / a3;
          cell.hydrogen_total_cm3 = (number(Sp::kHI) + number(Sp::kHII)) * to_stage;
          cell.helium_total_cm3 = (number(Sp::kHeI) + number(Sp::kHeII) + number(Sp::kHeIII)) * to_stage;
          const double n_hm = number(Sp::kHm) * to_stage;
          const double n_h2p = number(Sp::kH2p) * to_stage;
          cell.other_particles_cm3 = number(Sp::kH2) * to_stage + n_h2p + n_hm;
          cell.extra_electron_cm3 = std::max(n_h2p - n_hm, 0.0);
          // Thermal energy of the stage right-hand side, proper at this a.
          cell.thermal_energy_erg_cm3 =
              thermalDensity(gw, k) * m_settings.coupling.energy_density_cgs_per_code * a_end3 / a3;
          if (!(cell.thermal_energy_erg_cm3 > 0.0)) return false;
          cell.compton_t_cmb0_k = m_settings.compton_t_cmb0_k;
          cell.redshift = 1.0 / a - 1.0;
          const physics::UvBackgroundRates& uvb = in.background;
          cell.background_gamma_s = {uvb.gamma_hi_s, uvb.gamma_hei_s, uvb.gamma_heii_s};
          cell.background_heat_erg_s = {uvb.heat_hi_erg_s, uvb.heat_hei_erg_s, uvb.heat_heii_erg_s};
          cell.background_self_shielding = in.background_self_shielding;
        }
        double energy_before = 0.0;
        for (std::uint32_t g = 0; g < ng; ++g) {
          energy_before += sc_e[g];
          energy_change[g] = sc_e[g];
        }
        const PhotochemistryResult res = solvePhotochemistryImplicit(cell, m_settings.spectrum, sc_e, sc_g, alpha,
                                                                     m_settings.coupling, sc_work);
        report.newton_iterations += res.iterations;
        if (!res.converged) return false;
        capped_solves += res.capped_absorbers;
        for (std::uint32_t g = 0; g < ng; ++g) {
          const std::size_t vi = value_index(r, g, c0);
          // The solve works in cgs. An energy below the smallest normal double
          // there has lost its digits, E and F each on its own, and can end
          // outside the light cone at any step size: it is zero.
          if (sc_e[g] * m_settings.coupling.energy_density_cgs_per_code < std::numeric_limits<double>::min()) {
            w.e[vi] = w.gx[vi] = w.gy[vi] = w.gz[vi] = 0.0;
            continue;
          }
          w.e[vi] = sc_e[g] * a4;
          w.gx[vi] = sc_g[g][0] * a4;
          w.gy[vi] = sc_g[g][1] * a4;
          w.gz[vi] = sc_g[g][2] * a4;
        }
        gw.px[k] += cell.momentum_code[0] - p_in[0];
        gw.py[k] += cell.momentum_code[1] - p_in[1];
        gw.pz[k] += cell.momentum_code[2] - p_in[2];
        for (std::size_t a = 0; a < 3; ++a) {
          gw.absorber[a][k] = cell.absorber_cm3[a] * a3;
          gw.events[a][k] += res.events_cm3[a] * a3;
          if (joint) {
            gw.recombinations[a][k] += res.recombinations_cm3[a] * a3;
            gw.collisions[a][k] += res.collisions_cm3[a] * a3;
            gw.background[a][k] += res.background_cm3[a] * a3;
          }
        }
        if (joint) gw.cooling[k] += res.cooling_energy_erg_cm3 * a3;
        // Gas total energy gains the photoheating (the impulse's kinetic
        // energy is part of it), less the collisional ionization energy and
        // the radiated cooling in joint mode; converted to the frame_end
        // proper energy density through the comoving count.
        const double heat_comoving = res.photoheating_erg_cm3 * a3;
        gw.heat[k] += heat_comoving;
        gw.photons[k] += res.photons_absorbed_cm3 * a3;
        const double gain_comoving =
            heat_comoving +
            (res.background_heating_erg_cm3 - res.collisional_energy_erg_cm3 - res.cooling_energy_erg_cm3) * a3;
        gw.etot[k] += gain_comoving / a_end3 / m_settings.coupling.energy_density_cgs_per_code;
        // Group by group, so the differences are not lost in a large sum.
        double lost = 0.0;
        for (std::uint32_t g = 0; g < ng; ++g) lost += energy_change[g] - sc_e[g];
        lost *= m_settings.coupling.energy_density_cgs_per_code;
        // Matter absorbs c/c_hat times what the reduced-light-speed moments lose.
        const double matter_per_moment = m_settings.coupling.c_code / m_settings.coupling.c_hat_code;
        lost *= matter_per_moment;
        // The solver rewrites each group through photon numbers, which rounds
        // even when almost nothing is absorbed. That rounding is bounded by a
        // few ulp of the energy this solve touched: verify it here, solve by
        // solve, and carry it so it cannot add up in the interval ledger.
        // Only the photon side of the exchange: recombinations, collisions and
        // cooling move gas energy and take nothing from the radiation.
        const double exchanged = res.transported_ionization_energy_erg_cm3 + res.photoheating_erg_cm3 +
                                 res.representation_energy_erg_cm3;
        // The last term covers subnormal energies.
        const double touched =
            matter_per_moment * energy_before * m_settings.coupling.energy_density_cgs_per_code + std::abs(exchanged);
        if (!(std::abs(lost - exchanged) <=
              8.0 * std::numeric_limits<double>::epsilon() * touched + std::numeric_limits<double>::min())) {
          throw std::runtime_error("RadiationRuntime: the radiation lost in a photochemistry solve does not match "
                                   "the energy the solver exchanged");
        }
        tally.absorbed_erg += lost * a3 * cell_volume_cm3[r];
        tally.rounding_erg += (lost - exchanged) * a3 * cell_volume_cm3[r];
        tally.ionization_erg += res.ionization_energy_erg_cm3 * a3 * cell_volume_cm3[r];
        tally.recombination_emission_erg += res.recombination_emission_erg_cm3 * a3 * cell_volume_cm3[r];
        tally.cooling_erg += res.cooling_energy_erg_cm3 * a3 * cell_volume_cm3[r];
        double background_erg = res.background_heating_erg_cm3;
        for (std::size_t a = 0; a < 3; ++a) background_erg += res.background_cm3[a] * std::array{k_ionization_potential_hi_ev, k_ionization_potential_hei_ev,
                                                          k_ionization_potential_heii_ev}[a] * k_ev_erg;
        tally.background_erg += background_erg * a3 * cell_volume_cm3[r];
        tally.representation_erg += res.representation_energy_erg_cm3 * a3 * cell_volume_cm3[r];
        tally.pressure_work_erg += res.pressure_work_erg_cm3 * a3 * cell_volume_cm3[r];
        if (!(thermalDensity(gw, k) / rho > 0.0)) return false;
      }
    }
    return true;
  };
  // Order C3: run rank-local work that may throw and agree on the outcome
  // before anyone reaches the next collective. A thrown error stops every rank;
  // a false return (non-convergence) stays retryable.
  auto guarded = [&](const char* phase, const auto& work) -> bool {
    bool ok = false;
    std::string error;
    std::exception_ptr failure;
    try {
      ok = work();
      // After the work: the work may itself contain collectives, which every
      // rank must still enter.
      physics::bhMaybeInjectCollectiveFault(phase, rank);
    } catch (const std::exception& e) {
      failure = std::current_exception();
      error = e.what();
      if (error.empty()) error = "unspecified exception";
    }
    // A communicator fault is terminal: rethrow it unchanged, with no vote.
    core::rethrowTerminalCommunicatorFault(failure);
    std::uint64_t verdict = !error.empty() ? 2U : (ok ? 0U : 1U);
    if (distributed) verdict = mpi->allreduceMaxUint64(verdict);
    if (verdict == 2U) {
      throw std::runtime_error(std::string("RadiationRuntime: ") + phase +
                               " failed; nothing was committed on any rank: " +
                               (error.empty() ? std::string("failed on a peer rank") : error));
    }
    return verdict == 0U;
  };
  auto rateWithSources = [&](const RadiationWorkState& w, double inv_a, bool first_order, RadiationWorkState& out,
                             RadiationStageDiagnostics& diag) {
    if (!solver.transportRate(w, inv_a, first_order, out, diag)) return false;
    for (const auto& [index, value] : source_terms) out.e[index] += value;
    return true;
  };

  const double total = in.dt_proper_code;
  double t = 0.0;
  std::uint32_t retries_left = m_settings.config.max_retries;
  double h_next = 0.0;
  if (workspace_reservation.pending()) workspace_reservation.commit();
  // Low-storage PD-ARS (M02). With U_rhs = U^n + h T(U^n) and the stage-1
  // solve U*, S(U*) = (U* - U_rhs)/h, so the second-stage right-hand side
  //   U^n + h/2 [T(U^n) + T(U*)] + h/2 S(U*)  ==  (U^n + U*)/2 + h/2 T(U*)
  // exactly (algebraic identity). Three four-lane states suffice: u (accepted,
  // kept intact until the substep is agreed), ustar (stage 1, then overwritten
  // in place by the stage-2 right-hand side AFTER T(U*) has been evaluated
  // into `rate`), and rate (T(U^n), then reused for T(U*)). The matter blend
  // is the same identity on the gas lanes (GasVar::blendHalfWith).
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
    // Pass 02 (D05): one diagnostic record per transport evaluation; only the
    // accepted path's records are integrated, with that path's weights.
    RadiationStageDiagnostics diag;   // T(U^n)
    RadiationStageDiagnostics diag1;  // T(U*) (PD-ARS second stage)
    RadiationStageDiagnostics fdiag;  // first-order fallback T_f(U^n)
    enum class AcceptedPath { kPdArs, kExplicit, kFallback } path = AcceptedPath::kPdArs;
    stage_inadmissible = false;
    bool ok = guarded("radiation.transport", [&] { return rateWithSources(u, 1.0 / a0, false, rate, diag); });
    for (std::size_t i = 0; i < nvalues; ++i) {
      ustar.e[i] = u.e[i] + h * rate.e[i];
      ustar.gx[i] = u.gx[i] + h * rate.gx[i];
      ustar.gy[i] = u.gy[i] + h * rate.gy[i];
      ustar.gz[i] = u.gz[i] + h * rate.gz[i];
    }
    if (coupled) gas_stage.assignFrom(gas);
    tally = PhotoTally{};
    if (ok && m_settings.config.integrator == core::RtIntegratorConfig::kExplicitReference) {
      path = AcceptedPath::kExplicit;
      ok = guarded("radiation.local_solve", [&] { return solveLocal(ustar, gas_stage, h, a1); });
    } else if (ok) {
      ok = guarded("radiation.local_solve", [&] { return solveLocal(ustar, gas_stage, h, a1); });
      if (ok) {
        ok = guarded("radiation.transport", [&] { return rateWithSources(ustar, 1.0 / a1, false, rate, diag1); });
      }
      if (ok) {
        for (std::size_t i = 0; i < nvalues; ++i) {
          ustar.e[i] = 0.5 * (u.e[i] + ustar.e[i]) + 0.5 * h * rate.e[i];
          ustar.gx[i] = 0.5 * (u.gx[i] + ustar.gx[i]) + 0.5 * h * rate.gx[i];
          ustar.gy[i] = 0.5 * (u.gy[i] + ustar.gy[i]) + 0.5 * h * rate.gy[i];
          ustar.gz[i] = 0.5 * (u.gz[i] + ustar.gz[i]) + 0.5 * h * rate.gz[i];
        }
        if (coupled) gas_stage.blendHalfWith(gas);
        tally.halve();
        ok = guarded("radiation.local_solve", [&] { return solveLocal(ustar, gas_stage, 0.5 * h, a1); });
      }
    }
    std::uint64_t bad = 0U;
    if (ok && !agree(solver.admissible(ustar, bad) && !stage_inadmissible)) {
      // Whole-stage first-order GLF fallback (explicit part), then re-solve
      // (taken by every rank when any rank is inadmissible).
      ++report.first_order_fallbacks;
      if (coupled) gas_stage.assignFrom(gas);
      tally = PhotoTally{};
      stage_inadmissible = false;
      path = AcceptedPath::kFallback;
      ok = guarded("radiation.transport", [&] { return rateWithSources(u, 1.0 / a0, true, rate, fdiag); });
      if (ok) {
        for (std::size_t i = 0; i < nvalues; ++i) {
          ustar.e[i] = u.e[i] + h * rate.e[i];
          ustar.gx[i] = u.gx[i] + h * rate.gx[i];
          ustar.gy[i] = u.gy[i] + h * rate.gy[i];
          ustar.gz[i] = u.gz[i] + h * rate.gz[i];
        }
        ok = guarded("radiation.local_solve",
                     [&] { return solveLocal(ustar, gas_stage, h, a1) && !stage_inadmissible && solver.admissible(ustar, bad); });
      }
    }
    if (static_cast<std::uint32_t>(report.retries) < m_settings.test_rejected_substeps) ok = false;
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
      h_next = 0.5 * h;  // u and gas were never modified by the rejected substep
      continue;
    }
    // Cosmological edge transfer (exact exponential, H at the substep midpoint).
    const double hubble = in.hubble_begin_code + 0.5 * (frac0 + frac1) * (in.hubble_end_code - in.hubble_begin_code);
    if (hubble > 0.0 && !m_settings.spectrum.grey) (void)guarded("radiation.redshift", [&] {
        RadiationRedshiftLedger ledger;
        std::span<double> e(group_scratch.data(), ng);
        std::span<double> gx(group_scratch.data() + ng, ng);
        std::span<double> gy(group_scratch.data() + 2U * ng, ng);
        std::span<double> gz(group_scratch.data() + 3U * ng, ng);
        for (std::size_t r = 0; r < rad.patches.size(); ++r) {
          const double vol = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
              rad.patches[r].cell_width_z_comoving;
          for (std::size_t c0 = 0; c0 < cell_base[r + 1U] - cell_base[r]; ++c0) {
            for (std::uint32_t g = 0; g < ng; ++g) {
              const std::size_t vi = value_index(r, g, c0);
              e[g] = ustar.e[vi];
              gx[g] = ustar.gx[vi];
              gy[g] = ustar.gy[vi];
              gz[g] = ustar.gz[vi];
            }
            applyFrequencyRedshiftCell(m_settings.spectrum, hubble, h, e, gx, gy, gz, vol, ledger);
            for (std::uint32_t g = 0; g < ng; ++g) {
              const std::size_t vi = value_index(r, g, c0);
              ustar.e[vi] = e[g];
              ustar.gx[vi] = gx[g];
              ustar.gy[vi] = gy[g];
              ustar.gz[vi] = gz[g];
            }
          }
        }
        report.redshift_leaked_comoving_energy += ledger.leaked_comoving_energy;
        return true;
    });
    report.emitted_comoving_energy += emitted_rate_volume * h;
    report.emitted_physical_comoving_energy += emitted_physical_rate_volume * h;
    report.photo_ionization_energy_erg += tally.ionization_erg;
    report.photo_representation_energy_erg += tally.representation_erg;
    report.photo_pressure_work_erg += tally.pressure_work_erg;
    report.photo_recombination_emission_erg += tally.recombination_emission_erg;
    report.photo_cooling_energy_erg += tally.cooling_erg;
    report.photo_background_energy_erg += tally.background_erg;
    report.photo_absorbed_energy_erg += tally.absorbed_erg - tally.rounding_erg;
    report.photo_rounding_energy_erg += tally.rounding_erg;
    switch (path) {
      case AcceptedPath::kPdArs:
        report.boundary_outflow_comoving_energy +=
            0.5 * h * (diag.boundary_energy_outflow_code + diag1.boundary_energy_outflow_code);
        for (int q = 0; q < 3; ++q) {
          report.boundary_flux_outflow_comoving[q] +=
              0.5 * h * (diag.boundary_flux_outflow_code[q] + diag1.boundary_flux_outflow_code[q]);
        }
        report.hll_fallback_faces += diag.hll_fallback_faces + diag1.hll_fallback_faces;
        break;
      case AcceptedPath::kExplicit:
        report.boundary_outflow_comoving_energy += h * diag.boundary_energy_outflow_code;
        for (int q = 0; q < 3; ++q) report.boundary_flux_outflow_comoving[q] += h * diag.boundary_flux_outflow_code[q];
        report.hll_fallback_faces += diag.hll_fallback_faces;
        break;
      case AcceptedPath::kFallback:
        report.boundary_outflow_comoving_energy += h * fdiag.boundary_energy_outflow_code;
        for (int q = 0; q < 3; ++q) report.boundary_flux_outflow_comoving[q] += h * fdiag.boundary_flux_outflow_code[q];
        report.hll_fallback_faces += fdiag.hll_fallback_faces;
        break;
    }
    // A state is admissible up to 1e-12 over the light cone. Put an accepted
    // one back on the cone, or a front hands the excess from cell to cell
    // until a neighbour exceeds the tolerance, at any step size.
    for (std::size_t i = 0; i < nvalues; ++i) {
      const double limit = m_settings.coupling.c_hat_code * ustar.e[i];
      const double norm = std::hypot(ustar.gx[i], ustar.gy[i], ustar.gz[i]);
      if (norm > limit && norm > 0.0) {
        const double keep = std::max(limit, 0.0) / norm;
        ustar.gx[i] *= keep;
        ustar.gy[i] *= keep;
        ustar.gz[i] *= keep;
      }
    }
    std::swap(u, ustar);  // accept: no copy
    if (coupled) std::swap(gas, gas_stage);
    t += h;
    h_next = 0.0;
    ++report.substeps;
  }
  report.capped_absorber_solves = capped_solves;

  // Pass 03 (E01): local signed increments per cell (compensated), never a
  // difference of interval totals. Radiation: energy and evolved flux G.
  CompensatedSum d_erad;
  CompensatedSum abs_erad_after;
  std::array<CompensatedSum, 3> d_grad;
  for (std::size_t r = 0; r < rad.patches.size(); ++r) {
    const double vol = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
        rad.patches[r].cell_width_z_comoving;
    const std::size_t nc = cell_base[r + 1U] - cell_base[r];
    for (std::uint32_t g = 0; g < ng; ++g) {
      for (std::size_t c0 = 0; c0 < nc; ++c0) {
        const std::size_t vi = value_index(r, g, c0);
        d_erad.add((u.e[vi] - rad.energy_density_comoving[vi]) * vol);
        abs_erad_after.add(u.e[vi] * vol);
        d_grad[0].add((u.gx[vi] - rad.flux_x_comoving[vi] * ch / c) * vol);
        d_grad[1].add((u.gy[vi] - rad.flux_y_comoving[vi] * ch / c) * vol);
        d_grad[2].add((u.gz[vi] - rad.flux_z_comoving[vi] * ch / c) * vol);
      }
    }
  }
  report.radiation_energy_change_comoving = d_erad.value();

  // Stage the atomic commit: gas exchange (compact increments), composition
  // transfers (photochemistry) and radiation lanes. Every local validation
  // happens here, its verdict is agreed by all ranks, then the global signed
  // ledger is reduced and gated identically on every rank; nothing is mutated
  // (pass 03 E03: publication is the separate noexcept publishInterval).
  using GasDelta = RadiationIntervalCandidate::GasDelta;
  using SpeciesTransfer = RadiationIntervalCandidate::SpeciesTransfer;
  std::vector<GasDelta>& gas_deltas = candidate.gas_deltas;
  std::vector<SpeciesTransfer>& transfers = candidate.transfers;
  CompensatedSum d_egas;
  CompensatedSum abs_d_egas;
  std::array<CompensatedSum, 3> d_pgas;
  CompensatedSum abs_d_pgas;
  CompensatedSum gross_events;
  CompensatedSum gross_recombinations;
  CompensatedSum gross_collisions;
  CompensatedSum gross_background;
  CompensatedSum net_ionizations;         // committed: lane plus remainder change
  CompensatedSum solver_net_ionizations;  // from the solver's final absorbers
  CompensatedSum absorber_count;  // scale of the lane round-off floor
  CompensatedSum chemical_erg;    // ionization energy change of the committed lanes
  CompensatedSum absorber_erg;    // ionization energy scale of its round-off floor
  local_error.clear();
  try {
    if (coupled) {
      gas_deltas.reserve(cell_base.back());
      if (photo) {
        transfers.reserve(cell_base.back());
        if (rad.species_remainder_mass_code.empty()) {
          candidate.fresh_species_remainder.assign(
              cell_base.back() * core::RadiationMomentSoa::k_species_remainder_count, 0.0);
        }
      }
      // Pass 02 (D04): the report's touched-row list is sized BEFORE the
      // collective commit vote; publication allocates nothing.
      report.touched_gas_rows.reserve(cell_base.back());
      const double length_cm3 = std::pow(m_settings.coupling.length_cm_per_code, 3.0);
      for (std::size_t r = 0; r < rad.patches.size(); ++r) {
        const double vol_comoving = rad.patches[r].cell_width_x_comoving * rad.patches[r].cell_width_y_comoving *
                                    rad.patches[r].cell_width_z_comoving;
        const double vol = in.frame_end.properVolume(vol_comoving);
        const double vol_comoving_cm3 = vol_comoving * length_cm3;
        for (std::size_t k = cell_base[r]; k < cell_base[r + 1U]; ++k) {
          const std::uint32_t row = gas_const.row[k];
          // Opening gas state re-read from the (unmutated) canonical rows: no
          // interval-long gas copy is kept (M02).
          const double rho = gas_const.density[k];
          const double uu = state.gas_cells.internal_energy_code[row];
          const double vx = state.gas_cells.velocity_x_peculiar[row];
          const double vy = state.gas_cells.velocity_y_peculiar[row];
          const double vz = state.gas_cells.velocity_z_peculiar[row];
          GasDelta d;
          d.row = row;
          d.energy = gas.etot[k] * vol;  // R02: increment lane
          d.momentum = {gas.px[k] * vol, gas.py[k] * vol, gas.pz[k] * vol};
          d_egas.add(d.energy);
          abs_d_egas.add(std::abs(d.energy));
          for (int q = 0; q < 3; ++q) {
            d_pgas[q].add(d.momentum[q]);
            abs_d_pgas.add(std::abs(d.momentum[q]));
          }
          if (d.energy != 0.0 || d.momentum[0] != 0.0 || d.momentum[1] != 0.0 || d.momentum[2] != 0.0) {
            // Validate the committed state now (same arithmetic as publish):
            // u' = u + (dE - (m v.dp + |dp|^2/2)/m)/m, the well-conditioned
            // form of (E' - |p'|^2/2m)/m at fixed mass (R02).
            const double m = state.cells.mass_code[row];
            const double dk = (m * (vx * d.momentum[0] + vy * d.momentum[1] + vz * d.momentum[2]) +
                               0.5 * (d.momentum[0] * d.momentum[0] + d.momentum[1] * d.momentum[1] +
                                      d.momentum[2] * d.momentum[2])) / m;
            const double u_new = uu + (d.energy - dk) / m;
            if (!(m > 0.0) || !(u_new > 0.0) || !std::isfinite(u_new)) {
              throw std::runtime_error("RadiationRuntime: matter exchange would leave a non-positive internal "
                                       "energy at row " + std::to_string(row));
            }
            gas_deltas.push_back(d);
            report.touched_gas_rows.push_back(row);
          }
          if (!photo) continue;
          // Composition transfer from the final absorber state; element and
          // charge conservation are exact (HI/HII and HeI/HeII/HeIII share
          // their nuclear mass), absorbers are non-negative by construction.
          const double mass = physics::compositionGasMass(state.gas_composition, row);
          const double rho_cgs = rho * m_settings.coupling.density_cgs_per_code;
          auto lane = [&](physics::ChemicalSpecies sp) {
            return state.gas_composition.value(layout->speciesLane(static_cast<std::size_t>(sp)), row);
          };
          auto to_mass = [&](double n_comoving, physics::ChemicalSpecies sp) {
            return n_comoving / a_end3 * physics::chemicalSpeciesInfo(sp).mass_amu * k_amu_g / rho_cgs * mass;
          };
          SpeciesTransfer tr;
          tr.row = row;
          const double hi0 = lane(physics::ChemicalSpecies::kHI);
          const double hei0 = lane(physics::ChemicalSpecies::kHeI);
          const double heii0 = lane(physics::ChemicalSpecies::kHeII);
          const double hi1 = to_mass(gas.absorber[0][k], physics::ChemicalSpecies::kHI);
          const double hei1 = to_mass(gas.absorber[1][k], physics::ChemicalSpecies::kHeI);
          const double heii1 = to_mass(gas.absorber[2][k], physics::ChemicalSpecies::kHeII);
          const double d_h = hi0 - hi1;
          const double d_he1 = hei0 - hei1;
          const double d_he2 = heii0 + d_he1 - heii1;
          const double tol = 1.0e-12 * mass;
          // Pass 03: with joint recombination the net transfer may be a
          // recombination (negative d); product lanes must stay >= 0.
          const bool joint = m_settings.joint_recombination;
          const bool sign_ok = joint
              ? (lane(physics::ChemicalSpecies::kHII) + d_h >= -tol && lane(physics::ChemicalSpecies::kHeIII) + d_he2 >= -tol)
              : !(d_h < -tol || d_he1 < -tol || d_he2 < -tol);
          if (!(hi1 >= 0.0 && hei1 >= 0.0 && heii1 >= 0.0) || !sign_ok ||
              !std::isfinite(d_h + d_he1 + d_he2)) {
            throw std::runtime_error("RadiationRuntime: photochemistry transfer is not a non-negative ionization "
                                     "at row " + std::to_string(row));
          }
          // The committed species come from the solver's photon events (net of
          // recombinations), not from differences of rounded species values:
          // what a lane cannot hold stays in the cell's remainder.
          auto event_mass = [&](std::size_t a, physics::ChemicalSpecies sp) {
            return to_mass(
                gas.events[a][k] +
                    (joint ? gas.collisions[a][k] + gas.background[a][k] - gas.recombinations[a][k] : 0.0),
                sp);
          };
          const double m_hi = event_mass(0U, physics::ChemicalSpecies::kHI);
          const double m_hei = event_mass(1U, physics::ChemicalSpecies::kHeI);
          const double m_heii = event_mass(2U, physics::ChemicalSpecies::kHeII);
          tr.cell = static_cast<std::uint32_t>(k);
          tr.event_mass = {m_hi, m_hei, m_heii};
          std::array<double, 5> value{hi0, lane(physics::ChemicalSpecies::kHII), hei0, heii0,
                                      lane(physics::ChemicalSpecies::kHeIII)};
          std::array<double, 5> rest{};
          if (!rad.species_remainder_mass_code.empty()) {
            std::copy_n(rad.species_remainder_mass_code.begin() + static_cast<std::ptrdiff_t>(5U * k), 5U,
                        rest.begin());
          }
          const std::array<double, 3> recorded = applyPhotoEvents(value, rest, tr.event_mass);
          const double recorded_h = recorded[0];
          const double recorded_he1 = recorded[1];
          const double recorded_he2 = recorded[2];
          if (m_hi != 0.0 || m_hei != 0.0 || m_heii != 0.0) transfers.push_back(tr);
          // Volume-weighted counts (A05-03): comoving density x comoving cm^3.
          auto count = [&](double h_mass, double he1_mass, double he2_mass) {
            return (h_mass / (physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHI).mass_amu * k_amu_g) +
                    he1_mass / (physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHeI).mass_amu * k_amu_g) +
                    he2_mass / (physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHeII).mass_amu * k_amu_g)) /
                   mass * rho_cgs * a_end3 * vol_comoving_cm3;
          };
          net_ionizations.add(count(recorded_h, recorded_he1, recorded_he2));
          solver_net_ionizations.add(count(d_h, d_he1, d_he2));
          {
            const double count_per_mass = 1.0 / mass * rho_cgs * a_end3 * vol_comoving_cm3 / k_amu_g;
            const double m_h = physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHI).mass_amu;
            const double m_he = physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHeI).mass_amu;
            chemical_erg.add((recorded_h / m_h * k_ionization_potential_hi_ev +
                              recorded_he1 / m_he * k_ionization_potential_hei_ev +
                              recorded_he2 / m_he * k_ionization_potential_heii_ev) * count_per_mass * k_ev_erg);
            absorber_erg.add((hi0 / m_h * k_ionization_potential_hi_ev + hei0 / m_he * k_ionization_potential_hei_ev +
                              heii0 / m_he * k_ionization_potential_heii_ev) * count_per_mass * k_ev_erg);
          }
          for (std::size_t a = 0; a < 3; ++a) {
            gross_events.add(gas.events[a][k] * vol_comoving_cm3);
            if (joint) {
              gross_recombinations.add(gas.recombinations[a][k] * vol_comoving_cm3);
              gross_collisions.add(gas.collisions[a][k] * vol_comoving_cm3);
              gross_background.add(gas.background[a][k] * vol_comoving_cm3);
            }
          }
          absorber_count.add((hi0 / (physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHI).mass_amu * k_amu_g) +
                              (hei0 + heii0) /
                                  (physics::chemicalSpeciesInfo(physics::ChemicalSpecies::kHeI).mass_amu * k_amu_g)) /
                             mass * rho_cgs * a_end3 * vol_comoving_cm3);
          report.photons_absorbed_count += gas.photons[k] * vol_comoving_cm3;
          report.photoheating_erg += gas.heat[k] * vol_comoving_cm3;
        }
      }
      report.photo_events_count = gross_events.value();
      report.photo_recombinations_count = gross_recombinations.value();
      report.photo_collisional_ionizations_count = gross_collisions.value();
      report.photo_background_ionizations_count = gross_background.value();
      report.photo_net_ionizations_count = net_ionizations.value();
      report.photo_chemical_energy_change_erg = chemical_erg.value();
      std::sort(report.touched_gas_rows.begin(), report.touched_gas_rows.end());
      report.gas_energy_exchange_code = d_egas.value();
      if (photo) {
        for (std::size_t i = 0; i < 5; ++i) {
          constexpr std::array<physics::ChemicalSpecies, 5> lanes{
              physics::ChemicalSpecies::kHI, physics::ChemicalSpecies::kHII, physics::ChemicalSpecies::kHeI,
              physics::ChemicalSpecies::kHeII, physics::ChemicalSpecies::kHeIII};
          candidate.species_lane[i] = layout->speciesLane(static_cast<std::size_t>(lanes[i]));
          // Pass 03 (E03): publication writes the lanes through their dense
          // spans; a sparse species lane could allocate at publish and is
          // refused here, before the vote.
          if (!state.gas_composition.laneStoredDensely(candidate.species_lane[i])) {
            throw std::runtime_error("RadiationRuntime: photochemistry species lane is not stored densely "
                                     "(atomic no-allocation publication requires dense H/He lanes)");
          }
        }
      }
    }
  } catch (const std::exception& e) {
    local_error = e.what();
  }
  if (!agree(local_error.empty())) {
    throw std::runtime_error("RadiationRuntime: collective commit refused; nothing was committed on any rank: " +
                             (local_error.empty() ? std::string("refused on a peer rank") : local_error));
  }

  // Pass 03 (E01): GLOBAL signed ledger (collective; identical on all ranks).
  {
    std::vector<double>& local = ledger_local;
    local[kDEgas] = d_egas.value();
    local[kAbsDEgas] = abs_d_egas.value();
    local[kDErad] = d_erad.value();
    local[kEradAfter] = abs_erad_after.value();
    local[kEmitted] = report.emitted_comoving_energy;
    local[kBoundary] = report.boundary_outflow_comoving_energy;
    for (int q = 0; q < 3; ++q) {
      local[kDPx + q] = d_pgas[q].value();
      local[kDGx + q] = d_grad[q].value();
      local[kBGx + q] = report.boundary_flux_outflow_comoving[q];
    }
    local[kAbsDP] = abs_d_pgas.value();
    local[kEvents] = report.photo_events_count;
    local[kPhotons] = report.photons_absorbed_count;
    local[kRecombinations] = report.photo_recombinations_count;
    local[kCollisions] = report.photo_collisional_ionizations_count;
    local[kCooling] = report.photo_cooling_energy_erg;
    local[kBackground] = report.photo_background_ionizations_count;
    local[kBackgroundEnergy] = report.photo_background_energy_erg;
    local[kNet] = report.photo_net_ionizations_count;
    local[kAbsorbers] = absorber_count.value();
    local[kSolverNet] = solver_net_ionizations.value();
    local[kAbsorbed] = report.photo_absorbed_energy_erg;
    local[kChemical] = report.photo_chemical_energy_change_erg;
    local[kEmission] = report.photo_recombination_emission_erg;
    local[kRepresentation] = report.photo_representation_energy_erg;
    // Energy held in radiation (what is left plus what was absorbed) and in the
    // ionization energy still available from the absorbers.
    const double erg_per_code = m_settings.coupling.energy_density_cgs_per_code *
                                std::pow(m_settings.coupling.length_cm_per_code, 3.0);
    local[kEnergyScale] = abs_erad_after.value() / in.scale_factor_end * erg_per_code +
                          std::abs(report.photo_absorbed_energy_erg) + absorber_erg.value() +
                          std::abs(report.photo_background_energy_erg);
    for (const double v : local) {
      if (!std::isfinite(v)) local[kDEgas] = std::numeric_limits<double>::quiet_NaN();  // poisons the global gate
    }
    const std::vector<double>& global = orderedGlobalSum(mpi, distributed, local, ledger_buffers);
    report.global_gas_energy_exchange_code = global[kDEgas];
    report.global_radiation_energy_change_comoving = global[kDErad];
    report.global_emitted_comoving_energy = global[kEmitted];
    report.global_boundary_outflow_comoving_energy = global[kBoundary];
    for (int q = 0; q < 3; ++q) {
      report.global_gas_momentum_exchange_code[q] = global[kDPx + q];
      report.global_radiation_flux_change_comoving[q] = global[kDGx + q];
      report.global_boundary_flux_outflow_comoving[q] = global[kBGx + q];
    }
    report.global_photo_events_count = global[kEvents];
    report.global_photons_absorbed_count = global[kPhotons];
    report.global_photo_recombinations_count = global[kRecombinations];
    report.global_photo_collisional_ionizations_count = global[kCollisions];
    report.global_photo_background_ionizations_count = global[kBackground];
    report.global_photo_net_ionizations_count = global[kNet];
    const bool isolated = in.scale_factor_begin == in.scale_factor_end && in.hubble_begin_code == 0.0 &&
                          in.hubble_end_code == 0.0;
    if (coupled && !photo && isolated) {
      // Comoving moment x comoving volume -> proper energy: a^3 / a^4 = 1/a.
      const double vol_scale = 1.0 / in.scale_factor_end;
      const double energy_change =
          global[kDEgas] + (c / ch) * vol_scale * (global[kDErad] - global[kEmitted] + global[kBoundary]);
      const double energy_scale = global[kAbsDEgas] +
          (c / ch) * vol_scale * (global[kEradAfter] + std::abs(global[kEmitted]) + std::abs(global[kBoundary])) +
          1.0e-300;
      report.global_energy_invariant_residual = std::abs(energy_change) / energy_scale;
      double momentum_change2 = 0.0;
      for (int q = 0; q < 3; ++q) {
        const double change = global[kDPx + q] + vol_scale / (ch * ch) * (global[kDGx + q] + global[kBGx + q]);
        momentum_change2 += change * change;
      }
      // |G| <= c_hat E, so G/c_hat^2 is bounded by E/c_hat: the radiation
      // momentum scale of the invariant.
      const double momentum_scale = global[kAbsDP] + vol_scale * global[kEradAfter] / ch + 1.0e-300;
      report.global_momentum_invariant_residual = std::sqrt(momentum_change2) / momentum_scale;
      report.rsla_invariant_residual = report.global_energy_invariant_residual;
      report.global_ledger_gated = true;
      // Identical numbers on every rank: the throw is symmetric (no rank is
      // left in a later collective).
      if (!(report.global_energy_invariant_residual <= RadiationIntervalReport::k_rsla_invariant_gate)) {
        throw std::runtime_error("RadiationRuntime: the GLOBAL closed-source invariant E_gas + (c/c_hat) E_rad does "
                                 "not close against emission and the physical-boundary ledger (residual " +
                                 std::to_string(report.global_energy_invariant_residual) + "); nothing committed");
      }
      if (!(report.global_momentum_invariant_residual <= RadiationIntervalReport::k_momentum_invariant_gate)) {
        throw std::runtime_error("RadiationRuntime: the GLOBAL momentum invariant p_gas + G/c_hat^2 does not close "
                                 "against the physical-boundary flux ledger (residual " +
                                 std::to_string(report.global_momentum_invariant_residual) + "); nothing committed");
      }
    }
    if (photo) {
      // Matter absorbs c/c_hat photons for each photon the moments lose.
      const double absorbed_by_matter = (c / ch) * global[kPhotons];
      report.photon_event_residual =
          std::abs(global[kEvents] - absorbed_by_matter) / std::max(absorbed_by_matter, 1.0e-300);
      if (global[kPhotons] > 0.0 && !(report.photon_event_residual <= 1.0e-9)) {
        throw std::runtime_error("RadiationRuntime: GLOBAL photon/ionization exchange does not close (residual " +
                                 std::to_string(report.photon_event_residual) + "); nothing committed");
      }
      // Without recombination net equals gross, so the committed species (lane
      // plus remainder) keep meeting the same 1e-9 gate against absorbed
      // photons as before C3.
      if (!joint && global[kPhotons] > 0.0 &&
          !(std::abs(global[kNet] - absorbed_by_matter) <= 1.0e-9 * absorbed_by_matter)) {
        throw std::runtime_error("RadiationRuntime: GLOBAL committed ionization does not match absorbed photons; "
                                 "nothing committed");
      }
      // Species stoichiometry: the committed composition change must equal
      // gross photo-events plus collisional ionizations minus
      // recombinations. Applies with no light too.
      // Both the committed species and the solver's final absorbers are held
      // to it.
      const double ionized = global[kEvents] + global[kCollisions] + global[kBackground];
      const double reacted = ionized - global[kRecombinations];
      const double mismatch = std::max(std::abs(global[kNet] - reacted), std::abs(global[kSolverNet] - reacted));
      const double allowed = RadiationIntervalReport::k_species_ledger_gate *
              (ionized + global[kRecombinations]) +
          64.0 * std::numeric_limits<double>::epsilon() * global[kAbsorbers];
      // With no events there is nothing to be relative to (the absolute gate
      // below still applies), so the residual is reported as zero.
      const double reactions = ionized + global[kRecombinations];
      report.photo_species_residual = reactions > 0.0 ? mismatch / reactions : 0.0;
      if (!(mismatch <= allowed)) {
        throw std::runtime_error("RadiationRuntime: GLOBAL species change does not match photo-events minus "
                                 "recombinations (residual " + std::to_string(report.photo_species_residual) +
                                 "); nothing committed");
      }
      // EXP-A06-01 energy closure: what absorption took from the radiation is
      // in the gas, in the ionization energy, in the recombination light and the
      // radiated cooling (both leave the gas) or in the group-representation
      // difference.
      const double gas_erg = global[kDEgas] * m_settings.coupling.energy_density_cgs_per_code *
                             std::pow(m_settings.coupling.length_cm_per_code, 3.0);
      const double energy_mismatch = std::abs(
          global[kAbsorbed] + global[kBackgroundEnergy] -
          (gas_erg + global[kChemical] + global[kEmission] + global[kCooling] + global[kRepresentation]));
      const double exchanged = std::abs(global[kAbsorbed]) + global[kEmission] + std::abs(global[kCooling]) +
          std::abs(global[kBackgroundEnergy]);
      const double energy_allowed = RadiationIntervalReport::k_photo_energy_gate * exchanged +
          64.0 * std::numeric_limits<double>::epsilon() * global[kEnergyScale];
      report.photo_energy_residual = exchanged > 0.0 ? energy_mismatch / exchanged : 0.0;
      if (!(energy_mismatch <= energy_allowed)) {
        throw std::runtime_error("RadiationRuntime: GLOBAL photochemistry energy does not close (residual " +
                                 std::to_string(report.photo_energy_residual) + "); nothing committed");
      }
    }
  }
  report.photo_species_rows = transfers.size();
  candidate.e = std::move(u.e);
  candidate.gx = std::move(u.gx);
  candidate.gy = std::move(u.gy);
  candidate.gz = std::move(u.gz);
  candidate.flux_scale = c / ch;
  candidate.scale_factor_end = in.scale_factor_end;
  candidate.canonical_values = nvalues;
  const CandidateSeal seal = sealRadiationInputs(state);
  candidate.cell_index_generation = state.cellIndexGeneration();
  candidate.radiation_geometry_digest = seal.geometry;
  candidate.radiation_input_digest = seal.radiation;
  candidate.matter_digest = seal.matter;
  candidate.ready = true;
  return candidate;
}

void RadiationRuntime::publishInterval(core::SimulationState& state, RadiationIntervalCandidate& candidate) noexcept {
  core::RadiationMomentSoa& rad = state.radiation;
  const std::size_t n = candidate.canonical_values;
  if (!candidate.ready || rad.energy_density_comoving.size() != n || candidate.e.size() != n ||
      candidate.gx.size() != n || candidate.gy.size() != n || candidate.gz.size() != n ||
      rad.flux_x_comoving.size() != n || rad.flux_y_comoving.size() != n || rad.flux_z_comoving.size() != n ||
      !candidateIsCurrent(state, candidate)) {
    std::terminate();  // contract violation: never publish a partial, foreign or stale candidate
  }
  for (std::size_t i = 0; i < n; ++i) {
    rad.energy_density_comoving[i] = candidate.e[i];
    rad.flux_x_comoving[i] = candidate.gx[i] * candidate.flux_scale;
    rad.flux_y_comoving[i] = candidate.gy[i] * candidate.flux_scale;
    rad.flux_z_comoving[i] = candidate.gz[i] * candidate.flux_scale;
  }
  rad.scale_factor = candidate.scale_factor_end;
  if (!candidate.fresh_species_remainder.empty()) {
    rad.species_remainder_mass_code.swap(candidate.fresh_species_remainder);
  }
  for (const RadiationIntervalCandidate::GasDelta& d : candidate.gas_deltas) {
    const std::uint32_t row = d.row;
    const double m = state.cells.mass_code[row];
    const double vx = state.gas_cells.velocity_x_peculiar[row];
    const double vy = state.gas_cells.velocity_y_peculiar[row];
    const double vz = state.gas_cells.velocity_z_peculiar[row];
    const double uu = state.gas_cells.internal_energy_code[row];
    const double dk = (m * (vx * d.momentum[0] + vy * d.momentum[1] + vz * d.momentum[2]) +
                       0.5 * (d.momentum[0] * d.momentum[0] + d.momentum[1] * d.momentum[1] +
                              d.momentum[2] * d.momentum[2])) / m;
    state.gas_cells.velocity_x_peculiar[row] = vx + d.momentum[0] / m;
    state.gas_cells.velocity_y_peculiar[row] = vy + d.momentum[1] / m;
    state.gas_cells.velocity_z_peculiar[row] = vz + d.momentum[2] / m;
    // R02: thermal-only lane; magnetic energy (face flux) is unchanged, so
    // dU_th = dE_mhd - dK exactly (no dE_B term for a pure exchange).
    state.gas_cells.internal_energy_code[row] = uu + (d.energy - dk) / m;
  }
  if (!candidate.gas_deltas.empty()) state.notifyGasThermodynamicMutation();
  if (!candidate.transfers.empty()) {
    // Dense lanes verified at prepare: plain stores, no allocation.
    std::array<std::span<double>, 5> lanes{};
    for (std::size_t i = 0; i < lanes.size(); ++i) lanes[i] = state.gas_composition.lane(candidate.species_lane[i]);
    for (const RadiationIntervalCandidate::SpeciesTransfer& tr : candidate.transfers) {
      // Same arithmetic as the gated prepare pass, on the same stored values.
      std::array<double, 5> value{};
      std::array<double, 5> rest{};
      const std::size_t first = 5U * static_cast<std::size_t>(tr.cell);
      for (std::size_t i = 0; i < value.size(); ++i) {
        value[i] = lanes[i][tr.row];
        rest[i] = rad.species_remainder_mass_code[first + i];
      }
      (void)applyPhotoEvents(value, rest, tr.event_mass);
      for (std::size_t i = 0; i < value.size(); ++i) {
        lanes[i][tr.row] = value[i];
        rad.species_remainder_mass_code[first + i] = rest[i];
      }
    }
  }
  candidate.ready = false;
}

std::uint64_t radiationIntervalWorkspaceBytes(std::size_t nvalues, std::size_t ncells, RadiationCouplingModel model,
                                              std::size_t source_terms, std::uint32_t groups,
                                              std::size_t hydro_patches) {
  using core::checkedMemoryBytesAdd;
  using core::checkedMemoryBytesMultiply;
  // Three four-lane work states (u, ustar, rate) — was six plus a dense source lane.
  std::uint64_t bytes = checkedMemoryBytesMultiply(12U, checkedMemoryBytesMultiply(nvalues, sizeof(double), "RT"),
                                                   "RT work states");
  bytes = checkedMemoryBytesAdd(
      bytes, checkedMemoryBytesMultiply(source_terms, sizeof(std::pair<std::size_t, double>), "RT sources"),
      "RT sources");
  bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(ncells + 1U, sizeof(std::size_t), "RT offsets"),
                                "RT offsets");
  // Pass 02 (D04): the live per-group scratch is 6 doubles (group_scratch)
  // plus one 3-vector (flux_scratch) = 9 doubles per group, and the per-record
  // comoving cell-volume table (one double per record, bounded by the hydro
  // patch count).
  bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(9U * static_cast<std::uint64_t>(groups),
                                                                  sizeof(double), "RT group scratch"),
                                "RT group scratch");
  bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(hydro_patches, sizeof(double), "RT record volumes"),
                                "RT record volumes");
  if (model != RadiationCouplingModel::kNone) {
    const bool photo = model == RadiationCouplingModel::kPhotoionization;
    // GasConst: row + density (+ T/u for grey); GasVar x2: 4 lanes (+ 8 photochemistry lanes).
    const std::uint64_t const_per_cell = sizeof(std::uint32_t) + sizeof(double) * (photo ? 1U : 2U);
    const std::uint64_t var_per_cell = 2U * sizeof(double) * (photo ? 12U : 4U);
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(ncells, const_per_cell + var_per_cell, "RT gas"),
                                  "RT gas");
    // Patch-id lookup (node + bucket, conservative 64 B per hydro patch) and
    // the commit staging (increments + composition transfers).
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(hydro_patches, 64U, "RT patch map"),
                                  "RT patch map");
    // Compact gas delta (row + dE + dp, 40 B) + touched row (4 B), plus the
    // composition transfer (48 B covers row, cell and 3 event masses) for
    // photochemistry.
    static_assert(sizeof(RadiationIntervalCandidate::SpeciesTransfer) <= 48U);
    const std::uint64_t staged = 40U + 4U + (photo ? 48U : 0U);
    bytes = checkedMemoryBytesAdd(bytes, checkedMemoryBytesMultiply(ncells, staged, "RT commit staging"),
                                  "RT commit staging");
  }
  return bytes;
}

}  // namespace cosmosim::radiation

#include "workflows/internal/migration_exact_proof.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "parallel/internal/distributed_memory_support.hpp"

namespace cosmosim::workflows::internal {
namespace {

static_assert(std::endian::native == std::endian::little,
              "the exact migration proof stream is little-endian u64 words");

constexpr std::uint32_t k_no_row = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint64_t k_no_association = std::numeric_limits<std::uint64_t>::max();
constexpr std::size_t k_header_words = 4U;
constexpr std::size_t k_scalar_capacity = 384U;
constexpr std::size_t k_segment_capacity = 96U;
constexpr std::uint64_t k_default_cap_bytes = 64ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t k_min_chunk_bytes = 64U;

enum class Family : std::uint8_t { kParticle = 1, kGasCell = 2, kPatch = 3, kMagnetic = 4, kRadiation = 5 };
constexpr std::size_t k_family_count = 5U;
constexpr std::array<Family, k_family_count> k_families{
    Family::kParticle, Family::kGasCell, Family::kPatch, Family::kMagnetic, Family::kRadiation};

[[nodiscard]] std::size_t familySlot(Family family) noexcept { return static_cast<std::size_t>(family) - 1U; }

[[nodiscard]] const char* familyName(Family family) noexcept {
  switch (family) {
    case Family::kParticle: return "particle";
    case Family::kGasCell: return "gas cell";
    case Family::kPatch: return "AMR patch";
    case Family::kMagnetic: return "magnetic face patch";
    case Family::kRadiation: return "radiation moment patch";
  }
  return "unknown";
}

[[noreturn]] void reject(std::string_view caller, std::string_view what) {
  throw std::runtime_error(std::string(caller) + ": exact migration plan/state proof rejected: " +
                           std::string(what));
}

// ---------------------------------------------------------------------------
// Canonical row view: a bounded list of word segments read directly from the
// canonical SoA lanes. Never owns population-scale storage.
struct Segment {
  enum class Kind : std::uint8_t { kWords, kDoubles, kBytes, kComposition, kZeros };
  Kind kind = Kind::kWords;
  std::size_t first = 0U;  // kWords: first scalar index
  std::size_t count = 0U;  // elements (words, doubles, bytes, lanes)
  const double* doubles = nullptr;
  const std::byte* bytes = nullptr;
  const core::GasCompositionSidecar* composition = nullptr;
  std::size_t row = 0U;

  [[nodiscard]] std::size_t words() const noexcept {
    return kind == Kind::kBytes ? (count + 7U) / 8U : count;
  }
};

class RowView {
 public:
  void clear() noexcept {
    m_scalar_count = 0U;
    m_segment_count = 0U;
    m_words = 0U;
  }
  void w(std::uint64_t value) {
    if (m_scalar_count == k_scalar_capacity) throw std::logic_error("exact migration proof row scalar capacity");
    m_scalars[m_scalar_count] = value;
    if (m_segment_count != 0U && m_segments[m_segment_count - 1U].kind == Segment::Kind::kWords &&
        m_segments[m_segment_count - 1U].first + m_segments[m_segment_count - 1U].count == m_scalar_count) {
      ++m_segments[m_segment_count - 1U].count;
    } else {
      push(Segment{.kind = Segment::Kind::kWords, .first = m_scalar_count, .count = 1U});
    }
    ++m_scalar_count;
    ++m_words;
  }
  void f(double value) { w(std::bit_cast<std::uint64_t>(value)); }
  void doubles(std::span<const double> lane) {
    w(static_cast<std::uint64_t>(lane.size()));
    if (lane.empty()) return;
    push(Segment{.kind = Segment::Kind::kDoubles, .count = lane.size(), .doubles = lane.data()});
    m_words += lane.size();
  }
  // Same words as doubles() over `count` zeros, with no storage behind them.
  void zeros(std::size_t count) {
    w(static_cast<std::uint64_t>(count));
    if (count == 0U) return;
    push(Segment{.kind = Segment::Kind::kZeros, .count = count});
    m_words += count;
  }
  void bytes(std::span<const std::byte> payload) {
    w(static_cast<std::uint64_t>(payload.size()));
    if (payload.empty()) return;
    push(Segment{.kind = Segment::Kind::kBytes, .count = payload.size(), .bytes = payload.data()});
    m_words += (payload.size() + 7U) / 8U;
  }
  void composition(const core::GasCompositionSidecar& sidecar, std::size_t row) {
    const std::size_t lanes = sidecar.laneCount();
    w(static_cast<std::uint64_t>(lanes));
    if (lanes == 0U) return;
    push(Segment{.kind = Segment::Kind::kComposition, .count = lanes, .composition = &sidecar, .row = row});
    m_words += lanes;
  }

  [[nodiscard]] std::uint64_t words() const noexcept { return m_words; }

  // Sequential cursor over the body words.
  struct Cursor {
    std::size_t segment = 0U;
    std::size_t element = 0U;
  };
  [[nodiscard]] std::uint64_t next(Cursor& cursor) const {
    while (cursor.segment < m_segment_count && cursor.element >= m_segments[cursor.segment].words()) {
      ++cursor.segment;
      cursor.element = 0U;
    }
    if (cursor.segment >= m_segment_count) throw std::logic_error("exact migration proof row cursor overrun");
    const Segment& s = m_segments[cursor.segment];
    const std::size_t e = cursor.element++;
    switch (s.kind) {
      case Segment::Kind::kWords: return m_scalars[s.first + e];
      case Segment::Kind::kZeros: return 0U;
      case Segment::Kind::kDoubles: return std::bit_cast<std::uint64_t>(s.doubles[e]);
      case Segment::Kind::kComposition: return std::bit_cast<std::uint64_t>(s.composition->value(e, s.row));
      case Segment::Kind::kBytes: {
        std::uint64_t value = 0U;
        const std::size_t begin = e * 8U;
        const std::size_t n = std::min<std::size_t>(8U, s.count - begin);
        std::memcpy(&value, s.bytes + begin, n);
        return value;
      }
    }
    return 0U;
  }

 private:
  void push(const Segment& segment) {
    if (m_segment_count == k_segment_capacity) throw std::logic_error("exact migration proof row segment capacity");
    m_segments[m_segment_count++] = segment;
  }

  std::array<std::uint64_t, k_scalar_capacity> m_scalars{};
  std::array<Segment, k_segment_capacity> m_segments{};
  std::size_t m_scalar_count = 0U;
  std::size_t m_segment_count = 0U;
  std::uint64_t m_words = 0U;
};

template <typename T>
[[nodiscard]] T laneAt(const core::AlignedVector<T>& lane, std::size_t row, const char* name) {
  if (row >= lane.size()) {
    throw std::runtime_error(std::string("exact migration proof: lane '") + name + "' is shorter than its rows");
  }
  return lane[row];
}

template <typename T>
void optionalLane(RowView& view, const core::AlignedVector<T>& lane, std::size_t row) {
  if (row < lane.size()) {
    view.w(1U);
    if constexpr (std::is_floating_point_v<T>) view.f(lane[row]);
    else view.w(static_cast<std::uint64_t>(lane[row]));
  } else {
    view.w(0U);
  }
}

// Sorted (key, row) lookup; population-scale, admitted by the proof lease.
using KeyRow = std::pair<std::uint64_t, std::uint32_t>;

[[nodiscard]] std::uint32_t findRow(const std::vector<KeyRow>& index, std::uint64_t key) noexcept {
  const auto it = std::lower_bound(index.begin(), index.end(), KeyRow{key, 0U},
                                   [](const KeyRow& a, const KeyRow& b) { return a.first < b.first; });
  return it != index.end() && it->first == key ? it->second : k_no_row;
}

void sortIndex(std::vector<KeyRow>& index) {
  std::sort(index.begin(), index.end(), [](const KeyRow& a, const KeyRow& b) {
    return a.first != b.first ? a.first < b.first : a.second < b.second;
  });
}

[[nodiscard]] bool hasDuplicateKey(const std::vector<KeyRow>& index) noexcept {
  for (std::size_t i = 1U; i < index.size(); ++i) {
    if (index[i].first == index[i - 1U].first) return true;
  }
  return false;
}

// Per-state context: species sidecar and module lookups plus scheduler.
struct StateContext {
  const core::SimulationState* state = nullptr;
  const core::HierarchicalTimeBinScheduler* particle_scheduler = nullptr;
  const core::HierarchicalTimeBinScheduler* gas_scheduler = nullptr;
  std::uint32_t rank = 0U;
  std::vector<KeyRow> star_by_particle_row;
  std::vector<KeyRow> black_hole_by_particle_row;
  std::vector<KeyRow> tracer_by_particle_row;
  std::vector<const core::ModuleSidecarBlock*> indexed_modules;  // name order
  std::vector<std::vector<KeyRow>> module_rows_by_particle_id;

  [[nodiscard]] static std::uint64_t lookupBytes(const core::SimulationState& s) {
    std::uint64_t rows = core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesAdd(s.star_particles.size(), s.black_holes.size(), "proof sidecar rows"),
        s.tracers.size(), "proof sidecar rows");
    std::uint64_t module_rows = 0U;
    std::uint64_t modules = 0U;
    for (const auto* block : s.sidecars.blocksSortedByName()) {
      ++modules;
      if (block->isParticleIndexed()) {
        module_rows = core::checkedMemoryBytesAdd(module_rows, block->rowCount(), "proof module rows");
      }
    }
    rows = core::checkedMemoryBytesAdd(rows, module_rows, "proof lookup rows");
    return core::checkedMemoryBytesAdd(
        core::checkedMemoryBytesMultiply(rows, sizeof(KeyRow), "proof lookup bytes"),
        core::checkedMemoryBytesMultiply(modules, 2U * sizeof(void*) + sizeof(std::vector<KeyRow>),
                                         "proof module table bytes"),
        "proof lookup bytes");
  }

  void build(const core::SimulationState& s, const core::HierarchicalTimeBinScheduler* particles,
             const core::HierarchicalTimeBinScheduler* gas, std::uint32_t world_rank) {
    state = &s;
    particle_scheduler = particles;
    gas_scheduler = gas;
    rank = world_rank;
    if (particles != nullptr && particles->elementCount() != s.particles.size()) {
      throw std::runtime_error("exact migration proof: particle scheduler population differs from the state");
    }
    if (gas != nullptr && gas->elementCount() != s.cells.size()) {
      throw std::runtime_error("exact migration proof: gas scheduler population differs from the state");
    }
    const auto reverse = [&](const core::AlignedVector<std::uint32_t>& particle_index, std::vector<KeyRow>& out) {
      out.reserve(particle_index.size());
      for (std::size_t k = 0U; k < particle_index.size(); ++k) {
        out.emplace_back(particle_index[k], static_cast<std::uint32_t>(k));
      }
      sortIndex(out);
      if (hasDuplicateKey(out)) throw std::runtime_error("exact migration proof: duplicate species sidecar row");
    };
    reverse(s.star_particles.particle_index, star_by_particle_row);
    reverse(s.black_holes.particle_index, black_hole_by_particle_row);
    reverse(s.tracers.particle_index, tracer_by_particle_row);
    for (const auto* block : s.sidecars.blocksSortedByName()) {
      if (!block->isParticleIndexed()) continue;
      indexed_modules.push_back(block);
      auto& rows = module_rows_by_particle_id.emplace_back();
      rows.reserve(block->rowCount());
      for (std::size_t row = 0U; row < block->rowCount(); ++row) {
        rows.emplace_back(block->particle_id_by_row[row], static_cast<std::uint32_t>(row));
      }
      sortIndex(rows);
      if (hasDuplicateKey(rows)) throw std::runtime_error("exact migration proof: duplicate module sidecar row");
    }
  }

  [[nodiscard]] std::uint64_t gasIdOfCell(std::uint32_t cell) const {
    const auto& ids = state->gas_cells.gas_cell_id;
    return cell < ids.size() ? ids[cell] : k_no_association;
  }

  void schedulerWords(RowView& view, const core::HierarchicalTimeBinScheduler* scheduler, std::size_t row) const {
    if (scheduler == nullptr) {
      view.w(0U);
      return;
    }
    const auto element = static_cast<std::uint32_t>(row);
    view.w(1U);
    view.w(scheduler->binIndex(element));
    view.w(scheduler->nextActivationTick(element));
    view.w(scheduler->pendingBinIndex(element));
  }

  void particleView(std::size_t row, RowView& view) const {
    const auto& s = *state;
    const auto& p = s.particles;
    view.f(laneAt(p.position_x_comoving, row, "position_x"));
    view.f(laneAt(p.position_y_comoving, row, "position_y"));
    view.f(laneAt(p.position_z_comoving, row, "position_z"));
    view.f(laneAt(p.velocity_x_peculiar, row, "velocity_x"));
    view.f(laneAt(p.velocity_y_peculiar, row, "velocity_y"));
    view.f(laneAt(p.velocity_z_peculiar, row, "velocity_z"));
    view.f(laneAt(p.mass_code, row, "mass"));
    view.w(s.particleSfcKey(row));
    view.w(s.particleSpeciesTag(row));
    view.w(s.particleFlags(row));
    view.f(s.particleLastDriftTimeCode(row));
    view.f(s.particleLastDriftScaleFactor(row));
    const auto& sc = s.particle_sidecar;
    const bool overridden = row < sc.has_gravity_softening_override.size() &&
        sc.has_gravity_softening_override[row] != 0U;
    view.w(overridden ? 1U : 0U);
    view.f(overridden ? laneAt(sc.gravity_softening_comoving, row, "gravity_softening") : 0.0);
    schedulerWords(view, particle_scheduler, row);

    const auto r = static_cast<std::uint32_t>(row);
    if (const std::uint32_t k = findRow(star_by_particle_row, r); k != k_no_row) {
      const auto& st = s.star_particles;
      view.w(1U);
      view.f(laneAt(st.formation_scale_factor, k, "star formation_scale_factor"));
      view.f(laneAt(st.birth_mass_code, k, "star birth_mass"));
      view.f(laneAt(st.metallicity_mass_fraction, k, "star metallicity"));
      view.w(laneAt(st.birth_key, k, "star birth_key"));
      view.w(laneAt(st.parent_gas_cell_id, k, "star parent_gas_cell_id"));
      view.w(laneAt(st.birth_tick, k, "star birth_tick"));
      view.w(laneAt(st.birth_ordinal, k, "star birth_ordinal"));
      for (const auto* lane : {&st.stellar_age_years_last, &st.stellar_returned_mass_cumulative_code,
                               &st.stellar_returned_metals_cumulative_code,
                               &st.stellar_newly_synthesized_metals_cumulative_code,
                               &st.stellar_feedback_energy_cumulative_erg, &st.enrichment_carry_mass_code,
                               &st.enrichment_carry_metals_code, &st.enrichment_carry_feedback_energy_erg,
                               &st.enrichment_carry_momentum_code, &st.stellar_deposited_mass_cumulative_code,
                               &st.stellar_deposited_metals_cumulative_code,
                               &st.stellar_deposited_feedback_energy_cumulative_erg}) {
        view.f(laneAt(*lane, k, "star lane"));
      }
      for (std::size_t channel = 0U; channel < 3U; ++channel) {
        view.f(laneAt(st.stellar_returned_mass_channel_cumulative_code[channel], k, "star channel mass"));
        view.f(laneAt(st.stellar_returned_metals_channel_cumulative_code[channel], k, "star channel metals"));
        view.f(laneAt(st.stellar_feedback_energy_channel_cumulative_erg[channel], k, "star channel energy"));
      }
    } else {
      view.w(0U);
    }
    if (const std::uint32_t k = findRow(black_hole_by_particle_row, r); k != k_no_row) {
      const auto& bh = s.black_holes;
      view.w(1U);
      view.w(gasIdOfCell(laneAt(bh.host_cell_index, k, "bh host_cell_index")));
      for (const auto* lane : {&bh.subgrid_mass_code, &bh.accretion_rate_code, &bh.feedback_energy_code,
                               &bh.eddington_ratio, &bh.cumulative_accreted_mass_code,
                               &bh.cumulative_feedback_energy_code, &bh.duty_cycle_active_time_code,
                               &bh.duty_cycle_total_time_code}) {
        view.f(laneAt(*lane, k, "bh lane"));
      }
    } else {
      view.w(0U);
    }
    if (const std::uint32_t k = findRow(tracer_by_particle_row, r); k != k_no_row) {
      const auto& tr = s.tracers;
      view.w(1U);
      view.w(laneAt(tr.parent_particle_id, k, "tracer parent"));
      view.w(laneAt(tr.injection_step, k, "tracer injection_step"));
      view.w(gasIdOfCell(laneAt(tr.host_cell_index, k, "tracer host_cell_index")));
      view.f(laneAt(tr.mass_fraction_of_host, k, "tracer mass fraction"));
      view.f(laneAt(tr.last_host_mass_code, k, "tracer last host mass"));
      view.f(laneAt(tr.cumulative_exchanged_mass_code, k, "tracer exchanged mass"));
    } else {
      view.w(0U);
    }
    const std::uint64_t particle_id = laneAt(sc.particle_id, row, "particle_id");
    for (std::size_t m = 0U; m < indexed_modules.size(); ++m) {
      const std::uint32_t module_row = findRow(module_rows_by_particle_id[m], particle_id);
      if (module_row == k_no_row) continue;  // the module carries no row for this particle
      const auto* block = indexed_modules[m];
      view.w(1U);
      view.bytes(std::as_bytes(std::span<const char>(block->module_name.data(), block->module_name.size())));
      view.w(block->schema_version);
      view.w(block->row_stride_bytes);
      view.bytes(block->rowPayload(module_row));
    }
    view.w(0U);  // module terminator
  }

  void gasCellView(std::size_t row, RowView& view) const {
    const auto& s = *state;
    const auto& c = s.cells;
    const auto& g = s.gas_cells;
    view.f(laneAt(c.center_x_comoving, row, "cell center_x"));
    view.f(laneAt(c.center_y_comoving, row, "cell center_y"));
    view.f(laneAt(c.center_z_comoving, row, "cell center_z"));
    view.f(laneAt(c.mass_code, row, "cell mass"));
    const std::uint32_t patch_row = laneAt(c.patch_index, row, "cell patch_index");
    view.w(s.patches.size() == 0U ? 0U
           : patch_row < s.patches.size() ? s.patches.patch_id[patch_row] : k_no_association);
    view.w(laneAt(g.parent_particle_id, row, "gas parent_particle_id"));
    view.f(laneAt(g.velocity_x_peculiar, row, "gas velocity_x"));
    view.f(laneAt(g.velocity_y_peculiar, row, "gas velocity_y"));
    view.f(laneAt(g.velocity_z_peculiar, row, "gas velocity_z"));
    view.f(laneAt(g.density_code, row, "gas density"));
    view.f(laneAt(g.internal_energy_code, row, "gas internal_energy"));
    view.f(laneAt(g.metal_mass_code, row, "gas metal_mass"));
    const std::uint64_t gas_id = laneAt(g.gas_cell_id, row, "gas_cell_id");
    const auto parent = s.parentParticleIdForGasCellId(gas_id);
    view.w(parent.has_value() ? 1U : 0U);
    view.w(parent.value_or(0U));
    const auto owning_patch = s.owningPatchIdForGasCellId(gas_id);
    view.w(owning_patch.has_value() ? 1U : 0U);
    view.w(owning_patch.value_or(0U));
    schedulerWords(view, gas_scheduler, row);
    const auto& composition = s.gas_composition;
    if (composition.enabled()) {
      if (row >= composition.rowCount()) {
        throw std::runtime_error("exact migration proof: composition rows are shorter than gas rows");
      }
      view.w(1U);
      view.w(composition.gas_cell_id[row]);
      optionalLane(view, composition.chemistry_model_tag, row);
      optionalLane(view, composition.ism_regime_tag, row);
      optionalLane(view, composition.model_dwell_years, row);
      optionalLane(view, composition.ism_regime_dwell_years, row);
      optionalLane(view, composition.chemistry_last_temperature_k, row);
      optionalLane(view, composition.chemistry_last_cooling_time_seconds, row);
      optionalLane(view, composition.chemistry_last_error_estimate, row);
      optionalLane(view, composition.chemistry_last_element_fraction_residual, row);
      optionalLane(view, composition.chemistry_last_charge_residual, row);
      optionalLane(view, composition.chemistry_cumulative_radiative_loss_erg, row);
      optionalLane(view, composition.chemistry_cumulative_heating_gain_erg, row);
      // mu is a derived cache, never transported (runtime_truth_map, MHD pass
      // 20A): only its presence is a proof word; see requireMuCacheContract.
      view.w(row < composition.mean_molecular_weight.size() ? 1U : 0U);
      view.composition(composition, row);
    } else {
      view.w(0U);
    }
  }

  void patchView(std::size_t row, RowView& view) const {
    const auto& p = state->patches;
    view.w(static_cast<std::uint32_t>(laneAt(p.level, row, "patch level")));
    view.w(laneAt(p.parent_patch_id, row, "patch parent"));
    view.w(laneAt(p.morton_key, row, "patch morton"));
    view.w(laneAt(p.cell_count, row, "patch cell_count"));
    view.f(laneAt(p.origin_x_comoving, row, "patch origin_x"));
    view.f(laneAt(p.origin_y_comoving, row, "patch origin_y"));
    view.f(laneAt(p.origin_z_comoving, row, "patch origin_z"));
    view.f(laneAt(p.extent_x_comoving, row, "patch extent_x"));
    view.f(laneAt(p.extent_y_comoving, row, "patch extent_y"));
    view.f(laneAt(p.extent_z_comoving, row, "patch extent_z"));
    view.w(laneAt(p.cell_dim_x, row, "patch dim_x"));
    view.w(laneAt(p.cell_dim_y, row, "patch dim_y"));
    view.w(laneAt(p.cell_dim_z, row, "patch dim_z"));
  }

  [[nodiscard]] static std::span<const double> checkedSlice(
      const core::AlignedVector<double>& lane, std::uint64_t offset, std::uint64_t count, const char* what) {
    if (offset > lane.size() || count > lane.size() - offset) {
      throw std::runtime_error(std::string("exact migration proof: ") + what + " slice is outside its flat storage");
    }
    return std::span<const double>(lane.data() + offset, static_cast<std::size_t>(count));
  }

  void magneticView(std::size_t row, RowView& view) const {
    const auto& m = state->magnetic_faces;
    const auto& r = m.patches[row];
    const std::uint64_t nx = r.nx;
    const std::uint64_t ny = r.ny;
    const std::uint64_t nz = r.nz;
    const auto faces = [&](std::uint64_t a, std::uint64_t b, std::uint64_t c) {
      return core::checkedMemoryBytesMultiply(core::checkedMemoryBytesMultiply(a, b, "face extent"), c, "face extent");
    };
    view.w(r.geometry_generation);
    view.w(static_cast<std::uint32_t>(r.level));
    view.w(nx);
    view.w(ny);
    view.w(nz);
    view.f(r.origin_x_comoving);
    view.f(r.origin_y_comoving);
    view.f(r.origin_z_comoving);
    view.f(r.cell_width_x_comoving);
    view.f(r.cell_width_y_comoving);
    view.f(r.cell_width_z_comoving);
    view.doubles(checkedSlice(m.face_flux_x_comoving, r.flux_x_offset, faces(nx + 1U, ny, nz), "x face flux"));
    view.doubles(checkedSlice(m.face_flux_y_comoving, r.flux_y_offset, faces(nx, ny + 1U, nz), "y face flux"));
    view.doubles(checkedSlice(m.face_flux_z_comoving, r.flux_z_offset, faces(nx, ny, nz + 1U), "z face flux"));
  }

  void radiationView(std::size_t row, RowView& view) const {
    const auto& rad = state->radiation;
    const auto& r = rad.patches[row];
    const std::uint64_t cells = core::checkedMemoryBytesMultiply(
        core::checkedMemoryBytesMultiply(r.nx, r.ny, "radiation cells"), r.nz, "radiation cells");
    const std::uint64_t count = core::checkedMemoryBytesMultiply(cells, rad.group_count, "radiation values");
    view.w(r.geometry_generation);
    view.w(static_cast<std::uint32_t>(r.level));
    view.w(r.nx);
    view.w(r.ny);
    view.w(r.nz);
    view.f(r.origin_x_comoving);
    view.f(r.origin_y_comoving);
    view.f(r.origin_z_comoving);
    view.f(r.cell_width_x_comoving);
    view.f(r.cell_width_y_comoving);
    view.f(r.cell_width_z_comoving);
    view.doubles(checkedSlice(rad.energy_density_comoving, r.value_offset, count, "radiation energy"));
    view.doubles(checkedSlice(rad.flux_x_comoving, r.value_offset, count, "radiation flux x"));
    view.doubles(checkedSlice(rad.flux_y_comoving, r.value_offset, count, "radiation flux y"));
    view.doubles(checkedSlice(rad.flux_z_comoving, r.value_offset, count, "radiation flux z"));
    // An empty remainder equals an all-zero one: a rank may allocate zeros for
    // a patch that arrived without one.
    const std::uint64_t remainder = cells * core::RadiationMomentSoa::k_species_remainder_count;
    if (rad.species_remainder_mass_code.empty()) {
      view.zeros(remainder);
    } else {
      view.doubles(checkedSlice(rad.species_remainder_mass_code, rad.speciesRemainderOffset(r), remainder,
                                "radiation species remainder"));
    }
  }

  void view(Family family, std::size_t row, RowView& out) const {
    out.clear();
    switch (family) {
      case Family::kParticle: particleView(row, out); return;
      case Family::kGasCell: gasCellView(row, out); return;
      case Family::kPatch: patchView(row, out); return;
      case Family::kMagnetic: magneticView(row, out); return;
      case Family::kRadiation: radiationView(row, out); return;
    }
  }

  [[nodiscard]] std::uint64_t stableId(Family family, std::size_t row) const {
    const auto& s = *state;
    switch (family) {
      case Family::kParticle: return laneAt(s.particle_sidecar.particle_id, row, "particle_id");
      case Family::kGasCell: return laneAt(s.gas_cells.gas_cell_id, row, "gas_cell_id");
      case Family::kPatch: return laneAt(s.patches.patch_id, row, "patch_id");
      case Family::kMagnetic: return s.magnetic_faces.patches[row].patch_id;
      case Family::kRadiation: return s.radiation.patches[row].patch_id;
    }
    return 0U;
  }
};

// Owned rows of one family, in deterministic row order.
template <typename Fn>
void forEachOwned(const core::SimulationState& s, Family family, std::uint32_t rank, Fn&& fn) {
  switch (family) {
    case Family::kParticle:
      for (std::size_t row = 0U; row < s.particles.size(); ++row) {
        if (s.particleOwningRank(row) == rank) fn(row);
      }
      return;
    case Family::kGasCell:
      if (s.patches.size() == 0U) {
        for (std::size_t row = 0U; row < s.cells.size(); ++row) fn(row);
        return;
      }
      for (std::size_t patch = 0U; patch < s.patches.size(); ++patch) {
        if (s.patches.owning_rank[patch] != rank) continue;
        const std::uint64_t first = s.patches.first_cell[patch];
        const std::uint64_t count = s.patches.cell_count[patch];
        if (first + count > s.cells.size()) {
          throw std::runtime_error("exact migration proof: owned patch cell range exceeds cell storage");
        }
        for (std::uint64_t row = first; row < first + count; ++row) fn(static_cast<std::size_t>(row));
      }
      return;
    case Family::kPatch:
      for (std::size_t row = 0U; row < s.patches.size(); ++row) {
        if (s.patches.owning_rank[row] == rank) fn(row);
      }
      return;
    case Family::kMagnetic:
      for (std::size_t row = 0U; row < s.magnetic_faces.patches.size(); ++row) fn(row);
      return;
    case Family::kRadiation:
      for (std::size_t row = 0U; row < s.radiation.patches.size(); ++row) fn(row);
      return;
  }
}

[[nodiscard]] std::uint64_t ownedCount(const core::SimulationState& s, Family family, std::uint32_t rank) {
  std::uint64_t n = 0U;
  forEachOwned(s, family, rank, [&](std::size_t) { ++n; });
  return n;
}

// Planned destination of every owned BEFORE record.
struct Destinations {
  const core::SimulationState* before = nullptr;
  MigrationProofPlan plan{};
  std::uint32_t rank = 0U;
  std::uint32_t world = 1U;
  std::vector<KeyRow> before_patch_by_id;      // only with magnetic/radiation records
  std::vector<KeyRow> before_particle_by_id;   // only for patchless gas cells

  [[nodiscard]] std::uint32_t checkedDestination(std::uint32_t destination) const {
    if (destination >= world) throw std::runtime_error("exact migration proof: plan destination outside the MPI world");
    return destination;
  }
  [[nodiscard]] std::uint32_t particle(std::size_t row) const {
    return plan.particle_destination.empty() ? rank : checkedDestination(plan.particle_destination[row]);
  }
  [[nodiscard]] std::uint32_t patch(std::size_t row) const {
    return plan.patch_destination.empty() ? rank : checkedDestination(plan.patch_destination[row]);
  }
  [[nodiscard]] std::uint32_t patchById(std::uint64_t patch_id) const {
    const std::uint32_t row = findRow(before_patch_by_id, patch_id);
    if (row == k_no_row) throw std::runtime_error("exact migration proof: a face/moment record has no local patch");
    return patch(row);
  }
  [[nodiscard]] std::uint32_t of(Family family, std::size_t row) const {
    const auto& s = *before;
    switch (family) {
      case Family::kParticle: return particle(row);
      case Family::kPatch: return patch(row);
      case Family::kGasCell: {
        if (s.patches.size() != 0U) {
          const std::uint32_t patch_row = s.cells.patch_index[row];
          if (patch_row >= s.patches.size()) throw std::runtime_error("exact migration proof: gas cell patch index");
          return patch(patch_row);
        }
        const std::uint64_t parent = s.gas_cells.parent_particle_id[row];
        const std::uint32_t particle_row = parent == 0U ? k_no_row : findRow(before_particle_by_id, parent);
        return particle_row == k_no_row ? rank : particle(particle_row);
      }
      case Family::kMagnetic: return patchById(s.magnetic_faces.patches[row].patch_id);
      case Family::kRadiation: return patchById(s.radiation.patches[row].patch_id);
    }
    return rank;
  }
};

[[nodiscard]] std::uint64_t encodeEntry(Family family, std::size_t row) noexcept {
  return (static_cast<std::uint64_t>(family) << 56U) | static_cast<std::uint64_t>(row);
}
[[nodiscard]] Family entryFamily(std::uint64_t entry) noexcept { return static_cast<Family>(entry >> 56U); }
[[nodiscard]] std::size_t entryRow(std::uint64_t entry) noexcept {
  return static_cast<std::size_t>(entry & ((1ULL << 56U) - 1U));
}

// Receiver-side coverage of the owned AFTER rows.
struct Coverage {
  std::array<std::vector<KeyRow>, k_family_count> index;
  std::array<std::vector<std::uint8_t>, k_family_count> seen;

  // Returns the AFTER row matching (family, id) and marks it seen; rejects a
  // missing row (wrong owner / missing record) and a duplicate delivery.
  [[nodiscard]] std::uint32_t claim(Family family, std::uint64_t id, std::string_view caller) {
    const std::size_t slot = familySlot(family);
    const auto& rows = index[slot];
    const auto it = std::lower_bound(rows.begin(), rows.end(), KeyRow{id, 0U},
                                     [](const KeyRow& a, const KeyRow& b) { return a.first < b.first; });
    if (it == rows.end() || it->first != id) {
      reject(caller, std::string(familyName(family)) + " " + std::to_string(id) +
                         " is not owned by its planned destination rank (missing or wrong owner)");
    }
    const auto position = static_cast<std::size_t>(it - rows.begin());
    if (seen[slot][position] != 0U) {
      reject(caller, std::string(familyName(family)) + " " + std::to_string(id) + " was delivered twice (duplicate)");
    }
    seen[slot][position] = 1U;
    return it->second;
  }
};

// Sender cursor for one peer: entry position, header word, body cursor.
struct SendCursor {
  std::size_t entry = 0U;
  std::size_t end = 0U;
  std::size_t header = 0U;
  RowView::Cursor body{};
  std::uint64_t body_remaining = 0U;
};

// Receiver decoder for one peer: O(1) state.
struct ReceiveCursor {
  std::array<std::uint64_t, k_header_words> header{};
  std::size_t header_count = 0U;
  std::array<std::uint8_t, 8> carry{};
  std::size_t carry_count = 0U;
  bool in_body = false;
  Family family = Family::kParticle;
  std::uint32_t after_row = 0U;
  RowView::Cursor body{};
  std::uint64_t body_remaining = 0U;
  std::uint64_t expected_offset = 0U;
  std::uint64_t records = 0U;
};

void appendWord(std::vector<std::uint8_t>& out, std::uint64_t word) {
  const std::size_t at = out.size();
  out.resize(at + sizeof(word));  // capacity reserved once: never reallocates
  std::memcpy(out.data() + at, &word, sizeof(word));
}

// String agreement lanes: length + 16 words (128 bytes), exact.
constexpr std::size_t k_string_lanes = 17U;
void stringLanes(std::string_view text, std::uint64_t* lanes) {
  if (text.size() > 128U) throw std::runtime_error("exact migration proof: provider identity string exceeds 128 bytes");
  lanes[0] = text.size();
  std::array<std::uint8_t, 128> bytes{};
  std::memcpy(bytes.data(), text.data(), text.size());
  for (std::size_t i = 0U; i < 16U; ++i) std::memcpy(&lanes[1U + i], bytes.data() + 8U * i, 8U);
}

constexpr std::size_t k_magnetic_lanes = 2U * k_string_lanes;
constexpr std::size_t k_radiation_lanes = 3U * k_string_lanes + 2U;
constexpr std::size_t k_identity_lanes = k_magnetic_lanes + k_radiation_lanes;

void magneticIdentity(const core::SimulationState& s, std::uint64_t* lanes) {
  stringLanes(s.magnetic_faces.contract, lanes);
  stringLanes(s.magnetic_faces.coefficient_table_sha256, lanes + k_string_lanes);
}
void radiationIdentity(const core::SimulationState& s, std::uint64_t* lanes) {
  stringLanes(s.radiation.contract, lanes);
  stringLanes(s.radiation.spectral_profile, lanes + k_string_lanes);
  stringLanes(s.radiation.spectral_definition_sha256, lanes + 2U * k_string_lanes);
  lanes[3U * k_string_lanes] = s.radiation.group_count;
  lanes[3U * k_string_lanes + 1U] = s.radiation.group_edges_ev.size();
}

// Run-wide provider identity: every holder (before or after) carries the
// byte-identical identity; empty ranks contribute neutral lanes and still
// take part in the agreement.
void agreeProviderIdentity(const core::SimulationState& before, const core::SimulationState& after,
                           const MigrationProofOptions& options, const parallel::MpiContext& mpi,
                           std::string_view caller) {
  std::array<std::uint64_t, 2U * k_identity_lanes> lanes{};
  lanes.fill(std::numeric_limits<std::uint64_t>::max());
  std::exception_ptr failure;
  try {
    const bool magnetic_before = !before.magnetic_faces.empty();
    const bool magnetic_after = !after.magnetic_faces.empty();
    if (magnetic_before && magnetic_after &&
        (before.magnetic_faces.contract != after.magnetic_faces.contract ||
         before.magnetic_faces.coefficient_table_sha256 != after.magnetic_faces.coefficient_table_sha256)) {
      reject(caller, "the local magnetic provider identity changed");
    }
    if (magnetic_after && options.require_agreed_magnetic_provider &&
        after.magnetic_faces.coefficient_table_sha256 != options.agreed_magnetic_provider_sha256) {
      reject(caller, "a magnetic holder carries a provider SHA that differs from the run-agreed provider");
    }
    if (magnetic_before || magnetic_after) {
      std::array<std::uint64_t, k_magnetic_lanes> m{};
      magneticIdentity(magnetic_after ? after : before, m.data());
      for (std::size_t i = 0U; i < k_magnetic_lanes; ++i) {
        lanes[i] = m[i];
        lanes[k_identity_lanes + i] = ~m[i];
      }
    }
    const bool radiation_before = before.radiation.initialized();
    const bool radiation_after = after.radiation.initialized();
    if (radiation_before && radiation_after) {
      std::array<std::uint64_t, k_radiation_lanes> a{};
      std::array<std::uint64_t, k_radiation_lanes> b{};
      radiationIdentity(before, a.data());
      radiationIdentity(after, b.data());
      if (a != b || before.radiation.group_edges_ev != after.radiation.group_edges_ev) {
        reject(caller, "the local radiation model identity changed");
      }
    }
    if (radiation_before || radiation_after) {
      std::array<std::uint64_t, k_radiation_lanes> r{};
      radiationIdentity(radiation_after ? after : before, r.data());
      for (std::size_t i = 0U; i < k_radiation_lanes; ++i) {
        lanes[k_magnetic_lanes + i] = r[i];
        lanes[k_identity_lanes + k_magnetic_lanes + i] = ~r[i];
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "exact migration proof provider identity");
  mpi.allreduceMinUint64sInPlace(std::span<std::uint64_t>(lanes));
  failure = nullptr;
  try {
    for (std::size_t i = 0U; i < k_identity_lanes; ++i) {
      const std::uint64_t low = lanes[i];
      const std::uint64_t high = ~lanes[k_identity_lanes + i];
      // Neutral lanes (no holder anywhere) reduce to (max, 0): no constraint.
      if (low == std::numeric_limits<std::uint64_t>::max() && high == 0U) continue;
      if (low != high) {
        reject(caller, i < k_magnetic_lanes ? "ranks disagree on the magnetic provider identity"
                                            : "ranks disagree on the radiation model identity");
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi.rethrowCollectivePreparationFailure(failure, "exact migration proof provider agreement");
}

// The mean-molecular-weight lane is a cache of the committed composition
// lanes. A destination row may only hold "unknown" (NaN: rebuilt rows are
// re-derived before their next consumer) or, when the row never left this
// rank, exactly the source value. Any other value is a stale or foreign cache.
void requireMuCacheContract(const core::SimulationState* before, std::size_t before_row,
                            const core::SimulationState& after, std::uint32_t after_row,
                            std::uint64_t id, std::string_view caller) {
  const auto& destination = after.gas_composition;
  if (!destination.enabled() || after_row >= destination.mean_molecular_weight.size()) return;
  const double value = destination.mean_molecular_weight[after_row];
  if (std::isnan(value)) return;
  if (before != nullptr && before_row < before->gas_composition.mean_molecular_weight.size() &&
      std::bit_cast<std::uint64_t>(before->gas_composition.mean_molecular_weight[before_row]) ==
          std::bit_cast<std::uint64_t>(value)) {
    return;
  }
  reject(caller, "gas cell " + std::to_string(id) + " carries a stale mean-molecular-weight cache");
}

// Compares one before record against its after row locally.
void compareLocal(const StateContext& before, const StateContext& after, Family family, std::size_t before_row,
                  std::uint32_t after_row, std::string_view caller) {
  RowView a;
  RowView b;
  before.view(family, before_row, a);
  after.view(family, after_row, b);
  const std::uint64_t id = before.stableId(family, before_row);
  if (a.words() != b.words()) {
    reject(caller, std::string(familyName(family)) + " " + std::to_string(id) + " changed its field layout");
  }
  RowView::Cursor ca;
  RowView::Cursor cb;
  for (std::uint64_t i = 0U; i < a.words(); ++i) {
    if (a.next(ca) != b.next(cb)) {
      reject(caller, std::string(familyName(family)) + " " + std::to_string(id) + " changed a field bit (word " +
                         std::to_string(i) + ")");
    }
  }
  if (family == Family::kGasCell) {
    requireMuCacheContract(before.state, before_row, *after.state, after_row, id, caller);
  }
}

}  // namespace

PureMigrationProofReport provePureMigrationExact(
    const core::SimulationState& before,
    const core::SimulationState& after,
    const MigrationProofPlan& plan,
    const MigrationProofSchedulers& schedulers,
    const MigrationProofOptions& options,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller) {
  const int world_size = std::max(1, mpi_context.worldSize());
  const auto world = static_cast<std::uint32_t>(world_size);
  const auto rank = static_cast<std::uint32_t>(std::max(0, mpi_context.worldRank()));
  const auto peers = static_cast<std::size_t>(world);
  PureMigrationProofReport report;

  agreeProviderIdentity(before, after, options, mpi_context, caller);

  // Lease first, buffers after: destruction order releases buffers, then
  // the lease (members of this scope are destroyed in reverse order).
  core::MemoryReservation metadata_lease;
  core::MemoryReservation chunk_lease;
  std::uint64_t metadata_bytes = 0U;
  StateContext before_context;
  StateContext after_context;
  Destinations destinations;
  Coverage coverage;
  std::vector<std::uint64_t> entries;        // destination-sorted (family, row)
  std::vector<std::size_t> entry_offsets;    // world + 1
  std::vector<SendCursor> send_cursors;
  std::vector<ReceiveCursor> receive_cursors;
  std::vector<std::vector<std::uint8_t>> send_chunks;

  std::exception_ptr failure;
  try {
    if ((!plan.particle_destination.empty() && plan.particle_destination.size() != before.particles.size()) ||
        (!plan.patch_destination.empty() && plan.patch_destination.size() != before.patches.size())) {
      throw std::invalid_argument("exact migration proof plan does not match the before-state rows");
    }
    if ((schedulers.before_particles == nullptr) != (schedulers.after_particles == nullptr) ||
        (schedulers.before_gas == nullptr) != (schedulers.after_gas == nullptr)) {
      throw std::invalid_argument("exact migration proof needs both before and after schedulers or neither");
    }
    // Exact live-set bytes of every proof structure, admitted before any of
    // them is allocated.
    std::uint64_t before_records = 0U;
    std::uint64_t after_records = 0U;
    for (const Family family : k_families) {
      before_records = core::checkedMemoryBytesAdd(before_records, ownedCount(before, family, rank), "proof rows");
      after_records = core::checkedMemoryBytesAdd(after_records, ownedCount(after, family, rank), "proof rows");
    }
    const bool face_records = !before.magnetic_faces.patches.empty() || !before.radiation.patches.empty();
    const bool patchless_gas = before.patches.size() == 0U && before.cells.size() != 0U;
    const auto bytes = [](std::uint64_t n, std::uint64_t width) {
      return core::checkedMemoryBytesMultiply(n, width, "proof structure bytes");
    };
    const auto add = [](std::uint64_t a, std::uint64_t b) {
      return core::checkedMemoryBytesAdd(a, b, "proof live set");
    };
    metadata_bytes = add(bytes(before_records, sizeof(std::uint64_t)), bytes(peers + 1U, sizeof(std::size_t)));
    metadata_bytes = add(metadata_bytes, bytes(after_records, sizeof(KeyRow) + sizeof(std::uint8_t)));
    metadata_bytes = add(metadata_bytes, add(StateContext::lookupBytes(before), StateContext::lookupBytes(after)));
    if (face_records) metadata_bytes = add(metadata_bytes, bytes(before.patches.size(), sizeof(KeyRow)));
    if (patchless_gas) metadata_bytes = add(metadata_bytes, bytes(before.particles.size(), sizeof(KeyRow)));
    metadata_bytes = add(metadata_bytes, bytes(peers, sizeof(SendCursor) + sizeof(ReceiveCursor)));
    if (memory_governor != nullptr && metadata_bytes != 0U) {
      metadata_lease = memory_governor->reserve(core::MemoryClass::kCommunication, metadata_bytes,
                                                "migration.exact_proof.metadata");
      metadata_lease.commit();
    }

    before_context.build(before, schedulers.before_particles, schedulers.before_gas, rank);
    after_context.build(after, schedulers.after_particles, schedulers.after_gas, rank);
    destinations.before = &before;
    destinations.plan = plan;
    destinations.rank = rank;
    destinations.world = world;
    if (face_records) {
      destinations.before_patch_by_id.reserve(before.patches.size());
      for (std::size_t row = 0U; row < before.patches.size(); ++row) {
        destinations.before_patch_by_id.emplace_back(before.patches.patch_id[row], static_cast<std::uint32_t>(row));
      }
      sortIndex(destinations.before_patch_by_id);
    }
    if (patchless_gas) {
      destinations.before_particle_by_id.reserve(before.particles.size());
      for (std::size_t row = 0U; row < before.particles.size(); ++row) {
        if (before.particleOwningRank(row) != rank) continue;
        destinations.before_particle_by_id.emplace_back(before.particle_sidecar.particle_id[row],
                                                        static_cast<std::uint32_t>(row));
      }
      sortIndex(destinations.before_particle_by_id);
    }

    // Owned AFTER rows: sorted by stable id; a duplicate id is rejected.
    for (const Family family : k_families) {
      const std::size_t slot = familySlot(family);
      auto& index = coverage.index[slot];
      index.reserve(static_cast<std::size_t>(ownedCount(after, family, rank)));
      forEachOwned(after, family, rank, [&](std::size_t row) {
        index.emplace_back(after_context.stableId(family, row), static_cast<std::uint32_t>(row));
      });
      sortIndex(index);
      if (hasDuplicateKey(index)) {
        reject(caller, std::string("duplicate owned ") + familyName(family) + " stable id in the candidate");
      }
      coverage.seen[slot].assign(index.size(), 0U);
    }

    // BEFORE records sorted by planned destination (counting sort).
    entry_offsets.assign(peers + 1U, 0U);
    for (const Family family : k_families) {
      forEachOwned(before, family, rank, [&](std::size_t row) {
        ++entry_offsets[destinations.of(family, row) + 1U];
      });
    }
    for (std::size_t peer = 0U; peer < peers; ++peer) entry_offsets[peer + 1U] += entry_offsets[peer];
    entries.assign(entry_offsets[peers], 0U);
    {
      std::vector<std::size_t>& fill = entry_offsets;  // reuse with a running copy below
      std::vector<std::size_t> cursor(fill.begin(), fill.end() - 1);  // peers words: counted in SendCursor bytes
      for (const Family family : k_families) {
        forEachOwned(before, family, rank, [&](std::size_t row) {
          entries[cursor[destinations.of(family, row)]++] = encodeEntry(family, row);
        });
      }
    }
    send_cursors.resize(peers);
    receive_cursors.resize(peers);
    for (std::size_t peer = 0U; peer < peers; ++peer) {
      send_cursors[peer].entry = entry_offsets[peer];
      send_cursors[peer].end = entry_offsets[peer + 1U];
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "exact migration proof preparation");

  // Local (planned to stay) records: compared without communication.
  failure = nullptr;
  try {
    for (std::size_t e = entry_offsets[rank]; e < entry_offsets[rank + 1U]; ++e) {
      const Family family = entryFamily(entries[e]);
      const std::size_t row = entryRow(entries[e]);
      const std::uint32_t after_row = coverage.claim(family, before_context.stableId(family, row), caller);
      compareLocal(before_context, after_context, family, row, after_row, caller);
      ++report.local_records_compared;
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "exact migration proof local comparison");

  if (peers > 1U) {
    // Chunk size from the explicit cap: send chunks plus transport round
    // storage are budgeted at four chunk-sized buffers per peer next to the
    // proof metadata. Agreed (minimum) across ranks.
    std::uint64_t chunk_bytes = 0U;
    failure = nullptr;
    try {
      const std::uint64_t cap = options.communication_cap_bytes != 0U ? options.communication_cap_bytes
          : memory_governor == nullptr ? k_default_cap_bytes : 0U;
      std::uint64_t chunk = static_cast<std::uint64_t>(parallel::mpiTransportRoundLimitBytes()) / peers;
      if (cap != 0U) {
        if (metadata_bytes >= cap) {
          throw core::MemoryAdmissionError("exact migration proof metadata exhausts the communication cap");
        }
        chunk = std::min<std::uint64_t>(chunk, (cap - metadata_bytes) / (4U * peers));
      }
      chunk &= ~std::uint64_t{7U};
      if (chunk < k_min_chunk_bytes) {
        throw core::MemoryAdmissionError(
            "exact migration proof cannot fit a minimum stream chunk inside the communication cap");
      }
      chunk_bytes = chunk;
    } catch (...) {
      failure = std::current_exception();
    }
    mpi_context.rethrowCollectivePreparationFailure(failure, "exact migration proof chunk sizing");
    chunk_bytes = mpi_context.allreduceMinUint64(chunk_bytes);
    report.chunk_bytes = chunk_bytes;

    failure = nullptr;
    try {
      const std::uint64_t chunk_storage = core::checkedMemoryBytesAdd(
          core::checkedMemoryBytesMultiply(peers, chunk_bytes, "proof send chunks"),
          core::checkedMemoryBytesMultiply(peers, sizeof(std::vector<std::uint8_t>), "proof send table"),
          "proof send storage");
      if (memory_governor != nullptr) {
        chunk_lease = memory_governor->reserve(core::MemoryClass::kCommunication, chunk_storage,
                                               "migration.exact_proof.send_chunks");
        chunk_lease.commit();
      }
      send_chunks.resize(peers);
      for (std::size_t peer = 0U; peer < peers; ++peer) {
        if (peer != rank && send_cursors[peer].entry != send_cursors[peer].end) {
          send_chunks[peer].reserve(static_cast<std::size_t>(chunk_bytes));
        }
      }
    } catch (...) {
      failure = std::current_exception();
    }
    mpi_context.rethrowCollectivePreparationFailure(failure, "exact migration proof send admission");

    const auto pending = [&]() {
      for (std::size_t peer = 0U; peer < peers; ++peer) {
        if (peer != rank && send_cursors[peer].entry != send_cursors[peer].end) return true;
      }
      return false;
    };
    const auto fillChunk = [&](std::size_t peer) {
      auto& cursor = send_cursors[peer];
      auto& out = send_chunks[peer];
      out.clear();
      RowView view;
      bool view_ready = false;
      while (cursor.entry != cursor.end && out.size() + sizeof(std::uint64_t) <= chunk_bytes) {
        const Family family = entryFamily(entries[cursor.entry]);
        const std::size_t row = entryRow(entries[cursor.entry]);
        if (!view_ready) {
          before_context.view(family, row, view);
          view_ready = true;
          if (cursor.header == 0U && cursor.body_remaining == 0U) cursor.body_remaining = view.words();
        }
        if (cursor.header < k_header_words) {
          const std::uint64_t header[k_header_words] = {static_cast<std::uint64_t>(family),
              before_context.stableId(family, row), destinations.of(family, row), view.words()};
          appendWord(out, header[cursor.header++]);
          if (cursor.header == k_header_words) ++report.local_records_sent;
        } else if (cursor.body_remaining != 0U) {
          appendWord(out, view.next(cursor.body));
          --cursor.body_remaining;
        }
        if (cursor.header == k_header_words && cursor.body_remaining == 0U) {
          ++cursor.entry;
          cursor.header = 0U;
          cursor.body = {};
          view_ready = false;
        }
      }
    };
    // Consumer: verifies offset continuity, header, destination, coverage and
    // every body word as it arrives (no record assembly).
    RowView expected;
    std::size_t expected_source = peers;
    const auto consumeWord = [&](std::size_t source, std::uint64_t word) {
      auto& c = receive_cursors[source];
      if (!c.in_body) {
        c.header[c.header_count++] = word;
        if (c.header_count < k_header_words) return;
        c.header_count = 0U;
        const auto family_value = c.header[0];
        if (family_value < 1U || family_value > k_family_count) reject(caller, "stream section has an unknown family");
        c.family = static_cast<Family>(family_value);
        if (c.header[2] != rank) reject(caller, "a record was addressed to another rank (wrong planned owner)");
        c.after_row = coverage.claim(c.family, c.header[1], caller);
        if (c.family == Family::kGasCell) {
          requireMuCacheContract(nullptr, 0U, *after_context.state, c.after_row, c.header[1], caller);
        }
        after_context.view(c.family, c.after_row, expected);
        expected_source = source;
        if (expected.words() != c.header[3]) {
          reject(caller, std::string(familyName(c.family)) + " " + std::to_string(c.header[1]) +
                             " changed its field layout");
        }
        c.body = {};
        c.body_remaining = c.header[3];
        c.in_body = c.body_remaining != 0U;
        ++c.records;
        ++report.local_records_compared;
        return;
      }
      if (expected_source != source) {
        after_context.view(c.family, c.after_row, expected);
        expected_source = source;  // same row, same segment layout: the saved cursor stays valid
      }
      if (expected.next(c.body) != word) {
        reject(caller, std::string(familyName(c.family)) + " " + std::to_string(c.header[1]) +
                           " changed a field bit in flight or at its destination");
      }
      if (--c.body_remaining == 0U) c.in_body = false;
    };
    const auto consumer = [&](std::size_t source, std::size_t offset, std::span<const std::uint8_t> fragment) {
      auto& c = receive_cursors[source];
      if (offset != c.expected_offset) reject(caller, "stream fragment out of order (offset gap or overlap)");
      c.expected_offset += fragment.size();
      std::size_t at = 0U;
      while (at < fragment.size()) {
        const std::size_t take = std::min<std::size_t>(8U - c.carry_count, fragment.size() - at);
        std::memcpy(c.carry.data() + c.carry_count, fragment.data() + at, take);
        c.carry_count += take;
        at += take;
        if (c.carry_count == 8U) {
          std::uint64_t word = 0U;
          std::memcpy(&word, c.carry.data(), 8U);
          c.carry_count = 0U;
          consumeWord(source, word);
        }
      }
    };

    while (mpi_context.allreduceMaxUint64(pending() ? 1U : 0U) != 0U) {
      failure = nullptr;
      try {
        for (std::size_t peer = 0U; peer < peers; ++peer) {
          if (peer == rank) continue;
          if (send_cursors[peer].entry != send_cursors[peer].end) fillChunk(peer);
          else send_chunks[peer].clear();
        }
        for (auto& c : receive_cursors) c.expected_offset = 0U;
        expected_source = peers;
        parallel::internal::injectMpiTestFault(mpi_context, "migration_proof_stream");
      } catch (...) {
        failure = std::current_exception();
      }
      mpi_context.rethrowCollectivePreparationFailure(failure, "exact migration proof stream chunk");
      (void)parallel::exchangeStreamingAlltoallBytes(
          mpi_context, send_chunks,
          parallel::GovernedAlltoallOptions{
              .governor = memory_governor,
              .communication_cap_bytes = options.communication_cap_bytes != 0U ? options.communication_cap_bytes
                  : memory_governor == nullptr ? k_default_cap_bytes : 0U,
              .coexisting_bytes = metadata_bytes,
              .owner = "migration.exact_proof.stream",
              .allow_cap_only = memory_governor == nullptr},
          consumer);
      ++report.exchange_rounds;
    }
  }

  // Exact completion: no stream ends inside a record, every owned AFTER row
  // was covered by exactly one planned record.
  failure = nullptr;
  try {
    for (const auto& c : receive_cursors) {
      if (c.in_body || c.header_count != 0U || c.carry_count != 0U) {
        reject(caller, "a proof stream ended inside a record (short or truncated section)");
      }
    }
    for (const Family family : k_families) {
      const std::size_t slot = familySlot(family);
      for (std::size_t i = 0U; i < coverage.seen[slot].size(); ++i) {
        if (coverage.seen[slot][i] == 0U) {
          reject(caller, std::string("owned ") + familyName(family) + " " +
                             std::to_string(coverage.index[slot][i].first) +
                             " is not covered by any planned record (extra or unplanned row)");
        }
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "exact migration proof completion");

  report.global_particle_count = mpi_context.allreduceSumUint64(coverage.index[familySlot(Family::kParticle)].size());
  report.global_gas_cell_count = mpi_context.allreduceSumUint64(coverage.index[familySlot(Family::kGasCell)].size());
  report.global_patch_count = mpi_context.allreduceSumUint64(coverage.index[familySlot(Family::kPatch)].size());
  report.global_magnetic_patch_count =
      mpi_context.allreduceSumUint64(coverage.index[familySlot(Family::kMagnetic)].size());
  report.global_radiation_patch_count =
      mpi_context.allreduceSumUint64(coverage.index[familySlot(Family::kRadiation)].size());
  report.proof_lease_bytes = metadata_lease.bytes() + chunk_lease.bytes();
  return report;
}

PureMigrationProofReport provePureMigrationExact(
    const core::SimulationState& before,
    const core::SimulationState& after,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    std::string_view caller) {
  return provePureMigrationExact(before, after, MigrationProofPlan{}, MigrationProofSchedulers{},
                                 MigrationProofOptions{}, mpi_context, memory_governor, caller);
}

}  // namespace cosmosim::workflows::internal

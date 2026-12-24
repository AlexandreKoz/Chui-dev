#include "workflows/internal/amr_geometry_assurance.hpp"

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
#include <string_view>
#include <vector>

#include "cosmosim/amr/amr_geometry_coverage.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {
namespace {

constexpr std::uint64_t k_fnv_offset = 1469598103934665603ULL;
constexpr std::uint64_t k_fnv_prime = 1099511628211ULL;

void hashWord(std::uint64_t& hash, std::uint64_t word) noexcept {
  for (int byte = 0; byte < 8; ++byte) {
    hash ^= (word >> (8 * byte)) & 0xFFULL;
    hash *= k_fnv_prime;
  }
}

[[nodiscard]] amr::AmrPatchGeometryRecord recordForPatch(
    const core::SimulationState& state, std::size_t patch) noexcept {
  const core::PatchSoa& p = state.patches;
  amr::AmrPatchGeometryRecord record;
  record.patch_id = p.patch_id[patch];
  record.level = p.level[patch];
  record.owning_rank = p.owning_rank[patch];
  record.cell_count = p.cell_count[patch];
  record.origin_comoving = {p.origin_x_comoving[patch], p.origin_y_comoving[patch], p.origin_z_comoving[patch]};
  record.extent_comoving = {p.extent_x_comoving[patch], p.extent_y_comoving[patch], p.extent_z_comoving[patch]};
  record.cell_dims = {p.cell_dim_x[patch], p.cell_dim_y[patch], p.cell_dim_z[patch]};
  return record;
}

[[nodiscard]] std::string phaseLabel(std::string_view phase, std::string_view step) {
  return std::string(phase) + " (" + std::string(step) + ")";
}

[[nodiscard]] std::string formatDouble(double value) { return std::to_string(value); }

// Bounded root verdict (diagnostic text only; the verdict is its non-emptiness).
constexpr std::size_t k_verdict_capacity = 2048U;
std::size_t copyVerdict(std::array<char, k_verdict_capacity>& out, std::size_t used,
                        std::string_view text) noexcept {
  const std::size_t n = std::min(text.size(), out.size() - used);
  if (n != 0U) std::memcpy(out.data() + used, text.data(), n);
  return used + n;
}

void requireWithinCap(const AmrGeometryAssurancePolicy& policy, std::uint64_t bytes, std::string_view what) {
  if (policy.communication_cap_bytes != 0U && bytes > policy.communication_cap_bytes) {
    throw std::runtime_error("AMR geometry proof " + std::string(what) + " need " + std::to_string(bytes) +
                             " bytes, above the communication cap of " +
                             std::to_string(policy.communication_cap_bytes) + " bytes");
  }
}

}  // namespace

std::uint64_t amrPopulatedGeometryFingerprint(
    const core::SimulationState& state, const AmrGeometryAssurancePolicy& policy) noexcept {
  std::uint64_t hash = k_fnv_offset;
  hashWord(hash, policy.require_explicit_geometry ? 1U : 0U);
  hashWord(hash, policy.periodic ? 1U : 0U);
  for (const double extent : policy.periodic_box_extent_comoving) hashWord(hash, std::bit_cast<std::uint64_t>(extent));
  const core::PatchSoa& p = state.patches;
  const std::size_t count = p.isConsistent() ? p.size() : 0U;
  hashWord(hash, p.isConsistent() ? 1U : 0U);
  hashWord(hash, static_cast<std::uint64_t>(p.size()));
  for (std::size_t patch = 0; patch < count; ++patch) {
    if (p.cell_count[patch] == 0U) continue;
    hashWord(hash, p.patch_id[patch]);
    hashWord(hash, static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.level[patch])));
    hashWord(hash, (static_cast<std::uint64_t>(p.owning_rank[patch]) << 32U) | p.cell_count[patch]);
    hashWord(hash, std::bit_cast<std::uint64_t>(p.origin_x_comoving[patch]));
    hashWord(hash, std::bit_cast<std::uint64_t>(p.origin_y_comoving[patch]));
    hashWord(hash, std::bit_cast<std::uint64_t>(p.origin_z_comoving[patch]));
    hashWord(hash, std::bit_cast<std::uint64_t>(p.extent_x_comoving[patch]));
    hashWord(hash, std::bit_cast<std::uint64_t>(p.extent_y_comoving[patch]));
    hashWord(hash, std::bit_cast<std::uint64_t>(p.extent_z_comoving[patch]));
    hashWord(hash, (static_cast<std::uint64_t>(p.cell_dim_x[patch]) << 32U) |
                       (static_cast<std::uint64_t>(p.cell_dim_y[patch]) << 16U) | p.cell_dim_z[patch]);
  }
  return hash;
}

AmrGeometryAssuranceResult AmrGeometryAssurance::assure(
    const core::SimulationState& state,
    const parallel::MpiContext& mpi_context,
    core::MemoryGovernor* memory_governor,
    const AmrGeometryAssurancePolicy& policy,
    std::string_view phase) {
  // C1: cache gate. A rank whose local geometry is unchanged and whose cache
  // holds an accepted proof votes 0; any change anywhere re-runs the proof on
  // every rank. The cache is only ever set after a collectively accepted
  // proof, so all ranks agree on its validity.
  const std::uint64_t fingerprint = amrPopulatedGeometryFingerprint(state, policy);
  const std::uint64_t local_changed = (!m_valid || fingerprint != m_fingerprint) ? 1U : 0U;
  if (mpi_context.allreduceMaxUint64(local_changed) == 0U) {
    AmrGeometryAssuranceResult cached = m_result;
    cached.revalidated = false;
    return cached;
  }
  m_valid = false;

  const double inf = std::numeric_limits<double>::infinity();
  std::array<double, 3> local_lower{inf, inf, inf};
  std::array<double, 3> local_negative_upper{inf, inf, inf};
  std::array<double, 3> local_finest{inf, inf, inf};
  // Reservations are declared before the buffers they cover so the buffers
  // are destroyed (memory returned) before the lease is released.
  core::MemoryReservation scratch_reservation;
  std::vector<amr::AmrPatchGeometryRecord> records;
  std::vector<amr::AmrSignedLatticeCorner> corners;
  std::uint64_t local_legacy_populated = 0U;
  // Pass 18C1 (R18-01): every vote label is built in the FIRST local stage.
  // Building a label (heap allocation) immediately before a later vote would
  // let one rank throw out of the collective sequence while its peers enter
  // the agreement.
  std::string admission_label;
  std::string lattice_label;
  std::string route_label;
  std::string share_label;

  // V1: local geometry admission.
  std::exception_ptr failure;
  try {
    admission_label = phaseLabel(phase, "AMR patch geometry admission");
    lattice_label = phaseLabel(phase, "AMR lattice representability");
    route_label = phaseLabel(phase, "AMR coverage routing admission");
    share_label = phaseLabel(phase, "AMR coverage elected-share comparison");
    if (!state.patches.isConsistent()) {
      throw std::runtime_error("AMR patch SoA lanes are inconsistent (lane sizes differ)");
    }
    std::size_t populated = 0U;
    for (std::size_t patch = 0; patch < state.patches.size(); ++patch) {
      if (state.patches.cell_count[patch] != 0U) ++populated;
    }
    if (memory_governor != nullptr && populated != 0U) {
      const std::uint64_t bytes = static_cast<std::uint64_t>(core::checkedSizeMultiply(
          populated, sizeof(amr::AmrPatchGeometryRecord) + 8U * sizeof(amr::AmrSignedLatticeCorner),
          "AMR geometry proof local scratch bytes"));
      scratch_reservation = memory_governor->reserve(
          core::MemoryClass::kScratchArena, bytes, "hydro.amr.geometry_proof.local_scratch");
      scratch_reservation.commit();
    }
    records.reserve(populated);
    for (std::size_t patch = 0; patch < state.patches.size(); ++patch) {
      if (state.patches.cell_count[patch] == 0U) continue;  // inactive parent / metadata-only
      const amr::AmrPatchGeometryRecord record = recordForPatch(state, patch);
      if (amr::isLegacyUndeclaredAmrPatchGeometry(record)) {
        if (policy.require_explicit_geometry) {
          throw std::runtime_error(
              "AMR patch " + std::to_string(record.patch_id) + " (rank " + std::to_string(record.owning_rank) +
              ", level " + std::to_string(record.level) +
              ") is populated but declares no geometry (legacy all-zero descriptor); production AMR hydro "
              "requires explicit geometry on every populated leaf");
        }
        ++local_legacy_populated;
        continue;  // all-legacy non-AMR is allowed, but never a mixed tiling
      }
      const std::string issue = amr::diagnoseAmrPatchGeometry(record);
      if (!issue.empty()) throw std::runtime_error(issue);
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        local_lower[axis] = std::min(local_lower[axis], record.origin_comoving[axis]);
        local_negative_upper[axis] =
            std::min(local_negative_upper[axis], -(record.origin_comoving[axis] + record.extent_comoving[axis]));
        local_finest[axis] = std::min(
            local_finest[axis], record.extent_comoving[axis] / static_cast<double>(record.cell_dims[axis]));
      }
      records.push_back(record);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(
      failure, admission_label.empty() ? std::string_view("AMR patch geometry admission")
                                       : std::string_view(admission_label));

  // C2: all-legacy is a valid non-AMR layout. Mixing legacy populated rows
  // with geometric leaves is NOT: skipping the former would let a purported
  // complete tiling omit physical state, including across different ranks.
  // This vote is collective even for empty ranks and cannot deadlock a peer.
  const std::uint64_t global_legacy = mpi_context.allreduceSumUint64(local_legacy_populated);
  const std::uint64_t global_populated =
      mpi_context.allreduceSumUint64(static_cast<std::uint64_t>(records.size()));
  if (global_legacy != 0U && global_populated != 0U) {
    throw std::runtime_error(
        phaseLabel(phase, "mixed populated AMR geometry") +
        ": populated legacy all-zero patch descriptors coexist with geometric leaves "
        "across ranks; neither can be omitted from the collective tiling proof");
  }
  if (global_populated == 0U) {
    m_result = AmrGeometryAssuranceResult{};
    m_result.revalidated = true;
    m_fingerprint = fingerprint;
    m_valid = true;
    return m_result;
  }

  // C3: global bounding box and finest populated cell width.
  std::array<double, 3> lower{};
  std::array<double, 3> upper{};
  std::array<double, 3> finest{};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    lower[axis] = mpi_context.allreduceMinDouble(local_lower[axis]);
    upper[axis] = -mpi_context.allreduceMinDouble(local_negative_upper[axis]);
    finest[axis] = mpi_context.allreduceMinDouble(local_finest[axis]);
  }

  // V2: lattice, periodic-box agreement, local corners + local cancellation.
  amr::AmrCoverageLattice lattice;
  double local_volume = 0.0;
  failure = nullptr;
  try {
    lattice = amr::makeAmrCoverageLattice(lower, upper, finest);
    if (policy.periodic) {
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        const double length = policy.periodic_box_extent_comoving[axis];
        if (!(length > 0.0) || !std::isfinite(length)) continue;  // non-periodic axis of the frame
        const double unit = lattice.unit_comoving[axis];
        const double tol = amr::amrCoverageSnapTolerance(static_cast<double>(lattice.cells[axis]));
        if (std::abs(lower[axis] / unit) > tol || std::abs((upper[axis] - length) / unit) > tol) {
          throw std::runtime_error(
              "periodic AMR hydro requires the populated leaf tiling to cover the periodic box [0, " +
              formatDouble(length) + ") on axis " + std::to_string(axis) + "; the leaves span [" +
              formatDouble(lower[axis]) + ", " + formatDouble(upper[axis]) +
              "). A periodic sub-box hydro domain has no defined wrap and is not supported");
        }
      }
    }
    corners.reserve(records.size() * 8U);
    for (const amr::AmrPatchGeometryRecord& record : records) {
      amr::appendAmrPatchSignedCorners(lattice, record, corners);
      local_volume += static_cast<double>(amr::amrPatchLatticeVolume(lattice, record));
    }
    records.clear();
    records.shrink_to_fit();
    amr::aggregateAmrSignedCorners(corners);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, lattice_label);

  // C4: residual size and (diagnostic) summed lattice volume.
  const std::uint64_t global_residual =
      mpi_context.allreduceSumUint64(static_cast<std::uint64_t>(corners.size()));
  const double global_volume = mpi_context.allreduceSumDouble(local_volume);

  // V3: route every residual corner to the rank elected to sum its point. No
  // rank materializes the global measure.
  const auto rank_count = static_cast<std::uint32_t>(mpi_context.worldSize());
  const auto self = static_cast<std::uint32_t>(mpi_context.worldRank());
  core::MemoryReservation route_reservation;
  std::vector<std::vector<std::uint8_t>> outbound;
  failure = nullptr;
  if (rank_count > 1U) {
    try {
      std::vector<std::size_t> per_owner(rank_count, 0U);
      for (const amr::AmrSignedLatticeCorner& corner : corners) {
        ++per_owner[amr::amrCoverageElectedRank(corner.index, rank_count)];
      }
      const std::uint64_t route_bytes = static_cast<std::uint64_t>(core::checkedSizeAdd(
          core::checkedSizeMultiply(corners.size(), sizeof(amr::AmrSignedLatticeCorner),
                                    "AMR geometry proof routed corner bytes"),
          core::checkedSizeMultiply(rank_count, sizeof(std::vector<std::uint8_t>) + sizeof(std::size_t),
                                    "AMR geometry proof route table bytes"),
          "AMR geometry proof route bytes"));
      requireWithinCap(policy, route_bytes, "routed corner payloads");
      if (memory_governor != nullptr) {
        route_reservation = memory_governor->reserve(
            core::MemoryClass::kCommunication, route_bytes, "hydro.amr.geometry_proof.route");
        route_reservation.commit();
      }
      outbound.resize(rank_count);
      for (std::uint32_t owner = 0U; owner < rank_count; ++owner) {
        outbound[owner].reserve(per_owner[owner] * sizeof(amr::AmrSignedLatticeCorner));
      }
      for (const amr::AmrSignedLatticeCorner& corner : corners) {
        auto& payload = outbound[amr::amrCoverageElectedRank(corner.index, rank_count)];
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&corner);
        payload.insert(payload.end(), bytes, bytes + sizeof(corner));
      }
      corners.clear();
      corners.shrink_to_fit();
    } catch (...) {
      failure = std::current_exception();
    }
    mpi_context.rethrowCollectivePreparationFailure(failure, route_label);
  }

  parallel::GovernedAlltoallResult inbound;
  if (rank_count > 1U) {
    parallel::GovernedAlltoallOptions options;
    options.governor = memory_governor;
    options.allow_cap_only = memory_governor == nullptr;
    // The transport counts the send payload capacity itself.
    options.communication_cap_bytes = policy.communication_cap_bytes != 0U ? policy.communication_cap_bytes
        : (memory_governor == nullptr ? std::numeric_limits<std::uint64_t>::max() : 0U);
    options.owner = "hydro.amr.geometry_proof.exchange";
    inbound = parallel::exchangeGovernedAlltoallBytes(mpi_context, outbound, options);
    outbound.clear();
    outbound.shrink_to_fit();
    route_reservation.release();
  }

  // V4: aggregate the elected share and compare it with the box measure.
  core::MemoryReservation share_reservation;
  std::array<amr::AmrTilingDefect, 4> samples{};
  std::uint64_t local_defects = 0U;
  failure = nullptr;
  try {
    if (rank_count > 1U) {
      std::size_t inbound_bytes = 0U;
      for (std::size_t peer = 0U; peer < inbound.payloads.size(); ++peer) {
        const std::size_t bytes = inbound.payloads[peer].size();
        if (bytes % sizeof(amr::AmrSignedLatticeCorner) != 0U) {
          throw std::runtime_error("AMR coverage routing delivered a truncated corner record");
        }
        inbound_bytes = core::checkedSizeAdd(inbound_bytes, bytes, "AMR geometry proof inbound bytes");
      }
      requireWithinCap(policy, 2U * static_cast<std::uint64_t>(inbound_bytes), "elected corner share");
      if (memory_governor != nullptr && inbound_bytes != 0U) {
        share_reservation = memory_governor->reserve(
            core::MemoryClass::kCommunication, static_cast<std::uint64_t>(inbound_bytes),
            "hydro.amr.geometry_proof.share");
        share_reservation.commit();
      }
      corners.reserve(inbound_bytes / sizeof(amr::AmrSignedLatticeCorner));
      corners.resize(inbound_bytes / sizeof(amr::AmrSignedLatticeCorner));
      std::size_t at = 0U;
      for (std::size_t peer = 0U; peer < inbound.payloads.size(); ++peer) {
        const auto payload = inbound.payloads[peer];
        if (payload.empty()) continue;
        std::memcpy(reinterpret_cast<std::uint8_t*>(corners.data()) + at, payload.data(), payload.size());
        at += payload.size();
      }
      amr::aggregateAmrSignedCorners(corners);
    }
    local_defects = amr::findAmrTilingShareDefects(lattice, corners, self, rank_count, samples);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, share_label);
  inbound = {};
  corners.clear();
  corners.shrink_to_fit();
  share_reservation.release();

  // C5/C6: the same verdict on every rank. Only a rejected tiling gathers its
  // bounded samples (at most four per rank).
  const std::uint64_t global_defects = mpi_context.allreduceSumUint64(local_defects);
  if (global_defects != 0U) {
    const int root = 0;
    const auto listed = static_cast<std::size_t>(std::min<std::uint64_t>(local_defects, samples.size()));
    std::vector<std::uint8_t> gathered = mpi_context.gatherBytesToRoot(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(samples.data()),
                                      listed * sizeof(amr::AmrTilingDefect)),
        root);
    // Root-side failures become the verdict text so the broadcast below always
    // happens. Pass 18C1 (R18-01): the verdict lives in a fixed buffer and
    // every handler only copies into it (noexcept).
    std::array<char, k_verdict_capacity> verdict_buffer{};
    std::size_t verdict_size = 0U;
    if (mpi_context.worldRank() == root) {
      try {
        std::vector<amr::AmrTilingDefect> all(gathered.size() / sizeof(amr::AmrTilingDefect));
        if (!all.empty()) std::memcpy(all.data(), gathered.data(), all.size() * sizeof(amr::AmrTilingDefect));
        std::sort(all.begin(), all.end(), [](const amr::AmrTilingDefect& a, const amr::AmrTilingDefect& b) {
          return a.index < b.index;
        });
        all.resize(std::min<std::size_t>(all.size(), 4U));
        const std::string text = amr::describeAmrTilingDefects(
            lattice, all, global_defects, static_cast<long double>(global_volume));
        verdict_size = copyVerdict(verdict_buffer, 0U, text);
      } catch (const std::exception& error) {
        verdict_size = copyVerdict(verdict_buffer, 0U, "AMR coverage proof failed on the root rank: ");
        verdict_size = copyVerdict(verdict_buffer, verdict_size, error.what());
      } catch (...) {
        verdict_size = copyVerdict(verdict_buffer, 0U,
                                   "AMR coverage proof failed on the root rank with a non-standard exception");
      }
    }
    const std::vector<std::uint8_t> verdict_bytes = mpi_context.broadcastBytesFromRoot(
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(verdict_buffer.data()), verdict_size),
        root);
    throw std::runtime_error(
        std::string(phase) + ": " + std::string(verdict_bytes.begin(), verdict_bytes.end()));
  }

  m_result = AmrGeometryAssuranceResult{};
  m_result.declared = true;
  m_result.populated_patches = global_populated;
  m_result.gathered_residual_points = global_residual;
  m_result.revalidated = true;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    m_result.origin_comoving[axis] = lower[axis];
    m_result.extent_comoving[axis] = upper[axis] - lower[axis];
  }
  m_fingerprint = fingerprint;
  m_valid = true;
  return m_result;
}

}  // namespace cosmosim::workflows::internal

#include "workflows/internal/composition_donor_stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/parallel/composition_exchange.hpp"
#include "parallel/internal/distributed_memory_support.hpp"
#include "workflows/internal/mhd_composition_attempt.hpp"

namespace cosmosim::workflows::internal {
namespace {

constexpr std::uint64_t k_magic = 0x4348554944303142ULL;  // "CHUID01B"
constexpr const char* k_owner = "hydro.distributed_amr.composition_donor_stream";

struct WindowHeader {
  std::uint64_t magic = k_magic;
  std::uint32_t kind = 0U;
  std::uint32_t stage = 0U;
  std::uint64_t layout_signature = 0U;
  std::uint64_t lanes = 0U;
  std::uint64_t sequence = 0U;
  std::uint64_t epoch = 0U;
  std::uint64_t count = 0U;  // records in this window
  std::uint64_t total = 0U;  // records of this source for this destination
};
static_assert(sizeof(WindowHeader) == 64U);

[[nodiscard]] std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesMultiply(a, b, "composition donor stream bytes");
}
[[nodiscard]] std::uint64_t add(std::uint64_t a, std::uint64_t b) {
  return core::checkedMemoryBytesAdd(a, b, "composition donor stream bytes");
}

[[noreturn]] void refuse(const std::string& what) {
  throw std::runtime_error("distributed composition stream: " + what + " (fail closed)");
}

struct Layout {
  std::size_t lanes = 0U;
  std::uint64_t signature = 0U;
};

[[nodiscard]] Layout layoutOf(const core::SimulationState& state) {
  const auto& composition = state.gas_composition;
  if (!composition.enabled()) return {};
  (void)parallel::compositionLaneChunkCount(composition.laneCount());  // layout bound
  return Layout{composition.laneCount(), composition.descriptor().layout_signature};
}

// Reassembles one header plus fixed-size records from the fragments of each
// source. Fixed storage; a malformed stream throws out of the consumer, which
// the transport turns into one agreed failure.
class WindowParser {
 public:
  void prepare(std::size_t peers, std::size_t record_bytes) {
    m_record_bytes = record_bytes;
    m_unit = std::max(sizeof(WindowHeader), record_bytes);
    m_partial.assign(mul(peers, m_unit), 0U);
    m_filled.assign(peers, 0U);
    m_remaining.assign(peers, 0U);
    m_header_seen.assign(peers, 0U);
  }
  [[nodiscard]] static std::uint64_t storageBytes(std::size_t peers, std::size_t record_bytes) {
    return mul(peers, std::max<std::uint64_t>(sizeof(WindowHeader), record_bytes) + 2U * sizeof(std::size_t) + 1U);
  }
  void beginWindow() noexcept {
    std::fill(m_filled.begin(), m_filled.end(), 0U);
    std::fill(m_remaining.begin(), m_remaining.end(), 0U);
    std::fill(m_header_seen.begin(), m_header_seen.end(), 0U);
  }
  template <class OnHeader, class OnRecord>
  void consume(std::size_t source, std::span<const std::uint8_t> fragment,
               const OnHeader& on_header, const OnRecord& on_record) {
    if (source >= m_filled.size()) refuse("fragment from an unknown rank");
    std::uint8_t* partial = m_partial.data() + source * m_unit;
    while (!fragment.empty()) {
      const bool header = m_header_seen[source] == 0U;
      if (!header && m_remaining[source] == 0U) refuse("bytes beyond the declared record count");
      const std::size_t need = header ? sizeof(WindowHeader) : m_record_bytes;
      const std::size_t take = std::min(need - m_filled[source], fragment.size());
      std::memcpy(partial + m_filled[source], fragment.data(), take);
      m_filled[source] += take;
      fragment = fragment.subspan(take);
      if (m_filled[source] < need) return;
      m_filled[source] = 0U;
      if (header) {
        WindowHeader parsed;
        std::memcpy(&parsed, partial, sizeof(parsed));
        on_header(parsed);
        m_header_seen[source] = 1U;
        m_remaining[source] = static_cast<std::size_t>(parsed.count);
      } else {
        --m_remaining[source];
        on_record(partial);
      }
    }
  }
  void requireComplete() const {
    for (std::size_t source = 0U; source < m_filled.size(); ++source) {
      if (m_filled[source] != 0U || m_remaining[source] != 0U) refuse("truncated window");
    }
  }

 private:
  std::size_t m_record_bytes = 0U;
  std::size_t m_unit = 0U;
  std::vector<std::uint8_t> m_partial;
  std::vector<std::size_t> m_filled;
  std::vector<std::size_t> m_remaining;
  std::vector<std::uint8_t> m_header_seen;
};

void requireHeader(const WindowHeader& header, CompositionStreamKind kind, const Layout& layout,
                   const CompositionDonorStreamOptions& options, std::uint64_t window_entries) {
  if (header.magic != k_magic || header.kind != static_cast<std::uint32_t>(kind)) refuse("wrong section");
  if (header.layout_signature != layout.signature || header.lanes != layout.lanes) {
    refuse("sender composition layout differs from the receiver");
  }
  if (header.sequence != options.sequence || header.stage != options.stage || header.epoch != options.epoch) {
    refuse("stale or foreign step, stage or epoch");
  }
  if (header.count == 0U || header.count > window_entries || header.count > header.total) {
    refuse("window count out of range");
  }
}

// The unit of every phase: entries per peer per round, agreed (minimum) over
// ranks. `per_entry` is the leased buffer cost of one entry to every peer.
[[nodiscard]] std::uint64_t windowEntries(
    const parallel::MpiContext& mpi_context, const CompositionDonorStreamOptions& options,
    std::uint64_t fixed_bytes, std::uint64_t per_entry_all_peers, std::exception_ptr failure) {
  std::uint64_t entries = 1U;
  if (!failure) {
    try {
      const std::uint64_t live = add(options.coexisting_bytes, fixed_bytes);
      const std::uint64_t minimum = add(live, per_entry_all_peers);
      if (minimum > options.communication_cap_bytes) {
        throw core::MemoryAdmissionError(
            "composition donor stream: communication cap cannot hold one entry per peer: need " +
            std::to_string(minimum) + " > cap " + std::to_string(options.communication_cap_bytes) +
            " bytes (coexisting " + std::to_string(options.coexisting_bytes) + ")");
      }
      // Half of what remains for window buffers, half for transport rounds.
      entries = std::max<std::uint64_t>(1U, (options.communication_cap_bytes - live) / 2U / per_entry_all_peers);
      entries = std::min<std::uint64_t>(entries, std::uint64_t{1} << 30U);
    } catch (...) {
      failure = std::current_exception();
    }
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "composition donor stream window");
  return mpi_context.allreduceMinUint64(entries);
}

struct Sender {
  std::vector<std::uint8_t> buffer;
  std::vector<std::span<const std::uint8_t>> views;
  std::size_t stride = 0U;  // per-destination capacity

  void prepare(std::size_t peers, std::size_t stride_bytes) {
    stride = stride_bytes;
    buffer.resize(mul(peers, stride_bytes));
    views.resize(peers);
  }
  void clear() noexcept { std::fill(views.begin(), views.end(), std::span<const std::uint8_t>{}); }
  [[nodiscard]] std::uint8_t* slot(std::size_t peer) noexcept { return buffer.data() + peer * stride; }
  [[nodiscard]] std::uint64_t backingBytes() const noexcept {
    return static_cast<std::uint64_t>(buffer.capacity()) +
        static_cast<std::uint64_t>(views.capacity()) * sizeof(views[0]);
  }
};

void exchange(const parallel::MpiContext& mpi_context, const CompositionDonorStreamOptions& options,
              CompositionStreamKind kind, Sender& sender, std::uint64_t lease_bytes,
              const parallel::AlltoallFragmentConsumer& consumer, CompositionDonorStreamStats& stats) {
  for (std::size_t peer = 0U; peer < sender.views.size(); ++peer) {
    const auto view = sender.views[peer];
    if (view.empty()) continue;
    stats.logical_sent_bytes += view.size();
    if (options.tamper) options.tamper(kind, std::span<std::uint8_t>(sender.slot(peer), view.size()));
  }
  const std::uint64_t backing = sender.backingBytes();
  parallel::GovernedAlltoallOptions transport;
  transport.governor = options.governor;
  transport.allow_cap_only = options.governor == nullptr;
  transport.communication_cap_bytes = options.communication_cap_bytes;
  transport.span_storage_bytes = backing;
  transport.coexisting_bytes = add(options.coexisting_bytes, lease_bytes > backing ? lease_bytes - backing : 0U);
  transport.owner = k_owner;
  transport.direct_send = true;
  std::uint64_t peak = 0U;
  transport.attempted_peak_bytes = &peak;
  (void)parallel::exchangeStreamingAlltoallSpans(mpi_context, sender.views, transport, consumer);
  stats.peak_attempted_bytes = std::max(stats.peak_attempted_bytes, peak);
}

[[nodiscard]] int ownerOf(CompositionRemoteOwners remote_owner, std::uint64_t id) {
  const auto it = std::lower_bound(remote_owner.begin(), remote_owner.end(),
                                   std::pair<std::uint64_t, int>{id, std::numeric_limits<int>::min()});
  if (it == remote_owner.end() || it->first != id) {
    refuse("remote cell " + std::to_string(id) + " has no known owner rank");
  }
  return it->second;
}

// begin + the temporary cursor of PeerGroups::build; charged even with no entry.
[[nodiscard]] std::uint64_t peerOffsetBytes(std::size_t peers) {
  return mul(peers + 1U, 2U * sizeof(std::size_t));
}

void requireWithinCap(std::uint64_t need, std::uint64_t cap) {
  if (need > cap) {
    throw core::MemoryAdmissionError(
        "composition donor stream: communication cap cannot hold one entry per peer: need " +
        std::to_string(need) + " > cap " + std::to_string(cap) + " bytes");
  }
}

[[nodiscard]] core::MemoryReservation admitBytes(core::MemoryGovernor* governor, std::uint64_t bytes) {
  core::MemoryReservation lease;
  if (governor != nullptr) {
    lease = governor->reserve(core::MemoryClass::kCommunication, bytes, k_owner);
    lease.commit();
  }
  return lease;
}

// Indices 0..count-1 grouped by destination rank, ascending within a group.
struct PeerGroups {
  std::vector<std::size_t> begin;
  std::vector<std::uint32_t> index;

  template <class IdOf>
  void build(std::size_t count, std::size_t peers, int me, CompositionRemoteOwners remote_owner,
             const IdOf& id_of) {
    begin.assign(peers + 1U, 0U);
    index.resize(count);
    if (count > std::numeric_limits<std::uint32_t>::max()) refuse("too many remote cells");
    std::vector<std::size_t> cursor(peers, 0U);
    for (std::size_t i = 0U; i < count; ++i) {
      const int owner = ownerOf(remote_owner, id_of(i));
      if (owner < 0 || static_cast<std::size_t>(owner) >= peers || owner == me) refuse("remote cell has no valid owner");
      ++begin[static_cast<std::size_t>(owner) + 1U];
    }
    for (std::size_t p = 0U; p < peers; ++p) begin[p + 1U] += begin[p];
    for (std::size_t i = 0U; i < count; ++i) {
      const auto p = static_cast<std::size_t>(ownerOf(remote_owner, id_of(i)));
      index[begin[p] + cursor[p]++] = static_cast<std::uint32_t>(i);
    }
  }
  [[nodiscard]] std::size_t count(std::size_t peer) const noexcept { return begin[peer + 1U] - begin[peer]; }
  [[nodiscard]] std::size_t largest() const noexcept {
    std::size_t out = 0U;
    for (std::size_t p = 0U; p + 1U < begin.size(); ++p) out = std::max(out, count(p));
    return out;
  }
};

[[nodiscard]] std::uint64_t roundsFor(std::uint64_t count, std::uint64_t window) {
  return count / window + (count % window != 0U ? 1U : 0U);
}

}  // namespace

void streamCompositionDonorFractions(
    const parallel::MpiContext& mpi_context,
    const core::SimulationState& state,
    physics::CompositionFluxAccumulator* flux,
    CompositionRemoteOwners remote_owner,
    std::span<const double> donor_base_delta,
    const CompositionDonorStreamOptions& options,
    CompositionDonorStreamStats& stats) {
  const auto peers = static_cast<std::size_t>(mpi_context.worldSize());
  const int me = mpi_context.worldRank();
  Layout layout;
  // Leases are declared before the storage they cover, so they outlive it.
  core::MemoryReservation index_lease;
  PeerGroups groups;
  std::span<double> table;
  std::uint64_t index_bytes = 0U;
  std::uint64_t table_bytes = 0U;  // the accumulator's donor table (stage-leased)
  std::size_t response_bytes = sizeof(std::uint64_t);
  const std::size_t request_bytes = sizeof(std::uint64_t);
  std::uint64_t fixed = 0U;
  std::uint64_t per_entry = 0U;  // window buffers of one entry to every peer
  std::uint64_t reference_bytes = 0U;
  std::exception_ptr failure;
  // Admit the borrowed-record upper bound before any id is collected.
  core::MemoryReservation reference_lease;
  std::vector<std::uint64_t> ids;
  try {
    parallel::internal::injectMpiTestFault(mpi_context, "composition_donor_request");
    if (options.communication_cap_bytes == 0U) refuse("a nonzero communication cap is required");
    layout = layoutOf(state);
    response_bytes = sizeof(std::uint64_t) + layout.lanes * sizeof(double);
    // Per entry and per peer: a request id out, an id held for the owner, a
    // response record out; headers, parsers and views are fixed.
    fixed = add(
        mul(peers, 3U * sizeof(WindowHeader) + sizeof(std::span<const std::uint8_t>) * 2U +
                       4U * sizeof(std::uint64_t)),
        add(WindowParser::storageBytes(peers, request_bytes), WindowParser::storageBytes(peers, response_bytes)));
    per_entry = mul(peers, 2U * request_bytes + response_bytes);
    if (flux != nullptr) reference_bytes = mul(flux->remoteDonorReferenceCount(), sizeof(std::uint64_t));
    const std::uint64_t need = add(reference_bytes, peerOffsetBytes(peers));
    requireWithinCap(add(options.coexisting_bytes, add(need, add(fixed, per_entry))),
                     options.communication_cap_bytes);
    reference_lease = admitBytes(options.governor, need);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "composition donor stream preflight");

  // With the unique count known, admit the index and check the table against
  // the cap before either exists.
  failure = nullptr;
  try {
    if (reference_bytes != 0U) ids = flux->requiredRemoteDonorIds();
    index_bytes = add(mul(ids.size(), sizeof(std::uint32_t)), peerOffsetBytes(peers));
    table_bytes = mul(ids.size(), response_bytes);
    const std::uint64_t exchange_live =
        add(add(index_bytes, table_bytes), add(fixed, per_entry));
    const std::uint64_t dedup_live =  // the id buffer and its trimmed copy
        add(reference_bytes, add(mul(ids.size(), sizeof(std::uint64_t)), peerOffsetBytes(peers)));
    requireWithinCap(add(options.coexisting_bytes, std::max(exchange_live, dedup_live)),
                     options.communication_cap_bytes);
    index_lease = admitBytes(options.governor, index_bytes);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "composition donor stream index admission");

  failure = nullptr;
  try {
    if (!ids.empty()) {
      const std::size_t count = ids.size();
      groups.build(count, peers, me, remote_owner, [&](std::size_t i) { return ids[i]; });
      ids.shrink_to_fit();
      table = flux->beginRemoteDonorFractions(std::move(ids), layout.lanes);
    } else {
      std::vector<std::uint64_t>().swap(ids);
      groups.begin.assign(peers + 1U, 0U);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  reference_lease = {};

  CompositionDonorStreamOptions phase = options;
  phase.coexisting_bytes = add(options.coexisting_bytes, add(index_bytes, table_bytes));
  std::uint64_t window = windowEntries(mpi_context, phase, fixed, per_entry, failure);
  // No larger than the largest request list anywhere.
  const std::uint64_t largest = mpi_context.allreduceMaxUint64(groups.largest());
  window = std::min(window, std::max<std::uint64_t>(largest, 1U));
  stats.donor_window_entries = window;
  const std::uint64_t rounds = mpi_context.allreduceMaxUint64(roundsFor(groups.largest(), window));
  stats.donor_rounds += rounds;
  if (rounds == 0U) return;

  const auto window_size = static_cast<std::size_t>(window);
  core::MemoryReservation lease;
  Sender requests;
  Sender responses;
  WindowParser request_parser;
  WindowParser response_parser;
  std::vector<std::uint64_t> inbound_ids;   // peers x window
  std::vector<std::uint64_t> inbound_count;
  std::vector<std::uint64_t> last_id;       // per requester, across rounds
  std::vector<std::uint64_t> answered;      // per owner, this round
  std::uint64_t lease_bytes = 0U;
  failure = nullptr;
  try {
    lease_bytes = add(fixed, mul(window, mul(peers, 2U * request_bytes + response_bytes)));
    if (options.governor != nullptr) {
      lease = options.governor->reserve(core::MemoryClass::kCommunication, lease_bytes, k_owner);
      lease.commit();
    }
    requests.prepare(peers, sizeof(WindowHeader) + window_size * request_bytes);
    responses.prepare(peers, sizeof(WindowHeader) + window_size * response_bytes);
    request_parser.prepare(peers, request_bytes);
    response_parser.prepare(peers, response_bytes);
    inbound_ids.resize(mul(peers, window));
    inbound_count.resize(peers);
    last_id.assign(peers, 0U);
    answered.resize(peers);
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "composition donor stream admission");
  stats.peak_stream_buffer_bytes = std::max(stats.peak_stream_buffer_bytes, lease_bytes + index_bytes);
  const std::span<const std::uint64_t> donor_ids =
      flux != nullptr ? flux->remoteDonorIds() : std::span<const std::uint64_t>{};

  const auto header = [&](CompositionStreamKind kind, std::uint64_t count, std::uint64_t total) {
    return WindowHeader{.kind = static_cast<std::uint32_t>(kind), .stage = options.stage,
                        .layout_signature = layout.signature, .lanes = layout.lanes,
                        .sequence = options.sequence, .epoch = options.epoch, .count = count, .total = total};
  };

  for (std::uint64_t round = 0U; round < rounds; ++round) {
    const std::size_t first = static_cast<std::size_t>(round) * window_size;
    requests.clear();
    for (std::size_t p = 0U; p < peers; ++p) {
      const std::size_t total = groups.count(p);
      if (first >= total) continue;
      const std::size_t n = std::min(window_size, total - first);
      std::uint8_t* out = requests.slot(p);
      const WindowHeader h = header(CompositionStreamKind::kRequest, n, total);
      std::memcpy(out, &h, sizeof(h));
      for (std::size_t j = 0U; j < n; ++j) {
        const std::uint64_t id = donor_ids[groups.index[groups.begin[p] + first + j]];
        std::memcpy(out + sizeof(h) + j * request_bytes, &id, sizeof(id));
      }
      requests.views[p] = {out, sizeof(h) + n * request_bytes};
    }
    request_parser.beginWindow();
    std::fill(inbound_count.begin(), inbound_count.end(), 0U);
    const auto take_request = [&](std::size_t source, std::size_t, std::span<const std::uint8_t> fragment) {
      request_parser.consume(
          source, fragment,
          [&](const WindowHeader& h) {
            requireHeader(h, CompositionStreamKind::kRequest, layout, options, window);
          },
          [&](const std::uint8_t* record) {
            std::uint64_t id = 0U;
            std::memcpy(&id, record, sizeof(id));
            if (id == 0U || id <= last_id[source]) refuse("duplicate or unordered donor request");
            if (inbound_count[source] >= window) refuse("donor request window overflow");
            last_id[source] = id;
            inbound_ids[source * window_size + inbound_count[source]++] = id;
          });
    };
    exchange(mpi_context, phase, CompositionStreamKind::kRequest, requests, lease_bytes, take_request, stats);

    failure = nullptr;
    try {
      parallel::internal::injectMpiTestFault(mpi_context, "composition_donor_response");
      request_parser.requireComplete();
      responses.clear();
      const auto& sidecar = state.gas_composition;
      const std::size_t lanes = layout.lanes;
      const std::size_t rows = sidecar.enabled() ? sidecar.rowCount() : 0U;
      if (!donor_base_delta.empty() && donor_base_delta.size() != lanes * rows) {
        refuse("donor base delta does not match lanes x rows");
      }
      for (std::size_t p = 0U; p < peers; ++p) {
        const std::size_t n = static_cast<std::size_t>(inbound_count[p]);
        if (n == 0U) continue;
        if (!sidecar.enabled()) refuse("donor requested from a rank without composition");
        const auto& d = sidecar.descriptor();
        std::uint8_t* out = responses.slot(p);
        const WindowHeader h = header(CompositionStreamKind::kResponse, n, n);
        std::memcpy(out, &h, sizeof(h));
        for (std::size_t j = 0U; j < n; ++j) {
          const std::uint64_t id = inbound_ids[p * window_size + j];
          const auto row = state.rowForGasCellId(id);
          if (!row.has_value()) refuse("donor request for a cell this rank does not own");
          const auto donor = [&](std::size_t lane) {
            const double base = sidecar.value(lane, *row);
            return donor_base_delta.empty() ? base : base + donor_base_delta[lane * rows + *row];
          };
          double gas_mass = 0.0;
          for (std::uint32_t l = 0; l < d.element_lane_count; ++l) gas_mass += donor(d.element_lane_begin + l);
          for (std::uint32_t l = 0; l < d.dust_lane_count; ++l) gas_mass += donor(d.dust_lane_begin + l);
          if (!(gas_mass > 0.0)) refuse("requested donor has no composition mass");
          std::uint8_t* record = out + sizeof(h) + j * response_bytes;
          std::memcpy(record, &id, sizeof(id));
          for (std::size_t l = 0U; l < lanes; ++l) {
            const double fraction = donor(l) / gas_mass;
            if (!std::isfinite(fraction)) refuse("requested donor has a non-finite fraction");
            std::memcpy(record + sizeof(id) + l * sizeof(double), &fraction, sizeof(double));
          }
        }
        responses.views[p] = {out, sizeof(h) + n * response_bytes};
      }
    } catch (...) {
      failure = std::current_exception();
    }
    mpi_context.rethrowCollectivePreparationFailure(failure, "composition donor responses");

    response_parser.beginWindow();
    std::fill(answered.begin(), answered.end(), 0U);
    const auto take_response = [&](std::size_t source, std::size_t, std::span<const std::uint8_t> fragment) {
      const std::size_t total = groups.count(source);
      const std::size_t expected = first < total ? std::min(window_size, total - first) : 0U;
      response_parser.consume(
          source, fragment,
          [&](const WindowHeader& h) {
            requireHeader(h, CompositionStreamKind::kResponse, layout, options, window);
            if (h.count != expected) refuse("donor response count differs from the request");
          },
          [&](const std::uint8_t* record) {
            if (answered[source] >= expected) refuse("unrequested donor response");
            const std::size_t row = groups.index[groups.begin[source] + first + answered[source]];
            std::uint64_t id = 0U;
            std::memcpy(&id, record, sizeof(id));
            if (id != donor_ids[row]) refuse("donor response for the wrong cell");
            for (std::size_t l = 0U; l < layout.lanes; ++l) {
              double value = 0.0;
              std::memcpy(&value, record + sizeof(id) + l * sizeof(double), sizeof(double));
              if (!std::isfinite(value)) refuse("non-finite donor fraction");
              table[row * layout.lanes + l] = value;
            }
            ++answered[source];
          });
    };
    exchange(mpi_context, phase, CompositionStreamKind::kResponse, responses, lease_bytes, take_response, stats);

    failure = nullptr;
    try {
      response_parser.requireComplete();
      for (std::size_t p = 0U; p < peers; ++p) {
        const std::size_t total = groups.count(p);
        const std::size_t expected = first < total ? std::min(window_size, total - first) : 0U;
        if (answered[p] != expected) refuse("missing donor response");
      }
    } catch (...) {
      failure = std::current_exception();
    }
    mpi_context.rethrowCollectivePreparationFailure(failure, "composition donor response coverage");
  }
}

void streamCompositionCorrections(
    const parallel::MpiContext& mpi_context,
    const core::SimulationState& state,
    physics::CompositionFluxAccumulator* flux,
    CompositionRemoteOwners remote_owner,
    const CompositionDonorStreamOptions& options,
    CompositionDonorStreamStats& stats) {
  const auto peers = static_cast<std::size_t>(mpi_context.worldSize());
  const int me = mpi_context.worldRank();
  Layout layout;
  core::MemoryReservation index_lease;  // outlives the groups it covers
  PeerGroups groups;
  std::uint64_t index_bytes = 0U;
  std::uint64_t population_bytes = 0U;  // the accumulator's corrections (stage-leased)
  std::size_t record_bytes = sizeof(std::uint64_t);
  std::exception_ptr failure;
  try {
    if (options.communication_cap_bytes == 0U) refuse("a nonzero communication cap is required");
    layout = layoutOf(state);
    record_bytes = sizeof(std::uint64_t) + layout.lanes * sizeof(double);
    const std::size_t count = flux != nullptr ? flux->outboundRemoteCorrections().size() : 0U;
    index_bytes = add(mul(count, sizeof(std::uint32_t)), peerOffsetBytes(peers));
    if (count != 0U) {
      const auto& outbound = flux->outboundRemoteCorrections();
      population_bytes = mul(count, sizeof(outbound[0]) + layout.lanes * sizeof(double));
    }
    requireWithinCap(add(options.coexisting_bytes, add(index_bytes, population_bytes)),
                     options.communication_cap_bytes);
    index_lease = admitBytes(options.governor, index_bytes);
    if (count != 0U) {
      const auto& outbound = flux->outboundRemoteCorrections();
      for (std::size_t i = 0U; i < outbound.size(); ++i) {
        if (outbound[i].lane_delta_code.size() != layout.lanes ||
            (i != 0U && outbound[i - 1U].gas_cell_id >= outbound[i].gas_cell_id)) {
          refuse("outbound corrections are malformed or unordered");
        }
      }
      groups.build(outbound.size(), peers, me, remote_owner,
                   [&](std::size_t i) { return outbound[i].gas_cell_id; });
    }
    if (groups.begin.empty()) groups.begin.assign(peers + 1U, 0U);
  } catch (...) {
    failure = std::current_exception();
  }

  CompositionDonorStreamOptions phase = options;
  phase.coexisting_bytes = add(options.coexisting_bytes, add(index_bytes, population_bytes));
  const std::uint64_t fixed = add(
      mul(peers, sizeof(WindowHeader) + sizeof(std::span<const std::uint8_t>) + 2U * sizeof(std::uint64_t)),
      add(WindowParser::storageBytes(peers, record_bytes), record_bytes));
  std::uint64_t window = windowEntries(mpi_context, phase, fixed, mul(peers, record_bytes), failure);
  const std::uint64_t largest = mpi_context.allreduceMaxUint64(groups.largest());
  window = std::min(window, std::max<std::uint64_t>(largest, 1U));
  stats.correction_window_entries = window;
  const auto window_size = static_cast<std::size_t>(window);

  core::MemoryReservation lease;
  Sender sender;
  WindowParser parser;
  std::vector<double> lanes;
  std::uint64_t lease_bytes = 0U;
  // One source at a time, so inbound corrections are applied in (source rank,
  // gas_cell_id) order whatever the window size.
  for (std::size_t source = 0U; source < peers; ++source) {
    const std::uint64_t local_rounds =
        static_cast<std::size_t>(me) == source ? roundsFor(groups.largest(), window) : 0U;
    const std::uint64_t rounds = mpi_context.allreduceMaxUint64(local_rounds);
    if (rounds == 0U) continue;
    stats.correction_rounds += rounds;
    if (lease_bytes == 0U) {
      failure = nullptr;
      try {
        lease_bytes = add(fixed, mul(window, mul(peers, record_bytes)));
        if (options.governor != nullptr) {
          lease = options.governor->reserve(core::MemoryClass::kCommunication, lease_bytes, k_owner);
          lease.commit();
        }
        sender.prepare(peers, sizeof(WindowHeader) + window_size * record_bytes);
        parser.prepare(peers, record_bytes);
        lanes.resize(layout.lanes);
      } catch (...) {
        failure = std::current_exception();
      }
      mpi_context.rethrowCollectivePreparationFailure(failure, "composition correction stream admission");
      stats.peak_stream_buffer_bytes = std::max(stats.peak_stream_buffer_bytes, lease_bytes + index_bytes);
    }
    std::uint64_t received = 0U;
    std::uint64_t declared = 0U;
    std::uint64_t last_id = 0U;
    for (std::uint64_t round = 0U; round < rounds; ++round) {
      const std::size_t first = static_cast<std::size_t>(round) * window_size;
      sender.clear();
      failure = nullptr;
      try {
        parallel::internal::injectMpiTestFault(mpi_context, "composition_correction");
        for (std::size_t p = 0U; static_cast<std::size_t>(me) == source && p < peers; ++p) {
          const std::size_t total = groups.count(p);
          if (first >= total) continue;
          const std::size_t n = std::min(window_size, total - first);
          std::uint8_t* out = sender.slot(p);
          const WindowHeader h{.kind = static_cast<std::uint32_t>(CompositionStreamKind::kCorrection),
                               .stage = options.stage, .layout_signature = layout.signature,
                               .lanes = layout.lanes, .sequence = options.sequence, .epoch = options.epoch,
                               .count = n, .total = total};
          std::memcpy(out, &h, sizeof(h));
          for (std::size_t j = 0U; j < n; ++j) {
            const auto& correction = flux->outboundRemoteCorrections()[groups.index[groups.begin[p] + first + j]];
            std::uint8_t* record = out + sizeof(h) + j * record_bytes;
            std::memcpy(record, &correction.gas_cell_id, sizeof(std::uint64_t));
            std::memcpy(record + sizeof(std::uint64_t), correction.lane_delta_code.data(),
                        layout.lanes * sizeof(double));
          }
          sender.views[p] = {out, sizeof(h) + n * record_bytes};
        }
      } catch (...) {
        failure = std::current_exception();
      }
      mpi_context.rethrowCollectivePreparationFailure(failure, "composition correction encoding");
      parser.beginWindow();
      const auto take = [&](std::size_t from, std::size_t, std::span<const std::uint8_t> fragment) {
        if (from != source) refuse("correction from an unexpected rank");
        parser.consume(
            from, fragment,
            [&](const WindowHeader& h) {
              requireHeader(h, CompositionStreamKind::kCorrection, layout, options, window);
              if (flux == nullptr) refuse("correction delivered to a rank without composition");
              if (declared != 0U && h.total != declared) refuse("correction total changed between windows");
              declared = h.total;
            },
            [&](const std::uint8_t* record) {
              std::uint64_t id = 0U;
              std::memcpy(&id, record, sizeof(id));
              if (id <= last_id) refuse("duplicate or unordered correction");
              last_id = id;
              std::memcpy(lanes.data(), record + sizeof(id), layout.lanes * sizeof(double));
              flux->addInboundCorrection(state, id, lanes);
              ++received;
            });
      };
      exchange(mpi_context, phase, CompositionStreamKind::kCorrection, sender, lease_bytes, take, stats);
      failure = nullptr;
      try {
        parser.requireComplete();
        if (round + 1U == rounds && received != declared) refuse("missing corrections");
      } catch (...) {
        failure = std::current_exception();
      }
      mpi_context.rethrowCollectivePreparationFailure(failure, "composition correction coverage");
    }
  }
}

void completeBoundedCompositionTransport(
    const parallel::MpiContext& mpi_context,
    core::SimulationState& state,
    physics::CompositionFluxAccumulator* flux,
    CompositionRemoteOwners remote_owner,
    std::span<const double> stage_a_delta,
    bool intermediate,
    const CompositionDonorStreamOptions& options,
    CompositionDonorStreamStats& stats,
    const std::function<void(const physics::CompositionFluxAccumulator&)>& on_donor_table) {
  streamCompositionDonorFractions(mpi_context, state, flux, remote_owner, stage_a_delta, options, stats);
  std::exception_ptr failure;
  try {
    if (flux != nullptr) {
      if (on_donor_table) on_donor_table(*flux);
      flux->prepareDeferred(state);
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "distributed composition deferred prepare");
  streamCompositionCorrections(mpi_context, state, flux, remote_owner, options, stats);
  failure = nullptr;
  try {
    if (flux != nullptr) {
      // Pass 06: stage-B half reversal of the retained stage-A delta.
      if (!stage_a_delta.empty()) flux->addScaledDelta(stage_a_delta, +0.5);
      flux->validatePrepared(state);
      if (!intermediate) {
        admitCompositionSparseActivation(state, *flux, options.governor,
                                         "hydro.distributed_amr.adaptive_chemistry_rows");
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }
  mpi_context.rethrowCollectivePreparationFailure(failure, "distributed composition validation");
}

}  // namespace cosmosim::workflows::internal

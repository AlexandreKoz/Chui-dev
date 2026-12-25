#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/amr_patch_migration_builder.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_scheduler.hpp"

namespace cosmosim::workflows::internal::migration_wire {

// v3: CHUI Part 2 gas composition payload; v4: black-hole/tracer host as gas_cell_id
inline constexpr std::uint32_t k_particle_record_wire_version = 4U;
inline constexpr std::uint32_t k_dmo_particle_record_wire_version = 1U;
// v4: CHUI Part 2 gas composition payload. v5 (P1-55-01): temporal-history
// cells carry the dual-energy auxiliary rho*e start/end endpoints.
// v6 (pass 06): optional authoritative magnetic face payload (MHD migration).
// v7 (continuation F03/I03): + radiation moments payload.
inline constexpr std::uint32_t k_amr_patch_record_wire_version = 9U;  // v9: photochemistry remainder after the radiation lanes
// v2 (Pass 17A2, M16-02): + 64-bit FNV-1a digest of the complete logical
// record, carried by every fragment and verified before decode. Transient
// in-flight wire only (never persisted in snapshots or restarts).
inline constexpr std::uint32_t k_fragment_wire_version = 2U;
inline constexpr std::size_t k_fragment_header_bytes =
    sizeof(std::uint32_t) + sizeof(std::uint64_t) * 4U + sizeof(std::uint32_t);
inline constexpr std::uint64_t k_fnv1a64_offset_basis = 0xcbf29ce484222325ULL;
inline constexpr std::uint64_t k_fnv1a64_prime = 0x100000001b3ULL;


struct DmoParticleMigrationRecord {
  std::uint64_t particle_id = 0U;
  std::uint64_t sfc_key = 0U;
  double position_x_comoving = 0.0;
  double position_y_comoving = 0.0;
  double position_z_comoving = 0.0;
  double velocity_x_peculiar = 0.0;
  double velocity_y_peculiar = 0.0;
  double velocity_z_peculiar = 0.0;
  double mass_code = 0.0;
};

struct FragmentView {
  std::uint64_t record_sequence = 0U;
  std::uint64_t record_total_bytes = 0U;
  std::uint64_t fragment_offset = 0U;
  std::uint64_t record_digest = 0U;
  std::span<const std::uint8_t> payload{};
};

// Exact logical wire length and FNV-1a-64 digest of a record, computed by one
// non-allocating traversal of the native record (no encoded image).
struct RecordWireDigest {
  std::uint64_t bytes = 0U;
  std::uint64_t fnv1a64 = k_fnv1a64_offset_basis;
};

[[nodiscard]] std::uint64_t fnv1a64(
    std::span<const std::uint8_t> bytes,
    std::uint64_t seed = k_fnv1a64_offset_basis) noexcept;

struct ParticleWireReferenceWidths {
  std::size_t dark_matter_bytes = 0U;
  std::size_t gas_extra_bytes = 0U;
  std::size_t star_extra_bytes = 0U;
  std::size_t black_hole_extra_bytes = 0U;
  std::size_t tracer_extra_bytes = 0U;
};

struct PacketCapacityPlan {
  std::size_t per_peer_packet_bytes = 0U;
  std::size_t fragment_payload_bytes = 0U;
  std::size_t aggregate_packet_bytes = 0U;
};

[[nodiscard]] PacketCapacityPlan planPacketCapacity(
    std::size_t transport_round_limit_bytes,
    std::size_t rank_count);

[[nodiscard]] std::vector<std::uint8_t> encodeDmoParticleMigrationRecord(
    const DmoParticleMigrationRecord& record);
[[nodiscard]] DmoParticleMigrationRecord decodeDmoParticleMigrationRecord(
    std::span<const std::uint8_t> bytes);
[[nodiscard]] constexpr std::size_t dmoParticleMigrationWireBytes() noexcept {
  return sizeof(std::uint32_t) + sizeof(std::uint64_t) * 2U + sizeof(double) * 7U;
}

[[nodiscard]] std::vector<std::uint8_t> encodeParticleMigrationRecord(
    const core::ParticleMigrationRecord& record);
[[nodiscard]] core::ParticleMigrationRecord decodeParticleMigrationRecord(
    std::span<const std::uint8_t> bytes);

[[nodiscard]] std::vector<std::uint8_t> encodeAmrPatchMigrationRecord(
    const core::AmrPatchMigrationRecord& record);
[[nodiscard]] core::AmrPatchMigrationRecord decodeAmrPatchMigrationRecord(
    std::span<const std::uint8_t> bytes);

[[nodiscard]] RecordWireDigest digestParticleMigrationRecord(
    const core::ParticleMigrationRecord& record);
[[nodiscard]] RecordWireDigest digestAmrPatchMigrationRecord(
    const core::AmrPatchMigrationRecord& record);
[[nodiscard]] RecordWireDigest digestDmoParticleMigrationRecord(
    const DmoParticleMigrationRecord& record);

// Range producers: write exactly bytes [offset, offset + out.size()) of the
// record's logical wire image into `out` (caller-owned bounded storage) by
// re-traversing the native record. Throws std::out_of_range if the range is
// not inside the record. CPU cost is one record traversal per range; memory
// is O(out.size()).
void encodeParticleMigrationRecordRange(
    const core::ParticleMigrationRecord& record, std::uint64_t offset, std::span<std::uint8_t> out);
void encodeAmrPatchMigrationRecordRange(
    const core::AmrPatchMigrationRecord& record, std::uint64_t offset, std::span<std::uint8_t> out);
void encodeDmoParticleMigrationRecordRange(
    const DmoParticleMigrationRecord& record, std::uint64_t offset, std::span<std::uint8_t> out);

[[nodiscard]] std::vector<std::uint8_t> encodeFragment(
    std::uint64_t record_sequence,
    std::uint64_t record_total_bytes,
    std::uint64_t fragment_offset,
    std::span<const std::uint8_t> payload,
    std::uint64_t record_digest = k_fnv1a64_offset_basis);

// Writes the v2 fragment header into `buffer` (resized to header + payload
// bytes; callers reserve the bounded per-peer packet capacity once) and returns
// the payload region for a range producer to fill in place.
[[nodiscard]] std::span<std::uint8_t> prepareFragment(
    std::vector<std::uint8_t>& buffer,
    std::uint64_t record_sequence,
    std::uint64_t record_total_bytes,
    std::uint64_t fragment_offset,
    std::uint64_t record_digest,
    std::size_t payload_bytes);
[[nodiscard]] FragmentView decodeFragment(std::span<const std::uint8_t> bytes);

// Source-grounded upper bounds that require no population-scale temporary
// encoding. Runtime migration admission uses these before record/wire staging.
[[nodiscard]] std::size_t estimateParticleMigrationWireUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_particle_index);
[[nodiscard]] std::size_t estimateAmrPatchMigrationWireUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_patch_index);
[[nodiscard]] std::size_t estimateParticleMigrationDynamicHeapUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_particle_index);
[[nodiscard]] std::size_t estimateAmrPatchMigrationDynamicHeapUpperBoundBytes(
    const core::SimulationState& state,
    std::uint32_t local_patch_index);

[[nodiscard]] ParticleWireReferenceWidths particleWireReferenceWidths();

// Pass 17A2 (M16-02): sender cursor for one peer. Holds only the record
// index, the fragment offset and the record's digest; the encoded image is
// never materialised. Each call emits one fragment of at most
// `fragment_payload_limit` payload bytes into `buffer`.
class OutboundRecordStream {
 public:
  [[nodiscard]] bool pending(std::size_t record_count) const noexcept { return m_record_index < record_count; }
  [[nodiscard]] std::size_t recordIndex() const noexcept { return m_record_index; }

  template <typename TRecord, typename TDigest, typename TEncodeRange>
  void emitFragment(std::span<const TRecord> records, std::size_t fragment_payload_limit,
                    std::uint64_t max_record_bytes, TDigest&& digest, TEncodeRange&& encode_range,
                    std::vector<std::uint8_t>& buffer) {
    if (m_record_index >= records.size()) throw std::logic_error("migration outbound stream has no pending record");
    if (fragment_payload_limit == 0U) throw std::invalid_argument("migration fragment payload limit must be positive");
    const TRecord& record = records[m_record_index];
    if (m_offset == 0U) {
      m_digest = digest(record);
      if (m_digest.bytes == 0U || (max_record_bytes != 0U && m_digest.bytes > max_record_bytes)) {
        throw std::runtime_error("migration record encoder exceeded its agreed extent");
      }
    }
    const std::uint64_t remaining = m_digest.bytes - m_offset;
    const std::size_t payload_bytes = remaining < fragment_payload_limit
        ? static_cast<std::size_t>(remaining) : fragment_payload_limit;
    const std::span<std::uint8_t> payload = prepareFragment(
        buffer, static_cast<std::uint64_t>(m_record_index), m_digest.bytes, m_offset, m_digest.fnv1a64,
        payload_bytes);
    encode_range(record, m_offset, payload);
    m_offset += payload_bytes;
    if (m_offset == m_digest.bytes) {
      ++m_record_index;
      m_offset = 0U;
      m_digest = {};
    }
  }

 private:
  std::size_t m_record_index = 0U;
  std::uint64_t m_offset = 0U;
  RecordWireDigest m_digest{};
};

// Pass 17A2 (M16-02): receiver for one peer. Enforces, before any decode:
// strict record sequence (no duplicate/reordered/foreign record), contiguous
// offsets (no gap, overlap or duplicate fragment), a constant declared extent
// that is positive and within the agreed per-peer bound (no overlong record),
// no record beyond the agreed count, and the record digest over the complete
// coverage (corrupt sections are rejected). The one in-flight record buffer is
// bounded by `max_record_bytes` and released after each record.
class InboundRecordAssembler {
 public:
  InboundRecordAssembler() = default;
  InboundRecordAssembler(std::uint64_t expected_records, std::uint64_t max_record_bytes) noexcept
      : m_expected_records(expected_records), m_max_record_bytes(max_record_bytes) {}

  // Returns true when the fragment completed a record; the verified bytes are
  // then available from completedRecord() until releaseCompleted().
  bool accept(const FragmentView& fragment);
  [[nodiscard]] std::span<const std::uint8_t> completedRecord() const;
  void releaseCompleted();
  // End-of-stream exact coverage: every agreed record arrived completely.
  void requireComplete() const;
  [[nodiscard]] std::uint64_t completedRecords() const noexcept { return m_sequence; }
  [[nodiscard]] std::uint64_t capacityBytes() const noexcept { return m_buffer.capacity(); }

 private:
  std::uint64_t m_expected_records = 0U;
  std::uint64_t m_max_record_bytes = 0U;
  std::uint64_t m_sequence = 0U;
  std::uint64_t m_total_bytes = 0U;
  std::uint64_t m_received_bytes = 0U;
  std::uint64_t m_digest = 0U;
  bool m_active = false;
  bool m_completed = false;
  std::vector<std::uint8_t> m_buffer;
};

// Pass 20B (R20-06, M16-02): the wire image of one outbound AMR patch,
// produced directly from the authoritative state and gas scheduler as checked
// byte ranges. Byte-identical to
// encodeAmrPatchMigrationRecord(packAmrPatchMigrationRecords(patch)) with the
// destination rank applied (as the runtime applied it). No native record and
// no encoded image exists; a range costs O(range), not O(patch).
// Requires drained pending flux registers and temporal history for the patch,
// a gas scheduler aligned with the cells and a validated dense identity map
// (checked by the caller once per migration).
class AmrPatchStateWireSource {
 public:
  AmrPatchStateWireSource(const core::SimulationState& state,
                          const core::HierarchicalTimeBinScheduler& gas_scheduler,
                          std::uint32_t patch_index, std::uint32_t destination_rank);

  [[nodiscard]] std::uint64_t bytes() const noexcept { return m_bytes; }
  [[nodiscard]] core::AmrPatchInboundShape shape() const noexcept { return m_shape; }
  // One traversal of the logical image; checks its length against bytes().
  [[nodiscard]] RecordWireDigest digest() const;
  void encodeRange(std::uint64_t offset, std::span<std::uint8_t> out) const;

  // Writer-facing view (used by the single layout definition in the source).
  [[nodiscard]] const core::SimulationState& state() const noexcept { return *m_state; }
  [[nodiscard]] const core::HierarchicalTimeBinScheduler& gasScheduler() const noexcept { return *m_scheduler; }
  [[nodiscard]] std::uint32_t patchIndex() const noexcept { return m_patch_index; }
  [[nodiscard]] std::uint32_t destinationRank() const noexcept { return m_destination; }
  [[nodiscard]] const core::MagneticFacePatchRecord* magnetic() const noexcept { return m_magnetic; }
  [[nodiscard]] const core::RadiationPatchRecord* radiation() const noexcept { return m_radiation; }
  [[nodiscard]] std::size_t compositionWidth() const noexcept { return m_composition_width; }

 private:
  const core::SimulationState* m_state = nullptr;
  const core::HierarchicalTimeBinScheduler* m_scheduler = nullptr;
  std::uint32_t m_patch_index = 0U;
  std::uint32_t m_destination = 0U;
  const core::MagneticFacePatchRecord* m_magnetic = nullptr;
  const core::RadiationPatchRecord* m_radiation = nullptr;
  std::size_t m_composition_width = 0U;
  core::AmrPatchInboundShape m_shape{};
  std::uint64_t m_bytes = 0U;
};

// Incremental decoder of one AMR patch record stream: consumes arbitrary
// fragments and writes each section straight into the preadmitted builder
// lanes. One staging element (at most one cell record) is buffered; face and
// radiation values are written in small batches. Every count, extent and
// identity is checked against the agreed shape before it is used; the record
// digest is verified by the transport before the candidate can publish.
class AmrPatchStreamDecoder {
 public:
  // composition_width: the packed row width of the destination layout (0 when
  // composition is disabled); it bounds the staging element.
  explicit AmrPatchStreamDecoder(std::size_t composition_width);

  // Starts one record. `schedulers` receives the shape's cell_count gas
  // scheduler identity records.
  void begin(core::AmrPatchMigrationBuilder& builder, std::size_t slot,
             const core::AmrPatchInboundShape& shape, std::uint64_t total_bytes,
             std::span<core::GasCellSchedulerMigrationRecord> schedulers);
  void feed(std::span<const std::uint8_t> bytes);
  // Requires the exact end of the record and finishes the builder slot.
  void finish();
  [[nodiscard]] bool active() const noexcept { return m_builder != nullptr; }
  // Bytes of the retained staging buffer (admission accounting).
  [[nodiscard]] static std::uint64_t stagingBytes(std::size_t composition_width) noexcept;

 private:
  enum class Section : std::uint8_t {
    kHead, kCellPrefix, kCellComposition, kSchedulerCount, kScheduler, kLegacyCounts, kMagneticFlag,
    kMagneticShaLength, kMagneticSha, kMagneticHeader, kMagneticCount, kMagneticValues, kRadiationFlag,
    kRadiationShaLength, kRadiationSha, kRadiationHeader, kRadiationCount, kRadiationValues, kDone
  };
  void expect(Section section, std::size_t bytes);
  void handle();
  void consumeValues(std::span<const std::uint8_t>& bytes);
  void nextValueLane();
  void enterRadiation();

  std::size_t m_composition_width = 0U;
  core::AmrPatchMigrationBuilder* m_builder = nullptr;
  std::size_t m_slot = 0U;
  core::AmrPatchInboundShape m_shape{};
  std::span<core::GasCellSchedulerMigrationRecord> m_schedulers{};
  std::uint64_t m_total = 0U;
  std::uint64_t m_consumed = 0U;
  Section m_section = Section::kDone;
  std::size_t m_need = 0U;
  std::vector<std::uint8_t> m_staging;
  std::size_t m_index = 0U;      // cell / scheduler index
  std::size_t m_lane = 0U;       // face axis or radiation lane
  std::uint64_t m_values = 0U;   // values of the current lane
  std::uint64_t m_value_index = 0U;
  std::uint64_t m_sha_length = 0U;
  std::string m_sha;
  std::uint32_t m_radiation_groups = 0U;
};

}  // namespace cosmosim::workflows::internal::migration_wire

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/memory_governor.hpp"

#include <algorithm>
#include <exception>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>

#include "core/internal/text_codec.hpp"

namespace cosmosim::core {
namespace {
[[nodiscard]] std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\n\r");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\n\r");
  return value.substr(first, last - first + 1);
}

[[nodiscard]] std::uint64_t parseUint64(std::string_view value, const std::string& key) {
  std::uint64_t parsed = 0;
  const auto* begin = value.data();
  const auto* end = value.data() + value.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end) {
    throw std::invalid_argument("StateMetadata.deserialize: invalid integer for key '" + key + "'");
  }
  return parsed;
}

[[nodiscard]] std::uint32_t parseUint32(std::string_view value, const std::string& key) {
  const auto parsed = parseUint64(value, key);
  if (parsed > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("StateMetadata.deserialize: integer overflow for key '" + key + "'");
  }
  return static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] double parseDouble(std::string_view value, const std::string& key) {
  std::string temp(value);
  char* end = nullptr;
  const double parsed = std::strtod(temp.c_str(), &end);
  if (end != temp.c_str() + static_cast<std::ptrdiff_t>(temp.size()) || !std::isfinite(parsed)) {
    throw std::invalid_argument(
        "StateMetadata.deserialize: invalid floating-point value for key '" + key + "'");
  }
  return parsed;
}
}  // namespace

std::string StateMetadata::serialize() const {
  if (schema_version != 2U && schema_version != 3U) {
    throw std::invalid_argument("StateMetadata.serialize: unsupported schema_version");
  }
  const auto encode_string = [this](std::string_view value) {
    if (schema_version >= 3U) {
      return internal::escapeTextLine(value);
    }
    if (value.find_first_of("\n\r") != std::string_view::npos) {
      throw std::invalid_argument(
          "StateMetadata.serialize: schema v2 cannot represent embedded line breaks; use schema v3");
    }
    return std::string(value);
  };

  std::ostringstream out;
  out << "schema_version=" << schema_version << '\n';
  out << "run_name=" << encode_string(run_name) << '\n';
  out << "normalized_config_hash=" << normalized_config_hash << '\n';
  out << "normalized_config_hash_hex=" << encode_string(normalized_config_hash_hex) << '\n';
  out << "step_index=" << step_index << '\n';
  out << "scale_factor=" << scale_factor << '\n';
  out << "snapshot_stem=" << encode_string(snapshot_stem) << '\n';
  out << "restart_stem=" << encode_string(restart_stem) << '\n';
  return out.str();
}

StateMetadata StateMetadata::deserialize(std::string_view text) {
  std::unordered_set<std::string> seen_keys;
  std::unordered_map<std::string, std::string> raw_values;
  std::istringstream in{std::string(text)};
  std::string line;

  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto equal_pos = line.find('=');
    if (equal_pos == std::string::npos || equal_pos == 0U) {
      throw std::invalid_argument("StateMetadata.deserialize: malformed line '" + line + "'");
    }
    const std::string key = trim(line.substr(0, equal_pos));
    if (key.empty()) {
      throw std::invalid_argument("StateMetadata.deserialize: malformed line '" + line + "'");
    }
    if (!seen_keys.insert(key).second) {
      throw std::invalid_argument("StateMetadata.deserialize: duplicate key '" + key + "'");
    }
    raw_values.emplace(key, line.substr(equal_pos + 1U));
  }

  static const std::array<std::string_view, 8> k_required_keys = {
      "schema_version", "run_name", "normalized_config_hash", "normalized_config_hash_hex",
      "step_index", "scale_factor", "snapshot_stem", "restart_stem"};
  for (const std::string_view key : k_required_keys) {
    if (!seen_keys.contains(std::string(key))) {
      throw std::invalid_argument("StateMetadata.deserialize: missing required key '" + std::string(key) + "'");
    }
  }
  if (seen_keys.size() != k_required_keys.size()) {
    for (const auto& [key, value] : raw_values) {
      (void)value;
      if (std::find(k_required_keys.begin(), k_required_keys.end(), key) == k_required_keys.end()) {
        throw std::invalid_argument("StateMetadata.deserialize: unknown key '" + key + "'");
      }
    }
  }

  StateMetadata metadata;
  metadata.schema_version = parseUint32(trim(raw_values.at("schema_version")), "schema_version");
  if (metadata.schema_version != 2U && metadata.schema_version != 3U) {
    throw std::invalid_argument("StateMetadata.deserialize: unsupported schema_version");
  }
  const auto decode_string = [&metadata](const std::string& raw, const char* key) {
    if (metadata.schema_version >= 3U) {
      return internal::unescapeTextLineStrict(raw, std::string("StateMetadata.deserialize key '") + key + "'");
    }
    return trim(raw);
  };

  metadata.run_name = decode_string(raw_values.at("run_name"), "run_name");
  metadata.normalized_config_hash = parseUint64(
      trim(raw_values.at("normalized_config_hash")), "normalized_config_hash");
  metadata.normalized_config_hash_hex = decode_string(
      raw_values.at("normalized_config_hash_hex"), "normalized_config_hash_hex");
  metadata.step_index = parseUint64(trim(raw_values.at("step_index")), "step_index");
  metadata.scale_factor = parseDouble(trim(raw_values.at("scale_factor")), "scale_factor");
  metadata.snapshot_stem = decode_string(raw_values.at("snapshot_stem"), "snapshot_stem");
  metadata.restart_stem = decode_string(raw_values.at("restart_stem"), "restart_stem");

  if (!(metadata.scale_factor > 0.0)) {
    throw std::invalid_argument("StateMetadata.deserialize: scale_factor must be finite and positive");
  }
  return metadata;
}

bool ModuleSidecarBlock::isParticleIndexed() const noexcept {
  return particle_indexed || row_stride_bytes != 0U || !particle_id_by_row.empty();
}

bool ModuleSidecarBlock::requiresSpecies(ParticleSpecies species) const noexcept {
  const auto bit = static_cast<std::uint32_t>(species);
  if (bit >= 32U) {
    return false;
  }
  const std::uint32_t mask = required_species_mask | requirement.species_mask;
  return (mask & (1U << bit)) != 0U;
}

std::size_t ModuleSidecarBlock::rowCount() const noexcept {
  return particle_id_by_row.size();
}

std::span<const std::byte> ModuleSidecarBlock::rowPayload(std::size_t row) const {
  if (!isParticleIndexed()) {
    throw std::invalid_argument("ModuleSidecarBlock.rowPayload: block is not particle-indexed");
  }
  if (row >= particle_id_by_row.size()) {
    throw std::out_of_range("ModuleSidecarBlock.rowPayload: row out of range");
  }
  const std::size_t stride = static_cast<std::size_t>(row_stride_bytes);
  if (stride == 0U || row > std::numeric_limits<std::size_t>::max() / stride) {
    throw std::invalid_argument("ModuleSidecarBlock.rowPayload: particle-indexed row offset overflow");
  }
  const std::size_t begin = row * stride;
  if (begin > payload.size() || stride > payload.size() - begin) {
    throw std::invalid_argument("ModuleSidecarBlock.rowPayload: invalid particle-indexed row layout");
  }
  return std::span<const std::byte>(payload.data() + begin, stride);
}

namespace {

[[nodiscard]] std::uint32_t validModuleRequirementSpeciesMask() noexcept {
  return (1U << static_cast<std::uint32_t>(ParticleSpecies::kDarkMatter)) |
      (1U << static_cast<std::uint32_t>(ParticleSpecies::kGas)) |
      (1U << static_cast<std::uint32_t>(ParticleSpecies::kStar)) |
      (1U << static_cast<std::uint32_t>(ParticleSpecies::kBlackHole)) |
      (1U << static_cast<std::uint32_t>(ParticleSpecies::kTracer));
}

void validateModuleSidecarRequirement(const ModuleSidecarRequirement& requirement) {
  const std::uint32_t valid_species_mask = validModuleRequirementSpeciesMask();
  if ((requirement.species_mask & ~valid_species_mask) != 0U) {
    throw std::invalid_argument("ModuleSidecarRegistry.upsert: module sidecar requirement has invalid species bits");
  }
  switch (requirement.kind) {
    case ModuleSidecarRequirementKind::kSparse:
      if (requirement.species_mask != 0U || requirement.particle_flags_mask != 0U || requirement.threshold_code != 0.0) {
        throw std::invalid_argument("ModuleSidecarRegistry.upsert: sparse sidecar requirement must not carry predicate parameters");
      }
      break;
    case ModuleSidecarRequirementKind::kSpeciesMask:
      if (requirement.species_mask == 0U) {
        throw std::invalid_argument("ModuleSidecarRegistry.upsert: species-mask sidecar requirement needs a nonzero species mask");
      }
      if (requirement.particle_flags_mask != 0U || requirement.threshold_code != 0.0) {
        throw std::invalid_argument("ModuleSidecarRegistry.upsert: species-mask sidecar requirement cannot carry flag or threshold predicates");
      }
      break;
    case ModuleSidecarRequirementKind::kGasDensityAtLeast:
      if (requirement.species_mask != 0U || requirement.particle_flags_mask != 0U ||
          !std::isfinite(requirement.threshold_code) || requirement.threshold_code < 0.0) {
        throw std::invalid_argument("ModuleSidecarRegistry.upsert: gas-density sidecar requirement has invalid predicate parameters");
      }
      break;
    case ModuleSidecarRequirementKind::kBlackHoleAccretionAtLeast:
      if (requirement.species_mask != 0U || requirement.particle_flags_mask != 0U ||
          !std::isfinite(requirement.threshold_code) || requirement.threshold_code < 0.0) {
        throw std::invalid_argument("ModuleSidecarRegistry.upsert: black-hole-accretion sidecar requirement has invalid predicate parameters");
      }
      break;
    case ModuleSidecarRequirementKind::kParticleFlagMask:
      if (requirement.particle_flags_mask == 0U || requirement.species_mask != 0U || requirement.threshold_code != 0.0) {
        throw std::invalid_argument("ModuleSidecarRegistry.upsert: particle-flag sidecar requirement needs a nonzero flag mask only");
      }
      break;
    default:
      throw std::invalid_argument("ModuleSidecarRegistry.upsert: unknown module sidecar requirement kind");
  }
}

void validateModuleSidecarBlock(const ModuleSidecarBlock& block) {
  if (block.module_name.empty()) {
    throw std::invalid_argument("ModuleSidecarRegistry.upsert: module_name cannot be empty");
  }
  if (!block.isParticleIndexed()) {
    if (block.row_stride_bytes != 0U || !block.particle_id_by_row.empty()) {
      throw std::invalid_argument("ModuleSidecarRegistry.upsert: non-indexed block has particle row metadata");
    }
    if (block.required_species_mask != 0U || block.requirement.kind != ModuleSidecarRequirementKind::kSparse) {
      throw std::invalid_argument("ModuleSidecarRegistry.upsert: module sidecar coverage requirements are valid only for particle-indexed sidecars");
    }
    return;
  }

  if (!block.particle_indexed) {
    throw std::invalid_argument("ModuleSidecarRegistry.upsert: particle-indexed sidecar must set particle_indexed=true");
  }
  if (block.row_stride_bytes == 0U) {
    throw std::invalid_argument("ModuleSidecarRegistry.upsert: particle-indexed sidecar row_stride_bytes must be positive");
  }
  const std::uint32_t valid_species_mask = validModuleRequirementSpeciesMask();
  if ((block.required_species_mask & ~valid_species_mask) != 0U) {
    throw std::invalid_argument("ModuleSidecarRegistry.upsert: required_species_mask contains invalid species bits");
  }
  validateModuleSidecarRequirement(block.requirement);
  const std::size_t stride = static_cast<std::size_t>(block.row_stride_bytes);
  if (block.particle_id_by_row.size() > std::numeric_limits<std::size_t>::max() / stride ||
      block.payload.size() != stride * block.particle_id_by_row.size()) {
    throw std::invalid_argument("ModuleSidecarRegistry.upsert: particle-indexed payload size must equal row_stride_bytes * row_count");
  }
  // Pass 18C1 (R18-02): validation scratch is registry structure work and is
  // charged to an active StructuralGrowthLimit before it is allocated.
  std::unordered_set<std::uint64_t, std::hash<std::uint64_t>, std::equal_to<>,
                     detail::ModuleSidecarRegistryAllocator<std::uint64_t>> seen;
  seen.reserve(block.particle_id_by_row.size());
  for (const std::uint64_t particle_id : block.particle_id_by_row) {
    if (particle_id == 0U) {
      throw std::invalid_argument("ModuleSidecarRegistry.upsert: zero particle_id is invalid in particle-indexed sidecar");
    }
    if (!seen.insert(particle_id).second) {
      throw std::invalid_argument("ModuleSidecarRegistry.upsert: duplicate particle_id in particle-indexed sidecar");
    }
  }
}

}  // namespace

namespace {
// Pass 18C1 (R18-02): the one admission window of this thread (limits do not
// nest). Plain pointer: the limit object owns its counters.
thread_local ModuleSidecarRegistry::StructuralGrowthLimit* t_registry_growth_limit = nullptr;
}  // namespace

namespace detail {
void* allocateModuleSidecarRegistryStorage(std::size_t bytes, std::size_t alignment) {
  if (ModuleSidecarRegistry::StructuralGrowthLimit* limit = t_registry_growth_limit; limit != nullptr) {
    // Admission BEFORE the allocation: a refused request obtains no memory.
    const std::uint64_t remaining = limit->m_admitted_bytes - limit->m_charged_bytes;
    if (static_cast<std::uint64_t>(bytes) > remaining) {
      throw MemoryAdmissionError(
          "module sidecar registry structure allocation exceeds its admitted growth limit");
    }
    limit->m_charged_bytes += static_cast<std::uint64_t>(bytes);
  }
  if (alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
    return ::operator new(bytes, std::align_val_t(alignment));
  }
  return ::operator new(bytes);
}

void deallocateModuleSidecarRegistryStorage(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
  // Frees never refund an active limit (its charge is a monotone peak bound).
  if (alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
    ::operator delete(pointer, bytes, std::align_val_t(alignment));
  } else {
    ::operator delete(pointer, bytes);
  }
}
}  // namespace detail

ModuleSidecarRegistry::StructuralGrowthLimit::StructuralGrowthLimit(std::uint64_t admitted_bytes)
    : m_admitted_bytes(admitted_bytes) {
  if (t_registry_growth_limit != nullptr) {
    throw std::logic_error("module sidecar registry growth limits do not nest");
  }
  t_registry_growth_limit = this;
}

ModuleSidecarRegistry::StructuralGrowthLimit::~StructuralGrowthLimit() noexcept {
  if (t_registry_growth_limit == this) t_registry_growth_limit = nullptr;
}

void ModuleSidecarRegistry::upsert(ModuleSidecarBlock block) {
  validateModuleSidecarBlock(block);
  const auto it = m_sidecars.find(std::string_view(block.module_name));
  if (it != m_sidecars.end()) {
    it->second = std::move(block);
    return;
  }
  Key key(block.module_name.data(), block.module_name.size());
  m_sidecars.emplace(std::move(key), std::move(block));
}

namespace {
// libstdc++ keeps a one-bucket table inline (no heap). Other bucket counts
// are one heap pointer per bucket.
[[nodiscard]] std::uint64_t registryBucketHeapBytes(std::size_t bucket_count) noexcept {
  return bucket_count > 1U ? static_cast<std::uint64_t>(bucket_count) * sizeof(void*) : 0U;
}
[[nodiscard]] std::uint64_t heapStringBytes(std::size_t capacity) noexcept {
  // Conservative: strings above the small-string capacity own capacity + 1.
  return capacity > 15U ? static_cast<std::uint64_t>(capacity) + 1U : 0U;
}
}  // namespace

std::uint64_t ModuleSidecarRegistry::structuralOwnedBytes() const noexcept {
  constexpr std::uint64_t node_bytes = sizeof(BlockMap::value_type) + 2U * sizeof(void*);
  std::uint64_t bytes = registryBucketHeapBytes(m_sidecars.bucket_count());
  // The mapped block's own strings/payload belong to the block (payload and
  // rows are reported per block); only the node and its key are structure,
  // so swapping an existing block's contents never changes this value.
  for (const auto& entry : m_sidecars) {
    bytes += node_bytes + heapStringBytes(entry.first.capacity());
  }
  return bytes;
}

namespace {
// Bucket count the private replacement table is sized to: never smaller
// than the live table (so publication never shrinks the structure measure)
// and enough for one more element at the maximum load factor.
template <class Map>
[[nodiscard]] std::size_t replacementBucketRequest(const Map& live, std::size_t added = 1U) noexcept {
  const double load = std::max(static_cast<double>(live.max_load_factor()), 1.0e-3);
  const auto needed = static_cast<std::size_t>(std::ceil(static_cast<double>(live.size() + added) / load));
  return std::max(live.bucket_count(), needed);
}
}  // namespace

std::uint64_t ModuleSidecarRegistry::insertionStructuralBoundBytes(std::string_view module_name) const noexcept {
  if (m_sidecars.find(module_name) != m_sidecars.end()) return 0U;
  // rehash(n): any conforming policy picks at most the next prime / power of
  // two above n (< 2n + small); three times n plus a floor of 16 slots bounds
  // libstdc++ and libc++. The bound is ENFORCED by the structure allocator.
  const std::uint64_t new_buckets = 3U * static_cast<std::uint64_t>(replacementBucketRequest(m_sidecars)) + 16U;
  constexpr std::uint64_t node_bytes = sizeof(BlockMap::value_type) + 4U * sizeof(void*);
  const std::uint64_t key_bytes = heapStringBytes(module_name.size()) + 16U;
  return new_buckets * sizeof(void*) + node_bytes + key_bytes;
}

std::uint64_t ModuleSidecarRegistry::structuralAdmissionBytes(const ModuleSidecarBlock& block) const noexcept {
  std::uint64_t bytes = insertionStructuralBoundBytes(block.module_name);
  if (block.isParticleIndexed()) {
    // unordered_set<uint64_t> duplicate scan: bucket array (3n + 16 slots)
    // and n nodes of at most four words each.
    const std::uint64_t rows = block.particle_id_by_row.size();
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() / 64U;
    if (rows >= limit) return std::numeric_limits<std::uint64_t>::max();
    bytes += (3U * rows + 16U) * sizeof(void*) + rows * 4U * sizeof(void*);
  }
  return bytes;
}

std::uint64_t ModuleSidecarRegistry::PreparedBlock::structuralBytesOnPublish() const noexcept {
  if (!valid() || m_existing || m_node.empty()) return 0U;
  const std::uint64_t replacement = registryBucketHeapBytes(m_replacement.bucket_count());
  const std::uint64_t live = registryBucketHeapBytes(m_owner_bucket_count_at_prepare);
  return (replacement > live ? replacement - live : 0U) + sizeof(BlockMap::value_type) +
      2U * sizeof(void*) + heapStringBytes(m_node.key().capacity());
}

std::uint64_t ModuleSidecarRegistry::PreparedBlock::privateStructuralBytes() const noexcept {
  if (!valid() || m_existing || m_node.empty()) return 0U;
  return registryBucketHeapBytes(m_replacement.bucket_count()) + sizeof(BlockMap::value_type) +
      2U * sizeof(void*) + heapStringBytes(m_node.key().capacity());
}

void ModuleSidecarRegistry::checkPreparedStructuralGrowth(
    std::uint64_t structural_before, std::uint64_t admitted_growth_bytes) const {
  const std::uint64_t now = structuralOwnedBytes();
  if (now > structural_before && now - structural_before > admitted_growth_bytes) {
    throw MemoryAdmissionError(
        "module sidecar registry structure grew beyond its admitted insertion bound");
  }
}

ModuleSidecarRegistry::PreparedBlock ModuleSidecarRegistry::prepare(ModuleSidecarBlock block) {
  validateModuleSidecarBlock(block);
  PreparedBlock prepared;
  prepared.m_owner = this;
  const auto it = m_sidecars.find(std::string_view(block.module_name));
  if (it != m_sidecars.end()) {
    prepared.m_existing = true;
    prepared.m_block = std::move(block);
  } else {
    // Pass 18C1 (R18-02): the live table is NOT touched. A private table is
    // sized for size()+1 (it may allocate; this is the only structure
    // allocation besides the node and key) and is swapped in by publish().
    prepared.m_owner_bucket_count_at_prepare = m_sidecars.bucket_count();
    prepared.m_replacement.max_load_factor(m_sidecars.max_load_factor());
    prepared.m_replacement.rehash(replacementBucketRequest(m_sidecars));
    // The node is built in the (already sized, empty) private table and
    // extracted again, so no scratch table and no extra rehash is needed.
    Key key(block.module_name.data(), block.module_name.size());
    const auto staged = prepared.m_replacement.emplace(std::move(key), std::move(block)).first;
    prepared.m_node = prepared.m_replacement.extract(staged);
  }
  prepared.m_size_at_prepare = m_sidecars.size();
  return prepared;
}

ModuleSidecarRegistry::PreparedBlock ModuleSidecarRegistry::prepare(
    ModuleSidecarBlock block, std::uint64_t admitted_structural_bytes) {
  StructuralGrowthLimit limit(admitted_structural_bytes);
  return prepare(std::move(block));
}

void ModuleSidecarRegistry::publish(PreparedBlock& prepared) noexcept {
  if (prepared.m_owner != this || prepared.m_size_at_prepare != m_sidecars.size()) std::terminate();
  if (prepared.m_existing) {
    const auto it = m_sidecars.find(std::string_view(prepared.m_block.module_name));
    if (it == m_sidecars.end()) std::terminate();
    using std::swap;
    swap(it->second, prepared.m_block);  // member-wise noexcept swaps (strings, vectors, PODs)
  } else {
    if (prepared.m_node.empty() || m_sidecars.find(std::string_view(prepared.m_node.key())) != m_sidecars.end()) {
      std::terminate();
    }
    // The private table was sized for size()+1 elements: relinking every
    // live node (each owns its storage) and inserting the staged node cannot
    // rehash and allocates nothing. Element addresses are preserved. The
    // bucket count is verified so a contract violation terminates rather
    // than publishing a partially relinked registry.
    BlockMap& replacement = prepared.m_replacement;
    const std::size_t buckets = replacement.bucket_count();
    while (!m_sidecars.empty()) {
      (void)replacement.insert(m_sidecars.extract(m_sidecars.begin()));
    }
    (void)replacement.insert(std::move(prepared.m_node));
    if (replacement.bucket_count() != buckets) std::terminate();
    // The old (now empty) live table moves into the prepared block and its
    // bucket array is freed when the prepared block is destroyed.
    m_sidecars.swap(replacement);
  }
  prepared.m_owner = nullptr;
}

ModuleSidecarRegistry::PreparedGroup ModuleSidecarRegistry::prepareGroup(std::vector<ModuleSidecarBlock> blocks) {
  std::size_t added = 0U;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    validateModuleSidecarBlock(blocks[i]);
    for (std::size_t j = 0; j < i; ++j) {
      if (blocks[j].module_name == blocks[i].module_name) {
        throw std::invalid_argument("module sidecar group names '" + blocks[i].module_name + "' twice");
      }
    }
    if (m_sidecars.find(std::string_view(blocks[i].module_name)) == m_sidecars.end()) ++added;
  }
  PreparedGroup prepared;
  prepared.m_owner = this;
  prepared.m_size_at_prepare = m_sidecars.size();
  prepared.m_existing.reserve(blocks.size() - added);
  prepared.m_nodes.reserve(added);
  if (added > 0U) {
    prepared.m_replacement.max_load_factor(m_sidecars.max_load_factor());
    prepared.m_replacement.rehash(replacementBucketRequest(m_sidecars, added));
  }
  for (ModuleSidecarBlock& block : blocks) {
    if (m_sidecars.find(std::string_view(block.module_name)) != m_sidecars.end()) {
      prepared.m_existing.push_back(std::move(block));
    } else {
      Key key(block.module_name.data(), block.module_name.size());
      const auto staged = prepared.m_replacement.emplace(std::move(key), std::move(block)).first;
      prepared.m_nodes.push_back(prepared.m_replacement.extract(staged));
    }
  }
  return prepared;
}

void ModuleSidecarRegistry::publish(PreparedGroup& prepared) noexcept {
  if (prepared.m_owner != this || prepared.m_size_at_prepare != m_sidecars.size()) std::terminate();
  // Verify every binding before the first mutation.
  for (const ModuleSidecarBlock& block : prepared.m_existing) {
    if (m_sidecars.find(std::string_view(block.module_name)) == m_sidecars.end()) std::terminate();
  }
  for (const BlockMap::node_type& node : prepared.m_nodes) {
    if (node.empty() || m_sidecars.find(std::string_view(node.key())) != m_sidecars.end()) std::terminate();
  }
  for (ModuleSidecarBlock& block : prepared.m_existing) {
    using std::swap;
    swap(m_sidecars.find(std::string_view(block.module_name))->second, block);
  }
  if (!prepared.m_nodes.empty()) {
    BlockMap& replacement = prepared.m_replacement;
    const std::size_t buckets = replacement.bucket_count();
    while (!m_sidecars.empty()) {
      (void)replacement.insert(m_sidecars.extract(m_sidecars.begin()));
    }
    for (BlockMap::node_type& node : prepared.m_nodes) (void)replacement.insert(std::move(node));
    if (replacement.bucket_count() != buckets) std::terminate();
    m_sidecars.swap(replacement);
  }
  prepared.m_owner = nullptr;
}

std::optional<ModuleSidecarBlock> ModuleSidecarRegistry::take(std::string_view module_name) noexcept {
  const auto it = m_sidecars.find(module_name);
  if (it == m_sidecars.end()) return std::nullopt;
  auto node = m_sidecars.extract(it);
  return std::optional<ModuleSidecarBlock>(std::move(node.mapped()));
}

void ModuleSidecarRegistry::clear() noexcept {
  m_sidecars.clear();
}

void ModuleSidecarRegistry::erase(std::string_view module_name) {
  // Heterogeneous find + iterator erase: no temporary key allocation.
  const auto it = m_sidecars.find(module_name);
  if (it != m_sidecars.end()) {
    m_sidecars.erase(it);
  }
}

std::uint64_t moduleSidecarBlockOwnedBytes(const ModuleSidecarBlock& block) noexcept {
  return static_cast<std::uint64_t>(sizeof(ModuleSidecarBlock)) +
      static_cast<std::uint64_t>(block.module_name.capacity()) +
      static_cast<std::uint64_t>(block.payload.capacity()) +
      static_cast<std::uint64_t>(block.particle_id_by_row.capacity()) * sizeof(std::uint64_t);
}

const ModuleSidecarBlock* ModuleSidecarRegistry::find(std::string_view module_name) const {
  const auto it = m_sidecars.find(module_name);
  if (it == m_sidecars.end()) {
    return nullptr;
  }
  return &it->second;
}

std::size_t ModuleSidecarRegistry::size() const noexcept { return m_sidecars.size(); }

std::vector<const ModuleSidecarBlock*> ModuleSidecarRegistry::blocksSortedByName() const {
  std::vector<const ModuleSidecarBlock*> ordered;
  ordered.reserve(m_sidecars.size());
  for (const auto& [name, block] : m_sidecars) {
    (void)name;
    ordered.push_back(&block);
  }
  std::sort(
      ordered.begin(),
      ordered.end(),
      [](const ModuleSidecarBlock* lhs, const ModuleSidecarBlock* rhs) {
        return lhs->module_name < rhs->module_name;
      });
  return ordered;
}

}  // namespace cosmosim::core

#pragma once

#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string_view>

namespace cosmosim::io::internal {

enum class FileDurability {
  kAtomicVisibility,
  kDurablePublication,
};

// The new file already has its final name, but it (or its directory entry)
// could not be synced, so it may not survive a power loss. A caller must treat
// the file as existing and visible to readers.
class PublishedButNotDurableError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The steps of one publication, in order. A failure up to kBeforeRename leaves
// the destination as it was; a later one is a PublishedButNotDurableError.
enum class PublicationPoint {
  kBeforeFileSync,
  kBeforeRename,
  kAfterRename,
  kAfterDirectorySync,
};

// Test-only fault injection: called at every point with the destination path;
// an exception it throws is a failure of that step. Ignored unless the build
// has tests enabled. An empty function removes the hook.
using PublicationTestHook = std::function<void(PublicationPoint, const std::filesystem::path&)>;
void setPublicationTestHook(PublicationTestHook hook);

// Test-only observer: called with every directory that was synced. Ignored
// unless the build has tests enabled. An empty function removes it.
using DirectorySyncTestHook = std::function<void(const std::filesystem::path&)>;
void setDirectorySyncTestHook(DirectorySyncTestHook hook);

void ensureParentDirectory(const std::filesystem::path& output_path);
void validateTemporarySuffix(std::string_view suffix);
[[nodiscard]] std::filesystem::path makeUniqueTemporarySibling(
    const std::filesystem::path& output_path,
    std::string_view suffix = ".part");
void syncFileForDurability(const std::filesystem::path& path);
void syncDirectoryForDurability(const std::filesystem::path& directory);
void atomicReplaceFile(
    const std::filesystem::path& temporary_path,
    const std::filesystem::path& output_path,
    FileDurability durability);

class TransactionalFileTarget {
 public:
  TransactionalFileTarget(
      std::filesystem::path output_path,
      std::string_view temporary_suffix,
      FileDurability durability);
  TransactionalFileTarget(const TransactionalFileTarget&) = delete;
  TransactionalFileTarget& operator=(const TransactionalFileTarget&) = delete;
  TransactionalFileTarget(TransactionalFileTarget&&) = delete;
  TransactionalFileTarget& operator=(TransactionalFileTarget&&) = delete;
  ~TransactionalFileTarget();

  [[nodiscard]] const std::filesystem::path& outputPath() const noexcept;
  [[nodiscard]] const std::filesystem::path& temporaryPath() const noexcept;
  [[nodiscard]] FileDurability durability() const noexcept;
  void publish();

 private:
  std::filesystem::path m_output_path;
  std::filesystem::path m_temporary_path;
  FileDurability m_durability = FileDurability::kAtomicVisibility;
  bool m_published = false;
};

void writeTextFileTransactionally(
    const std::filesystem::path& output_path,
    std::string_view contents,
    FileDurability durability = FileDurability::kAtomicVisibility);

}  // namespace cosmosim::io::internal

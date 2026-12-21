#include "cosmosim/io/mhd_restart_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#include "io/internal/collective_hdf5_protocol.hpp"

#if COSMOSIM_ENABLE_HDF5
#include <hdf5.h>
#endif
#if COSMOSIM_ENABLE_HDF5 && COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
#include <mpi.h>
#endif

namespace cosmosim::io {
namespace {

[[noreturn]] void fail(const std::string& detail) {
  throw std::runtime_error("MHD_RESTART_SCHEMA_MISMATCH: " + detail);
}

#if COSMOSIM_ENABLE_HDF5

class Handle {
 public:
  using Closer = herr_t (*)(hid_t);
  Handle(hid_t id, Closer closer) : m_id(id), m_closer(closer) {}
  ~Handle() {
    // Pass 18C3 (R18-07): after a collective divergence the identifier is
    // dropped instead of issuing a (collective) close.
    if (m_id >= 0 && !internal::collectiveHdf5HandlesAbandoned()) {
      m_closer(m_id);
    }
  }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle(Handle&& other) noexcept : m_id(other.m_id), m_closer(other.m_closer) { other.m_id = -1; }
  Handle& operator=(Handle&&) = delete;
  [[nodiscard]] hid_t get() const noexcept { return m_id; }
  [[nodiscard]] bool valid() const noexcept { return m_id >= 0; }
  // Explicit checked close (Pass 17B): returns the HDF5 status and leaves the
  // handle empty so the destructor does not close it a second time.
  [[nodiscard]] herr_t close() noexcept {
    if (m_id < 0) return 0;
    const hid_t id = m_id;
    m_id = -1;
    if (internal::collectiveHdf5HandlesAbandoned()) return 0;
    return m_closer(id);
  }

 private:
  hid_t m_id;
  Closer m_closer;
};

template <typename T>
[[nodiscard]] hid_t nativeType();
template <>
hid_t nativeType<std::uint64_t>() { return H5T_NATIVE_UINT64; }
template <>
hid_t nativeType<std::uint32_t>() { return H5T_NATIVE_UINT32; }
template <>
hid_t nativeType<std::uint8_t>() { return H5T_NATIVE_UINT8; }
template <>
hid_t nativeType<double>() { return H5T_NATIVE_DOUBLE; }

template <typename T>
void writeDataset(hid_t group, const char* name, const T* data, std::uint64_t rows,
                  std::uint64_t columns) {
  const std::array<hsize_t, 2> dims{static_cast<hsize_t>(rows), static_cast<hsize_t>(columns)};
  const int rank = columns == 1U ? 1 : 2;
  Handle space(H5Screate_simple(rank, dims.data(), nullptr), H5Sclose);
  Handle dataset(H5Dcreate2(group, name, nativeType<T>(), space.get(), H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT),
                 H5Dclose);
  if (!space.valid() || !dataset.valid()) {
    fail(std::string("cannot create dataset ") + name);
  }
  if (rows * columns == 0U) {
    return;
  }
  // Bounded staging: hyperslabs of at most k_mhd_restart_chunk_bytes rows.
  const std::uint64_t row_bytes = columns * sizeof(T);
  const std::uint64_t rows_per_chunk =
      std::max<std::uint64_t>(1U, k_mhd_restart_chunk_bytes / std::max<std::uint64_t>(1U, row_bytes));
  for (std::uint64_t begin = 0; begin < rows; begin += rows_per_chunk) {
    const std::uint64_t count = std::min(rows_per_chunk, rows - begin);
    const std::array<hsize_t, 2> start{static_cast<hsize_t>(begin), 0};
    const std::array<hsize_t, 2> extent{static_cast<hsize_t>(count), static_cast<hsize_t>(columns)};
    Handle file_space(H5Dget_space(dataset.get()), H5Sclose);
    if (H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, start.data(), nullptr,
                            extent.data(), nullptr) < 0) {
      fail(std::string("cannot select hyperslab for ") + name);
    }
    Handle memory_space(H5Screate_simple(rank, extent.data(), nullptr), H5Sclose);
    if (H5Dwrite(dataset.get(), nativeType<T>(), memory_space.get(), file_space.get(),
                 H5P_DEFAULT, data + begin * columns) < 0) {
      fail(std::string("cannot write dataset ") + name);
    }
  }
}

template <typename T>
[[nodiscard]] std::vector<T> readDataset(hid_t group, const char* name, std::uint64_t rows,
                                         std::uint64_t columns) {
  if (H5Lexists(group, name, H5P_DEFAULT) <= 0) {
    fail(std::string("missing dataset /state/mhd/") + name);
  }
  Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  Handle space(H5Dget_space(dataset.get()), H5Sclose);
  const int rank = H5Sget_simple_extent_ndims(space.get());
  std::array<hsize_t, 2> dims{0, 1};
  if (rank < 1 || rank > 2) {
    fail(std::string("dataset ") + name + " has an unsupported rank");
  }
  H5Sget_simple_extent_dims(space.get(), dims.data(), nullptr);
  const std::uint64_t found_columns = rank == 1 ? 1U : dims[1];
  if (dims[0] != rows || found_columns != columns) {
    fail(std::string("dataset ") + name + " has a shape inconsistent with the patch table");
  }
  Handle type(H5Dget_type(dataset.get()), H5Tclose);
  if (H5Tget_size(type.get()) != sizeof(T) ||
      H5Tget_class(type.get()) != H5Tget_class(nativeType<T>())) {
    fail(std::string("dataset ") + name + " has the wrong element type");
  }
  std::vector<T> values(static_cast<std::size_t>(rows * columns));
  if (!values.empty() && H5Dread(dataset.get(), nativeType<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT,
                                 values.data()) < 0) {
    fail(std::string("cannot read dataset ") + name + " (truncated or corrupt)");
  }
  return values;
}

// Stream one face-flux lane directly into the candidate (final) storage in
// hyperslabs of at most k_mhd_restart_chunk_bytes (MP08): shape and element
// type are validated BEFORE the destination is sized; there is no
// intermediate full-size copy.
void readFluxLaneInto(hid_t group, const char* name, std::uint64_t expected_count,
                      core::AlignedVector<double>& lane) {
  if (H5Lexists(group, name, H5P_DEFAULT) <= 0) {
    fail(std::string("missing dataset /state/mhd/") + name);
  }
  Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  Handle space(H5Dget_space(dataset.get()), H5Sclose);
  if (H5Sget_simple_extent_ndims(space.get()) != 1) {
    fail(std::string("dataset ") + name + " must be one-dimensional");
  }
  hsize_t dims = 0;
  H5Sget_simple_extent_dims(space.get(), &dims, nullptr);
  if (dims != expected_count) {
    fail(std::string("dataset ") + name + " length disagrees with the patch offset table");
  }
  Handle type(H5Dget_type(dataset.get()), H5Tclose);
  if (H5Tget_size(type.get()) != sizeof(double) || H5Tget_class(type.get()) != H5T_FLOAT) {
    fail(std::string("dataset ") + name + " has the wrong element type");
  }
  if (expected_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    fail(std::string("dataset ") + name + " exceeds the addressable size");
  }
  lane.resize(static_cast<std::size_t>(expected_count));
  const std::uint64_t chunk = std::max<std::uint64_t>(1U, k_mhd_restart_chunk_bytes / sizeof(double));
  for (std::uint64_t begin = 0; begin < expected_count; begin += chunk) {
    const hsize_t start = begin;
    const hsize_t count = std::min<std::uint64_t>(chunk, expected_count - begin);
    Handle file_space(H5Dget_space(dataset.get()), H5Sclose);
    if (H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, &start, nullptr, &count, nullptr) < 0) {
      fail(std::string("cannot select a hyperslab of ") + name);
    }
    Handle memory_space(H5Screate_simple(1, &count, nullptr), H5Sclose);
    if (H5Dread(dataset.get(), H5T_NATIVE_DOUBLE, memory_space.get(), file_space.get(), H5P_DEFAULT,
                lane.data() + begin) < 0) {
      fail(std::string("cannot read dataset ") + name + " (truncated or corrupt)");
    }
  }
}

void writeStringAttribute(hid_t object, const char* name, const std::string& value) {
  Handle type(H5Tcopy(H5T_C_S1), H5Tclose);
  H5Tset_size(type.get(), std::max<std::size_t>(1U, value.size()));
  H5Tset_strpad(type.get(), H5T_STR_NULLPAD);
  Handle space(H5Screate(H5S_SCALAR), H5Sclose);
  Handle attribute(H5Acreate2(object, name, type.get(), space.get(), H5P_DEFAULT, H5P_DEFAULT),
                   H5Aclose);
  const std::string padded = value.empty() ? std::string(1, '\0') : value;
  if (!attribute.valid() || H5Awrite(attribute.get(), type.get(), padded.data()) < 0) {
    fail(std::string("cannot write attribute ") + name);
  }
}

[[nodiscard]] std::string readStringAttribute(hid_t object, const char* name) {
  if (H5Aexists(object, name) <= 0) {
    fail(std::string("missing attribute ") + name);
  }
  Handle attribute(H5Aopen(object, name, H5P_DEFAULT), H5Aclose);
  Handle type(H5Aget_type(attribute.get()), H5Tclose);
  if (H5Tget_class(type.get()) != H5T_STRING || H5Tis_variable_str(type.get()) > 0) {
    fail(std::string("attribute ") + name + " must be a fixed-length string");
  }
  const std::size_t size = H5Tget_size(type.get());
  std::vector<char> buffer(size + 1U, '\0');
  if (H5Aread(attribute.get(), type.get(), buffer.data()) < 0) {
    fail(std::string("cannot read attribute ") + name);
  }
  return std::string(buffer.data(), strnlen(buffer.data(), size));
}

template <typename T>
void writeScalarAttribute(hid_t object, const char* name, T value) {
  Handle space(H5Screate(H5S_SCALAR), H5Sclose);
  Handle attribute(H5Acreate2(object, name, nativeType<T>(), space.get(), H5P_DEFAULT, H5P_DEFAULT),
                   H5Aclose);
  if (!attribute.valid() || H5Awrite(attribute.get(), nativeType<T>(), &value) < 0) {
    fail(std::string("cannot write attribute ") + name);
  }
}

template <typename T>
[[nodiscard]] T readScalarAttribute(hid_t object, const char* name) {
  if (H5Aexists(object, name) <= 0) {
    fail(std::string("missing attribute ") + name);
  }
  Handle attribute(H5Aopen(object, name, H5P_DEFAULT), H5Aclose);
  T value{};
  if (H5Aread(attribute.get(), nativeType<T>(), &value) < 0) {
    fail(std::string("cannot read attribute ") + name);
  }
  return value;
}

[[nodiscard]] std::uint64_t checkedMul(std::uint64_t a, std::uint64_t b) {
  if (a != 0U && b > std::numeric_limits<std::uint64_t>::max() / a) {
    fail("face count overflow");
  }
  return a * b;
}

[[nodiscard]] std::uint64_t checkedAdd(std::uint64_t a, std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) {
    fail("face offset overflow");
  }
  return a + b;
}

#endif  // COSMOSIM_ENABLE_HDF5

}  // namespace

void writeMhdRestartGroup(std::int64_t hdf5_file, const core::MagneticFaceSoa& faces,
                          const MhdRestartGroupMetadata& metadata, std::string_view group_path) {
#if !COSMOSIM_ENABLE_HDF5
  (void)hdf5_file;
  (void)faces;
  (void)metadata;
  (void)group_path;
  fail("MHD restart group requires COSMOSIM_ENABLE_HDF5=ON");
#else
  if (!faces.isConsistent()) {
    fail("refusing to write an inconsistent magnetic face state");
  }
  const bool empty_rank = faces.patches.empty();
  if (empty_rank && (!metadata.allow_empty_rank || !faces.face_flux_x_comoving.empty() ||
                     !faces.face_flux_y_comoving.empty() || !faces.face_flux_z_comoving.empty())) {
    fail("refusing to write an empty magnetic face state outside a run-wide magnetized "
         "checkpoint (or with orphan flux values)");
  }
  const auto finite = [](const auto& lane) {
    return std::all_of(lane.begin(), lane.end(), [](double v) { return std::isfinite(v); });
  };
  if (!finite(faces.face_flux_x_comoving) || !finite(faces.face_flux_y_comoving) ||
      !finite(faces.face_flux_z_comoving) || !std::isfinite(metadata.divergence_max_norm) ||
      !(metadata.scale_factor > 0.0)) {
    fail("refusing to write non-finite magnetic authority or metadata");
  }
  const hid_t file = static_cast<hid_t>(hdf5_file);
  const std::string path(group_path);
  const std::size_t slash = path.find_last_of('/');
  if (path.empty() || path.front() != '/' || slash == std::string::npos || slash + 1U >= path.size()) {
    fail("invalid magnetic face-flux group path " + path);
  }
  const std::string parent = slash == 0U ? std::string("/") : path.substr(0, slash);
  if (parent != "/" && H5Lexists(file, parent.c_str(), H5P_DEFAULT) <= 0) {
    Handle created(H5Gcreate2(file, parent.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                   H5Gclose);
    if (!created.valid()) {
      fail("cannot create " + parent);
    }
  }
  Handle group(H5Gcreate2(file, path.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
  if (!group.valid()) {
    fail("cannot create " + path + " (already present?)");
  }
  const std::uint64_t count = faces.patches.size();
  std::vector<std::uint64_t> ids(count);
  std::vector<std::uint64_t> generations(count);
  std::vector<std::uint8_t> levels(count);
  std::vector<std::uint32_t> dims(3U * count);
  std::vector<double> origins(3U * count);
  std::vector<double> widths(3U * count);
  std::array<std::vector<std::uint64_t>, 3> offsets{};
  for (auto& lane : offsets) {
    lane.assign(count + 1U, 0U);
  }
  for (std::size_t index = 0; index < count; ++index) {
    const core::MagneticFacePatchRecord& record = faces.patches[index];
    if (record.level < 0 || record.level > 255) {
      fail("refinement level outside the uint8 schema range");
    }
    ids[index] = record.patch_id;
    generations[index] = record.geometry_generation;
    levels[index] = static_cast<std::uint8_t>(record.level);
    dims[3U * index + 0U] = record.nx;
    dims[3U * index + 1U] = record.ny;
    dims[3U * index + 2U] = record.nz;
    origins[3U * index + 0U] = record.origin_x_comoving;
    origins[3U * index + 1U] = record.origin_y_comoving;
    origins[3U * index + 2U] = record.origin_z_comoving;
    widths[3U * index + 0U] = record.cell_width_x_comoving;
    widths[3U * index + 1U] = record.cell_width_y_comoving;
    widths[3U * index + 2U] = record.cell_width_z_comoving;
    offsets[0][index] = record.flux_x_offset;
    offsets[1][index] = record.flux_y_offset;
    offsets[2][index] = record.flux_z_offset;
  }
  offsets[0][count] = faces.face_flux_x_comoving.size();
  offsets[1][count] = faces.face_flux_y_comoving.size();
  offsets[2][count] = faces.face_flux_z_comoving.size();
  writeScalarAttribute<std::uint32_t>(group.get(), "schema_version",
                                      k_mhd_restart_group_schema_version);
  writeStringAttribute(group.get(), "reference_contract", metadata.reference_contract);
  writeStringAttribute(group.get(), "coefficient_table_sha256", metadata.coefficient_table_sha256);
  writeStringAttribute(group.get(), "magnetic_units", std::string(k_mhd_restart_magnetic_units));
  writeStringAttribute(group.get(), "face_flux_contract", faces.contract);
  writeScalarAttribute<double>(group.get(), "divergence_max_norm", metadata.divergence_max_norm);
  writeScalarAttribute<double>(group.get(), "scale_factor", metadata.scale_factor);
  if (empty_rank) {
    writeScalarAttribute<std::uint32_t>(group.get(), "empty_rank", 1U);
  }
  writeDataset(group.get(), "patch_id", ids.data(), count, 1U);
  writeDataset(group.get(), "geometry_generation", generations.data(), count, 1U);
  writeDataset(group.get(), "refinement_level", levels.data(), count, 1U);
  writeDataset(group.get(), "face_dims_xyz", dims.data(), count, 3U);
  writeDataset(group.get(), "patch_origin_comoving", origins.data(), count, 3U);
  writeDataset(group.get(), "cell_width_comoving", widths.data(), count, 3U);
  writeDataset(group.get(), "face_offset_x", offsets[0].data(), count + 1U, 1U);
  writeDataset(group.get(), "face_offset_y", offsets[1].data(), count + 1U, 1U);
  writeDataset(group.get(), "face_offset_z", offsets[2].data(), count + 1U, 1U);
  writeDataset(group.get(), "face_flux_x_comoving", faces.face_flux_x_comoving.data(),
               faces.face_flux_x_comoving.size(), 1U);
  writeDataset(group.get(), "face_flux_y_comoving", faces.face_flux_y_comoving.data(),
               faces.face_flux_y_comoving.size(), 1U);
  writeDataset(group.get(), "face_flux_z_comoving", faces.face_flux_z_comoving.data(),
               faces.face_flux_z_comoving.size(), 1U);
#endif
}

#if COSMOSIM_ENABLE_HDF5 && COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
namespace {

// Pass 11 (M10-03): explicit rank agreement at EVERY collective HDF5
// boundary. A local exception (validation, allocation, selection, a failed
// H5 call, a readback mismatch) is turned into an agreed verdict before any
// rank enters the next collective metadata or data operation; every rank
// then throws. The communicator is MPI_COMM_WORLD, the communicator the
// snapshot file access property list is opened with (snapshot_hdf5.cpp).
// Pass 18C3 (R18-07): one MIN-reduction of four lanes (any failed, all
// failed, phase descriptor, its complement) also checks that every rank is at
// the same phase. A failing agreement collective is a typed terminal
// MpiCommunicatorFault.
void agreeCollective(std::exception_ptr local, const char* phase) {
  const internal::CollectiveVerdict verdict = internal::collectiveHdf5Vote(
      local != nullptr,
      internal::collectiveDescriptorMix(internal::collectiveDescriptorSeed(), std::string_view(phase)));
  if (local != nullptr) std::rethrow_exception(local);
  if (verdict.descriptor_mismatch) {
    fail(std::string("collective /MHD/FaceFlux phase sequence differs across ranks at ") + phase);
  }
  if (verdict.any_failed) {
    fail(std::string("collective /MHD/FaceFlux output rejected on a peer rank during ") + phase);
  }
}

// Local preparation step (no matched HDF5 call inside).
template <typename F>
void agreedStep(const char* phase, F&& step) {
  std::exception_ptr local;
  try {
    step();
  } catch (...) {
    local = std::current_exception();
  }
  agreeCollective(local, phase);
}

// Pass 18C3 (R18-07): a step consisting of exactly ONE matched collective
// HDF5 call. All ranks failed -> symmetric rejection (identical handle sets,
// agreed RAII cleanup). Some ranks failed -> the collective HDF5 state
// diverged: handles are abandoned on every rank and the typed terminal
// CollectiveHdf5DivergenceFault is thrown (no further collective operation).
template <typename F>
void agreedCall(const char* phase, F&& step) {
  bool failed = false;
  std::exception_ptr local;
  try {
    step();
  } catch (...) {
    failed = true;
    local = std::current_exception();
  }
  if (!failed && internal::collectiveHdf5StatusFaultArmed("mhd_io_matched_call")) failed = true;
  const internal::CollectiveVerdict verdict = internal::collectiveHdf5Vote(
      failed, internal::collectiveDescriptorMix(internal::collectiveDescriptorSeed(), std::string_view(phase)));
  if (verdict.descriptor_mismatch || (verdict.any_failed && !verdict.all_failed)) {
    internal::abandonDivergedCollectiveHdf5("collective /MHD/FaceFlux matched call", phase);
  }
  if (local != nullptr) std::rethrow_exception(local);
  if (verdict.any_failed) {
    fail(std::string("collective /MHD/FaceFlux matched call failed on every rank during ") + phase);
  }
}

// Pass 17B (M16-08): test-only fault injection at LOCAL preparation points of
// the collective writer (COSMOSIM_MPI_TEST_FAULT=<phase>:<world rank>). Only
// ever called inside a step that issues no collective HDF5 operation after
// it, so an injected failure exercises the agreement, never a mismatched
// collective call.
void injectIoTestFault(const char* phase) {
#if COSMOSIM_ENABLE_TESTS
  const char* raw = std::getenv("COSMOSIM_MPI_TEST_FAULT");
  if (raw == nullptr || *raw == '\0') return;
  const std::string specification(raw);
  const std::size_t separator = specification.rfind(':');
  if (separator == std::string::npos || specification.compare(0U, separator, phase) != 0 ||
      separator != std::string(phase).size()) {
    return;
  }
  int configured_rank = -1;
  try {
    configured_rank = std::stoi(specification.substr(separator + 1U));
  } catch (...) {
    return;
  }
  int rank = -1;
  if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) != MPI_SUCCESS) return;
  if (rank == configured_rank) {
    fail(std::string("test-only injected collective HDF5 preparation failure at ") + phase);
  }
#else
  (void)phase;
#endif
}

// Pass 17B (M16-08): each collectively matched HDF5 call runs alone in its
// own agreed step. Local preparation (datatypes, dataspaces, padded strings)
// is agreed BEFORE the matched call and the call's status is agreed AFTER it,
// so a local failure never leaves a peer inside a collective call the failed
// rank skipped. The explicit close is agreed as well, so every rank closes
// metadata handles at the same point; on rejection all ranks throw and the
// remaining handles close in identical destructor order.
void collectiveStringAttribute(hid_t object, const char* name, const std::string& value) {
  std::optional<Handle> type;
  std::optional<Handle> space;
  std::optional<Handle> attribute;
  std::string padded;
  agreedStep(name, [&]() {
    padded = value.empty() ? std::string(1, '\0') : value;
    type.emplace(H5Tcopy(H5T_C_S1), H5Tclose);
    if (!type->valid() || H5Tset_size(type->get(), padded.size()) < 0 ||
        H5Tset_strpad(type->get(), H5T_STR_NULLPAD) < 0) {
      fail(std::string("cannot prepare string datatype for attribute ") + name);
    }
    space.emplace(H5Screate(H5S_SCALAR), H5Sclose);
    if (!space->valid()) fail(std::string("cannot prepare dataspace for attribute ") + name);
    injectIoTestFault("mhd_io_attribute_preparation");
  });
  agreedCall(name, [&]() {
    attribute.emplace(H5Acreate2(object, name, type->get(), space->get(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
    if (!attribute->valid()) fail(std::string("cannot create attribute ") + name);
  });
  agreedCall(name, [&]() {
    if (H5Awrite(attribute->get(), type->get(), padded.data()) < 0) {
      fail(std::string("cannot write attribute ") + name);
    }
  });
  agreedCall(name, [&]() {
    if (attribute->close() < 0) fail(std::string("cannot close attribute ") + name);
  });
}

template <typename T>
void collectiveScalarAttribute(hid_t object, const char* name, T value) {
  std::optional<Handle> space;
  std::optional<Handle> attribute;
  agreedStep(name, [&]() {
    space.emplace(H5Screate(H5S_SCALAR), H5Sclose);
    if (!space->valid()) fail(std::string("cannot prepare dataspace for attribute ") + name);
  });
  agreedCall(name, [&]() {
    attribute.emplace(H5Acreate2(object, name, nativeType<T>(), space->get(), H5P_DEFAULT, H5P_DEFAULT),
                      H5Aclose);
    if (!attribute->valid()) fail(std::string("cannot create attribute ") + name);
  });
  agreedCall(name, [&]() {
    if (H5Awrite(attribute->get(), nativeType<T>(), &value) < 0) {
      fail(std::string("cannot write attribute ") + name);
    }
  });
  agreedCall(name, [&]() {
    if (attribute->close() < 0) fail(std::string("cannot close attribute ") + name);
  });
}

// Pass 11 (M10-04): owned staging of the collective writer. Two reusable
// buffers, each <= k_mhd_collective_stage_bytes, are the ONLY owned staging:
//   stage    - one piece of a converted metadata dataset (row-wise fill),
//   readback - one piece of the own-hyperslab verification read.
// Total owned extra staging <= 2 * k_mhd_collective_stage_bytes = 8 MiB
// (PERF MP08), independent of the local patch population. Opaque HDF5 /
// MPI-IO library buffers are outside this bound (external-runtime reserve).
constexpr std::uint64_t k_mhd_collective_stage_bytes = k_mhd_restart_chunk_bytes / 2U;
// Pass 17B (M16-08): irreducible protocol unit = one row of the widest
// collective dataset (3 x f64 per patch). Staging pieces are negotiated
// between this floor and k_mhd_collective_stage_bytes.
constexpr std::uint64_t k_mhd_collective_min_piece_bytes = 3U * sizeof(double);

struct CollectiveStaging {
  std::vector<std::uint8_t> stage;
  std::vector<std::uint8_t> readback;
  // Rank-agreed bytes per buffer (identical on every rank so the per-dataset
  // piece count stays rank-uniform).
  std::uint64_t piece_bytes = 0U;
};

// Rank-uniform collective hyperslab writes (and own-hyperslab readback) of a
// [rows x columns] dataset: `pieces` = ceil(max_local_rows / rows_per_piece)
// calls on EVERY rank; a rank without rows in a piece selects none. Rows are
// supplied either directly (`data`, canonical lanes, no copy) or through
// `fill(begin, count, out)` into the reusable stage buffer. After EVERY
// collective transfer the local status (H5 return code, readback equality) is
// agreed before the next collective operation.
template <typename T, typename Fill>
void collectiveRows(hid_t dataset, std::uint64_t global_row_begin, std::uint64_t local_rows,
                    std::uint64_t columns, const T* data, const Fill& fill,
                    std::uint64_t max_local_rows, bool readback, CollectiveStaging& staging,
                    const char* name) {
  const std::uint64_t row_bytes = columns * sizeof(T);
  if (staging.piece_bytes < row_bytes) fail(std::string("collective staging piece cannot hold one row of ") + name);
  const std::uint64_t per_piece = staging.piece_bytes / row_bytes;
  const std::uint64_t pieces = (max_local_rows + per_piece - 1U) / per_piece;
  std::optional<Handle> transfer;
  agreedStep("transfer property preparation", [&]() {
    transfer.emplace(H5Pcreate(H5P_DATASET_XFER), H5Pclose);
    if (!transfer->valid() || H5Pset_dxpl_mpio(transfer->get(), H5FD_MPIO_COLLECTIVE) < 0) {
      fail("cannot configure collective MPI-IO transfer");
    }
  });
  const int rank = columns == 1U ? 1 : 2;
  for (std::uint64_t piece = 0; piece < pieces; ++piece) {
    const std::uint64_t begin = piece * per_piece;
    const std::uint64_t count = begin < local_rows ? std::min(per_piece, local_rows - begin) : 0U;
    std::optional<Handle> file_space;
    std::optional<Handle> memory_space;
    const T* source = nullptr;
    static const T k_empty_buffer{};
    // Local preparation of this piece: selections + staged conversion.
    agreedStep("hyperslab selection and staging", [&]() {
      file_space.emplace(H5Dget_space(dataset), H5Sclose);
      const std::array<hsize_t, 2> start{static_cast<hsize_t>(global_row_begin + begin), 0};
      const std::array<hsize_t, 2> extent{static_cast<hsize_t>(std::max<std::uint64_t>(count, 1U)),
                                          static_cast<hsize_t>(columns)};
      memory_space.emplace(H5Screate_simple(rank, extent.data(), nullptr), H5Sclose);
      if (!file_space->valid() || !memory_space->valid()) fail(std::string("cannot open dataspace of ") + name);
      injectIoTestFault("mhd_io_piece_preparation");
      if (count == 0U) {
        if (H5Sselect_none(file_space->get()) < 0 || H5Sselect_none(memory_space->get()) < 0) {
          fail("cannot select an empty collective hyperslab");
        }
        source = &k_empty_buffer;
      } else {
        if (H5Sselect_hyperslab(file_space->get(), H5S_SELECT_SET, start.data(), nullptr,
                                extent.data(), nullptr) < 0) {
          fail(std::string("cannot select a collective hyperslab of ") + name);
        }
        if (data != nullptr) {
          source = data + begin * columns;
        } else {
          T* out = reinterpret_cast<T*>(staging.stage.data());
          fill(begin, count, out);
          source = out;
        }
      }
    });
    if (!readback) {
      agreedCall(name, [&]() {
        if (H5Dwrite(dataset, nativeType<T>(), memory_space->get(), file_space->get(), transfer->get(),
                     source) < 0) {
          fail(std::string("collective write failed for ") + name);
        }
      });
      continue;
    }
    // Readback into the reusable bounded buffer; the local equality verdict
    // is agreed BEFORE any rank proceeds to the next collective operation.
    void* target = staging.readback.data();
    agreedCall(name, [&]() {
      if (H5Dread(dataset, nativeType<T>(), memory_space->get(), file_space->get(), transfer->get(),
                  target) < 0) {
        fail(std::string("collective readback failed for ") + name);
      }
    });
    // The local equality verdict (no HDF5 call) is agreed separately: a
    // mismatch on one rank is a symmetric rejection, not a divergence.
    agreedStep("readback verification", [&]() {
      injectIoTestFault("mhd_io_readback_verification");
      if (count != 0U && std::memcmp(target, source, static_cast<std::size_t>(count * row_bytes)) != 0) {
        fail(std::string("collective readback of ") + name + " disagrees with the written authority");
      }
    });
  }
}

// Pass 17B (M16-08): local dataspace preparation is agreed before the
// collective H5Dcreate2, whose status is agreed after it.
[[nodiscard]] Handle createGlobalDatasetAgreed(hid_t group, const char* name, hid_t type, std::uint64_t rows,
                                               std::uint64_t columns) {
  std::optional<Handle> space;
  std::optional<Handle> dataset;
  agreedStep(name, [&]() {
    const std::array<hsize_t, 2> dims{static_cast<hsize_t>(rows), static_cast<hsize_t>(columns)};
    space.emplace(H5Screate_simple(columns == 1U ? 1 : 2, dims.data(), nullptr), H5Sclose);
    if (!space->valid()) fail(std::string("cannot prepare dataspace of collective dataset ") + name);
    injectIoTestFault("mhd_io_dataset_preparation");
  });
  agreedCall(name, [&]() {
    dataset.emplace(H5Dcreate2(group, name, type, space->get(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                    H5Dclose);
    if (!dataset->valid()) fail(std::string("cannot create collective dataset ") + name);
  });
  return std::move(*dataset);
}

}  // namespace
#endif

std::uint64_t mhdFaceFluxCollectiveStagingBytes() noexcept {
#if COSMOSIM_ENABLE_HDF5 && COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
  return 2U * k_mhd_collective_stage_bytes;
#else
  return 2U * (k_mhd_restart_chunk_bytes / 2U);
#endif
}

void writeMhdFaceFluxGroupCollective(std::int64_t hdf5_file, const core::MagneticFaceSoa& faces,
                                     const MhdRestartGroupMetadata& metadata,
                                     const MhdFaceFluxCollectiveLayout& layout,
                                     std::string_view group_path,
                                     core::MemoryGovernor* staging_governor,
                                     MhdFaceFluxCollectiveWriteReport* report) {
#if !(COSMOSIM_ENABLE_HDF5 && COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL)
  (void)report;
  (void)hdf5_file;
  (void)faces;
  (void)metadata;
  (void)layout;
  (void)group_path;
  (void)staging_governor;
  fail("collective /MHD/FaceFlux output requires MPI-enabled Parallel HDF5");
#else
  // Pass 11 (M10-03/M10-04) protocol. Every rank executes the same sequence;
  // each numbered step ends with an agreed verdict:
  //   1. local validation + governed ADAPTIVE staging admission (Pass 17B:
  //      <= 2 x 4 MiB, rank-agreed MIN piece size, irreducible one-row floor),
  //   2. parent group, 3. group, 4. each rank-agreed attribute,
  //   5. each global dataset creation,
  //   6. for write then readback, for each dataset, for each piece:
  //      selection/conversion, collective transfer (+ local readback
  //      comparison) - each agreed.
  // A rejection on any rank therefore leaves every rank in the same place
  // and every rank throws; the caller (output_restart_runtime) does not
  // publish the .complete marker after a throw.
  // Pass 18C3 (R18-07): handle-abandonment scope declared before every
  // handle of this writer (nested in the snapshot writer's own scope).
  internal::CollectiveHdf5Scope abandonment_scope;
  const hid_t file = static_cast<hid_t>(hdf5_file);
  const std::string path(group_path);
  const std::array<const core::AlignedVector<double>*, 3> lanes{
      &faces.face_flux_x_comoving, &faces.face_flux_y_comoving, &faces.face_flux_z_comoving};
  const std::uint64_t local = faces.patches.size();
  core::MemoryReservation staging_lease;  // declared before the buffers it covers
  CollectiveStaging staging;
  std::string parent;
  std::uint64_t local_piece_bytes = 0U;
  agreedStep("local validation and staging admission", [&]() {
    if (!layout.valid || !faces.isConsistent() ||
        layout.patch_offset + faces.patches.size() > layout.global_patches) {
      fail("collective face-flux layout is invalid or inconsistent with the local state");
    }
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if (layout.face_offset[axis] + lanes[axis]->size() > layout.global_faces[axis] ||
          !std::all_of(lanes[axis]->begin(), lanes[axis]->end(), [](double v) { return std::isfinite(v); })) {
        fail("collective face-flux lane exceeds its global extent or is not finite");
      }
    }
    for (const core::MagneticFacePatchRecord& record : faces.patches) {
      if (record.level < 0 || record.level > 255) fail("refinement level outside the uint8 schema range");
    }
    if (layout.terminal_owner) {
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        if (layout.face_offset[axis] + lanes[axis]->size() != layout.global_faces[axis] ||
            layout.patch_offset + local != layout.global_patches) {
          fail("terminal-offset owner does not end the global face-flux layout");
        }
      }
    }
    if (metadata.coefficient_table_sha256.size() > 128U) {
      fail("coefficient-provider identity exceeds the schema length");
    }
    const std::size_t slash = path.find_last_of('/');
    if (path.empty() || path.front() != '/' || slash == std::string::npos || slash + 1U >= path.size()) {
      fail("invalid magnetic face-flux group path " + path);
    }
    parent = slash == 0U ? std::string("/") : path.substr(0, slash);
    // Pass 17B (M16-08, PERF MP08): adaptive staging. Reserve the largest
    // power-of-two shrink of the 2 x 4 MiB target the governor admits (node
    // contention included); stop at the irreducible one-row unit. The local
    // candidate is agreed below with a MIN so the piece size is identical on
    // every rank. The probe lease (2 x local candidate) is trimmed in place
    // to exactly 2 x agreed piece before the buffers are allocated (Pass 18C3).
    std::uint64_t candidate = k_mhd_collective_stage_bytes;
    if (staging_governor != nullptr) {
      for (;;) {
        try {
          core::MemoryReservation lease = staging_governor->reserve(
              core::MemoryClass::kCommunication, 2U * candidate, "io.mhd_face_flux_collective_staging");
          lease.commit();
          staging_lease = std::move(lease);
          break;
        } catch (const core::MemoryAdmissionError&) {
          if (candidate / 2U < k_mhd_collective_min_piece_bytes) {
            candidate = 0U;  // irreducible unit does not fit: agreed rejection below
            break;
          }
          candidate /= 2U;
        }
      }
    }
    local_piece_bytes = candidate;
    injectIoTestFault("mhd_io_local_preparation");
  });
  // Rank-agreed piece size (MIN over ranks). A rank that could not admit
  // the irreducible unit contributes 0 and every rank rejects coherently
  // before any file metadata is touched.
  std::uint64_t agreed_piece_bytes = 0U;
  if (MPI_Allreduce(&local_piece_bytes, &agreed_piece_bytes, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD) !=
      MPI_SUCCESS) {
    fail("collective /MHD/FaceFlux staging negotiation failed");
  }
  agreedStep("staging allocation", [&]() {
    if (agreed_piece_bytes < k_mhd_collective_min_piece_bytes) {
      fail("collective /MHD/FaceFlux staging cannot admit one irreducible row on every rank");
    }
    // Pass 18C3 (R18-08, M10-04): a rank whose own admitted candidate exceeds
    // the agreed piece returns the unused balance NOW, in place (no
    // release/reacquire gap): the held lease becomes exactly the two agreed
    // buffers before they are allocated, so peers on a shared node regain the
    // headroom and nothing is over- or under-charged.
    if (staging_lease.valid()) {
      staging_lease.shrinkTo(2U * agreed_piece_bytes);
    }
    staging.piece_bytes = agreed_piece_bytes;
    staging.stage.assign(static_cast<std::size_t>(agreed_piece_bytes), 0U);
    staging.readback.assign(static_cast<std::size_t>(agreed_piece_bytes), 0U);
    const std::uint64_t allocated =
        static_cast<std::uint64_t>(staging.stage.capacity() + staging.readback.capacity());
    if (staging_lease.valid() && allocated > staging_lease.bytes()) {
      fail("collective /MHD/FaceFlux staging capacity exceeds its lease");
    }
  });
  if (report != nullptr) {
    report->piece_bytes = agreed_piece_bytes;
    report->staging_capacity_bytes = static_cast<std::uint64_t>(staging.stage.capacity() + staging.readback.capacity());
    report->staging_reserved_bytes = staging_lease.valid() ? staging_lease.bytes() : 0U;
  }
  // Parent existence: probe locally (a negative status is an error, never
  // "missing"), agree the probe, then agree the branch itself so no rank can
  // create the parent while a peer skips it.
  std::optional<Handle> group;
  int parent_exists = 1;
  agreedStep("parent group probe", [&]() {
    if (parent == "/") return;
    const htri_t exists = H5Lexists(file, parent.c_str(), H5P_DEFAULT);
    if (exists < 0) fail("cannot probe " + parent);
    parent_exists = exists > 0 ? 1 : 0;
  });
  int parent_exists_min = 0;
  int parent_exists_max = 0;
  if (MPI_Allreduce(&parent_exists, &parent_exists_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS ||
      MPI_Allreduce(&parent_exists, &parent_exists_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS) {
    fail("collective /MHD/FaceFlux parent branch agreement failed");
  }
  if (parent_exists_min != parent_exists_max) {
    fail("collective /MHD/FaceFlux parent probe disagrees across ranks");
  }
  if (parent_exists_min == 0) {
    std::optional<Handle> created;
    agreedCall("parent group creation", [&]() {
      created.emplace(H5Gcreate2(file, parent.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
      if (!created->valid()) fail("cannot create " + parent);
    });
    agreedCall("parent group close", [&]() {
      if (created->close() < 0) fail("cannot close " + parent);
    });
  }
  agreedCall("group creation", [&]() {
    group.emplace(H5Gcreate2(file, path.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose);
    if (!group->valid()) fail("cannot create " + path);
  });
  agreedStep("metadata boundary", [&]() { injectIoTestFault("mhd_io_between_metadata"); });
  // Rank-agreed attributes only (no rank-local divergence, no empty_rank).
  const hid_t g = group->get();
  collectiveScalarAttribute<std::uint32_t>(g, "schema_version", k_mhd_restart_group_schema_version);
  collectiveStringAttribute(g, "reference_contract", metadata.reference_contract);
  collectiveStringAttribute(g, "coefficient_table_sha256", metadata.coefficient_table_sha256);
  collectiveStringAttribute(g, "magnetic_units", std::string(k_mhd_restart_magnetic_units));
  collectiveStringAttribute(g, "face_flux_contract", faces.contract);
  collectiveScalarAttribute<double>(g, "divergence_max_norm", metadata.divergence_max_norm);
  collectiveScalarAttribute<double>(g, "scale_factor", metadata.scale_factor);
  collectiveScalarAttribute<std::uint32_t>(g, "collective_single_file", 1U);
  const std::uint64_t P = layout.global_patches;
  std::optional<Handle> d_ids, d_gen, d_lvl, d_dims, d_org, d_wid;
  std::array<std::optional<Handle>, 3> d_off;
  std::array<std::optional<Handle>, 3> d_flux;
  const std::array<const char*, 3> offset_names{"face_offset_x", "face_offset_y", "face_offset_z"};
  const std::array<const char*, 3> flux_names{"face_flux_x_comoving", "face_flux_y_comoving",
                                              "face_flux_z_comoving"};
  d_ids.emplace(createGlobalDatasetAgreed(g, "patch_id", H5T_NATIVE_UINT64, P, 1U));
  d_gen.emplace(createGlobalDatasetAgreed(g, "geometry_generation", H5T_NATIVE_UINT64, P, 1U));
  d_lvl.emplace(createGlobalDatasetAgreed(g, "refinement_level", H5T_NATIVE_UINT8, P, 1U));
  d_dims.emplace(createGlobalDatasetAgreed(g, "face_dims_xyz", H5T_NATIVE_UINT32, P, 3U));
  d_org.emplace(createGlobalDatasetAgreed(g, "patch_origin_comoving", H5T_NATIVE_DOUBLE, P, 3U));
  d_wid.emplace(createGlobalDatasetAgreed(g, "cell_width_comoving", H5T_NATIVE_DOUBLE, P, 3U));
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    d_off[axis].emplace(createGlobalDatasetAgreed(g, offset_names[axis], H5T_NATIVE_UINT64, P + 1U, 1U));
    d_flux[axis].emplace(
        createGlobalDatasetAgreed(g, flux_names[axis], H5T_NATIVE_DOUBLE, layout.global_faces[axis], 1U));
  }
  // Row-wise converters (no full-population metadata representation).
  const auto& records = faces.patches;
  const auto fill_ids = [&](std::uint64_t b, std::uint64_t n, std::uint64_t* out) {
    for (std::uint64_t r = 0; r < n; ++r) out[r] = records[b + r].patch_id;
  };
  const auto fill_gen = [&](std::uint64_t b, std::uint64_t n, std::uint64_t* out) {
    for (std::uint64_t r = 0; r < n; ++r) out[r] = records[b + r].geometry_generation;
  };
  const auto fill_lvl = [&](std::uint64_t b, std::uint64_t n, std::uint8_t* out) {
    for (std::uint64_t r = 0; r < n; ++r) out[r] = static_cast<std::uint8_t>(records[b + r].level);
  };
  const auto fill_dims = [&](std::uint64_t b, std::uint64_t n, std::uint32_t* out) {
    for (std::uint64_t r = 0; r < n; ++r) {
      out[3U * r] = records[b + r].nx;
      out[3U * r + 1U] = records[b + r].ny;
      out[3U * r + 2U] = records[b + r].nz;
    }
  };
  const auto fill_org = [&](std::uint64_t b, std::uint64_t n, double* out) {
    for (std::uint64_t r = 0; r < n; ++r) {
      out[3U * r] = records[b + r].origin_x_comoving;
      out[3U * r + 1U] = records[b + r].origin_y_comoving;
      out[3U * r + 2U] = records[b + r].origin_z_comoving;
    }
  };
  const auto fill_wid = [&](std::uint64_t b, std::uint64_t n, double* out) {
    for (std::uint64_t r = 0; r < n; ++r) {
      out[3U * r] = records[b + r].cell_width_x_comoving;
      out[3U * r + 1U] = records[b + r].cell_width_y_comoving;
      out[3U * r + 2U] = records[b + r].cell_width_z_comoving;
    }
  };
  const auto no_fill_double = [](std::uint64_t, std::uint64_t, double*) {};
  for (const bool readback : {false, true}) {
    const std::uint64_t m = layout.max_local_patches;
    collectiveRows<std::uint64_t>(d_ids->get(), layout.patch_offset, local, 1U, nullptr, fill_ids, m, readback,
                                  staging, "patch_id");
    collectiveRows<std::uint64_t>(d_gen->get(), layout.patch_offset, local, 1U, nullptr, fill_gen, m, readback,
                                  staging, "geometry_generation");
    collectiveRows<std::uint8_t>(d_lvl->get(), layout.patch_offset, local, 1U, nullptr, fill_lvl, m, readback,
                                 staging, "refinement_level");
    collectiveRows<std::uint32_t>(d_dims->get(), layout.patch_offset, local, 3U, nullptr, fill_dims, m, readback,
                                  staging, "face_dims_xyz");
    collectiveRows<double>(d_org->get(), layout.patch_offset, local, 3U, nullptr, fill_org, m, readback, staging,
                           "patch_origin_comoving");
    collectiveRows<double>(d_wid->get(), layout.patch_offset, local, 3U, nullptr, fill_wid, m, readback, staging,
                           "cell_width_comoving");
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      // GLOBAL exclusive offsets; the terminal owner appends the global end.
      const std::uint64_t rows = local + (layout.terminal_owner ? 1U : 0U);
      const auto fill_off = [&](std::uint64_t b, std::uint64_t n, std::uint64_t* out) {
        for (std::uint64_t r = 0; r < n; ++r) {
          const std::uint64_t row = b + r;
          if (row == local) {
            out[r] = layout.global_faces[axis];
            continue;
          }
          const core::MagneticFacePatchRecord& record = records[row];
          out[r] = layout.face_offset[axis] +
              (axis == 0U ? record.flux_x_offset : (axis == 1U ? record.flux_y_offset : record.flux_z_offset));
        }
      };
      collectiveRows<std::uint64_t>(d_off[axis]->get(), layout.patch_offset, rows, 1U, nullptr, fill_off, m + 1U,
                                    readback, staging, offset_names[axis]);
      // Canonical lanes are written in place (no copy); only readback stages.
      collectiveRows<double>(d_flux[axis]->get(), layout.face_offset[axis], lanes[axis]->size(), 1U,
                             lanes[axis]->data(), no_fill_double, layout.max_local_faces[axis], readback,
                             staging, flux_names[axis]);
    }
  }
  // Pass 17B (M16-08): explicit, agreed closes in a fixed order on every
  // rank (datasets, then the group), each status checked, before control
  // returns to the caller's flush/close/publication protocol.
  for (std::optional<Handle>* handle : {&d_ids, &d_gen, &d_lvl, &d_dims, &d_org, &d_wid, &d_off[0], &d_flux[0],
                                         &d_off[1], &d_flux[1], &d_off[2], &d_flux[2]}) {
    agreedCall("dataset close", [&]() {
      if ((*handle)->close() < 0) fail("cannot close a collective /MHD/FaceFlux dataset");
    });
  }
  agreedCall("group close", [&]() {
    if (group->close() < 0) fail("cannot close " + path);
  });
#endif
}

core::MagneticFaceSoa readMhdRestartGroup(std::int64_t hdf5_file,
                                          const MhdRestartExpectation& expected,
                                          MhdRestartGroupMetadata* metadata_out,
                                          std::string_view group_path) {
#if !COSMOSIM_ENABLE_HDF5
  (void)hdf5_file;
  (void)expected;
  (void)metadata_out;
  (void)group_path;
  fail("MHD restart group requires COSMOSIM_ENABLE_HDF5=ON");
#else
  const hid_t file = static_cast<hid_t>(hdf5_file);
  const std::string path(group_path);
  const std::string parent = path.substr(0, std::max<std::size_t>(1U, path.find_last_of('/')));
  if ((parent != "/" && H5Lexists(file, parent.c_str(), H5P_DEFAULT) <= 0) ||
      H5Lexists(file, path.c_str(), H5P_DEFAULT) <= 0) {
    fail("file lacks the authoritative magnetic face-flux group " + path);
  }
  Handle group(H5Gopen2(file, path.c_str(), H5P_DEFAULT), H5Gclose);
  if (readScalarAttribute<std::uint32_t>(group.get(), "schema_version") !=
      k_mhd_restart_group_schema_version) {
    fail("/state/mhd group schema_version mismatch");
  }
  MhdRestartGroupMetadata metadata{};
  metadata.reference_contract = readStringAttribute(group.get(), "reference_contract");
  metadata.coefficient_table_sha256 = readStringAttribute(group.get(), "coefficient_table_sha256");
  metadata.divergence_max_norm = readScalarAttribute<double>(group.get(), "divergence_max_norm");
  metadata.scale_factor = readScalarAttribute<double>(group.get(), "scale_factor");
  if (readStringAttribute(group.get(), "magnetic_units") != k_mhd_restart_magnetic_units) {
    fail("magnetic units/normalization mismatch");
  }
  const std::string face_flux_contract = readStringAttribute(group.get(), "face_flux_contract");
  if (metadata.reference_contract != expected.reference_contract) {
    fail("reference contract mismatch (found " + metadata.reference_contract + ")");
  }
  if (metadata.coefficient_table_sha256 != expected.coefficient_table_sha256) {
    fail("coefficient table SHA-256 mismatch");
  }
  if (!(metadata.scale_factor > 0.0) ||
      std::abs(metadata.scale_factor - expected.scale_factor) >
          expected.scale_factor_relative_tolerance * expected.scale_factor) {
    fail("scale factor of the checkpoint does not match the restart timeline");
  }
  if (H5Lexists(group.get(), "patch_id", H5P_DEFAULT) <= 0) {
    fail("missing dataset /state/mhd/patch_id");
  }
  std::uint64_t count = 0U;
  {
    Handle dataset(H5Dopen2(group.get(), "patch_id", H5P_DEFAULT), H5Dclose);
    Handle space(H5Dget_space(dataset.get()), H5Sclose);
    hsize_t dims = 0;
    if (H5Sget_simple_extent_ndims(space.get()) != 1) {
      fail("patch_id must be one-dimensional");
    }
    H5Sget_simple_extent_dims(space.get(), &dims, nullptr);
    count = dims;
  }
  const bool empty_rank_marker = H5Aexists(group.get(), "empty_rank") > 0 &&
      readScalarAttribute<std::uint32_t>(group.get(), "empty_rank") == 1U;
  if (H5Aexists(group.get(), "empty_rank") > 0 && !empty_rank_marker) {
    fail("invalid empty_rank marker value");
  }
  if (count == 0U && !empty_rank_marker) {
    fail("magnetized checkpoint carries no patches and no empty_rank marker (truncated or "
         "corrupt group)");
  }
  if (count != 0U && empty_rank_marker) {
    fail("empty_rank marker on a non-empty patch table (corrupt group)");
  }
  // Bound the patch table before allocating it (malicious/corrupt extents).
  if (count > k_mhd_restart_max_patches_per_rank) {
    fail("patch table exceeds the per-rank bound of the v26 schema");
  }
  // Canonical dataset spelling (pass-02 schema decision R-SPELL): the
  // repository naming rulebook's _comoving suffix; REF section 13.2's
  // abbreviated _comov spelling is not an accepted alias.
  for (const char* superseded :
       {"face_flux_x_comov", "face_flux_y_comov", "face_flux_z_comov"}) {
    if (H5Lexists(group.get(), superseded, H5P_DEFAULT) > 0) {
      fail(std::string("non-canonical dataset spelling /state/mhd/") + superseded +
           " (canonical v26 names are face_flux_{x,y,z}_comoving)");
    }
  }
  const auto ids = readDataset<std::uint64_t>(group.get(), "patch_id", count, 1U);
  const auto generations = readDataset<std::uint64_t>(group.get(), "geometry_generation", count, 1U);
  const auto levels = readDataset<std::uint8_t>(group.get(), "refinement_level", count, 1U);
  const auto dims = readDataset<std::uint32_t>(group.get(), "face_dims_xyz", count, 3U);
  const auto origins = readDataset<double>(group.get(), "patch_origin_comoving", count, 3U);
  const auto widths = readDataset<double>(group.get(), "cell_width_comoving", count, 3U);
  const auto offset_x = readDataset<std::uint64_t>(group.get(), "face_offset_x", count + 1U, 1U);
  const auto offset_y = readDataset<std::uint64_t>(group.get(), "face_offset_y", count + 1U, 1U);
  const auto offset_z = readDataset<std::uint64_t>(group.get(), "face_offset_z", count + 1U, 1U);

  core::MagneticFaceSoa faces{};
  faces.contract = face_flux_contract;
  faces.coefficient_table_sha256 = metadata.coefficient_table_sha256;
  faces.divergence_max_normalized = metadata.divergence_max_norm;
  faces.patches.resize(static_cast<std::size_t>(count));
  std::set<std::uint64_t> seen;
  std::array<std::uint64_t, 3> cursor{};
  if (offset_x[0] != 0U || offset_y[0] != 0U || offset_z[0] != 0U) {
    fail("face offsets must start at zero");
  }
  for (std::size_t index = 0; index < count; ++index) {
    core::MagneticFacePatchRecord& record = faces.patches[index];
    record.patch_id = ids[index];
    record.geometry_generation = generations[index];
    record.level = levels[index];
    record.nx = dims[3U * index + 0U];
    record.ny = dims[3U * index + 1U];
    record.nz = dims[3U * index + 2U];
    record.origin_x_comoving = origins[3U * index + 0U];
    record.origin_y_comoving = origins[3U * index + 1U];
    record.origin_z_comoving = origins[3U * index + 2U];
    record.cell_width_x_comoving = widths[3U * index + 0U];
    record.cell_width_y_comoving = widths[3U * index + 1U];
    record.cell_width_z_comoving = widths[3U * index + 2U];
    if (!seen.insert(record.patch_id).second) {
      fail("duplicate patch_id in /state/mhd");
    }
    const std::uint64_t nx = record.nx;
    const std::uint64_t ny = record.ny;
    const std::uint64_t nz = record.nz;
    const std::array<std::uint64_t, 3> counts{checkedMul(checkedMul(nx + 1U, ny), nz),
                                              checkedMul(checkedMul(nx, ny + 1U), nz),
                                              checkedMul(checkedMul(nx, ny), nz + 1U)};
    const std::array<const std::vector<std::uint64_t>*, 3> offsets{&offset_x, &offset_y, &offset_z};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if ((*offsets[axis])[index] != cursor[axis]) {
        fail("face offsets are not a monotone exclusive prefix sum");
      }
      cursor[axis] = checkedAdd(cursor[axis], counts[axis]);
      if ((*offsets[axis])[index + 1U] != cursor[axis]) {
        fail("face offsets disagree with the patch face counts");
      }
    }
    record.flux_x_offset = offset_x[index];
    record.flux_y_offset = offset_y[index];
    record.flux_z_offset = offset_z[index];
  }
  readFluxLaneInto(group.get(), "face_flux_x_comoving", cursor[0], faces.face_flux_x_comoving);
  readFluxLaneInto(group.get(), "face_flux_y_comoving", cursor[1], faces.face_flux_y_comoving);
  readFluxLaneInto(group.get(), "face_flux_z_comoving", cursor[2], faces.face_flux_z_comoving);
  if (!faces.isConsistent()) {
    fail("restored magnetic face state is inconsistent (geometry/offsets)");
  }
  const auto finite = [](const auto& lane) {
    return std::all_of(lane.begin(), lane.end(), [](double v) { return std::isfinite(v); });
  };
  if (!finite(faces.face_flux_x_comoving) || !finite(faces.face_flux_y_comoving) ||
      !finite(faces.face_flux_z_comoving)) {
    fail("non-finite face flux in the checkpoint");
  }
  // Recompute the discrete divergence of every patch (G03 normalization).
  for (const core::MagneticFacePatchRecord& record : faces.patches) {
    const std::uint64_t nx = record.nx;
    const std::uint64_t ny = record.ny;
    const std::uint64_t nz = record.nz;
    const double* px = faces.face_flux_x_comoving.data() + record.flux_x_offset;
    const double* py = faces.face_flux_y_comoving.data() + record.flux_y_offset;
    const double* pz = faces.face_flux_z_comoving.data() + record.flux_z_offset;
    const std::uint64_t fx = (nx + 1U) * ny * nz;
    const std::uint64_t fy = nx * (ny + 1U) * nz;
    const std::uint64_t fz = nx * ny * (nz + 1U);
    double maximum_flux = 0.0;
    for (std::uint64_t i = 0; i < fx; ++i) maximum_flux = std::max(maximum_flux, std::abs(px[i]));
    for (std::uint64_t i = 0; i < fy; ++i) maximum_flux = std::max(maximum_flux, std::abs(py[i]));
    for (std::uint64_t i = 0; i < fz; ++i) maximum_flux = std::max(maximum_flux, std::abs(pz[i]));
    const double area = std::max({record.cell_width_y_comoving * record.cell_width_z_comoving,
                                  record.cell_width_x_comoving * record.cell_width_z_comoving,
                                  record.cell_width_x_comoving * record.cell_width_y_comoving});
    const double normalizer = std::max(maximum_flux, 1.0e-30 * area);
    double divergence = 0.0;
    for (std::uint64_t k = 0; k < nz; ++k) {
      for (std::uint64_t j = 0; j < ny; ++j) {
        for (std::uint64_t i = 0; i < nx; ++i) {
          const double value = px[i + 1U + (nx + 1U) * (j + ny * k)] - px[i + (nx + 1U) * (j + ny * k)] +
              py[i + nx * (j + 1U + (ny + 1U) * k)] - py[i + nx * (j + (ny + 1U) * k)] +
              pz[i + nx * (j + ny * (k + 1U))] - pz[i + nx * (j + ny * k)];
          divergence = std::max(divergence, std::abs(value));
        }
      }
    }
    if (divergence / normalizer > expected.divergence_tolerance) {
      fail("restored face flux violates the discrete divergence contract");
    }
  }
  if (metadata_out != nullptr) {
    *metadata_out = metadata;
  }
  return faces;
#endif
}


// ---------------------------------------------------------------------------
// Pass 06 (M03-10): certified face-flux initial conditions
// ---------------------------------------------------------------------------

#if COSMOSIM_ENABLE_HDF5
namespace {


[[nodiscard]] Handle openIcGroup(hid_t file, MhdRestartGroupMetadata& metadata) {
  Handle root(H5Gopen2(file, "/", H5P_DEFAULT), H5Gclose);
  if (H5Aexists(root.get(), "ic_contract") <= 0 ||
      readStringAttribute(root.get(), "ic_contract") != k_mhd_face_flux_ic_contract) {
    fail("magnetic IC file lacks ic_contract = chui_mhd_face_flux_ic_v1 (uncertified input)");
  }
  if (H5Lexists(file, "/PartType0", H5P_DEFAULT) > 0) {
    Handle gas(H5Gopen2(file, "/PartType0", H5P_DEFAULT), H5Gclose);
    if (H5Lexists(gas.get(), "MagneticField", H5P_DEFAULT) > 0) {
      fail("magnetic IC file carries a cell-centred MagneticField dataset; only certified "
           "oriented face fluxes are an initial-condition authority");
    }
  }
  if (H5Lexists(file, "/state", H5P_DEFAULT) <= 0 ||
      H5Lexists(file, "/state/mhd", H5P_DEFAULT) <= 0) {
    fail("magnetic IC file lacks the /state/mhd face-flux group");
  }
  Handle group(H5Gopen2(file, "/state/mhd", H5P_DEFAULT), H5Gclose);
  if (readScalarAttribute<std::uint32_t>(group.get(), "schema_version") !=
      k_mhd_restart_group_schema_version) {
    fail("magnetic IC /state/mhd schema_version mismatch");
  }
  if (readStringAttribute(group.get(), "magnetic_units") != k_mhd_restart_magnetic_units) {
    fail("magnetic IC units/normalization mismatch");
  }
  metadata.reference_contract = readStringAttribute(group.get(), "reference_contract");
  metadata.coefficient_table_sha256 = readStringAttribute(group.get(), "coefficient_table_sha256");
  metadata.divergence_max_norm = readScalarAttribute<double>(group.get(), "divergence_max_norm");
  metadata.scale_factor = readScalarAttribute<double>(group.get(), "scale_factor");
  return group;
}

// Pass 09 (M07-04): shape/type of a 1-D or 2-D dataset WITHOUT reading it.
template <typename T>
void requireDatasetShape(hid_t group, const char* name, std::uint64_t rows, std::uint64_t columns) {
  if (H5Lexists(group, name, H5P_DEFAULT) <= 0) {
    fail(std::string("magnetic IC lacks /state/mhd/") + name);
  }
  Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  Handle space(H5Dget_space(dataset.get()), H5Sclose);
  const int rank = H5Sget_simple_extent_ndims(space.get());
  std::array<hsize_t, 2> dims{0, 1};
  if (rank < 1 || rank > 2) {
    fail(std::string("magnetic IC dataset ") + name + " has an unsupported rank");
  }
  H5Sget_simple_extent_dims(space.get(), dims.data(), nullptr);
  const std::uint64_t found_columns = rank == 1 ? 1U : dims[1];
  if (dims[0] != rows || found_columns != columns) {
    fail(std::string("magnetic IC dataset ") + name + " has a shape inconsistent with the patch table");
  }
  Handle type(H5Dget_type(dataset.get()), H5Tclose);
  if (H5Tget_size(type.get()) != sizeof(T) || H5Tget_class(type.get()) != H5Tget_class(nativeType<T>())) {
    fail(std::string("magnetic IC dataset ") + name + " has the wrong element type");
  }
}

[[nodiscard]] std::uint64_t datasetExtent1d(hid_t group, const char* name) {
  if (H5Lexists(group, name, H5P_DEFAULT) <= 0) {
    fail(std::string("magnetic IC lacks /state/mhd/") + name);
  }
  Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  Handle space(H5Dget_space(dataset.get()), H5Sclose);
  if (H5Sget_simple_extent_ndims(space.get()) != 1) {
    fail(std::string("magnetic IC dataset ") + name + " must be one-dimensional");
  }
  hsize_t dims = 0;
  H5Sget_simple_extent_dims(space.get(), &dims, nullptr);
  return dims;
}

// Rows [row, row + rows) x columns of a dataset into `out` (small, caller sized).
template <typename T>
void readRowsInto(hid_t group, const char* name, std::uint64_t row, std::uint64_t rows,
                  std::uint64_t columns, T* out) {
  Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  if (!dataset.valid()) {
    fail(std::string("magnetic IC lacks /state/mhd/") + name);
  }
  const int rank = columns == 1U ? 1 : 2;
  const std::array<hsize_t, 2> start{static_cast<hsize_t>(row), 0};
  const std::array<hsize_t, 2> extent{static_cast<hsize_t>(rows), static_cast<hsize_t>(columns)};
  Handle file_space(H5Dget_space(dataset.get()), H5Sclose);
  if (H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, start.data(), nullptr, extent.data(),
                          nullptr) < 0) {
    fail(std::string("cannot select magnetic IC rows of ") + name);
  }
  Handle memory_space(H5Screate_simple(rank, extent.data(), nullptr), H5Sclose);
  if (H5Dread(dataset.get(), nativeType<T>(), memory_space.get(), file_space.get(), H5P_DEFAULT,
              out) < 0) {
    fail(std::string("cannot read magnetic IC rows of ") + name + " (truncated or corrupt)");
  }
}

// Table extent + every structural dataset validated without reading arrays.
[[nodiscard]] std::uint64_t validateIcTableShapes(hid_t group) {
  const std::uint64_t count = datasetExtent1d(group, "patch_id");
  if (count == 0U || count > k_mhd_restart_max_patches_per_rank) {
    fail("magnetic IC patch table is empty or exceeds the bounded table size");
  }
  requireDatasetShape<std::uint64_t>(group, "patch_id", count, 1U);
  requireDatasetShape<std::uint64_t>(group, "geometry_generation", count, 1U);
  requireDatasetShape<std::uint8_t>(group, "refinement_level", count, 1U);
  requireDatasetShape<std::uint32_t>(group, "face_dims_xyz", count, 3U);
  requireDatasetShape<double>(group, "patch_origin_comoving", count, 3U);
  requireDatasetShape<double>(group, "cell_width_comoving", count, 3U);
  for (const char* name : {"face_offset_x", "face_offset_y", "face_offset_z"}) {
    requireDatasetShape<std::uint64_t>(group, name, checkedAdd(count, 1U), 1U);
  }
  return count;
}

void readFluxRangeInto(hid_t group, const char* name, std::uint64_t total, std::uint64_t first,
                       std::uint64_t count, double* destination) {
  Handle dataset(H5Dopen2(group, name, H5P_DEFAULT), H5Dclose);
  if (!dataset.valid()) {
    fail(std::string("magnetic IC lacks /state/mhd/") + name);
  }
  Handle space(H5Dget_space(dataset.get()), H5Sclose);
  hsize_t dims = 0;
  if (H5Sget_simple_extent_ndims(space.get()) != 1) {
    fail(std::string("magnetic IC dataset ") + name + " must be one-dimensional");
  }
  H5Sget_simple_extent_dims(space.get(), &dims, nullptr);
  Handle type(H5Dget_type(dataset.get()), H5Tclose);
  if (dims != total || H5Tget_size(type.get()) != sizeof(double) ||
      H5Tget_class(type.get()) != H5T_FLOAT) {
    fail(std::string("magnetic IC dataset ") + name + " shape/type disagrees with its offsets");
  }
  const std::uint64_t chunk = std::max<std::uint64_t>(1U, k_mhd_restart_chunk_bytes / sizeof(double));
  for (std::uint64_t begin = 0; begin < count; begin += chunk) {
    const hsize_t start = first + begin;
    const hsize_t n = std::min<std::uint64_t>(chunk, count - begin);
    Handle file_space(H5Dget_space(dataset.get()), H5Sclose);
    if (H5Sselect_hyperslab(file_space.get(), H5S_SELECT_SET, &start, nullptr, &n, nullptr) < 0) {
      fail(std::string("cannot select a magnetic IC hyperslab of ") + name);
    }
    Handle memory_space(H5Screate_simple(1, &n, nullptr), H5Sclose);
    if (H5Dread(dataset.get(), H5T_NATIVE_DOUBLE, memory_space.get(), file_space.get(),
                H5P_DEFAULT, destination + begin) < 0) {
      fail(std::string("cannot read magnetic IC dataset ") + name + " (truncated or corrupt)");
    }
  }
}

}  // namespace
#endif

MhdFaceFluxIcProbe probeMhdFaceFluxInitialConditions(const std::string& path) {
#if !COSMOSIM_ENABLE_HDF5
  (void)path;
  fail("magnetic face-flux IC import requires COSMOSIM_ENABLE_HDF5=ON");
#else
  Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  if (!file.valid()) {
    fail("cannot open magnetic IC file " + path);
  }
  MhdFaceFluxIcProbe probe{};
  Handle group = openIcGroup(file.get(), probe.metadata);
  probe.patch_count = validateIcTableShapes(group.get());
  for (const char* name : {"face_flux_x_comoving", "face_flux_y_comoving", "face_flux_z_comoving"}) {
    probe.total_faces = checkedAdd(probe.total_faces, datasetExtent1d(group.get(), name));
  }
  return probe;
#endif
}

core::MagneticFaceSoa readMhdFaceFluxInitialConditions(const std::string& path,
                                                       const MhdRestartExpectation& expected,
                                                       std::span<const MhdIcExpectedPatch> wanted,
                                                       double reference_field,
                                                       std::uint64_t* table_patch_count) {
#if !COSMOSIM_ENABLE_HDF5
  (void)path;
  (void)expected;
  (void)wanted;
  (void)reference_field;
  (void)table_patch_count;
  fail("magnetic face-flux IC import requires COSMOSIM_ENABLE_HDF5=ON");
#else
  Handle file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  if (!file.valid()) {
    fail("cannot open magnetic IC file " + path);
  }
  MhdRestartGroupMetadata metadata{};
  Handle group = openIcGroup(file.get(), metadata);
  if (metadata.reference_contract != expected.reference_contract) {
    fail("magnetic IC reference contract mismatch (found " + metadata.reference_contract + ")");
  }
  if (metadata.coefficient_table_sha256 != expected.coefficient_table_sha256) {
    fail("magnetic IC coefficient table SHA-256 mismatch");
  }
  if (!(metadata.scale_factor > 0.0) || !std::isfinite(metadata.scale_factor) ||
      std::abs(metadata.scale_factor - expected.scale_factor) >
          expected.scale_factor_relative_tolerance * expected.scale_factor) {
    fail("magnetic IC scale factor does not match the initial cosmological epoch");
  }
  if (!(expected.divergence_tolerance >= 0.0) || !std::isfinite(expected.divergence_tolerance)) {
    fail("magnetic IC divergence tolerance is invalid");
  }
  const std::uint64_t count = validateIcTableShapes(group.get());
  if (table_patch_count != nullptr) {
    *table_patch_count = count;
  }
  // Sorted wanted ids (local leaves: O(local), not O(P)).
  std::vector<std::pair<std::uint64_t, std::size_t>> order;
  order.reserve(wanted.size());
  for (std::size_t w = 0; w < wanted.size(); ++w) {
    order.emplace_back(wanted[w].patch_id, w);
  }
  std::sort(order.begin(), order.end());
  for (std::size_t w = 1; w < order.size(); ++w) {
    if (order[w].first == order[w - 1U].first) {
      fail("duplicate wanted leaf id in the magnetic IC request");
    }
  }
  constexpr std::uint64_t k_unset = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::uint64_t> row_of(wanted.size(), k_unset);
  {
    // Bounded scan of patch_id (<= 8 MiB staging, reused).
    const std::uint64_t chunk = std::max<std::uint64_t>(1U, k_mhd_restart_chunk_bytes / sizeof(std::uint64_t));
    std::vector<std::uint64_t> staging(static_cast<std::size_t>(std::min(chunk, count)));
    for (std::uint64_t begin = 0; begin < count; begin += chunk) {
      const std::uint64_t n = std::min(chunk, count - begin);
      readRowsInto<std::uint64_t>(group.get(), "patch_id", begin, n, 1U, staging.data());
      for (std::uint64_t r = 0; r < n; ++r) {
        const auto found = std::lower_bound(order.begin(), order.end(),
                                            std::pair<std::uint64_t, std::size_t>{staging[r], 0U});
        if (found == order.end() || found->first != staging[r]) {
          continue;
        }
        if (row_of[found->second] != k_unset) {
          fail("duplicate patch_id " + std::to_string(staging[r]) + " in the magnetic IC");
        }
        row_of[found->second] = begin + r;
      }
    }
  }
  std::uint64_t offset_origin = 0U;
  readRowsInto<std::uint64_t>(group.get(), "face_offset_x", 0U, 1U, 1U, &offset_origin);
  std::array<std::uint64_t, 3> terminal{};
  readRowsInto<std::uint64_t>(group.get(), "face_offset_x", count, 1U, 1U, &terminal[0]);
  readRowsInto<std::uint64_t>(group.get(), "face_offset_y", count, 1U, 1U, &terminal[1]);
  readRowsInto<std::uint64_t>(group.get(), "face_offset_z", count, 1U, 1U, &terminal[2]);
  std::array<std::uint64_t, 3> origin_y_z{};
  readRowsInto<std::uint64_t>(group.get(), "face_offset_y", 0U, 1U, 1U, &origin_y_z[1]);
  readRowsInto<std::uint64_t>(group.get(), "face_offset_z", 0U, 1U, 1U, &origin_y_z[2]);
  if (offset_origin != 0U || origin_y_z[1] != 0U || origin_y_z[2] != 0U) {
    fail("magnetic IC face offsets must start at zero");
  }
  const std::array<const char*, 3> names{"face_flux_x_comoving", "face_flux_y_comoving",
                                         "face_flux_z_comoving"};
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    if (datasetExtent1d(group.get(), names[axis]) != terminal[axis]) {
      fail("magnetic IC terminal face offset disagrees with the flux dataset extent");
    }
  }
  core::MagneticFaceSoa faces{};
  faces.coefficient_table_sha256 = metadata.coefficient_table_sha256;
  faces.patches.reserve(wanted.size());
  std::array<std::uint64_t, 3> total{};
  std::vector<std::array<std::uint64_t, 3>> first(wanted.size());
  for (std::size_t w = 0; w < wanted.size(); ++w) {
    if (row_of[w] == k_unset) {
      fail("magnetic IC does not provide leaf patch " + std::to_string(wanted[w].patch_id));
    }
    const std::uint64_t r = row_of[w];
    core::MagneticFacePatchRecord record{};
    std::uint8_t level = 0U;
    std::array<std::uint32_t, 3> dims{};
    std::array<double, 3> origin{};
    std::array<double, 3> width{};
    std::array<std::array<std::uint64_t, 2>, 3> offsets{};
    readRowsInto<std::uint64_t>(group.get(), "geometry_generation", r, 1U, 1U, &record.geometry_generation);
    readRowsInto<std::uint8_t>(group.get(), "refinement_level", r, 1U, 1U, &level);
    readRowsInto<std::uint32_t>(group.get(), "face_dims_xyz", r, 1U, 3U, dims.data());
    readRowsInto<double>(group.get(), "patch_origin_comoving", r, 1U, 3U, origin.data());
    readRowsInto<double>(group.get(), "cell_width_comoving", r, 1U, 3U, width.data());
    readRowsInto<std::uint64_t>(group.get(), "face_offset_x", r, 2U, 1U, offsets[0].data());
    readRowsInto<std::uint64_t>(group.get(), "face_offset_y", r, 2U, 1U, offsets[1].data());
    readRowsInto<std::uint64_t>(group.get(), "face_offset_z", r, 2U, 1U, offsets[2].data());
    const MhdIcExpectedPatch& e = wanted[w];
    // Geometry/identity BEFORE any lane is sized.
    bool matches = static_cast<std::int32_t>(level) == e.level && dims == e.cells &&
        record.geometry_generation == e.geometry_generation && record.geometry_generation != 0U;
    for (std::size_t axis = 0; axis < 3U && matches; ++axis) {
      matches = std::isfinite(origin[axis]) && std::isfinite(width[axis]) && width[axis] > 0.0 &&
          std::abs(width[axis] - e.width_comoving[axis]) <= 1.0e-12 * e.width_comoving[axis] &&
          std::abs(origin[axis] - e.origin_comoving[axis]) <= 1.0e-9 * e.width_comoving[axis];
    }
    if (!matches || dims[0] == 0U || dims[1] == 0U || dims[2] == 0U) {
      fail("magnetic IC patch " + std::to_string(e.patch_id) +
           " disagrees with the live leaf (level, dims, widths, origin or lattice generation)");
    }
    const std::uint64_t nx = dims[0];
    const std::uint64_t ny = dims[1];
    const std::uint64_t nz = dims[2];
    const std::array<std::uint64_t, 3> counts{checkedMul(checkedMul(nx + 1U, ny), nz),
                                              checkedMul(checkedMul(nx, ny + 1U), nz),
                                              checkedMul(checkedMul(nx, ny), nz + 1U)};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if (offsets[axis][1] < offsets[axis][0] || offsets[axis][1] - offsets[axis][0] != counts[axis] ||
          offsets[axis][1] > terminal[axis]) {
        fail("magnetic IC face offsets are not an exclusive prefix sum of the row dims");
      }
      first[w][axis] = offsets[axis][0];
    }
    record.patch_id = e.patch_id;
    record.level = e.level;
    record.nx = dims[0];
    record.ny = dims[1];
    record.nz = dims[2];
    record.origin_x_comoving = origin[0];
    record.origin_y_comoving = origin[1];
    record.origin_z_comoving = origin[2];
    record.cell_width_x_comoving = width[0];
    record.cell_width_y_comoving = width[1];
    record.cell_width_z_comoving = width[2];
    record.flux_x_offset = total[0];
    record.flux_y_offset = total[1];
    record.flux_z_offset = total[2];
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      total[axis] = checkedAdd(total[axis], counts[axis]);
    }
    faces.patches.push_back(record);
  }
  // Lanes sized exactly once, from validated geometry.
  faces.face_flux_x_comoving.resize(static_cast<std::size_t>(total[0]));
  faces.face_flux_y_comoving.resize(static_cast<std::size_t>(total[1]));
  faces.face_flux_z_comoving.resize(static_cast<std::size_t>(total[2]));
  for (std::size_t w = 0; w < faces.patches.size(); ++w) {
    const core::MagneticFacePatchRecord& record = faces.patches[w];
    const std::array<double*, 3> destination{
        faces.face_flux_x_comoving.data() + record.flux_x_offset,
        faces.face_flux_y_comoving.data() + record.flux_y_offset,
        faces.face_flux_z_comoving.data() + record.flux_z_offset};
    const std::array<std::uint64_t, 3> counts{
        (static_cast<std::uint64_t>(record.nx) + 1U) * record.ny * record.nz,
        static_cast<std::uint64_t>(record.nx) * (record.ny + 1U) * record.nz,
        static_cast<std::uint64_t>(record.nx) * record.ny * (record.nz + 1U)};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      readFluxRangeInto(group.get(), names[axis], terminal[axis], first[w][axis], counts[axis],
                        destination[axis]);
      for (std::uint64_t v = 0; v < counts[axis]; ++v) {
        if (!std::isfinite(destination[axis][v])) {
          fail("non-finite face flux (axis " + std::to_string(axis) + ") in magnetic IC patch " +
               std::to_string(record.patch_id));
        }
      }
    }
  }
  if (!faces.isConsistent()) {
    fail("imported magnetic IC layout is inconsistent");
  }
  // Normative per-cell divergence (REF G03).
  for (const core::MagneticFacePatchRecord& record : faces.patches) {
    const std::uint64_t nx = record.nx;
    const std::uint64_t ny = record.ny;
    const std::uint64_t nz = record.nz;
    const double* px = faces.face_flux_x_comoving.data() + record.flux_x_offset;
    const double* py = faces.face_flux_y_comoving.data() + record.flux_y_offset;
    const double* pz = faces.face_flux_z_comoving.data() + record.flux_z_offset;
    const std::array<double, 3> area{record.cell_width_y_comoving * record.cell_width_z_comoving,
                                     record.cell_width_x_comoving * record.cell_width_z_comoving,
                                     record.cell_width_x_comoving * record.cell_width_y_comoving};
    const double area_ref = std::max({area[0], area[1], area[2]});
    double b_ref = reference_field;
    if (!(b_ref >= 0.0)) {
      b_ref = 0.0;
      for (std::uint64_t i = 0; i < (nx + 1U) * ny * nz; ++i) b_ref = std::max(b_ref, std::abs(px[i]) / area[0]);
      for (std::uint64_t i = 0; i < nx * (ny + 1U) * nz; ++i) b_ref = std::max(b_ref, std::abs(py[i]) / area[1]);
      for (std::uint64_t i = 0; i < nx * ny * (nz + 1U); ++i) b_ref = std::max(b_ref, std::abs(pz[i]) / area[2]);
    }
    if (!std::isfinite(b_ref)) {
      fail("magnetic IC reference field is not finite");
    }
    for (std::uint64_t k = 0; k < nz; ++k) {
      for (std::uint64_t j = 0; j < ny; ++j) {
        for (std::uint64_t i = 0; i < nx; ++i) {
          const std::array<double, 6> f{px[i + (nx + 1U) * (j + ny * k)], px[i + 1U + (nx + 1U) * (j + ny * k)],
                                        py[i + nx * (j + (ny + 1U) * k)], py[i + nx * (j + 1U + (ny + 1U) * k)],
                                        pz[i + nx * (j + ny * k)], pz[i + nx * (j + ny * (k + 1U))]};
          const double net = (f[1] - f[0]) + (f[3] - f[2]) + (f[5] - f[4]);
          double magnitude = 0.0;
          for (const double v : f) magnitude += std::abs(v);
          const double measure = std::abs(net) / std::max({magnitude, b_ref * area_ref, 1.0e-30 * area_ref});
          if (!std::isfinite(measure) || !(measure <= expected.divergence_tolerance)) {
            fail("magnetic IC violates the normative discrete divergence contract (patch " +
                 std::to_string(record.patch_id) + ")");
          }
        }
      }
    }
  }
  return faces;
#endif
}

}  // namespace cosmosim::io

#include "cosmosim/io/mhd_restart_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#include "cosmosim/core/build_config.hpp"

#if COSMOSIM_ENABLE_HDF5
#include <hdf5.h>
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
    if (m_id >= 0) {
      m_closer(m_id);
    }
  }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle(Handle&& other) noexcept : m_id(other.m_id), m_closer(other.m_closer) { other.m_id = -1; }
  Handle& operator=(Handle&&) = delete;
  [[nodiscard]] hid_t get() const noexcept { return m_id; }
  [[nodiscard]] bool valid() const noexcept { return m_id >= 0; }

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

struct IcTable {
  std::vector<std::uint64_t> ids;
  std::vector<std::uint64_t> generations;
  std::vector<std::uint8_t> levels;
  std::vector<std::uint32_t> dims;
  std::vector<double> origins;
  std::vector<double> widths;
  std::array<std::vector<std::uint64_t>, 3> offsets;
  std::uint64_t count = 0U;
};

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

[[nodiscard]] IcTable readIcTable(hid_t group) {
  IcTable table{};
  {
    Handle dataset(H5Dopen2(group, "patch_id", H5P_DEFAULT), H5Dclose);
    if (!dataset.valid()) {
      fail("magnetic IC lacks /state/mhd/patch_id");
    }
    Handle space(H5Dget_space(dataset.get()), H5Sclose);
    hsize_t dims = 0;
    if (H5Sget_simple_extent_ndims(space.get()) != 1) {
      fail("magnetic IC patch_id must be one-dimensional");
    }
    H5Sget_simple_extent_dims(space.get(), &dims, nullptr);
    table.count = dims;
  }
  if (table.count == 0U || table.count > k_mhd_restart_max_patches_per_rank) {
    fail("magnetic IC patch table is empty or exceeds the bounded table size");
  }
  table.ids = readDataset<std::uint64_t>(group, "patch_id", table.count, 1U);
  table.generations = readDataset<std::uint64_t>(group, "geometry_generation", table.count, 1U);
  table.levels = readDataset<std::uint8_t>(group, "refinement_level", table.count, 1U);
  table.dims = readDataset<std::uint32_t>(group, "face_dims_xyz", table.count, 3U);
  table.origins = readDataset<double>(group, "patch_origin_comoving", table.count, 3U);
  table.widths = readDataset<double>(group, "cell_width_comoving", table.count, 3U);
  table.offsets[0] = readDataset<std::uint64_t>(group, "face_offset_x", table.count + 1U, 1U);
  table.offsets[1] = readDataset<std::uint64_t>(group, "face_offset_y", table.count + 1U, 1U);
  table.offsets[2] = readDataset<std::uint64_t>(group, "face_offset_z", table.count + 1U, 1U);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    if (table.offsets[axis][0] != 0U) {
      fail("magnetic IC face offsets must start at zero");
    }
  }
  for (std::uint64_t r = 0; r < table.count; ++r) {
    const std::uint64_t nx = table.dims[3U * r];
    const std::uint64_t ny = table.dims[3U * r + 1U];
    const std::uint64_t nz = table.dims[3U * r + 2U];
    const std::array<std::uint64_t, 3> counts{checkedMul(checkedMul(nx + 1U, ny), nz),
                                              checkedMul(checkedMul(nx, ny + 1U), nz),
                                              checkedMul(checkedMul(nx, ny), nz + 1U)};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      if (table.offsets[axis][r + 1U] != checkedAdd(table.offsets[axis][r], counts[axis])) {
        fail("magnetic IC face offsets are not a monotone exclusive prefix sum");
      }
    }
  }
  return table;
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
  const IcTable table = readIcTable(group.get());
  probe.patch_count = table.count;
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    probe.total_faces = checkedAdd(probe.total_faces, table.offsets[axis][table.count]);
  }
  return probe;
#endif
}

core::MagneticFaceSoa readMhdFaceFluxInitialConditions(const std::string& path,
                                                       const MhdRestartExpectation& expected,
                                                       std::span<const std::uint64_t> wanted_patch_ids) {
#if !COSMOSIM_ENABLE_HDF5
  (void)path;
  (void)expected;
  (void)wanted_patch_ids;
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
  if (!(metadata.scale_factor > 0.0) ||
      std::abs(metadata.scale_factor - expected.scale_factor) >
          expected.scale_factor_relative_tolerance * expected.scale_factor) {
    fail("magnetic IC scale factor does not match the initial cosmological epoch");
  }
  const IcTable table = readIcTable(group.get());
  std::vector<std::pair<std::uint64_t, std::size_t>> index;
  index.reserve(static_cast<std::size_t>(table.count));
  for (std::size_t r = 0; r < table.count; ++r) {
    index.emplace_back(table.ids[r], r);
  }
  std::sort(index.begin(), index.end());
  for (std::size_t r = 1; r < index.size(); ++r) {
    if (index[r].first == index[r - 1U].first) {
      fail("duplicate patch_id in the magnetic IC");
    }
  }
  core::MagneticFaceSoa faces{};
  faces.coefficient_table_sha256 = metadata.coefficient_table_sha256;
  faces.patches.reserve(wanted_patch_ids.size());
  std::array<std::uint64_t, 3> total{};
  std::vector<std::size_t> rows;
  rows.reserve(wanted_patch_ids.size());
  for (const std::uint64_t id : wanted_patch_ids) {
    const auto found = std::lower_bound(index.begin(), index.end(),
                                        std::pair<std::uint64_t, std::size_t>{id, 0U});
    if (found == index.end() || found->first != id) {
      fail("magnetic IC does not provide leaf patch " + std::to_string(id));
    }
    const std::size_t r = found->second;
    rows.push_back(r);
    core::MagneticFacePatchRecord record{};
    record.patch_id = id;
    record.geometry_generation = table.generations[r];
    record.level = table.levels[r];
    record.nx = table.dims[3U * r];
    record.ny = table.dims[3U * r + 1U];
    record.nz = table.dims[3U * r + 2U];
    record.origin_x_comoving = table.origins[3U * r];
    record.origin_y_comoving = table.origins[3U * r + 1U];
    record.origin_z_comoving = table.origins[3U * r + 2U];
    record.cell_width_x_comoving = table.widths[3U * r];
    record.cell_width_y_comoving = table.widths[3U * r + 1U];
    record.cell_width_z_comoving = table.widths[3U * r + 2U];
    record.flux_x_offset = total[0];
    record.flux_y_offset = total[1];
    record.flux_z_offset = total[2];
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      total[axis] = checkedAdd(total[axis], table.offsets[axis][r + 1U] - table.offsets[axis][r]);
    }
    faces.patches.push_back(record);
  }
  faces.face_flux_x_comoving.resize(static_cast<std::size_t>(total[0]));
  faces.face_flux_y_comoving.resize(static_cast<std::size_t>(total[1]));
  faces.face_flux_z_comoving.resize(static_cast<std::size_t>(total[2]));
  const std::array<const char*, 3> names{"face_flux_x_comoving", "face_flux_y_comoving",
                                         "face_flux_z_comoving"};
  for (std::size_t w = 0; w < rows.size(); ++w) {
    const std::size_t r = rows[w];
    const core::MagneticFacePatchRecord& record = faces.patches[w];
    const std::array<double*, 3> destination{
        faces.face_flux_x_comoving.data() + record.flux_x_offset,
        faces.face_flux_y_comoving.data() + record.flux_y_offset,
        faces.face_flux_z_comoving.data() + record.flux_z_offset};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
      readFluxRangeInto(group.get(), names[axis], table.offsets[axis][table.count],
                        table.offsets[axis][r],
                        table.offsets[axis][r + 1U] - table.offsets[axis][r], destination[axis]);
    }
  }
  if (!faces.isConsistent()) {
    fail("imported magnetic IC layout is inconsistent");
  }
  for (const core::MagneticFacePatchRecord& record : faces.patches) {
    const std::uint64_t nx = record.nx;
    const std::uint64_t ny = record.ny;
    const std::uint64_t nz = record.nz;
    const double* px = faces.face_flux_x_comoving.data() + record.flux_x_offset;
    const double* py = faces.face_flux_y_comoving.data() + record.flux_y_offset;
    const double* pz = faces.face_flux_z_comoving.data() + record.flux_z_offset;
    double maximum = 0.0;
    for (std::uint64_t i = 0; i < (nx + 1U) * ny * nz; ++i) maximum = std::max(maximum, std::abs(px[i]));
    for (std::uint64_t i = 0; i < nx * (ny + 1U) * nz; ++i) maximum = std::max(maximum, std::abs(py[i]));
    for (std::uint64_t i = 0; i < nx * ny * (nz + 1U); ++i) maximum = std::max(maximum, std::abs(pz[i]));
    if (!std::isfinite(maximum)) {
      fail("non-finite face flux in the magnetic IC");
    }
    const double area = std::max({record.cell_width_y_comoving * record.cell_width_z_comoving,
                                  record.cell_width_x_comoving * record.cell_width_z_comoving,
                                  record.cell_width_x_comoving * record.cell_width_y_comoving});
    const double normalizer = std::max(maximum, 1.0e-30 * area);
    for (std::uint64_t k = 0; k < nz; ++k) {
      for (std::uint64_t j = 0; j < ny; ++j) {
        for (std::uint64_t i = 0; i < nx; ++i) {
          const double value = px[i + 1U + (nx + 1U) * (j + ny * k)] - px[i + (nx + 1U) * (j + ny * k)] +
              py[i + nx * (j + 1U + (ny + 1U) * k)] - py[i + nx * (j + (ny + 1U) * k)] +
              pz[i + nx * (j + ny * (k + 1U))] - pz[i + nx * (j + ny * k)];
          if (std::abs(value) / normalizer > expected.divergence_tolerance) {
            fail("magnetic IC violates the discrete divergence contract (patch " +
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

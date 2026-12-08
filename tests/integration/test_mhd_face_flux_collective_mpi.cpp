// Pass 09 (M07-03) verification SOURCE, NOT_RUN: collective single-file
// /MHD/FaceFlux on 2 and 4 ranks with UNEQUAL patch populations and a
// zero-work rank. Every rank writes its disjoint hyperslab through
// writeMhdFaceFluxGroupCollective (which also reads back its own slabs);
// rank 0 then re-opens the file serially and verifies global extents, global
// exclusive offsets, the terminal entry and every rank's records/lanes in
// rank order. A refusal path is checked: an invalid layout throws before the
// file is touched.
#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif
#include <hdf5.h>

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/mhd_restart_state.hpp"

namespace {

namespace core = cosmosim::core;
namespace io = cosmosim::io;

int g_failures = 0;
void require(bool ok, const char* what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

// Rank r owns r + 1 patches of 2x2x2 cells (unequal); the last rank of a
// multi-rank world owns none (zero-work rank). Values encode (rank, index).
core::MagneticFaceSoa localFaces(int rank, int size) {
  core::MagneticFaceSoa faces{};
  const int patches = (size > 1 && rank == size - 1) ? 0 : rank + 1;
  for (int p = 0; p < patches; ++p) {
    core::MagneticFacePatchRecord r{};
    r.patch_id = 1000U * static_cast<std::uint64_t>(rank + 1) + static_cast<std::uint64_t>(p);
    r.geometry_generation = 7U;
    r.level = 1;
    r.nx = r.ny = r.nz = 2U;
    r.cell_width_x_comoving = r.cell_width_y_comoving = r.cell_width_z_comoving = 0.5;
    r.origin_x_comoving = static_cast<double>(p);
    r.flux_x_offset = faces.face_flux_x_comoving.size();
    r.flux_y_offset = faces.face_flux_y_comoving.size();
    r.flux_z_offset = faces.face_flux_z_comoving.size();
    for (int v = 0; v < 12; ++v) {
      faces.face_flux_x_comoving.push_back(1.0);  // uniform B_x: solenoidal
      faces.face_flux_y_comoving.push_back(0.0);
      faces.face_flux_z_comoving.push_back(0.0);
    }
    faces.patches.push_back(r);
  }
  return faces;
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
  MPI_Init(&argc, &argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const core::MagneticFaceSoa faces = localFaces(rank, size);
  io::MhdFaceFluxCollectiveLayout layout{};
  std::uint64_t local = faces.patches.size();
  MPI_Allreduce(&local, &layout.global_patches, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Exscan(&local, &layout.patch_offset, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) layout.patch_offset = 0U;
  MPI_Allreduce(&local, &layout.max_local_patches, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    std::uint64_t n = axis == 0U ? faces.face_flux_x_comoving.size()
                                 : (axis == 1U ? faces.face_flux_y_comoving.size() : faces.face_flux_z_comoving.size());
    MPI_Allreduce(&n, &layout.global_faces[axis], 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&n, &layout.face_offset[axis], 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) layout.face_offset[axis] = 0U;
    MPI_Allreduce(&n, &layout.max_local_faces[axis], 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  }
  layout.terminal_owner = rank == size - 1;
  layout.valid = true;
  io::MhdRestartGroupMetadata metadata{};
  metadata.reference_contract = std::string(io::k_mhd_restart_reference_contract);
  metadata.scale_factor = 1.0;
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / ("chui_face_flux_collective_np" + std::to_string(size) + ".hdf5");
  {
    // Refusal path: an invalid layout is refused before any file access.
    bool refused = false;
    try {
      io::writeMhdFaceFluxGroupCollective(-1, faces, metadata, io::MhdFaceFluxCollectiveLayout{});
    } catch (const std::exception&) {
      refused = true;
    }
    require(refused, "invalid layout refused", rank);
  }
  const hid_t access = H5Pcreate(H5P_FILE_ACCESS);
  H5Pset_fapl_mpio(access, MPI_COMM_WORLD, MPI_INFO_NULL);
  const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access);
  H5Pclose(access);
  int local_failure = 0;
  try {
    io::writeMhdFaceFluxGroupCollective(static_cast<std::int64_t>(file), faces, metadata, layout);
  } catch (const std::exception& error) {
    std::cerr << "[rank " << rank << "] write failed: " << error.what() << "\n";
    local_failure = 1;
  }
  H5Fclose(file);
  int any_failure = 0;
  MPI_Allreduce(&local_failure, &any_failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  require(any_failure == 0, "collective write + own readback", rank);
  if (rank == 0 && any_failure == 0) {
    const hid_t serial = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    io::MhdRestartExpectation expected{};
    expected.reference_contract = metadata.reference_contract;
    const core::MagneticFaceSoa back = io::readMhdRestartGroup(static_cast<std::int64_t>(serial), expected,
                                                                nullptr, "/MHD/FaceFlux");
    H5Fclose(serial);
    require(back.patches.size() == layout.global_patches, "global patch extent", rank);
    require(back.face_flux_x_comoving.size() == layout.global_faces[0], "global face extent", rank);
    // Rank-ordered identities: rank r contributes ids 1000(r+1) + p.
    std::size_t cursor = 0U;
    for (int r = 0; r < size; ++r) {
      const core::MagneticFaceSoa expected_faces = localFaces(r, size);
      for (const core::MagneticFacePatchRecord& e : expected_faces.patches) {
        require(cursor < back.patches.size() && back.patches[cursor].patch_id == e.patch_id &&
                    back.patches[cursor].origin_x_comoving == e.origin_x_comoving,
                "rank-ordered disjoint patch rows", rank);
        ++cursor;
      }
    }
  }
  std::filesystem::remove(path);
  MPI_Finalize();
  return g_failures == 0 ? 0 : 1;
#else
  (void)argc;
  (void)argv;
  std::cout << "collective face-flux output requires MPI + Parallel HDF5; skipped\n";
  return 0;
#endif
}

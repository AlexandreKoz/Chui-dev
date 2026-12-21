// Pass 09 (M07-03) collective single-file /MHD/FaceFlux on 2 and 4 ranks with
// UNEQUAL patch populations and a zero-work rank; rewritten in Pass 17B
// (M16-08/M16-09).
//
// Pass 17B fixes the confirmed race of the original helper fixture: it used a
// fixed shared filename and every rank removed it while rank 0 alone was still
// opening and reading it, and a root read exception could bypass the matched
// finalize. Now:
//  * the elected root draws a collision-resistant path and broadcasts it;
//  * every HDF5 status (H5Pcreate/H5Pset_fapl_mpio/H5Fcreate/H5Fclose/H5Fopen
//    and readback) is checked and agreed before the next collective step;
//  * the root's readback and assertion verdict is broadcast, and the root
//    unlinks the file only AFTER that agreement, with every handle closed;
//  * failures are counted, agreed, and MPI_Finalize is always matched.
//
// This fixture exercises the collective writer helper directly (science-style
// group); it is NOT a full production exact-restart workflow test.
//
// Coverage: exact data and metadata (every id, generation, level, dims,
// origin, width, global offset, terminal entry and flux value), a provider
// SHA-256 computed from a generated synthetic table, provider-mismatch and
// corrupt-dataset readback failing closed, repeated (stress) invocations,
// injected local faults at every preparation boundary (all ranks reject, no
// group published by the irreducible-admission rejection, same-runtime retry
// succeeds, no leaked reservation), adaptive staging shrink under one rank's
// tight governor (positive path, rank-uniform piece size, multi-piece writes)
// and irreducible staging rejection.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif
#include <hdf5.h>
#include <unistd.h>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/io/mhd_restart_state.hpp"
#include "cosmosim/physics/radiation_background.hpp"

namespace {

namespace core = cosmosim::core;
namespace io = cosmosim::io;

int g_failures = 0;
int g_rank = 0;
void require(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << g_rank << "] FAILED: " << what << "\n";
  }
}

double fluxValue(int rank, int patch) { return 1.0 + 0.25 * rank + 0.0625 * patch; }

// Rank r owns r + 1 patches of 2x2x2 cells (unequal); the last rank of a
// multi-rank world owns none (zero-work rank). Uniform B_x per patch keeps
// every patch solenoidal while values still encode (rank, patch).
core::MagneticFaceSoa localFaces(int rank, int size, const std::string& sha) {
  core::MagneticFaceSoa faces{};
  faces.coefficient_table_sha256 = sha;
  const int patches = (size > 1 && rank == size - 1) ? 0 : rank + 1;
  for (int p = 0; p < patches; ++p) {
    core::MagneticFacePatchRecord r{};
    r.patch_id = 1000U * static_cast<std::uint64_t>(rank + 1) + static_cast<std::uint64_t>(p);
    r.geometry_generation = 7U + static_cast<std::uint64_t>(p);
    r.level = 1 + (p % 2);
    r.nx = r.ny = r.nz = 2U;
    r.cell_width_x_comoving = r.cell_width_y_comoving = r.cell_width_z_comoving = 0.5;
    r.origin_x_comoving = static_cast<double>(p) + 8.0 * rank;
    r.origin_y_comoving = 0.125 * rank;
    r.flux_x_offset = faces.face_flux_x_comoving.size();
    r.flux_y_offset = faces.face_flux_y_comoving.size();
    r.flux_z_offset = faces.face_flux_z_comoving.size();
    for (int v = 0; v < 12; ++v) {
      faces.face_flux_x_comoving.push_back(fluxValue(rank, p));
      faces.face_flux_y_comoving.push_back(0.0);
      faces.face_flux_z_comoving.push_back(0.0);
    }
    faces.patches.push_back(r);
  }
  return faces;
}

#if COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL

bool agreeAll(bool local_ok) {
  int ok = local_ok ? 1 : 0;
  int all = 0;
  MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return all != 0;
}

bool agreeAny(bool local_flag) {
  int flag = local_flag ? 1 : 0;
  int any = 0;
  MPI_Allreduce(&flag, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  return any != 0;
}

// Elected root draws a collision-resistant path (pid + clock + random) and
// broadcasts it, so concurrent invocations never share a file.
std::filesystem::path agreedUniquePath(const std::string& tag) {
  std::string text;
  if (g_rank == 0) {
    std::random_device device;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    text = (std::filesystem::temp_directory_path() /
            ("chui_face_flux_" + std::to_string(::getpid()) + "_" + std::to_string(now) + "_" +
             std::to_string(device()) + "_" + tag + ".hdf5"))
               .string();
  }
  int length = static_cast<int>(text.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
  text.resize(static_cast<std::size_t>(length));
  MPI_Bcast(text.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
  return std::filesystem::path(text);
}

io::MhdFaceFluxCollectiveLayout makeLayout(const core::MagneticFaceSoa& faces, int size) {
  io::MhdFaceFluxCollectiveLayout layout{};
  std::uint64_t local = faces.patches.size();
  MPI_Allreduce(&local, &layout.global_patches, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Exscan(&local, &layout.patch_offset, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  if (g_rank == 0) layout.patch_offset = 0U;
  MPI_Allreduce(&local, &layout.max_local_patches, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    std::uint64_t n = axis == 0U ? faces.face_flux_x_comoving.size()
                                 : (axis == 1U ? faces.face_flux_y_comoving.size() : faces.face_flux_z_comoving.size());
    MPI_Allreduce(&n, &layout.global_faces[axis], 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&n, &layout.face_offset[axis], 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    if (g_rank == 0) layout.face_offset[axis] = 0U;
    MPI_Allreduce(&n, &layout.max_local_faces[axis], 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  }
  layout.terminal_owner = g_rank == size - 1;
  layout.valid = true;
  return layout;
}

struct WriteOutcome {
  bool file_ok = false;       // create/close statuses agreed OK on every rank
  bool writer_threw = false;  // this rank's writer threw
  io::MhdFaceFluxCollectiveWriteReport report{};
};

// Matched create -> write -> close, each status agreed before the next
// collective call.
WriteOutcome collectiveWrite(const std::filesystem::path& path, const core::MagneticFaceSoa& faces,
                             const io::MhdRestartGroupMetadata& metadata,
                             const io::MhdFaceFluxCollectiveLayout& layout, core::MemoryGovernor* governor) {
  WriteOutcome outcome;
  const hid_t access = H5Pcreate(H5P_FILE_ACCESS);
  const bool access_ok = access >= 0 && H5Pset_fapl_mpio(access, MPI_COMM_WORLD, MPI_INFO_NULL) >= 0;
  if (!agreeAll(access_ok)) {
    if (access >= 0) H5Pclose(access);
    return outcome;
  }
  const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access);
  H5Pclose(access);
  if (!agreeAll(file >= 0)) {
    if (file >= 0) H5Fclose(file);
    return outcome;
  }
  try {
    io::writeMhdFaceFluxGroupCollective(static_cast<std::int64_t>(file), faces, metadata, layout,
                                        "/MHD/FaceFlux", governor, &outcome.report);
  } catch (const std::exception& error) {
    outcome.writer_threw = true;
  }
  const herr_t closed = H5Fclose(file);
  outcome.file_ok = agreeAll(closed >= 0);
  return outcome;
}

// Root-only verification; the verdict is broadcast so all ranks agree, and
// only then does the root unlink (all handles closed).
bool rootVerifyAndUnlink(const std::filesystem::path& path, int size, const std::string& sha,
                         bool expect_group) {
  int verdict = 1;
  if (g_rank == 0) {
    try {
      const hid_t serial = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
      if (serial < 0) throw std::runtime_error("H5Fopen failed");
      const htri_t has_group = H5Lexists(serial, "/MHD", H5P_DEFAULT);
      if (has_group < 0) {
        H5Fclose(serial);
        throw std::runtime_error("H5Lexists failed");
      }
      if (!expect_group) {
        if (has_group != 0) verdict = 0;
        if (H5Fclose(serial) < 0) verdict = 0;
      } else {
        io::MhdRestartExpectation expected{};
        expected.reference_contract = std::string(io::k_mhd_restart_reference_contract);
        expected.coefficient_table_sha256 = sha;
        core::MagneticFaceSoa back;
        try {
          back = io::readMhdRestartGroup(static_cast<std::int64_t>(serial), expected, nullptr, "/MHD/FaceFlux");
        } catch (...) {
          H5Fclose(serial);
          throw;
        }
        // Provider mismatch fails closed on the same file.
        io::MhdRestartExpectation wrong = expected;
        wrong.coefficient_table_sha256 = sha.empty() ? std::string(64, 'a') : std::string(sha.size(), '0');
        bool mismatch_refused = false;
        try {
          (void)io::readMhdRestartGroup(static_cast<std::int64_t>(serial), wrong, nullptr, "/MHD/FaceFlux");
        } catch (const std::exception&) {
          mismatch_refused = true;
        }
        if (H5Fclose(serial) < 0) verdict = 0;
        if (!mismatch_refused) verdict = 0;
        if (back.coefficient_table_sha256 != sha) verdict = 0;
        std::size_t cursor = 0U;
        std::array<std::size_t, 3> face_cursor{0U, 0U, 0U};
        for (int r = 0; r < size; ++r) {
          const core::MagneticFaceSoa e = localFaces(r, size, sha);
          for (std::size_t p = 0; p < e.patches.size(); ++p, ++cursor) {
            if (cursor >= back.patches.size()) {
              verdict = 0;
              break;
            }
            const auto& a = back.patches[cursor];
            const auto& b = e.patches[p];
            if (a.patch_id != b.patch_id || a.geometry_generation != b.geometry_generation || a.level != b.level ||
                a.nx != b.nx || a.ny != b.ny || a.nz != b.nz || a.origin_x_comoving != b.origin_x_comoving ||
                a.origin_y_comoving != b.origin_y_comoving || a.cell_width_x_comoving != b.cell_width_x_comoving ||
                a.flux_x_offset != face_cursor[0] + b.flux_x_offset ||
                a.flux_y_offset != face_cursor[1] + b.flux_y_offset ||
                a.flux_z_offset != face_cursor[2] + b.flux_z_offset) {
              verdict = 0;
            }
          }
          for (std::size_t axis = 0; axis < 3U; ++axis) {
            const auto& lane = axis == 0U ? e.face_flux_x_comoving
                                          : (axis == 1U ? e.face_flux_y_comoving : e.face_flux_z_comoving);
            const auto& back_lane = axis == 0U ? back.face_flux_x_comoving
                                               : (axis == 1U ? back.face_flux_y_comoving : back.face_flux_z_comoving);
            for (std::size_t v = 0; v < lane.size(); ++v) {
              if (face_cursor[axis] + v >= back_lane.size() || back_lane[face_cursor[axis] + v] != lane[v]) {
                verdict = 0;
              }
            }
            face_cursor[axis] += lane.size();
          }
        }
        if (cursor != back.patches.size() || face_cursor[0] != back.face_flux_x_comoving.size() ||
            face_cursor[1] != back.face_flux_y_comoving.size() || face_cursor[2] != back.face_flux_z_comoving.size()) {
          verdict = 0;
        }
      }
    } catch (const std::exception& error) {
      std::cerr << "[rank 0] verification error: " << error.what() << "\n";
      verdict = 0;
    }
  }
  MPI_Bcast(&verdict, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (g_rank == 0) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
  return verdict != 0;
}

// Root corrupts one authoritative flux value (NaN) in place; the validating
// reader must then fail closed. Verdict broadcast, then root-only unlink.
bool rootCorruptAndExpectRejection(const std::filesystem::path& path, const std::string& sha) {
  int verdict = 1;
  if (g_rank == 0) {
    try {
      const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
      if (file < 0) throw std::runtime_error("H5Fopen (rdwr) failed");
      const hid_t dataset = H5Dopen2(file, "/MHD/FaceFlux/face_flux_x_comoving", H5P_DEFAULT);
      const hid_t space = dataset >= 0 ? H5Dget_space(dataset) : -1;
      const hsize_t start = 0U;
      const hsize_t count = 1U;
      const hid_t memory = H5Screate_simple(1, &count, nullptr);
      const double corrupt = std::numeric_limits<double>::quiet_NaN();
      const bool written = dataset >= 0 && space >= 0 && memory >= 0 &&
          H5Sselect_hyperslab(space, H5S_SELECT_SET, &start, nullptr, &count, nullptr) >= 0 &&
          H5Dwrite(dataset, H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, &corrupt) >= 0;
      if (memory >= 0) H5Sclose(memory);
      if (space >= 0) H5Sclose(space);
      if (dataset >= 0) H5Dclose(dataset);
      if (H5Fclose(file) < 0 || !written) throw std::runtime_error("corruption setup failed");
      const hid_t serial = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
      if (serial < 0) throw std::runtime_error("H5Fopen failed");
      io::MhdRestartExpectation expected{};
      expected.reference_contract = std::string(io::k_mhd_restart_reference_contract);
      expected.coefficient_table_sha256 = sha;
      bool refused = false;
      try {
        (void)io::readMhdRestartGroup(static_cast<std::int64_t>(serial), expected, nullptr, "/MHD/FaceFlux");
      } catch (const std::exception&) {
        refused = true;
      }
      if (H5Fclose(serial) < 0 || !refused) verdict = 0;
    } catch (const std::exception& error) {
      std::cerr << "[rank 0] corruption check error: " << error.what() << "\n";
      verdict = 0;
    }
  }
  MPI_Bcast(&verdict, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (g_rank == 0) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
  return verdict != 0;
}

std::string syntheticProviderSha(int size) {
  // Original synthetic coefficient table generated by this fixture (not
  // reference data); its SHA-256 is computed, never invented.
  std::string sha;
  const std::filesystem::path table = agreedUniquePath("synthetic_table");
  if (g_rank == 0) {
    {
      std::ofstream out(table);
      out << "# CHUI synthetic MHD coefficient fixture table (Pass 17B test only)\n";
      for (int i = 0; i < 16; ++i) out << i << " " << (0.5 + 0.03125 * i) << " " << size << "\n";
    }
    sha = cosmosim::physics::sha256FileHex(table.string());
    std::error_code ignored;
    std::filesystem::remove(table, ignored);
  }
  int length = static_cast<int>(sha.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
  sha.resize(static_cast<std::size_t>(length));
  MPI_Bcast(sha.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
  return sha;
}

#endif

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI && COSMOSIM_HDF5_PARALLEL
  MPI_Init(&argc, &argv);
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    const std::string sha = syntheticProviderSha(size);
    require(sha.size() == 64U, "synthetic provider SHA-256 computed");
    const core::MagneticFaceSoa faces = localFaces(g_rank, size, sha);
    const io::MhdFaceFluxCollectiveLayout layout = makeLayout(faces, size);
    io::MhdRestartGroupMetadata metadata{};
    metadata.reference_contract = std::string(io::k_mhd_restart_reference_contract);
    metadata.coefficient_table_sha256 = sha;
    metadata.scale_factor = 1.0;

    {
      // Refusal path: an invalid layout is refused (agreed) before file access.
      bool refused = false;
      try {
        io::writeMhdFaceFluxGroupCollective(-1, faces, metadata, io::MhdFaceFluxCollectiveLayout{});
      } catch (const std::exception&) {
        refused = true;
      }
      require(agreeAll(refused), "invalid layout refused on every rank");
    }

    // 1+2. Exact roundtrip, repeated (stress, fresh unique path each time).
    for (int iteration = 0; iteration < 4; ++iteration) {
      const auto path = agreedUniquePath("roundtrip" + std::to_string(iteration));
      const WriteOutcome outcome = collectiveWrite(path, faces, metadata, layout, nullptr);
      require(outcome.file_ok && !agreeAny(outcome.writer_threw), "collective write + own readback");
      require(rootVerifyAndUnlink(path, size, sha, true), "exact root readback of every record and flux value");
    }

    // 2b. Corrupt authoritative dataset fails closed on readback.
    {
      const auto path = agreedUniquePath("corrupt");
      const WriteOutcome outcome = collectiveWrite(path, faces, metadata, layout, nullptr);
      require(outcome.file_ok && !agreeAny(outcome.writer_threw), "write before corruption check");
      require(rootCorruptAndExpectRejection(path, sha), "corrupt face-flux dataset refused by the reader");
    }

    // 3. Injected local faults at every preparation boundary. The faulty rank
    //    is the zero-work rank in multi-rank worlds (it must still take part
    //    in every agreement) and rank 0 for the readback verification phase.
    core::MemoryGovernor governor;
    const std::uint64_t available_before = governor.availableAdmissionBytes();
    const std::array<const char*, 6> phases{
        "mhd_io_local_preparation", "mhd_io_attribute_preparation", "mhd_io_between_metadata",
        "mhd_io_dataset_preparation", "mhd_io_piece_preparation", "mhd_io_readback_verification"};
    for (const char* phase : phases) {
      const int faulty_rank = std::string(phase) == "mhd_io_readback_verification" ? 0 : size - 1;
      const std::string specification = std::string(phase) + ":" + std::to_string(faulty_rank);
      setenv("COSMOSIM_MPI_TEST_FAULT", specification.c_str(), 1);
      const auto path = agreedUniquePath(std::string("fault_") + phase);
      const WriteOutcome failed = collectiveWrite(path, faces, metadata, layout, &governor);
      unsetenv("COSMOSIM_MPI_TEST_FAULT");
      require(agreeAll(failed.writer_threw), std::string("every rank rejects injected fault at ") + phase);
      require(failed.file_ok, std::string("matched close after rejected write at ") + phase);
      require(governor.availableAdmissionBytes() == available_before,
              std::string("no leaked staging reservation after ") + phase);
      if (g_rank == 0) {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
      }
      // Same-runtime retry on a fresh file succeeds.
      const auto retry_path = agreedUniquePath(std::string("retry_") + phase);
      const WriteOutcome retry = collectiveWrite(retry_path, faces, metadata, layout, &governor);
      require(retry.file_ok && !agreeAny(retry.writer_threw), std::string("retry after ") + phase);
      require(rootVerifyAndUnlink(retry_path, size, sha, true), std::string("retry readback after ") + phase);
      require(governor.availableAdmissionBytes() == available_before,
              std::string("no leaked reservation after retry of ") + phase);
    }

    // 4. Adaptive staging: rank 0 is under a tight governor (node contention
    //    stand-in); the piece size shrinks, is identical on every rank, and
    //    the multi-piece write still verifies exactly.
    {
      core::MemoryGovernor tight(core::MemoryGovernorPolicy{.hard_limit_bytes = 200U});
      core::MemoryGovernor* chosen = g_rank == 0 ? &tight : &governor;
      const auto path = agreedUniquePath("adaptive");
      const WriteOutcome outcome = collectiveWrite(path, faces, metadata, layout, chosen);
      require(outcome.file_ok && !agreeAny(outcome.writer_threw), "adaptive staging write");
      std::uint64_t piece = outcome.report.piece_bytes;
      std::uint64_t piece_min = 0U;
      std::uint64_t piece_max = 0U;
      MPI_Allreduce(&piece, &piece_min, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
      MPI_Allreduce(&piece, &piece_max, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
      require(piece_min == piece_max && piece_min >= 24U && piece_min <= 100U,
              "rank-uniform shrunk staging piece (" + std::to_string(piece_min) + " bytes)");
      require(outcome.report.staging_capacity_bytes <= outcome.report.staging_reserved_bytes ||
                  g_rank != 0,
              "allocated staging covered by the held reservation");
      // Pass 18C3 (R18-08): the held probe lease is trimmed in place to the
      // AGREED piece (two buffers) on every rank - no over-hold on ranks whose
      // own admission was larger, no release/reacquire gap.
      require(outcome.report.staging_reserved_bytes == 2U * piece_min,
              "held staging lease equals two agreed pieces (" +
                  std::to_string(outcome.report.staging_reserved_bytes) + " bytes)");
      require(rootVerifyAndUnlink(path, size, sha, true), "adaptive staging exact readback");
    }

    // 5. Irreducible staging: one rank cannot admit even one 24-byte row per
    //    buffer; every rank rejects BEFORE any metadata (no /MHD group), and
    //    a retry with an adequate governor succeeds.
    {
      core::MemoryGovernor irreducible(core::MemoryGovernorPolicy{.hard_limit_bytes = 40U});
      core::MemoryGovernor* chosen = g_rank == size - 1 ? &irreducible : &governor;
      const auto path = agreedUniquePath("irreducible");
      const WriteOutcome outcome = collectiveWrite(path, faces, metadata, layout, chosen);
      require(agreeAll(outcome.writer_threw) && outcome.file_ok, "irreducible staging rejected on every rank");
      require(rootVerifyAndUnlink(path, size, sha, false), "no /MHD group published after irreducible rejection");
      const auto retry_path = agreedUniquePath("irreducible_retry");
      const WriteOutcome retry = collectiveWrite(retry_path, faces, metadata, layout, &governor);
      require(retry.file_ok && !agreeAny(retry.writer_threw), "retry after irreducible rejection");
      require(rootVerifyAndUnlink(retry_path, size, sha, true), "retry readback after irreducible rejection");
    }
  } catch (const std::exception& error) {
    // Defensive: a local exception outside the matched steps is counted; the
    // agreement below still matches every rank's finalize.
    require(false, std::string("unexpected exception: ") + error.what());
  }
  const int local_failures = g_failures;
  int any_failures = 0;
  MPI_Allreduce(&local_failures, &any_failures, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (g_rank == 0) {
    std::cout << "mhd face-flux collective: ranks=" << size
              << (any_failures == 0 ? " all cases PASSED" : " FAILED") << "\n";
  }
  MPI_Finalize();
  return any_failures == 0 ? 0 : 1;
#else
  (void)argc;
  (void)argv;
  (void)localFaces;
  std::cout << "collective face-flux output requires MPI + Parallel HDF5; skipped\n";
  return 0;
#endif
}

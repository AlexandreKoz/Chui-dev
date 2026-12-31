// B2 (MHD-C20-04): the runtime's snapshot readback must reject a science file
// whose magnetic output differs from the live state. One 16^3 leaf per rank on
// a periodic slab (at most three: with four ranks one has no gas), face flux
// output on. A clean file verifies; a changed MagneticField, MagneticPressure,
// face flux, face offset or unit attribute is rejected. A second pass splits one
// patch on the last rank with gas, and changes the last row (a fine value) too.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#if COSMOSIM_ENABLE_MPI && COSMOSIM_ENABLE_HDF5 && COSMOSIM_HDF5_PARALLEL
#include <hdf5.h>

#include "support/mhd_composition_fixture.hpp"
#include "support/mpi_test_workspace.hpp"
#include "cosmosim/amr/amr_production_regrid.hpp"
#include "cosmosim/core/provenance.hpp"
#include "cosmosim/core/time_integration.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"
#include "workflows/internal/mhd_runtime_bridge.hpp"

namespace {

using namespace mhd_composition_fixture;
namespace io = cosmosim::io;
namespace parallel = cosmosim::parallel;
namespace wi = cosmosim::workflows::internal;

// Adds one to the first element of a dataset, or to the first element of its
// last row (on a refined state, a value of the split patch).
void tamperDataset(const std::filesystem::path& path, const char* name, bool last_row = false) {
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t set = H5Dopen2(file, name, H5P_DEFAULT);
  CHUI_REQUIRE(set >= 0);
  const hid_t space = H5Dget_space(set);
  hsize_t start[2] = {0U, 0U};
  hsize_t count[2] = {1U, 1U};
  if (last_row) {
    hsize_t dims[2] = {0U, 0U};
    CHUI_REQUIRE(H5Sget_simple_extent_dims(space, dims, nullptr) >= 1 && dims[0] > 0U);
    start[0] = dims[0] - 1U;
  }
  CHUI_REQUIRE(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, count, nullptr) >= 0);
  const hsize_t one = 1U;
  const hid_t memory = H5Screate_simple(1, &one, nullptr);
  double value = 0.0;
  CHUI_REQUIRE(H5Dread(set, H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, &value) >= 0);
  value += 1.0;
  CHUI_REQUIRE(H5Dwrite(set, H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, &value) >= 0);
  H5Sclose(memory);
  H5Sclose(space);
  H5Dclose(set);
  H5Fclose(file);
}

void tamperUnit(const std::filesystem::path& path) {
  const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t set = H5Dopen2(file, "/PartType0/MagneticField", H5P_DEFAULT);
  CHUI_REQUIRE(set >= 0);
  CHUI_REQUIRE(H5Adelete(set, "MagneticUnit") >= 0);
  writeAttribute(set, "MagneticUnit", "Gauss");
  H5Dclose(set);
  H5Fclose(file);
}

int run(const parallel::MpiContext& mpi, bool refined) {
  auto workspace = cosmosim::test_support::createMpiSharedWorkspace(
      "chui_b2_snapshot_readback_np" + std::to_string(mpi.worldSize()) + (refined ? "_refined" : ""));
  const TableSpec table = writeTable(core::UnitSystem{}, 1.0e-2,
                                     "chui_b2_readback_np" + std::to_string(mpi.worldSize()) + (refined ? "_refined" : "") + "_rank" +
                                         std::to_string(mpi.worldRank()));
  core::FrozenConfig frozen = makeConfig(Backend::kFixedHybrid, Provider::kConstant, table.path,
                                         table.eta_ref_cgs);
  core::SimulationConfig config = frozen.config;
  config.mhd.io.output_face_flux = true;

  const int leaves = std::min(mpi.worldSize(), 3);
  const int me = mpi.worldRank();
  core::SimulationState state;
  if (me < leaves) {
    state = makeState(config, CompositionPattern::kContact, static_cast<std::uint32_t>(me),
                      static_cast<std::uint32_t>(me));
  } else {
    // A rank without gas still carries the run's composition layout.
    ph::enableGasComposition(state, ph::CompositionLayout::make(ph::compositionLayoutRequestFromConfig(config.physics)),
                             {});
  }
  if (refined && me == leaves - 1) {
    // Only the last leaf splits: its cell IDs are the highest, so the new ones
    // collide with no other rank's.
    core::MemoryGovernor regrid_governor;
    regrid_governor.setBaselineOwnedBytes(
        core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state)));
    cosmosim::amr::ProductionAmrHydroOptions options;
    options.regrid_memory_governor = &regrid_governor;
    const std::size_t coarse_cells = state.cells.size();
    (void)cosmosim::amr::refineProductionPatchInSimulationState(
        state, cosmosim::amr::patchDescriptorFromStateRow(state, 0U), options);
    CHUI_REQUIRE(state.cells.size() > coarse_cells);
  }
  const core::UnitSystem units{};
  const wi::MhdDomainSpec domain{{0.0, 0.0, 0.0}, {static_cast<double>(leaves), 1.0, 1.0},
                                 core::BoundaryCondition::kPeriodic};
  wi::MhdRuntimeBridge bridge(config, mpi, nullptr, units);
  core::IntegratorState integrator{};
  bridge.ensureMagneticState(state, integrator, domain, /*allow_seed=*/true);
  state.metadata.scale_factor = 1.0;

  io::SnapshotWritePayload payload;
  payload.state = &state;
  payload.config = &config;
  payload.normalized_config_text = frozen.normalized_text;
  payload.provenance = core::makeProvenanceRecord("b2_readback_config", "b2_readback_sha", 0,
                                                  frozen.normalized_text);
  payload.set_member.generation_id = "b2_readback";
  payload.set_member.global_part_count[0] = mpi.allreduceSumUint64(state.cells.size());
  payload.set_member.has_global_part_count = true;
  payload.set_member.num_files_per_snapshot = 1U;
  payload.collective_single_file = true;
  payload.collective_file_row_offset[0] = mpi.exclusiveScanSumUint64(state.cells.size());
  payload.mhd_diagnostics_global = true;
  payload.mhd_coefficient_table_sha256 = state.magnetic_faces.coefficient_table_sha256;

  auto& layout = payload.mhd_face_flux_layout;
  const auto& faces = state.magnetic_faces;
  const std::array<std::uint64_t, 3> local_faces{faces.face_flux_x_comoving.size(),
                                                 faces.face_flux_y_comoving.size(),
                                                 faces.face_flux_z_comoving.size()};
  layout.valid = true;
  layout.global_patches = mpi.allreduceSumUint64(faces.patches.size());
  layout.patch_offset = mpi.exclusiveScanSumUint64(faces.patches.size());
  layout.max_local_patches = mpi.allreduceMaxUint64(faces.patches.size());
  for (std::size_t axis = 0; axis < 3U; ++axis) {
    layout.global_faces[axis] = mpi.allreduceSumUint64(local_faces[axis]);
    layout.face_offset[axis] = mpi.exclusiveScanSumUint64(local_faces[axis]);
    layout.max_local_faces[axis] = mpi.allreduceMaxUint64(local_faces[axis]);
  }
  layout.terminal_owner = me == mpi.worldSize() - 1;

  io::SnapshotIoPolicy policy;
  policy.caller_managed_publication = true;
  const std::filesystem::path path = workspace.root() / "snap.hdf5";

  int failures = 0;
  const auto check = [&](const std::string& label, const char* dataset, bool unit, bool last_row = false) {
    io::writeScienceSnapshotHdf5(path, payload, policy);
    MPI_Barrier(MPI_COMM_WORLD);
    if (me == 0 && dataset != nullptr) tamperDataset(path, dataset, last_row);
    if (me == 0 && unit) tamperUnit(path);
    MPI_Barrier(MPI_COMM_WORLD);
    std::string message;
    try {
      io::verifySingleFileScienceSnapshotPartitionHdf5(path, payload, policy);
    } catch (const std::exception& error) {
      message = error.what();
    }
    const bool rejected = mpi.allreduceMaxUint64(message.empty() ? 0U : 1U) != 0U;
    const bool expected = dataset != nullptr || unit;
    if (rejected != expected) ++failures;
    if (me == 0) {
      std::printf("  %s: %s%s %s\n", label.c_str(), rejected ? "rejected " : "accepted",
                  message.c_str(), rejected == expected ? "(ok)" : "(FAIL)");
    }
    MPI_Barrier(MPI_COMM_WORLD);
  };
  check("clean", nullptr, false);
  check("MagneticField", "/PartType0/MagneticField", false);
  check("MagneticPressure", "/PartType0/MagneticPressure", false);
  check("face flux", "/MHD/FaceFlux/face_flux_y_comoving", false);
  check("face offset", "/MHD/FaceFlux/face_offset_x", false);
  check("unit attribute", nullptr, true);
  if (refined) {
    check("fine MagneticField", "/PartType0/MagneticField", false, true);
    check("fine face flux", "/MHD/FaceFlux/face_flux_y_comoving", false, true);
  }
  // Member files (the sharded layout): each rank verifies its own, under the
  // same function the runtime calls for them.
  io::SnapshotWritePayload member = payload;
  member.collective_single_file = false;
  member.collective_file_row_offset[0] = 0U;
  member.mhd_diagnostics_global = false;
  member.set_member.has_global_part_count = false;
  member.set_member.global_part_count = {};
  const std::filesystem::path member_path = workspace.root() / ("member." + std::to_string(me) + ".hdf5");
  const auto memberRejects = [&](const char* dataset) {
    io::writeScienceSnapshotHdf5(member_path, member);
    if (dataset != nullptr && me < leaves) tamperDataset(member_path, dataset, refined);
    try {
      io::verifyScienceSnapshotMagneticOutputHdf5(member_path, member);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  for (const char* dataset : {static_cast<const char*>(nullptr), "/PartType0/MagneticField",
                              "/MHD/FaceFlux/face_flux_z_comoving"}) {
    const bool rejected = memberRejects(dataset);
    if (rejected != (dataset != nullptr && me < leaves)) {
      ++failures;
      std::fprintf(stderr, "rank %d member %s: %s (FAIL)\n", me, dataset == nullptr ? "clean" : dataset,
                   rejected ? "rejected" : "accepted");
    }
  }
  // A14: the readback chunk buffers shrink under memory pressure, like the
  // other output buffers. 1 KiB is far below the 256 KiB of a full chunk, so
  // the columns are read in several pieces and tampering is still found.
  for (const char* dataset : {static_cast<const char*>(nullptr), "/PartType0/MagneticField",
                              "/MHD/FaceFlux/face_flux_z_comoving"}) {
    io::writeScienceSnapshotHdf5(member_path, member);
    if (dataset != nullptr && me < leaves) tamperDataset(member_path, dataset);
    core::MemoryGovernor governor{core::MemoryGovernorPolicy{.hard_limit_bytes = 1024U}};
    io::SnapshotWritePayload tight = member;
    tight.memory_governor = &governor;
    std::string message;
    try {
      io::verifyScienceSnapshotMagneticOutputHdf5(member_path, tight);
    } catch (const std::exception& error) {
      message = error.what();
    }
    const bool expected = dataset != nullptr && me < leaves;
    const bool found = message.find("readback mismatch") != std::string::npos;
    const auto snapshot = governor.snapshot();
    if (found != expected || (!expected && !message.empty()) || snapshot.reserved_bytes != 0U ||
        snapshot.committed_bytes != 0U) {
      ++failures;
      std::fprintf(stderr, "rank %d tight member %s: '%s' (FAIL)\n", me, dataset == nullptr ? "clean" : dataset,
                   message.c_str());
    }
    MPI_Barrier(MPI_COMM_WORLD);
  }
  failures = static_cast<int>(mpi.allreduceSumUint64(static_cast<std::uint64_t>(failures)));
  std::filesystem::remove(table.path);
  if (me == 0 && failures == 0) std::printf("test_mhd_snapshot_readback_mpi: PASS\n");
  return failures == 0 ? 0 : 1;
}

}  // namespace
#endif

int main(int argc, char** argv) {
  int status = 77;
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#if COSMOSIM_ENABLE_HDF5 && COSMOSIM_HDF5_PARALLEL
  try {
    const cosmosim::parallel::MpiContext mpi;
    status = run(mpi, false);
    if (status == 0) status = run(mpi, true);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "test_mhd_snapshot_readback_mpi: %s\n", error.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
#endif
  MPI_Finalize();
#else
  (void)argc;
  (void)argv;
#endif
  return status;
}

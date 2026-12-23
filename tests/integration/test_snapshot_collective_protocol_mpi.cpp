// Pass 18C3 (R18-07/R18-08, M16-08/M16-09): production collective
// Parallel-HDF5 science-snapshot writer protocol fixture.
//
// Exercises the PRODUCTION writer entry (io::writeScienceSnapshotHdf5 with
// collective_single_file=true, the path output_restart_runtime drives) - not
// the face-flux helper, which has its own fixture
// (integration_mhd_face_flux_collective_mpi_*). Covered:
//   1. uneven ownership with an empty last rank; root readback of the file;
//      file-global CHUI metric attributes compared against an exact serial
//      reference of the same global rows (SUM of disjoint bytes, MAX of
//      per-rank staging peaks, per-rank chunk-write SUM);
//   2. one-rank local fault injection (rank 0 and the empty last rank) at
//      every reachable prepare/agree point: every rank throws a NON-terminal
//      error, no lease is left held, nothing is published, and a same-runtime
//      retry succeeds and verifies;
//   3. a cross-rank metadata mismatch refused at preflight on every rank;
//   4. governed adaptive staging below the fixed chunk (rows halve to one)
//      and the irreducible refusal (one row not admissible), agreed;
//   5. a simulated post-call divergence: the typed terminal
//      CollectiveHdf5DivergenceFault on every rank; the communicator itself
//      remains usable (handles were abandoned, no collective was entered).
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "../support/test_require.hpp"
#include "../support/mpi_test_workspace.hpp"

#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/provenance.hpp"
#include "cosmosim/io/snapshot_hdf5.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "io/internal/collective_hdf5_protocol.hpp"
#include "io/internal/sidecar_row_lookup.hpp"

namespace {

constexpr std::uint64_t k_dm_staging_bytes_per_row = 22U * 8U + 3U * 4U + 3U + 4U;

std::size_t localCount(int rank, int size) {
  if (size > 1 && rank == size - 1) return 0U;  // empty participant
  return static_cast<std::size_t>(rank % 3 + 1);
}

void fillRows(cosmosim::core::SimulationState& state, std::size_t first_row, int rank, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t row = first_row + i;
    state.particles.position_x_comoving[row] = 0.25 + static_cast<double>(rank) + 0.1 * static_cast<double>(i);
    state.particles.position_y_comoving[row] = 0.5 + 0.05 * static_cast<double>(i);
    state.particles.position_z_comoving[row] = 0.75 + 0.05 * static_cast<double>(i);
    state.particles.velocity_x_peculiar[row] = 10.0 + static_cast<double>(rank);
    state.particles.velocity_y_peculiar[row] = 20.0 + static_cast<double>(i);
    state.particles.velocity_z_peculiar[row] = -5.0;
    state.particles.mass_code[row] = 2.0;
    state.particle_sidecar.particle_id[row] = 1U + static_cast<std::uint64_t>(rank) * 100U + i;
    state.particle_sidecar.species_tag[row] =
        static_cast<std::uint32_t>(cosmosim::core::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[row] = 0;
  }
}

void finishState(cosmosim::core::SimulationState& state) {
  state.metadata.scale_factor = 0.5;
  state.metadata.run_name = "snapshot_collective_protocol_mpi";
  state.species.count_by_species[static_cast<std::size_t>(cosmosim::core::ParticleSpecies::kDarkMatter)] =
      static_cast<std::uint64_t>(state.particles.size());
  state.rebuildSpeciesIndex();
}

cosmosim::core::SimulationState makeLocalState(int rank, int size) {
  cosmosim::core::SimulationState state;
  const std::size_t n = localCount(rank, size);
  state.resizeParticles(n);
  fillRows(state, 0U, rank, n);
  for (std::size_t i = 0; i < n; ++i) state.particle_sidecar.owning_rank[i] = rank;
  finishState(state);
  return state;
}

// The same global rows, in rank order, as one serial state (exact reference).
cosmosim::core::SimulationState makeGlobalState(int size) {
  std::size_t total = 0U;
  for (int r = 0; r < size; ++r) total += localCount(r, size);
  cosmosim::core::SimulationState state;
  state.resizeParticles(total);
  std::size_t row = 0U;
  for (int r = 0; r < size; ++r) {
    fillRows(state, row, r, localCount(r, size));
    row += localCount(r, size);
  }
  finishState(state);
  return state;
}

struct FileMetrics {
  std::uint64_t peak = 0U;
  std::uint64_t bytes = 0U;
  std::uint64_t chunks = 0U;
};

std::uint64_t readHeaderU64(hid_t header, const char* name) {
  const hid_t attribute = H5Aopen(header, name, H5P_DEFAULT);
  CHUI_REQUIRE(attribute >= 0);
  std::uint64_t value = 0U;
  CHUI_REQUIRE(H5Aread(attribute, H5T_NATIVE_UINT64, &value) >= 0);
  CHUI_REQUIRE(H5Aclose(attribute) >= 0);
  return value;
}

FileMetrics readMetrics(const std::filesystem::path& path) {
  const hid_t file = H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t header = H5Gopen2(file, "/Header", H5P_DEFAULT);
  CHUI_REQUIRE(header >= 0);
  FileMetrics m;
  m.peak = readHeaderU64(header, "CHUIPeakStagingBytes");
  m.bytes = readHeaderU64(header, "CHUILogicalBytesWritten");
  m.chunks = readHeaderU64(header, "CHUIChunkWriteCount");
  CHUI_REQUIRE(H5Gclose(header) >= 0);
  CHUI_REQUIRE(H5Fclose(file) >= 0);
  return m;
}

bool allRanks(bool local) {
  int value = local ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&value, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return global == 1;
}

struct Fixture {
  int rank = 0;
  int size = 1;
  std::filesystem::path directory;
  cosmosim::core::SimulationConfig config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  cosmosim::core::SimulationState state;
  std::string normalized = "schema_version=1\nmode=cosmo_cube\n";
  std::array<std::uint64_t, 6> global_counts{};
  std::uint64_t local_count = 0U;
  std::uint64_t row_offset = 0U;

  cosmosim::io::SnapshotWritePayload payload(const std::string& generation,
                                             cosmosim::core::MemoryGovernor* governor) {
    cosmosim::io::SnapshotWritePayload p;
    p.memory_governor = governor;
    p.state = &state;
    p.config = &config;
    p.normalized_config_text = normalized;
    p.provenance = cosmosim::core::makeProvenanceRecord(
        "snapshot_collective_protocol_config_hash", "snapshot_collective_protocol_sha", 0, normalized);
    p.set_member.global_part_count = global_counts;
    p.set_member.has_global_part_count = true;
    p.set_member.generation_id = generation;
    p.set_member.member_index = 0U;
    p.set_member.num_files_per_snapshot = 1U;
    p.collective_single_file = true;
    p.collective_file_row_offset[1] = row_offset;
    return p;
  }
};

// Pass 20C: the alias-link fault cases write the hard-linked PartType aliases.
bool g_write_alias_groups = false;

cosmosim::io::SnapshotIoPolicy collectivePolicy() {
  cosmosim::io::SnapshotIoPolicy policy;
  policy.caller_managed_publication = true;
  policy.write_particle_type_alias_groups = g_write_alias_groups;
  return policy;
}

// Writes and verifies one collective file; returns true on every rank on success.
void writeAndVerify(Fixture& fx, const std::filesystem::path& path, const std::string& generation,
                    cosmosim::core::MemoryGovernor* governor) {
  auto payload = fx.payload(generation, governor);
  const auto policy = collectivePolicy();
  cosmosim::io::writeScienceSnapshotHdf5(path, payload, policy);
  cosmosim::io::verifySingleFileScienceSnapshotPartitionHdf5(path, payload, policy);
  MPI_Barrier(MPI_COMM_WORLD);
}

void requireRootReadback(const Fixture& fx, const std::filesystem::path& path) {
  if (fx.rank != 0) return;
  const auto direct = cosmosim::io::readGadgetArepoSnapshotHdf5(
      path, fx.config, cosmosim::io::SnapshotReadOptions{.require_complete_chui_set = false});
  CHUI_REQUIRE(direct.state.particles.size() == static_cast<std::size_t>(fx.global_counts[1]));
  CHUI_REQUIRE(direct.state.validatePersistentParticleIds());
  const auto reference = makeGlobalState(fx.size);
  for (std::size_t i = 0; i < reference.particles.size(); ++i) {
    // Exact f64 readback of the disjoint hyperslabs, in global row order.
    bool found = false;
    for (std::size_t j = 0; j < direct.state.particles.size(); ++j) {
      if (direct.state.particle_sidecar.particle_id[j] != reference.particle_sidecar.particle_id[i]) continue;
      found = true;
      CHUI_REQUIRE(direct.state.particles.mass_code[j] == reference.particles.mass_code[i]);
      CHUI_REQUIRE(direct.state.particles.position_x_comoving[j] == reference.particles.position_x_comoving[i]);
    }
    CHUI_REQUIRE(found);
  }
}

bool governorIdle(cosmosim::core::MemoryGovernor& governor) {
  const auto snap = governor.snapshot();
  return snap.reserved_bytes == 0U && snap.committed_bytes == 0U;
}

struct FaultOutcome {
  bool threw = false;
  bool terminal = false;
  std::string message;
};

FaultOutcome attemptWrite(Fixture& fx, const std::filesystem::path& path, const std::string& generation,
                          cosmosim::core::MemoryGovernor* governor) {
  FaultOutcome outcome;
  try {
    writeAndVerify(fx, path, generation, governor);
  } catch (const cosmosim::parallel::MpiCommunicatorFault& error) {
    outcome.threw = true;
    outcome.terminal = true;
    outcome.message = error.what();
  } catch (const std::exception& error) {
    outcome.threw = true;
    outcome.message = error.what();
  }
  return outcome;
}

int runFixture(int rank, int size) {
  auto workspace = cosmosim::test_support::createMpiSharedWorkspace(
      "cosmosim_snapshot_collective_protocol_mpi_" + std::to_string(size));
  Fixture fx;
  fx.rank = rank;
  fx.size = size;
  fx.directory = workspace.root();
  fx.config.output.run_name = "snapshot_collective_protocol_mpi";
  fx.config.cosmology.box_size_mpc_comoving = 32.0;
  fx.config.cosmology.box_size_x_mpc_comoving = 32.0;
  fx.config.cosmology.box_size_y_mpc_comoving = 32.0;
  fx.config.cosmology.box_size_z_mpc_comoving = 32.0;
  fx.state = makeLocalState(rank, size);
  // Certify the persistent IDs once (state-owned certificate) so the writer's
  // transient ID-validation lease is not taken; the staging-time governed
  // demand is then exactly the sidecar lookup arena plus the chunk staging.
  CHUI_REQUIRE(fx.state.validatePersistentParticleIds());
  CHUI_REQUIRE(fx.state.hasCertifiedPersistentParticleIds());
  fx.local_count = static_cast<std::uint64_t>(fx.state.particles.size());
  std::uint64_t global_count = 0U;
  MPI_Allreduce(&fx.local_count, &global_count, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  fx.global_counts = {0U, global_count, 0U, 0U, 0U, 0U};
  MPI_Exscan(&fx.local_count, &fx.row_offset, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) fx.row_offset = 0U;
  std::uint64_t max_local = 0U;
  std::uint64_t nonempty_local = fx.local_count != 0U ? 1U : 0U;
  std::uint64_t nonempty_ranks = 0U;
  MPI_Allreduce(&fx.local_count, &max_local, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&nonempty_local, &nonempty_ranks, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);

  // ---- 1. success + file-global metrics against an exact serial reference.
  cosmosim::core::MemoryGovernor governor;
  const auto good = fx.directory / "snap_good.hdf5.partial";
  writeAndVerify(fx, good, "gen_good", &governor);
  CHUI_REQUIRE(allRanks(governorIdle(governor)));
  const std::uint64_t success_peak_accounted = governor.snapshot().peak_accounted_bytes;
  requireRootReadback(fx, good);
  if (rank == 0) {
    const FileMetrics collective = readMetrics(good);
    cosmosim::core::SimulationState global_state = makeGlobalState(size);
    cosmosim::io::SnapshotWritePayload serial;
    serial.state = &global_state;
    serial.config = &fx.config;
    serial.normalized_config_text = fx.normalized;
    serial.provenance = cosmosim::core::makeProvenanceRecord(
        "snapshot_collective_protocol_config_hash", "snapshot_collective_protocol_sha", 0, fx.normalized);
    serial.set_member.global_part_count = fx.global_counts;
    serial.set_member.has_global_part_count = true;
    serial.set_member.generation_id = "gen_serial_reference";
    const auto reference_path = fx.directory / "snap_serial_reference.hdf5";
    cosmosim::io::writeScienceSnapshotHdf5(reference_path, serial);
    const FileMetrics reference = readMetrics(reference_path);
    std::cerr << "[metrics] collective peak=" << collective.peak << " bytes=" << collective.bytes
              << " chunks=" << collective.chunks << " | serial peak=" << reference.peak
              << " bytes=" << reference.bytes << " chunks=" << reference.chunks
              << " | max_local=" << max_local << " nonempty=" << nonempty_ranks << '\n';
    // SUM of disjoint payload bytes == the serial payload of the same rows.
    CHUI_REQUIRE(collective.bytes == reference.bytes);
    CHUI_REQUIRE(collective.bytes > 0U);
    // MAX of per-rank staging peaks: the largest rank's staged rows.
    CHUI_REQUIRE(collective.peak == max_local * k_dm_staging_bytes_per_row);
    CHUI_REQUIRE(reference.peak == global_count * k_dm_staging_bytes_per_row);
    // One staging chunk per rank with rows (every rank fits one chunk).
    CHUI_REQUIRE(collective.chunks == reference.chunks * nonempty_ranks);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // ---- 2. one-rank local faults at every reachable prepare/agree point.
  const std::vector<std::string> points = {
      "snapshot_preflight",
      "snapshot_file_access_preparation",
      "snapshot_header_preparation",
      "snapshot_attribute_preparation",
      "snapshot_group_preparation",
      "snapshot_dataset_preparation",
      "snapshot_particle_staging",
      "snapshot_close_preparation",
      "snapshot_flush_preparation",
      "snapshot_file_close_preparation",
  };
  std::vector<int> fault_ranks{0};
  if (size > 1) fault_ranks.push_back(size - 1);  // the empty participant
  int case_index = 0;
  for (const std::string& point : points) {
    for (const int fault_rank : fault_ranks) {
      ++case_index;
      const std::string spec = point + ":" + std::to_string(fault_rank);
      CHUI_REQUIRE(::setenv("COSMOSIM_MPI_TEST_FAULT", spec.c_str(), 1) == 0);
      const auto failed_path = fx.directory / ("snap_fault_" + std::to_string(case_index) + ".hdf5.partial");
      const auto final_path = fx.directory / ("snap_fault_" + std::to_string(case_index) + ".hdf5");
      const FaultOutcome outcome = attemptWrite(fx, failed_path, "gen_fault", &governor);
      CHUI_REQUIRE(::unsetenv("COSMOSIM_MPI_TEST_FAULT") == 0);
      if (!allRanks(outcome.threw) || !allRanks(!outcome.terminal)) {
        std::cerr << "fault " << spec << " rank " << rank << " threw=" << outcome.threw
                  << " terminal=" << outcome.terminal << " msg=" << outcome.message << '\n';
      }
      CHUI_REQUIRE(allRanks(outcome.threw));
      CHUI_REQUIRE(allRanks(!outcome.terminal));
      CHUI_REQUIRE(allRanks(governorIdle(governor)));
      CHUI_REQUIRE(!std::filesystem::exists(final_path));
      // Same-runtime retry to a fresh path succeeds and verifies.
      const auto retry_path = fx.directory / ("snap_retry_" + std::to_string(case_index) + ".hdf5.partial");
      writeAndVerify(fx, retry_path, "gen_retry", &governor);
      CHUI_REQUIRE(allRanks(governorIdle(governor)));
      if (rank == 0) {
        std::cerr << "[fault] " << spec << " -> agreed non-terminal failure; retry PASS ("
                  << outcome.message.substr(0, 120) << ")\n";
      }
    }
  }
  requireRootReadback(fx, fx.directory / ("snap_retry_" + std::to_string(case_index) + ".hdf5.partial"));

  // ---- 3. cross-rank metadata mismatch refused at preflight.
  if (size > 1) {
    const std::string saved = fx.normalized;
    if (rank == size - 1) fx.normalized = "schema_version=1\nmode=cosmo_cube\nrank_local_drift=1\n";
    const FaultOutcome outcome =
        attemptWrite(fx, fx.directory / "snap_mismatch.hdf5.partial", "gen_mismatch", &governor);
    fx.normalized = saved;
    CHUI_REQUIRE(allRanks(outcome.threw));
    CHUI_REQUIRE(allRanks(!outcome.terminal));
    CHUI_REQUIRE(allRanks(outcome.message.find("differs across ranks") != std::string::npos));
    CHUI_REQUIRE(allRanks(governorIdle(governor)));
  }

  // ---- 4. governed adaptive staging below the fixed chunk, and refusal.
  {
    // Staging-time governed demand = sidecar lookup arena (no star/tracer/BH
    // rows here) + staging rows x 195 B. A budget of arena + one row admits
    // exactly one staged row: every rank with >1 rows halves down to 1.
    const std::uint64_t arena = cosmosim::io::internal::sidecarLookupWorkspaceBytes(0U, 0U, 0U);
    CHUI_REQUIRE(success_peak_accounted == arena + fx.local_count * k_dm_staging_bytes_per_row ||
                 fx.local_count == 0U);
    cosmosim::core::MemoryGovernor low(cosmosim::core::MemoryGovernorPolicy{
        .hard_limit_bytes = arena + k_dm_staging_bytes_per_row});
    const auto low_path = fx.directory / "snap_low_staging.hdf5.partial";
    writeAndVerify(fx, low_path, "gen_low", &low);
    CHUI_REQUIRE(allRanks(governorIdle(low)));
    requireRootReadback(fx, low_path);
    if (rank == 0) {
      const FileMetrics metrics = readMetrics(low_path);
      std::cerr << "[staging] low-budget peak=" << metrics.peak << " (fixed chunk would stage "
                << max_local * k_dm_staging_bytes_per_row << ")\n";
      CHUI_REQUIRE(metrics.peak == (max_local > 0U ? k_dm_staging_bytes_per_row : 0U));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Irreducible: one row is not admissible on a rank that owns rows.
    // A rank with rows cannot admit even one row (one byte short); the empty
    // rank is unconstrained. The refusal is local and agreed.
    const std::uint64_t limit = fx.local_count > 0U ? arena + k_dm_staging_bytes_per_row - 1U : 0U;
    cosmosim::core::MemoryGovernor tight(cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = limit});
    const FaultOutcome outcome =
        attemptWrite(fx, fx.directory / "snap_irreducible.hdf5.partial", "gen_irreducible", &tight);
    if (rank == 0) std::cerr << "[staging] irreducible refusal: " << outcome.message.substr(0, 160) << '\n';
    CHUI_REQUIRE(allRanks(outcome.threw));
    CHUI_REQUIRE(allRanks(!outcome.terminal));
    CHUI_REQUIRE(allRanks(governorIdle(tight)));
  }

  // ---- 5. hard-link preparation fault (alias groups written).
  g_write_alias_groups = true;
  writeAndVerify(fx, fx.directory / "snap_alias.hdf5.partial", "gen_alias", &governor);
  for (const int fault_rank : fault_ranks) {
    const std::string spec = "snapshot_link_preparation:" + std::to_string(fault_rank);
    CHUI_REQUIRE(::setenv("COSMOSIM_MPI_TEST_FAULT", spec.c_str(), 1) == 0);
    const FaultOutcome outcome = attemptWrite(
        fx, fx.directory / ("snap_link_fault_" + std::to_string(fault_rank) + ".hdf5.partial"), "gen_link", &governor);
    CHUI_REQUIRE(::unsetenv("COSMOSIM_MPI_TEST_FAULT") == 0);
    CHUI_REQUIRE(allRanks(outcome.threw));
    CHUI_REQUIRE(allRanks(!outcome.terminal));
    CHUI_REQUIRE(allRanks(governorIdle(governor)));
    writeAndVerify(fx, fx.directory / ("snap_link_retry_" + std::to_string(fault_rank) + ".hdf5.partial"),
                   "gen_link_retry", &governor);
  }

  // ---- 6. simulated post-call divergence on every kind of matched call:
  // typed terminal fault. The real calls succeeded, so the same process can
  // run the next case (handles of a diverged write are deliberately leaked).
  if (size > 1) {
    const std::vector<std::string> calls = {
        "snapshot_attribute_create", "snapshot_dataset_create", "snapshot_link_create",
        "snapshot_file_flush", "snapshot_file_close",
    };
    for (const std::string& call : calls) {
      const std::string spec = "divergence_" + call + ":" + std::to_string(size - 1);
      CHUI_REQUIRE(::setenv("COSMOSIM_MPI_TEST_FAULT", spec.c_str(), 1) == 0);
      bool typed = false;
      std::string message;
      try {
        writeAndVerify(fx, fx.directory / ("snap_" + call + ".hdf5.partial"), "gen_divergence", &governor);
      } catch (const cosmosim::io::internal::CollectiveHdf5DivergenceFault& error) {
        typed = true;
        message = error.what();
      } catch (const std::exception& error) {
        message = error.what();
      }
      CHUI_REQUIRE(::unsetenv("COSMOSIM_MPI_TEST_FAULT") == 0);
      if (rank == 0) std::cerr << "[divergence] " << call << ": " << message.substr(0, 160) << '\n';
      CHUI_REQUIRE(allRanks(typed));
      CHUI_REQUIRE(allRanks(message.find("COLLECTIVE_HDF5_DIVERGED") != std::string::npos));
      CHUI_REQUIRE(allRanks(governorIdle(governor)));
      CHUI_REQUIRE(allRanks(!cosmosim::io::internal::collectiveHdf5HandlesAbandoned()));
    }
  }
  g_write_alias_groups = false;
  MPI_Barrier(MPI_COMM_WORLD);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
#if !COSMOSIM_HDF5_PARALLEL || !COSMOSIM_ENABLE_TESTS
  if (rank == 0) std::cerr << "collective protocol fixture requires parallel HDF5 and test fault injection\n";
  MPI_Finalize();
  return 1;  // registered only for parallel-HDF5 builds: never a silent pass
#else
  int rc = 1;
  try {
    rc = runFixture(rank, size);
  } catch (const std::exception& error) {
    std::cerr << "snapshot collective protocol fixture failed on rank " << rank << ": " << error.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  int global_rc = 0;
  MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global_rc;
#endif
}

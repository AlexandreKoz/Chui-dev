// Pass 18C2 (R18-05 / M16-04, C3 + C5) helper-level MPI fixture for the exact
// migration plan/state proof (workflows/internal/migration_exact_proof). This
// is NOT the production driver: before/after states are built directly so
// that every rejection class can be constructed exactly. The driver-level
// path is covered by the magnetized migration in the MHD MPI fixtures.
//
// Topology (P ranks, uneven): rank r owns 3 + r moving particles, one AMR
// patch with 4 gas cells and one magnetic face record; the last rank owns no
// moving work when P > 1 (empty rank). Every rank also owns one particle that
// is planned to stay (unchanged-record coverage). Plan: every moving record of
// rank r goes to (r + 1) mod P. Schedulers (particle and gas) carry
// id-dependent bins; a particle-indexed module sidecar carries id-dependent
// bytes.
//
// Cases (each rejection must be agreed on every rank, then the same inputs
// without the defect must be accepted):
//   accepted plan (exact counts, multi-round under a tight explicit cap,
//   leases released); equal-energy face flux sign flip; wrong owner with an
//   unchanged global ID set; tampered particle scheduler bin; tampered gas
//   scheduler pending bin; tampered module sidecar byte; tampered gas
//   internal energy; missing record; duplicated record on another rank;
//   changed magnetic provider SHA on a newly populated rank; injected stream
//   fault followed by a successful retry; cap too small for one chunk.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/time_scheduler.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/migration_exact_proof.hpp"

namespace {

namespace core = cosmosim::core;
namespace par = cosmosim::parallel;
namespace wi = cosmosim::workflows::internal;

int g_failures = 0;
void require(bool ok, const std::string& what, int rank) {
  if (!ok) {
    ++g_failures;
    std::cerr << "[rank " << rank << "] FAILED: " << what << "\n";
  }
}

constexpr const char* k_module = "pass18c2_particle_module";

struct Built {
  core::SimulationState state;
  core::HierarchicalTimeBinScheduler particles{3U};
  core::HierarchicalTimeBinScheduler gas{3U};
  std::vector<std::uint32_t> particle_destination;
  std::vector<std::uint32_t> patch_destination;
};

std::size_t movingCount(int source, int size) { return (size > 1 && source == size - 1) ? 0U : 3U + source; }
std::uint64_t movingId(int source, std::size_t i) { return 1000U * (static_cast<std::uint64_t>(source) + 1U) + i; }
std::uint64_t stayId(int rank) { return 9000U + static_cast<std::uint64_t>(rank); }
std::uint8_t binOf(std::uint64_t id) { return static_cast<std::uint8_t>(id % 3U); }

// Builds a state holding the stay particle of `owner` and the moving set of
// `source` (owned by `owner`), with planned destinations for a BEFORE state.
Built build(int owner, int source, int size, bool include_moving = true) {
  Built b;
  auto& s = b.state;
  const std::size_t moving = include_moving ? movingCount(source, size) : 0U;
  const std::size_t n = 1U + moving;
  s.resizeParticles(n);
  s.species.count_by_species.fill(0U);
  s.species.count_by_species[static_cast<std::size_t>(core::ParticleSpecies::kDarkMatter)] = n;
  std::vector<std::uint64_t> ids;
  ids.push_back(stayId(owner));
  for (std::size_t i = 0U; i < moving; ++i) ids.push_back(movingId(source, i));
  for (std::size_t i = 0U; i < n; ++i) {
    const std::uint64_t id = ids[i];
    s.particle_sidecar.particle_id[i] = id;
    s.particle_sidecar.sfc_key[i] = id * 7U;
    s.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter);
    s.particle_sidecar.owning_rank[i] = static_cast<std::uint32_t>(owner);
    s.particles.position_x_comoving[i] = 0.001 * static_cast<double>(id);
    s.particles.position_y_comoving[i] = 0.5;
    s.particles.position_z_comoving[i] = 0.25;
    s.particles.velocity_x_peculiar[i] = 1.0e-3 * static_cast<double>(id % 17U);
    s.particles.mass_code[i] = 1.0 + 1.0e-6 * static_cast<double>(id);
  }
  s.rebuildSpeciesIndex();
  b.particles.reset(static_cast<std::uint32_t>(n), 0U, 0U);
  for (std::size_t i = 0U; i < n; ++i) b.particles.setElementBin(static_cast<std::uint32_t>(i), binOf(ids[i]), 0U);

  // Particle-indexed module rows for every particle (8 id-dependent bytes).
  core::ModuleSidecarBlock block{};
  block.module_name = k_module;
  block.particle_indexed = true;
  block.row_stride_bytes = 8U;
  for (std::size_t i = 0U; i < n; ++i) {
    block.particle_id_by_row.push_back(ids[i]);
    for (int k = 0; k < 8; ++k) block.payload.push_back(static_cast<std::byte>((ids[i] >> (k % 4)) & 0xffU));
  }
  s.sidecars.upsert(std::move(block));

  if (moving != 0U) {
    s.resizePatches(1U);
    s.patches.patch_id[0] = 500U + static_cast<std::uint64_t>(source);
    s.patches.first_cell[0] = 0U;
    s.patches.cell_count[0] = 4U;
    s.patches.owning_rank[0] = static_cast<std::uint32_t>(owner);
    s.patches.cell_dim_x[0] = 4U;
    s.patches.cell_dim_y[0] = 1U;
    s.patches.cell_dim_z[0] = 1U;
    s.patches.extent_x_comoving[0] = 0.25;
    s.resizeCells(4U);
    for (std::size_t c = 0U; c < 4U; ++c) {
      const std::uint64_t gas_id = 20000U * (static_cast<std::uint64_t>(source) + 1U) + c;
      s.gas_cells.gas_cell_id[c] = gas_id;
      s.cells.patch_index[c] = 0U;
      s.cells.center_x_comoving[c] = 0.0625 * (static_cast<double>(c) + 0.5);
      s.cells.mass_code[c] = 0.5 + static_cast<double>(c);
      s.gas_cells.density_code[c] = 1.0 + 0.125 * static_cast<double>(source);
      s.gas_cells.internal_energy_code[c] = 2.0 + 0.5 * static_cast<double>(c);
    }
    b.gas.reset(4U, 0U, 0U);
    for (std::uint32_t c = 0U; c < 4U; ++c) b.gas.setElementBin(c, static_cast<std::uint8_t>(c % 3U), 0U);
    auto& m = s.magnetic_faces;
    m.coefficient_table_sha256 = "pass18c2-provider";
    core::MagneticFacePatchRecord r;
    r.patch_id = s.patches.patch_id[0];
    r.geometry_generation = 11U;
    r.nx = 4U;
    r.ny = 1U;
    r.nz = 1U;
    m.patches.push_back(r);
    m.face_flux_x_comoving.assign(5U, 0.25 + 0.01 * static_cast<double>(source));
    m.face_flux_y_comoving.assign(8U, 0.0);
    m.face_flux_z_comoving.assign(8U, 0.0);
  } else {
    b.gas.reset(0U, 0U, 0U);
  }
  const auto target = static_cast<std::uint32_t>((source + 1) % size);
  b.particle_destination.assign(n, static_cast<std::uint32_t>(owner));
  for (std::size_t i = 1U; i < n; ++i) b.particle_destination[i] = target;
  b.patch_destination.assign(s.patches.size(), target);
  return b;
}

int sourceFor(int destination, int size, int shift = 1) { return ((destination - shift) % size + size) % size; }

struct Outcome {
  bool rejected = false;
  std::string message;
  wi::PureMigrationProofReport report{};
};

Outcome attempt(const par::MpiContext& mpi, const Built& before, const Built& after, std::uint64_t cap,
                core::MemoryGovernor* governor, const char* fault = nullptr) {
  Outcome out;
  if (fault != nullptr) setenv("COSMOSIM_MPI_TEST_FAULT", fault, 1);
  try {
    out.report = wi::provePureMigrationExact(
        before.state, after.state,
        wi::MigrationProofPlan{.particle_destination = before.particle_destination,
                               .patch_destination = before.patch_destination},
        wi::MigrationProofSchedulers{.before_particles = &before.particles, .after_particles = &after.particles,
                                     .before_gas = &before.gas, .after_gas = &after.gas},
        wi::MigrationProofOptions{.communication_cap_bytes = cap,
                                  .agreed_magnetic_provider_sha256 = "pass18c2-provider",
                                  .require_agreed_magnetic_provider = true},
        mpi, governor, "pass18c2 fixture");
  } catch (const std::exception& error) {
    out.rejected = true;
    out.message = error.what();
  }
  if (fault != nullptr) unsetenv("COSMOSIM_MPI_TEST_FAULT");
  return out;
}

void expectRejected(const par::MpiContext& mpi, const std::string& label, const Built& before, const Built& after,
                    const std::string& needle = {}) {
  const auto out = attempt(mpi, before, after, 1U << 20U, nullptr);
  require(mpi.allreduceMinUint64(out.rejected ? 1U : 0U) == 1U, label + ": rejection agreed on every rank",
          mpi.worldRank());
  if (!needle.empty()) {
    require(mpi.allreduceMaxUint64(out.message.find(needle) != std::string::npos ? 1U : 0U) == 1U,
            label + ": diagnostic names the defect ('" + needle + "')", mpi.worldRank());
  }
}

void run(const par::MpiContext& mpi) {
  const int rank = mpi.worldRank();
  const int size = std::max(1, mpi.worldSize());
  const auto before = build(rank, rank, size);
  const auto correct = [&]() { return build(rank, sourceFor(rank, size), size); };

  // 1. Accepted plan with a governor and a tight explicit cap (many rounds).
  {
    core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 26U});
    const auto after = correct();
    const auto out = attempt(mpi, before, after, 64U * 1024U, &governor);
    require(mpi.allreduceMaxUint64(out.rejected ? 1U : 0U) == 0U, "exact plan accepted: " + out.message, rank);
    std::uint64_t moving_total = 0U;
    for (int r = 0; r < size; ++r) moving_total += movingCount(r, size);
    const std::uint64_t patches = size > 1 ? static_cast<std::uint64_t>(size - 1) : 1U;
    require(out.report.global_particle_count == moving_total + static_cast<std::uint64_t>(size) &&
                out.report.global_patch_count == patches && out.report.global_gas_cell_count == 4U * patches &&
                out.report.global_magnetic_patch_count == patches,
            "exact global counts", rank);
    require(governor.snapshot().committed_bytes == 0U && governor.snapshot().reserved_bytes == 0U,
            "proof leases released", rank);
    if (size > 1) {
      require(mpi.allreduceMaxUint64(out.report.exchange_rounds) >= 1U, "streamed through the transport", rank);
    }
  }
  // Tight cap: chunk at the minimum forces many rounds (bounded per-round work).
  {
    const auto after = correct();
    const auto out = attempt(mpi, before, after, 4096U, nullptr);
    require(mpi.allreduceMaxUint64(out.rejected ? 1U : 0U) == 0U, "accepted under a small cap: " + out.message, rank);
    if (size > 1) require(mpi.allreduceMaxUint64(out.report.exchange_rounds) > 1U, "small cap needs several rounds", rank);
  }
  // Cap too small for one chunk: agreed admission refusal.
  if (size > 1) {
    const auto after = correct();
    const auto out = attempt(mpi, before, after, 512U, nullptr);
    require(mpi.allreduceMinUint64(out.rejected ? 1U : 0U) == 1U, "irreducible cap refused on every rank", rank);
  }

  const int victim = size > 1 ? 1 : 0;  // receives a populated patch from rank 0
  // 2. Equal-energy changed face flux (sign flip).
  {
    auto after = correct();
    if (rank == victim) {
      for (auto& v : after.state.magnetic_faces.face_flux_x_comoving) v = -v;
    }
    expectRejected(mpi, "equal-energy face flux sign flip", before, after, "changed a field bit");
  }
  // 3. Wrong owner with an unchanged global ID set (records shifted by two).
  if (size > 1) {
    const auto after = build(rank, sourceFor(rank, size, 2), size);
    expectRejected(mpi, "wrong owner with unchanged global set", before, after);
  }
  // 4. Tampered particle scheduler bin on a received particle.
  {
    auto after = correct();
    if (rank == victim && after.state.particles.size() > 1U) {
      after.particles.setElementBin(1U, static_cast<std::uint8_t>((binOf(after.state.particle_sidecar.particle_id[1]) + 1U) % 3U), 0U);
    }
    expectRejected(mpi, "tampered particle scheduler", before, after);
  }
  // 5. Tampered gas scheduler.
  {
    auto after = correct();
    if (rank == victim && after.state.cells.size() > 0U) after.gas.setElementBin(2U, 0U, 0U);
    expectRejected(mpi, "tampered gas scheduler", before, after);
  }
  // 6. Tampered module sidecar byte.
  {
    auto after = correct();
    if (rank == victim) {
      auto block = *after.state.sidecars.find(k_module);
      block.payload.back() = static_cast<std::byte>(static_cast<unsigned>(block.payload.back()) ^ 0x1U);
      after.state.sidecars.upsert(std::move(block));
    }
    expectRejected(mpi, "tampered module sidecar", before, after);
  }
  // 7. Tampered gas internal energy.
  {
    auto after = correct();
    if (rank == victim && after.state.cells.size() > 0U) after.state.gas_cells.internal_energy_code[3] += 1.0e-13;
    expectRejected(mpi, "tampered gas thermodynamics", before, after);
  }
  // 8. Missing record: the destination dropped its last received particle.
  {
    auto after = correct();
    if (rank == victim && after.state.particles.size() > 1U) after.state.particle_sidecar.owning_rank.back() = 99U;
    expectRejected(mpi, "missing record", before, after, "missing or wrong owner");
  }
  // 9. Duplicate: an extra owned copy of a stay particle id on another rank.
  if (size > 1) {
    auto after = correct();
    if (rank == 0) after.state.particle_sidecar.particle_id[0] = stayId(1);
    expectRejected(mpi, "duplicate record", before, after);
  }
  // 10. Newly populated rank with a different provider SHA.
  {
    auto after = correct();
    if (rank == victim && !after.state.magnetic_faces.patches.empty()) {
      after.state.magnetic_faces.coefficient_table_sha256 = "other-provider";
    }
    expectRejected(mpi, "provider disagreement", before, after, "provider");
  }
  // 11. Injected stream fault on the populated rank and on the last rank,
  //     then the same inputs are accepted (proof is stateless; retry).
  if (size > 1) {
    for (const int fault_rank : {0, size - 1}) {
      const std::string fault = "migration_proof_stream:" + std::to_string(fault_rank);
      core::MemoryGovernor governor(core::MemoryGovernorPolicy{.hard_limit_bytes = 1ULL << 26U});
      const auto after = correct();
      const auto out = attempt(mpi, before, after, 64U * 1024U, &governor, fault.c_str());
      require(mpi.allreduceMinUint64(out.rejected ? 1U : 0U) == 1U, "stream fault agreed: " + fault, rank);
      require(mpi.allreduceMaxUint64(out.message.find("migration_proof_stream") != std::string::npos ? 1U : 0U) == 1U,
              "stream fault reached: " + fault, rank);
      require(governor.snapshot().committed_bytes == 0U && governor.snapshot().reserved_bytes == 0U,
              "stream fault released leases: " + fault, rank);
      const auto retry = attempt(mpi, before, after, 64U * 1024U, &governor);
      require(mpi.allreduceMaxUint64(retry.rejected ? 1U : 0U) == 0U, "retry after " + fault + ": " + retry.message,
              rank);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
  {
    const par::MpiContext mpi;
    try {
      run(mpi);
    } catch (const std::exception& error) {
      std::cerr << "[rank " << mpi.worldRank() << "] unexpected: " << error.what() << "\n";
      ++g_failures;
    }
  }
  int local = g_failures;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Finalize();
  return global == 0 ? 0 : 1;
#else
  (void)argc;
  (void)argv;
  const par::MpiContext serial;
  run(serial);
  return g_failures == 0 ? 0 : 1;
#endif
}

// A24: initial-condition reading reserves memory before it allocates.
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <string>
#include <vector>

#include <hdf5.h>
#include <malloc.h>
#include <mpi.h>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/io/ic_reader.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"

namespace {

// Live and peak C++ heap bytes, counted by the replaced operator new below.
std::atomic<std::int64_t> g_live{0};
std::atomic<std::int64_t> g_peak{0};

void* counted(std::size_t size, std::size_t alignment) {
  void* pointer = nullptr;
  if (alignment <= alignof(std::max_align_t)) {
    pointer = std::malloc(size == 0U ? 1U : size);
  } else if (posix_memalign(&pointer, alignment, size == 0U ? 1U : size) != 0) {
    pointer = nullptr;
  }
  if (pointer == nullptr) throw std::bad_alloc();
  const std::int64_t live = g_live += static_cast<std::int64_t>(malloc_usable_size(pointer));
  std::int64_t peak = g_peak.load();
  while (live > peak && !g_peak.compare_exchange_weak(peak, live)) {
  }
  return pointer;
}

void release(void* pointer) noexcept {
  if (pointer == nullptr) return;
  g_live -= static_cast<std::int64_t>(malloc_usable_size(pointer));
  std::free(pointer);
}

}  // namespace

void* operator new(std::size_t size) { return counted(size, 0U); }
void* operator new[](std::size_t size) { return counted(size, 0U); }
void* operator new(std::size_t size, std::align_val_t a) { return counted(size, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t size, std::align_val_t a) { return counted(size, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

namespace {

constexpr std::uint32_t k_gas = 3000U;
constexpr std::uint32_t k_dm = 5000U;
constexpr double k_box = 50000.0;

template <typename T>
void attribute(hid_t group, const char* name, hid_t type, const T* values, hsize_t count) {
  const hid_t space = count == 1U ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &count, nullptr);
  const hid_t attr = H5Acreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
  assert(attr >= 0 && H5Awrite(attr, type, values) >= 0);
  H5Aclose(attr);
  H5Sclose(space);
}

void dataset(hid_t group, const char* name, hid_t type, const void* values, hsize_t rows, hsize_t width) {
  const std::array<hsize_t, 2> dims{rows, width};
  const hid_t space = H5Screate_simple(width == 1U ? 1 : 2, dims.data(), nullptr);
  const hid_t set = H5Dcreate2(group, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  assert(set >= 0 && H5Dwrite(set, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) >= 0);
  H5Dclose(set);
  H5Sclose(space);
}

void writeSpecies(hid_t file, const char* name, std::uint32_t count, std::uint64_t first_id, bool gas) {
  const hid_t group = H5Gcreate2(file, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  std::vector<double> position(3U * count), velocity(3U * count, 0.0), mass(count, 1.0);
  std::vector<std::uint64_t> ids(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    position[3U * i] = k_box * (i + 0.5) / count;
    position[3U * i + 1U] = position[3U * i + 2U] = 0.5 * k_box;
    ids[i] = first_id + i;
  }
  dataset(group, "Coordinates", H5T_NATIVE_DOUBLE, position.data(), count, 3U);
  dataset(group, "Velocities", H5T_NATIVE_DOUBLE, velocity.data(), count, 3U);
  dataset(group, "Masses", H5T_NATIVE_DOUBLE, mass.data(), count, 1U);
  dataset(group, "ParticleIDs", H5T_NATIVE_UINT64, ids.data(), count, 1U);
  if (gas) {
    dataset(group, "Density", H5T_NATIVE_DOUBLE, mass.data(), count, 1U);
    dataset(group, "InternalEnergy", H5T_NATIVE_DOUBLE, mass.data(), count, 1U);
  }
  H5Gclose(group);
}

void writeIc(const std::filesystem::path& path) {
  const hid_t file = H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  assert(file >= 0);
  const hid_t header = H5Gcreate2(file, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  const std::array<std::uint32_t, 6> counts{k_gas, k_dm, 0U, 0U, 0U, 0U};
  const std::array<std::uint32_t, 6> zero{};
  const std::array<double, 6> mass_table{};
  attribute(header, "NumPart_ThisFile", H5T_NATIVE_UINT32, counts.data(), 6U);
  attribute(header, "NumPart_Total", H5T_NATIVE_UINT32, counts.data(), 6U);
  attribute(header, "NumPart_Total_HighWord", H5T_NATIVE_UINT32, zero.data(), 6U);
  attribute(header, "MassTable", H5T_NATIVE_DOUBLE, mass_table.data(), 6U);
  const double time = 1.0, redshift = 0.0, box = k_box, om = 0.315, ol = 0.685, h = 0.674;
  const std::uint32_t files = 1U;
  attribute(header, "Time", H5T_NATIVE_DOUBLE, &time, 1U);
  attribute(header, "Redshift", H5T_NATIVE_DOUBLE, &redshift, 1U);
  attribute(header, "BoxSize", H5T_NATIVE_DOUBLE, &box, 1U);
  attribute(header, "Omega0", H5T_NATIVE_DOUBLE, &om, 1U);
  attribute(header, "OmegaLambda", H5T_NATIVE_DOUBLE, &ol, 1U);
  attribute(header, "HubbleParam", H5T_NATIVE_DOUBLE, &h, 1U);
  attribute(header, "NumFilesPerSnapshot", H5T_NATIVE_UINT32, &files, 1U);
  H5Gclose(header);
  writeSpecies(file, "/PartType0", k_gas, 1U, true);
  writeSpecies(file, "/PartType1", k_dm, 1U + k_gas, false);
  H5Fclose(file);
}

// Bytes the state owns beyond an empty state.
std::uint64_t stateBytes(const cosmosim::core::SimulationState& state) {
  const auto owned = [](const cosmosim::core::SimulationState& value) {
    return cosmosim::core::memoryReportBaselineOwnedBytes(cosmosim::core::collectSimulationMemoryReport(value));
  };
  return owned(state) - owned(cosmosim::core::SimulationState{});
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  const cosmosim::parallel::MpiContext mpi;
  const auto path = std::filesystem::temp_directory_path() /
      ("chui_ic_memory_" + std::to_string(mpi.worldSize()) + ".hdf5");
  if (mpi.isRoot()) writeIc(path);
  MPI_Barrier(MPI_COMM_WORLD);

  auto config = cosmosim::core::makeUnvalidatedSimulationConfigForTests();
  config.mode.ic_convention = cosmosim::core::InitialConditionConvention::kGadgetArepoBridgeV1;
  config.mode.ic_bridge_source_length_unit_to_si = 3.0856775814913673e19;  // kpc
  config.mode.ic_bridge_source_mass_unit_to_si = 1.98847e40;
  config.mode.ic_bridge_source_velocity_unit_to_si = 1000.0;
  config.mode.ic_bridge_coordinate_frame = cosmosim::core::InitialConditionCoordinateFrame::kComoving;
  config.mode.ic_bridge_velocity_convention = cosmosim::core::InitialConditionVelocityConvention::kPhysicalPeculiar;
  config.mode.ic_bridge_length_hubble_exponent = 0.0;
  config.mode.ic_bridge_length_scale_factor_exponent = 0.0;
  config.mode.ic_bridge_mass_hubble_exponent = 0.0;
  config.mode.ic_bridge_mass_scale_factor_exponent = 0.0;
  config.mode.ic_bridge_velocity_hubble_exponent = 0.0;
  config.mode.ic_bridge_velocity_scale_factor_exponent = 0.0;
  config.cosmology.omega_matter = 0.315;
  config.cosmology.omega_lambda = 0.685;
  config.cosmology.hubble_param = 0.674;
  config.cosmology.box_size_x_mpc_comoving = k_box / 1000.0;
  config.cosmology.box_size_y_mpc_comoving = k_box / 1000.0;
  config.cosmology.box_size_z_mpc_comoving = k_box / 1000.0;
  config.cosmology.box_size_mpc_comoving = k_box / 1000.0;
  config.mode.ic_staging_particle_count = 1024U;
  cosmosim::io::IcImportOptions options;
  options.chunk_particle_count = 1024U;
  options.validate_runtime_cosmology = false;

  const auto plain = cosmosim::io::readDistributedGadgetArepoHdf5Ic(path, config, mpi, options);

  cosmosim::core::MemoryGovernor governor;
  options.memory_governor = &governor;
  const std::int64_t before = g_live.load();
  g_peak = before;
  const auto governed = cosmosim::io::readDistributedGadgetArepoHdf5Ic(path, config, mpi, options);
  const std::int64_t heap_peak = g_peak.load() - before;
  const auto after = governor.snapshot();
  const std::uint64_t owned = stateBytes(governed.state);
  std::printf("rank %d: state=%llu baseline=%llu peak=%llu staging=%llu\n", mpi.worldRank(),
      static_cast<unsigned long long>(owned), static_cast<unsigned long long>(after.baseline_owned_bytes),
      static_cast<unsigned long long>(after.peak_accounted_bytes),
      static_cast<unsigned long long>(governed.report.counters.peak_staging_bytes));
  std::printf("rank %d: heap_peak=%lld\n", mpi.worldRank(), static_cast<long long>(heap_peak));
  std::fflush(stdout);
  // The reservation covers the real bytes: state exactly, staging at its peak.
  assert(after.baseline_owned_bytes == owned);
  assert(after.peak_accounted_bytes >= owned + governed.report.counters.peak_staging_bytes);
  // Measured heap: everything beyond a fixed allowance for the manifest, the
  // report and metadata strings was reserved.
  assert(heap_peak <= static_cast<std::int64_t>(after.peak_accounted_bytes) + 1024 * 1024);
  // Same result with and without a governor.
  assert(plain.state.particle_sidecar.particle_id == governed.state.particle_sidecar.particle_id);
  assert(plain.state.particles.position_x_comoving == governed.state.particles.position_x_comoving);
  assert(plain.state.gas_cells.gas_cell_id == governed.state.gas_cells.gas_cell_id);

  // Refusal: staging does not fit, and every rank throws.
  // The second limit admits staging but not the whole state.
  for (const std::uint64_t limit : {std::uint64_t{4096}, after.peak_accounted_bytes - owned / 2U}) {
    cosmosim::core::MemoryGovernor small(cosmosim::core::MemoryGovernorPolicy{.hard_limit_bytes = limit});
    options.memory_governor = &small;
    int refused = 0;
    try {
      (void)cosmosim::io::readDistributedGadgetArepoHdf5Ic(path, config, mpi, options);
    } catch (const std::exception& error) {
      std::printf("rank %d: refused at %llu: %s\n", mpi.worldRank(), static_cast<unsigned long long>(limit), error.what());
      refused = 1;
    }
    int everyone = 0;
    MPI_Allreduce(&refused, &everyone, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    assert(everyone == 1);
    assert(small.snapshot().peak_accounted_bytes <= limit);
  }

  MPI_Barrier(MPI_COMM_WORLD);
  if (mpi.isRoot()) std::filesystem::remove(path);
  MPI_Finalize();
  return 0;
}

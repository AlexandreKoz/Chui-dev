#include "workflows/internal/halo_catalogue_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "cosmosim/analysis/halo_catalogue.hpp"
#include "cosmosim/core/checked_arithmetic.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_mode.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/gravity_source_ownership.hpp"

namespace cosmosim::workflows::internal {
namespace {

// Ranks of one run share a byte order and a build.
static_assert(std::is_trivially_copyable_v<analysis::CatalogueRecord>);

[[nodiscard]] double softeningCode(const core::SimulationConfig& config, core::ParticleSpecies species) {
  const auto& numerics = config.numerics;
  double kpc = -1.0;
  switch (species) {
    case core::ParticleSpecies::kGas: kpc = numerics.gravity_softening_gas_kpc_comoving; break;
    case core::ParticleSpecies::kDarkMatter: kpc = numerics.gravity_softening_dark_matter_kpc_comoving; break;
    case core::ParticleSpecies::kStar: kpc = numerics.gravity_softening_star_kpc_comoving; break;
    case core::ParticleSpecies::kBlackHole: kpc = numerics.gravity_softening_black_hole_kpc_comoving; break;
    default: break;
  }
  if (!(kpc > 0.0)) kpc = numerics.gravity_softening_kpc_comoving;
  return core::comovingMpcToCode(config, kpc * 1.0e-3);
}

[[nodiscard]] std::vector<analysis::CatalogueRecord> localRecords(const core::SimulationConfig& config,
                                                                  const core::SimulationState& state,
                                                                  const parallel::MpiContext& mpi) {
  const auto rows = selectAuthoritativeGravitySourceRows(
      state, static_cast<std::uint32_t>(mpi.worldRank()),
      static_cast<std::uint32_t>(std::max(mpi.worldSize(), 1)), "halo catalogue");
  std::vector<analysis::CatalogueRecord> records;
  records.reserve(rows.particle_rows.size() + rows.gas_cell_rows.size());
  for (const std::uint32_t row : rows.particle_rows) {
    const auto species = static_cast<core::ParticleSpecies>(state.particleSpeciesTag(row));
    analysis::SubfindSpecies kind;
    if (species == core::ParticleSpecies::kDarkMatter) {
      kind = analysis::SubfindSpecies::kDarkMatter;
    } else if (species == core::ParticleSpecies::kStar && config.analysis.halo_include_stars) {
      kind = analysis::SubfindSpecies::kStar;
    } else if (species == core::ParticleSpecies::kBlackHole && config.analysis.halo_include_black_holes) {
      kind = analysis::SubfindSpecies::kBlackHole;
    } else {
      continue;  // neutrinos, tracers and excluded species
    }
    const std::uint64_t id = state.particle_sidecar.particle_id[row];
    if (!(state.particles.mass_code[row] > 0.0)) continue;
    records.push_back({.id = id,
                       .species = static_cast<std::uint32_t>(kind),
                       .position_comoving = {state.particles.position_x_comoving[row],
                                             state.particles.position_y_comoving[row],
                                             state.particles.position_z_comoving[row]},
                       .velocity_peculiar = {state.particles.velocity_x_peculiar[row],
                                             state.particles.velocity_y_peculiar[row],
                                             state.particles.velocity_z_peculiar[row]},
                       .mass_code = state.particles.mass_code[row],
                       .thermal_energy_specific_code = 0.0,
                       .softening_comoving = softeningCode(config, species)});
  }
  if (!config.analysis.halo_include_gas) return records;
  for (const std::uint32_t cell : rows.gas_cell_rows) {
    const auto gas = authoritativeGasGravitySource(state, cell, "halo catalogue");
    if (!(gas.mass_code > 0.0)) continue;
    const std::uint64_t id = state.gas_cells.gas_cell_id.at(cell);
    records.push_back({.id = id,
                       .species = static_cast<std::uint32_t>(analysis::SubfindSpecies::kGas),
                       .position_comoving = {gas.x_comoving, gas.y_comoving, gas.z_comoving},
                       .velocity_peculiar = {state.gas_cells.velocity_x_peculiar.at(cell),
                                             state.gas_cells.velocity_y_peculiar.at(cell),
                                             state.gas_cells.velocity_z_peculiar.at(cell)},
                       .mass_code = gas.mass_code,
                       .thermal_energy_specific_code =
                           std::max(state.gas_cells.internal_energy_code.at(cell), 0.0),
                       .softening_comoving = softeningCode(config, core::ParticleSpecies::kGas)});
  }
  return records;
}

[[nodiscard]] analysis::CatalogueConfig catalogueConfig(const core::SimulationConfig& config,
                                                        const core::SimulationState& state,
                                                        const core::IntegratorState& integrator_state) {
  analysis::CatalogueConfig out;
  const std::array<double, 3> box = core::boxSizeCode(config);
  if (box[0] != box[1] || box[0] != box[2]) throw std::runtime_error("halo catalogue needs a cubic periodic box");
  const core::UnitSystem units = core::makeUnitSystem(
      config.units.length_unit, config.units.mass_unit, config.units.velocity_unit);
  const bool cosmological = core::buildModePolicy(config.mode).cosmological_comoving_frame;
  const double a = cosmological ? integrator_state.current_scale_factor : 1.0;
  out.subfind.unbinding.gravitational_constant_code = core::newtonGravitationalConstantCode(units);
  out.subfind.unbinding.scale_factor = a;
  if (cosmological) {
    const core::LambdaCdmBackground background(core::cosmologyBackgroundConfigFromSimulation(config));
    out.subfind.unbinding.hubble_rate_code = background.hubbleSi(a) * units.timeSiPerCode();
  }
  out.subfind.unbinding.box_size_comoving = box[0];
  out.subfind.unbinding.min_bound_count = analysis::k_min_subhalo_members;
  out.linking_length_factor = config.analysis.halo_fof_linking_length_factor;
  out.min_group_dark_matter = static_cast<std::size_t>(std::max(config.analysis.halo_fof_min_group_size, 1));
  out.run_name = config.output.run_name;
  out.normalized_config_hash = state.metadata.normalized_config_hash;
  out.step_index = integrator_state.step_index;
  out.scale_factor = a;
  return out;
}

[[nodiscard]] core::MemoryReservation reserve(const RuntimeServices& services, std::uint64_t bytes,
                                              const char* label) {
  core::MemoryReservation reservation;
  if (services.memory_governor != nullptr && bytes > 0U) {
    reservation = services.memory_governor->reserve(core::MemoryClass::kDiagnostic, bytes, label);
    reservation.commit();
  }
  return reservation;
}

}  // namespace

void writeHaloCatalogueIfEnabled(const core::SimulationConfig& config, const core::SimulationState& state,
                                 const core::IntegratorState& integrator_state, const RuntimeServices& services,
                                 const std::filesystem::path& shared_run_directory) {
  if (!config.analysis.enable_halo_workflow) return;
  const parallel::MpiContext& mpi = services.mpi_context;
  const FailureCoordinator failures(services);
  constexpr std::size_t k_record = sizeof(analysis::CatalogueRecord);

  std::exception_ptr failure;
  core::MemoryReservation local_lease;
  std::vector<std::uint8_t> wire;
  try {
    const std::uint64_t upper = static_cast<std::uint64_t>(state.particles.size()) + state.cells.size();
    local_lease = reserve(services,
                          core::checkedMemoryBytesMultiply(upper, 2U * k_record + 8U, "analysis.halo_catalogue.local"),
                          "analysis.halo_catalogue.local");
    const std::vector<analysis::CatalogueRecord> records = localRecords(config, state, mpi);
    wire.resize(records.size() * k_record);
    if (!records.empty()) std::memcpy(wire.data(), records.data(), wire.size());
  } catch (...) { failure = std::current_exception(); }
  failures.rethrowCollectiveFailure(failure, "halo catalogue members");

  // The assembling rank admits the whole population before it is sent.
  const std::uint64_t total = mpi.allreduceSumUint64(wire.size() / k_record);
  core::MemoryReservation root_lease;
  try {
    if (mpi.isRoot()) {
      root_lease = reserve(services,
                           core::checkedMemoryBytesMultiply(total, analysis::k_catalogue_root_bytes_per_member,
                                                            "analysis.halo_catalogue.assembly"),
                           "analysis.halo_catalogue.assembly");
    }
  } catch (...) { failure = std::current_exception(); }
  failures.rethrowCollectiveFailure(failure, "halo catalogue assembly memory");

  const std::vector<std::uint8_t> gathered = mpi.gatherBytesToRoot(wire, 0);
  try {
    if (mpi.isRoot()) {
      if (gathered.size() != total * k_record) throw std::runtime_error("halo catalogue gather lost members");
      std::vector<analysis::CatalogueRecord> records(gathered.size() / k_record);
      if (!records.empty()) std::memcpy(records.data(), gathered.data(), gathered.size());
      analysis::HaloSubhaloCatalogue catalogue =
          analysis::buildHaloCatalogue(records, catalogueConfig(config, state, integrator_state));
      const std::filesystem::path directory = shared_run_directory / "analysis";
      const std::string& stem = config.analysis.halo_catalog_stem;
      if (const auto previous = analysis::readPreviousTracers(
              directory, stem, integrator_state.step_index, catalogue.config.normalized_config_hash)) {
        analysis::linkToPrevious(catalogue, *previous);
      }
      analysis::writeHaloCatalogue(catalogue, directory, stem);
    }
  } catch (...) { failure = std::current_exception(); }
  failures.rethrowCollectiveFailure(failure, "halo catalogue assembly and publication");
}

void carryHaloCatalogueAcrossResume(const core::SimulationConfig& config, const parallel::MpiContext& mpi,
                                    const std::filesystem::path& checkpoint_path,
                                    const std::filesystem::path& shared_run_directory,
                                    std::uint64_t resumed_step, std::uint64_t config_hash) {
  if (!config.analysis.enable_halo_workflow) return;
  std::exception_ptr failure;
  try {
    if (mpi.isRoot()) {
      analysis::carryPreviousCatalogue(checkpoint_path.parent_path() / "analysis", shared_run_directory / "analysis",
                                       config.analysis.halo_catalog_stem, resumed_step + 1U, config_hash);
    }
  } catch (...) { failure = std::current_exception(); }
  mpi.rethrowCollectivePreparationFailure(failure, "halo catalogue of the resumed run");
}

}  // namespace cosmosim::workflows::internal

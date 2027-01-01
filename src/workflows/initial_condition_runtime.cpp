#include "workflows/internal/initial_condition_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "workflows/internal/cartesian_gas_cell_layout.hpp"
#include "cosmosim/neutrinos/neutrino_particles.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/root_block_layout.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_mode.hpp"
#include "cosmosim/core/units.hpp"

namespace cosmosim::workflows::internal {
namespace {

constexpr std::size_t k_generated_particle_axis = 6;

[[nodiscard]] std::filesystem::path resolveConfigRelativePath(
    const core::FrozenConfig& frozen_config,
    const std::filesystem::path& candidate) {
  if (candidate.is_absolute()) {
    return candidate;
  }
  const std::filesystem::path source_path(
      frozen_config.provenance.source_name);
  if (!source_path.empty() && source_path.has_parent_path()) {
    return source_path.parent_path() / candidate;
  }
  return candidate;
}

// Bytes the state's own buffers hold.
[[nodiscard]] std::uint64_t stateOwnedBytes(const core::SimulationState& state) {
  return core::memoryReportBaselineOwnedBytes(core::collectSimulationMemoryReport(state));
}

// Runs `build`, which adds to the state, under a reservation of `forecast`
// bytes. What the state grew by then moves to the governor baseline.
template <typename Build>
void buildUnderReservation(core::SimulationState& state,
                           core::MemoryGovernor* governor,
                           std::uint64_t forecast,
                           std::string_view owner,
                           Build&& build) {
  if (governor == nullptr) {
    build();
    return;
  }
  core::MemoryReservation lease =
      governor->reserve(core::MemoryClass::kCanonicalPersistent, forecast, owner);
  lease.commit();
  const std::uint64_t before = stateOwnedBytes(state);
  build();
  const std::uint64_t after = stateOwnedBytes(state);
  lease.reconcileBaselineOwnedAndRelease(core::checkedMemoryBytesAdd(
      governor->snapshot().baseline_owned_bytes, after > before ? after - before : 0U,
      "startup state baseline"));
}

[[nodiscard]] io::IcReadResult loadInitialConditions(
    const core::FrozenConfig& frozen_config,
    const RuntimeServices& services) {
  const core::SimulationConfig& config = frozen_config.config;
  if (config.mode.ic_convention ==
      core::InitialConditionConvention::kGenerated) {
    // axis^2 dark-matter particles and axis gas cells, at most 512 bytes each.
    constexpr std::uint64_t k_records =
        k_generated_particle_axis * (k_generated_particle_axis + 1U);
    core::MemoryReservation lease;
    if (services.memory_governor != nullptr) {
      lease = services.memory_governor->reserve(
          core::MemoryClass::kCanonicalPersistent, k_records * 512U + 8192U,
          "workflow.generated_ic");
      lease.commit();
    }
    io::IcReadResult generated =
        io::convertGeneratedIsolatedIcToState(config, k_generated_particle_axis);
    if (lease.valid()) {
      lease.reconcileBaselineOwnedAndRelease(core::checkedMemoryBytesAdd(
          services.memory_governor->snapshot().baseline_owned_bytes,
          stateOwnedBytes(generated.state), "generated IC baseline"));
    }
    return generated;
  }

  io::IcImportOptions import_options{
      .require_velocities = true,
      .require_particle_ids = true,
      .allow_mass_table_fallback = true,
      .chunk_particle_count = static_cast<std::size_t>(
          config.mode.ic_chunk_particle_count),
      .manifest = nullptr,
      .memory_governor = services.memory_governor,
  };
  std::optional<io::IcManifest> loaded_manifest;
  std::filesystem::path ic_path;
  if (config.mode.ic_convention ==
      core::InitialConditionConvention::kManifestV1) {
    const std::filesystem::path manifest_path = resolveConfigRelativePath(
        frozen_config,
        std::filesystem::path(config.mode.ic_manifest_file));
    loaded_manifest = io::readIcManifestJson(manifest_path);
    for (std::filesystem::path& source_path : loaded_manifest->source_files) {
      if (source_path.is_relative()) {
        source_path = (manifest_path.parent_path() / source_path).lexically_normal();
      }
    }
    io::validateIcManifest(*loaded_manifest);
    ic_path = loaded_manifest->source_files.front();
    if (!config.mode.ic_file.empty() && config.mode.ic_file != "generated") {
      const std::filesystem::path configured_source =
          resolveConfigRelativePath(
              frozen_config, std::filesystem::path(config.mode.ic_file))
              .lexically_normal();
      if (configured_source != ic_path.lexically_normal()) {
        throw std::invalid_argument(
            "manifest-driven IC import has conflicting mode.ic_file and manifest source authority");
      }
    }
    import_options.manifest = &*loaded_manifest;
  } else {
    ic_path = resolveConfigRelativePath(
        frozen_config, std::filesystem::path(config.mode.ic_file));
  }

  if (services.mpi_context.worldSize() > 1) {
    return io::readDistributedGadgetArepoHdf5Ic(
        ic_path, config, services.mpi_context, import_options);
  }
  return io::readGadgetArepoHdf5Ic(ic_path, config, import_options);
}

void materializeRootHydroPatchIfMissing(
    core::SimulationState& state,
    const core::SimulationConfig& config,
    int world_rank) {
  if (state.cells.size() == 0U || state.patches.size() != 0U) {
    return;
  }

  // Build and validate the Cartesian geometry before publishing a non-empty
  // PatchSoa row. Gas-cell identity synchronization validates the complete
  // patch/cell ownership contract, so exposing a partially initialized patch
  // creates an invalid intermediate state. Non-Cartesian hydro states remain
  // valid without a synthetic PatchSoa owner and use parent-particle ownership.
  const CartesianGasCellLayoutBuildResult layout =
      buildCartesianGasCellRowLayout(state, config, CartesianGasCellLayoutContent::kSpecOnly);
  if (!layout.ok()) {
    return;
  }

  state.patches.resize(1U);
  // Generated ICs are materialized identically on every MPI rank and are only
  // compacted to their final owners afterwards.  Their synthetic root patch
  // must therefore have one deterministic global identity on every rank at
  // this stage; rank-qualified identities would make the startup SFC inputs
  // differ across ranks and can drive divergent collective sequences.
  const bool replicated_generated_state =
      config.mode.ic_convention == core::InitialConditionConvention::kGenerated;
  state.patches.patch_id[0] = replicated_generated_state
      ? 1ULL
      : static_cast<std::uint64_t>(world_rank) + 1ULL;
  state.patches.level[0] = 0;
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] =
      core::checkedIntegralNarrow<std::uint32_t>(
          state.cells.size(), "root hydro patch cell count");
  state.patches.owning_rank[0] = replicated_generated_state
      ? 0U
      : core::checkedIntegralNarrow<std::uint32_t>(
            world_rank, "root hydro patch owning rank");
  state.patches.origin_x_comoving[0] = layout.layout.spec.origin_x_comoving;
  state.patches.origin_y_comoving[0] = layout.layout.spec.origin_y_comoving;
  state.patches.origin_z_comoving[0] = layout.layout.spec.origin_z_comoving;
  state.patches.extent_x_comoving[0] =
      layout.layout.spec.cell_width_x_comoving *
      static_cast<double>(layout.layout.spec.nx);
  state.patches.extent_y_comoving[0] =
      layout.layout.spec.cell_width_y_comoving *
      static_cast<double>(layout.layout.spec.ny);
  state.patches.extent_z_comoving[0] =
      layout.layout.spec.cell_width_z_comoving *
      static_cast<double>(layout.layout.spec.nz);
  state.patches.cell_dim_x[0] =
      core::checkedIntegralNarrow<std::uint16_t>(
          layout.layout.spec.nx, "root hydro patch nx");
  state.patches.cell_dim_y[0] =
      core::checkedIntegralNarrow<std::uint16_t>(
          layout.layout.spec.ny, "root hydro patch ny");
  state.patches.cell_dim_z[0] =
      core::checkedIntegralNarrow<std::uint16_t>(
          layout.layout.spec.nz, "root hydro patch nz");

  if (state.cells.patch_index.size() != state.cells.size()) {
    state.cells.patch_index.resize(state.cells.size());
  }
  std::fill(state.cells.patch_index.begin(), state.cells.patch_index.end(), 0U);

  if (state.gas_cells.size() == state.cells.size()) {
    if (state.gas_cell_identity.empty()) {
      state.refreshGasCellIdentityMapFromSidecarLanes();
    } else {
      std::vector<core::GasCellIdentityRecord> records(
          state.gas_cell_identity.records().begin(),
          state.gas_cell_identity.records().end());
      for (core::GasCellIdentityRecord& record : records) {
        record.owning_patch_id = state.patches.patch_id[0];
      }
      state.replaceGasCellIdentityRecords(std::move(records));
    }
  }

  if (!state.patches.isConsistent() || !state.validateOwnershipInvariants()) {
    throw std::runtime_error(
        "materializeRootHydroPatchIfMissing produced an inconsistent root hydro patch");
  }
  state.bumpCellIndexGeneration();
}

// One root patch per fixed block this rank holds. Patch IDs and morton keys
// come from the block number, so they are the same on any rank count and the
// octants of different blocks never share a key.
void materializeRootBlockPatches(
    core::SimulationState& state,
    const core::SimulationConfig& config,
    std::uint64_t global_gas_cells,
    int world_rank) {
  const core::RootBlockLayout layout = core::makeRootBlockLayout(
      core::boxSizeCode(config), global_gas_cells,
      static_cast<std::uint32_t>(config.numerics.amr_root_block_cells));
  const std::size_t cell_count = state.cells.size();
  const std::uint64_t block_cells = layout.block_cells;
  const std::uint64_t cells_per_block = block_cells * block_cells * block_cells;
  if (cell_count % cells_per_block != 0U) {
    throw std::runtime_error("numerics.amr_root_block_cells: this rank does not hold whole blocks");
  }
  // (block number, position inside the block) gives the dense row order.
  std::vector<std::uint64_t> key(cell_count);
  for (std::size_t row = 0; row < cell_count; ++row) {
    const double x = state.cells.center_x_comoving[row];
    const double y = state.cells.center_y_comoving[row];
    const double z = state.cells.center_z_comoving[row];
    const std::uint64_t local =
        ((layout.cellIndex(z, 2) % block_cells) * block_cells + layout.cellIndex(y, 1) % block_cells) *
            block_cells + layout.cellIndex(x, 0) % block_cells;
    key[row] = layout.blockOrdinal(x, y, z) * cells_per_block + local;
  }
  std::vector<std::uint32_t> order(cell_count);
  std::iota(order.begin(), order.end(), 0U);
  std::sort(order.begin(), order.end(), [&key](std::uint32_t a, std::uint32_t b) { return key[a] < key[b]; });
  for (std::size_t row = 0; row < cell_count; ++row) {
    if (key[order[row]] % cells_per_block != row % cells_per_block ||
        key[order[row]] / cells_per_block != key[order[row - row % cells_per_block]] / cells_per_block) {
      throw std::runtime_error("numerics.amr_root_block_cells: a block has missing or repeated gas cells");
    }
  }
  state.reorderParticleBoundGasCells(order);

  const std::size_t patch_count = cell_count / cells_per_block;
  state.patches.resize(patch_count);
  std::vector<core::GasCellIdentityRecord> records(
      state.gas_cell_identity.records().begin(), state.gas_cell_identity.records().end());
  for (std::size_t patch = 0; patch < patch_count; ++patch) {
    const std::size_t first = patch * cells_per_block;
    const std::uint64_t ordinal = key[order[first]] / cells_per_block;
    const std::uint64_t bz = ordinal % layout.blocks[2];
    const std::uint64_t by = (ordinal / layout.blocks[2]) % layout.blocks[1];
    const std::uint64_t bx = ordinal / (layout.blocks[1] * layout.blocks[2]);
    const double width = static_cast<double>(block_cells) * layout.cell_width;
    state.patches.patch_id[patch] = ordinal + 1U;
    state.patches.level[patch] = 0;
    state.patches.parent_patch_id[patch] = 0U;
    state.patches.morton_key[patch] = ordinal;
    state.patches.first_cell[patch] = static_cast<std::uint32_t>(first);
    state.patches.cell_count[patch] = static_cast<std::uint32_t>(cells_per_block);
    state.patches.owning_rank[patch] = static_cast<std::uint32_t>(world_rank);
    state.patches.origin_x_comoving[patch] = static_cast<double>(bx) * width;
    state.patches.origin_y_comoving[patch] = static_cast<double>(by) * width;
    state.patches.origin_z_comoving[patch] = static_cast<double>(bz) * width;
    state.patches.extent_x_comoving[patch] = width;
    state.patches.extent_y_comoving[patch] = width;
    state.patches.extent_z_comoving[patch] = width;
    state.patches.cell_dim_x[patch] = static_cast<std::uint16_t>(block_cells);
    state.patches.cell_dim_y[patch] = static_cast<std::uint16_t>(block_cells);
    state.patches.cell_dim_z[patch] = static_cast<std::uint16_t>(block_cells);
    for (std::size_t row = first; row < first + cells_per_block; ++row) {
      state.cells.patch_index[row] = static_cast<std::uint32_t>(patch);
    }
  }
  // Records are matched by local row, which the reorder has just rebuilt.
  for (core::GasCellIdentityRecord& record : records) {
    record.owning_patch_id = state.patches.patch_id[state.cells.patch_index[record.local_cell_row]];
  }
  state.replaceGasCellIdentityRecords(std::move(records));
  if (!state.patches.isConsistent() || !state.validateOwnershipInvariants()) {
    throw std::runtime_error("materializeRootBlockPatches produced inconsistent root patches");
  }
  state.bumpCellIndexGeneration();
}

void finalizeStateMetadata(
    const core::FrozenConfig& frozen_config,
    core::SimulationState& state,
    int world_rank,
    bool restoring,
    std::uint64_t global_gas_cells,
    core::MemoryGovernor* memory_governor) {
  state.metadata.run_name = frozen_config.config.output.run_name;
  state.metadata.normalized_config_hash =
      frozen_config.provenance.config_hash;
  state.metadata.normalized_config_hash_hex =
      frozen_config.provenance.config_hash_hex;
  state.metadata.snapshot_stem = frozen_config.config.output.output_stem;
  state.metadata.restart_stem = frozen_config.config.output.restart_stem;

  const core::SimulationConfig& config = frozen_config.config;
  const core::ModePolicy mode_policy = core::buildModePolicy(config.mode);
  if (restoring) {
    if (!std::isfinite(state.metadata.scale_factor) ||
        state.metadata.scale_factor <= 0.0) {
      throw std::invalid_argument(
          "restart state carries an invalid cosmological scale factor");
    }
  } else if (mode_policy.cosmological_comoving_frame) {
    const double configured_a_begin = config.numerics.a_begin;
    if (!std::isfinite(configured_a_begin) || configured_a_begin <= 0.0) {
      throw std::invalid_argument(
          "cosmological initial conditions require a finite positive numerics.a_begin");
    }
    if (config.mode.ic_convention == core::InitialConditionConvention::kGenerated) {
      state.metadata.scale_factor = configured_a_begin;
    } else {
      if (!std::isfinite(state.metadata.scale_factor) ||
          state.metadata.scale_factor <= 0.0) {
        throw std::invalid_argument(
            "cosmological external initial conditions require authoritative positive scale-factor metadata");
      }
      const double scale = std::max({1.0, std::abs(configured_a_begin),
                                     std::abs(state.metadata.scale_factor)});
      if (std::abs(state.metadata.scale_factor - configured_a_begin) >
          1.0e-10 * scale) {
        throw std::invalid_argument(
            "cosmological IC scale factor disagrees with configured numerics.a_begin");
      }
    }
  } else {
    // Proper-coordinate/isolated runs are explicitly non-expanding.  Do not
    // infer a dimensionless scale factor from simulation time.
    state.metadata.scale_factor = 1.0;
  }
  state.rebuildSpeciesIndex();
  if (state.cells.size() == 0U || state.patches.size() != 0U) {
    return;
  }
  // The layout build holds sorted coordinates, faces, row maps and validation
  // markers beside the patch row and the gas identity map. Measured at about
  // 290 bytes per cell; test_integration_root_patch_memory_admission checks it.
  if (config.numerics.amr_root_block_cells > 0) {
    // Sort keys, the row order, the old-to-new maps, one lane copy at a time and
    // the rebuilt identity records live beside the patch rows.
    buildUnderReservation(
        state, memory_governor,
        core::checkedMemoryBytesAdd(
            core::checkedMemoryBytesMultiply(state.cells.size(), 320U, "root block patches"),
            core::checkedMemoryBytesMultiply(state.particles.size(), 24U, "root block patches"),
            "root block patches") + 4096U,
        "workflow.root_hydro_patch",
        [&] { materializeRootBlockPatches(state, config, global_gas_cells, world_rank); });
    return;
  }
  buildUnderReservation(
      state, memory_governor,
      core::checkedMemoryBytesAdd(
          core::checkedMemoryBytesMultiply(state.cells.size(), 320U, "root hydro patch"),
          core::checkedMemoryBytesMultiply(state.particles.size(), 8U, "root hydro patch"),
          "root hydro patch") + 4096U,
      "workflow.root_hydro_patch",
      [&] { materializeRootHydroPatchIfMissing(state, frozen_config.config, world_rank); });
}

}  // namespace

InitialConditionRuntime::InitialConditionRuntime(
    const core::FrozenConfig& frozen_config,
    const RuntimeServices& services) noexcept
    : m_frozen_config(frozen_config), m_services(services) {}

InitialConditionStartupResult InitialConditionRuntime::materialize(
    const ReferenceWorkflowOptions& options,
    const std::filesystem::path& run_directory) const {
  if (options.initial_state_override != nullptr &&
      options.restart_state_override != nullptr) {
    throw std::invalid_argument(
        "ReferenceWorkflowOptions cannot provide both initial_state_override and restart_state_override");
  }
  if (options.restart_state_override != nullptr &&
      !options.initial_particle_scheduler_identity_records.empty()) {
    throw std::invalid_argument(
        "ReferenceWorkflowOptions cannot override scheduler identity records while resuming a restart payload");
  }

  const auto ingestion_start = std::chrono::steady_clock::now();
  io::IcReadResult ic_result;
  const bool restoring = options.restart_state_override != nullptr;
  // A restart or caller-supplied state is copied: reserve the copy first, and
  // refuse on every rank together.
  const auto copyState = [&](const core::SimulationState& source) {
    std::exception_ptr copy_failure;
    try {
      buildUnderReservation(ic_result.state, m_services.memory_governor, stateOwnedBytes(source),
                            "workflow.startup_state_copy", [&] { ic_result.state = source; });
    } catch (...) {
      copy_failure = std::current_exception();
    }
    m_services.mpi_context.rethrowCollectivePreparationFailure(copy_failure, "startup state copy");
  };
  if (restoring) {
    copyState(options.restart_state_override->state);
    ic_result.report.defaulted_fields.push_back(
        "restart_state_override=checkpoint_payload");
  } else if (options.initial_state_override != nullptr) {
    copyState(*options.initial_state_override);
    ic_result.report.defaulted_fields.push_back(
        "initial_state_override=caller_supplied");
  } else {
    ic_result = loadInitialConditions(m_frozen_config, m_services);
  }

  const auto ingestion_end = std::chrono::steady_clock::now();
  const auto ingestion_duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
      ingestion_end - ingestion_start);
  if (ingestion_duration.count() > 0) {
    ic_result.report.counters.wall_time_nanoseconds =
        static_cast<std::uint64_t>(ingestion_duration.count());
  }

  std::filesystem::path manifest_path;
  if (ic_result.report.manifest.has_value()) {
    manifest_path = run_directory / "ic_manifest.json";
    if (m_services.mpi_context.isRoot()) {
      io::writeIcManifestJson(*ic_result.report.manifest, manifest_path);
    }
  }
  std::uint64_t global_gas_cells = 0U;
  if (m_frozen_config.config.numerics.amr_root_block_cells > 0) {
    global_gas_cells = m_services.mpi_context.allreduceSumUint64(ic_result.state.cells.size());
  }
  {
    // A refused reservation must stop every rank, not only the one over budget.
    std::exception_ptr metadata_failure;
    try {
      finalizeStateMetadata(
          m_frozen_config,
          ic_result.state,
          m_services.mpi_context.worldRank(),
          restoring,
          global_gas_cells,
          m_services.memory_governor);
    } catch (...) {
      metadata_failure = std::current_exception();
    }
    m_services.mpi_context.rethrowCollectivePreparationFailure(metadata_failure,
                                                               "startup state metadata");
  }
  // Corrective pass 04 (A01-09): cold-matter mass closure for the massive-
  // neutrino PM response. The PM hook multiplies the DEPOSITED cold field by
  // 1 + f_nu R(k); the deposited particles (dark matter, and gas or the DMO
  // baryon convention) must therefore carry Omega_cb = Omega_m - Omega_ncdm,
  // not the total Omega_m (which would double count the neutrino mass). The
  // IC header Omega0 is the TOTAL matter density (checked against
  // cosmology.omega_matter by the reader); the particle mass sum is checked
  // here against the COLD density. External ICs only (generated toy ICs have
  // no cosmological mass normalization). Collective.
  {
    const core::SimulationConfig& config = m_frozen_config.config;
    const bool pm_hook = config.extended.neutrinos.method == core::NeutrinoMethodConfig::kTransferRatio ||
                         config.extended.neutrinos.method == core::NeutrinoMethodConfig::kLinearResponse;
    std::exception_ptr closure_failure;
    double local_mass_code = 0.0;
    const bool particles = neutrinos::usesNeutrinoParticles(config);
    const bool applies = !restoring && (pm_hook || particles) &&
                         core::buildModePolicy(config.mode).cosmological_comoving_frame &&
                         config.mode.ic_convention != core::InitialConditionConvention::kGenerated;
    if (applies) {
      for (std::size_t i = 0; i < ic_result.state.particles.size(); ++i) {
        // Neutrino particles are checked against their own density below.
        if (ic_result.state.particleSpeciesTag(i) ==
            static_cast<std::uint32_t>(core::ParticleSpecies::kNeutrino)) continue;
        local_mass_code += ic_result.state.particles.mass_code[i];
      }
      for (const double m : ic_result.state.cells.mass_code) local_mass_code += m;
    }
    double global_mass_code = local_mass_code;
    if (applies) {
      std::vector<double> sum{local_mass_code};
      if (m_services.mpi_context.isEnabled() && m_services.mpi_context.worldSize() > 1) {
        m_services.mpi_context.allreduceSumDoublesInPlace(sum);
      }
      global_mass_code = sum[0];
      try {
        const core::LambdaCdmBackground background(core::cosmologyBackgroundConfigFromSimulation(config));
        const core::UnitSystem units = core::makeUnitSystem(config.units.length_unit, config.units.mass_unit,
                                                             config.units.velocity_unit);
        constexpr double k_mpc_m = 3.0856775814913673e22;
        const double volume_m3 = config.cosmology.box_size_x_mpc_comoving * k_mpc_m *
                                 config.cosmology.box_size_y_mpc_comoving * k_mpc_m *
                                 config.cosmology.box_size_z_mpc_comoving * k_mpc_m;
        const double mean_kg = global_mass_code * units.mass_si_per_code / volume_m3;
        const double rho_crit0 = background.criticalDensity0Si();
        const double omega_particles = mean_kg / rho_crit0;
        const double omega_cb = background.coldMatterDensityParameter0();
        if (std::abs(omega_particles - omega_cb) > 1.0e-4 * omega_cb) {
          const bool total = std::abs(omega_particles - config.cosmology.omega_matter) <=
                             1.0e-4 * config.cosmology.omega_matter;
          throw std::runtime_error(
              "massive-neutrino PM response: IC particle mass corresponds to Omega = " +
              std::to_string(omega_particles) + " but the deposited cold field must carry Omega_cb = " +
              std::to_string(omega_cb) +
              (total ? " (the ICs carry the TOTAL Omega_m including Omega_ncdm; rescale the cold particle masses)"
                     : " (cold mass normalization mismatch)") +
              "; refused");
        }
      } catch (...) {
        closure_failure = std::current_exception();
      }
    }
    m_services.mpi_context.rethrowCollectivePreparationFailure(closure_failure,
                                                               "neutrino cold-mass closure");
  }
  // A9 (EXP-N04): the file gives each neutrino marker its position, bulk
  // velocity and rest mass. Eigenstate = particle ID modulo the number of
  // masses; the thermal momentum is a pure function of (seed, ID).
  if (!restoring && neutrinos::usesNeutrinoParticles(m_frozen_config.config)) {
    const core::SimulationConfig& config = m_frozen_config.config;
    core::SimulationState& state = ic_result.state;
    std::exception_ptr neutrino_failure;
    std::vector<double> mass_by_eigenstate;
    try {
      const neutrinos::NeutrinoParticleModel model = neutrinos::makeNeutrinoParticleModel(config);
      mass_by_eigenstate.assign(model.masses_ev.size(), 0.0);
      const double a = state.metadata.scale_factor;
      for (std::size_t i = 0; i < state.particles.size(); ++i) {
        if (state.particleSpeciesTag(i) != static_cast<std::uint32_t>(core::ParticleSpecies::kNeutrino)) continue;
        const std::uint64_t id = state.particle_sidecar.particle_id[i];
        const std::array<double, 3> thermal = model.thermalVelocityCode(id, a);
        state.particles.velocity_x_peculiar[i] += thermal[0];
        state.particles.velocity_y_peculiar[i] += thermal[1];
        state.particles.velocity_z_peculiar[i] += thermal[2];
        mass_by_eigenstate[model.eigenstate(id)] += state.particles.mass_code[i];
      }
    } catch (...) { neutrino_failure = std::current_exception(); }
    m_services.mpi_context.rethrowCollectivePreparationFailure(neutrino_failure, "neutrino particle sampling");
    if (m_services.mpi_context.isEnabled() && m_services.mpi_context.worldSize() > 1) {
      m_services.mpi_context.allreduceSumDoublesInPlace(mass_by_eigenstate);
    }
    std::exception_ptr density_failure;
    try {
      const neutrinos::NeutrinoParticleModel model = neutrinos::makeNeutrinoParticleModel(config);
      const core::UnitSystem units = core::makeUnitSystem(config.units.length_unit, config.units.mass_unit,
                                                          config.units.velocity_unit);
      constexpr double k_mpc_m = 3.0856775814913673e22;
      const double volume_m3 = config.cosmology.box_size_x_mpc_comoving * k_mpc_m *
                               config.cosmology.box_size_y_mpc_comoving * k_mpc_m *
                               config.cosmology.box_size_z_mpc_comoving * k_mpc_m;
      for (std::size_t g = 0; g < mass_by_eigenstate.size(); ++g) {
        const double found = mass_by_eigenstate[g] * units.mass_si_per_code / volume_m3;
        const double expected = neutrinos::neutrinoRestMassDensitySi(model.masses_ev[g], model.temperature_k);
        if (std::abs(found - expected) > 1.0e-4 * expected) {
          throw std::runtime_error(
              "neutrino particles of mass eigenstate " + std::to_string(g) + " (ID modulo " +
              std::to_string(mass_by_eigenstate.size()) + ") carry " + std::to_string(found / expected) +
              " of the background rest-mass density; refused");
        }
      }
    } catch (...) { density_failure = std::current_exception(); }
    m_services.mpi_context.rethrowCollectivePreparationFailure(density_failure, "neutrino particle mass closure");
  }
  const io::IcImportCounters& counters = ic_result.report.counters;
  m_services.profiler.recordEvent(core::RuntimeEvent{
      .event_kind = "io.ic_ingestion.summary",
      .severity = core::RuntimeEventSeverity::kInfo,
      .subsystem = "io.initial_conditions",
      .message = "initial-condition ingestion completed with explicit provenance and bounded staging counters",
      .payload = {{"provenance_authority", ic_result.report.provenance_authority},
                  {"files_assigned", std::to_string(counters.files_assigned)},
                  {"chunks_assigned", std::to_string(counters.chunks_assigned)},
                  {"source_file_open_count", std::to_string(counters.source_file_open_count)},
                  {"source_dataset_open_count", std::to_string(counters.source_dataset_open_count)},
                  {"full_file_hash_pass_count", std::to_string(counters.full_file_hash_pass_count)},
                  {"source_identity_validation_count", std::to_string(counters.source_identity_validation_count)},
                  {"routing_batch_count", std::to_string(counters.routing_batch_count)},
                  {"reader_batches_assigned", std::to_string(counters.reader_batches_assigned)},
                  {"reader_records_assigned", std::to_string(counters.reader_records_assigned)},
                  {"reader_record_imbalance", std::to_string(counters.reader_record_imbalance)},
                  {"main_exchange_count", std::to_string(counters.main_exchange_count)},
                  {"exact_audit_exchange_count", std::to_string(counters.exact_audit_exchange_count)},
                  {"distributed_id_audit_round_count", std::to_string(counters.distributed_id_audit_round_count)},
                  {"logical_consensus_phase_count", std::to_string(counters.logical_consensus_phase_count)},
                  {"routing_logical_consensus_phase_count", std::to_string(counters.routing_logical_consensus_phase_count)},
                  {"collective_phase_count", std::to_string(counters.collective_phase_count)},
                  {"routing_collective_phase_count", std::to_string(counters.routing_collective_phase_count)},
                  {"mpi_collective_call_count", std::to_string(counters.mpi_collective_call_count)},
                  {"routing_mpi_collective_call_count", std::to_string(counters.routing_mpi_collective_call_count)},
                  {"nonrouting_mpi_collective_call_count", std::to_string(counters.nonrouting_mpi_collective_call_count)},
                  {"mpi_allreduce_call_count", std::to_string(counters.mpi_allreduce_call_count)},
                  {"mpi_bcast_call_count", std::to_string(counters.mpi_bcast_call_count)},
                  {"mpi_gather_call_count", std::to_string(counters.mpi_gather_call_count)},
                  {"mpi_gatherv_call_count", std::to_string(counters.mpi_gatherv_call_count)},
                  {"mpi_alltoall_call_count", std::to_string(counters.mpi_alltoall_call_count)},
                  {"mpi_alltoallv_call_count", std::to_string(counters.mpi_alltoallv_call_count)},
                  {"collectives_per_million_records", std::to_string(counters.collectives_per_million_records)},
                  {"wall_time_nanoseconds", std::to_string(counters.wall_time_nanoseconds)},
                  {"logical_metadata_bytes_read", std::to_string(counters.logical_metadata_bytes_read)},
                  {"hash_bytes_read", std::to_string(counters.hash_bytes_read)},
                  {"logical_payload_bytes_read", std::to_string(counters.logical_payload_bytes_read)},
                  {"converted_payload_bytes", std::to_string(counters.converted_payload_bytes)},
                  {"bytes_serialized", std::to_string(counters.bytes_serialized)},
                  {"manifest_metadata_bytes_communicated", std::to_string(counters.manifest_metadata_bytes_communicated)},
                  {"bytes_read", std::to_string(counters.bytes_read)},
                  {"records_converted", std::to_string(counters.records_converted)},
                  {"periodic_coordinate_components_wrapped", std::to_string(counters.periodic_coordinate_components_wrapped)},
                  {"records_routed", std::to_string(counters.records_routed)},
                  {"bytes_sent", std::to_string(counters.bytes_sent)},
                  {"bytes_received", std::to_string(counters.bytes_received)},
                  {"peak_staging_bytes", std::to_string(counters.peak_staging_bytes)},
                  {"final_local_particle_count", std::to_string(counters.final_local_particle_count)},
                  {"already_partitioned", ic_result.report.already_partitioned ? "true" : "false"}},
  });
  const bool already_partitioned = ic_result.report.already_partitioned;
  return InitialConditionStartupResult{
      .state = std::move(ic_result.state),
      .import_report = std::move(ic_result.report),
      .manifest_path = std::move(manifest_path),
      .restoring_from_restart = restoring,
      .already_partitioned = already_partitioned,
  };
}

}  // namespace cosmosim::workflows::internal

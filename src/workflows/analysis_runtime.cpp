#include "cosmosim/workflows/gravity_source_ownership.hpp"
#include "cosmosim/workflows/analysis_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/analysis/diagnostics.hpp"
#include "cosmosim/analysis/halo_workflow.hpp"
#include "cosmosim/analysis/zoom_contamination.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/profiling.hpp"
#include "cosmosim/core/simulation_mode.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/neutrinos/neutrino_particles.hpp"
#include "cosmosim/neutrinos/species_power_spectrum.hpp"
#include "cosmosim/observables/lightcone_product.hpp"
#include "cosmosim/observables/observable_pipeline.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/workflows/runtime_services.hpp"
#include "workflows/internal/runtime_stage_resource_access.hpp"
#include "workflows/internal/optional_diagnostic_cadence.hpp"

namespace cosmosim::workflows {
namespace {

class AnalysisRuntimeImpl final : public AnalysisRuntime {
 public:
  AnalysisRuntimeImpl(
      const core::SimulationConfig& config,
      std::vector<std::string>& stage_sequence,
      const RuntimeServices& services)
      : m_config(config),
        m_stage_sequence(&stage_sequence),
        m_services(services),
        m_diagnostics(config, services.memory_governor) {
    // CHUI-EXT-PHYS-REF-v1 I05: read-only inline observables (admission in
    // validateExtendedPhysicsConfig: species lanes, products; collective over ranks).
    if (config.extended.observables.enabled) {
      m_observables = std::make_unique<observables::ObservablePipeline>(config, &m_services.mpi_context,
                                                                      m_services.memory_governor);
    }
    if (config.extended.lightcone.enabled) {
      m_lightcone = std::make_unique<observables::LightconeRecorder>(config, &m_services.mpi_context);
    }
  }

  [[nodiscard]] std::uint64_t estimateRequiredIncrementalBytes(
      const core::SimulationState& state, std::uint64_t completed_step) const override {
    if (!m_config.analysis.enable_diagnostics ||
        completed_step % static_cast<std::uint64_t>(
            m_config.analysis.run_health_interval_steps) != 0U) {
      return 0U;
    }
    return m_diagnostics.estimateBundleIncrementalBytes(
        analysis::DiagnosticClass::kRunHealth, state);
  }

  void audit(AnalysisStageView& view) override {
    view.requireFresh();
    const core::StepContext& context = internal::RuntimeStageAccess::analysisContext(
        view,
        {{RuntimeResourceKey::kDiagnostics, RuntimeResourceAccessMode::kWrite}});
    const auto canonical = core::StageScheduler::kickDriftKickOrder();
    // A rejected global step leaves a partial trace. Its retry opens the SAME
    // step index again with a strictly shorter interval; only that drops the
    // partial trace. Every other deviation from the order still fails.
    const std::size_t partial = m_audited_stage_count % canonical.size();
    if (partial != 0U && context.stage == canonical.front() &&
        context.integrator_state.step_index == m_audited_step_index &&
        context.integrator_state.dt_time_code < m_audited_step_dt_time_code) {
      m_stage_sequence->resize(m_stage_sequence->size() - partial);
      m_audited_stage_count -= partial;
    }
    if (context.stage == canonical.front()) {
      m_audited_step_index = context.integrator_state.step_index;
      m_audited_step_dt_time_code = context.integrator_state.dt_time_code;
    }
    if (context.stage != canonical[m_audited_stage_count % canonical.size()]) {
      throw std::logic_error("runtime audit observed a noncanonical KDK stage order");
    }
    // Validate every stage, retain only sixteen recent complete step traces.
    // Lifetime stage totals live in the existing counter registry.
    constexpr std::size_t k_recent_stage_limit = 128U;
    if (m_stage_sequence->size() == k_recent_stage_limit) {
      m_stage_sequence->erase(m_stage_sequence->begin(),
          m_stage_sequence->begin() + static_cast<std::ptrdiff_t>(canonical.size()));
    }
    ++m_audited_stage_count;
    m_services.profiler.counters().addCount("runtime.audited_stage_count");
    m_stage_sequence->push_back(
        std::string(core::integrationStageName(context.stage)));
  }

  // A9 (EXP-N05-b): neutrino density profiles around the friends-of-friends
  // haloes of the clustered matter. Collective; rank zero writes one CSV.
  void reportNeutrinoParticles(const core::StepContext& context, std::uint64_t step, double scale_factor) {
    const core::SimulationState& state = context.state;
    const parallel::MpiContext& mpi = m_services.mpi_context;
    const auto rank = static_cast<std::uint32_t>(mpi.worldRank());
    const neutrinos::NeutrinoParticleModel model = neutrinos::makeNeutrinoParticleModel(m_config);
    const bool delta_f = m_config.extended.neutrinos.method == core::NeutrinoMethodConfig::kDeltaF;
    const double light_speed = model.lightSpeedCode();

    std::vector<double> x, y, z, vx, vy, vz, mass;
    std::vector<std::uint32_t> tags;
    std::vector<std::uint64_t> ids;
    std::vector<std::array<double, 3>> nu_positions;
    std::vector<double> nu_masses;
    neutrinos::NeutrinoWeightStatistics weights;
    weights.minimum = std::numeric_limits<double>::infinity();
    weights.maximum = -std::numeric_limits<double>::infinity();
    std::exception_ptr preparation_failure;
    try {
      for (std::size_t i = 0; i < state.particles.size(); ++i) {
        if (state.particleOwningRank(i) != rank) continue;
        const std::uint32_t tag = state.particleSpeciesTag(i);
        const std::array<double, 3> u{state.particles.velocity_x_peculiar[i], state.particles.velocity_y_peculiar[i],
                                      state.particles.velocity_z_peculiar[i]};
        if (tag == static_cast<std::uint32_t>(core::ParticleSpecies::kNeutrino)) {
          const std::uint64_t id = state.particle_sidecar.particle_id[i];
          const double u_squared = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
          double gravitating = state.particles.mass_code[i] * neutrinos::relativisticGamma(u_squared, light_speed);
          double weight = 1.0;
          if (delta_f) {
            weight = model.weight(id, u_squared, scale_factor,
                                  state.particle_sidecar.neutrino_density_contrast.at(i));
            gravitating *= weight;
          }
          weights.count += 1.0;
          weights.sum += weight;
          weights.sum_sq += weight * weight;
          weights.minimum = std::min(weights.minimum, weight);
          weights.maximum = std::max(weights.maximum, weight);
          nu_positions.push_back({state.particles.position_x_comoving[i], state.particles.position_y_comoving[i],
                                  state.particles.position_z_comoving[i]});
          nu_masses.push_back(gravitating);
          continue;
        }
        x.push_back(state.particles.position_x_comoving[i]);
        y.push_back(state.particles.position_y_comoving[i]);
        z.push_back(state.particles.position_z_comoving[i]);
        vx.push_back(u[0]);
        vy.push_back(u[1]);
        vz.push_back(u[2]);
        mass.push_back(state.particles.mass_code[i]);
        tags.push_back(tag);
        ids.push_back(state.particle_sidecar.particle_id[i]);
      }
    } catch (...) { preparation_failure = std::current_exception(); }
    FailureCoordinator(m_services).rethrowCollectiveFailure(preparation_failure, "neutrino particle report inputs");
    if (m_config.extended.neutrinos.spectrum_mesh != 0U) {
      writeNeutrinoSpectrum(state, step, scale_factor, delta_f, nu_positions, nu_masses, weights);
    }
    if (m_config.extended.neutrinos.profile_bins == 0U) return;

    analysis::HaloParticleView view;
    view.position_x_comoving = x;
    view.position_y_comoving = y;
    view.position_z_comoving = z;
    view.velocity_x_peculiar = vx;
    view.velocity_y_peculiar = vy;
    view.velocity_z_peculiar = vz;
    view.mass_code = mass;
    view.species_tag = tags;
    view.particle_id = ids;
    view.normalized_config_hash = state.metadata.normalized_config_hash;
    analysis::FofConfig fof;
    fof.linking_length_factor_mean_interparticle = m_config.analysis.halo_fof_linking_length_factor;
    fof.min_group_size = static_cast<std::uint64_t>(std::max(m_config.analysis.halo_fof_min_group_size, 1));
    fof.include_gas = m_config.analysis.halo_include_gas;
    fof.include_stars = m_config.analysis.halo_include_stars;
    fof.include_black_holes = m_config.analysis.halo_include_black_holes;
    const analysis::DistributedHaloCatalogResult found = analysis::FofHaloFinder(fof).buildDistributedCatalogFromView(
        view, m_config, mpi, step, scale_factor);

    // Root owns the catalogue; every rank needs the identifiers and centres.
    std::vector<std::uint8_t> packed;
    if (found.has_global_catalog) {
      for (const analysis::HaloCatalogEntry& halo : found.root_catalog.halos) {
        std::array<std::uint8_t, sizeof(std::uint64_t) + 3U * sizeof(double)> row{};
        std::memcpy(row.data(), &halo.halo_id, sizeof(std::uint64_t));
        std::memcpy(row.data() + sizeof(std::uint64_t), halo.center_of_mass_comov.data(), 3U * sizeof(double));
        packed.insert(packed.end(), row.begin(), row.end());
      }
    }
    packed = mpi.broadcastBytesFromRoot(packed, found.root_rank);
    constexpr std::size_t k_row = sizeof(std::uint64_t) + 3U * sizeof(double);
    std::vector<std::uint64_t> halo_ids(packed.size() / k_row);
    std::vector<std::array<double, 3>> centres(halo_ids.size());
    for (std::size_t h = 0; h < halo_ids.size(); ++h) {
      std::memcpy(&halo_ids[h], packed.data() + h * k_row, sizeof(std::uint64_t));
      std::memcpy(centres[h].data(), packed.data() + h * k_row + sizeof(std::uint64_t), 3U * sizeof(double));
    }

    const auto& nu = m_config.extended.neutrinos;
    const std::vector<double> edges = neutrinos::logarithmicShellEdges(
        core::comovingMpcToCode(m_config, nu.profile_r_min_mpc_comoving),
        core::comovingMpcToCode(m_config, nu.profile_r_max_mpc_comoving), nu.profile_bins);
    const std::array<double, 3> box = core::boxSizeCode(m_config);
    std::vector<neutrinos::NeutrinoShellSums> sums(centres.size() * edges.size());
    std::vector<double> flat(sums.size() * 3U, 0.0);
    std::exception_ptr accumulation_failure;
    try {
      neutrinos::accumulateHaloShells(centres, nu_positions, nu_masses, box, edges, sums);
      for (std::size_t i = 0; i < sums.size(); ++i) {
        flat[3U * i] = sums[i].count;
        flat[3U * i + 1U] = sums[i].mass;
        flat[3U * i + 2U] = sums[i].mass_sq;
      }
    } catch (...) { accumulation_failure = std::current_exception(); }
    FailureCoordinator(m_services).rethrowCollectiveFailure(accumulation_failure, "neutrino halo profile shells");
    if (mpi.isEnabled() && mpi.worldSize() > 1 && !flat.empty()) mpi.allreduceSumDoublesInPlace(flat);

    std::exception_ptr publication_failure;
    if (mpi.isRoot()) {
      try {
        for (std::size_t i = 0; i < sums.size(); ++i) sums[i] = {flat[3U * i], flat[3U * i + 1U], flat[3U * i + 2U]};
        const double mean_density = neutrinoMeanDensityCode(scale_factor);
        const std::filesystem::path directory =
            std::filesystem::path(m_config.output.output_directory) / m_config.output.run_name / "diagnostics";
        std::filesystem::create_directories(directory);
        std::ostringstream name;
        name << "neutrino_halo_profile_step" << std::setw(8) << std::setfill('0') << step << ".csv";
        std::ofstream out(directory / name.str(), std::ios::trunc);
        out << neutrinos::formatHaloProfileCsv(halo_ids, edges, sums, mean_density, delta_f,
                                               box[0] / m_config.numerics.treepm_pm_grid_nx, scale_factor);
        out.close();
        if (!out) throw std::runtime_error("cannot write " + (directory / name.str()).string());
      } catch (...) { publication_failure = std::current_exception(); }
    }
    FailureCoordinator(m_services).rethrowCollectiveFailure(publication_failure, "neutrino halo profile publication");
  }

  // Comoving energy-mass density of the neutrino background, code units.
  [[nodiscard]] double neutrinoMeanDensityCode(double scale_factor) const {
    const core::LambdaCdmBackground background(core::cosmologyBackgroundConfigFromSimulation(m_config));
    const core::UnitSystem units = core::makeUnitSystem(
        m_config.units.length_unit, m_config.units.mass_unit, m_config.units.velocity_unit);
    return background.totalMassiveNeutrinoDensityParameter(scale_factor) *
        scale_factor * scale_factor * scale_factor * background.criticalDensity0Si() *
        units.length_si_per_code * units.length_si_per_code * units.length_si_per_code / units.mass_si_per_code;
  }

  // A9 (EXP-N05-b): matter, cross and neutrino spectra of the particle methods.
  // Every rank deposits on the full spectrum_mesh^3 grid, the grids are summed,
  // and rank zero runs the serial reference FFT. Collective.
  void writeNeutrinoSpectrum(const core::SimulationState& state, std::uint64_t step, double scale_factor,
                             bool delta_f, std::span<const std::array<double, 3>> nu_positions, std::span<const double> nu_masses,
                             neutrinos::NeutrinoWeightStatistics weights) {
    const parallel::MpiContext& mpi = m_services.mpi_context;
    const std::size_t n = m_config.extended.neutrinos.spectrum_mesh;
    const std::array<double, 3> box = core::boxSizeCode(m_config);
    if (box[0] != box[1] || box[0] != box[2]) {
      throw std::runtime_error("neutrinos.spectrum_mesh needs a cubic box");
    }
    const double volume = box[0] * box[0] * box[0];
    core::MemoryReservation reservation;
    neutrinos::SpeciesMesh cold_mesh;
    neutrinos::SpeciesMesh nu_mesh;
    // Sums over ranks: cold mass, cold mass^2, nu mass^2, nu count, weight, weight^2.
    std::vector<double> sums{0.0, 0.0, 0.0, weights.count, weights.sum, weights.sum_sq};
    const double nu_mean = neutrinoMeanDensityCode(scale_factor);
    std::exception_ptr deposit_failure;
    try {
      if (m_services.memory_governor != nullptr) {
        // Two real meshes on every rank and two complex FFT copies on the root.
        reservation = m_services.memory_governor->reserve(
            core::MemoryClass::kPhaseResident,
            static_cast<std::uint64_t>(n) * n * n * (2U * sizeof(double) + 4U * sizeof(double)),
            "analysis.neutrino_particle_spectrum");
        reservation.commit();
      }
      // The cold field has the gravity sources' ownership: non-gas particles and
      // leaf gas cells.
      const auto rows = internal::selectAuthoritativeGravitySourceRows(
          state, static_cast<std::uint32_t>(mpi.worldRank()), static_cast<std::uint32_t>(std::max(mpi.worldSize(), 1)),
          "neutrino spectrum cold field");
      std::vector<std::array<double, 3>> cold_positions;
      std::vector<double> cold_masses;
      const auto add_cold = [&](double x, double y, double z, double mass) {
        cold_positions.push_back({x, y, z});
        cold_masses.push_back(mass);
        sums[0] += mass;
        sums[1] += mass * mass;
      };
      for (const std::uint32_t row : rows.particle_rows) {
        if (state.particleSpeciesTag(row) == static_cast<std::uint32_t>(core::ParticleSpecies::kNeutrino)) continue;
        add_cold(state.particles.position_x_comoving[row], state.particles.position_y_comoving[row],
                 state.particles.position_z_comoving[row], state.particles.mass_code[row]);
      }
      for (const std::uint32_t cell : rows.gas_cell_rows) {
        const auto gas = internal::authoritativeGasGravitySource(state, cell, "neutrino spectrum cold field");
        add_cold(gas.x_comoving, gas.y_comoving, gas.z_comoving, gas.mass_code);
      }
      for (const double m : nu_masses) sums[2] += m * m;
      // Deposit at unit mean density; the contrast is formed after the sum.
      cold_mesh = neutrinos::depositCloudInCell(cold_positions, cold_masses, n, box[0], 1.0);
      nu_mesh = neutrinos::depositCloudInCell(nu_positions, nu_masses, n, box[0], 1.0);
      for (double& value : cold_mesh.delta) value += 1.0;
      for (double& value : nu_mesh.delta) value += 1.0;
    } catch (...) { deposit_failure = std::current_exception(); }
    FailureCoordinator(m_services).rethrowCollectiveFailure(deposit_failure, "neutrino spectrum deposit");
    if (mpi.isEnabled() && mpi.worldSize() > 1) {
      mpi.allreduceSumDoublesInPlace(sums);
      mpi.allreduceSumDoublesInPlace(cold_mesh.delta);
      mpi.allreduceSumDoublesInPlace(nu_mesh.delta);
      weights.minimum = mpi.allreduceMinDouble(weights.minimum);
      weights.maximum = -mpi.allreduceMinDouble(-weights.maximum);
    }
    weights.count = sums[3];
    weights.sum = sums[4];
    weights.sum_sq = sums[5];
    std::exception_ptr publication_failure;
    if (mpi.isRoot()) {
      try {
        const double cold_mean = sums[0] / volume;
        if (!(cold_mean > 0.0) || !(nu_mean > 0.0)) {
          throw std::runtime_error("neutrino spectrum needs positive cold and neutrino mean densities");
        }
        for (double& value : cold_mesh.delta) value = value / cold_mean - 1.0;
        for (double& value : nu_mesh.delta) value = value / nu_mean - 1.0;
        const std::size_t bins = n / 2U;
        const double f_nu = nu_mean / (nu_mean + cold_mean);
        const neutrinos::SpeciesSpectra spectra = neutrinos::combineSpeciesSpectra(
            neutrinos::crossPowerSpectrum(cold_mesh, cold_mesh, bins, true),
            neutrinos::crossPowerSpectrum(cold_mesh, nu_mesh, bins, true),
            neutrinos::crossPowerSpectrum(nu_mesh, nu_mesh, bins, true), f_nu);
        const double background_mass = nu_mean * volume;
        // Particles: V sum m^2 / (sum m)^2; delta-f: V sum (w m)^2 / M_bg^2.
        const double nu_noise = volume * sums[2] / (background_mass * background_mass);
        const std::filesystem::path directory =
            std::filesystem::path(m_config.output.output_directory) / m_config.output.run_name / "diagnostics";
        std::filesystem::create_directories(directory);
        std::ostringstream name;
        name << "neutrino_particle_spectrum_step" << std::setw(8) << std::setfill('0') << step << ".csv";
        std::ofstream out(directory / name.str(), std::ios::trunc);
        out << neutrinos::formatParticleSpectrumCsv(spectra, delta_f, scale_factor, f_nu,
                                                    volume * sums[1] / (sums[0] * sums[0]), nu_noise, weights);
        out.close();
        if (!out) throw std::runtime_error("cannot write " + (directory / name.str()).string());
      } catch (...) { publication_failure = std::current_exception(); }
    }
    FailureCoordinator(m_services).rethrowCollectiveFailure(publication_failure, "neutrino spectrum publication");
  }

  // G3.4: operational zoom-contamination report at the run-health cadence
  // (zoom_in mode). Collisionless dark-matter particles are classified by
  // mass against the GLOBAL minimum particle mass (relative tolerance
  // k_high_res_mass_tolerance, a mass-equality tolerance for identical IC
  // particle masses, not a physics parameter); rank partials combine by
  // sums and a minimum. Emitted as profiler event analysis.zoom_contamination
  // and counters; positions/radius use the comoving code length convention of
  // the TreePM zoom options (config Mpc values are converted to code length).
  void reportZoomContamination(const core::StepContext& context, std::uint64_t step) {
    if (m_config.mode.mode != core::SimulationMode::kZoomIn) return;
    const double radius = m_config.mode.zoom_contamination_radius_mpc_comoving > 0.0
        ? core::comovingMpcToCode(m_config, m_config.mode.zoom_contamination_radius_mpc_comoving)
        : core::comovingMpcToCode(m_config, m_config.mode.zoom_region_radius_mpc_comoving);
    if (!(radius > 0.0)) return;  // rank-uniform (configuration)
    constexpr double k_high_res_mass_tolerance = 1.0e-6;
    const core::SimulationState& state = context.state;
    std::vector<double> x, y, z, mass;
    double local_min_mass = std::numeric_limits<double>::infinity();
    std::exception_ptr failure;
    try {
      const bool homogeneous = state.hasHomogeneousDmoMetadata();
      for (std::size_t p = 0; p < state.particles.size(); ++p) {
        const bool dark_matter = homogeneous ||
            (p < state.particle_sidecar.species_tag.size() &&
             state.particle_sidecar.species_tag[p] == static_cast<std::uint32_t>(core::ParticleSpecies::kDarkMatter));
        if (!dark_matter) continue;
        x.push_back(state.particles.position_x_comoving[p]);
        y.push_back(state.particles.position_y_comoving[p]);
        z.push_back(state.particles.position_z_comoving[p]);
        mass.push_back(state.particles.mass_code[p]);
        local_min_mass = std::min(local_min_mass, state.particles.mass_code[p]);
      }
    } catch (...) {
      failure = std::current_exception();
    }
    FailureCoordinator(m_services).rethrowCollectiveFailure(failure, "zoom contamination census");
    const double global_min_mass = m_services.mpi_context.allreduceMinDouble(local_min_mass);
    analysis::ZoomContaminationReport report;
    try {
      if (std::isfinite(global_min_mass)) {
        report = analysis::zoomContaminationDiagnostics(
            x, y, z, mass,
            {core::comovingMpcToCode(m_config, m_config.mode.zoom_region_center_x_mpc_comoving),
             core::comovingMpcToCode(m_config, m_config.mode.zoom_region_center_y_mpc_comoving),
             core::comovingMpcToCode(m_config, m_config.mode.zoom_region_center_z_mpc_comoving)},
            radius, global_min_mass, k_high_res_mass_tolerance, true,
            core::boxSizeCode(m_config));
      }
    } catch (...) {
      failure = std::current_exception();
    }
    FailureCoordinator(m_services).rethrowCollectiveFailure(failure, "zoom contamination diagnostic");
    std::array<std::uint64_t, 2> counts{report.high_res_count, report.low_res_count};
    m_services.mpi_context.allreduceSumUint64sInPlace(counts);
    std::array<double, 2> masses{report.high_res_mass, report.low_res_mass};
    m_services.mpi_context.allreduceSumDoublesInPlace(masses);
    const double nearest = m_services.mpi_context.allreduceMinDouble(report.nearest_low_res_distance);
    analysis::ZoomContaminationReport global;
    global.high_res_count = counts[0];
    global.low_res_count = counts[1];
    global.high_res_mass = masses[0];
    global.low_res_mass = masses[1];
    global.nearest_low_res_distance = nearest;
    m_services.profiler.counters().setCount("analysis.zoom.low_res_count", global.low_res_count);
    m_services.profiler.counters().setCount("analysis.zoom.high_res_count", global.high_res_count);
    m_services.profiler.recordEvent(core::RuntimeEvent{
        .event_kind = "analysis.zoom_contamination",
        .severity = global.low_res_count > 0U ? core::RuntimeEventSeverity::kWarning : core::RuntimeEventSeverity::kInfo,
        .subsystem = "analysis.zoom",
        .step_index = step,
        .simulation_time_code = context.integrator_state.current_time_code,
        .scale_factor = context.timeline_step.scale_factor_end,
        .message = "measured low-resolution contamination inside the zoom contamination sphere",
        .payload = {{"radius_comoving", std::to_string(radius)},
                    {"high_res_count", std::to_string(global.high_res_count)},
                    {"low_res_count", std::to_string(global.low_res_count)},
                    {"high_res_mass_code", std::to_string(global.high_res_mass)},
                    {"low_res_mass_code", std::to_string(global.low_res_mass)},
                    {"low_res_mass_fraction", std::to_string(global.lowResMassFraction())},
                    {"nearest_low_res_distance_comoving", std::isfinite(nearest) ? std::to_string(nearest) : "inf"}}});
  }

  void executeDiagnostics(AnalysisStageView& view) override {
    view.requireFresh();
    core::StepContext& context = internal::RuntimeStageAccess::analysisContext(
        view,
        {{RuntimeResourceKey::kParticlePosition, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kParticleVelocity, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kParticleGravitySource, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kHydroPrimitiveState, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kSourceMutationState, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kMigrationOwnership, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kIntegratorTruth, RuntimeResourceAccessMode::kRead},
         {RuntimeResourceKey::kDiagnostics, RuntimeResourceAccessMode::kWrite}});
    if (context.stage != core::IntegrationStage::kAnalysisHooks) {
      throw std::logic_error("analysis diagnostics handler received an unregistered stage");
    }
    if (m_observables != nullptr && context.integrator_state.step_index !=
                                        std::numeric_limits<std::uint64_t>::max()) {
      // Same completed-state labelling as the diagnostics below.
      const std::uint64_t observed_step = context.integrator_state.step_index + 1U;
      // Corrective pass 04 (A02-05): products of an epoch are STAGED and
      // published only once the global step that produced them is known to
      // be accepted. AnalysisHooks runs inside the global-step transaction:
      // reaching this stage for a LATER step proves the staged step was
      // accepted; reaching it again for the SAME step means the staged
      // attempt was rolled back and retried, so it is discarded. The last
      // accepted epoch is published by finalizePending.
      if (const auto staged = m_observables->stagedStep(); staged.has_value()) {
        if (*staged < observed_step) {
          m_observables->publishStaged();
        } else {
          m_observables->discardStaged();
        }
      }
      if (m_observables->due(observed_step)) {
        static_cast<void>(m_observables->execute(context.state, observed_step, context.timeline_step.scale_factor_end,
                                                 m_services.memory_governor));
      }
    }
    if (!m_config.analysis.enable_diagnostics) {
      return;
    }
    if (context.integrator_state.step_index ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("analysis completed-step index overflows uint64");
    }
    // AnalysisHooks observes the fully kicked end-of-step state before the
    // integrator commits that epoch. Label cadence and science products by the
    // state being measured, not by the still-committed step-begin metadata.
    const std::uint64_t step = context.integrator_state.step_index + 1U;
    const double scale_factor = context.timeline_step.scale_factor_end;
    if (!std::isfinite(scale_factor) || scale_factor <= 0.0) {
      throw std::runtime_error(
          "analysis completed-state scale factor must be finite and positive");
    }
    if (neutrinos::usesNeutrinoParticles(m_config) &&
        (m_config.extended.neutrinos.profile_bins != 0U || m_config.extended.neutrinos.spectrum_mesh != 0U) &&
        step % static_cast<std::uint64_t>(m_config.analysis.science_light_interval_steps) == 0) {
      reportNeutrinoParticles(context, step, scale_factor);
    }
    const auto run = [&](analysis::DiagnosticClass diagnostic_class,
                         core::MemoryReservation* reservation = nullptr) {
      analysis::DiagnosticsBundle bundle;
      std::exception_ptr generation_failure;
      try {
        bundle = m_diagnostics.generateBundle(
            context.state, step, scale_factor, diagnostic_class,
            context.workspace, reservation,
            m_services.mpi_context.worldSize() == 1);
      } catch (...) {
        generation_failure = std::current_exception();
      }
      // No rank may enter diagnostics collectives after a peer failed local
      // bundle construction. This is the same prepare-then-collective rule used
      // by distributed I/O.
      FailureCoordinator(m_services).rethrowCollectiveFailure(
          generation_failure, "distributed diagnostics local generation");

      analysis::reduceDiagnosticsBundleAcrossRanks(
          bundle, m_services.mpi_context);
      attachDistributedMemoryTelemetry(bundle.memory_report, m_services);

      // Shared ordinary diagnostics have one filesystem owner. Every rank
      // contributes to the global bundle; only rank zero publishes it.
      std::exception_ptr publication_failure;
      if (m_services.mpi_context.isRoot()) {
        try {
          m_diagnostics.writeBundle(bundle);
        } catch (...) {
          publication_failure = std::current_exception();
        }
      }
      FailureCoordinator(m_services).rethrowCollectiveFailure(
          publication_failure, "distributed diagnostics publication");
    };
    if (step % static_cast<std::uint64_t>(
                   m_config.analysis.run_health_interval_steps) == 0) {
      reportZoomContamination(context, step);
      // Required health is never silently skipped. Its owner admission failure
      // is a controlled error, coordinated before any later collective phase.
      std::exception_ptr health_failure;
      core::MemoryReservation health_reservation;
      try {
        if (m_services.memory_governor != nullptr) {
          health_reservation = m_services.memory_governor->reserve(
              core::MemoryClass::kDiagnostic,
              m_diagnostics.estimateBundleIncrementalBytes(
                  analysis::DiagnosticClass::kRunHealth, context.state),
              "analysis.run_health");
          health_reservation.commit();
        }
      } catch (...) { health_failure = std::current_exception(); }
      FailureCoordinator(m_services).rethrowCollectiveFailure(
          health_failure, "required analysis memory admission");
      std::exception_ptr health_execution_failure;
      try {
        run(analysis::DiagnosticClass::kRunHealth, &health_reservation);
      } catch (...) {
        health_execution_failure = std::current_exception();
      }
      FailureCoordinator(m_services).rethrowCollectiveFailure(
          health_execution_failure, "required analysis execution");
    }

    const core::MemoryPressure memory_pressure =
        m_services.memory_governor != nullptr
        ? m_services.memory_governor->snapshot().pressure
        : core::MemoryPressure::kGreen;
    const bool defer_optional_analysis =
        memory_pressure == core::MemoryPressure::kRed ||
        memory_pressure == core::MemoryPressure::kTrip;
    const bool science_light_due_now =
        step % static_cast<std::uint64_t>(
                   m_config.analysis.science_light_interval_steps) == 0 &&
        m_config.analysis.diagnostics_execution_policy !=
            core::AnalysisConfig::DiagnosticsExecutionPolicy::kRunHealthOnly;
    const bool science_heavy_due_now =
        step % static_cast<std::uint64_t>(
                   m_config.analysis.science_heavy_interval_steps) == 0 &&
        m_config.analysis.diagnostics_execution_policy ==
            core::AnalysisConfig::DiagnosticsExecutionPolicy::kAllIncludingProvisional;
    const auto executeOptional = [&](analysis::DiagnosticClass diagnostic_class,
                                     internal::OptionalDiagnosticCadence& pending,
                                     bool due_now, const char* class_name) {
      if (!due_now && !pending.pending) { return; }
      const auto previous = pending;
      core::MemoryReservation reservation;
      std::exception_ptr admission_failure;
      bool memory_rejected = defer_optional_analysis;
      std::string rejection_reason = defer_optional_analysis
          ? "process_memory_pressure" : "";
      std::uint64_t requested_bytes = 0U;
      // Each rank must make the same decision. A local hard-limit rejection
      // is not an error in optional science; other failures remain fatal.
      if (!memory_rejected) {
        try {
          requested_bytes = m_diagnostics.estimateBundleIncrementalBytes(
              diagnostic_class, context.state);
          if (m_services.memory_governor != nullptr) {
            reservation = m_services.memory_governor->reserve(
                core::MemoryClass::kDiagnostic, requested_bytes,
                "analysis.optional_science");
            reservation.commit();
          }
        } catch (const core::MemoryAdmissionError& error) {
          memory_rejected = true;
          rejection_reason = error.what();
        } catch (...) {
          admission_failure = std::current_exception();
        }
      }
      FailureCoordinator(m_services).rethrowCollectiveFailure(
          admission_failure, "optional analysis memory preparation");
      const bool any_rejected =
          FailureCoordinator(m_services).failedRankCount(memory_rejected) != 0U;
      if (any_rejected) {
        reservation.release();
        if (due_now) { pending.recordDue(step); }
        m_services.profiler.recordEvent(core::RuntimeEvent{
            .event_kind = "analysis.memory_pressure_deferral",
            .severity = core::RuntimeEventSeverity::kInfo,
            .subsystem = "analysis.diagnostics",
            .step_index = step,
            .simulation_time_code = context.timeline_step.time_end_code,
            .scale_factor = scale_factor,
            .message = "optional science diagnostics deferred by collective memory admission",
            .payload = {
                {"pressure", std::string(core::memoryPressureLabel(memory_pressure))},
                {"diagnostic_class", class_name},
                {"requested_bytes", std::to_string(requested_bytes)},
                {"headroom_bytes", m_services.memory_governor != nullptr
                    ? std::to_string(m_services.memory_governor->snapshot().headroom_bytes) : "unlimited"},
                {"reason", memory_rejected ? rejection_reason : "peer_memory_rejection"},
                {"science_light_due", science_light_due_now ? "true" : "false"},
                {"science_heavy_due", science_heavy_due_now ? "true" : "false"},
                {"science_light_pending", m_science_light_pending.pending ? "true" : "false"},
                {"science_heavy_pending", m_science_heavy_pending.pending ? "true" : "false"},
                {"science_light_missed_count", std::to_string(m_science_light_pending.missed_count)},
                {"science_heavy_missed_count", std::to_string(m_science_heavy_pending.missed_count)},
            },
        });
        return;
      }
      // The physical reservation survives computation, bundle materialization,
      // serialization, and the final local write. Do not clear pending on error.
      std::exception_ptr execution_failure;
      try {
        run(diagnostic_class, &reservation);
      } catch (...) {
        execution_failure = std::current_exception();
      }
      FailureCoordinator(m_services).rethrowCollectiveFailure(
          execution_failure, "optional analysis execution");
      pending.clear();
      if (previous.pending) {
        m_services.profiler.recordEvent(core::RuntimeEvent{
            .event_kind = "analysis.memory_pressure_catchup",
            .severity = core::RuntimeEventSeverity::kInfo,
            .subsystem = "analysis.diagnostics",
            .step_index = step,
            .simulation_time_code = context.timeline_step.time_end_code,
            .scale_factor = scale_factor,
            .message = "coalesced optional science diagnostic completed at the current physical epoch",
            .payload = {
                {"diagnostic_class", class_name},
                {"first_due_step", std::to_string(previous.first_due_step)},
                {"latest_due_step", std::to_string(previous.latest_due_step)},
                {"missed_count", std::to_string(previous.missed_count)},
                {"coalesced_count", std::to_string(previous.missed_count - 1U)},
                {"actual_execution_step", std::to_string(step)},
                {"science_light_catchup", diagnostic_class == analysis::DiagnosticClass::kScienceLight ? "true" : "false"},
                {"science_heavy_catchup", diagnostic_class == analysis::DiagnosticClass::kScienceHeavy ? "true" : "false"},
                {"historical_state_replayed", "false"},
            },
        });
      }
    };
    executeOptional(analysis::DiagnosticClass::kScienceLight,
                    m_science_light_pending, science_light_due_now, "science_light");
    executeOptional(analysis::DiagnosticClass::kScienceHeavy,
                    m_science_heavy_pending, science_heavy_due_now, "science_heavy");
    if (m_services.mpi_context.isRoot()) {
      m_diagnostics.enforceRetentionPolicy();
    }
  }

  [[nodiscard]] std::string optionalCadenceProvenance() const override {
    const auto describe = [](const internal::OptionalDiagnosticCadence& state) {
      return std::string("pending=") + (state.pending ? "true" : "false") +
          ",first_due_step=" + std::to_string(state.first_due_step) +
          ",latest_due_step=" + std::to_string(state.latest_due_step) +
          ",missed_count=" + std::to_string(state.missed_count);
    };
    return "optional_diagnostic_cadence_policy=coalesced_nonpersistent\n"
           "optional_diagnostic_science_light=" + describe(m_science_light_pending) + "\n" +
           "optional_diagnostic_science_heavy=" + describe(m_science_heavy_pending) + "\n";
  }

  [[nodiscard]] bool recordsAcceptedStates() const noexcept override { return m_lightcone != nullptr; }

  void beginAcceptedStates(const std::filesystem::path& run_directory, const core::SimulationState& state,
                           std::uint64_t completed_step, double scale_factor) override {
    if (m_lightcone != nullptr) {
      m_lightcone->begin(run_directory, state, completed_step, scale_factor, m_services.memory_governor);
    }
  }

  void recordAcceptedStep(const core::SimulationState& state, std::uint64_t completed_step,
                          double scale_factor_begin, double scale_factor_end) override {
    if (m_lightcone != nullptr) {
      m_lightcone->record(state, completed_step, scale_factor_begin, scale_factor_end, m_services.memory_governor);
    }
  }

  void finalizePending(std::uint64_t completed_step, double time_code,
                       double scale_factor) override {
    // A02-05: the run ends after an accepted step; its staged observable
    // epoch (if any, and not later than the completed step) is published.
    if (m_observables != nullptr) {
      if (const auto staged = m_observables->stagedStep(); staged.has_value()) {
        if (*staged <= completed_step) {
          m_observables->publishStaged();
        } else {
          m_observables->discardStaged();
        }
      }
    }
    const auto drop = [&](internal::OptionalDiagnosticCadence& pending,
                          const char* class_name) {
      if (!pending.pending) { return; }
      m_services.profiler.recordEvent(core::RuntimeEvent{
          .event_kind = "analysis.optional_cadence_dropped",
          .severity = core::RuntimeEventSeverity::kWarning,
          .subsystem = "analysis.diagnostics",
          .step_index = completed_step,
          .simulation_time_code = time_code,
          .scale_factor = scale_factor,
          .message = "pending optional science cadence discarded at run termination; no historical state replay",
          .payload = {
              {"diagnostic_class", class_name},
              {"first_due_step", std::to_string(pending.first_due_step)},
              {"latest_due_step", std::to_string(pending.latest_due_step)},
              {"dropped_count", std::to_string(pending.missed_count)},
              {"reason", "run_termination"},
          },
      });
      pending.clear();
    };
    if (m_lightcone != nullptr) {
      static_cast<void>(m_lightcone->finalize(completed_step, m_services.memory_governor));
    }
    drop(m_science_light_pending, "science_light");
    drop(m_science_heavy_pending, "science_heavy");
  }

 private:
  core::SimulationConfig m_config;
  std::vector<std::string>* m_stage_sequence = nullptr;
  std::uint64_t m_audited_stage_count = 0;
  std::uint64_t m_audited_step_index = 0U;
  double m_audited_step_dt_time_code = 0.0;
  const RuntimeServices& m_services;
  analysis::DiagnosticsEngine m_diagnostics;
  internal::OptionalDiagnosticCadence m_science_light_pending;
  internal::OptionalDiagnosticCadence m_science_heavy_pending;
  std::unique_ptr<observables::ObservablePipeline> m_observables;
  std::unique_ptr<observables::LightconeRecorder> m_lightcone;
};

}  // namespace

std::unique_ptr<AnalysisRuntime> makeAnalysisRuntime(
    const core::SimulationConfig& config,
    std::vector<std::string>& stage_sequence,
    const RuntimeServices& services) {
  return std::make_unique<AnalysisRuntimeImpl>(config, stage_sequence, services);
}

}  // namespace cosmosim::workflows

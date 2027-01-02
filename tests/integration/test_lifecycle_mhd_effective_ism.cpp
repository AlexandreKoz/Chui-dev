// B13: ideal MHD with the effective multiphase ISM through the lifecycle
// harness: a .param.txt deck on 1, 2 and 4 ranks with AMR regrid, a rejected
// and retried step, restart, snapshot readback and a memory refusal.
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include <hdf5.h>
#include <mpi.h>

#include "../support/lifecycle_gas_ic.hpp"
#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;

namespace {

// 32 x 16 x 16 gas particles on a lattice (two root blocks of 16^3) converging
// along x with a density gradient and one dense cell.
void writeIc(const std::filesystem::path& directory) {
  constexpr std::uint32_t n = 16U;
  constexpr std::uint32_t nx = 2U * n;
  constexpr double box = 2.0;  // kpc along x, half of it along y and z
  constexpr double dx = box / nx;
  constexpr std::size_t count = static_cast<std::size_t>(nx) * n * n;
  std::vector<double> position;
  std::vector<double> velocity;
  std::vector<double> mass;
  std::vector<double> density;
  const std::vector<double> energy(count, 100.0);  // (km/s)^2
  std::vector<std::uint64_t> id;
  for (std::uint32_t k = 0; k < n; ++k) {
    for (std::uint32_t j = 0; j < n; ++j) {
      for (std::uint32_t i = 0; i < nx; ++i) {
        const double x = (i + 0.5) * dx;
        // One cell 8 times denser: the only one over the refinement mass.
        const double rho = 3.0e9 * (1.0 + 0.25 * x / box) * (i == 2U && j == 2U && k == 2U ? 8.0 : 1.0);
        position.insert(position.end(), {x, (j + 0.5) * dx, (k + 0.5) * dx});
        velocity.insert(velocity.end(), {x < 0.5 * box ? 1.0 : -1.0, 0.0, 0.0});
        mass.push_back(rho * dx * dx * dx);
        density.push_back(rho);
        id.push_back(1U + id.size());
      }
    }
  }
  const hid_t file = H5Fcreate((directory / "mhd_ism_ics.hdf5").c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  CHUI_REQUIRE(file >= 0);
  const hid_t header = H5Gcreate2(file, "Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  const std::array<std::uint32_t, 6> here{count, 0, 0, 0, 0, 0};
  const std::array<std::uint64_t, 6> total{count, 0, 0, 0, 0, 0};
  const std::array<double, 6> mass_table{};
  const double one = 1.0;
  const double zero = 0.0;
  const std::int32_t files = 1;
  const double omega_matter = 0.31;
  const double omega_lambda = 0.69;
  const double hubble = 0.677;
  lc::writeAttribute(header, "NumPart_ThisFile", H5T_NATIVE_UINT32, here.data(), 6);
  lc::writeAttribute(header, "NumPart_Total", H5T_NATIVE_UINT64, total.data(), 6);
  lc::writeAttribute(header, "MassTable", H5T_NATIVE_DOUBLE, mass_table.data(), 6);
  lc::writeAttribute(header, "Time", H5T_NATIVE_DOUBLE, &one, 0);
  lc::writeAttribute(header, "Redshift", H5T_NATIVE_DOUBLE, &zero, 0);
  lc::writeAttribute(header, "BoxSize", H5T_NATIVE_DOUBLE, &box, 0);
  lc::writeAttribute(header, "NumFilesPerSnapshot", H5T_NATIVE_INT32, &files, 0);
  lc::writeAttribute(header, "Omega0", H5T_NATIVE_DOUBLE, &omega_matter, 0);
  lc::writeAttribute(header, "OmegaLambda", H5T_NATIVE_DOUBLE, &omega_lambda, 0);
  lc::writeAttribute(header, "HubbleParam", H5T_NATIVE_DOUBLE, &hubble, 0);
  H5Gclose(header);
  const hid_t gas = H5Gcreate2(file, "PartType0", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  lc::writeDataset(gas, "Coordinates", H5T_NATIVE_DOUBLE, position.data(), count, 3);
  lc::writeDataset(gas, "Velocities", H5T_NATIVE_DOUBLE, velocity.data(), count, 3);
  lc::writeDataset(gas, "ParticleIDs", H5T_NATIVE_UINT64, id.data(), count, 1);
  lc::writeDataset(gas, "Masses", H5T_NATIVE_DOUBLE, mass.data(), count, 1);
  lc::writeDataset(gas, "Density", H5T_NATIVE_DOUBLE, density.data(), count, 1);
  lc::writeDataset(gas, "InternalEnergy", H5T_NATIVE_DOUBLE, energy.data(), count, 1);
  H5Gclose(gas);
  CHUI_REQUIRE(H5Fclose(file) >= 0);
}

// The energy the relaxation added, summed over the ranks, is the same on every
// rank count. The one rank run writes it and the others compare.
void requireSameLedger(const lc::StageView& view, const std::filesystem::path& work) {
  if (view.label != "direct") return;
  std::array<double, 2> totals{};  // cumulative energy added and cells adjusted
  const auto* block = view.checkpoint.state.sidecars.find("effective_multiphase_ism");
  if (block != nullptr) {
    const std::string text(reinterpret_cast<const char*>(block->payload.data()), block->payload.size());
    const auto read = [&](const std::string& key) {
      const auto at = text.find("\n" + key + "=");
      CHUI_REQUIRE(at != std::string::npos);
      return std::stod(text.substr(at + key.size() + 2U));
    };
    totals = {read("cumulative.energy_added_code"), read("cumulative.adjusted_cell_count")};
  }
  CHUI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, totals.data(), 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD) == MPI_SUCCESS);
  CHUI_REQUIRE(totals[0] > 0.0 && totals[1] > 0.0);
  if (view.rank != 0) return;
  const std::filesystem::path path = work / "ism_ledger_totals.txt";
  if (view.world_size == 1) {
    std::ofstream(path) << std::setprecision(17) << totals[0] << ' ' << totals[1] << '\n';
  } else {
    std::ifstream stored(path);
    CHUI_REQUIRE(stored.good());
    std::array<double, 2> expected{};
    stored >> expected[0] >> expected[1];
    // The sidecar prints six digits.
    CHUI_REQUIRE(std::abs(totals[0] - expected[0]) <= 2.0e-5 * expected[0]);
    CHUI_REQUIRE(totals[1] == expected[1]);
  }
}

}  // namespace

int main(int argc, char** argv) {
  lc::LifecycleCase test_case;
  test_case.name = "lifecycle_mhd_effective_ism";
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/mhd_effective_ism.param.txt";
  test_case.write_inputs = writeIc;
  test_case.dt_time_code = 1.0e-5;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;  // the step that regrids
  // As in the gas case: a very short step leaves only the refinement between the
  // two runs, and the same round-off allowances apply.
  test_case.regrid_dt_time_code = 1.0e-24;
  test_case.regrid.fallback = {.relative = 1.0e-12, .reason = "round-off of the AMR transfer sums"};
  for (const char* axis : {"conserved.momentum_x", "conserved.momentum_y", "conserved.momentum_z"}) {
    test_case.regrid.fields[axis] = {.relative = 1.0e-12, .absolute = 1.0e-6,
                                     .reason = "round-off; y and z momentum are zero in the initial gas"};
  }
  // What the science snapshot and its reader do not carry, as in the gas case,
  // and the magnetic rows that only a checkpoint holds.
  const std::string no_patches = "the snapshot stores no AMR patch table; OwningPatchIDs is compared as a dataset";
  const std::string derived = "a derived diagnostic the reader does not load";
  const std::string restart_only = "restart state the science snapshot does not carry";
  test_case.readback_omits = {
      {"patch.*", no_patches},
      {"cell.level", no_patches},
      {"cell.patch_index", no_patches},
      {"gas_mirror.*",
       "gas is written from the cells and compared as cell.*; the particle rows that mirror it are not written"},
      {"cell.identity_local_row", "the merged snapshot numbers cell rows over all ranks"},
      {"particle.owning_rank", "the merged snapshot reader puts every particle on rank 0"},
      {"particle.sfc_key*", "the snapshot does not store the space filling curve key"},
      {"particle.last_drift_time", "the snapshot does not store drift epochs"},
      {"species.count_1", "the reader counts one gas particle for every cell"},
      {"metadata.config_hash*", "the reader keeps the configuration hash in its provenance, not in the state"},
      {"metadata.step_index", "the reader does not restore the step index into the state"},
      {"face_patch.*", restart_only},
      {"magnetic.*", restart_only},
      {"sidecar.*", restart_only},
      {"dataset:PartType0/CHUI_MeanMolecularWeight", "mu is derived and a checkpoint does not store it"},
      {"dataset:PartType0/StarFormationRate", derived},
      {"dataset:PartType0/ColdCloudMassFraction", derived},
      {"dataset:PartType0/EffectivePressure", derived},
      {"dataset:PartType0/EffectiveInternalEnergy", derived},
      {"dataset:PartType0/IsOnEffectiveEos", derived},
      {"dataset:PartType0/MagneticField", "derived from the face fluxes"},
      {"dataset:PartType0/MagneticPressure", "derived from the face fluxes"},
  };
  // Across rank counts, as in the gas case with fixed root blocks.
  test_case.ranks.fallback = {.relative = 1.0e-11,
                              .reason = "rank counts change the order of reductions and FFT sums"};
  const std::string placement = "which rank holds an item depends on the rank count";
  test_case.rank_omits = {
      {"cell.identity_local_row", "a row number is local to its rank"},
      {"cell.patch_index", "a patch row number is local to its rank"},
      {"patch.first_cell", "a row number is local to its rank"},
      {"patch.owning_rank", placement},
      {"gas_mirror.owning_rank", placement},
      {"particle.owning_rank", placement},
      {"gravity_state.owning_rank_by_item", placement},
      {"gravity_state.slab_begin", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.slab_end", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.world_size", "it is the rank count"},
      {"metadata.config_hash*", "the deck states mpi_ranks_expected, so its hash differs"},
      {"sidecar.effective_multiphase_ism", "each rank keeps its own energy ledger; the check compares the sum"},
      {"sidecar.effective_multiphase_ism.schema_version", "one entry per rank that holds a ledger"},
      {"sidecar.star_formation", "each rank keeps its own counters; the stars are compared as particle.*"},
      {"sidecar.star_formation.schema_version", "one entry per rank that holds counters"},
      // Two root blocks, so on 4 ranks two hold no cells and these run-wide
      // entries are keyed by rank. The face fluxes are compared as face.*.
      {"magnetic.*", "a rank without cells holds no magnetic state"},
      {"sidecar.chui_stellar_population_v1.schema_version", "one entry per rank that holds stars"},
  };
  // Quantities that cancel to nearly zero. Measured between 1, 2 and 4 ranks:
  // 5e-14 on the transverse face fluxes (up to 1.1; the imposed flux is about
  // 400), 2.7e-11 on a cell force (up to 4e4), 1e-18 on the divergence.
  for (const char* flux : {"face.flux_x", "face.flux_y"}) {
    test_case.ranks.fields[flux] = {.relative = 1.0e-11, .absolute = 1.0e-12,
                                    .reason = "round-off of fluxes that are zero in the initial field"};
  }
  for (const char* axis : {"force.cell_x", "force.cell_y", "force.cell_z"}) {
    test_case.ranks.fields[axis] = {.relative = 1.0e-11, .absolute = 1.0e-10,
                                    .reason = "round-off of cell forces that nearly cancel"};
  }
  test_case.ranks.fields["magnetic.divergence_max_normalized"] = {
      .absolute = 1.0e-15, .reason = "itself a round-off residual"};
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"},
                                              {"parallel", "process_memory_safety_reserve_bytes", "0"}},
                                .message = "memory reservation rejected"});
  double initial_mass = 0.0;
  const std::filesystem::path work = argv[1];
  test_case.check = [&](const lc::StageView& view) {
    requireSameLedger(view, work);
    double mass = 0.0;
    for (const auto& [key, value] : view.global) {
      // Gas cells and the stars born from them; there is no other particle.
      if (key.first == "cell.mass" || key.first == "particle.mass") mass += value;
    }
    if (view.label == "direct") initial_mass = mass;
    CHUI_REQUIRE(std::abs(mass - initial_mass) <= 1.0e-6 * initial_mass);
    // The closure really acted: a star-forming cell stores the slope of the
    // effective pressure as its sound speed, not the perfect gas one.
    const auto& gas = view.checkpoint.state.gas_cells;
    std::size_t effective = 0U;
    for (std::size_t row = 0; row < view.checkpoint.state.cells.size(); ++row) {
      const double ideal = std::sqrt((5.0 / 3.0) * gas.pressure_code[row] / gas.density_code[row]);
      CHUI_REQUIRE(std::isfinite(gas.sound_speed_code[row]) && gas.sound_speed_code[row] > 0.0);
      if (std::abs(gas.sound_speed_code[row] - ideal) > 1.0e-3 * ideal) ++effective;
    }
    CHUI_REQUIRE(view.checkpoint.state.cells.size() == 0U || effective > 0U);
  };
  return lc::runLifecycle(test_case, argc, argv);
}

// BAR-H01: the other integrator and reconstruction pairs through the lifecycle
// (AMR regrid, 1/2/4 ranks, retry, restart, readback). muscl_hancock with
// piecewise_linear is test_lifecycle_amr_gas.cpp. The pair and the case name
// are compile definitions set in CMakeLists.txt; the solver is HLLC.
#include <cmath>
#include <string>

#include "../support/lifecycle_gas_ic.hpp"
#include "../support/lifecycle_harness.hpp"
#include "../support/test_require.hpp"

namespace lc = cosmosim::test_support::lifecycle;

int main(int argc, char** argv) {
  lc::LifecycleCase test_case;
  test_case.name = CHUI_H01_CASE;
  test_case.deck = CHUI_LIFECYCLE_DECK_DIR "/amr_gas.param.txt";
  test_case.write_inputs = lc::writeGasIc;
  test_case.overrides = {{"numerics", "hydro_integration_scheme", CHUI_H01_SCHEME},
                         {"numerics", "hydro_reconstruction", CHUI_H01_RECONSTRUCTION}};
  test_case.dt_time_code = 1.0e-10;
  test_case.steps = 4;
  test_case.restart_step = 2;
  test_case.retry_step = 1;
  // The tolerances of the muscl_hancock case (test_lifecycle_amr_gas.cpp).
  test_case.regrid_dt_time_code = 1.0e-24;
  test_case.regrid.fallback = {.relative = 1.0e-12, .reason = "round-off of the AMR transfer sums"};
  for (const char* axis : {"conserved.momentum_x", "conserved.momentum_y", "conserved.momentum_z"}) {
    test_case.regrid.fields[axis] = {.relative = 1.0e-12, .absolute = 1.0e-6,
                                     .reason = "round-off; y and z momentum are zero in the initial gas"};
  }
  test_case.ranks.fallback = {.relative = 1.0e-11,
                              .reason = "rank counts change the order of reductions and FFT sums"};
  // Measured with ctu and piecewise_parabolic on 4 ranks: one dark matter x
  // velocity near -3.1e-5 differs by 4.4e-15. Same bound as the observables case.
  test_case.ranks.fields["particle.velocity_x"] = {.relative = 1.0e-11, .absolute = 1.0e-14,
      .reason = "round-off of tree and FFT sums in a velocity that nearly cancels"};
  // What the science snapshot and its reader do not carry.
  const std::string no_patches = "the snapshot stores no AMR patch table; OwningPatchIDs is compared as a dataset";
  const std::string derived = "a derived diagnostic the reader does not load; star formation is off in this deck";
  test_case.readback_omits = {
      {"patch.*", no_patches},
      {"cell.level", no_patches},
      {"cell.patch_index", no_patches},
      {"gas_mirror.*",
       "gas is written from the cells and compared as cell.*; the particle rows that mirror it are not written"},
      {"cell.identity_local_row", "the merged snapshot numbers cell rows over all ranks"},
      {"particle.owning_rank", "the merged snapshot reader puts every particle on rank 0"},
      {"species.count_1", "the reader counts one gas particle for every cell"},
      {"particle.last_drift_time", "the snapshot does not store drift epochs"},
      {"metadata.config_hash*", "the reader keeps the configuration hash in its provenance, not in the state"},
      {"metadata.step_index", "the reader does not restore the step index into the state"},
      {"dataset:PartType0/StarFormationRate", derived},
      {"dataset:PartType0/ColdCloudMassFraction", derived},
      {"dataset:PartType0/EffectivePressure", derived},
      {"dataset:PartType0/EffectiveInternalEnergy", derived},
      {"dataset:PartType0/IsOnEffectiveEos", derived},
  };
  // What depends on the rank count by design. Every other field is compared.
  const std::string own_patches = "each rank builds its own root patches, so the patch layout follows the rank count";
  const std::string placement = "which rank holds an item depends on the rank count";
  test_case.rank_omits = {
      {"cell.gas_cell_id", "gas cell IDs come from per-rank ID windows"},
      {"cell.identity_local_row", "a row number is local to its rank"},
      {"cell.identity_patch_id", own_patches},
      {"cell.patch_index", own_patches},
      {"patch.*", own_patches},
      {"gas_mirror.owning_rank", placement},
      {"particle.owning_rank", placement},
      {"gravity_state.owning_rank_by_item", placement},
      {"gravity_state.slab_begin", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.slab_end", "the PM slabs divide the grid among the ranks"},
      {"gravity_state.world_size", "it is the rank count"},
      {"metadata.config_hash*", "the deck states mpi_ranks_expected, so its hash differs"},
  };
  test_case.refusals.push_back({.name = "memory_budget",
                                .overrides = {{"parallel", "process_memory_budget_bytes", "1048576"},
                                              {"parallel", "process_memory_safety_reserve_bytes", "0"}},
                                .message = "memory reservation rejected"});
  double initial_mass = 0.0;
  test_case.check = [&initial_mass](const lc::StageView& view) {
    double mass = 0.0;
    for (const auto& [key, value] : view.global) {
      if (key.first == "cell.mass") mass += value;
    }
    if (view.label == "direct") initial_mass = mass;
    CHUI_REQUIRE(std::abs(mass - initial_mass) <= 1.0e-6 * initial_mass);
  };
  return lc::runLifecycle(test_case, argc, argv);
}

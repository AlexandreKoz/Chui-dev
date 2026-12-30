# Registration of lifecycle tests (tests/support/lifecycle_harness.hpp).
#
#   chui_add_lifecycle_test(<name> <source.cpp>)
#
# builds test_integration_<name> and registers integration_<name>_mpi_np1, np2
# and np4, then integration_<name>_ranks, which compares the three.
function(chui_add_lifecycle_test name source)
  if(NOT TARGET chui_lifecycle_harness)
    add_library(chui_lifecycle_harness STATIC
      ${PROJECT_SOURCE_DIR}/tests/support/lifecycle_harness.cpp
      ${PROJECT_SOURCE_DIR}/tests/support/lifecycle_record.cpp
      ${PROJECT_SOURCE_DIR}/tests/support/lifecycle_snapshot.cpp)
    target_link_libraries(chui_lifecycle_harness PUBLIC cosmosim_all)
    if(TARGET hdf5::hdf5)
      target_link_libraries(chui_lifecycle_harness PUBLIC hdf5::hdf5)
    endif()
    target_compile_definitions(chui_lifecycle_harness PUBLIC
      CHUI_LIFECYCLE_DECK_DIR="${PROJECT_SOURCE_DIR}/tests/decks/lifecycle")
    cosmosim_apply_test_target_defaults(chui_lifecycle_harness)
  endif()
  set(target test_integration_${name})
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE chui_lifecycle_harness)
  target_compile_definitions(${target} PRIVATE ${ARGN})
  set(work ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/${name})
  foreach(np IN ITEMS 1 2 4)
    set(test integration_${name}_mpi_np${np})
    add_test(NAME ${test}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:${target}> ${MPIEXEC_POSTFLAGS} ${work})
    set_tests_properties(${test} PROPERTIES
      LABELS "integration;runtime_truth;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800
      FIXTURES_SETUP ${name}_runs)
  endforeach()
  add_test(NAME integration_${name}_ranks COMMAND $<TARGET_FILE:${target}> ${work} compare)
  set_tests_properties(integration_${name}_ranks PROPERTIES
    LABELS "integration;runtime_truth;restart;mpi" TIMEOUT 600 FIXTURES_REQUIRED ${name}_runs)
endfunction()

# The harness's own tests, on the example case: a stage broken or a case
# weakened on purpose must fail, with the message that names why.
function(chui_add_lifecycle_break_tests name)
  set(exe $<TARGET_FILE:test_integration_${name}>)
  set(work ${CMAKE_CURRENT_BINARY_DIR}/lifecycle)
  macro(chui_break_test test expected)
    add_test(NAME integration_lifecycle_${test} COMMAND ${ARGN})
    set_tests_properties(integration_lifecycle_${test} PROPERTIES PASS_REGULAR_EXPRESSION "${expected}"
      LABELS "integration;runtime_truth;restart;mpi" RUN_SERIAL TRUE TIMEOUT 900)
  endmacro()
  set(one ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} ${exe} ${MPIEXEC_POSTFLAGS})
  macro(chui_break_run fault expected)
    chui_break_test(${fault} "${expected}" ${one} ${work}/${fault} ${fault})
  endmacro()
  chui_break_run(break_regrid "regrid: no patch reached level")
  chui_break_run(break_regrid_momentum "regrid conservation: [0-9]+ differences")
  chui_break_run(break_regrid_energy "regrid conservation: [0-9]+ differences")
  chui_break_run(break_retry "the step was not rejected")
  foreach(fault IN ITEMS break_retry_cell_velocity break_retry_particle_velocity break_retry_temperature)
    chui_break_run(${fault} "lifecycle: retry after_[a-z]+: [0-9]+ differences")
  endforeach()
  foreach(fault IN ITEMS break_restart break_restart_energy break_restart_force break_restart_scheduler)
    chui_break_run(${fault} "lifecycle: restart: [0-9]+ differences")
  endforeach()
  foreach(fault IN ITEMS break_readback break_readback_velocity break_readback_pressure break_readback_metals
                         break_readback_sound_speed)
    chui_break_run(${fault} "lifecycle: readback: [0-9]+ differences")
  endforeach()
  chui_break_run(weak_level "min_amr_level must be at least 1")
  chui_break_run(weak_tolerance "a tolerance needs a reason")
  chui_break_run(weak_omission "an omission needs a field and a quoted reason")
  chui_break_run(weak_unknown_omission "matches no field")
  chui_break_run(weak_refusals "no refusal is listed")
  chui_break_run(weak_check "needs no_check_reason")
  chui_break_run(weak_retry_point "needs retry_points_reason")
  foreach(fault IN ITEMS break_ranks stale_records)
    chui_break_test(${fault} "${fault}-expected" ${CMAKE_COMMAND} -DCHUI_TEST=${exe} -DCHUI_FAULT=${fault}
      -DCHUI_MPIEXEC=${MPIEXEC_EXECUTABLE} -DCHUI_NP_FLAG=${MPIEXEC_NUMPROC_FLAG} -DCHUI_WORK=${work}/${fault}
      -P ${PROJECT_SOURCE_DIR}/tests/support/lifecycle_break_ranks.cmake)
  endforeach()
  set_tests_properties(integration_lifecycle_break_ranks PROPERTIES
    PASS_REGULAR_EXPRESSION "lifecycle: ranks 1 vs 2: [0-9]+ differences")
  set_tests_properties(integration_lifecycle_stale_records PROPERTIES
    PASS_REGULAR_EXPRESSION "left by another build or case")
endfunction()

# The composition must be compared too: one lane of a species case is changed.
function(chui_add_lifecycle_species_break_tests name)
  set(exe $<TARGET_FILE:test_integration_${name}>)
  foreach(stage IN ITEMS restart readback)
    add_test(NAME integration_lifecycle_break_species_${stage}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} ${exe} ${MPIEXEC_POSTFLAGS}
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/break_species_${stage} break_species_${stage})
    set_tests_properties(integration_lifecycle_break_species_${stage} PROPERTIES
      LABELS "integration;runtime_truth;restart;mpi" RUN_SERIAL TRUE TIMEOUT 900)
  endforeach()
  set_tests_properties(integration_lifecycle_break_species_restart PROPERTIES
    PASS_REGULAR_EXPRESSION "composition.lane_0")
  set_tests_properties(integration_lifecycle_break_species_readback PROPERTIES
    PASS_REGULAR_EXPRESSION "dataset:PartType0/CHUI_ElementMassFractions")
endfunction()

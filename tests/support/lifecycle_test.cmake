# Registration of lifecycle tests (tests/support/lifecycle_harness.hpp).
#
#   chui_add_lifecycle_test(<name> <source.cpp>)
#
# builds test_integration_<name> and registers integration_<name>_mpi_np1, np2
# and np4, then integration_<name>_ranks, which compares the three.
function(chui_add_lifecycle_test name source)
  if(NOT TARGET chui_lifecycle_harness)
    add_library(chui_lifecycle_harness STATIC ${PROJECT_SOURCE_DIR}/tests/support/lifecycle_harness.cpp)
    target_link_libraries(chui_lifecycle_harness PUBLIC cosmosim_all)
    target_compile_definitions(chui_lifecycle_harness PUBLIC
      CHUI_LIFECYCLE_DECK_DIR="${PROJECT_SOURCE_DIR}/tests/decks/lifecycle")
    cosmosim_apply_test_target_defaults(chui_lifecycle_harness)
  endif()
  set(target test_integration_${name})
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE chui_lifecycle_harness)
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

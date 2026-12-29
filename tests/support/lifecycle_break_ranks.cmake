# Runs the lifecycle test at 1, 2 and 4 ranks with one value of the 2-rank run
# moved, then compares. The comparison's output is what the test checks.
file(REMOVE_RECURSE ${CHUI_WORK})
foreach(np IN ITEMS 1 2 4)
  execute_process(COMMAND ${CHUI_MPIEXEC} ${CHUI_NP_FLAG} ${np} ${CHUI_TEST} ${CHUI_WORK} break_ranks
    RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "the ${np}-rank run failed before the comparison: ${result}")
  endif()
endforeach()
execute_process(COMMAND ${CHUI_TEST} ${CHUI_WORK} compare)

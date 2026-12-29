# Runs the lifecycle test at 1, 2 and 4 ranks, then compares. CHUI_FAULT is
# break_ranks (one value of every run depends on the rank count) or
# stale_records (the comparison is made for a different case than the runs). The
# comparison's output is what the test checks.
file(REMOVE_RECURSE ${CHUI_WORK})
set(run_fault)
set(compare_fault ${CHUI_FAULT})
if(CHUI_FAULT STREQUAL "break_ranks")
  set(run_fault break_ranks)
  set(compare_fault)
endif()
foreach(np IN ITEMS 1 2 4)
  execute_process(COMMAND ${CHUI_MPIEXEC} ${CHUI_NP_FLAG} ${np} ${CHUI_TEST} ${CHUI_WORK} ${run_fault}
    RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "the ${np}-rank run failed before the comparison: ${result}")
  endif()
endforeach()
execute_process(COMMAND ${CHUI_TEST} ${CHUI_WORK} compare ${compare_fault})

cmake_minimum_required(VERSION 3.24)

project(
  cosmosim
  VERSION 0.1.0
  DESCRIPTION "CosmoSim: desktop-first cosmological simulation framework skeleton"
  LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(cosmosim_feature_summary)
include(cosmosim_find_fftw)
include(cosmosim_toolchain_path_checks)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

function(cosmosim_require_cxx20 target_name)
  # Prefer compile features when CMake knows the compiler feature table.
  # Some CI/container toolchains report a valid compiler but leave
  # CMAKE_CXX_COMPILE_FEATURES empty; falling back to target properties keeps
  # the C++20 contract without making configure fail before tests can run.
  if("cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
  else()
    set_target_properties(${target_name} PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF)
  endif()
endfunction()

function(cosmosim_require_private_cxx20 target_name)
  if("cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    target_compile_features(${target_name} PRIVATE cxx_std_20)
  else()
    set_target_properties(${target_name} PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF)
  endif()
endfunction()

function(cosmosim_enable_test_assertions target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${target_name} PRIVATE -UNDEBUG)
  endif()
endfunction()

function(cosmosim_apply_test_target_defaults)
  get_property(cosmosim_build_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(cosmosim_target_name IN LISTS cosmosim_build_targets)
    get_target_property(cosmosim_target_type ${cosmosim_target_name} TYPE)
    if(cosmosim_target_name MATCHES "^test_" AND
       cosmosim_target_type STREQUAL "EXECUTABLE")
      cosmosim_enable_test_assertions(${cosmosim_target_name})
    endif()
  endforeach()
endfunction()

option(COSMOSIM_ENABLE_MPI "Enable MPI backend" OFF)
option(COSMOSIM_ENABLE_OPENMP "Enable OpenMP shared-memory backend when available" ON)
option(COSMOSIM_ENABLE_HDF5 "Enable HDF5 I/O backend" OFF)
option(COSMOSIM_ENABLE_FFTW "Enable FFTW backend" OFF)
option(COSMOSIM_ENABLE_FFTW_THREADS "Use libfftw3_omp for OpenMP-threaded PM FFTs when available" ON)
option(COSMOSIM_PARALLEL_CTEST "Let ctest run tests side by side (drops RUN_SERIAL)" OFF)
option(COSMOSIM_ENABLE_CUDA "Enable CUDA/cuFFT backend" OFF)
option(COSMOSIM_ENABLE_PYTHON "Enable Python tooling integration" OFF)
option(COSMOSIM_ENABLE_TRACERS "Enable tracer update module" OFF)
option(COSMOSIM_ENABLE_TESTS "Build unit and integration tests" ON)
option(COSMOSIM_ENABLE_BENCHMARKS "Build benchmark/profiling hooks" ON)
option(COSMOSIM_ENABLE_PROFILING "Enable built-in profiling instrumentation" ON)
option(COSMOSIM_ENABLE_LTO "Enable interprocedural optimization (LTO)" OFF)
option(COSMOSIM_ENABLE_NATIVE_CPU "Tune C++ targets for this host only (nonportable experiment)" OFF)
option(COSMOSIM_STRICT_IO_WARNINGS "Treat first-party cosmosim_io warnings as errors" OFF)

# Campaign II WP11: an undefined identifier in #if evaluates to 0, which is how
# a feature switch (COSMOSIM_ENABLE_*, COSMOSIM_HAVE_*) read before
# cosmosim/core/build_config.hpp silently compiles the disabled branch. Every
# first-party C++ translation unit therefore treats -Wundef as an error (the
# complete mpi-hdf5-fftw-debug tree, 854 targets, builds clean with it). System
# headers are exempt by the compiler. scripts/ci/check_feature_macro_includes.py
# remains the source-level check; this catches macro-indirect cases it cannot.
if(NOT MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wundef> $<$<COMPILE_LANGUAGE:CXX>:-Werror=undef>)
endif()
option(COSMOSIM_REQUIRE_PARALLEL_HDF5
  "Fail configure unless the selected HDF5 installation links the MPIO APIs required by collective science snapshots" OFF)
option(COSMOSIM_SELECT_SERIAL_HDF5
  "With MPI enabled, select the serial HDF5 provider (legacy sharded compatibility) instead of preferring a parallel wrapper; fail configure if a parallel provider is selected" OFF)
if(COSMOSIM_SELECT_SERIAL_HDF5 AND COSMOSIM_REQUIRE_PARALLEL_HDF5)
  message(FATAL_ERROR
    "COSMOSIM_SELECT_SERIAL_HDF5=ON contradicts COSMOSIM_REQUIRE_PARALLEL_HDF5=ON; enable at most one.")
endif()

set(COSMOSIM_FFTW_PLAN_RIGOR
    "ESTIMATE"
    CACHE STRING "FFTW planner rigor for PM plans: ESTIMATE, MEASURE, PATIENT, or EXHAUSTIVE")
set_property(CACHE COSMOSIM_FFTW_PLAN_RIGOR PROPERTY STRINGS ESTIMATE MEASURE PATIENT EXHAUSTIVE)
set(_cosmosim_valid_fftw_plan_rigors ESTIMATE MEASURE PATIENT EXHAUSTIVE)
if(NOT COSMOSIM_FFTW_PLAN_RIGOR IN_LIST _cosmosim_valid_fftw_plan_rigors)
  message(FATAL_ERROR
    "COSMOSIM_FFTW_PLAN_RIGOR='${COSMOSIM_FFTW_PLAN_RIGOR}' is invalid; "
    "expected one of: ${_cosmosim_valid_fftw_plan_rigors}")
endif()
set(COSMOSIM_FFTW_PLANNER_FLAGS "FFTW_${COSMOSIM_FFTW_PLAN_RIGOR}")

set(COSMOSIM_CTEST_DEFAULT_TIMEOUT_SECONDS
    "120"
    CACHE STRING "Default timeout in seconds for ordinary CosmoSim CTest tests")
set(COSMOSIM_CTEST_LONG_TIMEOUT_SECONDS
    "300"
    CACHE STRING "Timeout in seconds for long validation, MPI, I/O, and TreePM CTest tests")
set(COSMOSIM_CTEST_HIERARCHICAL_TIMEOUT_SECONDS
    "1800"
    CACHE STRING "Timeout in seconds for the hierarchical TreePM workflow qualification (many full runs; also the MPI deadlock bound)")

function(cosmosim_append_test_labels test_name)
  get_property(cosmosim_existing_labels TEST ${test_name} PROPERTY LABELS)
  if(NOT cosmosim_existing_labels)
    set(cosmosim_existing_labels "")
  endif()
  list(APPEND cosmosim_existing_labels ${ARGN})
  list(REMOVE_DUPLICATES cosmosim_existing_labels)
  set_tests_properties(${test_name} PROPERTIES LABELS "${cosmosim_existing_labels}")
endfunction()

function(cosmosim_mark_runtime_truth_test test_name)
  cosmosim_append_test_labels(${test_name} runtime_truth p0 ${ARGN})
endfunction()

function(cosmosim_apply_test_defaults)
  get_property(cosmosim_registered_tests DIRECTORY PROPERTY TESTS)
  foreach(cosmosim_test_name IN LISTS cosmosim_registered_tests)
    get_property(cosmosim_existing_labels TEST ${cosmosim_test_name} PROPERTY LABELS)
    if(NOT cosmosim_existing_labels)
      set(cosmosim_existing_labels "")
    endif()

    if(cosmosim_test_name MATCHES "^unit_")
      list(APPEND cosmosim_existing_labels unit)
    elseif(cosmosim_test_name MATCHES "^integration_")
      list(APPEND cosmosim_existing_labels integration)
    elseif(cosmosim_test_name MATCHES "^validation_")
      list(APPEND cosmosim_existing_labels validation)
    elseif(cosmosim_test_name MATCHES "^python_")
      # "python" is also the Python-binding backend label; offline Python
      # tools registered without that backend get a distinct tier label.
      if(COSMOSIM_ENABLE_PYTHON)
        list(APPEND cosmosim_existing_labels python)
      else()
        list(APPEND cosmosim_existing_labels python_offline)
      endif()
    endif()

    if(COSMOSIM_ENABLE_MPI AND cosmosim_test_name MATCHES "two_rank|three_rank|four_rank|eight_rank|[2348]_rank|_np[0-9]+$")
      list(APPEND cosmosim_existing_labels mpi distributed)
    endif()
    if(cosmosim_test_name MATCHES "runtime_app_smoke")
      list(APPEND cosmosim_existing_labels runtime smoke)
    endif()

    set(cosmosim_timeout "${COSMOSIM_CTEST_DEFAULT_TIMEOUT_SECONDS}")
    if(cosmosim_test_name MATCHES "mpi|three_rank|two_rank|validation_|reference_workflow|tree_pm|hierarchical_treepm|multirate|pm_periodic|snapshot|restart|runtime_app_smoke")
      set(cosmosim_timeout "${COSMOSIM_CTEST_LONG_TIMEOUT_SECONDS}")
    endif()
    if(cosmosim_test_name MATCHES "hierarchical_treepm_workflow")
      set(cosmosim_timeout "${COSMOSIM_CTEST_HIERARCHICAL_TIMEOUT_SECONDS}")
    endif()

    # Explicit fixture directories and deadlock budgets belong to each test.
    get_property(cosmosim_has_directory TEST ${cosmosim_test_name} PROPERTY WORKING_DIRECTORY SET)
    get_property(cosmosim_has_timeout TEST ${cosmosim_test_name} PROPERTY TIMEOUT SET)
    if(NOT cosmosim_has_directory)
      set_tests_properties(${cosmosim_test_name} PROPERTIES WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
    endif()
    if(NOT cosmosim_has_timeout)
      set_tests_properties(${cosmosim_test_name} PROPERTIES TIMEOUT "${cosmosim_timeout}")
    endif()

    if(cosmosim_test_name MATCHES "_np([0-9]+)$")
      set_tests_properties(${cosmosim_test_name} PROPERTIES PROCESSORS ${CMAKE_MATCH_1})
    elseif(cosmosim_test_name MATCHES "eight_rank|8_rank")
      set_tests_properties(${cosmosim_test_name} PROPERTIES PROCESSORS 8)
    elseif(cosmosim_test_name MATCHES "four_rank|4_rank")
      set_tests_properties(${cosmosim_test_name} PROPERTIES PROCESSORS 4)
    elseif(cosmosim_test_name MATCHES "three_rank|3_rank")
      set_tests_properties(${cosmosim_test_name} PROPERTIES PROCESSORS 3)
    elseif(cosmosim_test_name MATCHES "two_rank|2_rank")
      set_tests_properties(${cosmosim_test_name} PROPERTIES PROCESSORS 2)
    endif()

    if(cosmosim_existing_labels)
      list(REMOVE_DUPLICATES cosmosim_existing_labels)
      set_tests_properties(${cosmosim_test_name} PROPERTIES LABELS "${cosmosim_existing_labels}")
    endif()
  endforeach()
endfunction()

# Backward-compatibility aliases for earlier build toggles.
if(DEFINED COSMOSIM_BUILD_TESTS)
  set(COSMOSIM_ENABLE_TESTS
      "${COSMOSIM_BUILD_TESTS}"
      CACHE BOOL "Build unit and integration tests" FORCE)
endif()

if(DEFINED COSMOSIM_BUILD_BENCHMARKS)
  set(COSMOSIM_ENABLE_BENCHMARKS
      "${COSMOSIM_BUILD_BENCHMARKS}"
      CACHE BOOL "Build benchmark/profiling hooks" FORCE)
endif()

if(COSMOSIM_ENABLE_CUDA)
  enable_language(CUDA)
endif()

if(COSMOSIM_ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT cosmosim_lto_supported OUTPUT cosmosim_lto_error)
  if(NOT cosmosim_lto_supported)
    message(FATAL_ERROR "COSMOSIM_ENABLE_LTO=ON requested but IPO/LTO is not supported: ${cosmosim_lto_error}")
  endif()
endif()

if(CMAKE_BUILD_TYPE STREQUAL "")
  message(STATUS "No CMAKE_BUILD_TYPE selected; use presets for explicit Debug/Release configuration.")
endif()

include(CheckCXXSourceCompiles)
unset(COSMOSIM_HAVE_REQUIRED_CXX20_STDLIB CACHE)
check_cxx_source_compiles(
  "#include <span>\n#include <vector>\nint main(){ std::vector<int> v{1,2}; std::span<int> s(v); return s.size() == 2 ? 0 : 1; }"
  COSMOSIM_HAVE_REQUIRED_CXX20_STDLIB)
if(NOT COSMOSIM_HAVE_REQUIRED_CXX20_STDLIB)
  message(FATAL_ERROR
    "CHUI requires C++20 std::span support. Configured compiler '${CMAKE_CXX_COMPILER}' "
    "(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}) failed the capability probe.")
endif()
message(STATUS
  "CHUI toolchain: cxx=${CMAKE_CXX_COMPILER} id=${CMAKE_CXX_COMPILER_ID} version=${CMAKE_CXX_COMPILER_VERSION} cxx20_span=available")
if(COSMOSIM_ENABLE_NATIVE_CPU)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "COSMOSIM_ENABLE_NATIVE_CPU requires a GCC/Clang host toolchain; portable builds remain supported")
  endif()
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" COSMOSIM_HAVE_NATIVE_CPU_FLAG)
  if(NOT COSMOSIM_HAVE_NATIVE_CPU_FLAG)
    message(FATAL_ERROR "Selected compiler does not support the requested -march=native experiment")
  endif()
endif()

# Dependencies gated by explicit feature options.
set(COSMOSIM_HAVE_OPENMP OFF)
if(COSMOSIM_ENABLE_OPENMP)
  find_package(OpenMP QUIET COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    set(COSMOSIM_HAVE_OPENMP ON)
    message(STATUS "CosmoSim OpenMP backend enabled")
  else()
    message(STATUS "CosmoSim OpenMP backend requested but unavailable; building serial fallback")
  endif()
endif()

find_package(Threads REQUIRED)

if(COSMOSIM_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  message(STATUS
    "CHUI dependency: MPI compiler=${MPI_CXX_COMPILER} version=${MPI_CXX_VERSION} libraries=${MPI_CXX_LIBRARIES}")
endif()

set(COSMOSIM_HDF5_PARALLEL OFF)
set(COSMOSIM_HDF5_C_WRAPPER "")
if(COSMOSIM_ENABLE_HDF5)
  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_SELECT_SERIAL_HDF5)
    # Explicit serial-provider request: never auto-prefer a parallel wrapper.
    # An explicit HDF5_ROOT/HDF5_DIR/HDF5_C_COMPILER_EXECUTABLE still wins; the
    # post-probe check below fails closed if the result is parallel anyway.
    set(HDF5_PREFER_PARALLEL FALSE)
    if(NOT DEFINED HDF5_C_COMPILER_EXECUTABLE AND
       NOT DEFINED HDF5_ROOT AND NOT DEFINED HDF5_DIR)
      find_program(_cosmosim_hdf5_serial_c_wrapper NAMES h5cc.serial h5cc)
      if(_cosmosim_hdf5_serial_c_wrapper)
        set(HDF5_C_COMPILER_EXECUTABLE "${_cosmosim_hdf5_serial_c_wrapper}" CACHE FILEPATH
            "HDF5 C compiler wrapper selected by CHUI" FORCE)
        set(HDF5_NO_FIND_PACKAGE_CONFIG_FILE TRUE)
      endif()
    endif()
  elseif(COSMOSIM_ENABLE_MPI)
    set(HDF5_PREFER_PARALLEL TRUE)
    # Ubuntu/Debian can install serial hdf5-config.cmake beside an OpenMPI C
    # wrapper. Prefer the parallel C wrapper for automatic discovery, but never
    # override an explicit HDF5_ROOT/HDF5_DIR/HDF5_C_COMPILER_EXECUTABLE choice.
    if(NOT DEFINED HDF5_C_COMPILER_EXECUTABLE AND
       NOT DEFINED HDF5_ROOT AND NOT DEFINED HDF5_DIR)
      find_program(_cosmosim_hdf5_parallel_c_wrapper
        NAMES h5pcc h5pcc.openmpi h5pcc.mpich)
      if(_cosmosim_hdf5_parallel_c_wrapper)
        set(HDF5_C_COMPILER_EXECUTABLE "${_cosmosim_hdf5_parallel_c_wrapper}" CACHE FILEPATH
            "HDF5 C compiler wrapper selected by CHUI" FORCE)
        # Force FindHDF5's wrapper interrogation in this ambiguous distro case
        # instead of accepting an unrelated serial config package first.
        set(HDF5_NO_FIND_PACKAGE_CONFIG_FILE TRUE)
      endif()
    endif()
  endif()
  find_package(HDF5 QUIET COMPONENTS C)
  if(NOT HDF5_FOUND)
    message(FATAL_ERROR
      "COSMOSIM_ENABLE_HDF5=ON but the HDF5 C API was not found.\n"
      "Install the HDF5 C development package (Parallel HDF5 for production MPI), "
      "or provide -DHDF5_ROOT=/path/to/a/coherent/hdf5 installation.")
  endif()
  if(HDF5_VERSION VERSION_LESS "1.10")
    message(FATAL_ERROR
      "CosmoSim requires HDF5 >= 1.10 for the supported scientific-I/O contract; found ${HDF5_VERSION}.")
  endif()
  if(HDF5_VERSION VERSION_GREATER_EQUAL "1.15")
    message(FATAL_ERROR
      "CosmoSim's currently qualified HDF5 API range is 1.10.x through 1.14.x; found ${HDF5_VERSION}. "
      "Newer HDF5 families must be qualified explicitly before enabling production I/O.")
  endif()

  if(DEFINED HDF5_C_COMPILER_EXECUTABLE)
    set(COSMOSIM_HDF5_C_WRAPPER "${HDF5_C_COMPILER_EXECUTABLE}")
  endif()

  # HDF5_IS_PARALLEL is useful provenance, but the production truth is whether
  # the exact selected headers/libraries link the MPIO APIs CHUI calls.
  if(COSMOSIM_ENABLE_MPI)
    include(CheckCXXSourceCompiles)
    set(_cosmosim_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
    set(_cosmosim_saved_required_libraries "${CMAKE_REQUIRED_LIBRARIES}")
    set(CMAKE_REQUIRED_INCLUDES ${HDF5_INCLUDE_DIRS})
    if(TARGET HDF5::HDF5)
      set(CMAKE_REQUIRED_LIBRARIES HDF5::HDF5 MPI::MPI_CXX)
    else()
      set(CMAKE_REQUIRED_LIBRARIES ${HDF5_LIBRARIES} MPI::MPI_CXX)
    endif()
    # Check* result variables are cache-backed. The selected HDF5/MPI stack is
    # itself configuration input, so never let an older TRUE/FALSE suppress the
    # capability proof after a dependency/toolchain change.
    unset(COSMOSIM_HDF5_MPIO_CAPABILITY_PROBE CACHE)
    unset(COSMOSIM_HDF5_MPIO_CAPABILITY_PROBE)
    check_cxx_source_compiles(
      "#include <mpi.h>\n#include <hdf5.h>\n#ifndef H5_HAVE_PARALLEL\n#error Selected HDF5 headers are serial\n#endif\nint main(){ hid_t f=H5Pcreate(H5P_FILE_ACCESS); hid_t x=H5Pcreate(H5P_DATASET_XFER); if(f<0||x<0) return 1; if(H5Pset_fapl_mpio(f,MPI_COMM_WORLD,MPI_INFO_NULL)<0) return 2; if(H5Pset_dxpl_mpio(x,H5FD_MPIO_COLLECTIVE)<0) return 3; H5Pclose(x); H5Pclose(f); return 0; }"
      COSMOSIM_HDF5_MPIO_CAPABILITY_PROBE)
    set(CMAKE_REQUIRED_INCLUDES "${_cosmosim_saved_required_includes}")
    set(CMAKE_REQUIRED_LIBRARIES "${_cosmosim_saved_required_libraries}")
    if(COSMOSIM_HDF5_MPIO_CAPABILITY_PROBE)
      set(COSMOSIM_HDF5_PARALLEL ON)
    endif()
  endif()

  cosmosim_path_looks_conda("${HDF5_INCLUDE_DIRS}" _hdf5_headers_conda)
  cosmosim_path_looks_conda("${HDF5_LIBRARIES}" _hdf5_libraries_conda)
  if(HDF5_INCLUDE_DIRS AND HDF5_LIBRARIES AND NOT _hdf5_headers_conda STREQUAL _hdf5_libraries_conda)
    message(FATAL_ERROR "HDF5 provider mismatch: headers=${HDF5_INCLUDE_DIRS}; libraries=${HDF5_LIBRARIES}. Select one coherent HDF5_ROOT/provider in a fresh build directory.")
  endif()
  # Compile/link checks cannot detect compatible symbols from different HDF5
  # releases. Native configure also checks selected header/runtime versions.
  set(_cosmosim_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
  set(_cosmosim_saved_required_libraries "${CMAKE_REQUIRED_LIBRARIES}")
  set(CMAKE_REQUIRED_INCLUDES ${HDF5_INCLUDE_DIRS})
  if(TARGET HDF5::HDF5)
    set(CMAKE_REQUIRED_LIBRARIES HDF5::HDF5)
  else()
    set(CMAKE_REQUIRED_LIBRARIES ${HDF5_LIBRARIES})
  endif()
  if(COSMOSIM_ENABLE_MPI)
    list(APPEND CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)
  endif()
  if(NOT CMAKE_CROSSCOMPILING)
    include(CheckCXXSourceRuns)
    unset(COSMOSIM_HDF5_VERSION_COHERENT CACHE)
    check_cxx_source_runs("#include <hdf5.h>\nint main(){ unsigned a,b,c; if(H5get_libversion(&a,&b,&c)<0) return 1; return a!=H5_VERS_MAJOR || b!=H5_VERS_MINOR || c!=H5_VERS_RELEASE; }"
      COSMOSIM_HDF5_VERSION_COHERENT)
    if(NOT COSMOSIM_HDF5_VERSION_COHERENT)
      message(FATAL_ERROR "HDF5 header/runtime version probe failed: headers=${HDF5_INCLUDE_DIRS}; libraries=${HDF5_LIBRARIES}. Select one coherent provider; see CMakeFiles/CMakeConfigureLog.yaml or CMakeFiles/CMakeError.log.")
    endif()
  else()
    message(STATUS "Cross build: HDF5 header/runtime version execution deferred to target qualification")
  endif()
  set(CMAKE_REQUIRED_INCLUDES "${_cosmosim_saved_required_includes}")
  set(CMAKE_REQUIRED_LIBRARIES "${_cosmosim_saved_required_libraries}")

  set(_cosmosim_hdf5_primary_include "<target-provided>")
  if(HDF5_INCLUDE_DIRS)
    list(GET HDF5_INCLUDE_DIRS 0 _cosmosim_hdf5_primary_include)
  endif()
  set(_cosmosim_hdf5_primary_library "<target-provided>")
  if(HDF5_LIBRARIES)
    list(GET HDF5_LIBRARIES 0 _cosmosim_hdf5_primary_library)
  endif()
  message(STATUS
    "CHUI HDF5: version=${HDF5_VERSION} include=${_cosmosim_hdf5_primary_include} "
    "library=${_cosmosim_hdf5_primary_library} wrapper=${COSMOSIM_HDF5_C_WRAPPER} "
    "declared_parallel=${HDF5_IS_PARALLEL} mpio_probe=${COSMOSIM_HDF5_MPIO_CAPABILITY_PROBE} "
    "require_parallel=${COSMOSIM_REQUIRE_PARALLEL_HDF5}")

  if(COSMOSIM_REQUIRE_PARALLEL_HDF5 AND NOT COSMOSIM_HDF5_PARALLEL)
    message(FATAL_ERROR
      "COSMOSIM_REQUIRE_PARALLEL_HDF5=ON, but the selected HDF5 C installation cannot compile/link "
      "H5Pset_fapl_mpio/H5Pset_dxpl_mpio with the selected MPI stack. "
      "Select one coherent Parallel-HDF5 installation (for Ubuntu/OpenMPI, the h5pcc.openmpi family).")
  endif()
  if(COSMOSIM_SELECT_SERIAL_HDF5 AND COSMOSIM_HDF5_PARALLEL)
    message(FATAL_ERROR
      "COSMOSIM_SELECT_SERIAL_HDF5=ON, but the selected HDF5 provider (${COSMOSIM_HDF5_C_WRAPPER}) "
      "passed the MPIO capability probe, i.e. it is Parallel HDF5. A serial-HDF5 compatibility build "
      "must not silently test the parallel provider: point HDF5_ROOT or HDF5_C_COMPILER_EXECUTABLE "
      "at a serial installation in a fresh build directory.")
  endif()
  if(COSMOSIM_ENABLE_MPI AND NOT COSMOSIM_HDF5_PARALLEL)
    message(WARNING
      "MPI is enabled but the selected HDF5 C installation failed the MPIO capability probe. "
      "Multi-rank output.snapshot_layout=auto/single will fail closed; use a qualified Parallel HDF5 "
      "or explicitly select the legacy sharded compatibility layout.")
  endif()
endif()

set(COSMOSIM_HAVE_FFTW_MPI OFF)
if(COSMOSIM_ENABLE_FFTW)
  if(COSMOSIM_ENABLE_MPI)
    cosmosim_find_fftw(COSMOSIM_FFTW_TARGET REQUIRE_MPI)
  else()
    cosmosim_find_fftw(COSMOSIM_FFTW_TARGET)
  endif()
  if(COSMOSIM_ENABLE_MPI AND NOT "${COSMOSIM_FFTW_MPI_TARGET}" STREQUAL "")
    set(COSMOSIM_HAVE_FFTW_MPI ON)
    set(_cosmosim_saved_required_libraries "${CMAKE_REQUIRED_LIBRARIES}")
    set(CMAKE_REQUIRED_LIBRARIES ${COSMOSIM_FFTW_MPI_TARGET} ${COSMOSIM_FFTW_TARGET} MPI::MPI_CXX)
    unset(COSMOSIM_FFTW_MPI_CAPABILITY CACHE)
    check_cxx_source_compiles("#include <mpi.h>\n#include <fftw3-mpi.h>\nint main(){ ptrdiff_t n,s; fftw_mpi_init(); return fftw_mpi_local_size_3d(8,8,5,MPI_COMM_WORLD,&n,&s)<0; }"
      COSMOSIM_FFTW_MPI_CAPABILITY)
    set(CMAKE_REQUIRED_LIBRARIES "${_cosmosim_saved_required_libraries}")
    if(NOT COSMOSIM_FFTW_MPI_CAPABILITY)
      message(FATAL_ERROR "Selected FFTW-MPI headers/libraries cannot compile/link with selected MPI: ${COSMOSIM_FFTW_MPI_TARGET}")
    endif()
  endif()
  message(STATUS
    "CHUI dependency: FFTW target=${COSMOSIM_FFTW_TARGET} version=${FFTW_VERSION} mpi_target=${COSMOSIM_FFTW_MPI_TARGET}")
endif()

# Conda MPI is supported when selected explicitly, but make mixed-prefix risk visible.
# A system compiler/dependency stack paired accidentally with a Conda MPI wrapper is
# a common first-light failure mode; warn without overriding the user's selection.
if(COSMOSIM_ENABLE_MPI)
  cosmosim_path_looks_conda("${MPI_CXX_COMPILER}" _cosmosim_mpi_looks_conda)
  if(_cosmosim_mpi_looks_conda)
    set(_cosmosim_mixed_prefix_risk OFF)
    cosmosim_path_looks_conda("${CMAKE_CXX_COMPILER}" _cosmosim_cxx_looks_conda)
    if(NOT _cosmosim_cxx_looks_conda)
      set(_cosmosim_mixed_prefix_risk ON)
    endif()
    if(COSMOSIM_ENABLE_HDF5)
      cosmosim_path_looks_conda("${HDF5_LIBRARIES}" _cosmosim_hdf5_looks_conda)
      if(NOT _cosmosim_hdf5_looks_conda)
        set(_cosmosim_mixed_prefix_risk ON)
      endif()
    endif()
    if(_cosmosim_mixed_prefix_risk)
      message(WARNING
        "CHUI toolchain mixed-prefix risk: MPI compiler='${MPI_CXX_COMPILER}', "
        "C++ compiler='${CMAKE_CXX_COMPILER}', HDF5='${HDF5_LIBRARIES}', "
        "FFTW target='${COSMOSIM_FFTW_TARGET}'. Explicit selections remain authoritative; "
        "verify that MPI/HDF5/FFTW were built against a compatible ABI stack.")
    endif()
  endif()
endif()

if(COSMOSIM_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

if(COSMOSIM_ENABLE_PYTHON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    message(FATAL_ERROR
      "COSMOSIM_ENABLE_PYTHON=ON but pybind11 was not found.\n"
      "Install pybind11 (pip/conda/system package) or provide -Dpybind11_DIR=/path/to/pybind11/share/cmake/pybind11.")
  endif()
endif()

# Build metadata and generated configuration header.
include(cmake/cosmosim_source_identity.cmake)
set(COSMOSIM_SELECTED_PRESET "${COSMOSIM_PRESET_NAME}")
if(COSMOSIM_SELECTED_PRESET STREQUAL "")
  if(DEFINED ENV{CMAKE_PRESET_NAME})
    set(COSMOSIM_SELECTED_PRESET "$ENV{CMAKE_PRESET_NAME}")
  else()
    set(COSMOSIM_SELECTED_PRESET "manual")
  endif()
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" COSMOSIM_BUILD_TYPE_UPPER)
set(COSMOSIM_EFFECTIVE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
if(NOT COSMOSIM_BUILD_TYPE_UPPER STREQUAL "" AND DEFINED CMAKE_CXX_FLAGS_${COSMOSIM_BUILD_TYPE_UPPER})
  string(APPEND COSMOSIM_EFFECTIVE_CXX_FLAGS " ${CMAKE_CXX_FLAGS_${COSMOSIM_BUILD_TYPE_UPPER}}")
endif()
string(STRIP "${COSMOSIM_EFFECTIVE_CXX_FLAGS}" COSMOSIM_EFFECTIVE_CXX_FLAGS)
if(COSMOSIM_ENABLE_NATIVE_CPU)
  string(APPEND COSMOSIM_EFFECTIVE_CXX_FLAGS " -march=native -ffp-contract=off")
endif()
string(REPLACE "\\" "\\\\" COSMOSIM_EFFECTIVE_CXX_FLAGS_ESCAPED "${COSMOSIM_EFFECTIVE_CXX_FLAGS}")
string(REPLACE "\"" "\\\"" COSMOSIM_EFFECTIVE_CXX_FLAGS_ESCAPED "${COSMOSIM_EFFECTIVE_CXX_FLAGS_ESCAPED}")

set(COSMOSIM_GENERATED_INCLUDE_DIR "${CMAKE_BINARY_DIR}/generated/include")
set(COSMOSIM_DEPENDENCY_PROVIDERS "mpi=${MPI_CXX_COMPILER}|${MPI_CXX_LIBRARIES};hdf5=${HDF5_VERSION}|${HDF5_INCLUDE_DIRS}|${HDF5_LIBRARIES};fftw=${FFTW_VERSION}|${COSMOSIM_FFTW_TARGET}|${COSMOSIM_FFTW_MPI_TARGET}")
string(REPLACE "\\" "\\\\" COSMOSIM_DEPENDENCY_PROVIDERS_ESCAPED "${COSMOSIM_DEPENDENCY_PROVIDERS}")
string(REPLACE "\"" "\\\"" COSMOSIM_DEPENDENCY_PROVIDERS_ESCAPED "${COSMOSIM_DEPENDENCY_PROVIDERS_ESCAPED}")
file(MAKE_DIRECTORY "${COSMOSIM_GENERATED_INCLUDE_DIR}/cosmosim/core")

configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/templates/build_config.hpp.in"
  "${COSMOSIM_GENERATED_INCLUDE_DIR}/cosmosim/core/build_config.hpp"
  @ONLY)

add_library(cosmosim_core STATIC
  src/core/version.cpp
  src/core/module_registry.cpp
  src/core/config.cpp
  src/core/config_rt_bh_agn.cpp
  src/core/config_extended_physics.cpp
  src/core/config_extended_physics_sections.cpp
  src/core/provenance.cpp
  src/core/cuda_runtime.cpp
  src/core/cosmology.cpp
  src/core/units.cpp
  src/core/simulation_state.cpp
  src/core/simulation_state_structures.cpp
  src/core/gas_composition_sidecar.cpp
  src/core/simulation_state_ownership.cpp
  src/core/simulation_state_species.cpp
  src/core/simulation_state_metadata.cpp
  src/core/simulation_state_active_views.cpp
  src/core/soa_storage.cpp
  src/core/simulation_mode.cpp
  src/core/time_integration.cpp
  src/core/profiling.cpp
  src/core/memory_governor.cpp
  src/core/memory_accounting.cpp
  src/core/process_memory.cpp
  src/core/node_memory_admission.cpp
  src/core/stage_transaction.cpp
  src/core/openmp_runtime.cpp)

add_executable(cosmosim_treepm_experiment_configs tools/treepm_experiment_configs.cpp)
target_link_libraries(cosmosim_treepm_experiment_configs PRIVATE cosmosim_core)
cosmosim_require_cxx20(cosmosim_treepm_experiment_configs)

target_include_directories(cosmosim_core
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${COSMOSIM_GENERATED_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${PROJECT_SOURCE_DIR}/src)

cosmosim_require_cxx20(cosmosim_core)

target_compile_definitions(cosmosim_core
  PUBLIC
    COSMOSIM_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    COSMOSIM_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    COSMOSIM_VERSION_PATCH=${PROJECT_VERSION_PATCH}
    COSMOSIM_ENABLE_PROFILING=$<BOOL:${COSMOSIM_ENABLE_PROFILING}>)


if(COSMOSIM_HAVE_OPENMP)
  target_link_libraries(cosmosim_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(COSMOSIM_ENABLE_LTO)
  set_property(TARGET cosmosim_core PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

add_library(cosmosim_gravity STATIC
  src/gravity/gravity_memory.cpp
  src/gravity/pm_solver.cpp
  src/gravity/tree_ordering.cpp
  src/gravity/tree_gravity.cpp
  src/gravity/tree_pm_coupling.cpp)
if(COSMOSIM_ENABLE_CUDA)
  target_sources(cosmosim_gravity PRIVATE src/gravity/pm_cuda_kernels.cu)
  set_target_properties(cosmosim_gravity PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)
endif()
add_library(cosmosim_hydro STATIC
  src/hydro/hydro_boundary_conditions.cpp
  src/hydro/hydro_cartesian_patch.cpp
  src/hydro/hydro_core_solver.cpp
  src/hydro/hydro_shadow_reference.cpp
  src/hydro/hydro_reconstruction.cpp
  src/hydro/hydro_riemann.cpp
  src/hydro/gas_thermodynamic_refresh.cpp)
add_library(cosmosim_amr STATIC
  src/amr/amr_framework.cpp
  src/amr/amr_hydro_geometry.cpp
  src/amr/amr_ghost_fill.cpp
  src/amr/amr_hydro_orchestrator.cpp
  src/amr/amr_production_regrid.cpp
  src/amr/amr_sidecar_host_remap.cpp
  src/amr/amr_geometry_coverage.cpp)
add_library(cosmosim_physics STATIC
  src/physics/cooling_heating.cpp
  src/physics/effective_multiphase_ism.cpp
  src/physics/black_hole_agn.cpp
  src/physics/star_formation.cpp
  src/physics/stellar_evolution.cpp
  src/physics/stellar_feedback.cpp
  src/physics/metal_diffusion.cpp
  src/physics/element_diffusion.cpp
  src/physics/stellar_wind.cpp
  src/physics/tracer_support.cpp
  src/physics/baryon_composition.cpp
  src/physics/composition_transport.cpp
  src/physics/composition_particle_closure.cpp
  src/physics/chemical_network.cpp
  src/physics/radiation_background.cpp
  src/physics/metal_cooling_table.cpp
  src/physics/metal_ion_network.cpp
  src/physics/thermochemistry.cpp
  src/physics/thermochemistry_operator.cpp
  src/physics/baryonic_source_stage.cpp
  src/physics/baryonic_runtime_config.cpp
  src/physics/ism_dust_sgs.cpp
  src/physics/stellar_population.cpp
  src/physics/supernova_feedback.cpp
  src/physics/source_interval.cpp
  src/physics/source_transaction.cpp
  src/physics/black_hole/bh_engine_state.cpp
  src/physics/black_hole/bh_lifecycle.cpp
  src/physics/black_hole/bh_supply.cpp
  src/physics/black_hole/bh_disk.cpp
  src/physics/black_hole/bh_budget.cpp
  src/physics/black_hole/bh_dynamics.cpp
  src/physics/black_hole/bh_merger.cpp
  src/physics/black_hole/bh_spin.cpp
  src/physics/black_hole/bh_neighborhood.cpp
  src/physics/black_hole/bh_engine.cpp
  src/physics/black_hole/bh_seed_provider.cpp
  src/physics/agn/agn_injection.cpp
  src/physics/agn/agn_refinement_queue.cpp
  src/physics/agn/agn_magnetic.cpp)
add_library(cosmosim_io STATIC
  src/io/internal/io_contract.cpp
  src/io/transactional_file.cpp
  src/io/snapshot_conversion.cpp
  src/io/snapshot_set.cpp
  src/io/snapshot_validator.cpp
  src/io/ic_manifest.cpp
  src/io/ic_record_codec.cpp
  src/io/ic_reader.cpp
  src/io/ic_file_set_manifest.cpp
  src/io/ic_stream_ingestion.cpp
  src/io/ic_serial_ingestion.cpp
  src/io/ic_mpi_collectives.cpp
  src/io/ic_failure_protocol.cpp
  src/io/ic_distributed_audit.cpp
  src/io/ic_distributed_ingestion.cpp
  src/io/ic_canonical_bundle.cpp
  src/io/ic_conversion_catalog.cpp
  src/io/ic_reader_session.cpp
  src/io/ic_byte_codec.cpp
  src/io/ic_sha256.cpp
  src/io/collective_hdf5_protocol.cpp
  src/io/snapshot_hdf5.cpp
  src/io/restart_checkpoint.cpp
  src/io/restart_set.cpp
  src/io/mhd_restart_state.cpp)
add_library(cosmosim_analysis STATIC
  src/analysis/diagnostics.cpp
  src/analysis/halo_catalogue.cpp
  src/analysis/halo_workflow.cpp
  src/analysis/subfind.cpp
  src/analysis/subhalo_matching.cpp
  src/analysis/subhalo_unbinding.cpp
  src/analysis/zoom_contamination.cpp)
add_library(cosmosim_parallel STATIC
  src/parallel/distributed_memory.cpp
  src/parallel/distributed_memory_transport.cpp
  src/parallel/distributed_memory_diagnostics.cpp
  src/parallel/distributed_memory_ghost.cpp
  src/parallel/distributed_memory_restart.cpp
  src/parallel/distributed_memory_pm.cpp
  src/parallel/distributed_memory_mpi.cpp
  src/parallel/distributed_memory_tree_pm.cpp
  src/parallel/distributed_memory_amr.cpp
  src/parallel/composition_exchange.cpp
  src/parallel/distributed_memory_hydro.cpp
  src/parallel/distributed_memory_device.cpp
  src/parallel/node_memory_pool.cpp)
target_link_libraries(cosmosim_gravity PUBLIC cosmosim_parallel)
target_link_libraries(cosmosim_analysis PUBLIC cosmosim_parallel)

# CHUI-MHD-REF-v1 magnetohydrodynamics module. Depends on cosmosim_core only
# (core never includes mhd). Source-implemented and unvalidated; the production
# workflow rejects mhd.enabled=true at capability admission until the
# magnetized kHydroUpdate dispatch is wired (see
# docs/architecture/chui_mhd_implementation_pass01_status.md).
add_library(cosmosim_mhd STATIC
  src/mhd/internal/mhd_sha256.cpp
  src/mhd/mhd_amr.cpp
  src/mhd/mhd_eos.cpp
  src/mhd/mhd_geometry.cpp
  src/mhd/mhd_induction.cpp
  src/mhd/mhd_initial_conditions.cpp
  src/mhd/mhd_level_stepper.cpp
  src/mhd/mhd_level_topology.cpp
  src/mhd/mhd_memory.cpp
  src/mhd/mhd_riemann.cpp
  src/mhd/mhd_runtime_adapter.cpp
  src/mhd/mhd_state.cpp
  src/mhd/mhd_step_operator.cpp
  src/mhd/mhd_transport.cpp
  src/mhd/mhd_validation.cpp)

# CHUI-RT-BH-AGN-REF-v1 radiative transfer module (multigroup M1, PD-ARS IMEX,
# matter coupling, cosmological edge transfer, AMR operators, AGN sources and
# P1 angular backends). Depends on cosmosim_core and cosmosim_physics (the
# thermochemistry authority and the BH engine store); core never includes it.
# Source-implemented and unvalidated (docs/architecture/
# chui_rt_bh_agn_implementation_pass01_status.md).
add_library(cosmosim_radiation STATIC
  src/radiation/radiation_closure.cpp
  src/radiation/radiation_spectrum.cpp
  src/radiation/radiation_transport.cpp
  src/radiation/radiation_matter_coupling.cpp
  src/radiation/radiation_cosmology.cpp
  src/radiation/radiation_runtime.cpp
  src/radiation/radiation_amr.cpp
  src/radiation/radiation_sources.cpp
  src/radiation/radiation_angular.cpp
  src/radiation/radiation_stellar_sources.cpp
  src/radiation/radiation_reference_transport.cpp
  src/radiation/radiation_causal_transport.cpp)

# CHUI-EXT-PHYS-REF-v1 S02 shared spectral/atomic/Boltzmann data services.
# Depends on cosmosim_core only. Source-implemented, NOT compiled in pass 01
# (docs/architecture/chui_extended_physics_implementation_pass01_status.md).
add_library(cosmosim_spectral STATIC
  src/spectral/atomic_data.cpp
  src/spectral/boltzmann_tables.cpp
  src/spectral/frequency_axis.cpp
  src/spectral/reference_fft.cpp)

# CHUI-EXT-PHYS-REF-v1 S03 read-only leaf ray and lightcone service
# (depends on core only; observables consume it, it never mutates state).
add_library(cosmosim_lightcone STATIC
  src/lightcone/ray_geometry.cpp
  src/lightcone/lightcone_plan.cpp)

# CHUI-EXT-PHYS-REF-v1 CR01-CR07 cosmic-ray kernels (grey, two-moment,
# spectral, losses/injection). Depends on mhd (RKL2 coefficients) and spectral.
add_library(cosmosim_cosmic_rays STATIC
  src/cosmic_rays/cosmic_ray_transport.cpp
  src/cosmic_rays/cosmic_ray_spectrum.cpp
  src/cosmic_rays/cosmic_ray_spectral_two_moment.cpp
  src/cosmic_rays/cosmic_ray_sources.cpp)

# CHUI-EXT-PHYS-REF-v1 O01-O05 virtual interferometer (sky consumer only).
add_library(cosmosim_instruments STATIC
  src/instruments/interferometry.cpp)

# CHUI-EXT-PHYS-REF-v1 L/C/RA observables (read-only consumers of state and
# the lightcone geometry): line transfer, resonant Ly-a, CMB secondaries,
# radio/Stokes transfer, FITS products, inline pipeline.
add_library(cosmosim_observables STATIC
  src/observables/gas_science_view.cpp
  src/observables/line_transfer.cpp
  src/observables/resonant_lyman_alpha.cpp
  src/observables/cmb_secondaries.cpp
  src/observables/radio_transfer.cpp
  src/observables/fits_writer.cpp
  src/observables/lightcone_product.cpp
  src/observables/observable_pipeline.cpp)

# CHUI-EXT-PHYS-REF-v1 N01-N05 massive-neutrino methods: PM spectral source
# (transfer ratio / linear response), reference particle/delta-f kernels and
# species statistics. Depends on spectral, gravity (hook interface), parallel.
add_library(cosmosim_neutrinos STATIC
  src/neutrinos/neutrino_linear_response.cpp
  src/neutrinos/neutrino_particles.cpp
  src/neutrinos/species_power_spectrum.cpp)

add_library(cosmosim_workflows STATIC
  src/workflows/analysis_runtime.cpp
  src/workflows/gravity_runtime.cpp
  src/workflows/halo_catalogue_output.cpp
  src/workflows/hydro_amr_runtime.cpp
  src/workflows/amr_migration_payload.cpp
  src/workflows/initial_condition_runtime.cpp
  src/workflows/internal/cartesian_gas_cell_layout.cpp
  src/workflows/internal/metal_diffusion_topology.cpp
  src/workflows/internal/distributed_element_diffusion.cpp
  src/workflows/internal/gas_cell_ownership.cpp
  src/workflows/internal/migration_stream_exchange.cpp
  src/workflows/internal/startup_partition_proof.cpp
  src/workflows/internal/migration_wire.cpp
  src/workflows/internal/migration_exact_proof.cpp
  src/workflows/internal/amr_geometry_assurance.cpp
  src/workflows/internal/gravity_scratch_admission.cpp
  src/workflows/internal/mhd_runtime_bridge.cpp
  src/workflows/internal/gas_composition_cache.cpp
  src/workflows/internal/mhd_composition_attempt.cpp
  src/workflows/internal/composition_donor_stream.cpp
  src/workflows/internal/collective_regrid_transaction.cpp
  src/workflows/internal/rt_bh_agn_bridge.cpp
  src/workflows/internal/gravity_force_endpoint.cpp
  src/workflows/migration_balance_runtime.cpp
  src/workflows/output_restart_runtime.cpp
  src/workflows/internal/restart_set_commit.cpp
  src/workflows/internal/snapshot_identity.cpp
  src/workflows/particle_ghost_runtime.cpp
  src/workflows/reference_runtime_composition.cpp
  src/workflows/restart_verification.cpp
  src/workflows/runtime_capabilities.cpp
  src/workflows/runtime_console_reporter.cpp
  src/workflows/runtime_module_registry.cpp
  src/workflows/runtime_resources.cpp
  src/workflows/runtime_services.cpp
  src/workflows/source_runtime.cpp
  src/workflows/time_coordinator.cpp
  src/workflows/snapshot_verification.cpp
  src/workflows/reference_workflow.cpp)

set(COSMOSIM_MODULE_LIBS
  cosmosim_spectral
  cosmosim_instruments
  cosmosim_observables
  cosmosim_cosmic_rays
  cosmosim_lightcone
  cosmosim_neutrinos
  cosmosim_mhd
  cosmosim_radiation
  cosmosim_gravity
  cosmosim_hydro
  cosmosim_amr
  cosmosim_physics
  cosmosim_io
  cosmosim_analysis
  cosmosim_parallel
  cosmosim_workflows)

foreach(module_lib IN LISTS COSMOSIM_MODULE_LIBS)
  target_include_directories(${module_lib}
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
      $<BUILD_INTERFACE:${COSMOSIM_GENERATED_INCLUDE_DIR}>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
      ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(${module_lib} PUBLIC cosmosim_core)
  cosmosim_require_cxx20(${module_lib})

  if(COSMOSIM_ENABLE_LTO)
    set_property(TARGET ${module_lib} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
  endif()
endforeach()

if(COSMOSIM_STRICT_IO_WARNINGS)
  if(MSVC)
    target_compile_options(cosmosim_io PRIVATE /W4 /WX /permissive-)
  else()
    target_compile_options(cosmosim_io PRIVATE
      -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
      -Wundef -Wformat=2 -Wnull-dereference -Werror)
  endif()
endif()

target_link_libraries(cosmosim_radiation PUBLIC cosmosim_physics cosmosim_lightcone cosmosim_parallel)
target_link_libraries(cosmosim_instruments PUBLIC cosmosim_spectral)
target_link_libraries(cosmosim_observables PUBLIC cosmosim_spectral cosmosim_lightcone cosmosim_radiation cosmosim_instruments)
target_link_libraries(cosmosim_cosmic_rays PUBLIC cosmosim_mhd cosmosim_spectral)
target_link_libraries(cosmosim_neutrinos PUBLIC cosmosim_spectral cosmosim_gravity cosmosim_parallel)

target_link_libraries(cosmosim_workflows
  PUBLIC
    cosmosim_observables
    cosmosim_neutrinos
    cosmosim_spectral
    cosmosim_radiation
    cosmosim_mhd
    cosmosim_analysis
    cosmosim_gravity
    cosmosim_hydro
    cosmosim_amr
    cosmosim_io
    cosmosim_parallel
    cosmosim_physics)

target_link_libraries(cosmosim_io PUBLIC cosmosim_parallel cosmosim_physics)
target_link_libraries(cosmosim_amr PUBLIC cosmosim_hydro)

if(COSMOSIM_ENABLE_MPI)
  target_link_libraries(cosmosim_parallel PUBLIC MPI::MPI_CXX)
endif()

if(COSMOSIM_ENABLE_HDF5)
  if(TARGET HDF5::HDF5)
    target_link_libraries(cosmosim_io PUBLIC HDF5::HDF5)
    # MHD transport-coefficient table provider reads versioned HDF5 tables.
    target_link_libraries(cosmosim_mhd PRIVATE HDF5::HDF5)
  else()
    target_include_directories(cosmosim_io PUBLIC ${HDF5_INCLUDE_DIRS})
    target_link_libraries(cosmosim_io PUBLIC ${HDF5_LIBRARIES})
    target_include_directories(cosmosim_mhd PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(cosmosim_mhd PRIVATE ${HDF5_LIBRARIES})
  endif()
  # A parallel HDF5 build's H5public.h includes <mpi.h>, so every translation
  # unit that includes <hdf5.h> needs MPI's usage requirements, not only the
  # targets that call MPI themselves (cosmosim_mhd reads HDF5 tables but makes
  # no MPI calls).
  if(COSMOSIM_HDF5_PARALLEL AND TARGET MPI::MPI_CXX)
    target_link_libraries(cosmosim_io PUBLIC MPI::MPI_CXX)
    target_link_libraries(cosmosim_mhd PRIVATE MPI::MPI_CXX)
  endif()
endif()

if(COSMOSIM_ENABLE_FFTW)
  target_compile_definitions(cosmosim_gravity PRIVATE COSMOSIM_FFTW_PLANNER_FLAGS=${COSMOSIM_FFTW_PLANNER_FLAGS})
  # Optional threaded FFTW. When libfftw3_omp is available PM plans use the
  # OpenMP team size; otherwise the serial FFTW backend is retained.
  set(COSMOSIM_FFTW_THREADS OFF)
  if(COSMOSIM_ENABLE_FFTW_THREADS AND COSMOSIM_HAVE_OPENMP)
    find_library(COSMOSIM_FFTW_OMP_LIBRARY NAMES fftw3_omp)
    if(COSMOSIM_FFTW_OMP_LIBRARY)
      # Static archives require the threads layer before the serial library.
      target_link_libraries(cosmosim_gravity PUBLIC ${COSMOSIM_FFTW_OMP_LIBRARY})
      set(COSMOSIM_FFTW_THREADS ON)
    endif()
  endif()
  target_compile_definitions(cosmosim_gravity PRIVATE COSMOSIM_FFTW_THREADS=$<BOOL:${COSMOSIM_FFTW_THREADS}>)
  message(STATUS "CHUI dependency: FFTW OpenMP threads=${COSMOSIM_FFTW_THREADS} library=${COSMOSIM_FFTW_OMP_LIBRARY}")
  target_link_libraries(cosmosim_gravity PUBLIC ${COSMOSIM_FFTW_TARGET})
  target_link_libraries(cosmosim_analysis PUBLIC ${COSMOSIM_FFTW_TARGET})
  if(COSMOSIM_ENABLE_MPI)
    # pm_solver.cpp includes mpi.h/fftw3-mpi.h and calls MPI collectives in
    # distributed slab paths. Link MPI directly here instead of relying on an
    # FFTW imported target to propagate MPI's include and link interfaces;
    # distro/pkg-config FFTW MPI targets are not consistent about doing so.
    target_link_libraries(cosmosim_gravity PUBLIC MPI::MPI_CXX ${COSMOSIM_FFTW_MPI_TARGET})
  endif()
endif()

if(COSMOSIM_ENABLE_CUDA)
  # core/device_buffer.hpp calls the CUDA runtime inline, so every consumer of
  # the core headers needs it, not only the gravity backend.
  target_link_libraries(cosmosim_core PUBLIC CUDA::cudart)
  target_link_libraries(cosmosim_gravity PUBLIC CUDA::cufft CUDA::cudart)
endif()

add_library(cosmosim_all INTERFACE)
target_link_libraries(cosmosim_all
  INTERFACE
    cosmosim_core
    ${COSMOSIM_MODULE_LIBS})

set_target_properties(cosmosim_core PROPERTIES EXPORT_NAME core)
set_target_properties(cosmosim_mhd PROPERTIES EXPORT_NAME mhd)
set_target_properties(cosmosim_radiation PROPERTIES EXPORT_NAME radiation)
set_target_properties(cosmosim_spectral PROPERTIES EXPORT_NAME spectral)
set_target_properties(cosmosim_instruments PROPERTIES EXPORT_NAME instruments)
set_target_properties(cosmosim_observables PROPERTIES EXPORT_NAME observables)
set_target_properties(cosmosim_cosmic_rays PROPERTIES EXPORT_NAME cosmic_rays)
set_target_properties(cosmosim_lightcone PROPERTIES EXPORT_NAME lightcone)
set_target_properties(cosmosim_neutrinos PROPERTIES EXPORT_NAME neutrinos)
set_target_properties(cosmosim_gravity PROPERTIES EXPORT_NAME gravity)
set_target_properties(cosmosim_hydro PROPERTIES EXPORT_NAME hydro)
set_target_properties(cosmosim_amr PROPERTIES EXPORT_NAME amr)
set_target_properties(cosmosim_physics PROPERTIES EXPORT_NAME physics)
set_target_properties(cosmosim_io PROPERTIES EXPORT_NAME io)
set_target_properties(cosmosim_analysis PROPERTIES EXPORT_NAME analysis)
set_target_properties(cosmosim_parallel PROPERTIES EXPORT_NAME parallel)
set_target_properties(cosmosim_workflows PROPERTIES EXPORT_NAME workflows)
set_target_properties(cosmosim_all PROPERTIES EXPORT_NAME all)

add_library(CosmoSim::core ALIAS cosmosim_core)
add_library(CosmoSim::mhd ALIAS cosmosim_mhd)
add_library(CosmoSim::radiation ALIAS cosmosim_radiation)
add_library(CosmoSim::spectral ALIAS cosmosim_spectral)
add_library(CosmoSim::instruments ALIAS cosmosim_instruments)
add_library(CosmoSim::observables ALIAS cosmosim_observables)
add_library(CosmoSim::cosmic_rays ALIAS cosmosim_cosmic_rays)
add_library(CosmoSim::lightcone ALIAS cosmosim_lightcone)
add_library(CosmoSim::neutrinos ALIAS cosmosim_neutrinos)
add_library(CosmoSim::gravity ALIAS cosmosim_gravity)
add_library(CosmoSim::hydro ALIAS cosmosim_hydro)
add_library(CosmoSim::amr ALIAS cosmosim_amr)
add_library(CosmoSim::physics ALIAS cosmosim_physics)
add_library(CosmoSim::io ALIAS cosmosim_io)
add_library(CosmoSim::analysis ALIAS cosmosim_analysis)
add_library(CosmoSim::parallel ALIAS cosmosim_parallel)
add_library(CosmoSim::workflows ALIAS cosmosim_workflows)
add_library(CosmoSim::all ALIAS cosmosim_all)

add_executable(cosmosim_harness src/core/harness_main.cpp)
target_link_libraries(cosmosim_harness PRIVATE cosmosim_all)


set(COSMOSIM_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CosmoSim")
set(COSMOSIM_INSTALL_TARGETS
  cosmosim_core
  cosmosim_spectral
  cosmosim_instruments
  cosmosim_observables
  cosmosim_cosmic_rays
  cosmosim_lightcone
  cosmosim_neutrinos
  cosmosim_mhd
  cosmosim_radiation
  cosmosim_gravity
  cosmosim_hydro
  cosmosim_amr
  cosmosim_physics
  cosmosim_io
  cosmosim_analysis
  cosmosim_parallel
  cosmosim_workflows
  cosmosim_all)

install(TARGETS ${COSMOSIM_INSTALL_TARGETS}
  EXPORT CosmoSimTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/cosmosim"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING PATTERN "*.hpp")
install(FILES
  "${COSMOSIM_GENERATED_INCLUDE_DIR}/cosmosim/core/build_config.hpp"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cosmosim/core")

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/templates/CosmoSimConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/CosmoSimConfig.cmake"
  INSTALL_DESTINATION "${COSMOSIM_INSTALL_CMAKEDIR}")
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/CosmoSimConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion)

install(EXPORT CosmoSimTargets
  FILE CosmoSimTargets.cmake
  NAMESPACE CosmoSim::
  DESTINATION "${COSMOSIM_INSTALL_CMAKEDIR}")
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/CosmoSimConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/CosmoSimConfigVersion.cmake"
  "${PROJECT_SOURCE_DIR}/cmake/cosmosim_find_fftw.cmake"
  "${PROJECT_SOURCE_DIR}/cmake/FindFFTW3.cmake"
  DESTINATION "${COSMOSIM_INSTALL_CMAKEDIR}")


if(COSMOSIM_ENABLE_PYTHON)
  pybind11_add_module(_cosmosim MODULE src/python_bindings.cpp)
  target_link_libraries(_cosmosim PRIVATE cosmosim_all)
  cosmosim_require_private_cxx20(_cosmosim)

  set_target_properties(_cosmosim PROPERTIES
    OUTPUT_NAME "_cosmosim"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/cosmosim")

  add_custom_target(cosmosim_python_package ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/python/cosmosim"
    COMMAND ${CMAKE_COMMAND} -E copy "${PROJECT_SOURCE_DIR}/python/cosmosim/__init__.py" "${CMAKE_BINARY_DIR}/python/cosmosim/__init__.py"
    COMMAND ${CMAKE_COMMAND} -E copy "${PROJECT_SOURCE_DIR}/python/cosmosim/analysis.py" "${CMAKE_BINARY_DIR}/python/cosmosim/analysis.py"
    DEPENDS _cosmosim)
endif()

if(COSMOSIM_ENABLE_TESTS)
  enable_testing()

  add_executable(
    test_unit_assertions_enabled
    tests/unit/test_assertions_enabled.cpp)
  add_test(NAME unit_assertions_enabled COMMAND test_unit_assertions_enabled)

  add_executable(test_unit_header_smoke tests/unit/test_header_smoke.cpp)
  target_link_libraries(test_unit_header_smoke PRIVATE cosmosim_all)
  add_test(NAME unit_header_smoke COMMAND test_unit_header_smoke)

  add_executable(test_unit_benchmark_harness_smoke tests/unit/test_benchmark_harness_smoke.cpp)
  target_link_libraries(test_unit_benchmark_harness_smoke PRIVATE cosmosim_core)
  target_include_directories(test_unit_benchmark_harness_smoke PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME unit_benchmark_harness_smoke COMMAND test_unit_benchmark_harness_smoke)

  add_executable(test_integration_harness tests/integration/test_integration_harness.cpp)
  target_link_libraries(test_integration_harness PRIVATE cosmosim_all)
  add_test(NAME integration_harness COMMAND test_integration_harness)

  add_executable(test_integration_reference_workflow tests/integration/test_reference_workflow_end_to_end.cpp)
  target_link_libraries(test_integration_reference_workflow PRIVATE cosmosim_all)
  add_test(NAME integration_reference_workflow COMMAND test_integration_reference_workflow)

  add_executable(
    test_integration_runtime_descriptor_probe
    tests/integration/test_runtime_descriptor_probe.cpp)
  target_link_libraries(test_integration_runtime_descriptor_probe PRIVATE cosmosim_all)
  add_test(
    NAME integration_runtime_descriptor_probe
    COMMAND test_integration_runtime_descriptor_probe)
  cosmosim_mark_runtime_truth_test(
    integration_runtime_descriptor_probe workflow integration runtime_registry)

  if(COSMOSIM_ENABLE_HDF5)
  add_executable(
    test_integration_reference_workflow_hydro_row_order
    tests/integration/test_reference_workflow_hydro_row_order.cpp)
  target_link_libraries(test_integration_reference_workflow_hydro_row_order PRIVATE cosmosim_all)
  add_test(
    NAME integration_reference_workflow_hydro_row_order
    COMMAND test_integration_reference_workflow_hydro_row_order)
  cosmosim_mark_runtime_truth_test(
    integration_reference_workflow_hydro_row_order
    restart scheduler hydro gas workflow geometry integration)

  add_executable(
    test_integration_reference_workflow_cosmological_composition
    tests/integration/test_reference_workflow_cosmological_composition.cpp)
  target_link_libraries(test_integration_reference_workflow_cosmological_composition PRIVATE cosmosim_all)
  add_test(
    NAME integration_reference_workflow_cosmological_composition
    COMMAND test_integration_reference_workflow_cosmological_composition)

  # Observes the run's own governor through GNU ld --wrap on MemoryGovernor::reserve.
  if(UNIX AND NOT APPLE)
    add_executable(
      test_integration_composition_delta_admission
      tests/integration/test_composition_delta_admission.cpp)
    target_link_libraries(test_integration_composition_delta_admission PRIVATE cosmosim_all)
    target_link_options(test_integration_composition_delta_admission PRIVATE
      "LINKER:--wrap=_ZN8cosmosim4core14MemoryGovernor7reserveENS0_11MemoryClassEmSt17basic_string_viewIcSt11char_traitsIcEE")
    add_test(
      NAME integration_composition_delta_admission
      COMMAND test_integration_composition_delta_admission)
    set_tests_properties(integration_composition_delta_admission
      PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "integration;memory")
  endif()

  add_executable(
    test_integration_restart_equivalence_reference_workflow_hydro
    tests/integration/test_restart_equivalence_reference_workflow_hydro.cpp)
  target_link_libraries(test_integration_restart_equivalence_reference_workflow_hydro PRIVATE cosmosim_all)
  add_test(
    NAME integration_restart_equivalence_reference_workflow_hydro
    COMMAND test_integration_restart_equivalence_reference_workflow_hydro)
  cosmosim_mark_runtime_truth_test(
    integration_restart_equivalence_reference_workflow_hydro
    restart scheduler hydro gas workflow equivalence integration)
  endif()
  if(COSMOSIM_ENABLE_MPI)
    add_executable(
      test_integration_reference_workflow_distributed_treepm_mpi
      tests/integration/test_reference_workflow_distributed_treepm_mpi.cpp)
    target_link_libraries(test_integration_reference_workflow_distributed_treepm_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_reference_workflow_distributed_treepm_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_reference_workflow_distributed_treepm_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_mark_runtime_truth_test(
      integration_reference_workflow_distributed_treepm_mpi_two_rank
      mpi distributed treepm pm restart workflow integration)

    add_executable(
      test_integration_tree_pseudo_hierarchy_exchange_mpi
      tests/integration/test_tree_pseudo_hierarchy_exchange_mpi.cpp)
    target_link_libraries(test_integration_tree_pseudo_hierarchy_exchange_mpi PRIVATE cosmosim_parallel)
    add_test(
      NAME integration_tree_pseudo_hierarchy_exchange_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pseudo_hierarchy_exchange_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_mark_runtime_truth_test(
      integration_tree_pseudo_hierarchy_exchange_mpi_two_rank
      mpi distributed treepm hierarchy protocol guard integration)
  endif()

  if(COSMOSIM_ENABLE_MPI)
    add_executable(
      test_integration_reference_workflow_distributed_isolated_pm_mpi
      tests/integration/test_reference_workflow_distributed_isolated_pm_mpi.cpp)
    target_link_libraries(test_integration_reference_workflow_distributed_isolated_pm_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_reference_workflow_distributed_isolated_pm_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_reference_workflow_distributed_isolated_pm_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_mark_runtime_truth_test(
      integration_reference_workflow_distributed_isolated_pm_mpi_two_rank
      mpi distributed pm isolated_pm guard workflow integration)
  endif()

  if(COSMOSIM_ENABLE_MPI)
    # G2.1 distributed element-resolved diffusion (NOT RUN — USER-RESERVED).
    add_executable(
      test_integration_distributed_element_diffusion_mpi
      tests/integration/test_distributed_element_diffusion_mpi.cpp)
    target_include_directories(test_integration_distributed_element_diffusion_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_distributed_element_diffusion_mpi PRIVATE cosmosim_all)
    # D1 (EXP-S03-a): observable products are independent of the leaf-ray partition.
    add_executable(test_integration_distributed_rays_mpi tests/integration/test_distributed_rays_mpi.cpp)
    target_include_directories(test_integration_distributed_rays_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_distributed_rays_mpi PRIVATE cosmosim_all)
    foreach(chui_rays_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_distributed_rays_mpi_np${chui_rays_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_rays_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_rays_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_distributed_rays_mpi_np${chui_rays_np}
        PROPERTIES LABELS "extended_physics;mpi;distributed;integration")
    endforeach()
    add_executable(test_integration_bh_support_exchange_memory_mpi
      tests/integration/test_bh_support_exchange_memory_mpi.cpp)
    target_include_directories(test_integration_bh_support_exchange_memory_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_bh_support_exchange_memory_mpi PRIVATE cosmosim_all)
    foreach(chui_bh_exchange_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_bh_support_exchange_memory_mpi_np${chui_bh_exchange_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_bh_exchange_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_bh_support_exchange_memory_mpi> ${MPIEXEC_POSTFLAGS})
    endforeach()
    # D5 (EXP-S03-b): evolving lightcone, ranks, retry and restart.
    add_executable(test_integration_lightcone_mpi tests/integration/test_lightcone_mpi.cpp)
    target_include_directories(test_integration_lightcone_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_lightcone_mpi PRIVATE cosmosim_all)
    foreach(chui_lightcone_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_lightcone_mpi_np${chui_lightcone_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_lightcone_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_lightcone_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_lightcone_mpi_np${chui_lightcone_np}
        PROPERTIES LABELS "extended_physics;mpi;distributed;integration;restart" RUN_SERIAL TRUE TIMEOUT 1800)
    endforeach()
    # Continuation v02 (F01): distributed RT halo/reflux equivalence (NOT RUN).
    add_executable(test_integration_rt_distributed_halo_mpi tests/integration/test_rt_distributed_halo_mpi.cpp)
    target_include_directories(test_integration_rt_distributed_halo_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_rt_distributed_halo_mpi PRIVATE cosmosim_all)
    foreach(chui_rt_np IN ITEMS 2 4)
      add_test(
        NAME integration_rt_distributed_halo_mpi_np${chui_rt_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_rt_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_rt_distributed_halo_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_rt_distributed_halo_mpi_np${chui_rt_np}
        PROPERTIES LABELS "extended_physics;rt;mpi;distributed;integration")
    endforeach()
    # C14: the jet tracer dilutes on a refined run, and again with 2x2 patches
    # so that it crosses rank faces; np1 writes each reference.
    foreach(chui_jet_case IN ITEMS mixing faces)
      foreach(chui_jet_np IN ITEMS 1 2 4)
        set(chui_jet_test integration_agn_jet_${chui_jet_case}_mpi_np${chui_jet_np})
        add_test(
          NAME ${chui_jet_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_jet_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_rt_distributed_halo_mpi> agn_jet_${chui_jet_case} ${MPIEXEC_POSTFLAGS})
        set_tests_properties(${chui_jet_test}
          PROPERTIES LABELS "extended_physics;mpi;distributed;integration" TIMEOUT 600)
        if(chui_jet_np EQUAL 1)
          set_tests_properties(${chui_jet_test} PROPERTIES FIXTURES_SETUP agn_jet_${chui_jet_case}_reference)
        else()
          set_tests_properties(${chui_jet_test} PROPERTIES FIXTURES_REQUIRED agn_jet_${chui_jet_case}_reference)
        endif()
      endforeach()
    endforeach()
    # RBA-K10: a refined AGN support split between ranks; np1 writes the reference.
    foreach(chui_split_np IN ITEMS 1 2 4)
      set(chui_split_test integration_agn_split_support_mpi_np${chui_split_np})
      add_test(
        NAME ${chui_split_test}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_split_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_rt_distributed_halo_mpi> agn_split ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${chui_split_test}
        PROPERTIES LABELS "extended_physics;mpi;distributed;integration;restart" TIMEOUT 600)
      if(chui_split_np EQUAL 1)
        set_tests_properties(${chui_split_test} PROPERTIES FIXTURES_SETUP agn_split_reference)
      else()
        set_tests_properties(${chui_split_test} PROPERTIES FIXTURES_REQUIRED agn_split_reference)
      endif()
    endforeach()
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      foreach(chui_split_np IN ITEMS 1 2 4)
        set(chui_split_test integration_agn_split_command_resume_mpi_np${chui_split_np})
        add_test(NAME ${chui_split_test}
          COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_command_resume.py
            ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness>
            $<TARGET_FILE:test_integration_rt_distributed_halo_mpi> ${MPIEXEC_EXECUTABLE} ${chui_split_np}
            3 agn_split_export {root})
        set_tests_properties(${chui_split_test} PROPERTIES
          LABELS "extended_physics;mpi;distributed;integration;restart" TIMEOUT 600 SKIP_RETURN_CODE 77)
      endforeach()
    endif()
    # C5: joint ionization solve through production paths on 1, 2 and 4 ranks.
    add_executable(test_integration_rt_dense_front_mpi tests/integration/test_rt_dense_front_mpi.cpp)
    target_link_libraries(test_integration_rt_dense_front_mpi PRIVATE cosmosim_all)
    # Order C11: a black hole lighting dense gas, at the densities and light
    # speeds that used to abort (n_H in cm^-3, rt_c_fraction, interval in Myr).
    foreach(chui_front_np IN ITEMS 1 2 4)
      foreach(chui_front_case IN ITEMS "1000;1;0.1" "10000;0.1;3" "100000;0.01;30")
        list(GET chui_front_case 0 chui_front_nh)
        add_test(
          NAME integration_rt_dense_front_n${chui_front_nh}_mpi_np${chui_front_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_front_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_rt_dense_front_mpi> ${chui_front_case} ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_rt_dense_front_n${chui_front_nh}_mpi_np${chui_front_np}
          PROPERTIES LABELS "extended_physics;rt;mpi;distributed;integration;restart")
      endforeach()
    endforeach()
    add_executable(test_integration_rt_ionization_mpi tests/integration/test_rt_ionization_mpi.cpp)
    target_link_libraries(test_integration_rt_ionization_mpi PRIVATE cosmosim_all)
    foreach(chui_ion_np IN ITEMS 1 2 4)
      foreach(chui_ion_part IN ITEMS workflow front)
        add_test(
          NAME integration_rt_ionization_${chui_ion_part}_mpi_np${chui_ion_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_ion_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_rt_ionization_mpi> ${chui_ion_part} ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_rt_ionization_${chui_ion_part}_mpi_np${chui_ion_np}
          PROPERTIES LABELS "extended_physics;rt;mpi;distributed;integration;restart")
      endforeach()
    endforeach()
    # Order C12: a .param.txt run with an AGN spectrum table, on 1 and 2 ranks.
    add_executable(test_integration_rt_source_tables_run tests/integration/test_rt_source_tables_run.cpp)
    target_link_libraries(test_integration_rt_source_tables_run PRIVATE cosmosim_all)
    foreach(chui_src_np IN ITEMS 1 2)
      add_test(
        NAME integration_rt_source_tables_run_mpi_np${chui_src_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_src_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_rt_source_tables_run> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_rt_source_tables_run_mpi_np${chui_src_np}
        PROPERTIES LABELS "extended_physics;rt;rt_bh_agn;mpi;distributed;integration;restart")
    endforeach()
    # Continuation v02 (A03-05/A04-08): collective regrid transaction (NOT RUN).
    add_executable(test_integration_collective_regrid_transaction_mpi
      tests/integration/test_collective_regrid_transaction_mpi.cpp)
    target_include_directories(test_integration_collective_regrid_transaction_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_collective_regrid_transaction_mpi PRIVATE cosmosim_all)
    foreach(chui_regrid_np IN ITEMS 2 4)
      add_test(
        NAME integration_collective_regrid_transaction_mpi_np${chui_regrid_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_regrid_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_collective_regrid_transaction_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_collective_regrid_transaction_mpi_np${chui_regrid_np}
        PROPERTIES LABELS "extended_physics;mpi;distributed;amr;integration")
    endforeach()
    # Pass 20C (R20-07): magnetized v7/v26 through the production output
    # caller and set-level restart admission.
    if(COSMOSIM_ENABLE_HDF5)
      add_executable(test_integration_mhd_output_set_mpi tests/integration/test_mhd_output_set_mpi.cpp)
      target_include_directories(test_integration_mhd_output_set_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
      target_link_libraries(test_integration_mhd_output_set_mpi PRIVATE cosmosim_all)
      foreach(chui_output_np IN ITEMS 1 2 4)
        add_test(
          NAME integration_mhd_output_set_mpi_np${chui_output_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_output_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_mhd_output_set_mpi> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_mhd_output_set_mpi_np${chui_output_np}
          PROPERTIES LABELS "mhd;mpi;io;integration")
      endforeach()
    endif()
    # Pass 09 (M07-03, NOT RUN): collective single-file /MHD/FaceFlux.
    if(COSMOSIM_HDF5_PARALLEL)
      add_executable(test_integration_mhd_face_flux_collective_mpi
        tests/integration/test_mhd_face_flux_collective_mpi.cpp)
      target_include_directories(test_integration_mhd_face_flux_collective_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
      target_link_libraries(test_integration_mhd_face_flux_collective_mpi PRIVATE cosmosim_all)
      foreach(chui_face_np IN ITEMS 2 4)
        add_test(
          NAME integration_mhd_face_flux_collective_mpi_np${chui_face_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_face_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_mhd_face_flux_collective_mpi> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_mhd_face_flux_collective_mpi_np${chui_face_np}
          PROPERTIES LABELS "mhd;mpi;io;integration")
      endforeach()
    endif()
    # G2.2 octet-family co-location of migration plans (NOT RUN — USER-RESERVED).
    add_executable(test_integration_amr_family_colocation_mpi tests/integration/test_amr_family_colocation_mpi.cpp)
    target_include_directories(test_integration_amr_family_colocation_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_amr_family_colocation_mpi PRIVATE cosmosim_all)
    foreach(chui_family_np IN ITEMS 2 4)
      add_test(
        NAME integration_amr_family_colocation_mpi_np${chui_family_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_family_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_family_colocation_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_amr_family_colocation_mpi_np${chui_family_np}
        PROPERTIES SKIP_RETURN_CODE 77 LABELS "chui_part3;mpi;distributed;amr;integration")
    endforeach()
    foreach(chui_diffusion_np IN ITEMS 2 4)
      add_test(
        NAME integration_distributed_element_diffusion_mpi_np${chui_diffusion_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_diffusion_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_element_diffusion_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_distributed_element_diffusion_mpi_np${chui_diffusion_np}
        PROPERTIES SKIP_RETURN_CODE 77 LABELS "chui_part3;mpi;distributed;integration")
    endforeach()
  endif()
  # Pass 17A1: the candidate/collective regrid transaction fixture runs on one
  # rank without MPI (MpiContext world size 1), so builds without MPI still
  # execute its rollback, registry-growth and governor assertions.
  if(NOT COSMOSIM_ENABLE_MPI)
    add_executable(test_integration_collective_regrid_transaction_mpi
      tests/integration/test_collective_regrid_transaction_mpi.cpp)
    target_include_directories(test_integration_collective_regrid_transaction_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_collective_regrid_transaction_mpi PRIVATE cosmosim_all)
    add_test(NAME integration_collective_regrid_transaction_serial
             COMMAND test_integration_collective_regrid_transaction_mpi)
    set_tests_properties(integration_collective_regrid_transaction_serial
      PROPERTIES TIMEOUT 300 LABELS "extended_physics;distributed;amr;integration")
  endif()
  # Pass 20B (R20-04): distributed AMR tiling proof with elected corner owners.
  add_executable(test_integration_amr_geometry_assurance_mpi
    tests/integration/test_amr_geometry_assurance_mpi.cpp)
  target_include_directories(test_integration_amr_geometry_assurance_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_amr_geometry_assurance_mpi PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_geometry_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_amr_geometry_assurance_mpi_np${chui_geometry_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_geometry_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_geometry_assurance_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_amr_geometry_assurance_mpi_np${chui_geometry_np}
        PROPERTIES PROCESSORS ${chui_geometry_np} TIMEOUT 120
                   LABELS "mpi;distributed;amr;integration")
    endforeach()
  endif()

  # Pass 20B (R20-04/06): magnetized production migration through the
  # streaming transport (requires HDF5 like the MHD bridge and MPI).
  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_magnetized_migration_streaming_mpi
      tests/integration/test_magnetized_migration_streaming_mpi.cpp)
    target_include_directories(test_integration_magnetized_migration_streaming_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_magnetized_migration_streaming_mpi PRIVATE cosmosim_all)
    foreach(chui_magnetized_migration_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_magnetized_migration_streaming_mpi_np${chui_magnetized_migration_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_magnetized_migration_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_magnetized_migration_streaming_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_magnetized_migration_streaming_mpi_np${chui_magnetized_migration_np}
        PROPERTIES PROCESSORS ${chui_magnetized_migration_np} TIMEOUT 600
                   LABELS "mpi;distributed;migration;mhd;fault_injection;integration")
    endforeach()
  endif()

  # Pass 17A1 (M16-01/M16-05): driver-level migration failure boundaries
  # through MigrationBalanceRuntime::rebalance. Compiled in every build;
  # executed only with MPI (it needs >= 2 ranks).
  add_executable(test_integration_migration_failure_boundaries_mpi
    tests/integration/test_migration_failure_boundaries_mpi.cpp)
  target_include_directories(test_integration_migration_failure_boundaries_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_migration_failure_boundaries_mpi PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_migration_np IN ITEMS 2 4)
      add_test(
        NAME integration_migration_failure_boundaries_mpi_np${chui_migration_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_migration_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_migration_failure_boundaries_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_migration_failure_boundaries_mpi_np${chui_migration_np}
        PROPERTIES PROCESSORS ${chui_migration_np} TIMEOUT 300
                   LABELS "mpi;distributed;migration;fault_injection;integration")
    endforeach()
  endif()
  # A34: ownership must not depend on wall-clock timing.
  add_executable(test_integration_rebalance_timing_mpi tests/integration/test_rebalance_timing_mpi.cpp)
  target_link_libraries(test_integration_rebalance_timing_mpi PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_timing_np IN ITEMS 2 4)
      add_test(
        NAME integration_rebalance_timing_mpi_np${chui_timing_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_timing_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_rebalance_timing_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_rebalance_timing_mpi_np${chui_timing_np}
        PROPERTIES PROCESSORS ${chui_timing_np} TIMEOUT 300
                   LABELS "mpi;distributed;migration;integration")
    endforeach()
  endif()

  # Pass 18C2 (R18-05): helper-level exact plan/state migration proof on
  # 1/2/4 ranks (wrong owner, equal-energy flux, scheduler/sidecar tamper,
  # missing/duplicate, provider, stream fault + retry, cap refusal).
  add_executable(test_integration_migration_exact_proof_mpi
    tests/integration/test_migration_exact_proof_mpi.cpp)
  target_include_directories(test_integration_migration_exact_proof_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_migration_exact_proof_mpi PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_proof_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_migration_exact_proof_mpi_np${chui_proof_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_proof_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_migration_exact_proof_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_migration_exact_proof_mpi_np${chui_proof_np}
        PROPERTIES PROCESSORS ${chui_proof_np} TIMEOUT 300
                   LABELS "mpi;distributed;migration;mhd;fault_injection;integration")
    endforeach()
  else()
    add_test(NAME integration_migration_exact_proof_serial COMMAND test_integration_migration_exact_proof_mpi)
    set_tests_properties(integration_migration_exact_proof_serial
      PROPERTIES TIMEOUT 300 LABELS "distributed;migration;mhd;integration")
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    add_executable(
      test_integration_reference_workflow_distributed_hydro_mpi
      tests/integration/test_reference_workflow_distributed_hydro_mpi.cpp)
    target_link_libraries(test_integration_reference_workflow_distributed_hydro_mpi PRIVATE cosmosim_all)
    # Pass 05 (M05-02/M05-03, G06; NOT_RUN): real-MPI synchronized MHD level
    # stepper over the production bounded all-to-all, 1/2/4 ranks (unequal
    # ownership, zero-work rank, bounded rounds, stale epoch, one-rank fault).
    # Pass 13 (M07-06/M12-03; NOT_RUN): production streaming halo path with a
    # 64 KiB budget below one ghost slab (plane fragments decoded into the
    # import buffer, bitwise vs serial) and agreed in-collective consumer
    # failures.
    add_executable(test_integration_mhd_level_stepper_mpi
      tests/integration/test_mhd_level_stepper_mpi.cpp)
    target_link_libraries(test_integration_mhd_level_stepper_mpi PRIVATE cosmosim_workflows)
    target_include_directories(test_integration_mhd_level_stepper_mpi PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src)
    foreach(cosmosim_mhd_mpi_ranks IN ITEMS 1 2 4)
      add_test(
        NAME integration_mhd_level_stepper_mpi_${cosmosim_mhd_mpi_ranks}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${cosmosim_mhd_mpi_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_mhd_level_stepper_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_mhd_level_stepper_mpi_${cosmosim_mhd_mpi_ranks}_rank
        PROPERTIES LABELS "mhd;mpi;integration")
      # B15: the thin slabs of a 16^3 box stay within MP02 on every rank count.
      add_test(
        NAME integration_mhd_level_stepper_thin_slabs_mpi_${cosmosim_mhd_mpi_ranks}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${cosmosim_mhd_mpi_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_mhd_level_stepper_mpi> ${MPIEXEC_POSTFLAGS} thin-slabs)
      set_tests_properties(integration_mhd_level_stepper_thin_slabs_mpi_${cosmosim_mhd_mpi_ranks}_rank
        PROPERTIES LABELS "mhd;mpi;integration")
      foreach(cosmosim_mhd_dual_case IN ITEMS ideal nonideal shock)
        add_test(
          NAME integration_mhd_level_stepper_dual_${cosmosim_mhd_dual_case}_mpi_${cosmosim_mhd_mpi_ranks}_rank
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${cosmosim_mhd_mpi_ranks} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_mhd_level_stepper_mpi> ${MPIEXEC_POSTFLAGS}
                  dual-${cosmosim_mhd_dual_case})
        set_tests_properties(
          integration_mhd_level_stepper_dual_${cosmosim_mhd_dual_case}_mpi_${cosmosim_mhd_mpi_ranks}_rank
          PROPERTIES LABELS "mhd;mpi;integration")
      endforeach()
    endforeach()
    # Pass 11 (M10-01/M10-05): governed + streaming bounded all-to-all
    # (cap, asymmetric headroom, agreed consumer failure, zero-work rank).
    # Pass 13 (M12-01/M10-05/M12-03): span streaming of one shared payload,
    # growing messages at fixed capacity, asymmetric consumer staging,
    # one-rank pre/post-count seams, lease release on every exit.
    # SOURCE ONLY - NOT RUN.
    add_executable(test_integration_governed_alltoall_mpi
      tests/integration/test_governed_alltoall_mpi.cpp)
    target_link_libraries(test_integration_governed_alltoall_mpi PRIVATE cosmosim_parallel cosmosim_core)
    foreach(chui_alltoall_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_governed_alltoall_mpi_np${chui_alltoall_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_alltoall_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_governed_alltoall_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_governed_alltoall_mpi_np${chui_alltoall_np}
        PROPERTIES LABELS "mhd;mpi;integration")
    endforeach()
    # C04 MPI shadow fixture (source only): 2- and 4-rank decompositions.
    add_executable(test_integration_hydro_shadow_c04_mpi tests/integration/test_hydro_shadow_c04_mpi.cpp)
    target_link_libraries(test_integration_hydro_shadow_c04_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_hydro_shadow_c04_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_hydro_shadow_c04_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_hydro_shadow_c04_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_hydro_shadow_c04_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_reference_workflow_distributed_hydro_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_reference_workflow_distributed_hydro_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_mark_runtime_truth_test(
      integration_reference_workflow_distributed_hydro_mpi_two_rank
      mpi distributed restart hydro gas workflow conservation integration)

    # Rank-boundary ghosts for patches whose rows are not in lattice order. The
    # 1-rank run writes the reference the 2- and 4-rank runs compare against.
    add_executable(test_integration_amr_ghost_row_order_mpi
      tests/integration/test_amr_ghost_row_order_mpi.cpp)
    target_link_libraries(test_integration_amr_ghost_row_order_mpi PRIVATE cosmosim_all)
    add_executable(test_integration_gas_particle_mirror_mpi tests/integration/test_gas_particle_mirror_mpi.cpp)
    target_include_directories(test_integration_gas_particle_mirror_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_gas_particle_mirror_mpi PRIVATE cosmosim_all MPI::MPI_CXX)
    foreach(cosmosim_mirror_ranks IN ITEMS 1 2 4)
      add_test(
        NAME integration_gas_particle_mirror_mpi_np${cosmosim_mirror_ranks}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${cosmosim_mirror_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_gas_particle_mirror_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_gas_particle_mirror_mpi_np${cosmosim_mirror_ranks}
        PROPERTIES PROCESSORS ${cosmosim_mirror_ranks} TIMEOUT 300
                   LABELS "mpi;distributed;amr;hydro;integration")
    endforeach()
    foreach(cosmosim_row_order_ranks IN ITEMS 1 2 4)
      add_test(
        NAME integration_amr_ghost_row_order_mpi_np${cosmosim_row_order_ranks}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${cosmosim_row_order_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_ghost_row_order_mpi>
                ${CMAKE_CURRENT_BINARY_DIR}/amr_ghost_row_order_reference.bin ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_amr_ghost_row_order_mpi_np${cosmosim_row_order_ranks}
        PROPERTIES PROCESSORS ${cosmosim_row_order_ranks} TIMEOUT 300
                   LABELS "mpi;distributed;amr;hydro;integration")
    endforeach()
    set_tests_properties(integration_amr_ghost_row_order_mpi_np1
      PROPERTIES FIXTURES_SETUP amr_ghost_row_order_reference)
    set_tests_properties(integration_amr_ghost_row_order_mpi_np2 integration_amr_ghost_row_order_mpi_np4
      PROPERTIES FIXTURES_REQUIRED amr_ghost_row_order_reference)
    foreach(cosmosim_row_order_ranks IN ITEMS 1 2 4)
      add_test(
        NAME integration_amr_metal_diffusion_row_order_mpi_np${cosmosim_row_order_ranks}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${cosmosim_row_order_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_ghost_row_order_mpi>
                ${CMAKE_CURRENT_BINARY_DIR}/amr_metal_diffusion_row_order_reference.bin metal-diffusion
                ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_amr_metal_diffusion_row_order_mpi_np${cosmosim_row_order_ranks}
        PROPERTIES PROCESSORS ${cosmosim_row_order_ranks} TIMEOUT 300
                   LABELS "mpi;distributed;amr;hydro;integration")
    endforeach()
    set_tests_properties(integration_amr_metal_diffusion_row_order_mpi_np1
      PROPERTIES FIXTURES_SETUP amr_metal_diffusion_row_order_reference)
    set_tests_properties(
      integration_amr_metal_diffusion_row_order_mpi_np2 integration_amr_metal_diffusion_row_order_mpi_np4
      PROPERTIES FIXTURES_REQUIRED amr_metal_diffusion_row_order_reference)
  endif()

  add_executable(test_unit_simulation_state tests/unit/test_simulation_state.cpp)
  target_link_libraries(test_unit_simulation_state PRIVATE cosmosim_all)
  add_test(NAME unit_simulation_state COMMAND test_unit_simulation_state)
  cosmosim_mark_runtime_truth_test(unit_simulation_state active_views scheduler gas sidecar migration)
  add_executable(test_unit_stage6_layout_contracts tests/unit/test_stage6_layout_contracts.cpp)
  target_link_libraries(test_unit_stage6_layout_contracts PRIVATE cosmosim_core)
  add_test(NAME unit_stage6_layout_contracts COMMAND test_unit_stage6_layout_contracts)
  cosmosim_mark_runtime_truth_test(unit_stage6_layout_contracts active_views sidecar softening)
  add_executable(test_unit_gas_cell_identity_invariants tests/unit/test_gas_cell_identity_invariants.cpp)
  target_link_libraries(test_unit_gas_cell_identity_invariants PRIVATE cosmosim_core)
  add_test(NAME unit_gas_cell_identity_invariants COMMAND test_unit_gas_cell_identity_invariants)
  cosmosim_mark_runtime_truth_test(unit_gas_cell_identity_invariants gas sidecar)

  add_executable(test_unit_config_parser tests/unit/test_config_parser.cpp)
  target_link_libraries(test_unit_config_parser PRIVATE cosmosim_all)
  add_test(NAME unit_config_parser COMMAND test_unit_config_parser)
  add_executable(test_unit_output_cadence tests/unit/test_output_cadence.cpp)
  target_link_libraries(test_unit_output_cadence PRIVATE cosmosim_all)
  add_test(NAME unit_output_cadence COMMAND test_unit_output_cadence)
  add_executable(test_unit_gravity_communication_arena tests/unit/test_gravity_communication_arena.cpp)
  target_link_libraries(test_unit_gravity_communication_arena PRIVATE cosmosim_all)
  add_test(NAME unit_gravity_communication_arena COMMAND test_unit_gravity_communication_arena)
  add_executable(test_unit_units_cosmology_provenance tests/unit/test_units_cosmology_provenance.cpp)
  target_link_libraries(test_unit_units_cosmology_provenance PRIVATE cosmosim_core)
  add_test(NAME unit_units_cosmology_provenance COMMAND test_unit_units_cosmology_provenance)

  add_executable(test_unit_soa_storage tests/unit/test_soa_storage.cpp)
  target_link_libraries(test_unit_soa_storage PRIVATE cosmosim_core)
  add_test(NAME unit_soa_storage COMMAND test_unit_soa_storage)



  add_executable(test_unit_profiling tests/unit/test_profiling.cpp)
  target_link_libraries(test_unit_profiling PRIVATE cosmosim_core)
  add_test(NAME unit_profiling COMMAND test_unit_profiling)

  add_executable(test_unit_memory_accounting tests/unit/test_memory_accounting.cpp)
  target_link_libraries(test_unit_memory_accounting PRIVATE cosmosim_core)
  add_test(NAME unit_memory_accounting COMMAND test_unit_memory_accounting)

  add_executable(test_unit_process_memory tests/unit/test_process_memory.cpp)
  target_link_libraries(test_unit_process_memory PRIVATE cosmosim_core)
  add_test(NAME unit_process_memory COMMAND test_unit_process_memory)

  add_executable(test_unit_sidecar_row_lookup tests/unit/test_sidecar_row_lookup.cpp)
  target_link_libraries(test_unit_sidecar_row_lookup PRIVATE cosmosim_core)
  add_test(NAME unit_sidecar_row_lookup COMMAND test_unit_sidecar_row_lookup)

  add_executable(test_unit_particle_id_registry tests/unit/test_particle_id_registry.cpp)
  target_link_libraries(test_unit_particle_id_registry PRIVATE cosmosim_workflows)
  add_test(NAME unit_particle_id_registry COMMAND test_unit_particle_id_registry)

  add_executable(test_unit_memory_governor tests/unit/test_memory_governor.cpp)
  target_link_libraries(test_unit_memory_governor PRIVATE cosmosim_core Threads::Threads)
  add_test(NAME unit_memory_governor COMMAND test_unit_memory_governor)

  # C04-05 / M01: best-effort admission band and optional-work reclaim.
  add_executable(test_unit_memory_governor_best_effort tests/unit/test_memory_governor_best_effort.cpp)
  target_link_libraries(test_unit_memory_governor_best_effort PRIVATE cosmosim_core Threads::Threads)
  add_test(NAME unit_memory_governor_best_effort COMMAND test_unit_memory_governor_best_effort)

  # CHUI-MHD-REF-v1 / CHUI-MHD-PERF-v1 test sources (written in the source-only
  # MHD continuation campaign; not yet built or executed by the authors of the
  # change). See docs/architecture/chui_mhd_implementation_pass01_status.md.
  add_executable(test_unit_mhd_discrete_complex tests/unit/mhd/test_mhd_discrete_complex.cpp)
  target_link_libraries(test_unit_mhd_discrete_complex PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_discrete_complex COMMAND test_unit_mhd_discrete_complex)

  add_executable(test_unit_mhd_riemann_reconstruction
    tests/unit/mhd/test_mhd_riemann_reconstruction.cpp)
  target_link_libraries(test_unit_mhd_riemann_reconstruction PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_riemann_reconstruction COMMAND test_unit_mhd_riemann_reconstruction)

  # Stabilization II WP01: checked aligned-allocation arithmetic and strong
  # exception safety of MhdDoubleArray (no real enormous allocations).
  add_executable(test_unit_mhd_state_allocation tests/unit/mhd/test_mhd_state_allocation.cpp)
  target_link_libraries(test_unit_mhd_state_allocation PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_state_allocation COMMAND test_unit_mhd_state_allocation)

  # Pass 20A (R20-03): gas adapter validated before, published without failure.
  add_executable(test_unit_mhd_gas_publication tests/unit/mhd/test_mhd_gas_publication.cpp)
  target_link_libraries(test_unit_mhd_gas_publication PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_gas_publication COMMAND test_unit_mhd_gas_publication)

  add_executable(test_unit_mhd_memory_governance tests/unit/mhd/test_mhd_memory_governance.cpp)
  target_link_libraries(test_unit_mhd_memory_governance PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_memory_governance COMMAND test_unit_mhd_memory_governance)

  add_executable(test_integration_mhd_ideal_reference
    tests/integration/test_mhd_ideal_reference.cpp)
  target_link_libraries(test_integration_mhd_ideal_reference PRIVATE cosmosim_mhd)
  add_test(NAME integration_mhd_ideal_reference COMMAND test_integration_mhd_ideal_reference)
  # The convergence studies dominate unoptimized builds; separate entries keep
  # every case inside its own budget and let CTest run them concurrently.
  foreach(cosmosim_mhd_case IN ITEMS alfven oblique)
    add_test(NAME integration_mhd_ideal_reference_${cosmosim_mhd_case}
      COMMAND test_integration_mhd_ideal_reference ${cosmosim_mhd_case})
    set_tests_properties(integration_mhd_ideal_reference_${cosmosim_mhd_case} PROPERTIES
      TIMEOUT 1800 LABELS "mhd;integration")
  endforeach()

  add_executable(test_integration_mhd_nonideal_reference
    tests/integration/test_mhd_nonideal_reference.cpp)
  # cosmosim_io carries the HDF5 include/link interface for the table fixture.
  target_link_libraries(test_integration_mhd_nonideal_reference PRIVATE cosmosim_mhd cosmosim_io)
  add_test(NAME integration_mhd_nonideal_reference COMMAND test_integration_mhd_nonideal_reference)
  foreach(cosmosim_mhd_case IN ITEMS ohmic hall)
    add_test(NAME integration_mhd_nonideal_reference_${cosmosim_mhd_case}
      COMMAND test_integration_mhd_nonideal_reference ${cosmosim_mhd_case})
    set_tests_properties(integration_mhd_nonideal_reference_${cosmosim_mhd_case} PROPERTIES
      TIMEOUT 1800 LABELS "mhd;integration")
  endforeach()

  add_executable(test_unit_mhd_energy_closure tests/unit/mhd/test_mhd_energy_closure.cpp)
  target_link_libraries(test_unit_mhd_energy_closure PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_energy_closure COMMAND test_unit_mhd_energy_closure)
  set_tests_properties(unit_mhd_energy_closure PROPERTIES LABELS "mhd;unit")

  add_executable(test_unit_mhd_tiled_edge_consistency
    tests/unit/mhd/test_mhd_tiled_edge_consistency.cpp)
  target_link_libraries(test_unit_mhd_tiled_edge_consistency PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_tiled_edge_consistency COMMAND test_unit_mhd_tiled_edge_consistency)
  set_tests_properties(unit_mhd_tiled_edge_consistency PROPERTIES LABELS "mhd;unit")

  add_executable(test_unit_mhd_boundary_energy_budget
    tests/unit/mhd/test_mhd_boundary_energy_budget.cpp)
  target_link_libraries(test_unit_mhd_boundary_energy_budget PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_boundary_energy_budget COMMAND test_unit_mhd_boundary_energy_budget)
  set_tests_properties(unit_mhd_boundary_energy_budget PROPERTIES LABELS "mhd;unit")

  add_executable(test_unit_mhd_expanding_energy_budget
    tests/unit/mhd/test_mhd_expanding_energy_budget.cpp)
  target_link_libraries(test_unit_mhd_expanding_energy_budget PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_expanding_energy_budget COMMAND test_unit_mhd_expanding_energy_budget)
  set_tests_properties(unit_mhd_expanding_energy_budget PROPERTIES LABELS "mhd;unit")

  add_executable(test_integration_mhd_amr_mpi_restarts
    tests/integration/test_mhd_amr_mpi_restarts.cpp)
  target_link_libraries(test_integration_mhd_amr_mpi_restarts PRIVATE
    cosmosim_mhd cosmosim_io cosmosim_workflows)
  add_test(NAME integration_mhd_amr_mpi_restarts COMMAND test_integration_mhd_amr_mpi_restarts)

  # Pass 02 (NOT_RUN): synchronized leaf hierarchy, transactions and two-rank
  # protocol equivalence through an in-process collective transport.
  add_executable(test_integration_mhd_hierarchy_runtime
    tests/integration/test_mhd_hierarchy_runtime.cpp)
  target_link_libraries(test_integration_mhd_hierarchy_runtime PRIVATE cosmosim_mhd Threads::Threads)
  add_test(NAME integration_mhd_hierarchy_runtime COMMAND test_integration_mhd_hierarchy_runtime)
  # 65-115 s in unoptimized builds: too close to the 120 s default to tell a hang
  # from a loaded machine.
  set_tests_properties(integration_mhd_hierarchy_runtime PROPERTIES TIMEOUT 1800 LABELS "mhd;integration")
  set_tests_properties(integration_mhd_ideal_reference PROPERTIES TIMEOUT 1800)

  # Pass 19 (M07-09): composition particle closure through the level stepper.
  add_executable(test_integration_mhd_particle_closure_lane
    tests/integration/test_mhd_particle_closure_lane.cpp)
  target_link_libraries(test_integration_mhd_particle_closure_lane PRIVATE cosmosim_mhd Threads::Threads)
  add_test(NAME integration_mhd_particle_closure_lane COMMAND test_integration_mhd_particle_closure_lane)
  set_tests_properties(integration_mhd_particle_closure_lane PROPERTIES LABELS "mhd;integration")

  # Pass 06 (NOT_RUN): production magnetic lifecycle through the workflow
  # bridge (magnetized regrid G07/I08, magnetic patch migration commit,
  # certified face-flux IC import, /MHD/FaceFlux readback).
  add_executable(test_integration_mhd_production_lifecycle
    tests/integration/test_mhd_production_lifecycle.cpp)
  target_include_directories(test_integration_mhd_production_lifecycle PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_mhd_production_lifecycle PRIVATE cosmosim_all)
  add_test(NAME integration_mhd_production_lifecycle COMMAND test_integration_mhd_production_lifecycle)
  set_tests_properties(integration_mhd_production_lifecycle PROPERTIES SKIP_RETURN_CODE 77 LABELS "mhd;integration")

  # Pass 19 (M07-09/M07-10): production composition owner through the bridge
  # (table + cell-local mu lane, faults/retry, negative control, constant
  # coefficient regression, equilibrium_primordial refusal). Single rank.
  add_executable(test_integration_mhd_composition_production_path
    tests/integration/test_mhd_composition_production_path.cpp)
  target_include_directories(test_integration_mhd_composition_production_path PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_mhd_composition_production_path PRIVATE cosmosim_all)
  add_test(NAME integration_mhd_composition_production_path COMMAND test_integration_mhd_composition_production_path)
  set_tests_properties(integration_mhd_composition_production_path PROPERTIES SKIP_RETURN_CODE 77 LABELS "mhd;integration")
  # B1 (MHD-21A): 32^3 tiled execution, one case per run so each has its own budget.
  foreach(chui_b1_case IN ITEMS match-ideal match-nonideal memory-ideal memory-nonideal
      boundary-open boundary-wall multi-patch)
    string(REPLACE "-" "_" chui_b1_name ${chui_b1_case})
    add_test(NAME integration_mhd_composition_tiled_${chui_b1_name}
      COMMAND test_integration_mhd_composition_production_path ${chui_b1_case})
    set_tests_properties(integration_mhd_composition_tiled_${chui_b1_name}
      PROPERTIES SKIP_RETURN_CODE 77 LABELS "mhd;integration")
  endforeach()
  # Owner's decision: longer limits for the two 101-step cases only (measured
  # 205 s and 775 s in a debug build on 4 CPUs).
  set_tests_properties(integration_mhd_composition_tiled_memory_ideal PROPERTIES TIMEOUT 600)
  set_tests_properties(integration_mhd_composition_tiled_memory_nonideal PROPERTIES TIMEOUT 1800)
  # Owner's decision, 30 December 2026: the two-leaf case (measured 183 s and 192 s
  # without a limit in a debug build on 4 CPUs).
  set_tests_properties(integration_mhd_composition_tiled_multi_patch PROPERTIES TIMEOUT 600)
  # Owner's decision, 30 December 2026: the wall-boundary case passes in 97 s of
  # the 120 s default in a debug build on 4 CPUs, so a loaded machine can time out.
  set_tests_properties(integration_mhd_composition_tiled_boundary_wall PROPERTIES TIMEOUT 600)

  # Pass 20A (R20-01/02/03): agreed composition mode before the first forecast
  # (bridge and production HydroAmrRuntime, fresh and restarted), one-rank
  # failures in every attempt/publication phase, terminal-fault typing, attempt
  # leases and sparse growth. Mostly an ungoverned bridge: transaction evidence,
  # not MP02 admission. The four-rank run has one rank without gas.
  add_executable(test_integration_mhd_composition_transaction_mpi
    tests/integration/test_mhd_composition_transaction_mpi.cpp)
  target_include_directories(test_integration_mhd_composition_transaction_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_mhd_composition_transaction_mpi PRIVATE cosmosim_all)
  add_test(NAME integration_mhd_composition_transaction
    COMMAND test_integration_mhd_composition_transaction_mpi)
  # Governed ideal MHD + composition on 48^3 and 56^3 leaves (admitted by MP02).
  add_test(NAME integration_mhd_composition_transaction_governed
    COMMAND test_integration_mhd_composition_transaction_mpi governed)
  set_tests_properties(integration_mhd_composition_transaction integration_mhd_composition_transaction_governed
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "mhd;fault_injection;integration")
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_composition_np IN ITEMS 2 4)
      add_test(
        NAME integration_mhd_composition_transaction_mpi_np${chui_composition_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_composition_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_mhd_composition_transaction_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_mhd_composition_transaction_mpi_np${chui_composition_np}
        PROPERTIES PROCESSORS ${chui_composition_np} SKIP_RETURN_CODE 77 TIMEOUT 300
                   LABELS "mpi;distributed;mhd;fault_injection;integration")
    endforeach()
  endif()

  # B2 (MHD-C20-04): snapshot readback of the magnetic output.
  add_executable(test_integration_mhd_snapshot_readback_mpi
    tests/integration/test_mhd_snapshot_readback_mpi.cpp)
  target_include_directories(test_integration_mhd_snapshot_readback_mpi PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(test_integration_mhd_snapshot_readback_mpi PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_readback_np IN ITEMS 1 2 4)
      add_test(
        NAME integration_mhd_snapshot_readback_mpi_np${chui_readback_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_readback_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_mhd_snapshot_readback_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_mhd_snapshot_readback_mpi_np${chui_readback_np}
        PROPERTIES PROCESSORS ${chui_readback_np} SKIP_RETURN_CODE 77 TIMEOUT 300
                   LABELS "mpi;distributed;mhd;snapshot;integration")
    endforeach()
  endif()

  # Pass 20B (R20-06): the bounded donor phase of a magnetized composition
  # attempt against an allgather oracle, with faults and corrupted payloads.
  add_executable(test_integration_mhd_composition_donor_stream_mpi
    tests/integration/test_mhd_composition_donor_stream_mpi.cpp)
  target_include_directories(test_integration_mhd_composition_donor_stream_mpi PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests)
  target_link_libraries(test_integration_mhd_composition_donor_stream_mpi PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_donor_np IN ITEMS 2 4)
      add_test(
        NAME integration_mhd_composition_donor_stream_mpi_np${chui_donor_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_donor_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_mhd_composition_donor_stream_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_mhd_composition_donor_stream_mpi_np${chui_donor_np}
        PROPERTIES PROCESSORS ${chui_donor_np} SKIP_RETURN_CODE 77 TIMEOUT 300
                   LABELS "mpi;distributed;mhd;fault_injection;integration")
    endforeach()
  endif()

  # Pass 04 (NOT_RUN): R-UCT face-consistent edge EMF (M03-08).
  add_executable(test_unit_mhd_dual_energy tests/unit/mhd/test_mhd_dual_energy.cpp)
  target_link_libraries(test_unit_mhd_dual_energy PRIVATE cosmosim_mhd cosmosim_hydro)
  add_test(NAME unit_mhd_dual_energy COMMAND test_unit_mhd_dual_energy)
  set_tests_properties(unit_mhd_dual_energy PROPERTIES LABELS "mhd;unit")
  add_test(NAME unit_mhd_dual_energy_shock COMMAND test_unit_mhd_dual_energy shock)
  set_tests_properties(unit_mhd_dual_energy_shock PROPERTIES LABELS "mhd;unit")
  add_test(NAME unit_mhd_dual_energy_shock_heat COMMAND test_unit_mhd_dual_energy shock-heat)
  add_test(NAME unit_mhd_dual_energy_shock_loss COMMAND test_unit_mhd_dual_energy shock-heat-off)
  # Each runs for over 120 s on a slow 4-CPU machine, so they take the long limit (owner, 2 January 2027).
  set_tests_properties(unit_mhd_dual_energy_shock_heat unit_mhd_dual_energy_shock_loss
    PROPERTIES LABELS "mhd;unit" TIMEOUT 300)

  add_executable(test_unit_mhd_uct_face_consistency tests/unit/mhd/test_mhd_uct_face_consistency.cpp)
  target_link_libraries(test_unit_mhd_uct_face_consistency PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_uct_face_consistency COMMAND test_unit_mhd_uct_face_consistency)

  # Pass 09 (NOT_RUN): composite constrained prolongation + normative divergence.
  add_executable(test_unit_mhd_composite_prolongation
    tests/unit/mhd/test_mhd_composite_prolongation.cpp)
  target_link_libraries(test_unit_mhd_composite_prolongation PRIVATE cosmosim_mhd)
  add_test(NAME unit_mhd_composite_prolongation COMMAND test_unit_mhd_composite_prolongation)

  # Pass 04 (M03-15): every MHD-specific test carries the `mhd` label so that
  # `ctest -L mhd` selects the complete MHD suite (plus unit/integration).
  foreach(cosmosim_mhd_test IN ITEMS
      unit_mhd_discrete_complex unit_mhd_riemann_reconstruction unit_mhd_memory_governance unit_mhd_state_allocation
      unit_mhd_uct_face_consistency unit_mhd_composite_prolongation integration_mhd_ideal_reference
      integration_mhd_nonideal_reference integration_mhd_amr_mpi_restarts)
    cosmosim_append_test_labels(${cosmosim_mhd_test} mhd)
  endforeach()
  add_executable(test_unit_retained_capacity_transaction tests/unit/test_retained_capacity_transaction.cpp)
  target_link_libraries(test_unit_retained_capacity_transaction PRIVATE cosmosim_core)
  add_test(NAME unit_retained_capacity_transaction COMMAND test_unit_retained_capacity_transaction)

  add_executable(test_unit_gravity_force_endpoint tests/unit/test_gravity_force_endpoint.cpp)
  target_include_directories(test_unit_gravity_force_endpoint PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_gravity_force_endpoint PRIVATE cosmosim_all)
  add_test(NAME unit_gravity_force_endpoint COMMAND test_unit_gravity_force_endpoint)
  cosmosim_mark_runtime_truth_test(unit_gravity_force_endpoint restart equivalence)

  add_executable(test_unit_particle_mass_generation tests/unit/test_particle_mass_generation.cpp)
  target_link_libraries(test_unit_particle_mass_generation PRIVATE cosmosim_core)
  add_test(NAME unit_particle_mass_generation COMMAND test_unit_particle_mass_generation)
  cosmosim_mark_runtime_truth_test(unit_particle_mass_generation scheduler)

  add_executable(test_unit_scratch_memory_governor tests/unit/test_scratch_memory_governor.cpp)
  target_link_libraries(test_unit_scratch_memory_governor PRIVATE cosmosim_core)
  add_test(NAME unit_scratch_memory_governor COMMAND test_unit_scratch_memory_governor)

  add_executable(test_unit_stage6_source_diagnostics_views tests/unit/test_stage6_source_diagnostics_views.cpp)
  target_link_libraries(test_unit_stage6_source_diagnostics_views PRIVATE cosmosim_all)
  target_compile_definitions(test_unit_stage6_source_diagnostics_views PRIVATE COSMOSIM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME unit_stage6_source_diagnostics_views COMMAND test_unit_stage6_source_diagnostics_views)
  cosmosim_mark_runtime_truth_test(unit_stage6_source_diagnostics_views active_views sidecar)

  add_executable(test_unit_stage6_final_acceptance tests/unit/test_stage6_final_acceptance.cpp)
  target_link_libraries(test_unit_stage6_final_acceptance PRIVATE cosmosim_all)
  add_test(NAME unit_stage6_final_acceptance COMMAND test_unit_stage6_final_acceptance)
  cosmosim_mark_runtime_truth_test(unit_stage6_final_acceptance active_views sidecar restart memory diagnostics)

  add_executable(test_unit_time_integration tests/unit/test_time_integration.cpp)
  target_link_libraries(test_unit_time_integration PRIVATE cosmosim_core)
  add_test(NAME unit_time_integration COMMAND test_unit_time_integration)
  cosmosim_mark_runtime_truth_test(unit_time_integration scheduler restart treepm)
  # Compatibility shim for established build invocations.
  add_custom_target(test_time_integration DEPENDS test_unit_time_integration)

  add_executable(test_unit_runtime_capabilities tests/unit/test_runtime_capabilities.cpp)
  target_link_libraries(test_unit_runtime_capabilities PRIVATE cosmosim_workflows)
  add_test(NAME unit_runtime_capabilities COMMAND test_unit_runtime_capabilities)

  add_executable(test_unit_runtime_services tests/unit/test_runtime_services.cpp)
  target_link_libraries(test_unit_runtime_services PRIVATE cosmosim_workflows)
  add_test(NAME unit_runtime_services COMMAND test_unit_runtime_services)

  add_executable(test_unit_runtime_console_reporter tests/unit/test_runtime_console_reporter.cpp)
  target_link_libraries(test_unit_runtime_console_reporter PRIVATE cosmosim_workflows)
  add_test(NAME unit_runtime_console_reporter COMMAND test_unit_runtime_console_reporter)

  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME integration_chui_launcher
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_chui_launcher.py ${PROJECT_SOURCE_DIR}/chui)
    if(COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW)
      add_test(
        NAME integration_harness_resume
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_harness_resume.py
          $<TARGET_FILE:cosmosim_harness>)
      set_tests_properties(integration_harness_resume PROPERTIES LABELS "integration;restart")
    endif()
  endif()

  if(Python3_Interpreter_FOUND AND Python3_VERSION VERSION_GREATER_EQUAL "3.8")
    add_test(NAME python_treepm_snapshot_tools
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/python/test_treepm_snapshot_tools.py)
    # Offline h5py tooling: it needs neither the C++ HDF5 nor the Python-binding
    # backend, so it must not carry those backend labels (label audit).
    set_tests_properties(python_treepm_snapshot_tools PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "offline_tools;h5py;treepm;snapshot;integrity;qualification")
    # AREPO comparison identity translation (2026-10-26; authored, not run).
    add_test(NAME python_compare_dmo_arepo_identity
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/python/test_compare_dmo_arepo.py)
    set_tests_properties(python_compare_dmo_arepo_identity PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "offline_tools;h5py;validation;identity")
    add_test(NAME python_monofonic_ics
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/python/test_monofonic_ics.py)
    set_tests_properties(python_monofonic_ics PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "offline_tools;h5py;initial_conditions")
    # Agent code-navigation index (tools/ctx): scanner, CMake test-registry
    # parsing, fault-log packs, and doc_routes.json pointing at real docs.
    add_test(NAME python_tools_ctx
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/ctx/test_ctx.py)
    set_tests_properties(python_tools_ctx PROPERTIES LABELS "offline_tools;agent_tooling")
  else()
    message(STATUS "Offline TreePM snapshot tests unavailable: Python >=3.8 interpreter required")
  endif()

  add_executable(test_unit_runtime_resources tests/unit/test_runtime_resources.cpp)
  target_link_libraries(test_unit_runtime_resources PRIVATE cosmosim_workflows)
  add_test(NAME unit_runtime_resources COMMAND test_unit_runtime_resources)

  add_executable(test_unit_runtime_module_registry tests/unit/test_runtime_module_registry.cpp)
  target_link_libraries(test_unit_runtime_module_registry PRIVATE cosmosim_workflows)
  add_test(NAME unit_runtime_module_registry COMMAND test_unit_runtime_module_registry)
  configure_file(tests/integration/test_treepm_experiment_configs.cmake.in
    "${CMAKE_BINARY_DIR}/test_treepm_experiment_configs.cmake" @ONLY)
  add_test(NAME integration_treepm_experiment_configs
    COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_treepm_experiment_configs.cmake")

  add_executable(test_unit_module_registry tests/unit/test_module_registry.cpp)
  target_link_libraries(test_unit_module_registry PRIVATE cosmosim_core)
  add_test(NAME unit_module_registry COMMAND test_unit_module_registry)

  add_executable(test_unit_simulation_mode tests/unit/test_simulation_mode.cpp)
  target_link_libraries(test_unit_simulation_mode PRIVATE cosmosim_core)
  add_test(NAME unit_simulation_mode COMMAND test_unit_simulation_mode)
  add_executable(test_unit_species_state_organization tests/unit/test_species_state_organization.cpp)
  target_link_libraries(test_unit_species_state_organization PRIVATE cosmosim_core)
  add_test(NAME unit_species_state_organization COMMAND test_unit_species_state_organization)

  add_executable(test_unit_hot_cold_sidecar_layout tests/unit/test_hot_cold_sidecar_layout.cpp)
  target_link_libraries(test_unit_hot_cold_sidecar_layout PRIVATE cosmosim_core)
  add_test(NAME unit_hot_cold_sidecar_layout COMMAND test_unit_hot_cold_sidecar_layout)
  cosmosim_mark_runtime_truth_test(unit_hot_cold_sidecar_layout sidecar)


  add_executable(test_unit_parallel_distributed_memory tests/unit/test_parallel_distributed_memory.cpp)
  target_link_libraries(test_unit_parallel_distributed_memory PRIVATE cosmosim_parallel)
  add_test(NAME unit_parallel_distributed_memory COMMAND test_unit_parallel_distributed_memory)

  add_executable(test_unit_hydro_reconstruction tests/unit/test_hydro_reconstruction.cpp)
  target_link_libraries(test_unit_hydro_reconstruction PRIVATE cosmosim_all)
  add_test(NAME unit_hydro_reconstruction COMMAND test_unit_hydro_reconstruction)

  add_executable(test_unit_cartesian_gas_cell_layout_spec tests/unit/test_cartesian_gas_cell_layout_spec.cpp)
  target_link_libraries(test_unit_cartesian_gas_cell_layout_spec PRIVATE cosmosim_all)
  target_include_directories(test_unit_cartesian_gas_cell_layout_spec PRIVATE ${PROJECT_SOURCE_DIR}/src)
  add_test(NAME unit_cartesian_gas_cell_layout_spec COMMAND test_unit_cartesian_gas_cell_layout_spec)

  add_executable(test_unit_hydro_boundary_conditions tests/unit/test_hydro_boundary_conditions.cpp)
  target_link_libraries(test_unit_hydro_boundary_conditions PRIVATE cosmosim_hydro)
  add_test(NAME unit_hydro_boundary_conditions COMMAND test_unit_hydro_boundary_conditions)

  add_executable(test_unit_hydro_riemann tests/unit/test_hydro_riemann.cpp)
  target_link_libraries(test_unit_hydro_riemann PRIVATE cosmosim_all)
  add_test(NAME unit_hydro_riemann COMMAND test_unit_hydro_riemann)

  # Order A31: the seeding search tree.
  add_executable(test_unit_fof_kd_tree tests/unit/test_fof_kd_tree.cpp)
  target_include_directories(test_unit_fof_kd_tree PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_fof_kd_tree PRIVATE cosmosim_all)
  add_test(NAME unit_fof_kd_tree COMMAND test_unit_fof_kd_tree)

  # CHUI Part 1 (hydro numerics, F1/F3/F4/F7, memory, transactions).
  # Authored without execution; first human run pending.
  foreach(chui_part1_test
      hydro_muscl_hancock_predictor
      hydro_riemann_passive_scalars
      hydro_ppm
      hydro_ctu
      hydro_dual_energy
      gas_thermodynamic_refresh
      effective_ism_energy_ledger
      node_memory_admission
      stage_transaction
      config_hydro_numerics
      amr_periodic_boundary
      hydro_cfl_stability_rule
      amr_reflux_thermodynamics)
    add_executable(test_unit_${chui_part1_test} tests/unit/test_${chui_part1_test}.cpp)
    target_link_libraries(test_unit_${chui_part1_test} PRIVATE cosmosim_all)
    add_test(NAME unit_${chui_part1_test} COMMAND test_unit_${chui_part1_test})
  endforeach()

  # CHUI Part 3 (periodic/distributed AMR, regrid, remote sources, multirate,
  # gravity/zoom, adaptive research, science output, four-mode sources).
  # Authored without execution: NOT RUN — USER-RESERVED.
  set(CHUI_PART3_UNIT_TESTS
      amr_periodic_cross_patch
      amr_production_regrid
      chui_part3_remote_sources
      config_chui_part3
      treepm_amr_force_resolution
      zoom_contamination
      chui_part3_adaptive_and_decks
      amr_recursive_subcycling
      amr_history_atomicity
      amr_geometry_coverage
      ssp_wind_data_contracts)
  foreach(chui_part3_test IN LISTS CHUI_PART3_UNIT_TESTS)
    add_executable(test_unit_${chui_part3_test} tests/unit/test_${chui_part3_test}.cpp)
    target_include_directories(test_unit_${chui_part3_test} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(test_unit_${chui_part3_test} PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    target_link_libraries(test_unit_${chui_part3_test} PRIVATE cosmosim_all)
    add_test(NAME unit_${chui_part3_test} COMMAND test_unit_${chui_part3_test})
    set_tests_properties(unit_${chui_part3_test} PROPERTIES SKIP_RETURN_CODE 77 LABELS "chui_part3;unit")
  endforeach()


  add_executable(test_unit_cooling_heating tests/unit/test_cooling_heating.cpp)
  target_link_libraries(test_unit_cooling_heating PRIVATE cosmosim_all)
  add_test(NAME unit_cooling_heating COMMAND test_unit_cooling_heating)


  add_executable(test_unit_star_formation tests/unit/test_star_formation.cpp)
  target_link_libraries(test_unit_star_formation PRIVATE cosmosim_all)
  add_test(NAME unit_star_formation COMMAND test_unit_star_formation)
  add_executable(test_unit_effective_multiphase_ism tests/unit/test_effective_multiphase_ism.cpp)
  target_link_libraries(test_unit_effective_multiphase_ism PRIVATE cosmosim_all)
  add_test(NAME unit_effective_multiphase_ism COMMAND test_unit_effective_multiphase_ism)
  add_executable(test_unit_mhd_effective_eos tests/unit/mhd/test_mhd_effective_eos.cpp)
  target_link_libraries(test_unit_mhd_effective_eos PRIVATE cosmosim_all)
  add_test(NAME unit_mhd_effective_eos COMMAND test_unit_mhd_effective_eos)
  set_tests_properties(unit_mhd_effective_eos PROPERTIES LABELS "mhd;unit")
  add_executable(test_unit_black_hole_agn tests/unit/test_black_hole_agn.cpp)
  target_link_libraries(test_unit_black_hole_agn PRIVATE cosmosim_all)
  add_test(NAME unit_black_hole_agn COMMAND test_unit_black_hole_agn)

  # CHUI-RT-BH-AGN-REF-v1 pass-01 verification sources (written, NOT RUN).
  # CHUI-EXT-PHYS-REF-v1 unit/reference test sources (NOT RUN in source-only pass 01).
  foreach(cosmosim_ext_phys_unit IN ITEMS cosmological_background spectral_data neutrino_methods lightcone_geometry rhd_reference_backends cosmic_ray_transport observables_kernels instrument_rime extended_physics_config radiation_regrid_remap radiation_remainder)
    add_executable(test_unit_${cosmosim_ext_phys_unit} tests/unit/test_${cosmosim_ext_phys_unit}.cpp)
    target_link_libraries(test_unit_${cosmosim_ext_phys_unit} PRIVATE cosmosim_all)
    target_compile_definitions(test_unit_${cosmosim_ext_phys_unit} PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    add_test(NAME unit_${cosmosim_ext_phys_unit} COMMAND test_unit_${cosmosim_ext_phys_unit})
    cosmosim_append_test_labels(unit_${cosmosim_ext_phys_unit} ext_phys unit)
  endforeach()
  # A17: linear-response MHD on a refined grid. Several minutes in a debug build.
  add_test(NAME unit_neutrino_methods_mhd_amr COMMAND test_unit_neutrino_methods mhd_amr)
  set_tests_properties(unit_neutrino_methods_mhd_amr PROPERTIES TIMEOUT 1800)
  cosmosim_append_test_labels(unit_neutrino_methods_mhd_amr ext_phys mhd integration)

  foreach(cosmosim_rt_bh_agn_unit IN ITEMS rt_bh_agn_config source_transaction bh_agn_numerics radiation_core
                                       rt_photochemistry_runtime rt_bh_agn_pass02 rt_bh_agn_pass03
                                       rt_source_tables)
    add_executable(test_unit_${cosmosim_rt_bh_agn_unit} tests/unit/test_${cosmosim_rt_bh_agn_unit}.cpp)
    target_link_libraries(test_unit_${cosmosim_rt_bh_agn_unit} PRIVATE cosmosim_all)
    add_test(NAME unit_${cosmosim_rt_bh_agn_unit} COMMAND test_unit_${cosmosim_rt_bh_agn_unit})
    cosmosim_append_test_labels(unit_${cosmosim_rt_bh_agn_unit} rt_bh_agn unit)
  endforeach()
  # Corrective pass 02 (R10): combined radiation-MHD sources (NOT_RUN).
  add_executable(test_unit_rmhd_integration tests/unit/test_rmhd_integration.cpp)
  target_link_libraries(test_unit_rmhd_integration PRIVATE cosmosim_all)
  target_compile_definitions(test_unit_rmhd_integration PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME unit_rmhd_integration COMMAND test_unit_rmhd_integration)
  cosmosim_append_test_labels(unit_rmhd_integration rmhd rt_bh_agn unit)

  add_executable(test_unit_stellar_evolution tests/unit/test_stellar_evolution.cpp)
  target_link_libraries(test_unit_stellar_evolution PRIVATE cosmosim_all)
  target_compile_definitions(test_unit_stellar_evolution PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME unit_stellar_evolution COMMAND test_unit_stellar_evolution)
  add_executable(test_unit_metal_diffusion tests/unit/test_metal_diffusion.cpp)
  target_link_libraries(test_unit_metal_diffusion PRIVATE cosmosim_all)
  add_test(NAME unit_metal_diffusion COMMAND test_unit_metal_diffusion)
  add_executable(test_unit_workflow_metal_diffusion_topology
    tests/unit/test_workflow_metal_diffusion_topology.cpp)
  target_include_directories(test_unit_workflow_metal_diffusion_topology PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_workflow_metal_diffusion_topology PRIVATE cosmosim_all)
  add_test(NAME unit_workflow_metal_diffusion_topology COMMAND test_unit_workflow_metal_diffusion_topology)
  add_executable(test_unit_stellar_feedback tests/unit/test_stellar_feedback.cpp)
  target_link_libraries(test_unit_stellar_feedback PRIVATE cosmosim_all)
  add_test(NAME unit_stellar_feedback COMMAND test_unit_stellar_feedback)
  add_executable(test_unit_tracer_support tests/unit/test_tracer_support.cpp)
  target_link_libraries(test_unit_tracer_support PRIVATE cosmosim_all)
  add_test(NAME unit_tracer_support COMMAND test_unit_tracer_support)

  add_executable(test_integration_cooling_relaxation tests/integration/test_cooling_relaxation.cpp)
  target_link_libraries(test_integration_cooling_relaxation PRIVATE cosmosim_all)
  add_test(NAME integration_cooling_relaxation COMMAND test_integration_cooling_relaxation)

  add_executable(test_integration_stellar_evolution_ssp tests/integration/test_stellar_evolution_ssp.cpp)
  target_link_libraries(test_integration_stellar_evolution_ssp PRIVATE cosmosim_all)
  target_compile_definitions(test_integration_stellar_evolution_ssp PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME integration_stellar_evolution_ssp COMMAND test_integration_stellar_evolution_ssp)

  add_executable(test_integration_star_formation_box tests/integration/test_star_formation_box.cpp)
  target_link_libraries(test_integration_star_formation_box PRIVATE cosmosim_all)
  add_test(NAME integration_star_formation_box COMMAND test_integration_star_formation_box)

  # C04-02: real T01 Strang workflow with the hydro shadow chronology observer.
  add_executable(test_integration_hydro_shadow_c04_workflow_strang tests/integration/test_hydro_shadow_c04_workflow_strang.cpp)
  target_link_libraries(test_integration_hydro_shadow_c04_workflow_strang PRIVATE cosmosim_all)
  add_test(NAME integration_hydro_shadow_c04_workflow_strang COMMAND test_integration_hydro_shadow_c04_workflow_strang)
  set_tests_properties(integration_hydro_shadow_c04_workflow_strang PROPERTIES RUN_SERIAL TRUE)

  add_executable(test_integration_star_formation_source_runtime tests/integration/test_star_formation_source_runtime.cpp)
  target_link_libraries(test_integration_star_formation_source_runtime PRIVATE cosmosim_all)
  add_test(NAME integration_star_formation_source_runtime COMMAND test_integration_star_formation_source_runtime)
  set_tests_properties(integration_star_formation_source_runtime PROPERTIES LABELS "integration;runtime_truth;star_formation;p0" RUN_SERIAL TRUE)
  foreach(star_formation_amr_test_name IN ITEMS
      integration_star_formation_amr_covered_coarse
      integration_star_formation_amr_refine_derefine
      integration_star_formation_amr_level_equivalence
      integration_star_formation_amr_reflux_ordering
      integration_star_formation_amr_patch_reorder
      integration_effective_ism_amr_threshold_invariance
      integration_effective_ism_amr_eos_restriction)
    add_test(NAME ${star_formation_amr_test_name} COMMAND test_integration_star_formation_source_runtime)
    set_tests_properties(${star_formation_amr_test_name} PROPERTIES LABELS "integration;runtime_truth;star_formation;amr" RUN_SERIAL TRUE)
  endforeach()

  if(COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_amr_regrid_sidecar_hosts tests/integration/test_amr_regrid_sidecar_hosts.cpp)
    target_link_libraries(test_integration_amr_regrid_sidecar_hosts PRIVATE cosmosim_all)
    add_test(NAME integration_amr_regrid_sidecar_hosts COMMAND test_integration_amr_regrid_sidecar_hosts)
    set_tests_properties(integration_amr_regrid_sidecar_hosts PROPERTIES LABELS "integration;runtime_truth;amr;restart" RUN_SERIAL TRUE)
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    # A1: per-cell gravity kick across automatic regrid, restart and rank count.
    add_executable(test_integration_amr_regrid_kick_mpi tests/integration/test_amr_regrid_kick_mpi.cpp)
    target_link_libraries(test_integration_amr_regrid_kick_mpi PRIVATE cosmosim_all)
    foreach(chui_kick_case IN ITEMS gas mhd)
      foreach(chui_kick_np IN ITEMS 1 2 4)
        set(chui_kick_test integration_amr_regrid_kick_${chui_kick_case}_mpi_np${chui_kick_np})
        add_test(
          NAME ${chui_kick_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_kick_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_amr_regrid_kick_mpi> ${MPIEXEC_POSTFLAGS} ${chui_kick_case})
        set_tests_properties(${chui_kick_test} PROPERTIES
          LABELS "integration;runtime_truth;amr;restart;mpi" RUN_SERIAL TRUE TIMEOUT 3600)
        # The one-rank run writes the reference that 2 and 4 ranks compare against.
        if(chui_kick_np EQUAL 1)
          set_tests_properties(${chui_kick_test} PROPERTIES FIXTURES_SETUP amr_kick_${chui_kick_case})
        else()
          set_tests_properties(${chui_kick_test} PROPERTIES FIXTURES_REQUIRED amr_kick_${chui_kick_case})
        endif()
      endforeach()
    endforeach()
    # B18: a rank that resumes with only dark matter can still receive gas.
    add_executable(test_integration_restart_gasfree_rank_mpi tests/integration/test_restart_gasfree_rank_mpi.cpp)
    target_link_libraries(test_integration_restart_gasfree_rank_mpi PRIVATE cosmosim_all)
    add_test(NAME integration_restart_gasfree_rank_mpi_np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_restart_gasfree_rank_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(integration_restart_gasfree_rank_mpi_np2 PROPERTIES
      LABELS "integration;restart;mpi" RUN_SERIAL TRUE TIMEOUT 600)
    # B19: a dark-matter-only run keeps its long-range field across a migration.
    add_executable(test_integration_dmo_migration_pm_reuse_mpi tests/integration/test_dmo_migration_pm_reuse_mpi.cpp)
    target_link_libraries(test_integration_dmo_migration_pm_reuse_mpi PRIVATE cosmosim_all)
    add_test(NAME integration_dmo_migration_pm_reuse_mpi_np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_dmo_migration_pm_reuse_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(integration_dmo_migration_pm_reuse_mpi_np2 PROPERTIES
      LABELS "integration;gravity;mpi" RUN_SERIAL TRUE TIMEOUT 600)
    # B17: a run resumed from a checkpoint written after a migration is bit exact.
    add_executable(test_integration_restart_after_migration_mpi tests/integration/test_restart_after_migration_mpi.cpp)
    target_link_libraries(test_integration_restart_after_migration_mpi PRIVATE cosmosim_all)
    add_test(NAME integration_restart_after_migration_mpi_np2
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_restart_after_migration_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(integration_restart_after_migration_mpi_np2 PROPERTIES
      LABELS "integration;restart;mpi" RUN_SERIAL TRUE TIMEOUT 600)
    # A2: a rejected global step with gas is rolled back and retried.
    add_executable(test_integration_global_step_gas_retry_mpi tests/integration/test_global_step_gas_retry.cpp)
    target_link_libraries(test_integration_global_step_gas_retry_mpi PRIVATE cosmosim_all)
    foreach(chui_retry_case IN ITEMS sources hydro regrid mhd gravity)
      foreach(chui_retry_np IN ITEMS 1 2 4)
        set(chui_retry_test integration_global_step_gas_retry_${chui_retry_case}_mpi_np${chui_retry_np})
        add_test(
          NAME ${chui_retry_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_retry_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_global_step_gas_retry_mpi> ${MPIEXEC_POSTFLAGS} ${chui_retry_case})
        set_tests_properties(${chui_retry_test} PROPERTIES
          LABELS "integration;runtime_truth;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800)
      endforeach()
    endforeach()
    # A6: interval chemistry evidence (chosen cells, bias, retry, restart, cap).
    add_executable(test_integration_chemistry_evidence_interval_mpi
      tests/integration/test_chemistry_evidence_interval_mpi.cpp)
    target_link_libraries(test_integration_chemistry_evidence_interval_mpi PRIVATE cosmosim_all)
    foreach(chui_evidence_case IN ITEMS learn ranks cap budget)
      foreach(chui_evidence_np IN ITEMS 1 2 4)
        set(chui_evidence_test integration_chemistry_evidence_${chui_evidence_case}_mpi_np${chui_evidence_np})
        add_test(
          NAME ${chui_evidence_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_evidence_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_chemistry_evidence_interval_mpi> ${MPIEXEC_POSTFLAGS}
                  ${chui_evidence_case})
        set_tests_properties(${chui_evidence_test} PROPERTIES
          LABELS "integration;runtime_truth;restart;mpi" RUN_SERIAL TRUE TIMEOUT 600)
      endforeach()
    endforeach()

    # Reusable lifecycle test (docs/lifecycle_test.md).
    if(COSMOSIM_ENABLE_HDF5)
      include(tests/support/lifecycle_test.cmake)
      chui_add_lifecycle_test(lifecycle_amr_gas tests/integration/test_lifecycle_amr_gas.cpp)
      chui_add_lifecycle_test(lifecycle_amr_gas_blocks tests/integration/test_lifecycle_amr_gas.cpp)
      target_compile_definitions(test_integration_lifecycle_amr_gas_blocks PRIVATE CHUI_LIFECYCLE_BLOCKS)
      chui_add_lifecycle_test(lifecycle_amr_gas_blocks_derefined tests/integration/test_lifecycle_amr_gas.cpp)
      target_compile_definitions(test_integration_lifecycle_amr_gas_blocks_derefined
        PRIVATE CHUI_LIFECYCLE_BLOCKS CHUI_LIFECYCLE_BLOCKS_LATE)
      chui_add_lifecycle_test(lifecycle_observables tests/integration/test_lifecycle_observables.cpp)
      chui_add_lifecycle_test(lifecycle_agn tests/integration/test_lifecycle_agn.cpp)
      chui_add_lifecycle_test(lifecycle_bh_torque tests/integration/test_lifecycle_agn.cpp)
      target_compile_definitions(test_integration_lifecycle_bh_torque PRIVATE CHUI_LIFECYCLE_TORQUE)
      chui_add_lifecycle_test(lifecycle_bh_suppressed tests/integration/test_lifecycle_agn.cpp)
      target_compile_definitions(test_integration_lifecycle_bh_suppressed PRIVATE CHUI_LIFECYCLE_SUPPRESSED)
      chui_add_lifecycle_test(lifecycle_bh_seeding tests/integration/test_lifecycle_agn.cpp)
      target_compile_definitions(test_integration_lifecycle_bh_seeding PRIVATE CHUI_LIFECYCLE_SEEDING)
      add_test(NAME integration_lifecycle_observables_maps_ranks
        COMMAND $<TARGET_FILE:test_integration_lifecycle_observables>
                ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_observables maps)
      set_tests_properties(integration_lifecycle_observables_maps_ranks PROPERTIES
        LABELS "integration;mpi" TIMEOUT 600 FIXTURES_REQUIRED lifecycle_observables_runs)
      # EXP-S03-a: the maps of an AMR run after `chui run --resume`.
      find_package(Python3 QUIET COMPONENTS Interpreter)
      if(Python3_Interpreter_FOUND)
        foreach(chui_obs_np IN ITEMS 1 2 4)
          add_test(NAME integration_observables_command_resume_mpi_np${chui_obs_np}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_observables_command_resume.py
              ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness> ${chui_obs_np}
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_observables/np1/inputs)
          set_tests_properties(integration_observables_command_resume_mpi_np${chui_obs_np} PROPERTIES
            LABELS "integration;mpi;restart" TIMEOUT 1800 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            FIXTURES_REQUIRED lifecycle_observables_runs)
        endforeach()
      endif()
      if(Python3_Interpreter_FOUND)
        foreach(chui_agn_np IN ITEMS 1 2 4)
          add_test(NAME integration_agn_channels_command_resume_mpi_np${chui_agn_np}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_agn_command_resume.py
              ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness> ${chui_agn_np}
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_agn/np${chui_agn_np}/inputs)
          set_tests_properties(integration_agn_channels_command_resume_mpi_np${chui_agn_np} PROPERTIES
            LABELS "integration;mpi;restart" TIMEOUT 1800 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            FIXTURES_REQUIRED lifecycle_agn_runs)
          add_test(NAME integration_agn_overlap_command_resume_mpi_np${chui_agn_np}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_agn_command_resume.py
              ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness> ${chui_agn_np}
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_agn/np${chui_agn_np}/inputs two_holes)
          set_tests_properties(integration_agn_overlap_command_resume_mpi_np${chui_agn_np} PROPERTIES
            LABELS "integration;mpi;restart" TIMEOUT 1800 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            FIXTURES_REQUIRED lifecycle_agn_runs)
          # RBA-K03: the same, from the torque and suppressed supply decks.
          foreach(chui_supply IN ITEMS torque suppressed)
            set(chui_supply_test integration_bh_${chui_supply}_command_resume_mpi_np${chui_agn_np})
            add_test(NAME ${chui_supply_test}
              COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_agn_command_resume.py
                ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness> ${chui_agn_np}
                ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_bh_${chui_supply}/np${chui_agn_np}/inputs)
            set_tests_properties(${chui_supply_test} PROPERTIES
              LABELS "integration;mpi;restart" TIMEOUT 1800 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
              FIXTURES_REQUIRED lifecycle_bh_${chui_supply}_runs)
          endforeach()
          # RBA-K05: the same, from the deck that seeds its black hole.
          add_test(NAME integration_bh_seeding_command_resume_mpi_np${chui_agn_np}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_agn_command_resume.py
              ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness> ${chui_agn_np}
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_bh_seeding/np${chui_agn_np}/inputs)
          set_tests_properties(integration_bh_seeding_command_resume_mpi_np${chui_agn_np} PROPERTIES
            LABELS "integration;mpi;restart" TIMEOUT 1800 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
            FIXTURES_REQUIRED lifecycle_bh_seeding_runs)
        endforeach()
      endif()
      chui_add_lifecycle_break_tests(lifecycle_amr_gas)
      add_executable(test_integration_halo_catalogue_mpi tests/integration/test_halo_catalogue_mpi.cpp)
      target_include_directories(test_integration_halo_catalogue_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
      target_link_libraries(test_integration_halo_catalogue_mpi PRIVATE cosmosim_all)
      foreach(chui_halo_np IN ITEMS 1 2 4)
        set(chui_halo_test integration_halo_catalogue_mpi_np${chui_halo_np})
        add_test(NAME ${chui_halo_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_halo_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_halo_catalogue_mpi> ${MPIEXEC_POSTFLAGS}
                  ${CMAKE_CURRENT_BINARY_DIR}/halo_catalogue_mpi)
        set_tests_properties(${chui_halo_test} PROPERTIES LABELS "integration;mpi" RUN_SERIAL TRUE TIMEOUT 600)
      endforeach()
      set_tests_properties(integration_halo_catalogue_mpi_np1 PROPERTIES FIXTURES_SETUP halo_catalogue_reference)
      set_tests_properties(integration_halo_catalogue_mpi_np2 integration_halo_catalogue_mpi_np4 PROPERTIES
        FIXTURES_REQUIRED halo_catalogue_reference)
      add_executable(test_integration_halo_catalogue_amr tests/integration/test_halo_catalogue_amr.cpp)
      target_include_directories(test_integration_halo_catalogue_amr PRIVATE
        ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/tests/integration ${PROJECT_SOURCE_DIR}/tests/support)
      target_link_libraries(test_integration_halo_catalogue_amr PRIVATE cosmosim_all)
      add_test(NAME integration_halo_catalogue_amr
        COMMAND test_integration_halo_catalogue_amr ${CMAKE_CURRENT_BINARY_DIR}/halo_catalogue_amr)
      set_tests_properties(integration_halo_catalogue_amr PROPERTIES LABELS "integration;amr" TIMEOUT 600)
      chui_add_lifecycle_test(lifecycle_halo_catalogue tests/integration/test_lifecycle_amr_gas.cpp)
      target_compile_definitions(test_integration_lifecycle_halo_catalogue PRIVATE CHUI_LIFECYCLE_HALO)
      chui_add_lifecycle_test(lifecycle_halo_catalogue_blocks tests/integration/test_lifecycle_amr_gas.cpp)
      target_compile_definitions(test_integration_lifecycle_halo_catalogue_blocks
        PRIVATE CHUI_LIFECYCLE_HALO CHUI_LIFECYCLE_BLOCKS)
      # P-04: links across `chui run --resume` into another output directory.
      if(Python3_Interpreter_FOUND)
        foreach(chui_resume_np IN ITEMS 1 2 4)
          set(chui_resume_test integration_halo_catalogue_command_resume_mpi_np${chui_resume_np})
          add_test(NAME ${chui_resume_test}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_halo_catalogue_command_resume.py
              ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness> ${chui_resume_np}
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_halo_catalogue/np${chui_resume_np}/inputs)
          set_tests_properties(${chui_resume_test} PROPERTIES
            LABELS "integration;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800 SKIP_RETURN_CODE 77
            FIXTURES_REQUIRED lifecycle_halo_catalogue_runs)
        endforeach()
      endif()
      chui_add_lifecycle_test(lifecycle_amr_gas_adaptive tests/integration/test_lifecycle_amr_gas.cpp)
      target_compile_definitions(test_integration_lifecycle_amr_gas_adaptive PRIVATE CHUI_LIFECYCLE_ADAPTIVE)
      if(Python3_Interpreter_FOUND)
        foreach(chui_resume_np IN ITEMS 1 2 4)
          set(chui_resume_test integration_chemistry_adaptive_resume_mpi_np${chui_resume_np})
          add_test(NAME ${chui_resume_test}
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_chemistry_adaptive_resume.py
              ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness>
              ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_amr_gas_adaptive/np${chui_resume_np}/inputs
              ${chui_resume_np})
          set_tests_properties(${chui_resume_test} PROPERTIES
            LABELS "integration;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800
            FIXTURES_REQUIRED lifecycle_amr_gas_adaptive_runs)
        endforeach()
      endif()
      # BAR-C03: the adaptive case with derefinement and in the other three modes.
      foreach(chui_case IN ITEMS derefined:BLOCKS cluster:CLUSTER cosmo:COSMO zoom:ZOOM)
        string(REPLACE ":" ";" chui_case_parts ${chui_case})
        list(GET chui_case_parts 0 chui_case_name)
        list(GET chui_case_parts 1 chui_case_macro)
        chui_add_lifecycle_test(lifecycle_amr_gas_adaptive_${chui_case_name}
          tests/integration/test_lifecycle_amr_gas.cpp)
        target_compile_definitions(test_integration_lifecycle_amr_gas_adaptive_${chui_case_name}
          PRIVATE CHUI_LIFECYCLE_ADAPTIVE CHUI_LIFECYCLE_${chui_case_macro})
        if(Python3_Interpreter_FOUND)
          foreach(chui_resume_np IN ITEMS 1 2 4)
            set(chui_resume_test integration_chemistry_adaptive_${chui_case_name}_resume_mpi_np${chui_resume_np})
            add_test(NAME ${chui_resume_test}
              COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_chemistry_adaptive_resume.py
                ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness>
                ${CMAKE_CURRENT_BINARY_DIR}/lifecycle/lifecycle_amr_gas_adaptive_${chui_case_name}/np${chui_resume_np}/inputs
                ${chui_resume_np})
            set_tests_properties(${chui_resume_test} PROPERTIES
              LABELS "integration;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800
              FIXTURES_REQUIRED lifecycle_amr_gas_adaptive_${chui_case_name}_runs)
          endforeach()
        endif()
      endforeach()
      chui_add_lifecycle_test(lifecycle_amr_gas_three_level tests/integration/test_lifecycle_amr_gas.cpp)
      target_compile_definitions(test_integration_lifecycle_amr_gas_three_level PRIVATE CHUI_LIFECYCLE_THREE_LEVEL)
      chui_add_lifecycle_test(lifecycle_hydro_muscl_ppm tests/integration/test_lifecycle_hydro_schemes.cpp)
      target_compile_definitions(test_integration_lifecycle_hydro_muscl_ppm PRIVATE
        CHUI_H01_CASE="lifecycle_hydro_muscl_ppm" CHUI_H01_SCHEME="muscl_hancock" CHUI_H01_RECONSTRUCTION="piecewise_parabolic")
      chui_add_lifecycle_test(lifecycle_hydro_ctu_plm tests/integration/test_lifecycle_hydro_schemes.cpp)
      target_compile_definitions(test_integration_lifecycle_hydro_ctu_plm PRIVATE
        CHUI_H01_CASE="lifecycle_hydro_ctu_plm" CHUI_H01_SCHEME="ctu" CHUI_H01_RECONSTRUCTION="piecewise_linear")
      chui_add_lifecycle_test(lifecycle_hydro_ctu_ppm tests/integration/test_lifecycle_hydro_schemes.cpp)
      target_compile_definitions(test_integration_lifecycle_hydro_ctu_ppm PRIVATE
        CHUI_H01_CASE="lifecycle_hydro_ctu_ppm" CHUI_H01_SCHEME="ctu" CHUI_H01_RECONSTRUCTION="piecewise_parabolic")
    endif()
    # A15: one ParticleIDs set across ranks, at snapshot write and at resume.
    add_executable(test_integration_snapshot_identity_mpi tests/integration/test_snapshot_identity_mpi.cpp)
    target_link_libraries(test_integration_snapshot_identity_mpi PRIVATE cosmosim_all)
    foreach(chui_identity_np IN ITEMS 1 2 4)
      set(chui_identity_test integration_snapshot_identity_mpi_np${chui_identity_np})
      add_test(
        NAME ${chui_identity_test}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_identity_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_snapshot_identity_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${chui_identity_test} PROPERTIES
        LABELS "integration;runtime_truth;restart;mpi" RUN_SERIAL TRUE TIMEOUT 600)
    endforeach()
    # B3 (MHD-21B): table coefficients with gas composition on several ranks.
    # The one-rank run writes the reference that the 2- and 4-rank runs compare.
    add_executable(test_integration_mhd_composition_chemistry_mpi
      tests/integration/test_mhd_composition_chemistry_mpi.cpp)
    target_include_directories(test_integration_mhd_composition_chemistry_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_mhd_composition_chemistry_mpi PRIVATE cosmosim_all)
    if(Python3_Interpreter_FOUND)
      foreach(chui_b3_resume_np IN ITEMS 1 2 4)
        set(chui_b3_resume_test integration_mhd_composition_command_resume_mpi_np${chui_b3_resume_np})
        add_test(NAME ${chui_b3_resume_test}
          COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/test_command_resume.py
            ${PROJECT_SOURCE_DIR}/chui $<TARGET_FILE:cosmosim_harness>
            $<TARGET_FILE:test_integration_mhd_composition_chemistry_mpi> ${MPIEXEC_EXECUTABLE} ${chui_b3_resume_np}
            1 hybrid {root} {root})
        set_tests_properties(${chui_b3_resume_test} PROPERTIES
          LABELS "integration;mhd;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800 SKIP_RETURN_CODE 77)
      endforeach()
    endif()
    foreach(chui_b3_case IN ITEMS hybrid detailed adaptive equilibrium lifecycle derefine derefine_restart derefine_retry derefine_hydro dust ladder feedback zfast)
      foreach(chui_b3_np IN ITEMS 1 2 4)
        set(chui_b3_test integration_mhd_composition_chemistry_${chui_b3_case}_mpi_np${chui_b3_np})
        add_test(
          NAME ${chui_b3_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_b3_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_mhd_composition_chemistry_mpi> ${MPIEXEC_POSTFLAGS}
                  ${chui_b3_case} ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(${chui_b3_test} PROPERTIES
          LABELS "integration;mhd;restart;mpi" RUN_SERIAL TRUE TIMEOUT 1800)
        if(chui_b3_case STREQUAL "zfast")
          set_tests_properties(${chui_b3_test} PROPERTIES FIXTURES_REQUIRED mhd_composition_hybrid)
        elseif(chui_b3_np EQUAL 1)
          set_tests_properties(${chui_b3_test} PROPERTIES FIXTURES_SETUP mhd_composition_${chui_b3_case})
        else()
          set_tests_properties(${chui_b3_test} PROPERTIES FIXTURES_REQUIRED mhd_composition_${chui_b3_case})
        endif()
      endforeach()
    endforeach()
    # Recursive AMR subcycling with a rank that holds no gas.
    add_executable(test_integration_amr_subcycling_empty_rank_mpi tests/integration/test_amr_subcycling_empty_rank_mpi.cpp)
    target_link_libraries(test_integration_amr_subcycling_empty_rank_mpi PRIVATE cosmosim_all)
    foreach(chui_empty_np IN ITEMS 2 4)
      set(chui_empty_test integration_amr_subcycling_empty_rank_mpi_np${chui_empty_np})
      add_test(
        NAME ${chui_empty_test}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_empty_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_subcycling_empty_rank_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${chui_empty_test} PROPERTIES
        LABELS "integration;runtime_truth;amr;mpi" RUN_SERIAL TRUE TIMEOUT 300)
      set(chui_empty_test integration_amr_predictive_empty_rank_mpi_np${chui_empty_np})
      add_test(
        NAME ${chui_empty_test}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_empty_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_subcycling_empty_rank_mpi> predictive ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${chui_empty_test} PROPERTIES
        LABELS "integration;runtime_truth;amr;mpi" RUN_SERIAL TRUE TIMEOUT 300)
      set(chui_empty_test integration_amr_predictive_crowded_mpi_np${chui_empty_np})
      add_test(
        NAME ${chui_empty_test}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_empty_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_subcycling_empty_rank_mpi> crowded ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${chui_empty_test} PROPERTIES
        LABELS "integration;runtime_truth;amr;mpi" RUN_SERIAL TRUE TIMEOUT 300)
    endforeach()
    # Recursive AMR subcycling in a periodic box with both levels on every rank.
    add_executable(test_integration_amr_subcycling_periodic_mpi tests/integration/test_amr_subcycling_periodic_mpi.cpp)
    target_link_libraries(test_integration_amr_subcycling_periodic_mpi PRIVATE cosmosim_all)
    foreach(chui_periodic_np IN ITEMS 2 4)
      set(chui_periodic_test integration_amr_subcycling_periodic_mpi_np${chui_periodic_np})
      add_test(
        NAME ${chui_periodic_test}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_periodic_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_amr_subcycling_periodic_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${chui_periodic_test} PROPERTIES
        LABELS "integration;runtime_truth;amr;mpi" RUN_SERIAL TRUE TIMEOUT 300)
    endforeach()
    # Comoving AMR reflux across ranks, and a retried global step at a != 1.
    add_executable(test_integration_comoving_amr_reflux_mpi tests/integration/test_comoving_amr_reflux_mpi.cpp)
    target_link_libraries(test_integration_comoving_amr_reflux_mpi PRIVATE cosmosim_all)
    foreach(chui_reflux_case IN ITEMS conserve retry)
      foreach(chui_reflux_np IN ITEMS 1 2 4)
        set(chui_reflux_test integration_comoving_amr_reflux_${chui_reflux_case}_mpi_np${chui_reflux_np})
        add_test(
          NAME ${chui_reflux_test}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_reflux_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_comoving_amr_reflux_mpi> ${MPIEXEC_POSTFLAGS} ${chui_reflux_case})
        set_tests_properties(${chui_reflux_test} PROPERTIES
          LABELS "integration;runtime_truth;amr;reflux;mpi" RUN_SERIAL TRUE TIMEOUT 1800)
      endforeach()
    endforeach()
    add_executable(test_integration_star_formation_source_runtime_mpi tests/integration/test_star_formation_source_runtime_mpi.cpp)
    target_link_libraries(test_integration_star_formation_source_runtime_mpi PRIVATE cosmosim_all)

    add_executable(test_integration_star_formation_mpi tests/integration/test_star_formation_mpi.cpp)
    target_link_libraries(test_integration_star_formation_mpi PRIVATE cosmosim_all)
    foreach(star_formation_mpi_mode IN ITEMS base repartition restart)
      if(star_formation_mpi_mode STREQUAL "base")
        set(star_formation_mpi_test_name integration_star_formation_mpi_two_rank)
      elseif(star_formation_mpi_mode STREQUAL "repartition")
        set(star_formation_mpi_test_name integration_star_formation_mpi_repartition_two_rank)
      else()
        set(star_formation_mpi_test_name integration_star_formation_restart_mpi_two_rank)
      endif()
      add_test(
        NAME ${star_formation_mpi_test_name}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_star_formation_mpi>
                ${star_formation_mpi_mode} ${MPIEXEC_POSTFLAGS})
      cosmosim_mark_runtime_truth_test(
        ${star_formation_mpi_test_name}
        mpi distributed star_formation restart ownership reproducibility integration)
    endforeach()
    foreach(gravity_gas_np IN ITEMS 2 3)
      add_test(
        NAME integration_gravity_gas_ownership_mpi_np${gravity_gas_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${gravity_gas_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_star_formation_source_runtime_mpi>
                gravity_gas_ownership ${MPIEXEC_POSTFLAGS})
      cosmosim_mark_runtime_truth_test(
        integration_gravity_gas_ownership_mpi_np${gravity_gas_np}
        mpi distributed gravity gas ownership integration)
    endforeach()
    if(COSMOSIM_ENABLE_FFTW)
      foreach(gravity_gas_np IN ITEMS 2 3)
        add_test(
          NAME integration_gravity_gas_force_mpi_np${gravity_gas_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${gravity_gas_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_star_formation_source_runtime_mpi>
                  gravity_gas_force ${MPIEXEC_POSTFLAGS})
        cosmosim_mark_runtime_truth_test(
          integration_gravity_gas_force_mpi_np${gravity_gas_np}
          mpi fftw distributed gravity gas numerical_force source_only target_only integration)
      endforeach()
    endif()
    foreach(star_formation_runtime_mpi_mode IN ITEMS source_runtime empty_rank id_registry restart one_vs_two_rank_equivalence eos_hash)
      if(star_formation_runtime_mpi_mode STREQUAL "source_runtime")
        set(star_formation_runtime_mpi_test_name integration_star_formation_source_runtime_mpi_two_rank)
      elseif(star_formation_runtime_mpi_mode STREQUAL "empty_rank")
        set(star_formation_runtime_mpi_test_name integration_star_formation_empty_rank_mpi_two_rank)
      elseif(star_formation_runtime_mpi_mode STREQUAL "id_registry")
        set(star_formation_runtime_mpi_test_name integration_star_formation_id_registry_mpi_two_rank)
      elseif(star_formation_runtime_mpi_mode STREQUAL "restart")
        set(star_formation_runtime_mpi_test_name integration_star_formation_restart_source_runtime_mpi_two_rank)
      elseif(star_formation_runtime_mpi_mode STREQUAL "one_vs_two_rank_equivalence")
        set(star_formation_runtime_mpi_test_name integration_star_formation_one_vs_two_rank_equivalence)
      else()
        set(star_formation_runtime_mpi_test_name integration_effective_ism_eos_hash_mpi_two_rank)
      endif()
      add_test(
        NAME ${star_formation_runtime_mpi_test_name}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_star_formation_source_runtime_mpi>
                ${star_formation_runtime_mpi_mode} ${MPIEXEC_POSTFLAGS})
      cosmosim_mark_runtime_truth_test(
        ${star_formation_runtime_mpi_test_name}
        mpi distributed star_formation source_runtime amr restart ownership reproducibility integration)
    endforeach()
  endif()
  add_executable(test_integration_black_hole_agn_toy tests/integration/test_black_hole_agn_toy.cpp)
  target_link_libraries(test_integration_black_hole_agn_toy PRIVATE cosmosim_all)
  add_test(NAME integration_black_hole_agn_toy COMMAND test_integration_black_hole_agn_toy)
  add_executable(test_integration_bh_seed_occupancy tests/integration/test_bh_seed_occupancy.cpp)
  target_include_directories(test_integration_bh_seed_occupancy PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_integration_bh_seed_occupancy PRIVATE cosmosim_all)
  add_test(NAME integration_bh_seed_occupancy COMMAND test_integration_bh_seed_occupancy)
  cosmosim_append_test_labels(integration_bh_seed_occupancy rt_bh_agn integration)
  if(COSMOSIM_ENABLE_MPI)
    foreach(chui_seed_np IN ITEMS 2 4)
      add_test(
        NAME integration_bh_seed_occupancy_mpi_np${chui_seed_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_seed_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_bh_seed_occupancy> ${MPIEXEC_POSTFLAGS})
      cosmosim_append_test_labels(integration_bh_seed_occupancy_mpi_np${chui_seed_np} rt_bh_agn mpi distributed integration)
    endforeach()
  endif()
  add_executable(test_integration_bh_engine_interval tests/integration/test_bh_engine_interval.cpp)
  target_link_libraries(test_integration_bh_engine_interval PRIVATE cosmosim_all)
  add_test(NAME integration_bh_engine_interval COMMAND test_integration_bh_engine_interval)
  cosmosim_append_test_labels(integration_bh_engine_interval rt_bh_agn integration)
  add_executable(test_integration_jet_tracer tests/integration/test_jet_tracer.cpp)
  target_link_libraries(test_integration_jet_tracer PRIVATE cosmosim_all)
  add_test(NAME integration_jet_tracer COMMAND test_integration_jet_tracer)
  cosmosim_append_test_labels(integration_jet_tracer rt_bh_agn integration)
  add_executable(test_integration_agn_energy_closure tests/integration/test_agn_energy_closure.cpp)
  target_link_libraries(test_integration_agn_energy_closure PRIVATE cosmosim_all)
  add_test(NAME integration_agn_energy_closure COMMAND test_integration_agn_energy_closure)
  cosmosim_append_test_labels(integration_agn_energy_closure rt_bh_agn integration)
  add_executable(test_integration_stellar_feedback_box tests/integration/test_stellar_feedback_box.cpp)
  target_link_libraries(test_integration_stellar_feedback_box PRIVATE cosmosim_all)
  add_test(NAME integration_stellar_feedback_box COMMAND test_integration_stellar_feedback_box)

  add_executable(test_integration_simulation_state_pipeline tests/integration/test_simulation_state_pipeline.cpp)
  target_link_libraries(test_integration_simulation_state_pipeline PRIVATE cosmosim_all)
  add_test(NAME integration_simulation_state_pipeline COMMAND test_integration_simulation_state_pipeline)
  add_executable(test_integration_stage6_active_views tests/integration/test_stage6_active_views.cpp)
  target_link_libraries(test_integration_stage6_active_views PRIVATE cosmosim_core)
  add_test(NAME integration_stage6_active_views COMMAND test_integration_stage6_active_views)
  cosmosim_mark_runtime_truth_test(integration_stage6_active_views active_views)

  add_executable(test_integration_analysis_bundle tests/integration/test_analysis_bundle_pipeline.cpp)
  target_link_libraries(test_integration_analysis_bundle PRIVATE cosmosim_all)
  add_test(NAME integration_analysis_bundle COMMAND test_integration_analysis_bundle)
  add_executable(test_integration_halo_catalog_pipeline tests/integration/test_halo_catalog_pipeline.cpp)
  target_link_libraries(test_integration_halo_catalog_pipeline PRIVATE cosmosim_all)
  add_test(NAME integration_halo_catalog_pipeline COMMAND test_integration_halo_catalog_pipeline)


  add_executable(test_integration_soa_species_pipeline tests/integration/test_soa_species_pipeline.cpp)
  target_link_libraries(test_integration_soa_species_pipeline PRIVATE cosmosim_core)
  add_test(NAME integration_soa_species_pipeline COMMAND test_integration_soa_species_pipeline)

  add_executable(test_integration_species_mixed_state tests/integration/test_species_mixed_state.cpp)
  target_link_libraries(test_integration_species_mixed_state PRIVATE cosmosim_core)
  add_test(NAME integration_species_mixed_state COMMAND test_integration_species_mixed_state)

  add_executable(test_integration_reorder_compaction_sidecars tests/integration/test_reorder_compaction_sidecars.cpp)
  target_link_libraries(test_integration_reorder_compaction_sidecars PRIVATE cosmosim_core)
  add_test(NAME integration_reorder_compaction_sidecars COMMAND test_integration_reorder_compaction_sidecars)
  cosmosim_mark_runtime_truth_test(integration_reorder_compaction_sidecars sidecar active_views)

  add_executable(test_integration_species_migration_invariants tests/integration/test_species_migration_invariants.cpp)
  target_link_libraries(test_integration_species_migration_invariants PRIVATE cosmosim_core cosmosim_gravity)
  add_test(NAME integration_species_migration_invariants COMMAND test_integration_species_migration_invariants)
  cosmosim_mark_runtime_truth_test(integration_species_migration_invariants migration sidecar)

  add_executable(test_unit_migration_wire tests/unit/test_migration_wire.cpp)
  target_include_directories(test_unit_migration_wire PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_migration_wire PRIVATE cosmosim_workflows)
  add_test(NAME unit_migration_wire COMMAND test_unit_migration_wire)
  cosmosim_mark_runtime_truth_test(unit_migration_wire migration memory)

  # Pass 17A2 (M16-02/M16-04): bounded record stream protocol and exact
  # pure-migration proof (serial; the MPI round loop is covered by MPI fixtures).
  add_executable(test_unit_migration_stream tests/unit/test_migration_stream.cpp)
  target_include_directories(test_unit_migration_stream PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_migration_stream PRIVATE cosmosim_workflows)
  add_test(NAME unit_migration_stream COMMAND test_unit_migration_stream)
  cosmosim_mark_runtime_truth_test(unit_migration_stream migration memory)

  # CHUI Part 2 composition substrate (NOT RUN — USER-RESERVED).
  add_executable(test_unit_gas_composition_substrate tests/unit/test_gas_composition_substrate.cpp)
  target_include_directories(test_unit_gas_composition_substrate PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_gas_composition_substrate PRIVATE cosmosim_workflows)
  add_test(NAME unit_gas_composition_substrate COMMAND test_unit_gas_composition_substrate)
  add_executable(test_unit_composition_transport tests/unit/test_composition_transport.cpp)
  target_link_libraries(test_unit_composition_transport PRIVATE cosmosim_all)
  add_test(NAME unit_composition_transport COMMAND test_unit_composition_transport)
  # Pass 19 (M07-09/M07-10): particle closure, round-off normalization, stage-base accumulator.
  add_executable(test_unit_composition_particle_closure tests/unit/test_composition_particle_closure.cpp)
  target_link_libraries(test_unit_composition_particle_closure PRIVATE cosmosim_all)
  add_test(NAME unit_composition_particle_closure COMMAND test_unit_composition_particle_closure)
  # B3 (MHD-21B): mu of equilibrium gas at a given internal energy.
  add_executable(test_unit_equilibrium_particle_closure tests/unit/test_equilibrium_particle_closure.cpp)
  target_link_libraries(test_unit_equilibrium_particle_closure PRIVATE cosmosim_all)
  add_test(NAME unit_equilibrium_particle_closure COMMAND test_unit_equilibrium_particle_closure)
  # Pass 20A (R20-03): derived mu cache / temperature mirror ownership.
  add_executable(test_unit_gas_composition_cache tests/unit/test_gas_composition_cache.cpp)
  target_include_directories(test_unit_gas_composition_cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_gas_composition_cache PRIVATE cosmosim_all)
  add_test(NAME unit_gas_composition_cache COMMAND test_unit_gas_composition_cache)
  # CHUI patch 50 P0-49-01 chunked composition wire + C02 energy contract (NOT RUN — USER-RESERVED).
  add_executable(test_unit_composition_lane_chunk_wire tests/unit/test_composition_lane_chunk_wire.cpp)
  target_link_libraries(test_unit_composition_lane_chunk_wire PRIVATE cosmosim_all)
  add_test(NAME unit_composition_lane_chunk_wire COMMAND test_unit_composition_lane_chunk_wire)
  # CHUI patch 53 C02 dataset integration (NOT RUN — USER-RESERVED). Set
  # CHUI_C02_TABLE to the user-local unverified C/O/Si/Fe table to enable the
  # real-dataset cases.
  add_executable(test_unit_c02_metal_ion_dataset tests/unit/test_c02_metal_ion_dataset.cpp)
  target_link_libraries(test_unit_c02_metal_ion_dataset PRIVATE cosmosim_all)
  add_test(NAME unit_c02_metal_ion_dataset COMMAND test_unit_c02_metal_ion_dataset)
  add_executable(test_unit_cooling_f2_complete_interval tests/unit/test_cooling_f2_complete_interval.cpp)
  target_link_libraries(test_unit_cooling_f2_complete_interval PRIVATE cosmosim_all)
  add_test(NAME unit_cooling_f2_complete_interval COMMAND test_unit_cooling_f2_complete_interval)
  add_executable(test_unit_thermochemistry_backends tests/unit/test_thermochemistry_backends.cpp)
  target_link_libraries(test_unit_thermochemistry_backends PRIVATE cosmosim_all)
  add_test(NAME unit_thermochemistry_backends COMMAND test_unit_thermochemistry_backends)
  add_executable(test_unit_chemistry_step_cost tests/unit/test_chemistry_step_cost.cpp)
  target_link_libraries(test_unit_chemistry_step_cost PRIVATE cosmosim_all)
  add_test(NAME unit_chemistry_step_cost COMMAND test_unit_chemistry_step_cost)
  add_executable(test_unit_chemistry_rate_references tests/unit/test_chemistry_rate_references.cpp)
  target_link_libraries(test_unit_chemistry_rate_references PRIVATE cosmosim_all)
  add_test(NAME unit_chemistry_rate_references COMMAND test_unit_chemistry_rate_references)
  add_executable(test_unit_ism_dust_sgs_adaptive tests/unit/test_ism_dust_sgs_adaptive.cpp)
  target_link_libraries(test_unit_ism_dust_sgs_adaptive PRIVATE cosmosim_all)
  add_test(NAME unit_ism_dust_sgs_adaptive COMMAND test_unit_ism_dust_sgs_adaptive)

  # I01: one ISM-regime authority for solver closure, relaxation and refresh.
  add_executable(test_unit_ism_regime_gate tests/unit/test_ism_regime_gate.cpp)
  target_link_libraries(test_unit_ism_regime_gate PRIVATE cosmosim_all)
  add_test(NAME unit_ism_regime_gate COMMAND test_unit_ism_regime_gate)

  # A6: interval chemistry evidence settings, restart key and decision rule.
  add_executable(test_unit_chemistry_evidence_interval tests/unit/test_chemistry_evidence_interval.cpp)
  target_link_libraries(test_unit_chemistry_evidence_interval PRIVATE cosmosim_all)
  add_test(NAME unit_chemistry_evidence_interval COMMAND test_unit_chemistry_evidence_interval)
  add_executable(test_unit_chemistry_adaptive_switching tests/unit/test_chemistry_adaptive_switching.cpp)
  target_link_libraries(test_unit_chemistry_adaptive_switching PRIVATE cosmosim_all)
  add_test(NAME unit_chemistry_adaptive_switching COMMAND test_unit_chemistry_adaptive_switching)
  add_executable(test_unit_chemistry_adaptive_matched_cost tests/unit/test_chemistry_adaptive_matched_cost.cpp)
  target_link_libraries(test_unit_chemistry_adaptive_matched_cost PRIVATE cosmosim_all)
  add_test(NAME unit_chemistry_adaptive_matched_cost COMMAND test_unit_chemistry_adaptive_matched_cost)
  # C03/C04: order/decomposition-independent chemistry shadow sampling.
  add_executable(test_unit_chemistry_shadow_sampling tests/unit/test_chemistry_shadow_sampling.cpp)
  target_link_libraries(test_unit_chemistry_shadow_sampling PRIVATE cosmosim_all)
  add_test(NAME unit_chemistry_shadow_sampling COMMAND test_unit_chemistry_shadow_sampling)
  set_tests_properties(unit_chemistry_shadow_sampling PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(test_unit_stellar_population_feedback tests/unit/test_stellar_population_feedback.cpp)
  target_link_libraries(test_unit_stellar_population_feedback PRIVATE cosmosim_all)
  add_test(NAME unit_stellar_population_feedback COMMAND test_unit_stellar_population_feedback)
  add_executable(test_unit_config_part2_baryonic_physics tests/unit/test_config_part2_baryonic_physics.cpp)
  target_link_libraries(test_unit_config_part2_baryonic_physics PRIVATE cosmosim_all)
  add_test(NAME unit_config_part2_baryonic_physics COMMAND test_unit_config_part2_baryonic_physics)
  add_executable(test_unit_baryonic_source_stage_rollback tests/unit/test_baryonic_source_stage_rollback.cpp)
  target_link_libraries(test_unit_baryonic_source_stage_rollback PRIVATE cosmosim_all)
  add_test(NAME unit_baryonic_source_stage_rollback COMMAND test_unit_baryonic_source_stage_rollback)
  add_executable(test_unit_star_formation_gradients tests/unit/test_star_formation_gradients.cpp)
  target_include_directories(test_unit_star_formation_gradients PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_star_formation_gradients PRIVATE cosmosim_all)
  add_test(NAME unit_star_formation_gradients COMMAND test_unit_star_formation_gradients)

  add_executable(test_integration_gas_cell_identity_migration tests/integration/test_gas_cell_identity_migration.cpp)
  target_link_libraries(test_integration_gas_cell_identity_migration PRIVATE cosmosim_core)
  add_test(NAME integration_gas_cell_identity_migration COMMAND test_integration_gas_cell_identity_migration)
  cosmosim_mark_runtime_truth_test(integration_gas_cell_identity_migration migration gas sidecar)

  add_executable(test_integration_amr_patch_migration tests/integration/test_amr_patch_migration.cpp)
  target_link_libraries(test_integration_amr_patch_migration PRIVATE cosmosim_core cosmosim_amr cosmosim_hydro)
  add_test(NAME integration_amr_patch_migration COMMAND test_integration_amr_patch_migration)
  cosmosim_mark_runtime_truth_test(integration_amr_patch_migration amr hydro gas migration)

  add_executable(test_integration_gas_cell_split_merge_remap tests/integration/test_gas_cell_split_merge_remap.cpp)
  target_link_libraries(test_integration_gas_cell_split_merge_remap PRIVATE cosmosim_core cosmosim_hydro)
  add_test(NAME integration_gas_cell_split_merge_remap COMMAND test_integration_gas_cell_split_merge_remap)
  cosmosim_mark_runtime_truth_test(integration_gas_cell_split_merge_remap gas hydro sidecar)

  add_executable(test_integration_transform_fuzz_invariants tests/integration/test_transform_fuzz_invariants.cpp)
  target_link_libraries(test_integration_transform_fuzz_invariants PRIVATE cosmosim_all)
  add_test(NAME integration_transform_fuzz_invariants COMMAND test_integration_transform_fuzz_invariants)
  cosmosim_mark_runtime_truth_test(integration_transform_fuzz_invariants migration sidecar gas softening active_views)
  add_test(NAME validation_transform_fuzz_invariants_long COMMAND test_integration_transform_fuzz_invariants --long)
  set_tests_properties(
    integration_transform_fuzz_invariants
    validation_transform_fuzz_invariants_long
    PROPERTIES RESOURCE_LOCK transform_fuzz_hdf5)
  set_tests_properties(validation_transform_fuzz_invariants_long PROPERTIES LABELS "validation;integration;fuzz")

  if(COSMOSIM_ENABLE_HDF5)
    # A12: gravity work on gas from the mass flux of the gas update.
    add_executable(test_integration_gas_gravity_work tests/integration/test_gas_gravity_work.cpp)
    target_link_libraries(test_integration_gas_gravity_work PRIVATE cosmosim_all)
    add_test(NAME integration_gas_gravity_work COMMAND test_integration_gas_gravity_work)
    set_tests_properties(integration_gas_gravity_work PROPERTIES LABELS "integration;runtime_truth;gravity" RUN_SERIAL TRUE)
    # A12: gas softening by cell size, in the force and in the time-step limit.
    add_executable(test_integration_gas_cell_softening tests/integration/test_gas_cell_softening.cpp)
    target_link_libraries(test_integration_gas_cell_softening PRIVATE cosmosim_all)
    add_test(NAME integration_gas_cell_softening COMMAND test_integration_gas_cell_softening)
    set_tests_properties(integration_gas_cell_softening PROPERTIES LABELS "integration;runtime_truth;gravity" RUN_SERIAL TRUE)
  endif()

  add_executable(test_integration_softening_ownership_invariants tests/integration/test_softening_ownership_invariants.cpp)
  target_link_libraries(test_integration_softening_ownership_invariants PRIVATE cosmosim_all)
  add_test(NAME integration_softening_ownership_invariants COMMAND test_integration_softening_ownership_invariants)
  cosmosim_mark_runtime_truth_test(integration_softening_ownership_invariants softening sidecar)


  add_executable(test_integration_profiling_mini_run tests/integration/test_profiling_mini_run.cpp)
  target_link_libraries(test_integration_profiling_mini_run PRIVATE cosmosim_core)
  add_test(NAME integration_profiling_mini_run COMMAND test_integration_profiling_mini_run)

  add_executable(test_integration_time_integration_loop tests/integration/test_time_integration_loop.cpp)
  target_link_libraries(test_integration_time_integration_loop PRIVATE cosmosim_all)
  add_test(NAME integration_time_integration_loop COMMAND test_integration_time_integration_loop)

  add_executable(test_integration_hierarchical_time_bins tests/integration/test_hierarchical_time_bins.cpp)
  target_link_libraries(test_integration_hierarchical_time_bins PRIVATE cosmosim_core)
  add_test(NAME integration_hierarchical_time_bins COMMAND test_integration_hierarchical_time_bins)
  cosmosim_mark_runtime_truth_test(integration_hierarchical_time_bins scheduler)

  add_executable(test_integration_hierarchical_timestep_regression tests/integration/test_hierarchical_timestep_regression.cpp)
  target_link_libraries(test_integration_hierarchical_timestep_regression PRIVATE cosmosim_core)
  add_test(NAME integration_hierarchical_timestep_regression COMMAND test_integration_hierarchical_timestep_regression)
  cosmosim_mark_runtime_truth_test(integration_hierarchical_timestep_regression scheduler)
  add_executable(test_integration_hierarchical_multirate_convergence tests/integration/test_hierarchical_multirate_convergence.cpp)
  target_link_libraries(test_integration_hierarchical_multirate_convergence PRIVATE cosmosim_core)
  add_test(NAME integration_hierarchical_multirate_convergence COMMAND test_integration_hierarchical_multirate_convergence)
  cosmosim_mark_runtime_truth_test(integration_hierarchical_multirate_convergence scheduler equivalence)


  add_executable(test_unit_analysis_diagnostics tests/unit/test_analysis_diagnostics.cpp)
  target_link_libraries(test_unit_analysis_diagnostics PRIVATE cosmosim_all)
  add_test(NAME unit_analysis_diagnostics COMMAND test_unit_analysis_diagnostics)
  add_executable(test_unit_halo_workflow tests/unit/test_halo_workflow.cpp)
  target_link_libraries(test_unit_halo_workflow PRIVATE cosmosim_all)
  add_test(NAME unit_halo_workflow COMMAND test_unit_halo_workflow)

  add_executable(test_unit_subhalo_unbinding tests/unit/test_subhalo_unbinding.cpp)
  target_link_libraries(test_unit_subhalo_unbinding PRIVATE cosmosim_all)
  add_test(NAME unit_subhalo_unbinding COMMAND test_unit_subhalo_unbinding)

  add_executable(test_unit_subfind tests/unit/test_subfind.cpp)
  target_link_libraries(test_unit_subfind PRIVATE cosmosim_all)
  add_test(NAME unit_subfind COMMAND test_unit_subfind)

  add_executable(test_unit_pm_solver tests/unit/test_pm_solver.cpp)
  target_link_libraries(test_unit_pm_solver PRIVATE cosmosim_gravity)
  add_test(NAME unit_pm_solver COMMAND test_unit_pm_solver)
  set_tests_properties(unit_pm_solver PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

  add_executable(test_unit_tree_gravity tests/unit/test_tree_gravity.cpp)
  target_link_libraries(test_unit_tree_gravity PRIVATE cosmosim_gravity)
  target_include_directories(test_unit_tree_gravity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME unit_tree_gravity COMMAND test_unit_tree_gravity)


  add_executable(test_unit_amr_refinement tests/unit/test_amr_refinement.cpp)
  target_link_libraries(test_unit_amr_refinement PRIVATE cosmosim_amr)
  add_test(NAME unit_amr_refinement COMMAND test_unit_amr_refinement)
  add_executable(test_unit_amr_hydro_geometry tests/unit/test_amr_hydro_geometry.cpp)
  target_link_libraries(test_unit_amr_hydro_geometry PRIVATE cosmosim_amr cosmosim_hydro)
  add_test(NAME unit_amr_hydro_geometry COMMAND test_unit_amr_hydro_geometry)
  add_executable(test_unit_amr_ghost_fill tests/unit/test_amr_ghost_fill.cpp)
  target_link_libraries(test_unit_amr_ghost_fill PRIVATE cosmosim_amr cosmosim_hydro)
  add_test(NAME unit_amr_ghost_fill COMMAND test_unit_amr_ghost_fill)
  add_executable(test_unit_amr_temporal_ghost_fill tests/unit/test_amr_temporal_ghost_fill.cpp)
  target_link_libraries(test_unit_amr_temporal_ghost_fill PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(unit_amr_temporal_ghost_fill DEPENDS test_unit_amr_temporal_ghost_fill)
  add_test(NAME unit_amr_temporal_ghost_fill COMMAND test_unit_amr_temporal_ghost_fill)
  cosmosim_mark_runtime_truth_test(unit_amr_temporal_ghost_fill amr hydro gas unit temporal_ghost)
  add_executable(test_unit_amr_flux_register_generation tests/unit/test_amr_flux_register_generation.cpp)
  target_link_libraries(test_unit_amr_flux_register_generation PRIVATE cosmosim_amr cosmosim_hydro)
  add_test(NAME unit_amr_flux_register_generation COMMAND test_unit_amr_flux_register_generation)
  add_executable(test_unit_amr_pending_flux_registers tests/unit/test_amr_pending_flux_registers.cpp)
  target_link_libraries(test_unit_amr_pending_flux_registers PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(unit_amr_pending_flux_registers DEPENDS test_unit_amr_pending_flux_registers)
  add_test(NAME unit_amr_pending_flux_registers COMMAND test_unit_amr_pending_flux_registers)
  cosmosim_mark_runtime_truth_test(unit_amr_pending_flux_registers amr hydro gas unit pending_flux)

  add_executable(test_unit_m2d_gate1_flux_staging tests/unit/test_m2d_gate1_flux_staging.cpp)
  target_link_libraries(test_unit_m2d_gate1_flux_staging PRIVATE cosmosim_parallel cosmosim_core)
  add_test(NAME unit_m2d_gate1_flux_staging COMMAND test_unit_m2d_gate1_flux_staging)

  add_executable(test_unit_m2d_gate2_reflux_atomic tests/unit/test_m2d_gate2_reflux_atomic.cpp)
  target_link_libraries(test_unit_m2d_gate2_reflux_atomic PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_test(NAME unit_m2d_gate2_reflux_atomic COMMAND test_unit_m2d_gate2_reflux_atomic)

  add_executable(test_unit_m2d_gate3_regrid tests/unit/test_m2d_gate3_regrid.cpp)
  target_link_libraries(test_unit_m2d_gate3_regrid PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_test(NAME unit_m2d_gate3_regrid COMMAND test_unit_m2d_gate3_regrid)

  add_executable(test_unit_m2d_gate4_evolution tests/unit/test_m2d_gate4_evolution.cpp)
  target_link_libraries(test_unit_m2d_gate4_evolution PRIVATE cosmosim_physics cosmosim_core)
  target_compile_definitions(test_unit_m2d_gate4_evolution PRIVATE COSMOSIM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME unit_m2d_gate4_evolution COMMAND test_unit_m2d_gate4_evolution)

  add_executable(test_unit_m2d_gate5_restart tests/unit/test_m2d_gate5_restart.cpp)
  target_link_libraries(test_unit_m2d_gate5_restart PRIVATE cosmosim_io cosmosim_core)
  add_test(NAME unit_m2d_gate5_restart COMMAND test_unit_m2d_gate5_restart)

  add_executable(test_unit_hydro_shadow_reference tests/unit/test_hydro_shadow_reference.cpp)
  target_link_libraries(test_unit_hydro_shadow_reference PRIVATE cosmosim_hydro cosmosim_core)
  add_test(NAME unit_hydro_shadow_reference COMMAND test_unit_hydro_shadow_reference)

  add_executable(test_unit_hydro_shadow_c04_coupled tests/unit/test_hydro_shadow_c04_coupled.cpp)
  target_link_libraries(test_unit_hydro_shadow_c04_coupled PRIVATE cosmosim_hydro cosmosim_physics cosmosim_core)
  add_test(NAME unit_hydro_shadow_c04_coupled COMMAND test_unit_hydro_shadow_c04_coupled)

  # C04 rev-6 source fixtures (written, not run in the source handoff).
  add_executable(test_unit_hydro_shadow_c04_identity tests/unit/test_hydro_shadow_c04_identity.cpp)
  target_link_libraries(test_unit_hydro_shadow_c04_identity PRIVATE cosmosim_hydro cosmosim_core)
  add_test(NAME unit_hydro_shadow_c04_identity COMMAND test_unit_hydro_shadow_c04_identity)

  add_executable(test_unit_hydro_shadow_c04_chronology tests/unit/test_hydro_shadow_c04_chronology.cpp)
  target_link_libraries(test_unit_hydro_shadow_c04_chronology PRIVATE cosmosim_hydro cosmosim_physics cosmosim_core)
  add_test(NAME unit_hydro_shadow_c04_chronology COMMAND test_unit_hydro_shadow_c04_chronology)

  # C04 final closure: noexcept containment, remote donor hold/resolution,
  # private composition reconciliation, rejected-attempt accounting.
  add_executable(test_unit_hydro_shadow_c04_final tests/unit/test_hydro_shadow_c04_final.cpp)
  target_link_libraries(test_unit_hydro_shadow_c04_final PRIVATE cosmosim_hydro cosmosim_physics cosmosim_core)
  add_test(NAME unit_hydro_shadow_c04_final COMMAND test_unit_hydro_shadow_c04_final)

  add_executable(test_unit_hydro_core_solver tests/unit/test_hydro_core_solver.cpp)
  target_link_libraries(test_unit_hydro_core_solver PRIVATE cosmosim_hydro)
  add_test(NAME unit_hydro_core_solver COMMAND test_unit_hydro_core_solver)


  add_executable(test_integration_parallel_two_rank_restart tests/integration/test_parallel_two_rank_restart.cpp)
  target_link_libraries(test_integration_parallel_two_rank_restart PRIVATE cosmosim_parallel cosmosim_core)
  add_test(NAME integration_parallel_two_rank_restart COMMAND test_integration_parallel_two_rank_restart)
  cosmosim_mark_runtime_truth_test(integration_parallel_two_rank_restart restart scheduler)

  add_executable(test_integration_hydro_sod_like tests/integration/test_hydro_sod_like.cpp)
  target_link_libraries(test_integration_hydro_sod_like PRIVATE cosmosim_hydro)
  add_test(NAME integration_hydro_sod_like COMMAND test_integration_hydro_sod_like)

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW)
    # BAR-H01: no parameter-file run reaches the unadmitted fixed-grid hydro path.
    add_executable(test_integration_hydro_fixed_grid_gate tests/integration/test_hydro_fixed_grid_gate.cpp)
    target_link_libraries(test_integration_hydro_fixed_grid_gate PRIVATE cosmosim_all)
    add_test(NAME integration_hydro_fixed_grid_gate COMMAND test_integration_hydro_fixed_grid_gate)
    set_tests_properties(integration_hydro_fixed_grid_gate PROPERTIES LABELS "integration;hydro")
  endif()
  add_executable(test_integration_hydro_decoupled_gas_cells tests/integration/test_hydro_decoupled_gas_cells.cpp)
  target_link_libraries(test_integration_hydro_decoupled_gas_cells PRIVATE cosmosim_core cosmosim_hydro)
  add_test(NAME integration_hydro_decoupled_gas_cells COMMAND test_integration_hydro_decoupled_gas_cells)
  cosmosim_mark_runtime_truth_test(integration_hydro_decoupled_gas_cells hydro gas integration)

  add_executable(test_integration_hydro_conservation_periodic tests/integration/test_hydro_conservation_periodic.cpp)
  target_link_libraries(test_integration_hydro_conservation_periodic PRIVATE cosmosim_hydro)
  add_test(NAME integration_hydro_conservation_periodic COMMAND test_integration_hydro_conservation_periodic)

  add_executable(test_integration_hydro_axis_symmetry tests/integration/test_hydro_axis_symmetry.cpp)
  target_link_libraries(test_integration_hydro_axis_symmetry PRIVATE cosmosim_hydro)
  add_test(NAME integration_hydro_axis_symmetry COMMAND test_integration_hydro_axis_symmetry)



  add_executable(test_integration_amr_static_refinement_sync tests/integration/test_amr_static_refinement_sync.cpp)
  target_link_libraries(test_integration_amr_static_refinement_sync PRIVATE cosmosim_amr)
  add_test(NAME integration_amr_static_refinement_sync COMMAND test_integration_amr_static_refinement_sync)
  add_executable(test_integration_amr_patch_boundary_consistency tests/integration/test_amr_patch_boundary_consistency.cpp)
  target_link_libraries(test_integration_amr_patch_boundary_consistency PRIVATE cosmosim_amr cosmosim_hydro)
  add_test(NAME integration_amr_patch_boundary_consistency COMMAND test_integration_amr_patch_boundary_consistency)
  add_executable(test_integration_amr_conservative_refine tests/integration/test_amr_conservative_refine.cpp)
  target_link_libraries(test_integration_amr_conservative_refine PRIVATE cosmosim_amr)
  add_test(NAME integration_amr_conservative_refine COMMAND test_integration_amr_conservative_refine)
  add_executable(test_integration_amr_conservative_derefine tests/integration/test_amr_conservative_derefine.cpp)
  target_link_libraries(test_integration_amr_conservative_derefine PRIVATE cosmosim_amr)
  add_test(NAME integration_amr_conservative_derefine COMMAND test_integration_amr_conservative_derefine)
  add_executable(test_integration_amr_reflux_conservation tests/integration/test_amr_reflux_conservation.cpp)
  target_link_libraries(test_integration_amr_reflux_conservation PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_test(NAME integration_amr_reflux_conservation COMMAND test_integration_amr_reflux_conservation)
  cosmosim_mark_runtime_truth_test(integration_amr_reflux_conservation amr hydro gas integration)
  # C04-03/05/06: production 8^3 AMR shadow (coarse/fine, diagonal, partial
  # activity, recursive clock, refusal, rejected attempt). Source fixture.
  add_executable(test_integration_amr_hydro_shadow_c04_production tests/integration/test_amr_hydro_shadow_c04_production.cpp)
  target_link_libraries(test_integration_amr_hydro_shadow_c04_production PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_test(NAME integration_amr_hydro_shadow_c04_production COMMAND test_integration_amr_hydro_shadow_c04_production)
  cosmosim_mark_runtime_truth_test(integration_amr_hydro_shadow_c04_production amr hydro gas integration)
  add_executable(test_integration_amr_production_hydro_integration tests/integration/test_amr_production_hydro_integration.cpp)
  target_link_libraries(test_integration_amr_production_hydro_integration PRIVATE cosmosim_amr cosmosim_physics cosmosim_hydro cosmosim_core)
  add_test(NAME integration_amr_production_hydro_integration COMMAND test_integration_amr_production_hydro_integration)
  cosmosim_mark_runtime_truth_test(integration_amr_production_hydro_integration amr hydro gas integration)
  add_executable(test_integration_amr_hydro_subcycling tests/integration/test_amr_hydro_subcycling.cpp)
  target_link_libraries(test_integration_amr_hydro_subcycling PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(integration_amr_hydro_subcycling DEPENDS test_integration_amr_hydro_subcycling)
  add_test(NAME integration_amr_hydro_subcycling COMMAND test_integration_amr_hydro_subcycling)
  cosmosim_mark_runtime_truth_test(integration_amr_hydro_subcycling amr hydro gas integration pending_flux)
  add_executable(test_integration_amr_distributed_remote_patch_boundary tests/integration/test_amr_distributed_remote_patch_boundary.cpp)
  target_link_libraries(test_integration_amr_distributed_remote_patch_boundary PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(integration_amr_distributed_remote_patch_boundary DEPENDS test_integration_amr_distributed_remote_patch_boundary)
  add_test(NAME integration_amr_distributed_remote_patch_boundary COMMAND test_integration_amr_distributed_remote_patch_boundary)
  cosmosim_mark_runtime_truth_test(integration_amr_distributed_remote_patch_boundary amr hydro gas integration reflux serial)
  add_executable(test_integration_amr_hydro_shock_tube tests/integration/test_amr_hydro_shock_tube.cpp)
  target_link_libraries(test_integration_amr_hydro_shock_tube PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(integration_amr_hydro_shock_tube DEPENDS test_integration_amr_hydro_shock_tube)
  add_test(NAME integration_amr_hydro_shock_tube COMMAND test_integration_amr_hydro_shock_tube)
  cosmosim_mark_runtime_truth_test(integration_amr_hydro_shock_tube amr hydro gas integration regression smoke)
  add_executable(test_integration_amr_hydro_sedov tests/integration/test_amr_hydro_sedov.cpp)
  target_link_libraries(test_integration_amr_hydro_sedov PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(integration_amr_hydro_sedov DEPENDS test_integration_amr_hydro_sedov)
  add_test(NAME integration_amr_hydro_sedov COMMAND test_integration_amr_hydro_sedov)
  cosmosim_mark_runtime_truth_test(integration_amr_hydro_sedov amr hydro gas integration regression smoke)
  add_executable(test_integration_amr_synchronization_stress tests/integration/test_amr_synchronization_stress.cpp)
  target_link_libraries(test_integration_amr_synchronization_stress PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_custom_target(integration_amr_synchronization_stress DEPENDS test_integration_amr_synchronization_stress)
  add_test(NAME integration_amr_synchronization_stress COMMAND test_integration_amr_synchronization_stress)
  cosmosim_mark_runtime_truth_test(integration_amr_synchronization_stress amr hydro gas integration regression smoke)

  add_executable(test_integration_simulation_mode_toy_runs tests/integration/test_simulation_mode_toy_runs.cpp)
  target_link_libraries(test_integration_simulation_mode_toy_runs PRIVATE cosmosim_core)
  add_test(NAME integration_simulation_mode_toy_runs COMMAND test_integration_simulation_mode_toy_runs)

  add_executable(test_integration_pm_periodic_mode tests/integration/test_pm_periodic_mode.cpp)
  target_link_libraries(test_integration_pm_periodic_mode PRIVATE cosmosim_gravity)
  add_test(NAME integration_pm_periodic_mode COMMAND test_integration_pm_periodic_mode)
  # Fine-tick cache / refit / uniform-mass regression (2026-10-26), single rank.
  add_executable(test_integration_tree_pm_fine_tick_caches tests/integration/test_tree_pm_fine_tick_caches.cpp)
  target_link_libraries(test_integration_tree_pm_fine_tick_caches PRIVATE cosmosim_gravity)
  add_test(NAME integration_tree_pm_fine_tick_caches COMMAND test_integration_tree_pm_fine_tick_caches)
  cosmosim_append_test_labels(integration_tree_pm_fine_tick_caches tree_pm)
  # In-place r2c/c2r layout regression (2026-10-26): serial modes always,
  # distributed comparisons in the MPI registrations below.
  add_executable(test_integration_pm_in_place_fft_layout tests/integration/test_pm_in_place_fft_layout.cpp)
  target_link_libraries(test_integration_pm_in_place_fft_layout PRIVATE cosmosim_gravity)
  add_test(NAME integration_pm_in_place_fft_layout COMMAND test_integration_pm_in_place_fft_layout)
  cosmosim_append_test_labels(integration_pm_in_place_fft_layout pm)
  if(COSMOSIM_ENABLE_MPI)
    add_test(
      NAME integration_pm_in_place_fft_layout_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_in_place_fft_layout> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_pm_in_place_fft_layout_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_in_place_fft_layout> ${MPIEXEC_POSTFLAGS})
    cosmosim_append_test_labels(integration_pm_in_place_fft_layout_mpi_two_rank mpi distributed pm)
    cosmosim_append_test_labels(integration_pm_in_place_fft_layout_mpi_four_rank mpi distributed pm)
    set_tests_properties(integration_pm_in_place_fft_layout_mpi_two_rank PROPERTIES PROCESSORS 2)
    set_tests_properties(integration_pm_in_place_fft_layout_mpi_four_rank PROPERTIES PROCESSORS 4)
  endif()

  add_executable(test_integration_pm_scale_factor_regression tests/integration/test_pm_scale_factor_regression.cpp)
  target_link_libraries(test_integration_pm_scale_factor_regression PRIVATE cosmosim_gravity)
  add_test(NAME integration_pm_scale_factor_regression COMMAND test_integration_pm_scale_factor_regression)
  if(COSMOSIM_ENABLE_MPI)
    add_test(
      NAME integration_pm_periodic_mode_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_periodic_mode> ${MPIEXEC_POSTFLAGS})
    cosmosim_append_test_labels(integration_pm_periodic_mode_mpi_two_rank mpi distributed pm)
    if(COSMOSIM_ENABLE_FFTW)
      cosmosim_append_test_labels(integration_pm_periodic_mode_mpi_two_rank fftw)
    endif()
    set_tests_properties(integration_pm_periodic_mode_mpi_two_rank PROPERTIES PROCESSORS 2)
    add_test(
      NAME integration_pm_zero_width_slab_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_periodic_mode> ${MPIEXEC_POSTFLAGS})
    cosmosim_append_test_labels(integration_pm_zero_width_slab_mpi_four_rank mpi distributed pm)
    if(COSMOSIM_ENABLE_FFTW)
      cosmosim_append_test_labels(integration_pm_zero_width_slab_mpi_four_rank fftw)
    endif()
    set_tests_properties(integration_pm_zero_width_slab_mpi_four_rank PROPERTIES PROCESSORS 4)
  endif()

  if(COSMOSIM_ENABLE_MPI)
    add_executable(test_integration_mpi_collective_safety
      tests/integration/test_mpi_collective_safety.cpp)
    target_link_libraries(test_integration_mpi_collective_safety PRIVATE cosmosim_parallel)
    add_test(
      NAME integration_mpi_collective_safety_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_mpi_collective_safety> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_mpi_collective_safety_three_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_mpi_collective_safety> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      integration_mpi_collective_safety_two_rank
      integration_mpi_collective_safety_three_rank
      PROPERTIES LABELS "mpi;distributed;correctness;collective_safety")
    set_tests_properties(integration_mpi_collective_safety_two_rank PROPERTIES PROCESSORS 2)
    set_tests_properties(integration_mpi_collective_safety_three_rank PROPERTIES PROCESSORS 3)

    add_executable(test_integration_pm_slab_halo_exchange_mpi tests/integration/test_pm_slab_halo_exchange_mpi.cpp)
    target_link_libraries(test_integration_pm_slab_halo_exchange_mpi PRIVATE cosmosim_parallel)
    add_test(
      NAME integration_pm_slab_halo_exchange_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_slab_halo_exchange_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_pm_slab_halo_exchange_mpi_three_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_slab_halo_exchange_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_pm_slab_halo_exchange_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_slab_halo_exchange_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_pm_slab_halo_exchange_mpi_eight_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_slab_halo_exchange_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_append_test_labels(integration_pm_slab_halo_exchange_mpi_two_rank mpi distributed pm)
    cosmosim_append_test_labels(integration_pm_slab_halo_exchange_mpi_three_rank mpi distributed pm)
    cosmosim_append_test_labels(integration_pm_slab_halo_exchange_mpi_four_rank mpi distributed pm)
    cosmosim_append_test_labels(integration_pm_slab_halo_exchange_mpi_eight_rank mpi distributed pm)
    set_tests_properties(integration_pm_slab_halo_exchange_mpi_two_rank PROPERTIES PROCESSORS 2)
    set_tests_properties(integration_pm_slab_halo_exchange_mpi_three_rank PROPERTIES PROCESSORS 3)
    set_tests_properties(integration_pm_slab_halo_exchange_mpi_four_rank PROPERTIES PROCESSORS 4)
    set_tests_properties(integration_pm_slab_halo_exchange_mpi_eight_rank PROPERTIES PROCESSORS 8)
    # PM routing admission / workload-plan validity (2026-10-26). The test
    # carries its own deadlock watchdog; the ctest TIMEOUT is a second bound.
    add_executable(test_integration_pm_routing_admission_mpi
      tests/integration/test_pm_routing_admission_mpi.cpp)
    target_link_libraries(test_integration_pm_routing_admission_mpi PRIVATE cosmosim_gravity Threads::Threads)
    add_test(
      NAME integration_pm_routing_admission_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_routing_admission_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_pm_routing_admission_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_pm_routing_admission_mpi> ${MPIEXEC_POSTFLAGS})
    # Remote (incoming LET) group walk versus per-target walk (2026-10-26).
    add_executable(test_integration_tree_pm_remote_group_walk_mpi
      tests/integration/test_tree_pm_remote_group_walk_mpi.cpp)
    target_link_libraries(test_integration_tree_pm_remote_group_walk_mpi PRIVATE cosmosim_gravity)
    add_test(
      NAME integration_tree_pm_remote_group_walk_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pm_remote_group_walk_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_tree_pm_remote_group_walk_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pm_remote_group_walk_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_append_test_labels(integration_tree_pm_remote_group_walk_mpi_two_rank mpi distributed tree_pm)
    cosmosim_append_test_labels(integration_tree_pm_remote_group_walk_mpi_four_rank mpi distributed tree_pm)
    set_tests_properties(integration_tree_pm_remote_group_walk_mpi_two_rank PROPERTIES PROCESSORS 2)
    set_tests_properties(integration_tree_pm_remote_group_walk_mpi_four_rank PROPERTIES PROCESSORS 4)
    cosmosim_append_test_labels(integration_pm_routing_admission_mpi_two_rank mpi distributed pm collective_safety)
    cosmosim_append_test_labels(integration_pm_routing_admission_mpi_four_rank mpi distributed pm collective_safety)
    set_tests_properties(integration_pm_routing_admission_mpi_two_rank PROPERTIES PROCESSORS 2 TIMEOUT 600)
    set_tests_properties(integration_pm_routing_admission_mpi_four_rank PROPERTIES PROCESSORS 4 TIMEOUT 600)
    add_executable(test_integration_distributed_sfc_rebalance_mpi
      tests/integration/test_distributed_sfc_rebalance_mpi.cpp)
    target_link_libraries(test_integration_distributed_sfc_rebalance_mpi PRIVATE cosmosim_parallel)
    add_test(
      NAME integration_distributed_sfc_rebalance_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_sfc_rebalance_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_distributed_sfc_rebalance_mpi_three_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_sfc_rebalance_mpi> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_distributed_sfc_rebalance_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_sfc_rebalance_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      integration_distributed_sfc_rebalance_mpi_two_rank
      integration_distributed_sfc_rebalance_mpi_three_rank
      integration_distributed_sfc_rebalance_mpi_four_rank
      PROPERTIES LABELS "mpi;distributed;decomposition;runtime_truth")
    set_tests_properties(integration_distributed_sfc_rebalance_mpi_four_rank PROPERTIES PROCESSORS 4)
  endif()

  if(COSMOSIM_ENABLE_MPI)
    add_executable(test_integration_diagnostics_mpi_global
      tests/integration/test_diagnostics_mpi_global.cpp)
    target_link_libraries(test_integration_diagnostics_mpi_global PRIVATE cosmosim_all)
    foreach(diagnostics_rank_count IN ITEMS 2 3 4)
      add_test(
        NAME integration_diagnostics_mpi_global_${diagnostics_rank_count}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${diagnostics_rank_count} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_diagnostics_mpi_global> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_diagnostics_mpi_global_${diagnostics_rank_count}_rank
        PROPERTIES PROCESSORS ${diagnostics_rank_count} TIMEOUT 60
                   LABELS "mpi;distributed;diagnostics;global_science;runtime_truth;p0")
    endforeach()
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_snapshot_set_mpi
      tests/integration/test_snapshot_set_mpi.cpp)
    target_link_libraries(test_integration_snapshot_set_mpi PRIVATE cosmosim_all)
    foreach(snapshot_rank_count IN ITEMS 2 3 4 8)
      add_test(
        NAME integration_snapshot_set_mpi_${snapshot_rank_count}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${snapshot_rank_count} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_snapshot_set_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_snapshot_set_mpi_${snapshot_rank_count}_rank
        PROPERTIES PROCESSORS ${snapshot_rank_count} TIMEOUT 90
                   LABELS "mpi;hdf5;distributed;snapshot;archive;runtime_truth;p0")
      if(COSMOSIM_HDF5_PARALLEL)
        cosmosim_append_test_labels(
          integration_snapshot_set_mpi_${snapshot_rank_count}_rank parallel_hdf5 production_single_file)
      else()
        cosmosim_append_test_labels(
          integration_snapshot_set_mpi_${snapshot_rank_count}_rank legacy_sharded_compatibility)
      endif()
    endforeach()

    # Pass 18C3 (R18-07/08, M16-08/09): production collective Parallel-HDF5
    # science-snapshot writer protocol (preflight, per-operation votes,
    # one-rank fault matrix with same-runtime retry, file-global metrics,
    # adaptive staging, typed divergence). Parallel-HDF5 builds only.
    if(COSMOSIM_HDF5_PARALLEL)
      add_executable(test_integration_snapshot_collective_protocol_mpi
        tests/integration/test_snapshot_collective_protocol_mpi.cpp)
      target_include_directories(test_integration_snapshot_collective_protocol_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
      target_link_libraries(test_integration_snapshot_collective_protocol_mpi PRIVATE cosmosim_all)
      foreach(chui_snap_np IN ITEMS 1 2 4)
        add_test(
          NAME integration_snapshot_collective_protocol_mpi_np${chui_snap_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_snap_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_snapshot_collective_protocol_mpi> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_snapshot_collective_protocol_mpi_np${chui_snap_np}
          PROPERTIES PROCESSORS ${chui_snap_np} TIMEOUT 180
                     LABELS "mpi;hdf5;parallel_hdf5;snapshot;io;integration")
      endforeach()
    endif()

    add_executable(test_integration_ic_memory_admission_mpi
      tests/integration/test_ic_memory_admission_mpi.cpp)
    target_link_libraries(test_integration_ic_memory_admission_mpi PRIVATE cosmosim_all)
    target_compile_options(test_integration_ic_memory_admission_mpi PRIVATE -UNDEBUG)
    foreach(rank_count IN ITEMS 1 2 4)
      add_test(NAME integration_ic_memory_admission_mpi_np${rank_count}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_ic_memory_admission_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_ic_memory_admission_mpi_np${rank_count}
        PROPERTIES PROCESSORS ${rank_count} TIMEOUT 90 LABELS "mpi;hdf5;distributed;ic;memory")
    endforeach()

    add_executable(test_integration_restart_write_memory_admission tests/integration/test_restart_write_memory_admission.cpp)
target_link_libraries(test_integration_restart_write_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_restart_write_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_restart_write_memory_admission COMMAND test_integration_restart_write_memory_admission)
set_tests_properties(integration_restart_write_memory_admission PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_snapshot_readback_memory_admission tests/integration/test_snapshot_readback_memory_admission.cpp)
target_link_libraries(test_integration_snapshot_readback_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_snapshot_readback_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_snapshot_readback_memory_admission COMMAND test_integration_snapshot_readback_memory_admission)
set_tests_properties(integration_snapshot_readback_memory_admission PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_memory_safety_reserve tests/integration/test_memory_safety_reserve.cpp)
target_link_libraries(test_integration_memory_safety_reserve PRIVATE cosmosim_all)
target_compile_options(test_integration_memory_safety_reserve PRIVATE -UNDEBUG)
add_test(NAME integration_memory_safety_reserve COMMAND test_integration_memory_safety_reserve)
set_tests_properties(integration_memory_safety_reserve PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_population_record_admission tests/integration/test_population_record_admission.cpp)
target_link_libraries(test_integration_population_record_admission PRIVATE cosmosim_all)
target_include_directories(test_integration_population_record_admission PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_options(test_integration_population_record_admission PRIVATE -UNDEBUG)
add_test(NAME integration_population_record_admission COMMAND test_integration_population_record_admission)
set_tests_properties(integration_population_record_admission PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_isolated_pm_memory_estimate tests/integration/test_isolated_pm_memory_estimate.cpp)
target_link_libraries(test_integration_isolated_pm_memory_estimate PRIVATE cosmosim_all)
target_compile_options(test_integration_isolated_pm_memory_estimate PRIVATE -UNDEBUG)
add_test(NAME integration_isolated_pm_memory_estimate COMMAND test_integration_isolated_pm_memory_estimate)
set_tests_properties(integration_isolated_pm_memory_estimate PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_isolated_gravity_memory_admission tests/integration/test_isolated_gravity_memory_admission.cpp)
target_link_libraries(test_integration_isolated_gravity_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_isolated_gravity_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_isolated_gravity_memory_admission COMMAND test_integration_isolated_gravity_memory_admission)
set_tests_properties(integration_isolated_gravity_memory_admission PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_tree_node_memory_admission tests/integration/test_tree_node_memory_admission.cpp)
target_link_libraries(test_integration_tree_node_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_tree_node_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_tree_node_memory_admission COMMAND test_integration_tree_node_memory_admission)
set_tests_properties(integration_tree_node_memory_admission PROPERTIES TIMEOUT 300 LABELS "integration;memory")

    add_executable(test_integration_timestep_memory_admission tests/integration/test_timestep_memory_admission.cpp)
target_link_libraries(test_integration_timestep_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_timestep_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_timestep_memory_admission COMMAND test_integration_timestep_memory_admission)
set_tests_properties(integration_timestep_memory_admission PROPERTIES TIMEOUT 300 LABELS "integration;memory")

add_executable(test_integration_root_patch_memory_admission tests/integration/test_root_patch_memory_admission.cpp)
target_link_libraries(test_integration_root_patch_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_root_patch_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_root_patch_memory_admission COMMAND test_integration_root_patch_memory_admission)
set_tests_properties(integration_root_patch_memory_admission PROPERTIES TIMEOUT 90 LABELS "integration;memory")

add_executable(test_integration_startup_memory_admission tests/integration/test_startup_memory_admission.cpp)
target_link_libraries(test_integration_startup_memory_admission PRIVATE cosmosim_all)
target_compile_options(test_integration_startup_memory_admission PRIVATE -UNDEBUG)
add_test(NAME integration_startup_memory_admission COMMAND test_integration_startup_memory_admission)
set_tests_properties(integration_startup_memory_admission PROPERTIES TIMEOUT 90 LABELS "integration;memory")

add_executable(test_integration_distributed_ic_reader_mpi
      tests/integration/test_distributed_ic_reader_mpi.cpp)
    target_link_libraries(test_integration_distributed_ic_reader_mpi PRIVATE cosmosim_all)
    foreach(rank_count IN ITEMS 1 2 3 4 8)
      add_test(
        NAME integration_distributed_ic_reader_mpi_${rank_count}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_ic_reader_mpi> normal ${MPIEXEC_POSTFLAGS})
      set_tests_properties(integration_distributed_ic_reader_mpi_${rank_count}_rank
        PROPERTIES PROCESSORS ${rank_count} TIMEOUT 60
                   LABELS "mpi;hdf5;distributed;ic;mixed_species;runtime_truth")
    endforeach()
    foreach(acceptance_mode IN ITEMS
        canonical
        zero_ids
        shuffled_zero_ids
        zero_ids_equivalence
        manifest
        canonical_manifest
        alternate
        type_policy
        multi_round_audit)
      foreach(rank_count IN ITEMS 1 2 3 4 8)
        add_test(
          NAME integration_distributed_ic_reader_${acceptance_mode}_mpi_${rank_count}_rank
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_distributed_ic_reader_mpi>
                  ${acceptance_mode} ${MPIEXEC_POSTFLAGS})
        set_tests_properties(
          integration_distributed_ic_reader_${acceptance_mode}_mpi_${rank_count}_rank
          PROPERTIES PROCESSORS ${rank_count} TIMEOUT 90
                     LABELS "mpi;hdf5;distributed;ic;equivalence;runtime_truth")
      endforeach()
    endforeach()
    foreach(manifest_failure_mode IN ITEMS
        canonical_manifest_tampered_sidecar
        canonical_manifest_missing_marker
        canonical_manifest_bad_digest
        canonical_manifest_source_hash_mismatch
        canonical_manifest_source_path_mismatch
        canonical_manifest_bridge_dialect
        bridge_manifest_canonical_dialect
        invalid_manifest)
      add_test(
        NAME integration_distributed_ic_reader_${manifest_failure_mode}_mpi_two_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_ic_reader_mpi>
                ${manifest_failure_mode} ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_distributed_ic_reader_${manifest_failure_mode}_mpi_two_rank
        PROPERTIES PROCESSORS 2 TIMEOUT 30
                   LABELS "mpi;hdf5;distributed;ic;manifest;malformed;runtime_truth")
    endforeach()

    foreach(rank_count IN ITEMS 2 4 8)
      add_test(
        NAME integration_distributed_ic_reader_scaling_mpi_${rank_count}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${rank_count} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_ic_reader_mpi> scaling ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_distributed_ic_reader_scaling_mpi_${rank_count}_rank
        PROPERTIES PROCESSORS ${rank_count} TIMEOUT 90
                   LABELS "mpi;hdf5;distributed;ic;scaling;memory;runtime_truth")
    endforeach()
    add_test(
      NAME integration_distributed_ic_reader_zero_id_overflow_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_ic_reader_mpi> zero_id_overflow ${MPIEXEC_POSTFLAGS})
    set_tests_properties(integration_distributed_ic_reader_zero_id_overflow_mpi_two_rank
      PROPERTIES PROCESSORS 2 TIMEOUT 60
                 LABELS "mpi;hdf5;distributed;ic;zero_ids;overflow;malformed;runtime_truth")

    add_test(
      NAME integration_distributed_ic_reader_duplicate_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_ic_reader_mpi> duplicate ${MPIEXEC_POSTFLAGS})
    set_tests_properties(integration_distributed_ic_reader_duplicate_mpi_two_rank
      PROPERTIES PROCESSORS 2 TIMEOUT 60
                 LABELS "mpi;hdf5;distributed;ic;malformed;runtime_truth")
    foreach(route_case IN ITEMS route_loss route_duplicate)
      add_test(
        NAME integration_distributed_ic_reader_${route_case}_mpi_two_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_ic_reader_mpi>
                ${route_case} ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_distributed_ic_reader_${route_case}_mpi_two_rank
        PROPERTIES PROCESSORS 2 TIMEOUT 30
                   LABELS "mpi;hdf5;distributed;ic;reconciliation;malformed;runtime_truth")
    endforeach()
    foreach(fault_phase IN ITEMS
        manifest_digest
        reader_session_creation
        owner_serialization
        serialization_accounting
        send_layout
        post_exchange_accounting
        payload_validation
        deserialization
        source_final_reconciliation
        source_final_accounting
        global_id_audit_accounting
        exact_audit_capacity_accounting
        duplicate_audit_capacity_accounting
        audit_path_storage_accounting
        audit_peak_staging_accounting
        sidecar_append
        source_identity_revalidation
        final_state)
      add_test(
        NAME integration_distributed_ic_reader_fault_${fault_phase}_mpi_two_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_distributed_ic_reader_mpi>
                fault_${fault_phase} ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_distributed_ic_reader_fault_${fault_phase}_mpi_two_rank
        PROPERTIES PROCESSORS 2 TIMEOUT 30
                   LABELS "mpi;hdf5;distributed;ic;fault_injection;malformed;runtime_truth")
    endforeach()
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_reference_workflow_distributed_amr_mpi
      tests/integration/test_reference_workflow_distributed_amr_mpi.cpp)
    target_link_libraries(test_integration_reference_workflow_distributed_amr_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_reference_workflow_distributed_amr_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_reference_workflow_distributed_amr_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_mark_runtime_truth_test(
      integration_reference_workflow_distributed_amr_mpi_two_rank
      mpi hdf5 distributed amr hydro gas workflow directed_exchange reflux integration)
  endif()

  if(COSMOSIM_ENABLE_MPI)
    # Patch 53 (P0-52-01): directed AMR exchange fault injection. The TIMEOUT
    # is the deadlock oracle; every scenario must reach a collective verdict.
    add_executable(test_integration_directed_amr_exchange_fault_injection_mpi
      tests/integration/test_directed_amr_exchange_fault_injection_mpi.cpp)
    target_link_libraries(test_integration_directed_amr_exchange_fault_injection_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_directed_amr_exchange_fault_injection_mpi_three_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_directed_amr_exchange_fault_injection_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      integration_directed_amr_exchange_fault_injection_mpi_three_rank
      PROPERTIES PROCESSORS 3 TIMEOUT 60
                 LABELS "mpi;distributed;amr;directed_exchange;fault_injection")
  endif()

  if(COSMOSIM_ENABLE_MPI)
    # Stabilization II (WP05): TreePM all-particle scratch collective boundary.
    # The TIMEOUT is the deadlock oracle; every scenario must reach a
    # collective verdict at 2, 4 and 8 ranks.
    add_executable(test_integration_gravity_scratch_admission_fault_injection_mpi
      tests/integration/test_gravity_scratch_admission_fault_injection_mpi.cpp)
    target_include_directories(test_integration_gravity_scratch_admission_fault_injection_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_gravity_scratch_admission_fault_injection_mpi PRIVATE cosmosim_all)
    foreach(gravity_scratch_ranks IN ITEMS 2 4 8)
      add_test(
        NAME integration_gravity_scratch_admission_fault_injection_mpi_${gravity_scratch_ranks}_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${gravity_scratch_ranks} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_integration_gravity_scratch_admission_fault_injection_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_gravity_scratch_admission_fault_injection_mpi_${gravity_scratch_ranks}_rank
        PROPERTIES PROCESSORS ${gravity_scratch_ranks} TIMEOUT 120
                   LABELS "mpi;distributed;gravity;treepm;fault_injection")
    endforeach()
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_distributed_gas_cell_migration_mpi
      tests/integration/test_distributed_gas_cell_migration_mpi.cpp)
    target_link_libraries(test_integration_distributed_gas_cell_migration_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_distributed_gas_cell_migration_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_gas_cell_migration_mpi> ${MPIEXEC_POSTFLAGS})
    cosmosim_mark_runtime_truth_test(integration_distributed_gas_cell_migration_mpi_two_rank mpi hdf5 gas migration restart integration)
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_distributed_amr_patch_migration_mpi
      tests/integration/test_distributed_amr_patch_migration_mpi.cpp)
    target_include_directories(
      test_integration_distributed_amr_patch_migration_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test_integration_distributed_amr_patch_migration_mpi PRIVATE cosmosim_all)
    add_test(
      NAME integration_distributed_amr_patch_migration_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_distributed_amr_patch_migration_mpi> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      integration_distributed_amr_patch_migration_mpi_two_rank
      PROPERTIES PROCESSORS 2 TIMEOUT 90)
    cosmosim_mark_runtime_truth_test(
      integration_distributed_amr_patch_migration_mpi_two_rank
      mpi hdf5 distributed amr hydro gas migration restart reflux temporal_history integration)
  endif()

  if(COSMOSIM_ENABLE_CUDA)
    add_executable(test_integration_pm_cuda_smoke tests/integration/test_pm_cuda_smoke.cpp)
    target_link_libraries(test_integration_pm_cuda_smoke PRIVATE cosmosim_gravity)
    add_test(NAME integration_pm_cuda_smoke COMMAND test_integration_pm_cuda_smoke)
  endif()


  if(COSMOSIM_ENABLE_HDF5)
    add_executable(cosmosim_convert_ic tools/convert_ic.cpp)
    target_include_directories(
      cosmosim_convert_ic PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(cosmosim_convert_ic PRIVATE cosmosim_io)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      add_test(
        NAME integration_convert_ic
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/integration/io/test_convert_ic.py
                $<TARGET_FILE:cosmosim_convert_ic>)
      set_tests_properties(integration_convert_ic PROPERTIES
        SKIP_RETURN_CODE 77 LABELS "integration;hdf5;ic;converter;runtime_truth")
    endif()
  endif()

  if(COSMOSIM_ENABLE_HDF5)
    add_executable(test_integration_initial_condition_manifest_runtime
      tests/integration/test_initial_condition_manifest_runtime.cpp)
    target_include_directories(
      test_integration_initial_condition_manifest_runtime
      PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(
      test_integration_initial_condition_manifest_runtime PRIVATE cosmosim_all)
    add_test(
      NAME integration_initial_condition_manifest_runtime
      COMMAND test_integration_initial_condition_manifest_runtime)
    cosmosim_mark_runtime_truth_test(
      integration_initial_condition_manifest_runtime
      integration hdf5 ic manifest runtime_truth)
    if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_FFTW)
      # A9: the neutrino run (stop/resume, rejected step) on several ranks.
      foreach(chui_nu_np IN ITEMS 2 4)
        add_test(
          NAME integration_neutrino_particles_runtime_mpi_np${chui_nu_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${chui_nu_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_initial_condition_manifest_runtime> ${MPIEXEC_POSTFLAGS})
        cosmosim_mark_runtime_truth_test(
          integration_neutrino_particles_runtime_mpi_np${chui_nu_np}
          integration hdf5 mpi distributed)
      endforeach()
    endif()

    # One external IC at h != 1 and a != 1, run with length_unit = mpc and kpc.
    add_executable(test_integration_unit_frame_invariance
      tests/integration/test_unit_frame_invariance.cpp)
    target_link_libraries(test_integration_unit_frame_invariance PRIVATE cosmosim_all)
    foreach(unit_frame_variant IN ITEMS conventions dmo gas star_formation radiation zoom isolated)
      add_test(
        NAME integration_unit_frame_invariance_${unit_frame_variant}
        COMMAND test_integration_unit_frame_invariance ${unit_frame_variant})
      cosmosim_mark_runtime_truth_test(
        integration_unit_frame_invariance_${unit_frame_variant}
        integration hdf5 ic units restart snapshot reproducibility)
    endforeach()
    if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_FFTW)
      foreach(unit_frame_variant IN ITEMS dmo gas)
        add_test(
          NAME integration_unit_frame_invariance_${unit_frame_variant}_mpi_two_rank
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_integration_unit_frame_invariance>
                  ${unit_frame_variant} ${MPIEXEC_POSTFLAGS})
        cosmosim_mark_runtime_truth_test(
          integration_unit_frame_invariance_${unit_frame_variant}_mpi_two_rank
          integration mpi hdf5 ic units restart snapshot reproducibility)
        set_tests_properties(
          integration_unit_frame_invariance_${unit_frame_variant}_mpi_two_rank PROPERTIES PROCESSORS 2)
      endforeach()
    endif()
  endif()

  add_executable(test_unit_transactional_file tests/unit/test_transactional_file.cpp)
  target_include_directories(test_unit_transactional_file PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_transactional_file PRIVATE cosmosim_io)
  add_test(NAME unit_transactional_file COMMAND test_unit_transactional_file)
  cosmosim_mark_runtime_truth_test(unit_transactional_file io transaction durability)

  add_executable(test_unit_ic_reader tests/unit/test_ic_reader.cpp)
  target_include_directories(
    test_unit_ic_reader PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_ic_reader PRIVATE cosmosim_io)
  add_test(NAME unit_ic_reader COMMAND test_unit_ic_reader)

  add_executable(test_unit_ic_record_codec tests/unit/test_ic_record_codec.cpp)
  target_include_directories(
    test_unit_ic_record_codec PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_ic_record_codec PRIVATE cosmosim_io)
  add_test(NAME unit_ic_record_codec COMMAND test_unit_ic_record_codec)

  add_executable(test_unit_snapshot_hdf5_schema tests/unit/test_snapshot_hdf5_schema.cpp)
  target_link_libraries(test_unit_snapshot_hdf5_schema PRIVATE cosmosim_io)
  add_test(NAME unit_snapshot_hdf5_schema COMMAND test_unit_snapshot_hdf5_schema)
  cosmosim_mark_runtime_truth_test(unit_snapshot_hdf5_schema snapshot)


  add_executable(test_unit_restart_checkpoint_schema tests/unit/test_restart_checkpoint_schema.cpp)
  target_link_libraries(test_unit_restart_checkpoint_schema PRIVATE cosmosim_io)
  add_test(NAME unit_restart_checkpoint_schema COMMAND test_unit_restart_checkpoint_schema)
  cosmosim_mark_runtime_truth_test(unit_restart_checkpoint_schema restart provenance)

  add_executable(test_unit_tree_pm_split_kernel tests/unit/test_tree_pm_split_kernel.cpp)
  target_include_directories(test_unit_tree_pm_split_kernel PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(test_unit_tree_pm_split_kernel PRIVATE cosmosim_gravity)
  add_test(NAME unit_tree_pm_split_kernel COMMAND test_unit_tree_pm_split_kernel)

  add_executable(test_integration_tree_pm_coupling_periodic tests/integration/test_tree_pm_coupling_periodic.cpp)
  target_link_libraries(test_integration_tree_pm_coupling_periodic PRIVATE cosmosim_gravity)
  add_test(NAME integration_tree_pm_coupling_periodic COMMAND test_integration_tree_pm_coupling_periodic)
  if(COSMOSIM_ENABLE_MPI)
    add_test(
      NAME integration_tree_pm_coupling_periodic_mpi_two_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pm_coupling_periodic> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_tree_pm_coupling_periodic_mpi_three_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pm_coupling_periodic> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_tree_pm_coupling_periodic_mpi_four_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pm_coupling_periodic> ${MPIEXEC_POSTFLAGS})
    add_test(
      NAME integration_tree_pm_coupling_periodic_mpi_eight_rank
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_integration_tree_pm_coupling_periodic> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(
      integration_tree_pm_coupling_periodic_mpi_two_rank
      integration_tree_pm_coupling_periodic_mpi_three_rank
      integration_tree_pm_coupling_periodic_mpi_four_rank
      integration_tree_pm_coupling_periodic_mpi_eight_rank
      PROPERTIES LABELS "mpi;distributed;treepm;pm")
    if(COSMOSIM_ENABLE_FFTW)
      foreach(cosmosim_treepm_mpi_test IN ITEMS
          integration_tree_pm_coupling_periodic_mpi_two_rank
          integration_tree_pm_coupling_periodic_mpi_three_rank
          integration_tree_pm_coupling_periodic_mpi_four_rank
          integration_tree_pm_coupling_periodic_mpi_eight_rank)
        cosmosim_append_test_labels(${cosmosim_treepm_mpi_test} fftw)
      endforeach()
    endif()
    set_tests_properties(integration_tree_pm_coupling_periodic_mpi_two_rank PROPERTIES PROCESSORS 2)
    set_tests_properties(integration_tree_pm_coupling_periodic_mpi_three_rank PROPERTIES PROCESSORS 3)
    set_tests_properties(integration_tree_pm_coupling_periodic_mpi_four_rank PROPERTIES PROCESSORS 4)
    set_tests_properties(integration_tree_pm_coupling_periodic_mpi_eight_rank PROPERTIES PROCESSORS 8)
  endif()


  add_executable(test_integration_ic_generated_pipeline tests/integration/test_ic_generated_pipeline.cpp)
  target_link_libraries(test_integration_ic_generated_pipeline PRIVATE cosmosim_all)
  add_test(NAME integration_ic_generated_pipeline COMMAND test_integration_ic_generated_pipeline)

  if(COSMOSIM_ENABLE_HDF5)
  add_executable(test_integration_snapshot_hdf5_roundtrip tests/integration/test_snapshot_hdf5_roundtrip.cpp)
  target_link_libraries(test_integration_snapshot_hdf5_roundtrip PRIVATE cosmosim_all)
  add_test(NAME integration_snapshot_hdf5_roundtrip COMMAND test_integration_snapshot_hdf5_roundtrip)
  # CHUI Part 3 Checkpoint G (NOT RUN — USER-RESERVED).
  add_executable(test_integration_chui_part3_science_snapshot tests/integration/test_chui_part3_science_snapshot.cpp)
  target_link_libraries(test_integration_chui_part3_science_snapshot PRIVATE cosmosim_all)
  add_test(NAME integration_chui_part3_science_snapshot COMMAND test_integration_chui_part3_science_snapshot)
  set_tests_properties(integration_chui_part3_science_snapshot PROPERTIES SKIP_RETURN_CODE 77 LABELS "chui_part3;snapshot;hdf5")
  cosmosim_mark_runtime_truth_test(integration_snapshot_hdf5_roundtrip snapshot sidecar)
  endif()
  add_executable(test_integration_tracer_advection tests/integration/test_tracer_advection.cpp)
  target_link_libraries(test_integration_tracer_advection PRIVATE cosmosim_all)
  add_test(NAME integration_tracer_advection COMMAND test_integration_tracer_advection)


  if(COSMOSIM_ENABLE_HDF5)
  add_executable(test_integration_restart_checkpoint_roundtrip tests/integration/test_restart_checkpoint_roundtrip.cpp)
  target_link_libraries(test_integration_restart_checkpoint_roundtrip PRIVATE cosmosim_all)
  add_test(NAME integration_restart_checkpoint_roundtrip COMMAND test_integration_restart_checkpoint_roundtrip)
  cosmosim_mark_runtime_truth_test(integration_restart_checkpoint_roundtrip restart provenance gas sidecar scheduler)
  # Pass 04 (M03-15): carries the v26 MHD restart cases (incl. empty-rank v26).
  cosmosim_append_test_labels(integration_restart_checkpoint_roundtrip mhd)

  add_executable(test_integration_restart_equivalence_harness tests/integration/test_restart_equivalence_harness.cpp)
  target_link_libraries(test_integration_restart_equivalence_harness PRIVATE cosmosim_all)
  add_test(NAME integration_restart_equivalence_harness COMMAND test_integration_restart_equivalence_harness)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_harness restart scheduler output stochastic equivalence integration)

  foreach(stage8_case IN ITEMS dm_only treepm hydro_toy multirate_bins output_enabled stochastic_sources amr_hydro amr_flux_registers)
    add_executable(
      test_integration_restart_equivalence_${stage8_case}
      tests/integration/test_restart_equivalence_${stage8_case}.cpp)
    target_link_libraries(test_integration_restart_equivalence_${stage8_case} PRIVATE cosmosim_all)
    add_test(
      NAME integration_restart_equivalence_${stage8_case}
      COMMAND test_integration_restart_equivalence_${stage8_case})
  endforeach()
  target_include_directories(
    test_integration_restart_equivalence_dm_only PRIVATE ${PROJECT_SOURCE_DIR}/src)
  add_custom_target(integration_restart_equivalence_amr_hydro DEPENDS test_integration_restart_equivalence_amr_hydro)
  add_custom_target(integration_restart_equivalence_amr_flux_registers DEPENDS test_integration_restart_equivalence_amr_flux_registers)
  add_executable(
    test_integration_restart_equivalence_amr_temporal_ghosts
    tests/integration/test_restart_equivalence_amr_temporal_ghosts.cpp)
  target_link_libraries(test_integration_restart_equivalence_amr_temporal_ghosts PRIVATE cosmosim_all)
  add_custom_target(
    integration_restart_equivalence_amr_temporal_ghosts
    DEPENDS test_integration_restart_equivalence_amr_temporal_ghosts)
  add_test(
    NAME integration_restart_equivalence_amr_temporal_ghosts
    COMMAND test_integration_restart_equivalence_amr_temporal_ghosts)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_dm_only restart scheduler equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_treepm restart scheduler treepm pm equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_hydro_toy restart scheduler hydro gas equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_multirate_bins restart scheduler multirate equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_output_enabled restart scheduler output equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_stochastic_sources restart scheduler stochastic source_terms equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_amr_hydro restart scheduler hydro gas amr equivalence integration)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_amr_flux_registers restart scheduler hydro gas amr equivalence integration pending_flux)
  cosmosim_mark_runtime_truth_test(integration_restart_equivalence_amr_temporal_ghosts restart scheduler hydro gas amr equivalence integration pending_flux temporal_ghost)

  endif()
  add_executable(test_integration_tree_gravity_vs_direct tests/integration/test_tree_gravity_vs_direct.cpp)
  target_link_libraries(test_integration_tree_gravity_vs_direct PRIVATE cosmosim_gravity)
  target_include_directories(test_integration_tree_gravity_vs_direct PRIVATE tests/support)
  add_test(NAME integration_tree_gravity_vs_direct COMMAND test_integration_tree_gravity_vs_direct)
  add_executable(test_integration_config_examples tests/integration/test_config_examples.cpp)
  target_link_libraries(test_integration_config_examples PRIVATE cosmosim_all)
  target_compile_definitions(test_integration_config_examples PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME integration_config_examples COMMAND test_integration_config_examples)
  add_test(
    NAME integration_config_alias_consistency
    COMMAND ${CMAKE_COMMAND}
      -DCOSMOSIM_SOURCE_DIR=${PROJECT_SOURCE_DIR}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_config_aliases.cmake)
  add_executable(test_integration_provenance_roundtrip tests/integration/test_provenance_roundtrip.cpp)
  target_link_libraries(test_integration_provenance_roundtrip PRIVATE cosmosim_core)
  add_test(NAME integration_provenance_roundtrip COMMAND test_integration_provenance_roundtrip)
  cosmosim_mark_runtime_truth_test(integration_provenance_roundtrip provenance)

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_feature_summary.cmake.in"
    "${CMAKE_BINARY_DIR}/test_feature_summary.cmake"
    @ONLY)
  add_test(NAME integration_feature_summary
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_feature_summary.cmake")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_toolchain_path_checks.cmake.in"
    "${CMAKE_BINARY_DIR}/test_toolchain_path_checks.cmake"
    @ONLY)
  add_test(NAME integration_toolchain_path_checks
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_toolchain_path_checks.cmake")
  set_tests_properties(integration_toolchain_path_checks PROPERTIES LABELS "integration;cmake;toolchain")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_installed_package_consumer.cmake.in"
    "${CMAKE_BINARY_DIR}/test_installed_package_consumer.cmake"
    @ONLY)
  add_test(NAME integration_installed_package_consumer
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_installed_package_consumer.cmake")
  set_tests_properties(integration_installed_package_consumer PROPERTIES
    LABELS "integration;install;package;consumer" RUN_SERIAL TRUE TIMEOUT 300)

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_configure_presets.cmake.in"
    "${CMAKE_BINARY_DIR}/test_configure_presets.cmake"
    @ONLY)
  add_test(NAME integration_configure_presets
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_configure_presets.cmake")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_docs_scaffold.cmake.in"
    "${CMAKE_BINARY_DIR}/test_docs_scaffold.cmake"
    @ONLY)
  add_test(NAME integration_docs_scaffold
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_docs_scaffold.cmake")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_core_dependency_direction.cmake.in"
    "${CMAKE_BINARY_DIR}/test_core_dependency_direction.cmake"
    @ONLY)
  add_test(NAME integration_core_dependency_direction
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_core_dependency_direction.cmake")
  # Both reconfigure this build tree; concurrent runs corrupt each other's try_compile probes.
  set_tests_properties(integration_configure_presets integration_core_dependency_direction
    PROPERTIES RESOURCE_LOCK cosmosim_build_tree_configure)

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_ic_decomposition_structure.cmake.in"
    "${CMAKE_BINARY_DIR}/test_ic_decomposition_structure.cmake"
    @ONLY)
  add_test(NAME integration_ic_decomposition_structure
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_ic_decomposition_structure.cmake")
  set_tests_properties(integration_ic_decomposition_structure
    PROPERTIES LABELS "architecture;contract;ic")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_decomposition_structure.cmake.in"
    "${CMAKE_BINARY_DIR}/test_runtime_decomposition_structure.cmake"
    @ONLY)
  add_test(NAME integration_runtime_decomposition_structure
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_decomposition_structure.cmake")
  set_tests_properties(
    integration_runtime_decomposition_structure
    PROPERTIES LABELS "architecture;contract;workflow;runtime_registry")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_resource_capability_compile.cmake.in"
    "${CMAKE_BINARY_DIR}/test_runtime_resource_capability_compile.cmake"
    @ONLY)
  add_test(NAME integration_runtime_resource_capability_compile
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_resource_capability_compile.cmake")
  set_tests_properties(
    integration_runtime_resource_capability_compile
    PROPERTIES LABELS "architecture;contract;compile_only;workflow;runtime_registry")

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_release_readiness_artifacts.cmake.in"
    "${CMAKE_BINARY_DIR}/test_release_readiness_artifacts.cmake"
    @ONLY)
  add_test(NAME integration_release_readiness_artifacts
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_release_readiness_artifacts.cmake")

  if(UNIX)
    add_test(NAME integration_source_package_completeness
             COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ci/test_source_package_completeness.sh")
    set_tests_properties(integration_source_package_completeness PROPERTIES
      LABELS "integration;release;packaging;source_distribution"
      RUN_SERIAL TRUE
      TIMEOUT 1800)
  endif()

  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_truth_ctest_labels.cmake.in"
    "${CMAKE_BINARY_DIR}/test_runtime_truth_ctest_labels.cmake"
    @ONLY)
  add_test(NAME integration_runtime_truth_ctest_labels
           COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_truth_ctest_labels.cmake")
  cosmosim_mark_runtime_truth_test(integration_runtime_truth_ctest_labels ci labels)

  set(cosmosim_stage1_runtime_truth_targets
      test_unit_simulation_state
      test_unit_gas_cell_identity_invariants
      test_unit_hot_cold_sidecar_layout
      test_integration_reorder_compaction_sidecars
      test_integration_species_migration_invariants
      test_integration_gas_cell_identity_migration
      test_integration_transform_fuzz_invariants
      test_integration_softening_ownership_invariants
      test_integration_hierarchical_time_bins
      test_integration_hierarchical_timestep_regression
      test_integration_parallel_two_rank_restart
      test_unit_snapshot_hdf5_schema
      test_unit_restart_checkpoint_schema
      test_integration_provenance_roundtrip)
  if(COSMOSIM_ENABLE_HDF5)
    list(APPEND cosmosim_stage1_runtime_truth_targets
      test_integration_snapshot_hdf5_roundtrip
      test_integration_restart_checkpoint_roundtrip
      test_integration_restart_equivalence_harness
      test_integration_restart_equivalence_dm_only
      test_integration_restart_equivalence_treepm
      test_integration_restart_equivalence_hydro_toy
      test_integration_restart_equivalence_multirate_bins
      test_integration_restart_equivalence_output_enabled
      test_integration_restart_equivalence_stochastic_sources
      test_integration_restart_equivalence_amr_hydro
      test_integration_restart_equivalence_amr_flux_registers
      test_integration_restart_equivalence_amr_temporal_ghosts
      test_integration_reference_workflow_hydro_row_order
      test_integration_restart_equivalence_reference_workflow_hydro)
  endif()
  add_custom_target(stage1_runtime_truth_targets DEPENDS ${cosmosim_stage1_runtime_truth_targets})


  if(COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW)
    add_executable(test_integration_hierarchical_treepm_workflow tests/integration/test_hierarchical_treepm_workflow.cpp)
    target_link_libraries(test_integration_hierarchical_treepm_workflow PRIVATE cosmosim_all)
    add_test(NAME integration_hierarchical_treepm_workflow COMMAND test_integration_hierarchical_treepm_workflow)
    cosmosim_mark_runtime_truth_test(integration_hierarchical_treepm_workflow scheduler restart treepm equivalence integration)
    if(COSMOSIM_ENABLE_MPI AND COSMOSIM_HDF5_PARALLEL)
      foreach(hierarchical_ranks IN ITEMS 2 4)
        add_test(NAME integration_hierarchical_treepm_workflow_np${hierarchical_ranks}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${hierarchical_ranks}
                  ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_integration_hierarchical_treepm_workflow> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_hierarchical_treepm_workflow_np${hierarchical_ranks}
          PROPERTIES LABELS "integration;mpi;scheduler;treepm;restart;equivalence"
          PROCESSORS ${hierarchical_ranks})
      endforeach()
    endif()
  endif()

  # This smoke exercises the production TreePM runtime path.  Keep it out of
  # HDF5-only builds, where the runtime correctly refuses to substitute the
  # diagnostic naive-DFT backend for FFTW.
  if(COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW)
    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_app_smoke.cmake.in"
      "${CMAKE_BINARY_DIR}/test_runtime_app_smoke.cmake"
      @ONLY)
    add_test(NAME integration_runtime_app_smoke
             COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_app_smoke.cmake")
  endif()

  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW AND COSMOSIM_HDF5_PARALLEL)
    foreach(cosmosim_mpi_snapshot_smoke_ranks IN ITEMS 2 3)
      set(COSMOSIM_MPI_SNAPSHOT_SMOKE_RANKS ${cosmosim_mpi_snapshot_smoke_ranks})
      configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_app_mpi_snapshot_smoke.cmake.in"
        "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_snapshot_smoke_${cosmosim_mpi_snapshot_smoke_ranks}.cmake"
        @ONLY)
      add_test(
        NAME integration_runtime_app_mpi_snapshot_smoke_${cosmosim_mpi_snapshot_smoke_ranks}_rank
        COMMAND ${CMAKE_COMMAND} -P
                "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_snapshot_smoke_${cosmosim_mpi_snapshot_smoke_ranks}.cmake")
      set_tests_properties(
        integration_runtime_app_mpi_snapshot_smoke_${cosmosim_mpi_snapshot_smoke_ranks}_rank
        PROPERTIES PROCESSORS ${cosmosim_mpi_snapshot_smoke_ranks}
                   LABELS "mpi;hdf5;parallel_hdf5;snapshot;runtime;endpoint;runtime_truth;p0")
    endforeach()
    unset(COSMOSIM_MPI_SNAPSHOT_SMOKE_RANKS)

    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_app_mpi_restart_smoke.cmake.in"
      "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_restart_smoke.cmake"
      @ONLY)
    add_test(NAME integration_runtime_app_mpi_restart_smoke_two_rank
             COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_restart_smoke.cmake")
    set_tests_properties(
      integration_runtime_app_mpi_restart_smoke_two_rank
      PROPERTIES PROCESSORS 2 LABELS "mpi;hdf5;parallel_hdf5;restart;runtime;runtime_truth;p0")

    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_app_mpi_diagnostics_smoke.cmake.in"
      "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_diagnostics_smoke.cmake"
      @ONLY)
    add_test(NAME integration_runtime_app_mpi_diagnostics_smoke_two_rank
             COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_diagnostics_smoke.cmake")
    set_tests_properties(
      integration_runtime_app_mpi_diagnostics_smoke_two_rank
      PROPERTIES PROCESSORS 2 LABELS "mpi;hdf5;parallel_hdf5;diagnostics;global_science;runtime;runtime_truth;p0")

    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_runtime_app_mpi_treepm_smoke.cmake.in"
      "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_treepm_smoke.cmake"
      @ONLY)
    add_test(NAME integration_runtime_app_mpi_treepm_smoke_two_rank
             COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_runtime_app_mpi_treepm_smoke.cmake")
    set_tests_properties(
      integration_runtime_app_mpi_treepm_smoke_two_rank
      PROPERTIES PROCESSORS 2 LABELS "mpi;hdf5;parallel_hdf5;runtime;combined;runtime_truth;p0")

    if(NOT COSMOSIM_SELECTED_PRESET STREQUAL "manual")
      configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_chui_launcher_mpi_runtime.cmake.in"
        "${CMAKE_BINARY_DIR}/test_chui_launcher_mpi_runtime.cmake"
        @ONLY)
      add_test(NAME integration_chui_launcher_mpi_runtime_two_rank
               COMMAND ${CMAKE_COMMAND} -P "${CMAKE_BINARY_DIR}/test_chui_launcher_mpi_runtime.cmake")
      set_tests_properties(
        integration_chui_launcher_mpi_runtime_two_rank
        PROPERTIES PROCESSORS 2
                   LABELS "mpi;hdf5;parallel_hdf5;launcher;runtime;runtime_truth;p0")
    endif()
  endif()

  add_executable(
    test_validation_unit
    tests/validation/test_validation_unit.cpp
    tests/validation/validation_tolerance.cpp)
  target_link_libraries(test_validation_unit PRIVATE cosmosim_all)
  target_include_directories(test_validation_unit PRIVATE tests/validation tests/support)
  target_compile_definitions(test_validation_unit PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME validation_unit COMMAND test_validation_unit)
  set_tests_properties(validation_unit PROPERTIES LABELS "validation;unit")

  add_executable(
    test_validation_integration
    tests/validation/test_validation_integration.cpp
    tests/validation/validation_tolerance.cpp)
  target_link_libraries(test_validation_integration PRIVATE cosmosim_all)
  target_include_directories(test_validation_integration PRIVATE tests/validation tests/support)
  target_compile_definitions(test_validation_integration PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME validation_integration COMMAND test_validation_integration)
  set_tests_properties(validation_integration PROPERTIES LABELS "validation;integration")

  add_executable(
    test_validation_convergence
    tests/validation/test_validation_convergence.cpp
    tests/validation/validation_tolerance.cpp)
  target_link_libraries(test_validation_convergence PRIVATE cosmosim_all)
  target_include_directories(test_validation_convergence PRIVATE tests/validation tests/support)
  target_compile_definitions(
    test_validation_convergence PRIVATE
    COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    COSMOSIM_VALIDATION_OUTPUT_DIR="${CMAKE_BINARY_DIR}/validation_outputs")
  add_test(NAME validation_convergence COMMAND test_validation_convergence)
  set_tests_properties(validation_convergence PROPERTIES LABELS "validation;numerical_convergence;regression")
  add_custom_target(
    generate_validation_research_evidence
    COMMAND $<TARGET_FILE:test_validation_convergence> --promote-research-evidence
    DEPENDS test_validation_convergence
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMENT "Explicitly regenerate curated research-grade convergence evidence")

  add_executable(
    test_validation_hydro_classics
    tests/validation/test_validation_hydro_classics.cpp)
  target_link_libraries(test_validation_hydro_classics PRIVATE cosmosim_hydro)
  target_include_directories(test_validation_hydro_classics PRIVATE tests tests/validation)
  add_test(NAME validation_hydro_classics COMMAND test_validation_hydro_classics)
  set_tests_properties(validation_hydro_classics PROPERTIES LABELS "validation;integration;hydro")

  add_executable(
    test_unit_amr_hydro_validation_metric_contract
    tests/unit/test_amr_hydro_validation_metric_contract.cpp)
  target_link_libraries(test_unit_amr_hydro_validation_metric_contract PRIVATE cosmosim_amr cosmosim_hydro cosmosim_core)
  add_test(
    NAME unit_amr_hydro_validation_metric_contract
    COMMAND test_unit_amr_hydro_validation_metric_contract)
  set_tests_properties(
    unit_amr_hydro_validation_metric_contract
    PROPERTIES LABELS "unit;contract;validation_metrics;amr;hydro")

  add_executable(
    test_unit_amr_cross_code_metadata_contract
    tests/unit/test_amr_cross_code_metadata_contract.cpp)
  target_link_libraries(test_unit_amr_cross_code_metadata_contract PRIVATE cosmosim_core)
  add_test(
    NAME unit_amr_cross_code_metadata_contract
    COMMAND test_unit_amr_cross_code_metadata_contract)
  set_tests_properties(
    unit_amr_cross_code_metadata_contract
    PROPERTIES LABELS "unit;contract;validation_metadata;amr")

  add_executable(test_validation_star_formation_models tests/validation/test_validation_star_formation_models.cpp)
  target_link_libraries(test_validation_star_formation_models PRIVATE cosmosim_all)
  add_test(NAME validation_star_formation_models COMMAND test_validation_star_formation_models)
  set_tests_properties(validation_star_formation_models PROPERTIES LABELS "validation;star_formation;effective_ism;adaptive")

  add_executable(
    test_validation_regression
    tests/validation/test_validation_regression.cpp
    tests/validation/validation_tolerance.cpp)
  target_link_libraries(test_validation_regression PRIVATE cosmosim_all)
  target_include_directories(test_validation_regression PRIVATE tests/validation)
  target_compile_definitions(test_validation_regression PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(NAME validation_regression COMMAND test_validation_regression)
  set_tests_properties(validation_regression PROPERTIES LABELS "validation;regression")

  add_executable(
    test_validation_power_spectrum_mesh_consistency
    tests/validation/test_validation_power_spectrum_mesh_consistency.cpp
    tests/validation/validation_tolerance.cpp)
  target_link_libraries(
    test_validation_power_spectrum_mesh_consistency PRIVATE cosmosim_analysis cosmosim_core)
  target_include_directories(
    test_validation_power_spectrum_mesh_consistency PRIVATE tests/validation)
  target_compile_definitions(
    test_validation_power_spectrum_mesh_consistency
    PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_test(
    NAME validation_power_spectrum_mesh_consistency
    COMMAND test_validation_power_spectrum_mesh_consistency)
  set_tests_properties(
    validation_power_spectrum_mesh_consistency
    PROPERTIES LABELS "validation;analysis;power_spectrum;regression;mesh_consistency")

  # Phase-2 production TreePM validation is an FFT-backed acceptance gate.
  # Diagnostic naive DFT remains available to focused solver/unit fixtures, but
  # must not be registered as successful production-gravity validation.
  if(COSMOSIM_ENABLE_FFTW)
    add_executable(test_validation_phase2_mpi_gravity tests/validation/test_validation_phase2_mpi_gravity.cpp)
    target_link_libraries(test_validation_phase2_mpi_gravity PRIVATE cosmosim_all)
    add_test(NAME validation_phase2_mpi_gravity_single_rank COMMAND test_validation_phase2_mpi_gravity)
    set_tests_properties(
      validation_phase2_mpi_gravity_single_rank
      PROPERTIES LABELS "validation;gravity;fftw;distributed_contract")
    if(COSMOSIM_ENABLE_MPI)
      add_test(
        NAME validation_phase2_mpi_gravity_two_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_phase2_mpi_gravity> ${MPIEXEC_POSTFLAGS})
      add_test(
        NAME validation_phase2_mpi_gravity_three_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_phase2_mpi_gravity> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        validation_phase2_mpi_gravity_two_rank
        validation_phase2_mpi_gravity_three_rank
        PROPERTIES LABELS "validation;gravity;fftw;mpi;distributed")
      set_tests_properties(validation_phase2_mpi_gravity_two_rank PROPERTIES PROCESSORS 2)
      set_tests_properties(validation_phase2_mpi_gravity_three_rank PROPERTIES PROCESSORS 3)
      add_test(
        NAME validation_phase2_mpi_gravity_four_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_phase2_mpi_gravity> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        validation_phase2_mpi_gravity_four_rank
        PROPERTIES LABELS "validation;gravity;fftw;mpi;distributed" PROCESSORS 4)
      add_test(
        NAME validation_phase2_mpi_gravity_eight_rank
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_phase2_mpi_gravity> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        validation_phase2_mpi_gravity_eight_rank
        PROPERTIES LABELS "validation;gravity;fftw;mpi;distributed" PROCESSORS 8)
    endif()
  endif()

  add_executable(
    test_validation_periodic_ewald_reference
    tests/validation/test_periodic_ewald_reference.cpp
    tests/support/periodic_ewald_reference.cpp)
  target_include_directories(test_validation_periodic_ewald_reference PRIVATE tests/support)
  add_test(NAME validation_periodic_ewald_reference COMMAND test_validation_periodic_ewald_reference)
  set_tests_properties(
    validation_periodic_ewald_reference
    PROPERTIES LABELS "validation;gravity;periodic;reference")

  # Gravity invariant suite (2026-10-26): self-force, momentum conservation,
  # axis-permutation isotropy, PM-resolution convergence vs Ewald, FD/spectral
  # gradient distinctness. Provisional thresholds; NOT RUN by the author.
  add_executable(
    test_validation_gravity_invariant_suite
    tests/validation/test_gravity_invariant_suite.cpp
    tests/support/periodic_ewald_reference.cpp)
  target_include_directories(test_validation_gravity_invariant_suite PRIVATE tests/support)
  target_link_libraries(test_validation_gravity_invariant_suite PRIVATE cosmosim_gravity)
  add_test(NAME validation_gravity_invariant_suite COMMAND test_validation_gravity_invariant_suite)
  set_tests_properties(validation_gravity_invariant_suite
    PROPERTIES LABELS "validation;gravity;treepm;periodic;invariants;provisional")

  add_executable(
    test_validation_tree_pm_ewald_accuracy
    tests/validation/test_tree_pm_ewald_accuracy.cpp
    tests/support/periodic_ewald_reference.cpp)
  target_include_directories(test_validation_tree_pm_ewald_accuracy PRIVATE tests/support)
  target_link_libraries(test_validation_tree_pm_ewald_accuracy PRIVATE cosmosim_gravity)
  if(COSMOSIM_ENABLE_FFTW)
    add_test(NAME validation_tree_pm_ewald_accuracy COMMAND test_validation_tree_pm_ewald_accuracy)
    add_test(NAME validation_tree_pm_recovery_ewald_accuracy COMMAND test_validation_tree_pm_ewald_accuracy --recovery-qualification)
    set_tests_properties(validation_tree_pm_recovery_ewald_accuracy PROPERTIES
      ENVIRONMENT "COSMOSIM_EWALD_SOFTENING_RATIO=0.016637952"
      LABELS "validation;gravity;treepm;periodic;accuracy;production_fft;qualification")
    set_tests_properties(
      validation_tree_pm_ewald_accuracy
      PROPERTIES LABELS "validation;gravity;treepm;periodic;accuracy;production_fft")
    add_test(
      NAME validation_tree_pm_ewald_accuracy_first_light_softening
      COMMAND test_validation_tree_pm_ewald_accuracy)
    set_tests_properties(
      validation_tree_pm_ewald_accuracy_first_light_softening
      PROPERTIES
        ENVIRONMENT "COSMOSIM_EWALD_SOFTENING_RATIO=0.016637952"
        LABELS "validation;gravity;treepm;periodic;accuracy;production_fft;finite_softening;first_light")
  endif()

  add_executable(
    test_validation_dmo_zeldovich_workflow
    tests/validation/test_dmo_zeldovich_workflow.cpp)
  target_link_libraries(test_validation_dmo_zeldovich_workflow PRIVATE cosmosim_all)
  target_compile_definitions(
    test_validation_dmo_zeldovich_workflow PRIVATE
    COSMOSIM_DMO_ARTIFACT_ROOT="${CMAKE_BINARY_DIR}/validation_artifacts/dmo_zeldovich")
  add_test(
    NAME integration_dmo_config_driven_firstlight_smoke_single_rank
    COMMAND test_validation_dmo_zeldovich_workflow --config-driven-firstlight-smoke)
  set_tests_properties(
    integration_dmo_config_driven_firstlight_smoke_single_rank
    PROPERTIES LABELS "integration;gravity;dmo;workflow;first_light;config_driven;timestep")
  add_test(
    NAME integration_dmo_empty_rank_smoke_single_rank
    COMMAND test_validation_dmo_zeldovich_workflow --empty-rank-smoke)
  set_tests_properties(
    integration_dmo_empty_rank_smoke_single_rank
    PROPERTIES LABELS "integration;gravity;dmo;workflow;empty_rank")
  if(COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW)
    add_test(NAME validation_dmo_plane_wave_linear_growth
      COMMAND test_validation_dmo_zeldovich_workflow --plane-wave-growth)
    set_tests_properties(validation_dmo_plane_wave_linear_growth PROPERTIES
      LABELS "validation;gravity;dmo;workflow;growth")
    add_test(NAME integration_dmo_first_step_gravity_limit
      COMMAND test_validation_dmo_zeldovich_workflow --first-step-gravity-limit)
    set_tests_properties(integration_dmo_first_step_gravity_limit PROPERTIES
      LABELS "integration;gravity;dmo;workflow;restart;timestep")
    if(COSMOSIM_ENABLE_MPI)
      foreach(dmo_limit_np IN ITEMS 2 4)
        add_test(
          NAME integration_dmo_first_step_gravity_limit_mpi_np${dmo_limit_np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${dmo_limit_np} ${MPIEXEC_PREFLAGS}
                  $<TARGET_FILE:test_validation_dmo_zeldovich_workflow> --first-step-gravity-limit ${MPIEXEC_POSTFLAGS})
        set_tests_properties(integration_dmo_first_step_gravity_limit_mpi_np${dmo_limit_np}
          PROPERTIES PROCESSORS ${dmo_limit_np}
                     LABELS "integration;gravity;dmo;workflow;restart;timestep;mpi;distributed")
      endforeach()
    endif()
    add_test(NAME validation_dmo_zeldovich_workflow_single_rank COMMAND test_validation_dmo_zeldovich_workflow)
    add_test(NAME validation_hierarchical_dmo_growth_single_rank
      COMMAND test_validation_dmo_zeldovich_workflow --hierarchical-qualification)
    set_tests_properties(validation_hierarchical_dmo_growth_single_rank PROPERTIES
      FIXTURES_SETUP hierarchical_growth_artifacts
      LABELS "validation;gravity;dmo;workflow;scheduler;power_spectrum;qualification")
    set_tests_properties(
      validation_dmo_zeldovich_workflow_single_rank
      PROPERTIES FIXTURES_SETUP dmo_zeldovich_rank_state_artifacts
                 LABELS "validation;gravity;dmo;workflow;restart;power_spectrum")
  endif()
  if(COSMOSIM_ENABLE_MPI)
    foreach(dmo_empty_np IN ITEMS 4 8)
      add_test(
        NAME integration_dmo_empty_rank_smoke_mpi_np${dmo_empty_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${dmo_empty_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_dmo_zeldovich_workflow> --empty-rank-smoke ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        integration_dmo_empty_rank_smoke_mpi_np${dmo_empty_np}
        PROPERTIES PROCESSORS ${dmo_empty_np}
                   LABELS "integration;gravity;dmo;workflow;empty_rank;mpi;distributed")
    endforeach()
  endif()
  if(COSMOSIM_ENABLE_MPI AND COSMOSIM_ENABLE_HDF5 AND COSMOSIM_ENABLE_FFTW)
    foreach(hierarchical_np IN ITEMS 2 4)
      add_test(NAME validation_hierarchical_dmo_growth_mpi_np${hierarchical_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${hierarchical_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_dmo_zeldovich_workflow> --hierarchical-qualification ${MPIEXEC_POSTFLAGS})
      set_tests_properties(validation_hierarchical_dmo_growth_mpi_np${hierarchical_np} PROPERTIES
        PROCESSORS ${hierarchical_np} FIXTURES_SETUP hierarchical_growth_artifacts
        LABELS "validation;gravity;dmo;workflow;mpi;scheduler;power_spectrum;qualification")
    endforeach()
    add_test(NAME validation_hierarchical_dmo_rank_equivalence
      COMMAND test_validation_dmo_zeldovich_workflow --compare-hierarchical-artifacts)
    set_tests_properties(validation_hierarchical_dmo_rank_equivalence PROPERTIES
      FIXTURES_REQUIRED hierarchical_growth_artifacts
      DEPENDS "validation_hierarchical_dmo_growth_single_rank;validation_hierarchical_dmo_growth_mpi_np2;validation_hierarchical_dmo_growth_mpi_np4"
      LABELS "validation;gravity;dmo;workflow;mpi;rank_equivalence;qualification")
    foreach(dmo_np IN ITEMS 2 3 4 8)
      add_test(
        NAME validation_dmo_zeldovich_workflow_mpi_np${dmo_np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${dmo_np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_validation_dmo_zeldovich_workflow> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(
        validation_dmo_zeldovich_workflow_mpi_np${dmo_np}
        PROPERTIES PROCESSORS ${dmo_np}
                   FIXTURES_SETUP dmo_zeldovich_rank_state_artifacts
                   LABELS "validation;gravity;dmo;workflow;restart;power_spectrum;mpi;distributed")
    endforeach()
    add_test(
      NAME validation_dmo_zeldovich_workflow_rank_equivalence
      COMMAND $<TARGET_FILE:test_validation_dmo_zeldovich_workflow> --compare-rank-artifacts)
    set_tests_properties(
      validation_dmo_zeldovich_workflow_rank_equivalence
      PROPERTIES
        DEPENDS "validation_dmo_zeldovich_workflow_single_rank;validation_dmo_zeldovich_workflow_mpi_np2;validation_dmo_zeldovich_workflow_mpi_np3;validation_dmo_zeldovich_workflow_mpi_np4;validation_dmo_zeldovich_workflow_mpi_np8"
        FIXTURES_REQUIRED dmo_zeldovich_rank_state_artifacts
        LABELS "validation;gravity;dmo;workflow;mpi;distributed;rank_equivalence")
  endif()

  if(COSMOSIM_ENABLE_PYTHON)
    add_test(
      NAME python_bindings_smoke
      COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/python/test_bindings_smoke.py)

    if(COSMOSIM_ENABLE_HDF5)
      add_test(
        NAME python_snapshot_diagnostic_integration
        COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/python/test_snapshot_diagnostic_integration.py)
    endif()
  endif()

  cosmosim_apply_test_target_defaults()
  # Distributed PM exists only on FFTW-MPI. In MPI builds without FFTW these
  # multi-rank fixtures verify the documented fail-closed refusal instead: any
  # other failure, a missing refusal or a hang still fails the test.
  if(COSMOSIM_ENABLE_MPI AND NOT COSMOSIM_ENABLE_FFTW)
    foreach(cosmosim_refusal_test IN ITEMS
        integration_reference_workflow_distributed_treepm_mpi_two_rank
        integration_reference_workflow_distributed_isolated_pm_mpi_two_rank
        integration_pm_periodic_mode_mpi_two_rank
        integration_pm_zero_width_slab_mpi_four_rank
        integration_tree_pm_coupling_periodic_mpi_two_rank
        integration_tree_pm_coupling_periodic_mpi_three_rank
        integration_tree_pm_coupling_periodic_mpi_four_rank
        integration_tree_pm_coupling_periodic_mpi_eight_rank
        integration_dmo_empty_rank_smoke_mpi_np4
        integration_dmo_empty_rank_smoke_mpi_np8)
      if(TEST ${cosmosim_refusal_test})
        set_tests_properties(${cosmosim_refusal_test} PROPERTIES PASS_REGULAR_EXPRESSION
          "requires? COSMOSIM_ENABLE_FFTW=ON and COSMOSIM_ENABLE_MPI=ON|requires a production FFT backend")
        cosmosim_append_test_labels(${cosmosim_refusal_test} fail_closed_without_fftw)
      endif()
    endforeach()
  endif()

  cosmosim_apply_test_defaults()
endif()

if(COSMOSIM_ENABLE_BENCHMARKS)
  add_executable(bench_gravity_kernels bench/gravity/bench_gravity_kernels.cpp)
  target_link_libraries(bench_gravity_kernels PRIVATE cosmosim_gravity)
  target_include_directories(bench_gravity_kernels PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_hydro_kernels bench/hydro/bench_hydro_kernels.cpp)
  target_link_libraries(bench_hydro_kernels PRIVATE cosmosim_hydro)
  target_include_directories(bench_hydro_kernels PRIVATE ${PROJECT_SOURCE_DIR})

  # CHUI Part 3 kernel microbenchmarks (NOT RUN — USER-RESERVED).
  add_executable(bench_chui_part3_kernels bench/chui_part3/bench_chui_part3_kernels.cpp)
  target_link_libraries(bench_chui_part3_kernels PRIVATE cosmosim_all)
  add_executable(bench_hydro_method_matrix bench/hydro/bench_hydro_method_matrix.cpp)
  target_link_libraries(bench_hydro_method_matrix PRIVATE cosmosim_hydro)
  target_include_directories(bench_hydro_method_matrix PRIVATE ${PROJECT_SOURCE_DIR})

  # CHUI final-design benchmarks (V5; NOT RUN — USER-RESERVED). Registered as
  # executables only, never as mandatory CTest entries.
  add_executable(bench_chui_final_kernels bench/chui_final/bench_chui_final_kernels.cpp)
  target_link_libraries(bench_chui_final_kernels PRIVATE cosmosim_all)
  if(COSMOSIM_ENABLE_MPI)
    add_executable(bench_chui_final_mpi bench/chui_final/bench_chui_final_mpi.cpp)
    target_include_directories(bench_chui_final_mpi PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(bench_chui_final_mpi PRIVATE cosmosim_all)
  endif()

  add_executable(bench_amr_regrid_kernel bench/amr/bench_amr_regrid_kernel.cpp)
  target_link_libraries(bench_amr_regrid_kernel PRIVATE cosmosim_amr)
  target_include_directories(bench_amr_regrid_kernel PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_io_restart_kernel bench/io/bench_io_restart_kernel.cpp)
  target_link_libraries(bench_io_restart_kernel PRIVATE cosmosim_io)
  target_include_directories(bench_io_restart_kernel PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_mini_run_pipeline bench/mini/bench_mini_run_pipeline.cpp)
  target_link_libraries(bench_mini_run_pipeline PRIVATE cosmosim_all)
  target_include_directories(bench_mini_run_pipeline PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_reference_workflow bench/mini/bench_reference_workflow.cpp)
  target_link_libraries(bench_reference_workflow PRIVATE cosmosim_all)
  target_include_directories(bench_reference_workflow PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_layout_smoke bench/bench_layout_smoke.cpp)
  target_link_libraries(bench_layout_smoke PRIVATE cosmosim_core)
  target_include_directories(bench_layout_smoke PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_definitions(bench_layout_smoke PRIVATE COSMOSIM_BENCHMARK_BUILD=1)


  add_executable(bench_parallel_decomposition_exchange bench/bench_parallel_decomposition_exchange.cpp)
  target_link_libraries(bench_parallel_decomposition_exchange PRIVATE cosmosim_parallel)
  target_include_directories(bench_parallel_decomposition_exchange PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_config_parser bench/bench_config_parser.cpp)
  target_link_libraries(bench_config_parser PRIVATE cosmosim_core)

  add_executable(bench_docs_reference_scan bench/bench_docs_reference_scan.cpp)
  target_include_directories(bench_docs_reference_scan PRIVATE ${PROJECT_SOURCE_DIR})

  add_executable(bench_simulation_state_resize bench/bench_simulation_state_resize.cpp)
  target_link_libraries(bench_simulation_state_resize PRIVATE cosmosim_core)

  add_executable(bench_soa_storage bench/bench_soa_storage.cpp)
  target_link_libraries(bench_soa_storage PRIVATE cosmosim_core)

  add_executable(bench_species_hot_cold_access bench/bench_species_hot_cold_access.cpp)
  target_link_libraries(bench_species_hot_cold_access PRIVATE cosmosim_core)



  add_executable(bench_profiling_overhead bench/bench_profiling_overhead.cpp)
  target_link_libraries(bench_profiling_overhead PRIVATE cosmosim_core)

  add_executable(bench_memory_accounting_overhead bench/bench_memory_accounting_overhead.cpp)
  target_link_libraries(bench_memory_accounting_overhead PRIVATE cosmosim_core)

  add_executable(bench_core_migration_memory bench/bench_core_migration_memory.cpp)
  target_link_libraries(bench_core_migration_memory PRIVATE cosmosim_core)

  add_executable(bench_scheduler_overhead bench/bench_scheduler_overhead.cpp)
  add_executable(bench_analysis_diagnostics_overhead bench/bench_analysis_diagnostics_overhead.cpp)
  add_executable(bench_fof_grouping bench/bench_fof_grouping.cpp)
  target_link_libraries(bench_scheduler_overhead PRIVATE cosmosim_core)
  target_link_libraries(bench_analysis_diagnostics_overhead PRIVATE cosmosim_all)
  target_link_libraries(bench_fof_grouping PRIVATE cosmosim_all)

  add_executable(bench_mode_dispatch bench/bench_mode_dispatch.cpp)
  target_link_libraries(bench_mode_dispatch PRIVATE cosmosim_core)
  add_executable(bench_active_kernel_compact_vs_full bench/bench_active_kernel_compact_vs_full.cpp)
  target_link_libraries(bench_active_kernel_compact_vs_full PRIVATE cosmosim_core)
  add_executable(bench_time_bin_scheduler bench/bench_time_bin_scheduler.cpp)
  target_link_libraries(bench_time_bin_scheduler PRIVATE cosmosim_core)


  add_executable(bench_ic_reader_streaming bench/bench_ic_reader_streaming.cpp)
  target_link_libraries(bench_ic_reader_streaming PRIVATE cosmosim_io)

  add_executable(bench_snapshot_hdf5_io bench/bench_snapshot_hdf5_io.cpp)
  target_link_libraries(bench_snapshot_hdf5_io PRIVATE cosmosim_io)

  add_executable(bench_restart_checkpoint_latency bench/bench_restart_checkpoint_latency.cpp)
  target_link_libraries(bench_restart_checkpoint_latency PRIVATE cosmosim_io)

  add_executable(bench_pm_solver bench/bench_pm_solver.cpp)
  target_link_libraries(bench_pm_solver PRIVATE cosmosim_gravity)

  add_executable(bench_pm_gpu_transfer bench/bench_pm_gpu_transfer.cpp)
  target_link_libraries(bench_pm_gpu_transfer PRIVATE cosmosim_gravity)

  add_executable(bench_tree_gravity bench/bench_tree_gravity.cpp)
  target_link_libraries(bench_tree_gravity PRIVATE cosmosim_gravity)

  add_executable(bench_tree_pm_coupling bench/bench_tree_pm_coupling.cpp)
  target_link_libraries(bench_tree_pm_coupling PRIVATE cosmosim_gravity)
  add_executable(bench_tree_pm_sweep bench/bench_tree_pm_sweep.cpp tests/support/periodic_ewald_reference.cpp)
  target_include_directories(bench_tree_pm_sweep PRIVATE tests/support)
  target_link_libraries(bench_tree_pm_sweep PRIVATE cosmosim_gravity)
  add_executable(bench_tree_pm_force_error_map bench/bench_tree_pm_force_error_map.cpp)
  target_link_libraries(bench_tree_pm_force_error_map PRIVATE cosmosim_gravity)
  target_compile_definitions(bench_tree_pm_force_error_map PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_custom_target(generate_tree_pm_force_error_map
    COMMAND bench_tree_pm_force_error_map
    DEPENDS bench_tree_pm_force_error_map
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

  add_executable(bench_pm_only_scaling_mpi bench/bench_pm_only_scaling_mpi.cpp)
  target_link_libraries(bench_pm_only_scaling_mpi PRIVATE cosmosim_gravity cosmosim_parallel)

  add_executable(bench_tree_only_scaling_mpi bench/bench_tree_only_scaling_mpi.cpp)
  target_link_libraries(bench_tree_only_scaling_mpi PRIVATE cosmosim_gravity)

  if(COSMOSIM_ENABLE_MPI)
    add_custom_target(generate_mpi_gravity_scaling_artifacts
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:bench_pm_only_scaling_mpi> ${MPIEXEC_POSTFLAGS}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:bench_pm_only_scaling_mpi> ${MPIEXEC_POSTFLAGS}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:bench_tree_only_scaling_mpi> ${MPIEXEC_POSTFLAGS}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:bench_tree_only_scaling_mpi> ${MPIEXEC_POSTFLAGS}
      DEPENDS bench_pm_only_scaling_mpi bench_tree_only_scaling_mpi
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  endif()

  # CHUI-MHD-PERF-v1 BP01-BP10 runner (reports not_evaluated for every item
  # that needs external codes or the not-yet-wired production dispatch).
  add_executable(bench_mhd_reference_suite bench/mhd/bench_mhd_reference_suite.cpp)
  target_link_libraries(bench_mhd_reference_suite PRIVATE cosmosim_mhd)
  # Pass 05 (MP05/MP12, NOT_RUN): 100-interval governed allocation plateau
  # with RSS/PSS and governor-accounting deltas.
  add_executable(bench_mhd_allocation_plateau bench/mhd/bench_mhd_allocation_plateau.cpp)
  target_link_libraries(bench_mhd_allocation_plateau PRIVATE cosmosim_mhd)

  add_executable(bench_amr_regrid_sync bench/bench_amr_regrid_sync.cpp)
  target_link_libraries(bench_amr_regrid_sync PRIVATE cosmosim_amr)

  add_executable(bench_hydro_face_sweep bench/bench_hydro_face_sweep.cpp)
  target_link_libraries(bench_hydro_face_sweep PRIVATE cosmosim_hydro)

  add_executable(bench_cooling_heating_source bench/bench_cooling_heating_source.cpp)
  target_link_libraries(bench_cooling_heating_source PRIVATE cosmosim_all)

  add_executable(bench_stellar_evolution_bookkeeping bench/bench_stellar_evolution_bookkeeping.cpp)
  target_link_libraries(bench_stellar_evolution_bookkeeping PRIVATE cosmosim_all)
  add_executable(bench_metal_enrichment bench/bench_metal_enrichment.cpp)
  target_link_libraries(bench_metal_enrichment PRIVATE cosmosim_all)
  target_compile_definitions(bench_metal_enrichment PRIVATE COSMOSIM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  add_executable(bench_metal_diffusion bench/bench_metal_diffusion.cpp)
  target_link_libraries(bench_metal_diffusion PRIVATE cosmosim_all)

  add_executable(bench_star_formation_spawn bench/bench_star_formation_spawn.cpp)
  target_link_libraries(bench_star_formation_spawn PRIVATE cosmosim_all)
  add_executable(bench_effective_multiphase_ism bench/bench_effective_multiphase_ism.cpp)
  target_link_libraries(bench_effective_multiphase_ism PRIVATE cosmosim_all)
  add_executable(bench_black_hole_agn_sparse_update bench/bench_black_hole_agn_sparse_update.cpp)
  target_link_libraries(bench_black_hole_agn_sparse_update PRIVATE cosmosim_all)
  add_executable(bench_rt_transport_throughput bench/bench_rt_transport_throughput.cpp)
  target_link_libraries(bench_rt_transport_throughput PRIVATE cosmosim_all)
  # Corrective pass 02 (A07/D01/R09): source routing + RMHD exchange driver (NOT RUN).
  add_executable(bench_rmhd_source_exchange bench/bench_rmhd_source_exchange.cpp)
  target_link_libraries(bench_rmhd_source_exchange PRIVATE cosmosim_all)
  # CHUI-EXT-PHYS-REF-v1 I04 benchmark driver (source only; NOT RUN).
  add_executable(bench_extended_physics_kernels bench/bench_extended_physics_kernels.cpp)
  target_link_libraries(bench_extended_physics_kernels PRIVATE cosmosim_all)
  add_executable(bench_stellar_feedback_deposition bench/bench_stellar_feedback_deposition.cpp)
  target_link_libraries(bench_stellar_feedback_deposition PRIVATE cosmosim_all)
  add_executable(bench_tracer_update bench/bench_tracer_update.cpp)
  target_link_libraries(bench_tracer_update PRIVATE cosmosim_all)

  add_executable(bench_validation_ladder bench/bench_validation_ladder.cpp)
  target_link_libraries(bench_validation_ladder PRIVATE cosmosim_all)

  add_custom_target(stage6_benchmarks
    DEPENDS
      bench_active_kernel_compact_vs_full
      bench_gravity_kernels
      bench_hydro_kernels
      bench_memory_accounting_overhead
      bench_profiling_overhead)

  if(COSMOSIM_ENABLE_PYTHON AND COSMOSIM_ENABLE_HDF5)
    add_custom_target(bench_python_snapshot_access
      COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}/python ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/bench/python/bench_snapshot_access.py --particles=200000 --iterations=8
      DEPENDS cosmosim_python_package
      USES_TERMINAL)
  endif()

endif()

# Apply the opt-in host target consistently to first-party libraries and
# executables. Imported dependencies and installed interface flags are untouched.
get_property(_cosmosim_host_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_cosmosim_host_target IN LISTS _cosmosim_host_targets)
  get_target_property(_cosmosim_host_type ${_cosmosim_host_target} TYPE)
  if(_cosmosim_host_type MATCHES "^(STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY|EXECUTABLE)$")
    if(COSMOSIM_ENABLE_NATIVE_CPU)
      # -march=native exposes FMA, and GCC contracts a*b+c by default. The bitwise
      # record-order and direct-sum contracts require separately rounded operations,
      # so native builds keep the portable arithmetic.
      target_compile_options(${_cosmosim_host_target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-march=native>"
        "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
    endif()
    # Reuse the already checked IPO mechanism for final executable links too.
    if(COSMOSIM_ENABLE_LTO AND _cosmosim_host_type STREQUAL "EXECUTABLE")
      set_property(TARGET ${_cosmosim_host_target} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
  endif()
endforeach()

# Only presets that ask for it change: every test is then scheduled by its
# PROCESSORS count. Two tests stay alone: configure_presets came within 82 % of
# its limit when it shared the CPUs, and source_package_completeness copies the
# whole source tree while other tests may write into it.
if(COSMOSIM_PARALLEL_CTEST)
  get_property(cosmosim_parallel_tests DIRECTORY PROPERTY TESTS)
  foreach(cosmosim_parallel_test IN LISTS cosmosim_parallel_tests)
    set_tests_properties(${cosmosim_parallel_test} PROPERTIES RUN_SERIAL FALSE)
  endforeach()
  foreach(cosmosim_parallel_test IN ITEMS integration_configure_presets
      integration_source_package_completeness)
    if(TEST ${cosmosim_parallel_test})
      set_tests_properties(${cosmosim_parallel_test} PROPERTIES RUN_SERIAL TRUE)
    endif()
  endforeach()
  # The install step reads headers that the dependency check's reconfigure rewrites.
  if(TEST integration_installed_package_consumer)
    set_tests_properties(integration_installed_package_consumer
      PROPERTIES RESOURCE_LOCK cosmosim_build_tree_configure)
  endif()
endif()

cosmosim_generate_feature_summary(
  OUTPUT_TEXT "${CMAKE_BINARY_DIR}/cosmosim_feature_summary.txt"
  OUTPUT_JSON "${CMAKE_BINARY_DIR}/cosmosim_build_metadata.json"
  TARGETS
    cosmosim_core
    ${COSMOSIM_MODULE_LIBS}
    cosmosim_harness)

message(STATUS "\nCosmoSim feature summary\n-----------------------")
file(STRINGS "${CMAKE_BINARY_DIR}/cosmosim_feature_summary.txt" cosmosim_summary_lines)
foreach(summary_line IN LISTS cosmosim_summary_lines)
  message(STATUS "${summary_line}")
endforeach()
message(STATUS "Build metadata JSON: ${CMAKE_BINARY_DIR}/cosmosim_build_metadata.json")

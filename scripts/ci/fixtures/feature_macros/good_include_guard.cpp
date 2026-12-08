#ifndef COSMOSIM_FIXTURE_GUARD_HPP
#define COSMOSIM_FIXTURE_GUARD_HPP
// An include guard is not a condition.
#include "cosmosim/core/build_config.hpp"
#if COSMOSIM_HAVE_OPENMP
#include <omp.h>
#endif
#endif  // COSMOSIM_FIXTURE_GUARD_HPP

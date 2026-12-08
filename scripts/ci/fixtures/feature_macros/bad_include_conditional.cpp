// A conditional include is not unconditional.
#ifdef SOME_OPTION
#include "cosmosim/core/build_config.hpp"
#endif
#if COSMOSIM_HAVE_OPENMP
#include <omp.h>
#endif

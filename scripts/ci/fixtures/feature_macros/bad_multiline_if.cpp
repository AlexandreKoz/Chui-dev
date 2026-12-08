// The macro is on a continuation line of the directive.
#if defined(SOMETHING) || \
    COSMOSIM_ENABLE_CUDA
#include <cuda_runtime.h>
#endif
#include "cosmosim/core/build_config.hpp"

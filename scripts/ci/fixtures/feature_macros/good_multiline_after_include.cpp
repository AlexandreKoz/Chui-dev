// Multiline test after a correct include.
#include "cosmosim/core/build_config.hpp"
#if defined(SOMETHING) || \
    COSMOSIM_ENABLE_CUDA
#endif

#include "workflows/internal/gravity_scratch_admission.hpp"

#include <exception>
#include <stdexcept>
#include <string>

#include "cosmosim/parallel/distributed_memory.hpp"

namespace cosmosim::workflows::internal {

bool admitAllParticleIndexScratchCollective(
    const RuntimeServices& services,
    bool local_admission_needed,
    core::TransientStepWorkspace* workspace,
    std::size_t particle_count,
    std::string_view phase_name,
    std::uint64_t max_local_index) {
  const parallel::MpiContext& mpi_context = services.mpi_context;
  const bool distributed = mpi_context.isEnabled() && mpi_context.worldSize() > 1;
  const bool any_admission_needed = distributed
      ? mpi_context.allreduceSumUint64(local_admission_needed ? 1ULL : 0ULL) != 0U
      : local_admission_needed;
  if (!any_admission_needed) {
    return false;
  }
  std::exception_ptr local_failure;
  if (local_admission_needed) {
    try {
      if (workspace == nullptr) {
        throw std::logic_error(std::string(phase_name) + ": scratch requested without a workspace");
      }
      // Representability first: the largest local index is particle_count - 1.
      if (particle_count > 0U && static_cast<std::uint64_t>(particle_count - 1U) > max_local_index) {
        throw std::overflow_error(
            std::string(phase_name) + ": " + std::to_string(particle_count) +
            " local particles exceed the uint32 local-index contract");
      }
      if (workspace->gravity_particle_index_scratch.size() != particle_count) {
        workspace->prepareGravityParticleIndexScratch(particle_count);
      }
      const auto scratch = workspace->gravity_particle_index_scratch;
      if (scratch.size() != particle_count) {
        throw std::logic_error(std::string(phase_name) + ": admission returned an unexpected extent");
      }
      for (std::size_t particle_index = 0; particle_index < particle_count; ++particle_index) {
        scratch[particle_index] = static_cast<std::uint32_t>(particle_index);
      }
    } catch (...) {
      local_failure = std::current_exception();
    }
  }
  // Single collective verdict; nothing after it can throw.
  FailureCoordinator(services).rethrowCollectiveFailure(local_failure, phase_name);
  return local_admission_needed;
}

}  // namespace cosmosim::workflows::internal

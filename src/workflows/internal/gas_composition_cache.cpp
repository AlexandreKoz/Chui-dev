#include "workflows/internal/gas_composition_cache.hpp"

#include <cmath>
#include <span>

namespace cosmosim::workflows::internal {

GasCompositionCacheReport GasCompositionCacheGuard::rederiveAfterLayoutEvent(
    core::SimulationState& state, const hydro::GasMeanMolecularWeightClosure& closure,
    double temperature_k_per_internal_energy_code) noexcept {
  GasCompositionCacheReport report{};
  core::GasCompositionSidecar& sidecar = state.gas_composition;
  if (!sidecar.enabled()) {
    m_seen = false;
    return report;
  }
  const std::uint64_t cells = state.cellIndexGeneration();
  const std::uint64_t identity = state.gasCellIdentityGeneration();
  const std::size_t rows = sidecar.rowCount();
  if (m_seen && cells == m_cell_index_generation && identity == m_gas_identity_generation &&
      rows == m_rows) {
    return report;
  }
  m_seen = true;
  m_cell_index_generation = cells;
  m_gas_identity_generation = identity;
  m_rows = rows;
  report.scanned = true;
  for (std::size_t row = 0; row < rows && row < sidecar.mean_molecular_weight.size(); ++row) {
    const double known = sidecar.mean_molecular_weight[row];
    if (std::isfinite(known) && known > 0.0) continue;
    const std::uint32_t dense = static_cast<std::uint32_t>(row);
    const std::span<const std::uint32_t> one(&dense, 1U);
    const bool resolved = closure.refreshMeanMolecularWeight(sidecar, one);
    const double mu = sidecar.mean_molecular_weight[row];
    if (!resolved || !(std::isfinite(mu) && mu > 0.0)) {
      ++report.unresolved;
      continue;
    }
    hydro::refreshGasTemperatureMirror(state, one, temperature_k_per_internal_energy_code);
    ++report.rederived;
  }
  return report;
}

}  // namespace cosmosim::workflows::internal

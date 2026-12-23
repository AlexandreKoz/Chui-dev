#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"

namespace cosmosim::hydro {

// Single thermodynamic invalidation/refresh contract (audit F4).
//
// Authority. For a gas cell the authoritative thermodynamic inputs are
//   SimulationState::gas_cells.density_code        (comoving mass density)
//   SimulationState::gas_cells.internal_energy_code (specific internal energy u)
//   SimulationState::gas_cells.velocity_*_peculiar  (peculiar velocity)
//   SimulationState::gas_cells.metal_mass_code       (composition)
// together with the selected closure. pressure_code, sound_speed_code and
// temperature_code are DERIVED caches. Any stage that changes an
// authoritative input outside the hydro primitive store (feedback,
// enrichment, accretion, regrid, cooling outside hydro) must call
// SimulationState::notifyGasThermodynamicMutation() and then this refresh
// before the next CFL decision, output or reconstruction.
//
// Closure. Ideal gas: P = (gamma-1) rho u, c^2 = gamma P / rho. If a
// HydroThermodynamicClosure is supplied (effective multiphase ISM), it is
// evaluated at (scale_factor, redshift) from the comoving conserved state and
// overrides P and c^2 when valid (including branch transitions caused by the
// mutation, e.g. heated gas leaving the effective EOS).
//
// Floors. Density and pressure floors are applied to the DERIVED pressure
// only; the authoritative density/internal energy are never modified here,
// so this refresh cannot create or destroy mass or energy. Floor activations
// are counted.
//
// Temperature. With temperature_k_per_internal_energy_code > 0 the cache is
// set to T = factor * u (the runtime-wide convention, see
// temperatureKelvinPerInternalEnergyCode). With factor 0 (legacy/focused
// callers) it is rescaled by u_new / u_before; cells without a positive
// previous u or temperature then keep their value and are counted in
// temperature_unscaled_cells.
//
// Units. density_code is the comoving mass density and u a specific energy
// in code units; P and c_s are produced in the same comoving code frame the
// hydro solver uses, and the closure receives the evaluation-epoch scale
// factor so it can form physical densities.

// T[K] per code specific internal energy, T = (gamma-1) mu m_p u / k_B with
// u in (code velocity)^2. Part 1 reference: fixed mu = 0.59 (fully ionized
// primordial gas), matching CoolingModelConfig::temperature_per_internal_energy_k.
// mu is a parameter, not a physical constant of the interface: Part 2 will
// supply a composition/ionization-dependent mu through the thermodynamic
// closure; callers must not assume 0.59 elsewhere.
inline constexpr double k_part1_reference_mean_molecular_weight = 0.59;

// I01 ISM regime authority (single rule for refresh, solver fluxes and the
// effective-ISM relaxation source). With an enabled composition sidecar the
// per-row ISM regime tag owns the effective/resolved decision: only rows
// tagged effective may receive the effective multiphase closure (EOS
// pressure, signal speed, relaxation). Without a sidecar there is no tag and
// the closure decides from density/temperature alone (legacy behaviour).
[[nodiscard]] bool ismRegimeGateActive(const core::SimulationState& state) noexcept;
// 1 when the effective closure may be applied to dense gas row `row`
// (always 1 without an active gate; 0 for an out-of-range row).
[[nodiscard]] std::uint8_t ismRegimeAllowsEffectiveClosure(const core::SimulationState& state,
                                                           std::size_t row) noexcept;
// Gate value for a row whose regime tag is not locally known (e.g. a ghost
// imported from a remote MPI owner): the closure keeps its own
// density/temperature decision there (counted by callers).
inline constexpr std::uint8_t k_ism_regime_gate_unknown_origin = 1U;
// A ghost reconstructible from its own patch (physical boundary scratch,
// including in-patch periodic wrap): it takes the tag of its source cell.
[[nodiscard]] bool ismRegimeSelfGhost(const HydroGhostCell& ghost) noexcept;
// Per-SOLVER-row gate of `geometry` (size totalCellStorageCount()):
//  * real row r: ismRegimeAllowsEffectiveClosure(state, dense_row_by_real_cell[r]);
//  * physical/self ghost (writable physical-boundary scratch, incl. in-patch
//    periodic wrap): the value of its in-patch source (or owner) cell;
//  * every other ghost row: k_ism_regime_gate_unknown_origin (callers that
//    know the origin cell of an imported ghost overwrite it).
// Returns false (gate cleared) when no gate is active for `state`.
[[nodiscard]] bool buildIsmRegimeGate(const core::SimulationState& state,
                                      const HydroPatchGeometry& geometry,
                                      std::span<const std::uint32_t> dense_row_by_real_cell,
                                      std::vector<std::uint8_t>& gate);
[[nodiscard]] double temperatureKelvinPerInternalEnergyCode(
    double adiabatic_index,
    double velocity_si_per_code,
    double mean_molecular_weight = k_part1_reference_mean_molecular_weight);

// Pass 20A (R20-03): derived mean-molecular-weight closure of an active gas
// composition sidecar (implemented by physics::CompositionParticleClosure;
// hydro only sees this interface). refreshMeanMolecularWeight() re-derives
// GasCompositionSidecar::mean_molecular_weight (amu) of `rows` (all rows when
// empty) from the COMMITTED lanes: a pure function of the lanes, never of the
// previous cache value. It returns false and leaves the cache untouched when
// the model has no lane closure.
class GasMeanMolecularWeightClosure {
 public:
  virtual ~GasMeanMolecularWeightClosure() = default;
  virtual bool refreshMeanMolecularWeight(core::GasCompositionSidecar& sidecar,
                                          std::span<const std::uint32_t> rows) const noexcept = 0;

 protected:
  GasMeanMolecularWeightClosure() = default;
  GasMeanMolecularWeightClosure(const GasMeanMolecularWeightClosure&) = default;
  GasMeanMolecularWeightClosure(GasMeanMolecularWeightClosure&&) = default;
  GasMeanMolecularWeightClosure& operator=(const GasMeanMolecularWeightClosure&) = default;
  GasMeanMolecularWeightClosure& operator=(GasMeanMolecularWeightClosure&&) = default;
};

struct GasThermodynamicRefreshPolicy {
  double adiabatic_index = 5.0 / 3.0;
  double density_floor_code = 0.0;
  double pressure_floor_code = 0.0;
  // Epoch at which the closure is evaluated (the epoch of the mutation).
  double scale_factor = 1.0;
  double redshift = 0.0;
  const HydroThermodynamicClosure* closure = nullptr;
  double temperature_k_per_internal_energy_code = 0.0;
  // Pass 20A (R20-03): when set and the state carries a composition sidecar,
  // the derived mu cache of every refreshed row is re-derived from its
  // committed lanes BEFORE its temperature, so T never uses the mu of another
  // composition (or the 0.59 reference of an invalidated NaN cache). Every
  // stage that may have changed the lanes of a touched row must set it.
  const GasMeanMolecularWeightClosure* mean_molecular_weight = nullptr;
};

struct GasThermodynamicTouch {
  std::uint32_t cell_row = 0;
  // Specific internal energy before the FIRST mutation of this cell in the
  // stage; used only for the temperature-cache rescaling.
  double internal_energy_before_code = 0.0;
};

struct GasThermodynamicRefreshReport {
  std::uint64_t refreshed_cells = 0;
  std::uint64_t effective_closure_cells = 0;
  std::uint64_t pressure_floor_cells = 0;
  std::uint64_t temperature_unscaled_cells = 0;
  // max over refreshed cells of c_new / c_old (c_old > 0), the factor by
  // which the local hydro CFL bound tightens.
  double max_sound_speed_increase_ratio = 1.0;
  double max_sound_speed_code = 0.0;
};

// Refresh the derived thermodynamic caches of the touched cells and mark the
// state's gas thermodynamic caches fresh. Touches may arrive in any order;
// duplicate rows must have been collapsed by the caller keeping the first
// internal_energy_before_code (see FeedbackThermodynamicTouchLog). Rows out
// of range throw std::out_of_range before any cache is written.
GasThermodynamicRefreshReport refreshGasThermodynamics(
    core::SimulationState& state,
    std::span<const GasThermodynamicTouch> touched_cells,
    const GasThermodynamicRefreshPolicy& policy);

// T[K] per code specific internal energy of one gas row: `reference_factor`
// (temperatureKelvinPerInternalEnergyCode at the Part-1 reference mu) scaled by
// the row's cached mu / 0.59 when a composition sidecar carries a valid one,
// else `reference_factor` itself. The ONE definition of the temperature
// mirror; every writer of GasCellSidecar::temperature_code uses it.
[[nodiscard]] double gasTemperatureFactor(const core::SimulationState& state, std::size_t row,
                                          double reference_factor) noexcept;

// Pass 20A (R20-03): re-derive only the temperature mirror of `rows` (all rows
// when empty) after an operation that changed mu but neither density nor
// internal energy (composition transport, mixing, regrid, row unpack). P and
// c_s do not depend on mu and are untouched, so the thermodynamic epochs are
// unchanged. No allocation; out-of-range rows and a non-positive factor are
// ignored.
void refreshGasTemperatureMirror(core::SimulationState& state, std::span<const std::uint32_t> rows,
                                 double reference_factor) noexcept;

// Per-cell refresh used inside operations that already own the mutation
// (AMR scatter, reflux, regrid writes): recomputes P and c_s through the
// closure and, when temperature_k_per_internal_energy_code > 0, T = f u.
// Does NOT touch the state epochs (the caller's operation is atomic with its
// own refresh). Returns true when the effective-EOS branch was used.
bool refreshGasThermodynamicCell(
    core::SimulationState& state,
    std::size_t row,
    const GasThermodynamicRefreshPolicy& policy);

// Refresh every gas cell (used after bulk mutations such as regrid). The
// temperature cache is left untouched because no per-cell previous energy is
// available; callers that need temperature consistency use the touched form.
GasThermodynamicRefreshReport refreshAllGasThermodynamics(
    core::SimulationState& state,
    const GasThermodynamicRefreshPolicy& policy);

}  // namespace cosmosim::hydro

#pragma once

#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/mhd/mhd_riemann.hpp"

namespace cosmosim::mhd {

// Evaluates a gas thermodynamic closure (the effective multiphase ISM) on an
// MHD primitive state, MHD specification section 9. The specific internal
// energy given to the closure is the one left after the kinetic and magnetic
// energies, e = P_thermal / ((gamma - 1) rho). Where the closure applies, the
// state gets its pressure and dP/drho; elsewhere the state stays ideal.
// scale_factor converts the comoving density, as in the hydro path. Any
// earlier EOS fields are overwritten. Returns false, leaving the state ideal,
// when the closure reports an invalid result.
[[nodiscard]] bool applyMhdThermodynamicClosure(
    const hydro::HydroThermodynamicClosure& closure,
    double gamma_adiabatic,
    double scale_factor,
    MhdPrimitiveState& state);

}  // namespace cosmosim::mhd

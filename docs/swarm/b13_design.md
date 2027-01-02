# B13 design: MHD with the effective multiphase ISM

MHD specification section 9 allows the closure only if pressure, sound-speed derivative, internal-energy target and
magnetic energy recovery are evaluated consistently, behind a dedicated verification gate. The rules below mirror the
hydro path (`effective_multiphase_ism.md`).

## Equations

| Quantity | Under the closure |
|---|---|
| Specific internal energy | `e = (E - K - M) / rho`, M from the face fields (unchanged) |
| Energy lane | holds the thermal energy `rho e`, not `P_eff / (gamma - 1)` |
| Force and work pressure | `P_eff = (gamma - 1) rho u_eff(rho_phys)` on the effective branch, else `(gamma - 1) rho e` |
| Sound speed in fast speeds, HLL bounds, CFL | `c^2 = dP/drho` from the table on the effective branch |
| Internal-energy target | the existing `EffectiveIsmEnergyRelaxationSource`, same modes and ledger |
| Expansion work | `-H (2K + 3P_eff + M)`, as hydro uses the effective pressure |
| Cell gate | `ism_regime_tag` owns the decision, as in hydro; differing donor ghosts follow the documented hydro rule |

`MhdPrimitiveState::pressure_comoving` stays the thermal pressure. Two fields, both zero for an ideal gas, carry the
force pressure offset and `rho c^2` into the Riemann solvers, so a run without the closure is bit-identical. No EOS
value is stored or exchanged for this.

## Splitting

Hydro adds the relaxation to the flux update of the same step. MHD applies it to thermal energy after the accepted MHD
interval (the target is then taken at the new density). This is first order in time, as in hydro.

## Steps and files

| Step | Files | Waits for B14 |
|---|---|---|
| 1. EOS adapter, Riemann solvers, kernel gate `unit_mhd_effective_eos` | `mhd_eos.{hpp,cpp}`, `mhd_riemann.{hpp,cpp}` | No, done |
| 2. Relaxation and ledger after the MHD advance | `hydro_amr_runtime.cpp` | Needed with step 3 to be testable |
| 3. Closure in the ideal stage, CFL, expansion source, cell gate and its ghosts | `mhd_step_operator.{hpp,cpp}`, `mhd_induction.{hpp,cpp}`, `mhd_level_stepper.{hpp,cpp}` | Yes |
| 4. Closure in cache refresh after publication and regrid, table admission | `mhd_runtime_bridge.{hpp,cpp}`, `hydro_amr_runtime.cpp` | Yes |
| 5. Deck on 1, 2 and 4 ranks with AMR, retry, restart, output, memory | tests, configs | Yes |
| 6. Remove the refusal, last | `config.cpp` | Yes |


## Limits

- The refusal stays for non-ideal MHD and cosmic rays with the closure until each is tested; RUN 1 uses neither.
- PPM projects on eigenvectors built with `c^2` but the thermal pressure. This changes dissipation, not the order.

- A ghost averaged from fine donors in different regimes scales the closure by the effective fraction
  (`effective_multiphase_ism.md`, "With MHD").

## Dual energy (owner, 1 January)

`mhd.dual_energy=entropy_v1` replaces `E - K - M` in very cold flow (below 0.1% of E) with an entropy lane. In a cell
under the closure that lane does its compression and expansion work with `P_eff`, as hydro's dual energy does. Part of
step 3, with its own test.

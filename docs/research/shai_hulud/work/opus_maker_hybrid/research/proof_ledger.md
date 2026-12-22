# Proof ledger

Tags: PROVED = complete human proof in the cited section, exact arithmetic, nothing machine-checked. MEASURED = numerical evidence only.
FAILED = tested and refuted. OPEN = neither.

| # | Statement | Status | Where | Test or experiment | Gap between statement and code |
|---|---|---|---|---|---|
| 1 | Same-lattice release keeps the matter measure, hence mass, momentum, quadrature kinetic energy, density, field, U | PROVED | math §2 | `test_partial_release_event_identities` | Floating point: atoms are bit-equal to the evaluated samples; density equal up to summation order (≤ 1e-12) |
| 2 | One ring of ghost tiles suffices; data outside can be deleted | PROVED | math §3 | `test_locality_bitwise`, `test_dead_geometry_is_unread` | None known; relies on the finite prefilter, not on the frozen global spline |
| 3a | \|∇²V\| ≤ Λ (Hessian hull) | PROVED | math §4 | `test_bounds.py` | Round-off |
| 3b | Discrete Loeper estimate with the actual PM operators | PROVED | math §4 | `test_bounds.py` | Round-off; needs PCS + exact-gradient gather + Green function −1/k² |
| 3 | (★): hybrid minus same-lattice N-body, with events of zero cost | PROVED | math §4 | `test_bounds.py`, `exp06`: never violated | ‖η‖ is evaluated exactly in exp06, *estimated* by 4 sentinels per tile in the online policy: the policy is not certified |
| 3′ | Release cannot remove committed error; late triggers inherit it | PROVED (corollary) and MEASURED by intervention | math §4 | `exp03` | — |
| 4 | Usefulness of (★) after shell crossing | FAILED | math §4 | `exp06`: 50–90x loose at t = 2, vacuous at 2.5 | Not used online |
| 5 | Relative alias amplitude of the PM acceleration is \|k/(k+K_m)\|³ | PROVED | math §6 | `test_force_ripple_symbol` | — |
| 5′ | A node lattice with h ≥ Δ misses the whole ripple on nearly undeformed material (plateau) | MEASURED; one-mode argument only | math §6 | `exp04 ripple` | No bound for general deformed lattices |
| 5″ | The ripple decides whether the hybrid reaches same-lattice accuracy | CONJECTURE, partly supported: `web` failed as predicted, but its x ratio (2.05) missed the registered range 3 to 6 | math §6 | `exp04 criterion`, `exp04 swap`, stage `web` | Q ignores the release time; no theorem links Q to the final error |
| 6 | Defect symbol of the finite prefilter ≤ 1.18 (e + 3e-8) | MEASURED on a dense set of wavenumbers | math §3 | `test_prefilter_symbol_bound` | Not a proof over the continuum. An earlier stronger form (ratio ≤ 1.18 without the additive term) was FALSE and is withdrawn |
| 7 | Cost ceiling R ≥ c_d/(c_d+c_g) for equal deposited samples | PROVED (trivial) | math §7 | `exp09` | Constants are machine specific |
| 8 | Comoving form of 1 and 3 | derived by substitution, not run | math §8 | none | OPEN until implemented |
| 9 | N-body and hybrid semi-discrete flows are piecewise polynomial of degree 11 on stencil chambers | PROVED | math §9 | `test_chamber_polynomial` | Not global; chamber changes about once per particle and step |
| C0 | Packet matches mass, mean, E[zuᵀ]; covariance loss is E[δδᵀ] ⪰ 0; W₂ ≤ ω | PROVED | alternative §3 | `test_packets.py` | — |
| C1 | Packets are exact in fields affine on their support, in discrete time; FᵀJF invariant | PROVED | alternative §4 | `test_packets.py` | — |
| C2 | Nonlinear residual recursion | PROVED | alternative §4 | `exp08 field` | R is sampled at four corners: a lower estimate of the maximum, so the printed "bound" is indicative |
| L1, L2 | Lean statements of ownership invariance and of the event recurrence | human proof; NOT COMPILED | `formal/lean_plan.md` | none | No toolchain installed |

## Statements considered and rejected

- *Release is symplectic.* False: the dimensions differ and the nodal equations are tracer equations (math §2).
- *Event equality implies later agreement.* False: counterexample in math §2.
- *Refinement or release at the first visible defect repairs the sheet.* False: `exp03`.
- *The defect monitor of sentinels at cell midpoints is unbiased.* False: midpoints sit on a symmetry of the ripple (`exp07`). Moving them fixes the
  estimate but, at equal released mass, does not improve the final error (`v2_*` runs).
- *Conservation certifies accuracy.* False: on `stress`, PM 256², E(t=3) agrees to 1e-8 (K = 3e-2) between arms
  whose position errors differ by more than 10³ (`results/gate_score.json`).

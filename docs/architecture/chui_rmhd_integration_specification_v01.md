# CHUÍ — Combined Nonrelativistic Radiation–MHD (RMHD) Integration Specification

**Version:** 0.1 · **Date:** 2026-12-02 · **Status:** normative extension written by corrective pass 02; source
implemented for the named profile below; **NOT_RUN / NOT_QUALIFIED**.
**Profile key:** `physics.rt_rmhd_coupling = ideal_reference` (explicitly unqualified reference profile).
**Parents (unchanged, not edited):** `chui_mhd_architecture_specification_v01.md` (CHUI-MHD-REF-v1, which excludes
radiation for the *standalone* MHD model), `chui_radiative_transfer_architecture_specification_v01.md`,
`chui_rt_bh_agn_master_design_v01.md`, `chui_agn_feedback_amr_specification_v01.md`,
`chui_rt_bh_agn_memory_performance_specification_v01.md`.

This document is a scope amendment authorised by the user for a *separately named combined* profile. It is not a
mandate for GRRMHD, SRMHD, cosmic-ray MHD, Hall–radiation closures, or a rewrite of the MHD or RT solvers. MUST/SHALL
are acceptance requirements; nothing here is certified by the existence of source.

## 1. Scope and capability matrix (R09)

The combined profile couples the existing face-flux constrained-transport (CT) MHD engine (SSPRK2, PPM, HLLD with
HLLE fallback, UCT-HLL EMF, composite AMR CT transfer) with the existing low-storage PD-ARS multigroup M1 engine
through the existing radiation–matter exchange. A simultaneous enable flag is **not** an RMHD model:
`physics.rt_enabled=true` with `mhd.enabled=true` and `rt_rmhd_coupling=none` is refused.

| Row | Status (pass 02) | Reason / gate |
|---|---|---|
| Ideal MHD + grey M1 (`constant_reference`), full c, isolated | ADMITTED as named unqualified reference (`rt_allow_reference_models=true`) | source-integrated end to end; qualification NOT_RUN |
| Ideal MHD + grey M1, RSLA (`rt_c_fraction<1`), isolated | ADMITTED (reference) | RT §6 mixed-frame RSLA invariant; donor credit c_hat/c (A08) |
| Ideal MHD + grey M1, full c, cosmological comoving | ADMITTED (reference) | conventions of §3; NOT_RUN |
| Ideal MHD + grey M1, RSLA, cosmological | REFUSED | cosmological RSLA not derived (RT §4), independent of MHD |
| Ideal MHD + ionizing multigroup (photoionization) | REFUSED | inherits the photoionization production gate (joint recombination stage NOT qualified, N03) |
| Non-ideal MHD (Ohmic/ambipolar/Hall) + any RT | REFUSED | coefficient provider not evaluated at the RT exchange's stage-consistent T/ionization; Joule-heating ledger not reconciled with RT thermal ledger (§9) |
| Recursive AMR subcycling (`mhd_amr.distributed_subcycling=true` or `numerics.amr_time_stepping!=synchronized`) | REFUSED | no RT temporal ghosts / flux registers; synchronized AMR is the mandatory first combined path |
| Static and dynamic (automatic regrid) synchronized AMR | ADMITTED (reference) | joint regrid transaction (§6) |
| MPI distributed | ADMITTED (reference) | both engines' halo/reflux/migration paths; joint migration payload (§7) |
| AGN mechanical channels with RMHD | ADMITTED (reference) | gas-lane transactions; magnetic face flux untouched |
| AGN magnetic (CT) injection (`agn_magnetic_injection`) | REFUSED | R07 CT-authority wiring FAIL_CLOSED (§8) |
| `rt_integrator=explicit_reference` | REFUSED | comparator only |
| GPU / accelerator backend | REFUSED (no device RT backend exists) | §11 |

Refusals are deterministic `ConfigError`s from `validateRadiationMhdCombination`
(`src/core/config_rt_bh_agn.cpp`); the radiation–matter coupling itself is derived from the single capability matrix
`rtMatterCouplingCapability` (A02).

## 2. Governing equations (R01)

Illustrative physical-coordinate ideal RMHD in the repository's Lorentz–Heaviside normalization (no `4π`, `μ0`, `c`
factors in magnetic lanes), per radiation group `g` with lab-frame moments `E_g`, `F_g`, closure tensor `P_g`:

    ∂t ρ + ∇·(ρ v) = 0
    ∂t (ρ v) + ∇·[ρ v⊗v + (p + |B|²/2) I − B⊗B] = Σ_g G_g
    ∂t E_mhd + ∇·[(E_mhd + p + |B|²/2) v − (v·B) B] = Σ_g c G⁰_g
    ∂t B = ∇×(v×B),  ∇·B = 0,         E_mhd = ρ u + |m|²/(2ρ) + |B|²/2
    ∂t E_g + ∇·F_g = −c G⁰_g + j_g
    ∂t (F_g/c²) + ∇·P_g = −G_g

Four-force convention (RT §2, unchanged): matter receives `+c G⁰_g` and `+G_g`; radiation the negatives. The external
source `j_g` (stellar/AGN emission) is **not** part of `G⁰_g`: it is a separate donor-to-radiation transfer with its own
ledger (A07 quote→commit→receipt), so emission is never counted twice. Thermal emission/absorption of the gas
(`κ_P a_r T⁴` vs `κ_E E`) is inside `G⁰_g` and is solved by the implicit local exchange.

Radiation pressure enters **only** through `G_g` in the momentum equation (and the corresponding work in the energy
equation). It is never added as an isotropic gas EOS pressure, and the MHD Riemann solver never sees radiation
pressure (no double counting). The Lorentz force and magnetic work are evolved **only** by the MHD flux/CT operator;
the radiation module never adds them.

**Order of approximation.** Nonrelativistic, mixed-frame `O(v/c)` exchange terms as implemented by the existing grey
solver (Krumholz et al. 2007 form as used by He et al. 2024; transcription verification pending, A13/coefficients ledger).
Validity: `|v|/c ≪ 1`, `v_A/c ≪ 1`. No relativistic outflow capability is implied.

**Reduced speed of light (RT §6, unchanged).** Time evolution uses `ĉ`, opacities/closure use physical `c`. The
closed-source invariant is `E_gas + (c/ĉ) Σ E_g` and `p_gas + Σ F_g/(c ĉ)`. A donor's physical emission `Q` is credited
to the radiation moments as `(ĉ/c) Q` (A08), so the invariant gains exactly `Q`. Magnetic energy is not exchanged with
radiation and is therefore additive and unchanged in the invariant: the combined closed-cell invariant is
`E_gas,thermal+kinetic + E_B + (c/ĉ) Σ E_g` with `ΔE_B = 0` across the exchange stage.

## 3. Discrete variables, frames and units (R01/R02)

| Quantity | Authority | Stored convention |
|---|---|---|
| Magnetic field | `MagneticFaceSoa` face-integrated comoving flux (CT) | `B_c = a² B_phys`; magnetic energy per comoving volume `|B_c|²/(2a)` (MHD spec §4.3) |
| Gas thermal energy | `GasCellSidecar::internal_energy_code` (specific, thermal only) | never a total including B |
| Gas momentum | `velocity_*_peculiar` × cell mass | peculiar |
| Radiation moments | `RadiationMomentSoa` | `E_comov = a⁴ E_phys`, `F_comov = a⁴ F_phys` at physical group edges |
| Total MHD energy | derived on MHD load: `ρu + ρv²/2 + |B_c|²/(2a)` (`mhd_runtime_adapter.cpp`) | not stored |

The radiation–matter exchange is evaluated in proper units at the interval end frame (`ProperFrameContext`), with the
RT runtime's existing a⁴ (moments), a³ (density) and 1/a (divergence) conversions. Because B is not exchanged, no
magnetic unit conversion enters the RT kernels. Factors audited: `c`, `ĉ`, `a⁴` moment storage, `a³` density, proper
cell volume; no Gaussian `4π/8π` factors appear in any lane touched by the exchange.

## 4. Thermal-energy authority (R02)

For an exchange that changes gas momentum `Δp` and total material energy `ΔE` at fixed B:

    ΔU_th = ΔE_mhd − ΔK − ΔE_B,   ΔE_B = 0,   ΔK = (p₀·Δp + |Δp|²/2)/ρ   (fixed mass)

Implementation (`radiation_runtime.cpp`, pass 02): the gas work lanes carry the total-energy **increment** since the
interval opening, and the thermal energy used by every local solve and by the commit is
`ρ u₀ + ΔE − (p₀·Δp + |Δp|²/2)/ρ`. This avoids the cancellation of `E_total − K` for cold high-Mach gas and never
subtracts the magnetic energy (which can dominate in low-β gas): the thermal lane is updated directly. Positivity
(`u' > 0`, finite) is validated for every touched row before the collective commit vote; no floor, clip or hidden
energy is applied. The dual-energy auxiliary of the MHD/hydro integrators is not touched by the exchange; the next MHD
load reconstructs `E_mhd` from the committed `(ρ, v, u, B)` through the existing adapter, so the dual-energy policy of
the MHD engine applies unchanged. Composition is not changed by the grey exchange; the photoionization path changes
species through the existing composition lanes (refused for RMHD in pass 02).

Magnetic invariance is gated: in the RMHD profile the bridge records the rank's magnetic energy before and after the
RT interval and treats any difference as a fatal authority violation (`rt_bh_agn_bridge.cpp`).

## 5. Coupling order and scheduler (R04)

One accepted global interval `[t_n, t_{n+1}]` owned by the existing `TimeCoordinator`:

1. Gravity kick/drift (existing scheduler, unchanged).
2. MHD transport: SSPRK2 / PPM / HLLD / UCT on synchronized AMR, CT reflux-curl, MHD CFL `C_mhd Δx/(|v|+c_f)`
   (fast magnetosonic), retries owned by the MHD engine.
3. Hydro/MHD-coupled smooth sources owned by the source runtime (cooling/chemistry when enabled; for the grey RMHD
   reference profile `enable_cooling=false` is mandatory so the LTE exchange is the only radiative cooling).
4. Discrete source epoch at `t_{n+1}` (`executeDiscreteSourceEvents` → `RtBhAgnSourceBridge`):
   BH engine → AGN mechanical injection → **thermodynamic refresh of AGN-touched rows (A10)** →
   collective RT preparation → source quotes/routing → `RadiationRuntime::advanceInterval`
   (PD-ARS subcycles at the RT CFL `C_rt Δx_phys/ĉ`, final substep aligned to the interval end, implicit
   exchange each stage) → AGN emission receipts → magnetic invariance gate.
5. Post-epoch refresh of every touched row (single refresh contract), gravity-source generation bump.
6. AMR regrid and checkpoint only at legal synchronized boundaries.

This is a first-order (Lie) operator split between the MHD transport and the radiation interval, with the radiation
interval itself second-order in streaming (PD-ARS) and asymptotically correct in the stiff local exchange only within
the RT stage. No claim of second-order coupled RMHD convergence is made; Strang-symmetric placement (half RT interval
before and after MHD transport) is the identified next step and requires a second RT call per step with the
corresponding source time quadrature (not implemented: it would double the source-epoch cost and needs the BH/AGN
event chronology to be split; recorded as PARTIAL in the ledger). Implicit exchange does not remove the RT transport
CFL; RT subcycles are bounded by `physics.rt_max_subcycles`. MHD and RT clocks cannot drift: RT integrates exactly the
proper duration of the accepted MHD interval. Rejection semantics: an MHD step rejection happens before the source
epoch (no RT/BH state touched); an RT substep rejection retries inside the RT interval without mutating canonical state;
an RT interval failure after retries throws before any donor receipt, gas, composition or moment commit (whole-epoch
failure → recover from the last checkpoint; no partial continuation). The thermochemistry operator is not called twice
for the same interval: the grey profile requires cooling off; photoionization RMHD is refused.

## 6. AMR topology, CT and flux registers (R05)

One topology: radiation records are keyed by `(patch_id, geometry_generation)` with full geometric identity (origin,
dims, level, **cell widths**, generation; D06) and are derived from the same `PatchSoa` as the magnetic face records.
Flux registers stay separately typed: radiation moment reflux (RT topology), hydro/MHD conserved reflux, and magnetic
EMF/reflux-curl. A radiation flux correction is never applied to B. The joint regrid is ONE collective transaction
(`runCollectiveRegridTransaction`): the pre-image captures cells, gas, composition, magnetic faces, registers,
histories and radiation; `apply` runs the magnetized regrid plan (composite CT prolongation/restriction from MHD
pass 06–09, unchanged) and the conservative radiation remap; `accept` runs the leaf-tiling proof, the composite magnetic
acceptance (shared-face authority + normative divergence) and — new in pass 02 — `radiation::verifyRadiationState`
(identity, finiteness, `E ≥ 0`, `|F| ≤ cE`) with a collective verdict; any failure restores the joint pre-image on every
rank. Gas thermal recovery after a magnetized regrid follows the MHD regrid ledger (unchanged). The radiation remap is
first-order conservative (exact group integrals, convexity preserves realizability); higher-order remap is not
implemented. Covered parents never absorb or emit (records are leaves only).

## 7. Distributed execution (R06)

Both engines use the existing spatial decomposition. Patch migration carries the magnetic face record and the radiation
record of the same patch in one wire record (`has_magnetic_faces`, `has_radiation`, migration_wire.cpp) and validates
both identities before installation. RT source routing (A07/D03) uses the bounded owner-target support exchange; every
collective round is entered by every rank including zero-work ranks. No radiation or magnetic array is replicated
globally. Remaining large-scale gaps (not specific to RMHD): the RT topology discovery allgathers patch metadata
(O(global patches) per rank, D04) and record-level coarse rejection in source routing is O(local records) per routed
source; both are recorded as scalability gates in the ledger. Load balance weights do not yet include RT subcycles
or local Newton iterations (PARTIAL).

## 8. Magnetized AGN coupling (R07)

AGN mechanical channels act on gas lanes only (density, momentum, thermal energy, composition) through
`SourceTransactionBatch`; the magnetic face flux is never touched and the accreted/ejected gas keeps the retained-field
sink policy. CT-compatible magnetic injection (`agn_magnetic.cpp`: edge vector potential, `ΔE_B(s) = s Σ V B·b + s²/2 Σ V |b|²`)
exists as a helper but is NOT wired to the MHD CT mutation authority, AMR reflux-curl or the transaction ledger; the
key stays refused. Required to lift: CT edge-EMF injection through the MHD owner at a synchronized stage, budget solve
including the pre-existing-field cross term over all touched owned cells, joint gas/magnetic/radiation receipt in one
transaction, AMR/MPI divergence acceptance.

## 9. Non-ideal combinations

Refused in pass 02. To admit Ohmic/ambipolar with RT: the coefficient provider must be evaluated at the post-exchange
temperature/ionization of the same stage, the Joule/ambipolar heating must be booked in the same thermal ledger as the
radiation exchange (no double heating), and Hall must not be treated as heat. None of this is implemented.

## 10. Restart and science output (R08)

`cosmosim_restart_v28` = v25 + `/state/mhd` (identical to v26) + `/state/radiation` (identical to v27), selected by
`restartWriteSchemaFor(magnetized, radiated)`; v25/v26/v27 layouts and digests are unchanged. Dispatch uses the
capability table `restartSchemaCapabilities` (v26: MHD, v27: radiation, v28: both). The canonical digest includes
both groups (existing independent flags). Resume admission: a magnetized run requires an MHD-capable schema (v26 or
v28) on every rank; a checkpoint carrying radiation (v27/v28) cannot be resumed with RT disabled. Checkpoints only at
fully synchronized boundaries (existing guards for both families). Science snapshots carry `/Radiation/Moments` and
the MHD science fields independently; neither is restart authority. BH engine state persists in `chui_bh_engine_v1`
schema 2 (cursors, birth epoch, receipted RT energy) and retired IDs in `chui_bh_retired_ids_v1`.

## 11. Memory admission (R09)

Joint peak per rank, fp64 (G groups, N leaf cells, N_fx/N_fy/N_fz oriented faces):

    canonical  = 32 G N (radiation moments) + 8 (N_fx + N_fy + N_fz) (MHD face flux; ≈ 24 N for large patches)
                 + gas/composition baseline
    RT interval = 12·8 G N (three four-lane work states) + gas lanes (grey: 4+16 B const + 2×32 B var per cell)
                  + 44 B/cell commit staging + 9·8 G group scratch + sparse sources + topology (own leases)
    MHD phase  = MHD stepper topology/communication leases + MHD stage arena (MHD memory spec)

All RT leases are admitted by the same `MemoryGovernor` as the MHD leases, so the joint peak is enforced by
construction (no assumption of disjoint lifetimes). The pre-run estimate of the source owner now includes the RT term
(`radiationPeakEstimateBytes`). RT allocates nothing when disabled; MHD allocates nothing when disabled. A memory
refusal throws before any canonical mutation (collective RT prepare, D02). No accuracy, group count or `ĉ` is changed
under pressure. No measured RSS is claimed.

## 12. Verification sources (R10; all NOT_RUN)

Registered under labels `rmhd` and `rt_bh_agn` (see `tests/unit/test_rmhd_integration.cpp`,
`tests/unit/test_rt_bh_agn_pass02.cpp`, decks under `configs/rmhd/`). Distinguish:

* exact invariants (fp64, ≤1e-12 relative): ΔE_B = 0 across the exchange; thermal recovery identity; donor/receipt
  closure; closed-cell `E_gas + (c/ĉ)E_rad` change against emission and accepted boundary flux (gate 1e-9 per interval);
* numerical convergence norms: radiation-modified magnetosonic wave (linear dispersion of the coupled system; analytic
  reference to be derived in the qualification campaign from the linearized equations above), optically thick
  magnetized diffusion, radiation-pressure acceleration of magnetized gas;
* model validity: `v/c`, `v_A/c` bounds;
* calibration targets: none in this profile.

A radiative MHD shock fixture must include radiation feedback on the gas (not passive radiation). Provisional
tolerances are fixed in the test sources before execution; existing MHD G03 and conservation gates are not loosened.

## 13. Limits and outstanding work

First-order MHD↔RT operator split; no recursive combined subcycling; no non-ideal RMHD; no ionizing RMHD; no magnetic
AGN injection; no GPU RT backend; no qualification. All are explicit refusals or documented PARTIAL rows in
`chui_rt_bh_agn_implementation_pass02_status.md`.

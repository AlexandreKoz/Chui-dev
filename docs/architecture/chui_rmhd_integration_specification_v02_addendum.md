# CHUI RMHD integration specification — v02 addendum (corrective pass 03)

The v01 specification (`chui_rmhd_integration_specification_v01.md`,
SHA-256 `794bfdd1…`) is retained unchanged as the historical record. This
addendum states the pass-03 contract. **Evidence state:** SOURCE ONLY,
NOT_RUN, NOT_QUALIFIED.

## 1. Mixed-frame grey four-force (R01, corrected)

To O(v/c) (He, Wibking & Krumholz 2024, arXiv:2407.18304 eqs. 5–6), with
kP = ρκP and kF = ρ(κP + κs):

    G0 = kP (E − aT⁴) + (kF − 2kP) v·F / c²
    G  = kF F / c − kP aT⁴ v / c − kF (v·P) / c − (kF − kP) v E / c

Gas: dE_gas/dt = c G0 and dp/dt = G. Radiation: dE/dt = −ĉ G0 and
dF/dt = −ĉ c G. Pass 02 used −kF vE/c in G. In equilibrium radiation
(E = aT⁴, P = E/3) the corrected drag is −(4/3) kF E v/c.

## 2. Local implicit solve in increments (R02, E04)

Unknowns (T, E) are solved by damped Newton with the flux eliminated:

    F' = [F0 + αĉ (kP aT⁴ v + kF E D·v + (kF − kP) v E)] / (1 + αĉ kF)
    ΔE_gas = α c G0,   Δp = α G,   ρ Δu = ΔE_gas − (p0·Δp/ρ + |Δp|²/(2ρ))

No difference of large totals is formed. The magnetic energy never enters
(face fluxes are bit-identical across the RT stage; this is checked by
`magneticInvariant` in the bridge and by the three-array test).

## 3. Operator ordering (R04): named policy `lie_end_of_interval`

Per coarse source interval: MHD transport (CT) → BH engine → AGN injection →
agreed thermodynamic refresh → RT interval (PD-ARS IMEX, global ledger) →
AGN radiation receipts. This is first order in the RT–MHD splitting. A
symmetric RT(Δt/2)–MHD–RT(Δt/2) policy needs an RT stage before transport
in the time coordinator. It is NOT_IMPLEMENTED, and no deck may claim
second-order coupling.

## 4. Conservation gates (E01)

Isolated grey: global E_gas + (c/ĉ)ΣE_g and p_gas + ΣG/ĉ² (G = F ĉ/c),
summed by deterministic rank-ordered compensated reduction. Gate 1e-9 of
the scale (sources and boundary outflow included). Cosmological RSLA stays
refused.

## 5. Transactions (E03)

RT moments, gas increments, composition transfers and AGN donor receipts
are prepared (fallible, allocating, collective) and published after ONE
unanimous vote (noexcept publication). A refusal leaves every live state
untouched.

## 6. Verification inventory (R10; NOT_RUN)

`tests/unit/test_rmhd_integration.cpp` (repaired fixture, E05) and
`tests/unit/test_rt_bh_agn_pass03.cpp`. Still required and not authored:
radiation-modified magnetosonic wave dispersion, radiative MHD shock, joint
regrid/migration, v28 HDF5 round trip and corruption, 2/4-rank equivalence.

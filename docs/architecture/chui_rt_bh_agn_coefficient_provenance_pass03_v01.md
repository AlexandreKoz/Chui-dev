# CHUI RT/BH/AGN + RMHD — coefficient provenance ledger, pass 03 (v01)

**Evidence state:** SOURCE ONLY. Every coefficient below was compared against
the text of the primary source where that text was reachable from this
session. No numerical result was computed, compiled or run. "VERIFIED" means
the code value or functional form was matched character-for-character
against the cited equation or table. It does **not** mean the model is
scientifically qualified for any CHUI use case. Every model remains
NOT_QUALIFIED.

Verdicts:

* `VERIFIED_PRIMARY`: matched against the primary paper's text or table
  (arXiv PDF or HTML). The SHA-256 prefix of the fetched PDF is recorded
  where a PDF was read.
* `VERIFIED_SECONDARY`: only reachable through a later paper that restates
  it. The original was not read.
* `TRANSCRIPTION_ERROR_FIXED`: the code differed from the primary text and
  was corrected in pass 03.
* `UNVERIFIED`: the primary source could not be reached, or the identifier
  supplied in the input package points to a different paper. The code keeps
  its value, but the coefficient is gated behind reference or unqualified
  admission and is listed as an open risk.
* `TEXTBOOK_NOT_FETCHED`: a standard textbook relation that was not
  re-fetched this pass.
* `NOT_USED`: verified for the record, but no runtime path uses it.

No physical parameter or dataset was invented. Where a source leaves a
parameter free (for example the CLZM recoil angle ξ), the dependent
capability stays refused.

## 1. Radiation

| ID | Quantity (code location) | Code value / form | Source | Verdict |
|---|---|---|---|---|
| PR-RT-01 | He I photoionization σ(E) (`radiation_spectrum.cpp:53`) | Verner eq. 1 with E0=13.61 eV, σ0=949.2 Mb, y_a=1.469, P=3.188, y_w=2.039, y0=0.4434, y1=2.136 | Verner, Ferland, Korista & Yakovlev 1996, ApJ 465, 487; arXiv:astro-ph/9601009, Table 1 (PDF sha `f493c884f2c1c7d1`) | VERIFIED_PRIMARY. Valid E_th = 24.59 eV to 5×10⁴ eV. Data from Samson et al. 1994; quoted accuracy <2% at low E, <10% at high E |
| PR-RT-02 | H I σ(E) (`radiation_spectrum.cpp:73`) | Hydrogenic threshold law, σ0 = 6.30×10⁻¹⁸ cm² | Osterbrock & Ferland 2006 eq. 2.4 | TEXTBOOK_NOT_FETCHED. The Verner H I fit (E0=0.4298, σ0=5.475×10⁴ Mb, y_a=32.88, P=2.963) was read and is available but **not** adopted. Changing it would change existing photo-chemistry results, which requires a separate qualification decision |
| PR-RT-03 | He II σ(E) (`radiation_spectrum.cpp:74`) | Hydrogenic σ0/Z², Z=2 | as PR-RT-02 | TEXTBOOK_NOT_FETCHED. Verner He II: E0=1.720, σ0=1.369×10⁴ Mb |
| PR-RT-04 | Grey mixed-frame energy four-force G0 (`radiation_matter_coupling.cpp`) | kP(E−aT⁴) + (kF−2kP) v·F/c² | He, Wibking & Krumholz 2024b, arXiv:2407.18304 eq. 5 (grey: χE=χP=ρκP, χF=ρκF) | VERIFIED_PRIMARY |
| PR-RT-05 | Grey mixed-frame momentum four-force G | kF F/c − kP aT⁴ v/c − kF (v·P)/c − **(kF−kP)** vE/c | arXiv:2407.18304 eq. 6 | **TRANSCRIPTION_ERROR_FIXED**. Pass 02 used −kF vE/c, an extra −kP vE/c. In equilibrium radiation that gives a drag of −(4/3 kF + kP) E v/c where the correct value is −(4/3) kF E v/c. Fixed in G and in the implicit flux update; test `testEquilibriumRadiativeDragCoefficient` (NOT_RUN) |
| PR-RT-06 | PD-ARS IMEX stage structure | eqs. 28–29, ε=0 tableau | He, Wibking & Krumholz 2024a, MNRAS (doi:10.1093/mnras/stae1244), arXiv:2404.08247 | VERIFIED_PRIMARY. The volume/page number could not be resolved from the fetched text |
| PR-RT-07 | RSLA invariant E_gas + (c/ĉ)E | derived from eqs. 34–35 | arXiv:2404.08247 eqs. 26, 33–35 | VERIFIED_PRIMARY as a derivation. The rendered eqs. 40–41 were ambiguous, so the derivation is from eqs. 34–35 |
| PR-RT-08 | Mixed-frame FLD reference (comment citations) | — | Krumholz, Klein, McKee & Bolstad 2007 | UNVERIFIED. The supplied identifier astro-ph/0611222 resolves to an unrelated paper. Nothing in the code depends on a coefficient from it |
| PR-RT-09 | Speed-of-light reduction ĉ | user parameter | — | Not a coefficient |

## 2. Black-hole supply

| ID | Quantity | Code | Source | Verdict |
|---|---|---|---|---|
| PR-BH-01 | Gravitational-torque rate prefactor and f0 (`bh_supply.cpp:146`) | f0 = 0.31 f_d² (M_d/10⁹)^−1/3; ε_T M_enc form | Anglés-Alcázar et al. 2017, arXiv:1603.08007 eqs. 1–5; Davé et al. 2019 (SIMBA), arXiv:1901.10203 eq. 4 (doi:10.1093/mnras/stz937) | VERIFIED_PRIMARY. SIMBA's ε_T = ε_m α_T = 0.1×5; AA2017 fiducial ε_T = 0.5. Both are user parameters, not hard-coded |
| PR-BH-02 | Torque normalization α_T=5 | — | Hopkins & Quataert 2011 | VERIFIED_SECONDARY (through SIMBA). The supplied arXiv:1002.1079 is a different paper |
| PR-BH-03 | Hot/cold split T = 10⁵ K, caps (3× Eddington torque, 1× Eddington Bondi) | config defaults | SIMBA §2.3 | VERIFIED_PRIMARY |
| PR-BH-04 | Bondi rate 4πG²M²ρ/(v²+c_s²)^3/2 | — | SIMBA eq. 5; Bondi 1952 | VERIFIED_SECONDARY for Bondi 1952 |

## 3. Spin, disk and jets (P1 runtime paths wired in pass 03)

| ID | Quantity | Code | Source | Verdict |
|---|---|---|---|---|
| PR-SP-01 | BZ power P = κ/(4πc) Φ² Ω_H² f(Ω_H r_g/c) (`bh_spin.cpp`) | κ = 0.053 (split monopole) / 0.044 (parabolic); f = 1 + 1.38x² − 9.2x⁴ | Tchekhovskoy, Narayan & McKinney 2011, arXiv:1108.0412 eq. 1 (PDF sha `d9acdd9b`); TNM2010, arXiv:0911.2228 eqs. 4–9 (PDF sha `ae782214`) | VERIFIED_PRIMARY. Φ is the **hemispheric Gaussian-cgs** flux; Heaviside–Lorentz fields need B_G = √(4π) B_HL. α = 8(67−6π²)/45 ≈ 1.38 and β ≈ −9.2 confirmed |
| PR-SP-02 | Ω_H = a c/(2 r_H), r_H = r_g(1+√(1−a²)) | — | TNM2011 | VERIFIED_PRIMARY |
| PR-SP-03 | MAD saturation φ_BH ≈ 47 (`bh_spin` MAD flux cap) | φ = Φ/(⟨Ṁ⟩ r_g² c)^1/2 | TNM2011 eq. 2 | VERIFIED_PRIMARY. Used only as the dimensionless cap of the parameterized flux model; it is not a calibration |
| PR-SP-04 | ISCO radius, E_isco, L_isco (Kerr) | Bardeen–Press–Teukolsky closed form | Bardeen, Press & Teukolsky 1972 | UNVERIFIED primary. The functional form is consistent with Fiacconi et al. 2018 App. B (summary level) |
| PR-SP-05 | Thin-disk spin-up dJ/dt = Ṁ L_isco sign(ĵ·ĵ_d) ĵ | — | Fiacconi et al. 2018, arXiv:1712.00023 eq. 8 | VERIFIED_PRIMARY |
| PR-SP-06 | Lense–Thirring / Bardeen–Petterson alignment torque, implemented as dJ = −(\|J\| h/τ_gm)[sin(π/7)(ĵ×ĵ_d) + cos(π/7) ĵ×(ĵ×ĵ_d)] (conserves \|J_bh\|) | — | Cenci et al. 2021, arXiv:2011.06596 eq. 8 (form after Perego et al. 2009) | PARTIAL. The τ_gm prefactor, the π/7 angles and the torque–reaction structure were read from eq. 8. The session note recording which vector each trigonometric factor multiplies was ambiguous, so the implemented placement is the \|J\|-conserving form, chosen so that only the direction changes. **Re-check eq. 8 against the PDF before qualification** |
| PR-SP-07 | τ_gm ≈ 0.17 ξ^−5/7 α^58/35 M6^−2/35 (f_Edd/η)^−32/35 a^5/7 Myr | ξ = 0.7, α = 0.1 defaults | Cenci et al. 2021 eq. 9 | VERIFIED_PRIMARY |
| PR-SP-08 | R_warp/R_g ≈ 952 ξ^−4/7 M6^4/35 (f/η)^−6/35 a^4/7 | — | Cenci et al. 2021 eq. 3 | VERIFIED_PRIMARY |
| PR-SP-09 | J_d/J_bh ≈ 2.8 α^8/25 M6^−47/25 M_d4^7/5 (f/η)^−7/25 a^−1 | — | Cenci et al. 2021 eq. 5 | VERIFIED_PRIMARY. Used only as the diagnostic warp ratio; the runtime uses the carried vector J_d |
| PR-SP-10 | King et al. 2005 alignment criterion ĵ·ĵ_d ≥ −J_d/(2J_bh) | — | Cenci et al. 2021 eq. 12 (restating King et al. 2005) | VERIFIED_SECONDARY |
| PR-SP-11 | Spin cap a ≤ 0.998 | — | Thorne 1974 (via Cenci 2021) | VERIFIED_SECONDARY |
| PR-SP-12 | Slim-disk luminosity L/L_E = A[0.985/(ṁ_E/ṁ + B) + 0.015/(ṁ_E/ṁ + C)] | A = (0.9663−0.9292a)^−0.5639, B = (4.627−4.445a)^−0.5524, C = (827.3−718.1a)^−0.7060, ṁ_E = 16 L_E/c² | Madau, Haardt & Dotti 2014, arXiv:1402.6995 eq. 3 | VERIFIED_PRIMARY. Validity 10⁻³ < ṁ/ṁ_E < 500 and 0 < a < 0.998, residuals < 7%. Pass 03 refuses evaluation outside this range (clamps the rate and flags it) |
| PR-SP-13 | Radiative efficiency η = 1 − E_isco | — | Cenci et al. 2021 eq. 4 | VERIFIED_PRIMARY |

## 4. Mergers and binaries

| ID | Quantity | Code | Source | Verdict |
|---|---|---|---|---|
| PR-MG-01 | Remnant spin (aligned fit) a_fin = ã + ã ν (s4 ã + s5 ν + t0) + ν(2√3 + t2 ν + t3 ν²) | s4 = −0.1229, s5 = 0.4537, t0 = −2.8904, t2 = −3.5171, t3 = 2.5763 | Barausse & Rezzolla 2009, arXiv:0904.2577 eqs. 1–3, 5, 10–11 (PDF sha `21c39251`) | VERIFIED_PRIMARY for the eq. 3 coefficients and eqs. 1, 5. t2 is derived from eq. 2 (√3/2 + t2/16 + t3/64 = 0.68646). The general-orientation \|ℓ\| (eq. 10) is implemented as s4/(1+q²)²(a1²+a2²q⁴+2a1·a2 q²) + (s5ν+t0+2)/(1+q²)(a1 cos φ1 + a2 q² cos φ2) + 2√3 + t2ν + t3ν². It was checked algebraically to reduce exactly to eq. 1 for equal-mass aligned spins; the eq. 10 text was **not re-read** this pass. Radiated mass is neglected in BR2009 itself (CHUI uses BMR2012 for the remnant mass) |
| PR-MG-02 | Radiated energy E_rad/M = (1 − E_isco(ã)) ν + 4ν² [4p0 + 16p1 ã(ã+1) + E_isco(ã) − 1] | p0 = 0.04827, p1 = 0.01707 | Barausse, Morozova & Rezzolla 2012, arXiv:1206.3803 eqs. 12, 17, 18 (PDF sha `f4bc0155`) | VERIFIED_PRIMARY. **Erratum (ApJ 786, 76) not fetched.** The coefficients stay gated as UNQUALIFIED until the erratum is checked |
| PR-MG-03 | Recoil kick v_m, v_⊥, v_∥ | not implemented | Campanelli, Lousto, Zlochower & Merritt 2007, PRL 98, 231102; gr-qc/0702133 (PDF sha `1bf87fc6`): A = 1.2×10⁴ km/s, B = −0.93, **H = 7.3×10³ km/s**, K = 6.0×10⁴ km/s | VERIFIED_PRIMARY for A, B, H and K. Several secondary compilations quote H = 6.9×10³ km/s; the PRL text gives 7.3×10³. ξ is **not** fixed in the PRL (ApJ 659, L5 not fetched), so the recoil stays **refused**. Nothing is invented |
| PR-MG-04 | Peters 1964 GW inspiral time (5/256) c⁵ a⁴/(G³ m1 m2 M) (`bh_merger.cpp:127`) | — | Peters 1964, Phys. Rev. 136, B1224 | UNVERIFIED (host blocked). Standard result, kept |
| PR-MG-05 | Stellar hardening da/dt = −G ρ H a²/σ, H ≈ 16–18 | H0 = 17.97 (q = 1, circular, low v) | Quinlan 1996, arXiv:astro-ph/9601092 eq. 2, Table 1 (PDF sha `716c4fe8`) | VERIFIED_PRIMARY. H is a user parameter (default 15 retained in config; 17.97 is the cited reference value) |

## 5. AGN feedback

| ID | Quantity | Code | Source | Verdict |
|---|---|---|---|---|
| PR-AGN-01 | Channel efficiencies (thermal, kick, wind, jet) | user parameters | — | Not coefficients. No default is presented as calibrated |
| PR-AGN-02 | BZ-powered jet efficiency (spin_bz jet model) | PR-SP-01 | as PR-SP-01 | VERIFIED_PRIMARY (form). The magnetic flux model (φ ≤ 47 × parameterized MAD fraction) is a user choice, not a calibration |

## 6. Open provenance risks

1. BMR2012 erratum not checked (PR-MG-02).
2. H I and He II use textbook hydrogenic cross-sections, not Verner fits
   (PR-RT-02/03). Adopting Verner would be a separate, qualified decision.
3. Hopkins & Quataert 2011, Peters 1964, Bardeen–Press–Teukolsky 1972 and
   Krumholz et al. 2007: primary text not read.
4. Recoil refused for lack of a primary ξ value.
5. Every coefficient is NOT_QUALIFIED until the qualification campaign runs.

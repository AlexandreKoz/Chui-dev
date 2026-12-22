# Alternative release: rank-2 tangent packets (Phase C)

Code: `src/maker/packets.py`; tests: `tests/test_packets.py`; experiments: `experiments/exp08_packets.py`.

## 1. Prior art (checked on arXiv this session)

- Alard & Colombi 2005 (astro-ph/0406617): phase space as a set of elliptical Gaussian clouds moved by the *analytic solution in the local (quadratic)
  potential*, with periodic remapping. Same transport idea; full-rank smooth clouds, remapped.
- Vogelsberger & White 2011 (1002.3162), geodesic deviation: every particle carries the tangent map ∂z/∂q. F below is that object.
- Hahn & Angulo 2016 (1501.01959), Abel, Hahn & Kaehler 2012 (1111.3944), Sousbie & Colombi 2016 (1509.07720): finite elements of the sheet.
- **Stücker, Hahn, Angulo & White 2020 (1909.00008)**: hybrid sheet / N-body scheme in 3D that switches dense regions to particles with
  geodesic deviation. This is the closest predecessor of the whole mission: *neither the hybrid nor the tangent map is new here.*

What is examined here is narrower: the packet as a *positive, equal-weight, storage-compressing* replacement of k² released samples, with a measured
certificate, against same-lattice and against coarser particles.

## 2. Definition

A block of k×k released samples z_s = (x_s,p_s) of mass m, with label offsets u_s ∈ {(a+½)/k − ½}². Put C = E[uuᵀ] = c_k I₂, c_k = (1 − k⁻²)/12,

    z̄ = E[z_s],   F = E[z_s u_sᵀ] C⁻¹ ∈ R^{4×2},   packet measure  P = Σ_s m δ_{z̄ + F u_s},   δ_s = z_s − z̄ − F u_s .

State: 12 doubles (z̄, F) instead of 4k². Deposit: the k² positive atoms of P, evaluated on the fly; one gather of ∇V and ∇²V per packet.
The packet is a sheet cell with *linear* geometry. Its rank is ≤ 2; a cold sheet has rank exactly 2 or less, and nothing is regularized.

## 3. What is matched (PROVED; `test_moments_and_certificate`)

(a) mass, mean (hence momentum), and E[z uᵀ] are exact; all weights are positive. (b) Σ_samples = F C Fᵀ + E[δδᵀ]: the packet covariance is PSD, of rank ≤ 2,
and *never exceeds* the true one; the second moment is **not** matched: the loss is exactly the covariance of δ. (c) Kinetic energy:
½E|p|² = ½|p̄|² + ½tr(F_p C F_pᵀ) + ½E|δ_p|²: centre, kept internal, lost. A particle at the centre alone would lose the second term too.
The lost term is numerical coarse graining of an ordered velocity gradient, not heat.
*Proof.* Normal equations of least squares: E[δ] = 0, E[δuᵀ] = 0; expand the squares. ∎

**Certificate.** ω² = E|δ|² is computed at release. The label coupling gives W₂(P, samples) ≤ ω, so |∫g dP − ∫g dμ| ≤ Lip(g) ω for every Lipschitz g, *with no
smoothness assumption beyond that*. For g ∈ C³ the vanishing moments improve this: with r = max_s|F u_s|,

    |E g(z_s) − E g(ẑ_s)| ≤ ½ sup|∇³g| r² ω + ½ sup|∇²g| ω² .

*Proof.* Taylor at ẑ_s = z̄+Fu_s: first-order term E[∇g(ẑ_s)·δ_s]; subtract E[(∇g(z̄)+∇²g(z̄)Fu_s)·δ_s] = 0; the remainder of ∇g is ≤ ½sup|∇³g|r². ∎
For the PCS deposit g = W_j has Lipschitz constant ~1/Δ and piecewise-constant third derivative: the bound needs r ≪ Δ to be useful.

## 4. Dynamics

**Theorem C1 (affine exactness, PROVED; `test_affine_hamiltonian_exact_in_discrete_time`).** *If a(x) = a₀(t) + A(t)x on the packet's support, A symmetric, then the
KDK step maps z̄+Fu to z̄⁺+F⁺u with F⁺ = SF, S the (symplectic) matrix of the step; the packet's atoms are the N-body images of its atoms at every step.
Σ⁺ = SΣSᵀ, and FᵀJF is invariant.* *Proof.* The step is an affine map with linear part S = [[1,0],[κA,1]] or [[1,τ],[0,1]]; both satisfy SᵀJS = J. ∎

FᵀJF is one number per packet: the symplectic area per label area of the two tangent vectors. For a sheet with p = ∇S it is 0 and stays 0. It is conserved to round-off by the
scheme in *any* field, because the discrete tidal matrix is symmetric; it therefore certifies nothing about accuracy.

**Theorem C2 (nonlinear residual, PROVED).** *Along the packet, δ_s = (true sample) − (packet atom) in the same field obeys*

    δ_p ← δ_p + κ[a(x_s) − a(x̂_s)] + κR_s,   δ_x ← δ_x + τδ_p,   R_s = a(x̂_s) − a(x̄) − ∇a(x̄)F_xu_s,

*so ω_p ← ω_p + κ(Λω_x + ‖R‖), ω_x ← ω_x + τω_p, |R_s| ≤ ½ L₂|F_xu_s|², L₂ = Lipschitz constant of ∇a* (finite: V'' is piecewise linear in each coordinate for PCS). ‖R‖ is
computable online from four corner gathers. In self-gravity add M̄ω_x as in Theorem 3. *Proof.* Subtract the two updates; Lemma 3a. ∎

**Where it fails.** |F_x| grows by stretching: linearly in time in a steady stream, exponentially before a fold's tidal field relaxes; R grows as |F_x|². At a fold det F_x = 0 is
harmless (no division occurs: this is the merit of a factor over a covariance inverse), but the *curvature* ∂²x/∂q² is largest there, and it is precisely what the packet drops.

## 5. Results (MEASURED; `results/packets_*.json`)

**Prescribed nonlinear field** (stress, PM 128², field frozen at t₀ and followed for one time unit; rms position residual of packet atoms against the true samples).

| t₀ | k | at release | after 1 time unit | certificate (C2 recursion) |
|---|---|---|---|---|
| 1.0 | 2 / 4 / 8 | 5.0e-7 / 4.0e-6 / 1.8e-5 | 1.4e-6 / 1.1e-5 / 4.7e-5 | 4.6e-6 / 2.4e-5 / 1.0e-4 |
| 2.0 | 2 / 4 / 8 | 1.5e-6 / 1.2e-5 / 5.2e-5 | 9.3e-6 / 5.6e-5 / 2.4e-4 | 8.2e-3 / 3.7e-2 / 1.5e-1 |

Residuals grow about like k² to k³ in the block size. The certificate is within a factor 2 to 3 before shell crossing and vacuous after it, for the same reason as
Theorem 3: Λ there is the density of the caustics.

**Shared gravity** (PM 128², N_s = 512, all matter compressed at t = 0, scored at t = 3 against the 2048² reference). Results for release at t = 1 and 2 are within 25% of these.

| state | bytes | stress density / force error | local density / force error |
|---|---|---|---|
| N-body 512² | 8.4 MB | 1.1e-4 / 1.4e-6 | 8.4e-5 / 2.8e-6 |
| packets k = 2 | 6.3 MB | 8.3e-4 / 1.7e-4 | 4.2e-3 / 1.5e-3 |
| **N-body 256²** | 2.1 MB | 4.0e-3 / **3.9e-5** | **2.3e-3 / 7.2e-5** |
| packets k = 4 | 1.6 MB | 4.1e-3 / 8.5e-4 | 2.1e-2 / 7.1e-3 |
| **N-body 128²** | 0.52 MB | 6.2e-2 / **1.2e-3** | **4.7e-2 / 1.6e-3** |
| packets k = 8 | 0.39 MB | 1.7e-2 / 3.5e-3 | 7.6e-2 / 2.7e-2 |
| k = 4, split at 1e-4 | 7.9 / 3.0 MB | 5.3e-4 / 7.3e-5 | 1.4e-3 / 4.9e-4 |

**Time** (run alone, median ms per step, PM 128²): N-body 128² / 256² / 512²: 1.3 / 4.0 / 13.8; packets k = 2 / 4 / 8 (all depositing 512² atoms): 11.1 / 8.6 / 7.9. The k² deposits
dominate: packets of k = 4 cost twice the 256² particles that beat them. Splitting costs one expansion per split packet; nothing is ever recompressed.

## 6. Verdict on packets: FAILED as an economical replacement

- At comparable memory, ordinary coarser particles give a **better force by 20 to 100 times** (k = 4 against 256²) and an equal or better density. On `local` even k = 2,
  with three times the memory of 256², is worse than 256². Only the density of k = 8 on `stress` beats particles of similar memory (by 3.6, at 3x the force error).
- *Why (interpretation).* The midpoint lattice is a periodic trapezoidal rule: for a smooth flow its low-wavenumber error cancels between neighbours. A packet replaces the
  flow by a discontinuous piecewise-linear one. The dropped curvature has the same sign over coherent regions, so its error is of second order in the block size, sits at low wavenumber and
  is amplified by gravity. Matching the first moments inside a block does not restore the cancellation between blocks.
- The certificate does its job as a *switch*: splitting packets whose certificate exceeds 1e-4 recovers a factor 8 to 90 in error, but by turning them back into particles
  (92% and 21% of the mass at t = 3 on `stress` and `local`; 100% and 38% at tolerance 1e-5).
- The information loss is bounded and known at release (W₂ ≤ ω); what fails is economy, not honesty.

Not tested: smooth (non-atomic) packets with an analytic deposit, which would remove the k² deposits; blending between packets, which would turn them back into a continuous
sheet with linear elements. Neither changes the second-order curvature error.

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

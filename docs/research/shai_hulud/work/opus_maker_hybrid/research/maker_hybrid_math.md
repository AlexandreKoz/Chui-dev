# The Maker hybrid: definitions, theorems, error budget

Status tags: PROVED (complete argument here, exact arithmetic), MEASURED, CONJECTURE, FAILED, OPEN.
Tests named `test_*` are in `tests/`. Prior art is listed in §10; no novelty is claimed.

## 1. Setting

Torus T² = R²/Z², PM grid Δ = 1/n_g, grid functions f_j with ⟨f,g⟩_h = Δ² Σ_j f_j g_j. B_m = centred cardinal B-spline of
degree m (B_3: PCS). W_j(x) = B_3(x₁/Δ − j₁) B_3(x₂/Δ − j₂), periodized; Σ_j W_j ≡ 1, W_j ≥ 0.

For a probability measure μ on T²:

    (Tμ)_j = Δ⁻² ∫ W_j dμ        deposit (`deposit_particles`, `deposit_tiles`, `fold_density`)
    φ = 𝒢(Tμ),  φ̂_k = −(Tμ)^_k / |k|²,  φ̂_0 = 0        (`Field.solve`)
    V_μ(x) = Σ_j φ_j W_j(x) = T*φ,   a[μ](x) = −∇V_μ(x)        (`push_particles`, `push_nodes`)

⟨Tμ, ψ⟩_h = ∫ T*ψ dμ. V_μ is C² and piecewise polynomial, so a[μ] is Lipschitz: every map below is well defined. This is
the *actual* discrete force law; nothing is claimed about the Newtonian limit Δ → 0.

**State.** Label measure λ = Σ_s m_s δ_{q_s}, m_s = 1/N_s², q_s = ((i+½)/N_s, (j+½)/N_s). Labels are partitioned in tiles;
A = labels owned by the sheet, A^c = released. Hybrid state: nodal values (d, p) on *live* tiles, atoms (x_s, p_s) for
s ∈ A^c. The carrier is x_h(q) = q + I[d](q), p_h(q) = I[p](q), I = the linear quintic-spline operator with the finite
prefilter of `kernels.FIR_SERIES`. The matter of the model is

    μ_SH = Σ_{s∈A} m_s δ_{(x_h(q_s), p_h(q_s))} + Σ_{s∈A^c} m_s δ_{(x_s,p_s)} .

Positions are lifts to R² (never wrapped); only the stencil index is reduced modulo n_g.

**Time step.** KDK with merged kicks: p^{n+½} = p^{n−½} + κ_n a[μⁿ](xⁿ), x^{n+1} = xⁿ + τ p^{n+½}, κ_0 = τ/2, κ_n = τ; `sync()`
adds the missing half kick. It is applied to nodes, sentinels and atoms with the same field.

## 2. Theorem 1 — the release event (PROVED)

*Let the state be synchronized. Replace A by A \ R and add the atoms (m_s, x_h(q_s), p_h(q_s)), s ∈ R. Then, exactly:*
(i) μ_SH is unchanged as a measure on phase space, hence every weighted observable Σ m_s g(x_s,p_s) is unchanged, in particular
mass, momentum Σ m p, quadrature kinetic energy ½Σ m|p|²; (ii) Tμ, φ, V, a and U = ½⟨Tμ−1, φ⟩_h are unchanged for any deposit
and any field solver that are functions of the spatial marginal; (iii) the represented values on A \ R are unchanged.

*Proof.* (i) The two sums of μ_SH contain the same atoms before and after; only the index set of a sum of identical terms
changes. (ii) follows because these are functions of the marginal. (iii) is Lemma 2. ∎

In floating point (i) holds bit for bit (the atoms are the evaluated samples), (ii) up to the reordering of the deposit sum
(`test_partial_release_event_identities`: ≤ 1e-12 on ρ, 0 to 1e-15 on P, K, U).

What the theorem does **not** say:

- *Not equality with the continuous sheet.* (x_h,p_h)_# (dq restricted to R) differs from the atoms by the quadrature error,
  already present before the event. Release neither adds nor removes it.
- *Not equality of later trajectories.* See Theorem 3: atoms follow a(x_s); sheet samples follow I[a∘x_h](q_s).
- *Not symplecticity.* The map R^{4·#nodes} → R^{4·#atoms} is linear, (d,p) ↦ (I[d], I[p]) at the q_s. For it to pull the
  atomic form Σ_s m_s dx_s∧dp_s back to the nodal form one would need I^T diag(m) I = the nodal mass matrix; the nodal
  equations use *lumped tracer* dynamics (every node is a test particle), for which no such weights exist:
  Σ_s m_s w_a(q_s) w_b(q_s) ≠ 0 for neighbouring a ≠ b. Dimensions differ as well. The event is an isometry between two
  descriptions of the same discrete measure, not a canonical map between phase spaces.

**Counterexample (later coincidence).** 1D, V(x) = εcos(Kx), Kh = 2π, d = p = 0. Every node has a = 0, so the sheet never moves;
the sample at q = h/4 released at t = 0 accelerates with εK. Event equality is exact, the trajectories separate at once.

## 3. Lemma 2 — locality and liveness (PROVED)

*I[d] on a tile depends only on the nodes of the tile and of its eight neighbours. Hence, with live = A dilated by one tile,
the evolution of every represented sample is independent of all nodal data outside live, and those can be deleted.*

*Proof.* A quintic B-spline value on cells 0..7 uses coefficients −2..10; the prefilter has half width 5, so nodes −7..15 are read:
inside [−8, 16). Nodes evolve by a[μ] at their own position and never read the carrier; μ involves only samples of A and atoms. ∎
(`test_locality_bitwise`, `test_dead_geometry_is_unread`.)

*Contrast.* With the frozen global interpolation the coefficient operator is the inverse of a banded matrix: entries decay like
0.43^{|j|} but none vanishes. There "exact liveness" is global; truncating at machine precision needs ≈ 43 nodes. The finite
prefilter trades this for a slightly different, still local and sixth-order, carrier: defect symbol ≤ 1.18(e + 3e-8), e = the
interpolation-error symbol (MEASURED over the whole band, `test_prefilter_symbol_bound`).

Ghosts cost: for a released region the retained perimeter tiles keep one ring of massless tiles (accounted in all results).

## 4. Theorem 3 — stability of the hybrid relative to same-lattice N-body

Let Y, P be the positions and momenta of the N-body run with the same λ, field operator and time step, and X, P' those of the
hybrid's samples (either owner). Norm: ‖f‖² = Σ_s m_s |f_s|². E_xⁿ = ‖Xⁿ−Yⁿ‖, E_pⁿ = ‖P'^{n−½} − P^{n−½}‖.

**Definitions.** For a measure μ let ρ^{23}_j[μ] = Δ⁻²∫B_2(x₁/Δ−j₁−½)B_3(x₂/Δ−j₂)dμ, ρ^{32} symmetric; M[μ] = max_j max(ρ^{23},ρ^{32}).
M̄ = sup_{θ∈[0,1]} M[((1−θ)Y+θX)_#λ]. Λ[μ] = Δ⁻²(max_i max_j |δ_i²φ| + max_j |δ_1δ_2φ|) with φ the potential of μ.

**Lemma 3a (Hessian hull).** |∇²V_μ(x)|_op ≤ Λ[μ] for all x.
*Proof.* B_3'' = B_1(·+1) − 2B_1 + B_1(·−1), so ∂_1²V = Δ⁻²Σ_j(δ_1²φ)_j B_1 B_3, a convex combination; ∂_1∂_2V = Δ⁻²Σ(δ_1δ_2φ)B_2B_2 likewise.
|H|_op ≤ max(|H_11|,|H_22|) + |H_12|. ∎

**Lemma 3b (discrete Loeper estimate).** ‖(a[μ]−a[ν])∘Y‖ ≤ M̄ ‖X−Y‖, μ = X_#λ, ν = Y_#λ.
*Proof.* Let r = T(μ−ν), φ = 𝒢r, D_iφ = δ_iφ/Δ.
(1) B_3' = δB_2 gives ∂_1T*φ(x) = Σ_j (D_1φ)_{j+½} B_2B_3(x), convex weights. Jensen and integration against any probability σ:
‖∇T*φ‖²_{L²(σ)} ≤ Δ²Σ_j[(D_1φ)²ρ^{23}_j[σ] + (D_2φ)²ρ^{32}_j[σ]] ≤ M[σ] ‖Dφ‖_h².
(2) For any ψ, ⟨r,ψ⟩_h = Σ m_s (T*ψ(X_s) − T*ψ(Y_s)) = ∫_0^1 Σ m_s ∇T*ψ(Z_s^θ)·(X_s−Y_s)dθ ≤ ‖X−Y‖ √M̄ ‖Dψ‖_h by (1) with σ = law of Z^θ.
(3) The symbol of D satisfies κ_k² = Σ_i(2/Δ)² sin²(k_iΔ/2) ≤ |k|², so ‖Dφ‖_h² = Σ κ_k²|r̂|²/|k|⁴ ≤ Σ|r̂|²/|k|² = ⟨r,−φ⟩_h ≤ ‖X−Y‖√M̄‖Dφ‖_h.
Hence ‖Dφ‖_h ≤ √M̄‖X−Y‖, and (1) with σ = ν gives the claim. ∎

**Kick defect.** For a retained sample put η_s = I[a∘x_h](q_s) − a(x_h(q_s)), a = a[μ_SH] at the nodes; η_s = 0 for atoms.

**Theorem 3 (PROVED).** *With Mⁿ = M̄ and Λⁿ = Λ[μ_SHⁿ] at step n,*

    E_p^{n+1} ≤ E_pⁿ + κ_n[(Λⁿ+Mⁿ) E_xⁿ + ‖ηⁿ‖],     E_x^{n+1} ≤ E_xⁿ + τ E_p^{n+1},            (★)

*release events leave E_x and E_p unchanged, and E_x⁰, E_p⁰ are the interpolation errors of the initial data.*

*Proof.* I is linear and independent of time and x_h = q + I[d]. The drift of the nodes gives x_h ← x_h + τp_h: no defect. The kick gives
p_h(q_s) ← p_h(q_s) + κI[a∘x_h](q_s) = p_h(q_s) + κ(a(x_h(q_s)) + η_s). Atoms satisfy the same with η = 0. Subtract the N-body kick:
a[μ](X)−a[ν](Y) = (a[μ](X)−a[μ](Y)) + (a[μ]−a[ν])(Y); Lemma 3a bounds the first, 3b the second. Theorem 1 gives the statement on events.
The hybrid deposits exactly the measure X_#λ, so no further term enters. ∎

*Computability.* Λ[μ_SH], ‖η‖ are functions of the run's own state. M̄ involves the unknown Y only through a segment of length E_x:
M̄ ≤ min(M[μ_SH] + C Δ⁻³E_x, Δ⁻²/2), C = sup|∇(B_2B_3)| ≤ 0.84. Inserting the bound itself for E_x closes the recursion:
**(★) is an a-posteriori bound that needs no reference** (`src/maker/bounds.py`, `tests/test_bounds.py`, `exp06`).

**Consequences.**

1. (Solution) E(T) ≤ G(T,0)E⁰ + Σ_n κ_n G(T,t_n) ‖ηⁿ 1_{A_n}‖, G = the product of the cooperative 2×2 matrices of (★).
2. (**What release can and cannot do**) Release sets the *source* η to zero from then on. It never reduces E: the error already
   committed, momentum included, is inherited and amplified by G. A trigger that fires when the committed defect is visible is
   late by construction. This is the mechanism of Call 1's lead anomaly; `exp03` verifies it by intervention.
3. (Prospective form) The displacement error at t+τ_L of a tile released at t is δx + τ_Lδp + O(τ_L²): the signal used by the policy.
4. Refinement obeys the same statement with η replaced by the finer carrier's.

**Quality of the bound (MEASURED, PM 128², N_s = 512).** bound/measured at t = 0.5, 1, 1.5, 2: stress 1.6, 2.4, 4.7, 50; local 1.3, 1.9, 4.8, 88. After shell
crossing Λ+M is the caustic density (≈ 50–170) and the bound grows like exp(√(Λ+M) t): useless at t ≥ 2.5. It is not used online.

**Limits.** The constant depends on Δ through M ≤ Δ⁻²/2. No uniform statement for the singular kernel, and none in 3D, follows.
Same-lattice error is not continuum error (§5).

## 5. Full error budget

Let ν_c be the flow of the *continuum* sheet under the same T, 𝒢 and time step, sampled at the q_s. Against it the N-body lattice has the
additional source ‖∇T*𝒢χⁿ‖, χⁿ = T(Σ_s m_sδ_{Y_c(q_s)} − Y_{c#}dq): the quadrature defect. The same argument gives

    sources per kick = quadrature (all arms, equal at equal N_s) + interpolation η (sheet only, off after release)
    jumps            = E⁰ (initial interpolation) ; ω_r at a release that changes the measure (0 for same-lattice release)
    separate         = time error of KDK (same map in all arms; measured with τ/2) ; PM error (Δ; measured between grids).

If a release replaces the samples of a tile by other atoms with transport plan π (Phase C), E_x⁺ ≤ E_x⁻ + ω_x etc. with ω = the L² cost of π:
the dossier §9.1 event-defect recurrence, here with explicit constants.

Hierarchy MEASURED at t = 3, PM 256²: PM error ≫ quadrature ≈ interpolation (see FINAL_REPORT, "scale of the comparison").

## 6. Lemma 5 — the force ripple is a representation barrier

*For φ_j = e^{ikx_j}, T*φ(x) = S(k) Σ_m [k/(k+K_m)]⁴ e^{i(k+K_m)x} per axis, S(k) = sinc⁴(kΔ/2), K_m = 2πm/Δ. The relative
acceleration amplitude of alias m is |k/(k+K_m)|³ ≈ (kΔ/2πm)³.* (PROVED; `test_force_ripple_symbol`.)

*Proof.* Poisson summation; B̂_3 = sinc⁴ and sin((k+K_m)Δ/2) = ±sin(kΔ/2). ∎

A node lattice of spacing h resolves e^{iK_1x_h(q)} only if h |∂x/∂q| ≲ Δ/3 or so. For h = Δ on undeformed material the nodes see the ripple at
constant phase, and the defect η is the *whole* ripple, independent of the degree of the spline and of h ≥ Δ. Therefore

- η ≈ ripple for h ≥ Δ, a plateau; it falls only for h < Δ/2 (MEASURED: `force_ripple.json`; 1.2e-6, 1.6e-7, 2.0e-8 for local at
  PM 64, 128, 256 with n = n_g: third order in Δ, as the lemma says; n = 2n_g gains 2.8x, 4n_g 19x);
- this is consistent with Call 1's "n ≈ N_p/2 independent of spline degree": the sheet must resolve the mesh, not only the flow;
- a smoother gather at equal force resolution removes it (`exp04 swap`): the early error of the local sheet drops 10x.

The ripple is itself an artifact of the mesh force; the hybrid is being asked to reproduce it because the N-body reference contains it.

*Does it decide the outcome?* Let Q = rms ripple defect / rms quadrature error of the N-body acceleration, from the IC formula alone (`exp04 criterion`). At PM 256² Q = 0.76, 11, 20 for
stress, web, local; the measured x ratios are 0.83, 2.05, 6.1. The order and the failure for Q ≫ 1 are right (`web` was predicted in advance), but the predicted size for `web`
(3 to 6) was wrong: Q ignores that a larger ripple also triggers earlier release, which stops the source in (★). As a complete explanation: CONJECTURE.

## 7. Cost law

c_d, c_g, c_e, c_n = cost per sample of deposit, gather+push, carrier evaluation, per node of push. s = sub (samples per cell and dimension),
f(t) = released mass, γ = ghost+sentinel overhead (1/16 for sentinels). Per step and unit mass:

    N-body c_d + c_g ;   sheet c_d + c_e + (1+γ)c_n/s² .
    R = W_hyb/W_nb = 1 − (1 − c_s/c_p)(1 − f̄) + (policy + events)/W_nb,    f̄ = time average of f.

**Obstruction (PROVED, trivial, but it is the ceiling).** Any representation that deposits the same N_s² samples through the same assignment has
R ≥ c_d/(c_d+c_g). Measured kernels give c_s/c_p ≈ 0.48 at s = 4: *no hybrid of this kind can be 2.1x faster*, and only while f̄ = 0. A larger gain
needs fewer deposited samples, i.e. a better quadrature or an analytic deposit, not fewer nodes.

Memory: peak state = max_t [32 f N_s² + 32(1+γ)(1−f)(N_s/s)²] bytes: the reduction is ≈ 1 − f(T)(1−1/s²): nothing at T when f(T) → 1.

## 8. Comoving extension (derived, not run)

x comoving, a(t) scale factor, canonical momentum per unit mass p = a²ẋ (peculiar velocity v = p/a), Φ defined by ∇²Φ = 4πGρ̄₀δ with ρ̄₀ the comoving
mean density and δ = ρ/ρ̄₀ − 1 from comoving positions; the peculiar potential is Φ/a. Then ṗ = −∇Φ/a, ẋ = p/a², and the KDK step uses
K_n = ∫dt/a, D_n = ∫dt/a² over the (half) step:

    p ← p − K_n∇Φ(x),   x ← x + D_n p .

Everything above holds with κ_n → K_n, τ → D_n: Theorem 1 with canonical momentum (Σmp and Σm p²/2a² are both preserved by an event, since
a is a common factor at synchronized time), Theorem 3 with matrix entries K_n(Λ+M) and D_n (Λ, M in units of 4πGρ̄₀). The static code is a ≡ 1,
4πGρ̄₀ = 1. Looking ahead must use ∫D dK, not τ²/2. In an expanding background the linear amplification of an early defect is D₊(t)-like (∝ a), much
milder than e^t; the *relative* merit of early release must be measured again there (OPEN).

## 9. Candidate unified formalism (Phase D)

A **Maker system** is (L, λ, 𝓡, E, G, 𝓣, C): label space with measure λ; a finite set 𝓡 of representation types r, each with state space S_r, a
positive reconstruction map R_r: S_r → 𝓜₊(T*T²), linear in weights; a common field functional E[Σ R_r] and the flow it generates on every S_r; guards
G ⊂ S; transfer maps 𝓣: S_r → S_r' with declared defect W₂(R_r'(𝓣z), R_r(z)) ≤ ω(z); cost C(z). *Continuous part*: weak Vlasov transport
∂_tμ + {μ, H[μ]} = 0. *Projections*: carrier interpolation (defect η), quadrature (χ), mesh force. *Events*: 𝓣, dimension-changing, isometric on
measures at best. Admissible policy: minimize ∫C dt subject to Σ (sources + jumps) G(T,·) ≤ tol, the right side being (★). This is an accounting
identity plus one stability theorem, not a new dynamics.

**Proposition 9 (piecewise-polynomial structure, PROVED).** *Fix the ownership and the topology. Split configuration space by the hyperplanes
x_{s,i} ∈ ΔZ for all atoms, nodes and samples. On each chamber:* (a) *N-body semi-discrete dynamics is a polynomial ODE of degree ≤ 11, with the
polynomial Hamiltonian ½Σm|p|² + ½Δ²Σ_jρ_jφ_j of degree ≤ 12;* (b) *the hybrid's dynamics is a polynomial ODE of degree ≤ 11 in (nodes, atoms);*
(c) *the KDK map is polynomial;* (d) *release and refinement are linear maps with rational coefficients in floating-point data; the guards are
semialgebraic.* *Globally the vector field is C¹ and piecewise polynomial.*

*Proof.* On a chamber every stencil index is constant and each weight B_3(x_i/Δ−j) is a cubic polynomial, so ρ_j is a polynomial of degree 6 in the
positions (3 per axis; for samples of the sheet, composed with the linear map I). φ = 𝒢ρ is linear in ρ. The acceleration of a point is Σφ_j∂W_j(x):
degree 6 + 5 = 11. H: Σ_jρ_jφ_j is quadratic in ρ, degree 12, and −∂H/∂x_s = m_s a(x_s) because 𝒢 is symmetric. Guards compare sentinel distances (quadratic),
orientation determinants (quadratic) and cell indices (chamber functions). C¹: V is C² in x and ρ is C² in the positions. ∎
(`test_chamber_polynomial`: along a line inside a chamber a degree-11 fit is exact to round-off, a degree-10 fit is not.)

*Explicit small instance.* One particle of mass 1 on a 1D grid, x = (j₀+t)Δ: ρ_j = Δ⁻¹B_3(t−(j−j₀)), φ = 𝒢ρ, a(t) = −Δ⁻¹Σφ_jB_3'(t−(j−j₀)): by symmetry of
𝒢 this is −½ d/dt of the quadratic form ρᵀ𝒢ρ (that is −dU/dx, U = ½Δρᵀ𝒢ρ), a polynomial of degree 5 in t on (0,1) (the mesh self-force).

*Limits.* This is not a global polynomial system: the chamber changes about once per step per particle, the arrangement has O(N) hyperplanes, and
the degree says nothing about stability. For part (b) the nodal force is a[μ](x_a), **not** −∂H/∂x_a / m_a: the hybrid's sheet part is a polynomial system but
not a Hamiltonian one in nodal variables. Making it Hamiltonian is the consistent-mass problem of IX-GRAVITAS (OPEN). Collisionless dynamics is
reversible; no entropy or GENERIC structure is involved: the information lost at an event or by interpolation is numerical.

## 10. Prior art

Lagrangian phase-space elements/sheets: Abel, Hahn & Kaehler 2012; Hahn & Angulo 2016 (adaptively refined phase-space element method, with refinement by
deviation of tracers from the interpolant, the ancestor of the sentinels used here); Sousbie & Colombi 2016 (ColDICE). Hybrid sheet/N-body with release to
particles in halos: Stücker, Hahn, Angulo & White 2020. L² stability of Vlasov–Poisson by optimal transport: Loeper 2006; mean-field limits with
regularized kernels: Lazarovici & Pickl 2017. PM window functions: Hockney & Eastwood. Verified on arXiv this session (title and abstract level): 1111.3944, 1501.01959,
1509.07720, 1909.00008, math/0504140, 1502.04608, 1002.3162, astro-ph/0406617. Hockney & Eastwood is cited from memory.

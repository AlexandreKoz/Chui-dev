# FINAL REPORT — Mission 04: the Maker hybrid

Tags: PROVED (human proof), MEASURED, CONJECTURE, FAILED, OPEN. Generated tables: `results/SUMMARY.md`. Claim by claim: `research/proof_ledger.md`.

## 1. Verdicts

| Question | Verdict |
|---|---|
| **H1** — a causal, one-way sheet→particle hybrid with exact ownership exists and works | **PASS.** Implemented and tested; the release event is exact; the timing of release is causally explained by an intervention |
| **H2** — N-body accuracy at a real saving | **FAIL as a general claim: 1 of 3 initial conditions.** Passes on `stress` (the calibration IC), fails on both held-out ICs |
| **Phase C** — tangent packets as an economical release | **FAILED.** Coarser ordinary particles give a 20 to 100 times better force at the same memory, in half the time |
| **Phase D** — formalism | Written, one structural proposition PROVED; no new dynamics, no closed polynomial system |
| **Lean** | **Nothing compiled.** Human proofs and an uncompiled plan (`formal/lean_plan.md`) |

The original Gate B of Call 1 remains FAILED. This was a new gate, registered before its decisive runs.

**Answer to the primary question.** The adaptive representation buys time, and it buys memory only as long as most matter is unreleased. It keeps N-body accuracy only where the sheet
can follow the *mesh force* as well as particles do. In 2D PM at 4 samples per cell and dimension the saving is 26% (`stress`), 33% (`local`), 17% (`web`), with a hard ceiling near 45%. Density is always as good as N-body. Positions are
as good only on `stress`; on the held-out ICs they are 6.1 and 2.1 times worse.

## 2. Decisive evidence (MEASURED)

Causal hybrid against lean N-body on the same sample lattice at t = 3, frozen policy, 1024² samples, PM 256²:

| IC | role | x error ratio | p | density | force | released | mean released | wall, registered protocol | wall, paired | peak RSS | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stress | calibration (at PM 128²) | **0.83** | 1.18 | 1.000 | 0.999 | 0.86 | 0.21 | 0.726 (0.62–0.79, 5 repeats) | 0.738 | 0.98 | **PASS** |
| local | held out | **6.08** | 14.7 | 1.001 | 1.123 | 0.29 | 0.09 | 0.638 (0.55–0.94, 5 repeats) | 0.665 | 0.90 | **FAIL** (A) |
| web | second held out, addendum 1 | **2.05** | 2.88 | 1.000 | 1.006 | 0.99 | 0.40 | not run | 0.825 | not run | **FAIL** (A; paired time also above 0.80) |

Confirmation at PM 512², 2048²: stress PASS (x 1.11, wall 0.73, peak RSS 0.97); local FAIL (x 2.7, wall 0.69, peak RSS 0.70).

- **Matched-accuracy correction.** To the hybrid's position error on `local`, a smaller N-body run is cheaper: the hybrid costs 1.8 times as much (1.2 at PM 512²). Such an N-body run has a
  worse density, so neither dominates; the registered criterion A decides, and it fails.
- **Never-released sheet.** Costs 0.55 of N-body, but its position error at t = 3 is 75 (`stress`), 320 (`local`) and 208 (`web`) times larger. Release is necessary.
- **Memory.** The peak-memory route needs an absolute peak-RSS ratio ≤ 0.70. It fails on `stress` (0.98, 0.97) and on `local` at PM 256² (0.90); `local` at PM 512² just reaches it (0.70), without the accuracy.
  The absolute numbers contain about 160 MB of Python and Numba in every arm. The solver's own increment is 35 against 41 MB on `stress` and 20 against 43 MB on `local` (PM 256²), 134 against 146 and
  58 against 154 MB (PM 512²): a real reduction where little is released, almost none where most is.
- **Momentum.** The declared secondary criterion (≤ 1.25) holds on `stress` at t = 3, not at t = 2 or 2.5 (1.37, 1.45), nor on the held-out ICs.

## 3. Why: three mechanisms

**(a) Release cannot repair (PROVED + MEASURED).** A release sets the source of new error to zero and keeps the error already committed, which gravity amplifies (Theorem 3). Intervention
(`exp03`, stress, PM 128²): releasing everything at t = 2.5 gives x error 5.6e-6; correcting only the inherited *momentum* at that instant gives 2.0e-7; correcting both gives 4.9e-8, the N-body floor. This
explains Call 1's anomaly that waiting for a visible defect is too late.

**(b) The sheet must resolve the mesh, not the flow (Lemma PROVED, plateau MEASURED).** A PCS-interpolated force carries a ripple of period Δ and relative amplitude (kΔ/2π)³. Nodes spaced
by h ≥ Δ see none of it, whatever the spline degree; particles do. The error falls only for h < Δ/2. Where the lattice's own quadrature error is larger (`stress`) nothing is lost; where it is smaller
(compact or small-scale structure) the hybrid is worse from the first steps. On `local`, releasing *everything* at t = 0.5 already ends 16 times worse than N-body (PM 128²).
Swapping in a smoother force of equal resolution cuts the early sheet error tenfold, and the hybrid reaches the same error (2.5e-8) with a mean released mass of 0.14 instead of 0.63 (`exp04 swap`,
`local`, PM 128², post hoc). It does not close the gap: the best x ratio obtained was 1.5.

**(c) The cost ceiling (PROVED, trivial; MEASURED constants).** Every sample is still deposited. With f̄ the time-averaged released mass and 0.55 the sheet/N-body cost ratio,

    wall ratio = 0.55 + 0.45 f̄ + 0.08 to 0.11 (policy, transfers)

predicts 0.75 / 0.67 / 0.82 against the measured 0.74 / 0.67 / 0.82 for stress / local / web.

## 4. Predictions registered in advance

| | Prediction | Outcome |
|---|---|---|
| P1 | density and force ratios 1.00 ± 0.02 | density yes (PM 256², 512²); force **no** on `local` (1.12) |
| P2 | wall follows the cost law; `local` saves more | yes; the floor is 0.55, not 0.5 |
| P3 | peak memory route fails on `stress` | yes |
| P4 | late release is monotonically worse; t ≤ 1 is safe | first part yes; "safe" **no** on `local` |
| P5 | tighter tolerance buys momentum accuracy | yes (2.8e-8 → 2.4e-8 stress; 8.8e-8 → 2.4e-8 local) |
| Addendum | `web`: gate A fails; x ratio 3 to 6; wall 0.70 to 0.80 | fails A as predicted; **both ranges missed** (2.05; 0.825) |

The a-priori ripple number Q therefore ranks the three cases correctly and predicts pass or fail, but not the size of the error: it ignores that a strong ripple also triggers earlier release
(`web` has released 30% by t = 1.5, `local` 6%). The mechanism in (b) as the *whole* explanation remains a CONJECTURE.

## 5. The scale of the comparison

All these errors are representation errors against a reference **on the same mesh**. Halving the mesh spacing moves positions by 4e-4 to 1.6e-3 and changes the density by 15 to 22% (relative L2 at t = 3, after averaging to a common coarser grid). The
position change is more than 10⁴ times the errors compared above; the time step contributes 4e-7 to 7e-6 (`exp10`). On PM 256², 256² particles (about 1.2 s; density error 4 to 6%) are already limited by the mesh, not by sampling. The experiment
answers whether the hybrid can *equal N-body as an algorithm*; it does not show a physical accuracy gain, and at fixed mesh the cheapest physically equivalent choice is fewer particles.

## 6. Corrections to earlier numbers

1. Call 1's position metric scored labels that coincide with sheet nodes, i.e. true characteristics. It is blind to the interpolation error of the matter actually deposited: at t = 3 (PM 128², n = 128) nodes give
   7.9e-8, mass samples 2.6e-6, 33 times more. Its "2.02e-9 against 1.92e-9 at t = 2" is a nodal comparison (`exp05`).
2. Its N-body control allocated 416 MB of temporaries for the ICs; "17x less peak memory" is about 6x against a lean control (`BASELINE.md`).

## 7. What was built and run

`src/maker`: lean N-body control; quintic sheet with a finite prefilter, so a released region can be deleted exactly after one ring of ghost tiles; the hybrid with single ownership ledger, transactional release and
checkpoint/restart; a causal policy (sentinels, look-ahead, stream proximity); an online-computable error bound; packets. 54 tests. Runs: 80 registered accuracy arms, 101 timing runs, 11 later arms, and experiments 03 to 10.

**Failed or withdrawn along the way**: a claim about the prefilter's defect that was false for well-resolved modes (corrected); a first version of the bound that counted half a kick; sentinels at cell midpoints, which sit on a
symmetry of the ripple and underestimate the defect about 4 times on `local`. Moving them fixes the estimate but does not improve the result at equal released mass, and a 16 times tighter tolerance on `local` still leaves
x at 2.1 times N-body with the wall ratio at 0.85 (single paired run). Tuning the policy does not rescue H2.

## 8. Limitations and code-to-proof gaps

- 2D, static background, one thread, one machine, one mesh force, three ICs, t ≤ 3 (up to about 15 streams). PM 512² timings have 3 repeats; `web` timing 2 repeats, paired protocol only.
- The registered timing protocol was noisy on this shared machine (single repeats on `local` range 0.55 to 0.94). The paired protocol was added afterwards for that reason; both agree within 4%.
- `stress` was also the calibration IC (at PM 128²). Its pass at PM 256² and 512² tests scaling, not generality.
- The online policy *estimates* the defect from four sentinels per tile; it is not certified. The certified bound is loose by 50 to 90 times at t = 2 and vacuous after 2.5.
- Theorem 3 compares with same-lattice N-body, for the regularized mesh force. It says nothing about the continuum, the singular kernel, or 3D. No symplecticity is claimed.
- Not novel: hybrid sheet/N-body release with geodesic deviation is Stücker, Hahn, Angulo & White 2020 (arXiv 1909.00008), in 3D.

## 9. A 3D cost model (estimates, except where a 2D measurement is quoted)

| Per label or sample | 2D (measured setup) | 3D (estimate) |
|---|---|---|
| particle state | 4 doubles | 6 doubles |
| sheet state, 4 samples per node and dimension | 4/16 | 6/64 (+1.6% sentinels) |
| packet state against one particle | 12 / 4 = 3 | 24 / 6 = 4: must beat a lattice refined by 1.59 per dimension |
| PCS stencil | 16 points | 64 points, deposit and gather alike |
| share of a released cube of L tiles kept as ghosts | 1−(1−2/L)²: 75% (L=4), 23% (L=16) | 1−(1−2/L)³: 88%, 33% (nodes only, hence ≤ 1/64 of the matter) |
| samples per cell at the sampling used here | 16 | 64: a 512³ mesh needs 8.6e9 samples, 412 GB as particles, about 6.5 GB as nodes |

Wall ratio = c + (1−c) f̄_w + overhead, with c the sheet/particle cost and f̄_w the released fraction *weighted by work*. Operation counts suggest c ≈ 0.4 to 0.55 in 3D PM.

Why 2D cannot be extrapolated:
- *Against the hybrid*: most mass ends in collapsed structures, and individual time steps concentrate work there, so f̄_w → 1 and the saving vanishes (f̄_w = 0.8, c = 0.5, overhead 0.05 gives 0.95). Production runs use about one particle per
  cell or fewer, not 64. Release surfaces and streams are higher-dimensional.
- *For the hybrid*: with a short-range tree force the particle cost is dominated by force evaluation, which the sheet needs only at its nodes (1/64). Then c could fall far below 0.5. But mechanism (b) then applies to the short-range force. OPEN.

## 10. Next mission, in order

1. **Remove the ripple, then re-run this gate.** Uniform sheet, PM 256², `local` and `web`: (a) current force, (b) smoother gather at equal resolution, (c) the adjoint (Galerkin) force with the Gram matrix from
   `CHECKPOINT_FOR_CALL_2.md` E1. The adjoint force averages over all samples instead of sampling at nodes, so it should filter the ripple (CONJECTURE). *Go* only if the sheet's position error at t = 1 falls below same-lattice N-body on both ICs.
   This is where the present failure points to IX-GRAVITAS; it was not mixed into this comparison.
2. **Deposit fewer samples.** The 0.55 floor is the deposit. A better sheet quadrature or an analytic deposit is the only route past a 45% saving.
3. **Only if 1 passes**: a new held-out IC with a frozen policy, then a 3D prototype with a short-range force.

Do not continue: tangent packets, further tuning of the release policy.

## 11. Reproduce the strongest result

The strongest positive and negative result is the same table. From `experiments/`, with the environment of `RESUME.md` (roughly 30 minutes,
about half of it timing that needs an idle machine):

```bash
python exp01_reference.py local 256 4096 && python exp01_reference.py stress 256 4096 && python exp02_gate.py score main_stress 2 && python exp02_gate.py score main_local 2 && python exp02_gate.py time main_stress 3 && python exp02_gate.py time main_local 3 && python exp02_gate.py summary && python analyze.py
```

The registered campaign ran at commit `1a538d0` (core source hash `6fde105051a211c6`); later commits only add an optional sentinel position and the `web` IC, with unchanged defaults.

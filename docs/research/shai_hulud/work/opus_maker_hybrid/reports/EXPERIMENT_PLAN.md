# EXPERIMENT PLAN — pre-registered before the decisive runs

Machine-readable twin: `experiments/plan.json` (arm lists, thresholds, source hash at freeze). Arms are defined by
`experiments/exp02_gate.py::STAGES`. Anything decided after this file was committed is labeled *post hoc* in the
final report.

## What was already known when this was written (not blind)

All exploration used the **stress** IC (Call 1's three-mode domain-wide collapse), mostly PM 128². Known there: the
policy below gives `x_rms` 1.06x the lean N-body value at t = 3 on the same sample lattice, equal density and force
error, **about 2x its momentum error**, 30% time-averaged released mass and 95% released at t = 3; three informal
single timings at PM 256², N_s = 1024 gave hybrid/N-body wall ratios 0.70, 0.95 (noisy machine; policy not yet
compiled) and 0.67. On the **local** IC only references, N-body errors at PM 128² and the initial-data carrier
error had been looked at; **no sheet, release or policy run of the local IC had been made.**

## Fixed physics and numerics

- 2D periodic static Vlasov–Poisson, box 1, mass 1, `lap(phi) = rho - 1`, `p = dx/dt`, t in [0, 3].
- One PM force for every arm: PCS deposit, continuous Green function -1/k^2, exact-gradient PCS gather.
- KDK, dt = 0.01, merged kicks, one field solve per step; synchronized before every measurement.
- Equal masses 1/N_s^2 at midpoint labels (i + 1/2)/N_s in every arm (sheet samples and particles).
- ICs: `stress` (calibration pattern, domain-wide, 64% multistream mass at t = 3); `local` (held-out: two compact
  anisotropic off-grid blobs in a nearly uniform box). `src/maker/ics.py`.
- References: N-body on the same PM grid and dt; n = 2048 (PM 128), 4096 (PM 256, PM 512), offline only.

## Frozen decision law (calibrated on `stress`, PM 128, N_s = 512 only)

`policy.frozen_causal`: every 5 steps, for every sheet tile, release if
1. predicted defect  max_sentinels |sentinel - carrier| at look-ahead tau = 0.2  >  2.56e-3 r^-4 PM cells
   (r = N_s/ng samples per cell; the exponent is the alias order of the PCS deposit), or
2. the tile meets now or within 0.3 a PM cell with folded mass of any owner, dilated by 2 cells, or
3. its linearized time to caustic is <= 0.3.
No refinement in the primary arm. Node lattice n = N_s/4. No parameter will be changed after seeing `local`.

## Arms

| Stage | PM | N_s | Arms |
|---|---|---|---|
| screen_{ic} | 128 | 512 | N-body, sheet, causal; N-body 256, 768, 1024; fixed release t = 0.5, 1, 1.5, 2, 2.5; sheet n = 256; causal n = 64; tight (tolerance x 0.25); ablations defect-only, geometry-only, refine |
| main_{ic} | 256 | 1024 | N-body, sheet, causal; N-body 512, 768, 1536; sheet n = 512; fixed t = 2; tight |
| density_{ic} | 256 | 256…2048 | sample-density ladder of the released matter at n = N_s/4 and at fixed n |
| fine_{ic} | 512 | 2048 | N-body, sheet, causal (confirmation) |
| dt_{ic} | 128 | 512 | N-body, sheet, causal with dt = 0.005 |

Timing: `arm.py time`, one process at a time on an idle machine, one thread, arms interleaved within each repeat; 5
repeats for the three core arms of `main`, 3 for the others. No reference in the process.

## Observables

x and p errors at 256² common labels; density and force relative L2 on the PM grid; power spectrum error to Nyquist/4;
label-free: momentum density j, momentum-flux trace, mollified marginal f(x, p_x); mass ledger, momentum, K, U, E;
transfer residuals; released mass; label fold fraction **and** multistream mass fraction; wall, CPU, absolute peak RSS,
incremental RSS, state bytes, node/ghost/sentinel/particle steps, field solves.

## Gate H2 (decided for each IC separately on `main`, confirmed or not on `fine`)

At t = 3, causal hybrid against lean N-body with the same N_s:

- **A (accuracy)**: `x_rms` ratio <= 1.25; density and force error ratios <= 1.10. The errors must exceed 3x the
  reference's own error (estimated from the 2048/4096 reference difference and the measured order), else the
  comparison is reported as unresolved.
- **B1 (time)**: median over repeats of the interleaved wall ratio <= 0.80 end to end (set-up included), and at least
  4 of 5 repeats <= 0.80; absolute peak RSS ratio <= 1.05.
- **B2 (memory)**: absolute peak RSS ratio <= 0.70 with wall ratio <= 1.05.
- **M (matched-accuracy correction)**: if the `x_rms` ratio e is above 1, B1 must also hold against
  the N-body cost interpolated on its own ladder to the hybrid's error, `W_nb e^(-2/s)`, s = the measured ladder slope.

PASS = A and (B1 or B2) and M. CONDITIONAL GO = A holds and wall ratio <= 0.90 or peak-RSS ratio <= 0.85, or the gate
is met only at an earlier horizon. FAIL otherwise. Wall ratios within [0.95, 1.05] are ties.
The same table is evaluated at horizons t = 2 and 2.5 (cost up to that time), reported but not decisive.

Declared secondary criterion, not part of the gate: `p_rms` ratio <= 1.25. It is **already known to fail** on `stress`
at PM 128 and will be reported next to the verdict.

## Predictions written down before the runs

- P1. Same-lattice hybrid density and force errors equal the N-body ones (ratio 1.00 ± 0.02): they are sampling errors.
- P2. Wall ratio ≈ 1 - (1 - c_s/c_p) (1 - f) + overhead, f = time-averaged released mass, c_s/c_p ≈ 0.5: `local`
  should win more than `stress`; no arm can get below ≈ 0.5.
- P3. The absolute-memory route B2 fails at t = 3 on `stress` (almost everything released) at every resolution.
- P4. Release later than the first crossing of a tile's neighbourhood is worse than no harm: error grows monotonically
  with release time beyond t ≈ 1.75 on `stress`; release at t <= 1 is safe but forfeits the gain.
- P5. `tight` buys p accuracy at a measurable cost.

The original Gate B of Call 1 stays FAILED; this gate is a different, new gate.

---

# ADDENDUM 1 — a prediction for a second held-out IC (written after the first verdict, before any reference, sheet or hybrid run of `web`)

First verdict: `stress` PASS, `local` FAIL on position accuracy. Post hoc analysis attributes the failure to the ripple of the PM
force, which nodes spaced by h ≥ Δ cannot represent (Lemma 5). It suggests an a-priori number, computed from the IC formula alone:

    Q = rms carrier defect of one PM acceleration / rms quadrature error of the N-body acceleration   (linear state at t = 1)
        (`exp04_force_regularity.py criterion` -> results/ripple_criterion.json)

| IC | Q at PM 128 / 256 / 512 | measured x_rms ratio hybrid/N-body |
|---|---|---|
| stress | 2.3 / 0.76 / 0.52 | 1.06 / 0.83 / 1.11 |
| local | 66 / 20 / 5.9 | 13.6 / 6.1 / 2.7 |
| **web** (unseen) | 39 / 11 / 2.9 | **predicted below** |

`web`: random phases, all modes |k| <= 4, seed 2026, linear rms over-density 0.12 (only N-body runs at PM 128 were looked at, to check
that it collapses: 72% multistream mass at t = 3). The policy is the frozen one, unchanged.

**Prediction** (log-log interpolation of the `local` column in Q): x_rms ratio at PM 256, t = 3 about 4.4, accepted range 3 to 6.
Hence **gate A fails** although the wall ratio is expected in 0.70 to 0.80. Density error ratio 1.00 ± 0.02.
If instead A passes, the ripple explanation is refuted. Stage: `web` (N-body 1024, sheet, causal; PM 256; reference 4096²).

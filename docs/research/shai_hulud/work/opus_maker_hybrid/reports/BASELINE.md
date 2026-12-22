# BASELINE — audit of the frozen prototype (Mission 04, 2026-12-22)

Repository commit at start: `1d8487b`. Frozen package: `../fable_adaptive_vp` (never modified; imported by
path). File hashes: `results/frozen_baseline_sha256.txt`; the vendored breakthrough sources verify against
`vendor/VENDOR_SHA256.txt` (run from `vendor/fable_breakthrough`).

Environment: Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, pytest 9.2.0 (the recorded versions);
4-core Xeon VM (AVX-512), 15 GB; one thread per process.

| Check | Outcome |
|---|---|
| frozen regression suite (run once) | 71 passed, 11.6 s |
| N-body 512², PM 256², 300 steps | E(t=3) = -1.9943288865585662e-06 vs recorded -1.9943288865689746e-06 |
| uniform quintic n=256, 1024² lattice, PM 256² | E(t=3) = -1.9964324217518203e-06 vs recorded -1.9964324217587592e-06 |

The reproduction agrees to 1e-17 absolute (round-off of a different CPU/FFT code path); it is **not**
bit-identical on this machine.

## Findings that change how earlier numbers must be read

1. **The Call 1 N-body memory control was not lean (control defect, not a solver bug).** Its peak RSS is set
   by initial-condition temporaries: `GrowingModeIC(q)` is evaluated on the whole particle set at once.
   Measured here for 2048²: +416 MB peak at construction, +137 MB resident while stepping, state 128 MiB.
   For 1024²: +104 MB against +56 MB. The recorded "17x less peak memory (24 vs 416 MB)" at t = 2 is
   therefore about 6x against a control with chunked initial conditions. The old files are not altered; this
   mission uses a control that builds its state in chunks.
2. **The position error is committed early.** In the recorded ladders `x_rms` grows by 7 between t = 1 and
   t = 3 for every converged N-body arm (e² = 7.4). See `research/maker_hybrid_math.md`.
3. **Call 1 scored positions at labels that coincide with sheet nodes** (`i/256`). Nodes are true characteristics, so that metric does not see the interpolation error
   of the matter that is actually deposited. Frozen solver, PM 128², n = 128, t = 3: 7.9e-8 at nodes, 2.6e-6 at the mass samples (`experiments/exp05_scoring_audit.py`). This mission scores mass samples.
4. Conventions confirmed in source: `p = dx/dt`; total mass 1; `lap(phi) = rho - 1`; kicks of consecutive
   steps are merged, so `sync()` must precede any use of momenta; the sheet deposits midpoint labels
   `(i+1/2)/N` while the N-body control uses node labels `i/N`; the nodal force is the tracer force, not the
   energy gradient; nodal motion does not depend on the carrier except through the common field.

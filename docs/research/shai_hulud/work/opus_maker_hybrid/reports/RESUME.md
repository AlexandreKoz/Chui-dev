# RESUME

All commands run from `experiments/` unless stated. Nothing outside this directory is written except `$MAKER_DATA` (references and per-arm files; regenerable, not tracked).

## Environment

```bash
python3 -m venv --system-site-packages /tmp/maker_venv && . /tmp/maker_venv/bin/activate
pip install numpy==2.5.3 scipy==1.18.1 numba==0.68.1 pytest==9.2.0 matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR=/tmp/numba_cache MAKER_DATA=/tmp/maker_data
```

## Smoke test (one command, about 15 s once compiled; the first run also compiles)

```bash
python experiments/smoke.py
```

## References (offline scoring only; time for one of up to four concurrent jobs)

```bash
python exp01_reference.py stress 128 2048      # 75 s; same for: local, web
python exp01_reference.py stress 256 4096      # 300 s, 0.6 GB; same for: local, web
python exp01_reference.py stress 512 4096      # 270 s, 0.7 GB
```

## Gate (resumable: arms already computed by the current source are skipped)

```bash
python exp02_gate.py score main_stress 2       # accuracy arms, 2 processes
python exp02_gate.py time main_stress 3        # timing arms, idle machine, one at a time
python exp02_gate.py summary && python analyze.py
```

Stages: `screen_*` (PM 128), `main_*`, `core_*`, `density_*` (PM 256), `fine_*` (PM 512), `dt_*`, with `stress` or `local`. After the first verdict: `web`, `v2cal_*`, `v1tol_*`.
`summary PREFIX HASH` keeps the arms of one core source hash only. The tracked files came from `summary gate 6fde105051a211c6` and `summary posthoc 029ebf48d9dfde80`; a plain
`summary` overwrites `gate_*.json` with whatever arms are in `$MAKER_DATA`.

```bash
python exp09_paired_time.py stress 256 1024 3  # paired timing, idle machine; also: local, web
```

## Mechanism experiments (each at most about 2 min)

```bash
python exp03_inherited_error.py stress         # inherited-error intervention
python exp04_force_regularity.py ripple        # force ripple against node spacing
python exp04_force_regularity.py criterion     # a-priori ripple number Q
python exp04_force_regularity.py swap local    # same resolution, smoother gather
python exp05_scoring_audit.py                  # nodal versus material scoring of the frozen sheet
python exp06_stability_bound.py local          # a-posteriori bound against the true deviation
python exp07_sentinel_validation.py local 128  # sentinel against the true defect
python exp08_packets.py self stress            # tangent packets; also: field, self local, time
python exp10_error_scale.py                    # mesh and time-step errors (needs all references)
```

## Where to continue

`FINAL_REPORT.md` §10, item 1: test whether a ripple-free force lets the *uniform sheet* match same-lattice N-body at t = 1 on `local` and `web`. The hook is the force swap in
`exp04_force_regularity.py`; the adjoint force needs a new gather in `src/maker/kernels.py`. Register the prediction before running.

Not in git: references and per-arm files (`$MAKER_DATA`), regenerable with the commands above.

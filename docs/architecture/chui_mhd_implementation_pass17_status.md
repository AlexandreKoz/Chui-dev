# CHUI MHD — Pass 17 consolidated status (17A1 + 17A2 + 17B)

**Date:** 2026-12-21. Branch `claude/trusting-planck-vkt1xg`.
- 17A1 and 17A2 are committed as `6d8d28e`.
- 17B is an uncommitted worktree change on top of `6d8d28e`.

What Pass 17 did not change:
- solver mathematics and numerical tolerances;
- configuration keys and resource caps;
- persisted schema versions (v25/v26/v27/v28 checkpoints, science v6/v7).

The only wire change is the transient, never-persisted migration fragment format v1 → v2,
from 17A2.

**Overall: PARTIAL. Distributed MHD remains NOT_QUALIFIED.** This document is not a
self-certification; independent audit Pass 18 follows.

## Stage ledgers

| Stage | Ledger | Scope |
|---|---|---|
| 17A1 | `chui_mhd_implementation_pass17a1_status.md` | M16-01 migration control seam; M16-05; M16-06 control/registry/borrowed-reservation scope |
| 17A2 | `chui_mhd_implementation_pass17a2_status.md` | M16-02 bounded migration stream; M16-03 governed directed proof; M16-04 pure-migration exact proof; M16-07 measured-cost hooks |
| 17B | `chui_mhd_implementation_pass17b_status.md` | M16-08 collective HDF5 boundaries, adaptive staging and provider identity; M16-09 fixture race and restart/lifecycle diagnosis |

## Execution evidence across Pass 17

- **17A1 and 17A2.** CPU Debug only (MPI and HDF5 were absent then): no new failures against
  baseline.
- **17B.** HDF5, MPI and FFTW were installed with owner authorization.

| Preset | Baseline (`6d8d28e`) | Patched (17B worktree) |
|---|---|---|
| `hdf5-debug` | 257 tests, 30 failed | 257 tests, 30 failed; NEW: none |
| `mpi-hdf5-fftw-debug` | 441 tests, 50 failed | 441 tests, 48 failed; NEW: none; FIXED: `integration_mhd_face_flux_collective_mpi_np2/np4` |

The MPI preset build is the first real MPI compile and link of the 17A1/17A2 MPI-guarded code.
No MPI test regressed. No 17A-specific multi-rank fixture exists, so those paths stay
IMPLEMENTED_UNVALIDATED for MPI.

## Unresolved inherited IDs (explicit)

| ID | Remaining work | Owner pass |
|---|---|---|
| M16-02 | Receiver decodes directly into preadmitted candidate lanes; remove native record populations and the one-record inbound assembly; tighten the outbound-image admission budget | follow-up of 17A2 |
| M16-03 | Joint preadmission of the full physical live set; geometry-assurance gather and directory bounding | follow-up of 17A2 |
| M16-04 | Regrid parent-boundary flux and G07 ≤ 1e-9; scheduler, radiation and species coverage in the exact proof; non-magnetized path still debug-gated | follow-up / Pass 23 |
| M16-05 | Remaining items in the 17A1 ledger | follow-up of 17A1 |
| M16-07 | Calibration of measured MHD cost | Pass 25 |
| M16-08 | Per-operation agreement and fault fixture for collective snapshot header/particle sections; snapshot file-lifecycle fault fixture; shrink held staging lease to the agreed piece | follow-up of 17B |
| M16-09 | Production-workflow fixtures (v26/v25/v27/v28, v7 face on/off, v6; 1/2/4 ranks; fail-closed cases; marker preservation) | follow-up of 17B |
| M07-03 / G08 | Snapshot header/particle collective agreement (same as M16-08) | follow-up of 17B |
| M12-04 / M12-05 | Not found under these IDs in repository documents; UNKNOWN beyond the 17B I/O scope | audit Pass 18 to restate |
| `integration_mhd_amr_mpi_restarts:138` | Numerical prolongation failure (`MhdAmrSynchronizer::prolongPatch`), not I/O | Pass 23 |
| `integration_mhd_production_lifecycle` | MP02 phase+scratch budget exceeded (`requested_bytes=117504 > safe_limit_bytes=32768`), not I/O | MP02 owner |

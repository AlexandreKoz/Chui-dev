# Phase 0: lead preparation

You are the lead. Work alone and start no other sessions. On the PC, use the main checkout on `swarm/integration`.
In the cloud, use the branch `swarm/phase0` and open a draft pull request into `swarm/integration`.
Show the owner a short plan first. Pause for the owner after steps 1, 3 and 4.

1. **Baseline.** Confirm the base is `2d3f359` plus this kit. Build and test every CPU preset, one at a time.
   Save commands, results and failures in `docs/swarm/baseline.md`.
2. **Register.** Create `docs/swarm/register.md` with one row per requirement: 24 baryonic families, every MHD gate,
   every RT/BH/AGN capability and 56 expanded-physics rows. Columns: prefixed ID, order, source written, reachable,
   tested, validated, performance measured. Check that every row has an order.
3. **Startup guards**, each with a test that fails first:
   - Refuse `mhd.enabled=true` with `enable_cooling=true` and the `legacy_cooling` backend. The owner has decided this.
     Propose a replacement backend for `configs/cosmo_cube/cube_mhd_ref_v01.param.txt`; the owner approves it.
   - Refuse multi-rank radiation runs whose snapshot layout resolves to a collective single file. Name `sharded` as
     the workaround. This is temporary: order A10 builds the real output.
4. **Contracts.** Write `docs/swarm/contracts.md`: cell identity after regridding, step acceptance and retry, source
   transactions, memory leases, restart schema numbers. Describe what the code does now and what each order may change.
5. The audits read `6eee1a5`; mark anything PR #169 already closed. Read `docs/swarm/orders/`, correct anything the code contradicts, and tell the owner whether phase 1 can start.

## After phase 0

You issue orders, merge and keep the register. You do not write physics code.

- On the PC, tell the owner which `swarm.sh start` or `swarm.sh review` command to run next. In the cloud, follow
  `docs/swarm/cloud.md`.
- Branches are merged by you on the PC, by the owner in the cloud. Every finished order must be covered by a full
  `mpi-hdf5-fftw-debug` run. One run on a trial merge of several finished orders may cover them all. Report any
  regression.
- Any order may add its own test registrations to `CMakeLists.txt`. Otherwise only you edit `CMakeLists.txt`, config files, `runtime_capabilities.cpp`, schema numbers and the ledgers.
- Write each later order from the plan's queue, in the same format, before its lane needs it.
- The owner alone merges to `main` and pushes.

# Memory measurement, RUN 0 at 16^3 (2 January 2027)

Order A24. This records how the numbers were taken so they can be repeated. It is not a redesign.

## Method

- Code: `swarm/integration` 5007361f (before the early release of the retry copy), `mpi-hdf5-fftw-release`, plus the
  probe in `memory_measurement_20270102/probe.patch`. The probe is never committed to `src/`.
- Deck: RUN 0, 16^3, PM 32, `numerics.global_step_max_retries = 2`, 4 ranks on 4 CPUs, default glibc settings.
- Each run resumes the same checkpoint (step 896, or 960 for the fixed grid) from a run that started at the initial
  conditions: `seg.sh NAME RESTART_STEP LAST_STEP [VAR=value ...]`.
- Each rank writes one line at every stage entry, and one line per stage and step holding the sample with the highest
  resident size seen in that stage (sampled every 100 ms). All values on a line are read together: resident and
  proportional size from `/proc/self/smaps_rollup`, live heap (`uordblks + hblkhd`) and freed-but-kept heap
  (`fordblks`) from `mallinfo2`, and the governor's reserved, committed and accounted bytes.
- Each step, each rank writes patches, cells and faces per level, and its particle count. Faces are `3 n^2 (n+1)` per
  patch, so faces shared by two patches are counted twice.
- Tables: `stagetab.py RUN FIRST_STEP LAST_STEP`.

Limits. Ranks are not sampled at the same instant, so a sum over ranks is an upper bound on what the node held at one
moment. A stage shorter than 100 ms is mostly seen only at its entry. `fordblks` includes pages that are not resident.
A resumed run holds less than a run from the initial conditions at the same cell count, so compare variants with each
other, not with full runs.

## Cells, patches and faces (summed over 4 ranks)

| step | level | patches | cells | faces |
|---|---|---|---|---|
| 897 | 1 | 59 | 30,208 | 101,952 |
| 897 | 2 | 39 | 19,968 | 67,392 |
| 897 | 3 | 8 | 4,096 | 13,824 |
| 944 | 1 | 52 | 26,624 | 89,856 |
| 944 | 2 | 91 | 46,592 | 157,248 |
| 944 | 3 | 39 | 19,968 | 67,392 |
| 944 | 4 | 8 | 4,096 | 13,824 |

Total gas cells: 54,272 at step 897 and 97,280 at step 944. Dark matter particles: 4,096. Particle count per rank is in
the raw census lines.

## Per stage, steps 896 to 944, default settings

MB summed over ranks, each rank at its highest resident sample in that stage. "Reserved" is the governor's accounted
total without the fixed 256 MiB safety reserve per rank.

| stage | RSS | PSS | live heap | free kept | reserved (governor, minus safety) |
|---|---|---|---|---|---|
| hydro_update | 968 | 872 | 703 | 369 | 958 |
| source_terms | 904 | 808 | 591 | 426 | 563 |
| rebalance | 885 | 789 | 578 | 412 | 551 |
| gravity_kick_pre | 882 | 786 | 544 | 446 | 516 |
| drift | 882 | 786 | 562 | 428 | 535 |
| force_refresh | 882 | 786 | 562 | 428 | 535 |
| output_check | 881 | 784 | 581 | 407 | 554 |
| end_step | 881 | 784 | 581 | 407 | 554 |
| gravity_kick_post | 880 | 784 | 578 | 407 | 550 |
| analysis_hooks | 880 | 784 | 578 | 407 | 550 |
| post_step | 880 | 784 | 578 | 407 | 550 |

Highest resident sample of each rank over all these steps, summed: 967 MB.

## Allocator variants, steps 897 to 926

| run | highest resident per rank, summed | `hydro_update` live heap | freed-but-kept at that point |
|---|---|---|---|
| default | 712 MB | 606 MB | 208 MB |
| `MALLOC_ARENA_MAX=1` | 715 MB | 626 MB | 189 MB |
| `malloc_trim(0)` after each step | 690 MB | 599 MB | 209 MB |

- One arena alone does nothing for the peak. The earlier 27 to 29% saving with three settings together therefore comes
  from the mmap and trim thresholds, not from the arena count. That split has still not been measured directly.
- Trimming after each step lowers the highest resident size by about 3%. It lowers the memory held between steps more.

## Fixed grid, 50 steps

Resumed at step 960 with regrid switched off (probe only): 111,616 gas cells on every step. MB summed over 4 ranks,
each rank at its highest sample in the step.

| step | resident | live heap | freed but kept |
|---|---|---|---|
| 961 | 733 | 634 | 300 |
| 970 | 853 | 732 | 386 |
| 980 | 945 | 670 | 462 |
| 990 | 958 | 751 | 473 |
| 1000 | 997 | 687 | 517 |
| 1009 | 1141 | 774 | 628 |

- Resident memory grows by about 400 MB in 49 steps with the same cells. It had not levelled off.
- Live heap moves between about 630 and 780 MB without a steady rise. The growth follows the freed-but-kept memory of
  the C library. This points to retention and fragmentation, not a leak, but 50 steps cannot rule out a slow leak.

## Where the "37 GB" figure came from

It was not measured. An earlier estimate took the measured slope of about 7.5 KB of resident memory per gas cell at
16^3 and multiplied it by about 7.1 million cells (64^3 with the 16^3 run's 27 times as many cells as the base grid),
giving about 55 GB. A partial heap profile named owners for about 18 GB of that. The difference, 37 GB, was "memory
without a named owner" in that arithmetic only. The later full-segment profile names almost all of the 16^3 total, so
37 GB should not be quoted as a quantity. The 55 GB is still an extrapolation from 16^3 and 32^3.

## Fixed mmap threshold, same 50 fixed-grid steps

`MALLOC_MMAP_THRESHOLD_=131072`, nothing else changed. Setting it also stops glibc from raising the threshold on its own.

| step | resident, default | resident, threshold | freed but kept, default | freed but kept, threshold | live heap, threshold |
|---|---|---|---|---|---|
| 961 | 733 | 637 | 300 | 78 | 718 |
| 970 | 853 | 671 | 386 | 98 | 777 |
| 980 | 945 | 689 | 462 | 125 | 759 |
| 990 | 958 | 704 | 473 | 127 | 755 |
| 1000 | 997 | 719 | 517 | 125 | 768 |
| 1009 | 1141 | 776 | 628 | 135 | 827 |

MB summed over 4 ranks. At step 1009 resident memory is 32% lower. It still rose by about 140 MB over the 49 steps,
while live heap rose by about 110 MB, so a slower growth remains and is not explained. Live heap can exceed resident
memory because untouched pages are not resident. Results with this one setting alone have not been compared bit for bit.

## Top five memory users, 16^3 at 111,616 cells (1.21 GB, default settings)

From the heap profile of a segment with regrid, rebalance and restart writes:

| rank | user | GB |
|---|---|---|
| 1 | freed memory the C library keeps | 0.33 |
| 2 | gas, particle and composition state, with regrid and rebalance staging | 0.13 |
| 3 | code and libraries (does not grow with the problem) | 0.12 |
| 4 | global-step retry copy | 0.11 |
| 5 | gravity communication arena, composition face records and patch geometry (tied) | 0.10 each |

## Proposed design for the largest (not implemented)

Call `mallopt(M_MMAP_THRESHOLD, 131072)` once at program start, on glibc only, and not when the user has already set
`MALLOC_MMAP_THRESHOLD_`. It changes where large blocks come from and no arithmetic. Before it is accepted: compare
restarts bit for bit with and without it, time it on an idle machine (large blocks then cost page faults each time they
are allocated), and repeat the fixed-grid run.

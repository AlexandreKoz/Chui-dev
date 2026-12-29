# Memory admission follow-up (order A14, part)

Buffers that are now reserved from the `MemoryGovernor` before they are allocated. A refusal on one rank is raised on
all ranks. No config, restart or snapshot schema changes, and no results change.

| Buffer | Owner label | Size |
| --- | --- | --- |
| AGN refinement all-gather receive buffer | `hydro.amr_regrid.agn_refinement` | added to the existing lease: at most one transport round |
| Non-MHD AMR remote donor list, requests and donor table | `hydro.distributed_amr.composition_donor_list` | `CompositionFluxAccumulator::remoteDonorListBytes` |
| Restart-set manifest metadata | `restart.set_manifest_metadata` | `io::restartSetMetadataBytes` (grows with world size) |
| 21 cm collision table | `observables.collision_table` | `16 x file bytes + 4096` while loading, then what the parsed table retains |

**Donor limit (owner, 28 December 2026).** The donor list has a counted limit of its own, the same as the MHD
composition buffers of B2: `(16 L + 188)` B per active cell plus `(16 L + 152)` B per remote cell plus `32 L` B per
rank, `L` = lanes. Face records repeat a donor once per stage and subcycle, so the id list is compacted while it is
built and never holds more than two entries per remote cell.

**Interface changes (additive).** `CompositionFluxAccumulator::requiredRemoteDonorIds(remote_cell_count)`,
`remoteDonorListBytes`, `admitRemoteDonorList`; `agnRefinementAdmissionBytes`; `io::restartSetMetadataBytes`;
`ObservablePipeline` takes an optional `MemoryGovernor*`, which must outlive it.

**Still not admitted.** Composition face records on the non-MHD AMR path, the marker read on restart load, radiation
exchange and topology tables, the closing-kick and particle ID maps, time-step row maps, and the generic controller's
donor callbacks.

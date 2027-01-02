# Halo and subhalo catalogue (P-04)

## What a run writes

With `analysis.enable_halo_workflow = true`, every science snapshot is followed by a catalogue of the same accepted
state in `<output_directory>/<run_name>/analysis/`:

- `<halo_catalog_stem>_step_<N>.json`, format `cosmosim_halo_catalog_v3`;
- `<halo_catalog_stem>_step_<N>.tracers`, the dark matter, star and black hole IDs of each subhalo, which the next
  catalogue reads to link subhalos.

Each file is written under a temporary name and renamed. A failure on any rank stops the run on all ranks, and a
catalogue that cannot be written leaves no tracer file.

## Method

SUBFIND (Springel et al. 2001, section 4) with the baryon extension of Dolag et al. (2009, section 3), written from
those papers.

- Groups: friends-of-friends on dark matter, linking length `halo_fof_linking_length_factor` times the mean dark
  matter spacing, periodic. Gas cells, stars and black holes join the group of their nearest dark matter particle. A
  group needs `halo_fof_min_group_size` dark matter particles.
- Density: SPH kernel over 32 neighbours, separately for dark matter, gas and stars (black holes count with the stars),
  then added. The smoothing length is never below the softening.
- Candidates: members are added in order of falling density, searching 20 neighbours; the 3 nearest denser ones mark
  peaks and saddle points. The smaller branch at a saddle point is a candidate.
- Unbinding: kinetic energy of the peculiar velocity plus Hubble flow about the lowest-potential member, in proper
  units, relative to the mean velocity; Plummer-softened potential of the candidate's own members (pair softening is
  the larger one); gas adds its thermal energy. Magnetic and cosmic-ray energy are not counted. One pass removes at most
  a quarter of the members with positive energy, the most unbound first. Up to 2000 members the potential is an exact
  pair sum, above that an octree with opening angle 0.5.
- A subhalo needs 20 bound members, counting every species. Each leaf gas cell is one member, whatever its level,
  with its mass, centre, velocity, thermal energy and the gas softening. Covered cells and ghosts are not members.
- Links: the score `1 / (1 + rank^0.5)` of the 16 most bound dark matter, star and black hole particles
  (Springel et al. 2021, equation 112). The primary descendant and progenitor take the largest score. Mergers give a
  shared descendant, splits a shared progenitor; no link is made from position or order.

## Fields

Groups: `group_id`, `dark_matter_count`, `member_count`, `mass_code`, `mass_by_species_code` (dark matter, gas, star,
black hole), `first_subhalo`, `subhalo_count`. Subhalos: `subhalo_id`, `group_id`, `parent_id` (0 for the main one),
`depth`, `central`, `progenitor_id` (0 if none), `bound_mass_code`, `mass_by_species_code`, `centre_comoving`,
`velocity_peculiar`, `member_species` (0 dark matter, 1 gas, 2 star, 3 black hole) and `member_ids`, most bound first.
A gas member's ID is its gas cell ID, which refinement changes. IDs are unsigned 64-bit: stars and black holes
born in a run have the top bit set, and a gas cell may carry the same number as a particle, so read `member_ids`
together with `member_species`, with a reader that keeps all 64 bits. Top level: `previous_step_index`, `descendants`
(pairs of earlier and present subhalo ID) and `subhalos_with_stars`.

## Limits

- The members are gathered and analysed on one rank. That rank reserves 1024 bytes per member before the gather, and
  the run stops if the memory budget refuses.
- Links come from the latest earlier step in the same directory that has its catalogue and was written with the same
  configuration hash. `chui run --resume` into another output directory copies the latest such catalogue up to the
  checkpoint's step, with its tracer file, from `analysis/` beside the checkpoint. A checkpoint moved away from its
  run directory has none beside it, and the resumed run starts without links.
- With fixed root blocks (`numerics.amr_root_block_cells > 0`) gas cell IDs, and so the gas members, match on every
  rank count. With `0` each rank cuts its own root patch and the IDs of gas members can differ between rank counts.
  Dark matter, star and black hole IDs do not depend on it, and links use only those.
- The assembling rank's peak C++ heap stays below the 1024 bytes a member it reserves in the registered cases (up to
  about 810 bytes a member, in `test_halo_catalogue_mpi.cpp`); MPI's own buffers are not counted.
- Very fast unbound material can shift the mean velocity of a candidate enough to remove bound members early. This is
  a property of the published unbinding.
- Subhalos on exactly mirror-symmetric data can exchange equal gas cells between rank counts, because round-off breaks
  the tie.
- No comparison with an external finder has been made.

## The older v2 planner

`HaloWorkflowPlanner` still writes the FoF-only `cosmosim_halo_catalog_v2` for callers of the library; a run does not
call it. Its merger-tree plan lists halos and links none.

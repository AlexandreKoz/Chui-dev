# Initial conditions for the cosmological gas decks

`make_cosmo_ics.py` makes `cosmo_cube_ics.hdf5` for these periodic cosmological decks: `cosmo_cube`,
`cosmo_cube/cube_effective_multiphase_tng_like_v01`, `cosmo_cube/cube_mhd_ref_v01`,
`chui_part2/cosmo_cube_part2`, `chui_part3/cosmo_cube_part3`, `chui_final/cosmo_cube_final` and
`chui_final/cosmo_cube_wss09_experimental_final`.

It does not cover zoom decks (monofonIC has no zooms; MUSIC2 does) or isolated galaxy and cluster decks
(monofonIC only makes periodic cosmological boxes).

## Use

Build monofonIC at revision `31df2a4` outside this repository (it needs FFTW, GSL, HDF5 and a Fortran compiler):

```bash
git clone https://bitbucket.org/ohahn/monofonic.git && cd monofonic && git checkout 31df2a4
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_PANPHASIA=OFF && cmake --build build -j4
```

Then, with Python, NumPy and h5py:

```bash
python3 tools/monofonic/make_cosmo_ics.py --monofonic <monofonic>/build/monofonIC \
  --monofonic-source <monofonic> --deck configs/cosmo_cube.param.txt --work-dir <directory outside the repository>
```

Run the deck from the directory that holds the file. The file records the monofonIC revision, seed, gas
temperature and both monofonIC configs under `/InitialConditionSource`.

## What the file contains

- Cosmology, box size and start epoch (`a_begin = 0.04`, z = 24) come from the deck.
- 64^3 gas cells and 64^3 dark-matter particles by default (`--grid`), seed 12345 (`--seed`).
- Gas: one cell per lattice site, density and velocity from monofonIC's Eulerian grid fields.
- Dark matter: second-order LPT particles from the same random field, on a lattice staggered by half a cell from
  the gas cell centres.
- Radiation and neutrino mass are off, matching CHUI's flat matter-plus-Lambda background.
- Eisenstein-Hu transfer function. Gas starts by following the dark matter, with no separate baryon
  fluctuations and no relative velocity.
- Uniform gas temperature of 12 K (`--temperature`), a textbook estimate of adiabatic cooling after
  decoupling. monofonIC provides none. Neutral gas, mean molecular weight 1.22.

## Checking the placement

`tests/python/test_monofonic_ics.py` also runs monofonIC itself when `CHUI_MONOFONIC` (the executable) and
`CHUI_MONOFONIC_SOURCE` (its checkout) are set, and checks that gas and dark-matter fields have no relative shift.

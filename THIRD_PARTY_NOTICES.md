# Third-party notices

CHUÍ's own source code, build files, tests, configuration decks, tools and
documentation are released under the [MIT License](LICENSE). The repository
contains no third-party code or data.

CHUÍ can use external scientific datasets, listed below. They are **not part
of this repository**, not attached to releases and not included in source
packages, and the MIT License grants no rights to them. Each user acquires
them from their original publishers with a checksum-pinned workflow:

```bash
python3 -I tools/chui_data/chui_data.py fetch chui_data
```

See [`docs/chui_data_staging.md`](docs/chui_data_staging.md) for the
workflow. [`tools/chui_data/dataset_registry.json`](tools/chui_data/dataset_registry.json)
is the machine-readable record of the evidence summarized here, and
[`tools/chui_data/data_sources.md`](tools/chui_data/data_sources.md) has
the full provenance.

## Bundled source code

No third-party source code is included or compiled into CHUÍ. External
libraries (HDF5, FFTW, MPI, OpenMP, pybind11, CUDA) are found on the build
system.

## How the licensing evidence is classified

| Class | Meaning |
|---|---|
| Verified software licence | A licence text, pinned by SHA-256, that covers the software repository or package that distributes the data. |
| Explicit data licence | A licence stated for the data files themselves. |
| Publicly available scientific data | Data published or distributed by their authors for scientific use, without an explicit licence. |
| Unresolved redistribution permission | The right to redistribute the exact file, or CHUÍ's conversion of it, has not been established. |

A dataset may be redistributed with CHUÍ only once its redistribution status
is "permitted". As of 2026-12-20, no dataset has an explicit data licence, so
every one is unresolved and kept out of Git.

## External datasets

| Dataset (file in `chui_data/`) | Original sources | Cite | Verified software licence | Publicly available | Redistribution |
|---|---|---|---|---|---|
| Stellar yields (`nugrid_fryer12delay_w7_chui_ssp_yield_table_v1.txt`) | NuGrid yields and W7 SN Ia yields, distributed by NuPyCEE | Pignatari et al. 2016, ApJS 225, 24; Ritter et al. 2018, MNRAS 480, 538; Iwamoto et al. 1999, ApJS 125, 439; Côté et al. 2017 | NuPyCEE: BSD-3-Clause, © 2014–2016 NuGrid Team | Yes, published with the papers | Unresolved: the BSD-3 licence is not established to cover the published yield data or the CHUÍ conversion |
| Stellar ionizing light (`bpass_v2.2.1_bin_chab100_*_v1.txt`, two files) | BPASS v2.2.1 binary spectra, HDF5 repackaging at zenodo.org/records/6338460 | Eldridge et al. 2017, PASA 34, e058; Stanway & Eldridge 2018, MNRAS 479, 75 | None | Yes | Unresolved: the repackaging states CC BY 4.0; the BPASS team's own terms are reported as CC BY-NC 4.0 (not checked at source) |
| AGN ionizing spectrum (`fg20_intrinsic_agn_lb43p3_1um_2kev_chui_agn_sed_table_v1.txt`) | Krawczyk et al. 2013 mean quasar SED (journal machine-readable table), extended as in Faucher-Giguère 2020 | Krawczyk et al. 2013, ApJS 206, 4; Faucher-Giguère 2020, MNRAS 493, 1614; Lusso et al. 2015; Steffen et al. 2006 | None | Yes | Unresolved: no explicit data licence |
| Stellar winds (`sb99_z014_genevav00_chui_ssp_wind_table_v1.txt`) | Starburst99 output (Geneva v00 tracks, Z = 0.014), run by J.-G. Kim and distributed with pyathena | Leitherer et al. 1999, ApJS 123, 3; Leitherer et al. 2014, ApJS 212, 14; Ekström et al. 2012 | pyathena: MIT, © 2019 J.-G. Kim and C.-G. Kim | Yes | Unresolved: no terms for Starburst99 output |
| UV background (`fg20_treecool_eff_rescaled_heating_rates_068.dat`) | Faucher-Giguère (2020) TREECOOL, heating rescaled by 0.68, from the authors' official package | Faucher-Giguère 2020, MNRAS 493, 1614; Gaikwad et al. 2020 | None | Yes, distributed by the authors for scientific use | Unresolved: no explicit data licence |
| Metal cooling (`wss09_hm01_z0-8.989_chui_metal_cooling_table_v1.txt` and `wss09_hm01_z0-8.989_hm05treecool_chui_metal_cooling_table_v1.txt`) | Wiersma, Schaye & Smith (2009) cooling tables, version 100422, as repackaged by SWIFT | Wiersma, Schaye & Smith 2009, MNRAS 393, 99 | None | Yes, distributed by the authors and by SWIFT | Unresolved: no explicit data licence |
| HM01 UV background (`hm01_treecool_cloudy0702_hm05_galaxy_v1.dat`) | Haardt & Madau spectrum from the CLOUDY 07.02 data directory, integrated by CHUÍ into TREECOOL rates | Haardt & Madau 2001; Ferland et al. 1998 (CLOUDY) | CLOUDY 07.02: zlib-style permissive licence, © 1978–2007 G. J. Ferland | Yes | Unresolved: the CLOUDY licence is not established to cover the bundled spectrum data |
| Metal-ion rates, C02 (`chui_metal_ion_rates_v1_C_O_Si_Fe_unverified.txt`) | Gnat & Ferland (2012) ion-by-ion cooling efficiencies, and fits from D. A. Verner's atomic-data archive | Gnat & Ferland 2012, ApJS 199, 20; Voronov 1997, ADNDT 65, 1; Verner & Ferland 1996, ApJS 103, 467; Arnaud & Raymond 1992, ApJ 398, 394; Aldrovandi & Péquignot 1973; Shull & van Steenberg 1982; Arnaud & Rothenflug 1985 | None | Yes, published supplement and openly distributed compilations | Unresolved: no explicit data licence for the composite's sources |

The C02 table is also declared scientifically **unverified**. Its limitations
are recorded in
[`tools/chui_data/c02_provenance_pt.md`](tools/chui_data/c02_provenance_pt.md)
(Portuguese) and in the registry.

## Before 2026-12-20

From 2026-11-18 to 2026-12-20, six of these tables were committed under
`chui_data/` by an earlier owner decision. They were removed from the tracked
tree on 2026-12-20 without rewriting history, so they remain in the Git
history of earlier commits. That history is not a licence to redistribute
them.

## Other data in the repository

- `resources/stellar_evolution/` and `resources/instruments/` contain
  synthetic tables generated for CHUÍ. They are covered by the MIT License.
- Test fixtures under `tests/` are synthetic and written for CHUÍ. The only
  test that can read a real dataset (`unit_c02_metal_ion_dataset`) does so
  only when `CHUI_C02_TABLE` names a user-local copy; otherwise it runs its
  synthetic cases. Files under `validation/` are CHUÍ input decks, contracts
  and CHUÍ-generated results. All of these are covered by the MIT License.
- `docs/research/` contains research material by the CHUÍ author, covered by
  the MIT License unless a file states otherwise.

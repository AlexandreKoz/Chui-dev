# Third-party notices

CHUÍ's own source code, build files, tests, configuration decks, tools and
documentation are released under the [MIT License](LICENSE).

This file lists material in the repository that CHUÍ did not author. The MIT
License does **not** grant rights to it. Each item keeps the terms of its
original authors. Detailed provenance (URLs, SHA-256 checksums, conversion
steps) is in [`tools/chui_data/data_sources.md`](tools/chui_data/data_sources.md)
and [`tools/chui_data/dataset_registry.json`](tools/chui_data/dataset_registry.json).

## Bundled source code

No third-party source code is compiled into CHUÍ. External libraries (HDF5,
FFTW, MPI, OpenMP, pybind11, CUDA) are found on the build system and are not
included in this repository.

## Physics data tables in `chui_data/`

These tables were converted into CHUÍ's text formats from published datasets.
Whoever redistributes the files, or the outputs derived from them, must
respect the original terms and cite the original publications.

**Redistribution status.** For most of these tables, the original authors
state no licence, and the right to redistribute them has **not been
confirmed**. The registry records `license_to_redistribute_confirmed: false`
for every entry. Until it is confirmed, do not assume these files may be
reused under the MIT License. Every table except the C02 ion-rate composite
can be regenerated from its public source with
[`tools/chui_data/fetch_and_convert.sh`](tools/chui_data/fetch_and_convert.sh);
the C02 build procedure is described in
[`chui_data/README_C02_provenance.md`](chui_data/README_C02_provenance.md).

| File | Derived from | Cite | Upstream terms |
|---|---|---|---|
| `nugrid_fryer12delay_w7_chui_ssp_yield_table_v1.txt` | NuGrid stellar yields as distributed by NuPyCEE | Pignatari et al. 2016, ApJS 225, 24; Ritter et al. 2018, MNRAS 480, 538; Iwamoto et al. 1999, ApJS 125, 439; Côté et al. 2017 (NuPyCEE) | The NuPyCEE repository is BSD-3-Clause, © 2014–2016 NuGrid Team. Whether that licence covers the published yield tables is not confirmed. |
| `sb99_z014_genevav00_chui_ssp_wind_table_v1.txt` | Starburst99 output (Geneva v00 tracks, Z = 0.014), run by J.-G. Kim and distributed with pyathena | Leitherer et al. 1999, ApJS 123, 3; Leitherer et al. 2014, ApJS 212, 14; Ekström et al. 2012 | The pyathena repository is MIT-licensed, © 2019 J.-G. Kim and C.-G. Kim. Terms for Starburst99 output are not confirmed. |
| `fg20_treecool_eff_rescaled_heating_rates_068.dat` | Faucher-Giguère (2020) UV background, TREECOOL format, heating rescaled by 0.68 | Faucher-Giguère 2020, MNRAS 493, 1614; Gaikwad et al. 2020 for the rescaling | No licence stated. |
| `hm01_treecool_cloudy0702_hm05_galaxy_v1.dat` | Haardt & Madau spectrum distributed in the CLOUDY 07.02 data directory, integrated to TREECOOL rates | Haardt & Madau 2001; Ferland et al. (CLOUDY) | No separate licence stated. |
| `wss09_hm01_z0-8.989_hm05treecool_chui_metal_cooling_table_v1.txt` | Wiersma, Schaye & Smith (2009) element-by-element cooling tables, version 100422 | Wiersma, Schaye & Smith 2009, MNRAS 393, 99 | No licence stated. |
| `chui_metal_ion_rates_v1_C_O_Si_Fe_unverified.txt` | Composite of published ion-by-ion cooling efficiencies and ionization and recombination fits for C, O, Si and Fe (see [`chui_data/README_C02_provenance.md`](chui_data/README_C02_provenance.md)) | Gnat & Ferland 2012, ApJS 199, 20; Voronov 1997, ADNDT 65, 1; Verner & Ferland 1996, ApJS 103, 467; Arnaud & Raymond 1992 | Redistribution not confirmed; the provenance file advises against republishing the Gnat & Ferland data in a public repository. The coefficients are also marked scientifically unverified. |

## Other data in the repository

- `resources/stellar_evolution/` and `resources/instruments/` contain
  synthetic tables generated for CHUÍ. They are covered by the MIT License.
- `docs/research/` contains research material by the CHUÍ author, covered by
  the MIT License unless a file states otherwise.

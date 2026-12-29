#!/usr/bin/env bash
# Reproducible acquisition + conversion of the CHUI external physics data
# (D5, 2026-11-04; C02 and official FG20 source added 2026-12-20). Nothing
# here builds or runs CHUI.
#
# Usage: tools/chui_data/fetch_and_convert.sh <output_dir>
#   (or: python3 tools/chui_data/chui_data.py fetch chui_data)
# Requires: curl, python3 (>= 3.9), h5py + numpy (WSS09 conversion only),
#           git (Starburst99 sample outputs from pyathena).
# Every SOURCE file is checked against its pinned SHA-256; a mismatch aborts
# (an upstream file changed: re-review before using it). The last step checks
# every registered product against tools/chui_data/dataset_registry.json, so a
# successful run reproduces each table byte for byte (verified 2026-12-20).
# The products are external data: never commit them (THIRD_PARTY_NOTICES.md).
set -euo pipefail
OUT=${1:?usage: fetch_and_convert.sh <output_dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
RAW="$OUT/raw"
mkdir -p "$RAW" "$OUT"

fetch() {  # url file sha256
  local url=$1 file=$2 sum=$3
  if [ ! -f "$RAW/$file" ]; then curl -fsSL --retry 3 -o "$RAW/$file" "$url"; fi
  echo "$sum  $RAW/$file" | sha256sum -c --quiet - || { echo "checksum mismatch: $file" >&2; exit 2; }
}

NUPY=https://raw.githubusercontent.com/NuGrid/NuPyCEE/master
fetch $NUPY/yield_tables/agb_and_massive_stars_nugrid_MESAonly_fryer12delay.txt \
  agb_and_massive_stars_nugrid_MESAonly_fryer12delay.txt f2edf5ea29ed12d602022ae3605892b7cd0d4642eaf46945d813b2bdc9f002a1
fetch $NUPY/yield_tables/sn1a_i99_W7.txt sn1a_i99_W7.txt 352bb0b3d885c411a217f8242c7be792f5055d7444c2c802ed6601b11a33b39f
fetch $NUPY/LICENSE NuPyCEE_LICENSE 1ef5f600c55dc71d774028185104339473ddecebdaeccb7e513ddc2d9d49a3b5
# FG20: the authors' official package (galaxies.northwestern.edu/uvb-fg20/,
# served through the Northwestern WordPress CDN). The member is extracted as
# bytes and pinned; it equals the ChemistryKernels.jl mirror used before.
fetch https://galaxies.northwestern.edu/files/2020/10/fg20_102720_rescaled.zip fg20_102720_rescaled.zip \
  587a27854de50c95d79901b514d9acee421119ca41ff483eaeea84b6d695d49d
python3 -I -c 'import sys,zipfile
open(sys.argv[3],"wb").write(zipfile.ZipFile(sys.argv[1]).read(sys.argv[2]))' \
  "$RAW/fg20_102720_rescaled.zip" fg20_treecool_eff_rescaled_heating_rates_068.dat \
  "$RAW/fg20_treecool_eff_rescaled_heating_rates_068.dat"
echo "4bfc5d9bd6f0541addd01256ac20b5e6bc8a7aa5fc8849b9cbdf34cb0882b313  $RAW/fg20_treecool_eff_rescaled_heating_rates_068.dat" | sha256sum -c --quiet -
fetch https://virgodb.cosma.dur.ac.uk/swift-webstorage/CoolingTables/EAGLE/coolingtables.tar.gz \
  eagle_coolingtables.tar.gz 228ec92871e8170a181ca5fb80a591b33daec4475a30b9482419f127670a1543
if [ ! -d "$RAW/pyathena" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 --filter=blob:none --no-checkout \
    https://github.com/jeonggyukim/pyathena "$RAW/pyathena"
  git -C "$RAW/pyathena" checkout -q HEAD -- data/sb99/Z014_M1E6_GenevaV00_logdt_10Gyr LICENSE.md
fi
# pyathena MIT licence text (licence evidence, THIRD_PARTY_NOTICES.md)
echo "33c607d3d3a4e34ca870606803febe3d0d32f4fbe49da6b72f8f2b46b89fb8ce  $RAW/pyathena/LICENSE.md" | sha256sum -c --quiet -
SB=$RAW/pyathena/data/sb99/Z014_M1E6_GenevaV00_logdt_10Gyr
echo "24aaa7b2f8bfca859a40cc11de7296c7fc5b34663b5d26c673c0be41a7e0397f  $SB/Z014_M1E6_GenevaV00_logdt_10Gyr.power1" | sha256sum -c --quiet -
echo "33f661447dcf788e82e5cd4b700d073ecd615452580928877c1eb87b66bac854  $SB/Z014_M1E6_GenevaV00_logdt_10Gyr.input1" | sha256sum -c --quiet -

# Order C12: BPASS v2.2.1 binary SSP spectra (stellar RT source tables). The
# Zenodo record is a third-party HDF5 repackaging of the BPASS release.
fetch "https://zenodo.org/records/6338460/files/SSP_Spectra_BPASSv2.2.1_bin-imf_chab100.hdf5?download=1" \
  SSP_Spectra_BPASSv2.2.1_bin-imf_chab100.hdf5 f2074c363e46b9ada87f1c59cc2fab20bbd65dc873a66cfbd16c520cc4a2a76c
python3 -I "$HERE/convert_bpass_ssp.py" --input "$RAW/SSP_Spectra_BPASSv2.2.1_bin-imf_chab100.hdf5" \
  --luminosity-output "$OUT/bpass_v2.2.1_bin_chab100_chui_ssp_group_luminosity_v1.txt" \
  --sed-output "$OUT/bpass_v2.2.1_bin_chab100_z002_csf300myr_chui_ssp_sed_table_v1.txt"
# Order C12: Krawczyk et al. 2013 mean quasar SED (journal machine-readable
# table) for the FG20 intrinsic AGN spectrum (AGN RT source table).
fetch https://content.cld.iop.org/journals/0067-0049/206/1/4/revision1/apjs468686t2_mrt.txt \
  krawczyk2013_apjs468686t2_mrt.txt f410a83387b9f8d928ee1baa6ec0aa1c0e32e4b1df5c49a6b5a408247966dcbb
python3 -I "$HERE/convert_fg20_agn.py" --mean-sed "$RAW/krawczyk2013_apjs468686t2_mrt.txt" \
  --output "$OUT/fg20_intrinsic_agn_lb43p3_1um_2kev_chui_agn_sed_table_v1.txt"
# D1 yields
python3 -I "$HERE/convert_nugrid_yields.py" \
  --massive "$RAW/agb_and_massive_stars_nugrid_MESAonly_fryer12delay.txt" --ia "$RAW/sn1a_i99_W7.txt" \
  --output "$OUT/nugrid_fryer12delay_w7_chui_ssp_yield_table_v1.txt" \
  --citation "Pignatari et al. 2016 ApJS 225 24; Ritter et al. 2018 MNRAS 480 538; Iwamoto et al. 1999 ApJS 125 439; NuPyCEE (Cote et al. 2017)" \
  --license "NuPyCEE BSD-3-Clause (c) 2014-2016 NuGrid Team" --net-yield-sum-tolerance 0.02 --ia-untracked exclude
python3 -I "$HERE/validate_ssp_yield_table.py" "$OUT/nugrid_fryer12delay_w7_chui_ssp_yield_table_v1.txt" \
  --massive "$RAW/agb_and_massive_stars_nugrid_MESAonly_fryer12delay.txt" --ia "$RAW/sn1a_i99_W7.txt"
# D2 winds
python3 -I "$HERE/convert_sb99_winds.py" --power1 "$SB/Z014_M1E6_GenevaV00_logdt_10Gyr.power1" \
  --input1 "$SB/Z014_M1E6_GenevaV00_logdt_10Gyr.input1" --metallicity 0.014 \
  --citation "Leitherer et al. 1999 ApJS 123 3; Leitherer et al. 2014 ApJS 212 14 (Geneva v00 tracks, Ekstrom et al. 2012); run by J.-G. Kim (pyathena)" \
  --license "pyathena MIT License (c) 2019 J.-G. Kim & C.-G. Kim; Starburst99 output" \
  --output "$OUT/sb99_z014_genevav00_chui_ssp_wind_table_v1.txt"
# D3 UVB (validated in place) and WSS09 metal cooling
python3 -I "$HERE/validate_treecool.py" "$RAW/fg20_treecool_eff_rescaled_heating_rates_068.dat" \
  --expect-sha256 4bfc5d9bd6f0541addd01256ac20b5e6bc8a7aa5fc8849b9cbdf34cb0882b313
mkdir -p "$RAW/eagle" && tar xzf "$RAW/eagle_coolingtables.tar.gz" -C "$RAW/eagle"
python3 -I "$HERE/convert_wss09_metal_cooling.py" "$RAW"/eagle/coolingtables/z_[0-9].[0-9][0-9][0-9].hdf5 \
  --output "$OUT/wss09_hm01_z0-8.989_chui_metal_cooling_table_v1.txt" \
  --license "No licence stated by the authors (WSS08 page; SWIFT webstorage mirror); not redistributed" \
  --uv-background "HM01+CMB (Haardt & Madau 2001), CLOUDY 07.02, optically thin, ionization equilibrium"
python3 -I "$HERE/validate_metal_cooling_table.py" "$OUT/wss09_hm01_z0-8.989_chui_metal_cooling_table_v1.txt" \
  --sources "$RAW"/eagle/coolingtables/z_[0-9].[0-9][0-9][0-9].hdf5
cp "$RAW/fg20_treecool_eff_rescaled_heating_rates_068.dat" "$OUT/"
# D6 (2026-11-18) HM01-consistent TREECOOL: integrate the exact spectrum
# CLOUDY 07.02 'table HM05' reads (the WSS09 UVB), validate the method on the
# authors' HM12 spectrum/rate pair, then bind WSS09 to the derived TREECOOL.
fetch https://data.nublado.org/cloudy_releases/c07_02/c07.02.01.tar.gz c07.02.01.tar.gz \
  9aeed6a9096e70fd021224d07b61b539049660a69b4311fb90d31fda2b5832b8
fetch https://www.ucolick.org/~pmadau/CUBA/Media/UVB.out hm12_UVB.out \
  a708586ead551202c068b049d48afa87b96695c5a5d12253e9b9bbb74efd75dc
fetch https://www.ucolick.org/~pmadau/CUBA/Media/photorates.out hm12_photorates.out \
  b831cc1537f86d24f2bcdf99fe7ea6a2ea239d761ee673d433e85c8d6756a06b
mkdir -p "$RAW/cloudy" && tar xzf "$RAW/c07.02.01.tar.gz" -C "$RAW/cloudy" c07.02.01/data/haardt_madau_galaxy.dat \
  c07.02.01/license.txt
# CLOUDY zlib-style licence text (licence evidence, THIRD_PARTY_NOTICES.md)
echo "3124faa1b65622f9d5fd2a8f581a545669256e6599a89009757c012e35e6d4dd  $RAW/cloudy/c07.02.01/license.txt" | sha256sum -c --quiet -
python3 -I "$HERE/convert_hm_spectrum_treecool.py" "$RAW/hm12_UVB.out" --format cuba_uvb --zmax 10 \
  --reference-photorates "$RAW/hm12_photorates.out" --reference-tolerance 0.07
HM01_TREECOOL_SHA=1621b3c5d8894d94ad9afca5dca4f81ca7e33d126f023b812782b1f1d71b862e
python3 -I "$HERE/convert_hm_spectrum_treecool.py" "$RAW/cloudy/c07.02.01/data/haardt_madau_galaxy.dat" \
  --format cloudy_hm05 --expect-spectrum-sha256 50fb788ee6c35b97a9703489bee792b9fd6777abdbf39da0576a13d465dc6d04 \
  --identity "HM01 galaxies+quasars (Haardt & Madau 2001; 2005 revision) as used by CLOUDY 07.02 'table HM05' (WSS09), CMB excluded" \
  --source "https://data.nublado.org/cloudy_releases/c07_02/c07.02.01.tar.gz sha256 9aeed6a9096e70fd021224d07b61b539049660a69b4311fb90d31fda2b5832b8, member c07.02.01/data/haardt_madau_galaxy.dat (identical in c07.02.00)" \
  --license "Spectrum supplied by F. Haardt to the CLOUDY project (2005) and distributed in the CLOUDY 07.02 data directory; no separate licence stated" \
  --output "$OUT/hm01_treecool_cloudy0702_hm05_galaxy_v1.dat"
python3 -I "$HERE/validate_treecool.py" "$OUT/hm01_treecool_cloudy0702_hm05_galaxy_v1.dat" --expect-sha256 "$HM01_TREECOOL_SHA"
python3 -I "$HERE/convert_wss09_metal_cooling.py" "$RAW"/eagle/coolingtables/z_[0-9].[0-9][0-9][0-9].hdf5 \
  --output "$OUT/wss09_hm01_z0-8.989_hm05treecool_chui_metal_cooling_table_v1.txt" \
  --license "No licence stated by the authors (WSS08 page; SWIFT webstorage mirror); not redistributed" \
  --uv-background "HM01+CMB (Haardt & Madau 2001), CLOUDY 07.02, optically thin, ionization equilibrium" \
  --uv-background-treecool-sha256 "$HM01_TREECOOL_SHA"
# C02 (2026-12-20): metal-ion ladder rebuilt from its published sources.
# Gnat & Ferland 2012 ion-by-ion efficiencies: the AAS machine-readable tables
# (datafile1F..), byte-identical copies in the pikarpov/CoolingCurve
# repository (the AAS journal host is not scriptable). Verner's atomic-data
# archive supplies the Voronov, Verner & Ferland, power-law, hdr and
# Arnaud & Raymond fits. The builder pins every input and the output SHA-256.
GF=https://raw.githubusercontent.com/pikarpov/CoolingCurve/master/IonByIon
mkdir -p "$RAW/gnat_ferland" "$RAW/verner"
for pair in C:c44bcf1694ec56b10e39c42306667ca30f2fbcd2f77d5c698e7004d2be8f7e53 \
            O:9281e9c3bed00ea86a3065fcbcd1b9120c191d331dd0f13cb14c8d95f20e3165 \
            Si:426c7e44d8631fbf9fbe2c5ee89a8153cf89f2f0e8303d48c944995dbce46284 \
            Fe:8fbab3ff116d05209afab7d3788e89e7ee20ce9825aabf82ecbe03f5ccf57d15; do
  fetch "$GF/${pair%%:*}.txt" "gnat_ferland/${pair%%:*}.txt" "${pair#*:}"
done
VERNER=https://www.pa.uky.edu/~verner/dima
fetch $VERNER/col/cfit.dat verner/cfit.dat 470ea3078c64159eece6a469314dde2356e2d6ccaf618f4eaecb46649d61a5cd
fetch $VERNER/rec/table1.dat verner/table1.dat 2382f6896fe58ee1da58c9bd563fd7d02c0d94410dbd4150767eed26a54f5091
fetch $VERNER/rec/pl.dat verner/pl.dat 666258903b068ec2d942be7758f5e3d0c2f0207657ec46de38adca65ab8fed79
fetch $VERNER/rec/ar1.dat verner/ar1.dat e934f581e8fb28443a2789924bf49bf6d0632c1d8e2ed2ba6059cf3ee2fa0e3c
fetch $VERNER/rec/hdr.dat verner/hdr.dat 81780904ce47e46856e617c8a0e5d93aee1f7eb6613e508064d803e38a58c26d
fetch $VERNER/rec/ar2.dat verner/ar2.dat 867c3932bcd0f44bdcea0f5d6b6a0188204386284a916f3909087dde41c303e8
python3 -I "$HERE/build_c02_metal_ion_rates.py" --gnat-ferland "$RAW/gnat_ferland" --verner "$RAW/verner" \
  --output "$OUT/chui_metal_ion_rates_v1_C_O_Si_Fe_unverified.txt"
python3 -I "$HERE/validate_metal_ion_rate_table.py" "$OUT/chui_metal_ion_rates_v1_C_O_Si_Fe_unverified.txt" \
  --expect-sha256 633a66ee793e686ff932dd891fb7ac8f1e198924582a7fcf3b57ce5afa6c2d00 --gf12-dir "$RAW/gnat_ferland"

sha256sum "$OUT"/*.txt "$OUT"/*.dat
# Every registered product must now be present with its registered bytes.
python3 -I "$HERE/chui_data.py" verify "$OUT" --require-all

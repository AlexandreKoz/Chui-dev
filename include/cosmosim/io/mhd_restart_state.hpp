#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "cosmosim/core/simulation_state.hpp"

namespace cosmosim::io {

// Exact-restart magnetic authority group of the MHD checkpoint schema
// cosmosim_restart_v26 (CHUI-MHD-REF v1.0 section 13.2 with compatibility
// amendment R1: v25 is the existing nonmagnetic dual-energy schema and is
// never reused for magnetic fields).
//
// Group /state/mhd (group attribute schema_version = 1):
//   patch_id                 uint64[P]
//   geometry_generation      uint64[P]
//   refinement_level         uint8[P]
//   face_dims_xyz            uint32[P,3]   (cell counts nx, ny, nz)
//   patch_origin_comoving    float64[P,3]
//   cell_width_comoving      float64[P,3]
//   face_offset_x/_y/_z      uint64[P+1]   (exclusive prefix sums, [0] = 0)
//   face_flux_x/_y/_z_comoving float64[sum]
// Attributes: reference_contract (string), coefficient_table_sha256 (string),
// divergence_max_norm (float64), scale_factor (float64),
// magnetic_units = "code_comoving_lorentz_heaviside", face_flux_contract.
//
// STATUS (pass 02): wired into writeRestartCheckpointHdf5 /
// readRestartCheckpointHdf5 as the magnetized schema cosmosim_restart_v26
// (= v25 + this group, covered by the canonical payload SHA-256). Flux lanes
// are written and read in <= 8 MiB hyperslabs directly from / into the
// canonical lanes. Canonical dataset spelling: face_flux_{x,y,z}_comoving
// (REF 13.2 "_comov" is rejected, not aliased). UNVALIDATED (NOT_RUN).

inline constexpr std::string_view k_mhd_restart_schema_name = "cosmosim_restart_v26";
inline constexpr std::uint32_t k_mhd_restart_schema_version = 26U;
inline constexpr std::uint32_t k_mhd_restart_group_schema_version = 1U;
inline constexpr std::string_view k_mhd_restart_magnetic_units = "code_comoving_lorentz_heaviside";
// Bounded HDF5 staging per rank (CHUI-MHD-PERF v1.0 section 12, MP08).
inline constexpr std::uint64_t k_mhd_restart_chunk_bytes = 8ULL * 1024ULL * 1024ULL;
// Sanity bound on the per-rank patch table checked before any allocation.
inline constexpr std::uint64_t k_mhd_restart_max_patches_per_rank = 16777216ULL;
// Numerical reference contract written to /state/mhd/@reference_contract.
inline constexpr std::string_view k_mhd_restart_reference_contract = "chui-mhd-ref-v1.0";

struct MhdRestartGroupMetadata {
  std::string reference_contract;
  std::string coefficient_table_sha256;
  double divergence_max_norm = 0.0;
  double scale_factor = 1.0;
  // Pass 04 (M03-03): a rank of a magnetized run that owns no leaf patch
  // writes a VALID empty group (zero patch rows, offset tables {0}, empty
  // flux lanes, identical contract/provider/units attributes) marked with the
  // attribute empty_rank = 1. Only the run-wide writer sets this; an empty
  // face state is refused otherwise. Readers accept zero rows only with the
  // marker and reject the marker on a non-empty table (corruption).
  bool allow_empty_rank = false;
};

// What a reader requires before admitting the magnetic state.
struct MhdRestartExpectation {
  std::string reference_contract;
  std::string coefficient_table_sha256;  // empty = provider without a table
  double scale_factor = 1.0;
  double scale_factor_relative_tolerance = 1.0e-12;
  double divergence_tolerance = 1.0e-11;
};

// Write /state/mhd into an open HDF5 file (hid_t passed as int64 to keep this
// header free of hdf5.h). Validates the storage first (MagneticFaceSoa::
// isConsistent, finite values); writes flux lanes in <= 8 MiB hyperslabs
// directly from the canonical lanes (no full mirror copy).
// Pass 06: `group_path` selects the destination ("/state/mhd" for v26
// checkpoints, "/MHD/FaceFlux" for the optional v7 science face-flux output;
// one missing parent group is created).
void writeMhdRestartGroup(std::int64_t hdf5_file,
                          const core::MagneticFaceSoa& faces,
                          const MhdRestartGroupMetadata& metadata,
                          std::string_view group_path = "/state/mhd");

// Read and FULLY validate /state/mhd into a fresh MagneticFaceSoa (version,
// contract, units, table SHA, scale factor, shapes, offsets P+1 monotone from
// 0, checked counts, finite values, unique patch ids, recomputed per-patch
// discrete divergence <= tolerance). Throws std::runtime_error with the prefix
// MHD_RESTART_SCHEMA_MISMATCH; the caller swaps the result into
// SimulationState only after every other restart group has also validated.
[[nodiscard]] core::MagneticFaceSoa readMhdRestartGroup(std::int64_t hdf5_file,
                                                        const MhdRestartExpectation& expected,
                                                        MhdRestartGroupMetadata* metadata_out,
                                                        std::string_view group_path = "/state/mhd");

// Pass 06 (M03-10): certified oriented face-flux INITIAL CONDITIONS
// (CHUI-MHD-REF section 10). File contract: root attribute
//   ic_contract = "chui_mhd_face_flux_ic_v1"
// and the /state/mhd group of the v26 schema above (same datasets, units
// "code_comoving_lorentz_heaviside", reference_contract, provider SHA,
// scale_factor = a_initial). Cell-centred MagneticField datasets are never
// accepted (any /PartType0/MagneticField or /state/mhd/cell_* dataset is
// refused). Reading is BOUNDED: the probe reads only the O(P) patch table;
// the selective reader streams only the requested patches' face ranges in
// <= 8 MiB hyperslabs. Every selected patch's discrete divergence is checked;
// geometry/topology/shared-face consistency against the live leaves is the
// caller's (MhdRuntimeBridge) responsibility.
inline constexpr std::string_view k_mhd_face_flux_ic_contract = "chui_mhd_face_flux_ic_v1";

struct MhdFaceFluxIcProbe {
  std::uint64_t patch_count = 0U;
  std::uint64_t total_faces = 0U;
  MhdRestartGroupMetadata metadata{};
};

[[nodiscard]] MhdFaceFluxIcProbe probeMhdFaceFluxInitialConditions(const std::string& path);

// Records of `wanted_patch_ids` (any order, unique) in that order; a wanted id
// absent from the file throws. `expected` pins contract, provider SHA, a_init.
[[nodiscard]] core::MagneticFaceSoa readMhdFaceFluxInitialConditions(
    const std::string& path, const MhdRestartExpectation& expected,
    std::span<const std::uint64_t> wanted_patch_ids);

}  // namespace cosmosim::io

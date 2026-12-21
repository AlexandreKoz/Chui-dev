#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "cosmosim/core/memory_governor.hpp"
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

// Pass 09 (M07-03): rank-agreed layout of ONE shared collective single-file
// face-flux group (computed by the caller with exclusive scans and global
// reductions on every rank, zero-work ranks included).
struct MhdFaceFluxCollectiveLayout {
  bool valid = false;
  std::uint64_t global_patches = 0U;
  std::uint64_t patch_offset = 0U;                 // exclusive scan of local patch counts
  std::array<std::uint64_t, 3> global_faces{};     // per axis
  std::array<std::uint64_t, 3> face_offset{};      // exclusive scan per axis
  std::uint64_t max_local_patches = 0U;            // uniform collective-call counts
  std::array<std::uint64_t, 3> max_local_faces{};
  bool terminal_owner = false;                     // exactly one rank (the last)
};

// Collective single-file writer of the optional /MHD/FaceFlux group
// (Parallel HDF5, MPI-IO collective transfers). Every rank calls it with the
// SAME metadata (run-wide provider SHA, global divergence, epoch) and the
// SAME global extents: datasets are created once with global shapes, each
// rank writes the disjoint hyperslab [patch_offset, patch_offset + local) of
// the patch table and [face_offset, face_offset + local) of each flux lane;
// face_offset_* hold GLOBAL exclusive offsets (local offset + face_offset)
// and the terminal entry is written by the single terminal owner. Writes are
// issued in <= 8 MiB pieces with a rank-uniform call count (empty ranks
// select none). Each rank then reads its own hyperslabs back and compares
// them bitwise before returning (bounded readback). Without MPI-enabled
// Parallel HDF5 it throws before touching the file.
//
// Pass 11 (M10-03/M10-04): every collective metadata and data operation is
// preceded/followed by an agreed verdict (no rank enters the next collective
// after a local failure on any rank; every rank throws). Patch metadata is
// converted row-wise into ONE reusable stage buffer and verified through ONE
// reusable readback buffer, each k_mhd_restart_chunk_bytes / 2, so the owned
// extra staging is mhdFaceFluxCollectiveStagingBytes() (8 MiB) independent of
// the local patch count. When staging_governor is non-null the staging is
// admitted (MemoryClass::kCommunication) before allocation. Source-compatible
// extension: the governor parameter defaults to nullptr.
//
// Pass 17B (M16-08): every collectively matched HDF5 call (group, attribute
// create/write/close, dataspace-then-dataset create, each transfer) runs in
// its own agreed step: local preparation is agreed before it and its status
// after it. The parent-group branch is agreed (a negative H5Lexists is an
// error, never "missing"). Staging is ADAPTIVE: each rank admits the largest
// power-of-two shrink of 2 x 4 MiB the governor grants (down to one 24-byte
// row per buffer), the piece size is the MIN over ranks, and a rank that
// cannot admit the irreducible unit makes every rank reject before any file
// metadata is touched. mhdFaceFluxCollectiveStagingBytes() is therefore the
// MAXIMUM (8 MiB); the optional report returns the negotiated piece size,
// allocated capacity and held reservation. Migration note: the new trailing
// `report` parameter defaults to nullptr (source compatible).
struct MhdFaceFluxCollectiveWriteReport {
  std::uint64_t piece_bytes = 0U;              // rank-agreed bytes per staging buffer
  std::uint64_t staging_capacity_bytes = 0U;   // stage + readback capacity actually allocated
  std::uint64_t staging_reserved_bytes = 0U;   // governor lease held (>= capacity)
};
void writeMhdFaceFluxGroupCollective(std::int64_t hdf5_file, const core::MagneticFaceSoa& faces,
                                     const MhdRestartGroupMetadata& metadata,
                                     const MhdFaceFluxCollectiveLayout& layout,
                                     std::string_view group_path = "/MHD/FaceFlux",
                                     core::MemoryGovernor* staging_governor = nullptr,
                                     MhdFaceFluxCollectiveWriteReport* report = nullptr);
// Maximum owned collective staging (2 x 4 MiB); the actual negotiated amount
// may be smaller (see MhdFaceFluxCollectiveWriteReport).
[[nodiscard]] std::uint64_t mhdFaceFluxCollectiveStagingBytes() noexcept;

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

// Pass 09 (M07-04): METADATA-ONLY probe. Opens the group, validates the
// contract/units attributes and the extent, rank and element type of every
// table and flux dataset WITHOUT reading any array: patch_count is the
// patch_id extent, total_faces the sum of the three flux extents. Nothing
// proportional to the table is allocated.
struct MhdFaceFluxIcProbe {
  std::uint64_t patch_count = 0U;
  std::uint64_t total_faces = 0U;
  MhdRestartGroupMetadata metadata{};
};

[[nodiscard]] MhdFaceFluxIcProbe probeMhdFaceFluxInitialConditions(const std::string& path);

// Expected identity and geometry of one wanted leaf (from the live gas
// hierarchy), validated against the table row BEFORE its lanes are sized.
struct MhdIcExpectedPatch {
  std::uint64_t patch_id = 0U;
  std::uint64_t geometry_generation = 0U;
  std::int32_t level = 0;
  std::array<std::uint32_t, 3> cells{};
  std::array<double, 3> origin_comoving{};
  std::array<double, 3> width_comoving{};
};

// Pass 09 (M07-04/M07-05): bounded, fail-closed selective reader.
//  * patch_id is scanned in <= k_mhd_restart_chunk_bytes hyperslabs against
//    the sorted wanted ids (no O(P) table, no O(P) index); a wanted id found
//    twice (duplicate) or not at all (missing) throws;
//  * only the selected rows of the eight metadata datasets are read (row
//    hyperslabs); offsets[0] == 0, offsets[r+1] - offsets[r] == face count of
//    the row's dims, and offsets[P] == flux extent are checked (together with
//    the caller's collective coverage check sum(wanted) == patch_count every
//    row of the table is verified by exactly one rank);
//  * level, dims, origin, widths and generation must equal the expectation
//    before any face lane is sized; lanes are sized exactly once;
//  * every face value is checked finite while streamed (8 MiB hyperslabs);
//  * the NORMATIVE per-cell divergence (REF G03) uses `reference_field`
//    (run-wide B_ref; < 0 = per patch) and expected.divergence_tolerance.
// `table_patch_count` receives the table extent for the coverage proof.
[[nodiscard]] core::MagneticFaceSoa readMhdFaceFluxInitialConditions(
    const std::string& path, const MhdRestartExpectation& expected,
    std::span<const MhdIcExpectedPatch> wanted, double reference_field,
    std::uint64_t* table_patch_count);

}  // namespace cosmosim::io

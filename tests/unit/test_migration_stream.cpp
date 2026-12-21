// Pass 17A2 (M16-02 / M16-04): serial evidence for the bounded migration
// stream protocol and the exact pure-migration proof. The MPI round loop that
// drives these components is exercised by the MPI-only integration fixtures;
// everything verified here is the rank-local contract those fixtures rely on.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "workflows/internal/migration_exact_proof.hpp"
#include "workflows/internal/migration_wire.hpp"

namespace {

namespace wire = cosmosim::workflows::internal::migration_wire;
using cosmosim::core::AmrPatchMigrationRecord;
using cosmosim::core::ParticleMigrationRecord;

AmrPatchMigrationRecord makeMagneticPatchRecord(std::uint64_t patch_id, std::uint16_t n) {
  AmrPatchMigrationRecord record;
  record.patch.patch_id = patch_id;
  record.patch.level = 1;
  record.patch.cell_count = static_cast<std::uint32_t>(n) * n * n;
  record.patch.extent_x_comoving = record.patch.extent_y_comoving = record.patch.extent_z_comoving = 1.0;
  record.patch.cell_dim_x = record.patch.cell_dim_y = record.patch.cell_dim_z = n;
  record.has_magnetic_faces = true;
  auto& m = record.magnetic_record;
  m.patch_id = patch_id;
  m.level = 1;
  m.geometry_generation = 7U;
  m.nx = m.ny = m.nz = n;
  m.cell_width_x_comoving = m.cell_width_y_comoving = m.cell_width_z_comoving = 1.0 / n;
  const std::size_t nn = n;
  record.magnetic_flux_x_comoving.resize((nn + 1U) * nn * nn);
  record.magnetic_flux_y_comoving.resize(nn * (nn + 1U) * nn);
  record.magnetic_flux_z_comoving.resize(nn * nn * (nn + 1U));
  double v = 0.001;
  for (auto* lane : {&record.magnetic_flux_x_comoving, &record.magnetic_flux_y_comoving,
                     &record.magnetic_flux_z_comoving}) {
    for (double& x : *lane) {
      x = v;
      v += 0.000173;
    }
  }
  return record;
}

ParticleMigrationRecord makeParticleRecord(std::uint64_t id) {
  ParticleMigrationRecord record;
  record.particle_id = id;
  record.sfc_key = id * 31U;
  record.owning_rank = 1U;
  record.position_x_comoving = 0.25 + static_cast<double>(id);
  record.velocity_y_peculiar = -1.5;
  record.mass_code = 2.0;
  return record;
}

// Streams `records` with the production sender into a fragment list.
template <typename TRecord, typename TDigest, typename TRange>
std::vector<std::vector<std::uint8_t>> streamFragments(
    const std::vector<TRecord>& records, std::size_t payload_limit, TDigest digest, TRange range,
    std::uint64_t max_record_bytes = 0U) {
  std::vector<std::vector<std::uint8_t>> fragments;
  wire::OutboundRecordStream stream;
  std::vector<std::uint8_t> buffer;
  buffer.reserve(wire::k_fragment_header_bytes + payload_limit);
  const std::size_t reserved = buffer.capacity();
  while (stream.pending(records.size())) {
    stream.emitFragment(std::span<const TRecord>(records), payload_limit, max_record_bytes, digest, range, buffer);
    assert(buffer.size() <= wire::k_fragment_header_bytes + payload_limit);
    assert(buffer.capacity() == reserved);  // bounded wire buffer never reallocates
    fragments.push_back(buffer);
  }
  return fragments;
}

const auto patch_digest = [](const AmrPatchMigrationRecord& r) { return wire::digestAmrPatchMigrationRecord(r); };
const auto patch_range = [](const AmrPatchMigrationRecord& r, std::uint64_t o, std::span<std::uint8_t> out) {
  wire::encodeAmrPatchMigrationRecordRange(r, o, out);
};

bool throws(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

std::vector<AmrPatchMigrationRecord> replay(const std::vector<std::vector<std::uint8_t>>& fragments,
                                            std::uint64_t expected, std::uint64_t max_record) {
  wire::InboundRecordAssembler assembler(expected, max_record);
  std::vector<AmrPatchMigrationRecord> out;
  for (const auto& f : fragments) {
    if (assembler.accept(wire::decodeFragment(f))) {
      out.push_back(wire::decodeAmrPatchMigrationRecord(assembler.completedRecord()));
      assembler.releaseCompleted();
    }
  }
  assembler.requireComplete();
  return out;
}

void testRangeProducerMatchesLogicalImage() {
  const auto record = makeMagneticPatchRecord(41U, 5U);
  const auto image = wire::encodeAmrPatchMigrationRecord(record);
  const auto digest = wire::digestAmrPatchMigrationRecord(record);
  assert(digest.bytes == image.size());
  assert(digest.fnv1a64 == wire::fnv1a64(image));
  for (std::size_t offset : {std::size_t{0}, std::size_t{1}, std::size_t{7}, image.size() / 3U, image.size() - 9U}) {
    for (std::size_t len : {std::size_t{1}, std::size_t{8}, std::size_t{9}}) {
      std::vector<std::uint8_t> range(len);
      wire::encodeAmrPatchMigrationRecordRange(record, offset, range);
      for (std::size_t i = 0; i < len; ++i) assert(range[i] == image[offset + i]);
    }
  }
  std::vector<std::uint8_t> past(4U);
  assert(throws([&] { wire::encodeAmrPatchMigrationRecordRange(record, image.size() - 2U, past); }));

  const auto particle = makeParticleRecord(9U);
  const auto pimage = wire::encodeParticleMigrationRecord(particle);
  assert(wire::digestParticleMigrationRecord(particle).bytes == pimage.size());
  std::vector<std::uint8_t> prange(pimage.size());
  wire::encodeParticleMigrationRecordRange(particle, 0U, prange);
  assert(prange == pimage);
}

// A logical record far larger than the (test-only, lowered) per-peer packet
// is streamed in many fragments and relocated bit-exactly.
void testOversizedRecordStreamsUnderLowCap() {
  const std::vector<AmrPatchMigrationRecord> records{
      makeMagneticPatchRecord(7U, 12U), makeMagneticPatchRecord(8U, 3U), makeMagneticPatchRecord(9U, 10U)};
  const auto plan = wire::planPacketCapacity(4U * 512U, 4U);  // 512-byte per-peer packets
  const std::size_t limit = plan.fragment_payload_bytes;
  const std::uint64_t largest = wire::digestAmrPatchMigrationRecord(records[0]).bytes;
  assert(largest > 40U * plan.per_peer_packet_bytes);
  const auto fragments = streamFragments(records, limit, patch_digest, patch_range, largest);
  assert(fragments.size() > 100U);
  const auto decoded = replay(fragments, records.size(), largest);
  assert(decoded.size() == records.size());
  for (std::size_t i = 0; i < records.size(); ++i) {
    assert(wire::encodeAmrPatchMigrationRecord(decoded[i]) == wire::encodeAmrPatchMigrationRecord(records[i]));
  }
  // Sender refuses a record beyond the agreed extent before emitting a byte.
  assert(throws([&] { (void)streamFragments(records, limit, patch_digest, patch_range, largest - 1U); }));
}

void testInjectedFragmentFaultsFailClosedAndRetry() {
  const std::vector<AmrPatchMigrationRecord> records{makeMagneticPatchRecord(21U, 4U), makeMagneticPatchRecord(22U, 4U)};
  const std::size_t limit = 97U;
  const std::uint64_t max_record = wire::digestAmrPatchMigrationRecord(records[0]).bytes;
  const auto fragments = streamFragments(records, limit, patch_digest, patch_range, max_record);
  assert(fragments.size() > 8U);

  auto duplicate = fragments;
  duplicate.insert(duplicate.begin() + 3, fragments[2]);
  assert(throws([&] { (void)replay(duplicate, 2U, max_record); }));

  auto missing = fragments;
  missing.erase(missing.begin() + 4);
  assert(throws([&] { (void)replay(missing, 2U, max_record); }));

  auto missing_leading = fragments;
  missing_leading.erase(missing_leading.begin());
  assert(throws([&] { (void)replay(missing_leading, 2U, max_record); }));

  auto truncated = fragments;
  truncated.pop_back();
  assert(throws([&] { (void)replay(truncated, 2U, max_record); }));

  // Overlong: declared extent above the agreed per-peer bound.
  assert(throws([&] { (void)replay(fragments, 2U, max_record - 1U); }));

  // Extra record beyond the agreed count.
  assert(throws([&] { (void)replay(fragments, 1U, max_record); }));

  // Corrupt section: one payload bit flipped in flight; the digest rejects it
  // before decode.
  auto corrupt = fragments;
  corrupt[5].back() ^= 0x10U;
  assert(throws([&] { (void)replay(corrupt, 2U, max_record); }));

  // Wrong sequence: second record's fragments renumbered as the first.
  auto reordered = fragments;
  std::swap(reordered[0], reordered.back());
  assert(throws([&] { (void)replay(reordered, 2U, max_record); }));

  // Mixed digests within one record (spliced stream).
  const std::vector<AmrPatchMigrationRecord> other{makeMagneticPatchRecord(21U, 4U)};
  auto other_records = other;
  other_records[0].magnetic_flux_x_comoving[0] += 1.0;
  const auto other_fragments = streamFragments(other_records, limit, patch_digest, patch_range, max_record);
  auto spliced = fragments;
  spliced[1] = other_fragments[1];
  assert(throws([&] { (void)replay(spliced, 2U, max_record); }));

  // Retry with a fresh assembler and an intact stream succeeds.
  const auto decoded = replay(fragments, 2U, max_record);
  assert(decoded.size() == 2U && decoded[1].patch.patch_id == 22U);
}

void testZeroWorkStreamIsComplete() {
  wire::InboundRecordAssembler empty(0U, 0U);
  empty.requireComplete();
  wire::InboundRecordAssembler expecting(1U, 0U);
  assert(throws([&] { expecting.requireComplete(); }));
}

// ---------------------------------------------------------------- exact proof

cosmosim::core::SimulationState makeMigrationState() {
  cosmosim::core::SimulationState state;
  state.resizeParticles(3U);
  for (std::size_t i = 0; i < 3U; ++i) {
    state.particle_sidecar.particle_id[i] = 11U + i;
    state.particle_sidecar.owning_rank[i] = 0U;
    state.particles.position_x_comoving[i] = 0.1 * static_cast<double>(i + 1U);
    state.particles.velocity_z_peculiar[i] = -0.5 * static_cast<double>(i);
    state.particles.mass_code[i] = 1.0;
  }
  state.resizeCells(4U);
  state.resizePatches(1U);
  state.patches.patch_id[0] = 501U;
  state.patches.first_cell[0] = 0U;
  state.patches.cell_count[0] = 4U;
  state.patches.owning_rank[0] = 0U;
  state.patches.cell_dim_x[0] = 4U;
  state.patches.cell_dim_y[0] = 1U;
  state.patches.cell_dim_z[0] = 1U;
  for (std::size_t c = 0; c < 4U; ++c) {
    state.gas_cells.gas_cell_id[c] = 101U + c;
    state.cells.mass_code[c] = 0.5 + static_cast<double>(c);
    state.gas_cells.density_code[c] = 1.0;
    state.gas_cells.internal_energy_code[c] = 2.0;
  }
  auto& m = state.magnetic_faces;
  m.coefficient_table_sha256 = "provider-a";
  cosmosim::core::MagneticFacePatchRecord r;
  r.patch_id = 501U;
  r.geometry_generation = 3U;
  r.nx = 4U;
  r.ny = 1U;
  r.nz = 1U;
  r.flux_x_offset = 0U;
  r.flux_y_offset = 0U;
  r.flux_z_offset = 0U;
  m.patches.push_back(r);
  m.face_flux_x_comoving.assign(5U, 0.25);
  m.face_flux_y_comoving.assign(8U, 0.0);
  m.face_flux_z_comoving.assign(8U, 0.0);
  return state;
}

void testExactPureMigrationProof() {
  using cosmosim::workflows::internal::provePureMigrationExact;
  const cosmosim::parallel::MpiContext serial;
  const auto before = makeMigrationState();

  // Pure relocation (row permutation) is accepted with exact counts.
  auto permuted = makeMigrationState();
  std::swap(permuted.particle_sidecar.particle_id[0], permuted.particle_sidecar.particle_id[2]);
  std::swap(permuted.particles.position_x_comoving[0], permuted.particles.position_x_comoving[2]);
  std::swap(permuted.particles.velocity_z_peculiar[0], permuted.particles.velocity_z_peculiar[2]);
  const auto report = provePureMigrationExact(before, permuted, serial, nullptr, "test");
  assert(report.global_particle_count == 3U && report.global_gas_cell_count == 4U);
  assert(report.global_patch_count == 1U && report.global_magnetic_patch_count == 1U);

  const auto rejects = [&](const cosmosim::core::SimulationState& after) {
    return throws([&] { (void)provePureMigrationExact(before, after, serial, nullptr, "test"); });
  };
  auto tampered_velocity = makeMigrationState();
  tampered_velocity.particles.velocity_z_peculiar[1] += 1.0e-12;
  assert(rejects(tampered_velocity));

  auto duplicate = makeMigrationState();
  duplicate.particle_sidecar.particle_id[2] = 12U;
  assert(rejects(duplicate));

  auto foreign_owner = makeMigrationState();
  foreign_owner.particle_sidecar.owning_rank[0] = 1U;  // no longer owned anywhere in a 1-rank world
  assert(rejects(foreign_owner));

  auto gas_tamper = makeMigrationState();
  gas_tamper.gas_cells.internal_energy_code[3] = 2.5;
  assert(rejects(gas_tamper));

  // A divergence-free change of the face field with equal magnetic energy is
  // still rejected: field identity, not an energy budget, is compared.
  auto flux_tamper = makeMigrationState();
  flux_tamper.magnetic_faces.face_flux_x_comoving.assign(5U, -0.25);
  assert(rejects(flux_tamper));

  auto missing_magnetic = makeMigrationState();
  missing_magnetic.magnetic_faces.clear();
  assert(rejects(missing_magnetic));

  auto provider = makeMigrationState();
  provider.magnetic_faces.coefficient_table_sha256 = "provider-b";
  assert(rejects(provider));

  // Zero work: empty states prove trivially.
  const cosmosim::core::SimulationState empty_before;
  const cosmosim::core::SimulationState empty_after;
  const auto zero = provePureMigrationExact(empty_before, empty_after, serial, nullptr, "test");
  assert(zero.global_particle_count == 0U && zero.global_magnetic_patch_count == 0U);
}

void testMeasuredMhdWorkModelIsLabelledAndFallsBack() {
  namespace par = cosmosim::parallel;
  par::DecompositionMhdWorkModel cold;
  cold.enabled = true;
  cold.ideal_cell_factor = 2.0;
  cold.nonideal_stage_factor = 5.0;
  par::DecompositionRuntimeMeasurements none;
  const auto fallback = par::resolveMeasuredMhdWorkModel(cold, none);
  assert(fallback.calibration == par::DecompositionCostCalibration::kUncalibratedColdStart);
  assert(fallback.ideal_cell_factor == 2.0 && fallback.nonideal_stage_factor == 5.0);

  par::DecompositionRuntimeMeasurements frame;
  frame.has_mhd_measurements = true;
  frame.mhd_accepted_intervals_recent = 2U;
  frame.mhd_ideal_stage_evaluations_recent = 6U;  // one rejected retry: 3 stages/interval
  frame.mhd_rkl_stages_recent = 14U;
  frame.mhd_hall_subcycles_recent = 4U;
  const auto measured = par::resolveMeasuredMhdWorkModel(cold, frame);
  assert(measured.calibration == par::DecompositionCostCalibration::kMeasured);
  assert(measured.ideal_cell_factor == 3.0 && measured.nonideal_stage_factor == 9.0);
  assert(measured.face_comm_factor == cold.face_comm_factor);

  // Zero-work frame (no accepted interval) never fabricates a calibration.
  frame.mhd_accepted_intervals_recent = 0U;
  assert(par::resolveMeasuredMhdWorkModel(cold, frame).calibration ==
         par::DecompositionCostCalibration::kUncalibratedColdStart);
  // Non-MHD model is never relabelled.
  cold.enabled = false;
  frame.mhd_accepted_intervals_recent = 2U;
  assert(par::resolveMeasuredMhdWorkModel(cold, frame).calibration ==
         par::DecompositionCostCalibration::kUncalibratedColdStart);
}

}  // namespace

int main() {
  testMeasuredMhdWorkModelIsLabelledAndFallsBack();
  testRangeProducerMatchesLogicalImage();
  testOversizedRecordStreamsUnderLowCap();
  testInjectedFragmentFaultsFailClosedAndRetry();
  testZeroWorkStreamIsComplete();
  testExactPureMigrationProof();
  return 0;
}

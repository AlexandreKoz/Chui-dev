#include "cosmosim/physics/black_hole/bh_seed_provider.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/baryon_composition.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/source_transaction.hpp"
#include "cosmosim/physics/star_formation.hpp"

namespace cosmosim::physics {

std::uint64_t bhHaloSeedBirthKey(std::uint64_t halo_key, std::uint64_t step_index) noexcept {
  // SplitMix64 mixing with a domain tag distinct from the legacy cell-based key.
  std::uint64_t value = halo_key ^ (step_index * 0x9e3779b97f4a7c15ULL) ^ 0x42484845414c4f31ULL;  // "BHHEALO1"
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  value ^= value >> 31U;
  return value == 0U ? 0x510e527fade682d1ULL : value;
}

std::vector<BhSeedCoreRecord> bhSeedCoreRecords(const core::SimulationState& state) {
  const core::ModuleSidecarBlock* block = state.sidecars.find(k_bh_seed_cores_module);
  if (block == nullptr) return {};
  if (block->particle_indexed || block->schema_version != k_bh_seed_cores_schema ||
      block->payload.size() % sizeof(std::uint64_t) != 0U) {
    throw std::runtime_error("chui_bh_seed_cores_v1 block has an incompatible schema/layout");
  }
  std::vector<std::uint64_t> words(block->payload.size() / sizeof(std::uint64_t));
  if (!words.empty()) std::memcpy(words.data(), block->payload.data(), block->payload.size());
  std::vector<BhSeedCoreRecord> records;
  for (std::size_t at = 0U; at < words.size();) {
    if (words.size() - at < 3U || words[at + 2U] > words.size() - at - 3U) {
      throw std::runtime_error("chui_bh_seed_cores_v1 block is truncated");
    }
    const auto first = words.begin() + static_cast<std::ptrdiff_t>(at + 3U);
    records.push_back(BhSeedCoreRecord{words[at], words[at + 1U],
                                       {first, first + static_cast<std::ptrdiff_t>(words[at + 2U])}});
    at += 3U + static_cast<std::size_t>(words[at + 2U]);
  }
  return records;
}

core::ModuleSidecarBlock buildBhSeedCoreBlock(std::span<const BhSeedCoreRecord> records) {
  std::vector<std::uint64_t> words;
  for (const BhSeedCoreRecord& r : records) {
    words.insert(words.end(), {r.halo_key, r.step_index, static_cast<std::uint64_t>(r.particle_ids.size())});
    words.insert(words.end(), r.particle_ids.begin(), r.particle_ids.end());
  }
  core::ModuleSidecarBlock block;
  block.module_name = k_bh_seed_cores_module;
  block.schema_version = k_bh_seed_cores_schema;
  block.particle_indexed = false;
  block.payload.resize(words.size() * sizeof(std::uint64_t));
  if (!words.empty()) std::memcpy(block.payload.data(), words.data(), block.payload.size());
  return block;
}

std::uint64_t bhSeedCoreRequiredCount(std::size_t core_size, double retention) {
  if (!(retention > 0.0) || !(retention <= 1.0)) {
    throw std::invalid_argument("BH seed core retention must be in (0, 1]");
  }
  const double required = std::ceil(retention * static_cast<double>(core_size) * (1.0 - 1.0e-12));
  return std::max<std::uint64_t>(1U, static_cast<std::uint64_t>(required));
}

void BhPrecommitLeaseRelease::operator()(ParticleIdPrecommit* registry) const noexcept {
  registry->finishPrecommit();
}

PreparedHaloSeeding prepareHaloSeeding(core::SimulationState& state, std::span<const BhHaloSeedCandidate> candidates,
                                       const BhSeedingParameters& par, std::uint64_t step_index,
                                       std::uint64_t interval_index, double event_time_code,
                                       ParticleIdPrecommit& registry, BhSupportExchange& exchange,
                                       const core::HierarchicalTimeBinScheduler* scheduler,
                                      std::span<const BhSeedCoreRecord> halo_cores) {
  // Configuration and epoch values are identical on every rank.
  if (!(par.seed_mass_code > 0.0) || !(par.halo_mass_threshold_code > 0.0)) {
    throw std::invalid_argument("applyHaloSeeding: seed mass and halo threshold must be > 0");
  }
  if (!(par.event_scale_factor > 0.0) || !std::isfinite(par.event_scale_factor) ||
      !std::isfinite(event_time_code)) {
    throw std::invalid_argument("applyHaloSeeding: the seeding epoch (time, scale factor) must be finite and a > 0");
  }
  PreparedHaloSeeding out;
  struct Accepted {
    const BhHaloSeedCandidate* candidate;
    std::uint32_t donor_row;
  };
  std::vector<Accepted> unique;
  std::vector<std::uint64_t> keys;
  collectiveStage(exchange, "bh.seed.select", [&] {
    BhSeedingReport& report = out.report;
    std::vector<Accepted> accepted;
    std::unordered_set<std::uint64_t> seen;
    for (const BhHaloSeedCandidate& c : candidates) {
      ++report.candidates;
      if (!seen.insert(c.halo_key).second) {
        throw std::runtime_error("applyHaloSeeding: duplicated halo key in one seeding event");
      }
      if (c.occupied) {
        ++report.occupied;
        continue;
      }
      if (c.halo_mass_code < par.halo_mass_threshold_code) {
        ++report.below_threshold;
        continue;
      }
      const std::optional<std::uint32_t> row = state.rowForGasCellId(c.donor_gas_cell_id);
      if (!row.has_value() || state.cells.mass_code[*row] <= par.seed_mass_code + par.mass_floor_code) {
        ++report.donor_insufficient;  // recorded failure; no synthetic mass
        continue;
      }
      if (c.owner_rank != exchange.worldRank()) {
        throw std::runtime_error("applyHaloSeeding: a candidate is not on the rank that owns its donor");
      }
      accepted.push_back(Accepted{&c, *row});
    }
    // Deterministic order by halo key.
    std::sort(accepted.begin(), accepted.end(),
              [](const Accepted& a, const Accepted& b) { return a.candidate->halo_key < b.candidate->halo_key; });
    // Two halos may name the same donor row: only the first (lowest key) seeds.
    std::unordered_set<std::uint32_t> donors;
    for (const Accepted& a : accepted) {
      if (donors.insert(a.donor_row).second) {
        unique.push_back(a);
      } else {
        ++report.donor_insufficient;
      }
    }
    keys.reserve(unique.size());
    for (const Accepted& a : unique) keys.push_back(bhHaloSeedBirthKey(a.candidate->halo_key, step_index));
  });

  // Collective on distributed registries, also with no keys on this rank.
  const std::vector<std::uint64_t> ids = registry.precommit(state, keys);
  out.lease.reset(&registry);

  // Every rank learns which halos seed, so every rank holds the same registry.
  std::vector<std::uint8_t> accepted_bytes(keys.size() * sizeof(std::uint64_t));
  for (std::size_t i = 0; i < unique.size(); ++i) {
    std::memcpy(accepted_bytes.data() + i * sizeof(std::uint64_t), &unique[i].candidate->halo_key,
                sizeof(std::uint64_t));
  }
  const std::vector<std::uint8_t> all_accepted = exchange.allgatherBytes(accepted_bytes);

  std::vector<std::uint64_t> new_ids;
  core::ParticleMigrationCommit commit;
  std::optional<BlackHoleEngineStore> staged_store;
  collectiveStage(exchange, "bh.seed.stage", [&] {
    if (ids.size() != unique.size()) throw std::runtime_error("applyHaloSeeding: ID precommit returned a wrong count");
    std::vector<std::uint64_t> seeded_keys(all_accepted.size() / sizeof(std::uint64_t));
    if (!seeded_keys.empty()) std::memcpy(seeded_keys.data(), all_accepted.data(), all_accepted.size());
    std::sort(seeded_keys.begin(), seeded_keys.end());
    std::vector<BhSeedCoreRecord> registry_records = bhSeedCoreRecords(state);
    const std::size_t known = registry_records.size();
    for (const std::uint64_t key : seeded_keys) {
      const auto core = std::find_if(halo_cores.begin(), halo_cores.end(),
                                     [key](const BhSeedCoreRecord& r) { return r.halo_key == key; });
      if (core != halo_cores.end()) registry_records.push_back({key, step_index, core->particle_ids});
    }
    commit.world_rank = static_cast<int>(exchange.worldRank());
    commit.preserve_gas_cell_state = true;
    if (registry_records.size() != known) {
      commit.replaced_module_blocks.push_back(buildBhSeedCoreBlock(registry_records));
    }
    if (unique.empty()) return;
    if (state.particles.size() + unique.size() >=
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
      throw std::overflow_error("applyHaloSeeding: local particle count exceeds the uint32 sidecar index");
    }
    const bool composition = state.gas_composition.enabled();
    std::optional<CompositionLayout> layout;
    if (composition) layout = CompositionLayout::fromDescriptor(state.gas_composition.descriptor());
    BlackHoleEngineStore& store = staged_store.emplace(state);
    out.gas.emplace(TransactionFloors{par.mass_floor_code, 0.0});
    commit.inbound_records.reserve(unique.size());
    for (std::size_t i = 0; i < unique.size(); ++i) {
      const std::uint32_t row = unique[i].donor_row;
      const double m = state.cells.mass_code[row];
      const double f = par.seed_mass_code / m;
      const std::array<double, 3> v{state.gas_cells.velocity_x_peculiar[row],
                                    state.gas_cells.velocity_y_peculiar[row],
                                    state.gas_cells.velocity_z_peculiar[row]};
      const double thermal = par.seed_mass_code * state.gas_cells.internal_energy_code[row];
      if (store.has(ids[i])) throw std::runtime_error("applyHaloSeeding: precommitted ID already owns a BH record");
      BlackHoleEngineRecord rec{};
      rec.horizon_mass_code = par.seed_mass_code;
      // The seed converts gas rest mass into the BH; the donor's thermal and
      // kinetic energy is not carried by a collisionless particle beyond its
      // momentum: thermal energy goes to the named captured-energy ledger.
      rec.cumulative_captured_gas_energy_code = thermal;
      // Order C6: the elements and metals that leave the gas are recorded as
      // captured composition. They do not enter the disk or feedback.
      if (composition) {
        for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
          rec.captured_element_mass_code[e] =
              f * state.gas_composition.value(layout->elementLane(static_cast<ChemicalElement>(e)), row);
        }
      }
      rec.captured_metal_mass_code = f * state.gas_cells.metal_mass_code[row];
      rec.flags = kBhFlagInitialized | kBhFlagSeededByHalo;
      rec.seed_halo_key = unique[i].candidate->halo_key;
      rec.source_time_code = event_time_code;
      rec.interval_index = interval_index;
      rec.birth_time_code = event_time_code;
      rec.birth_scale_factor = par.event_scale_factor;
      store.put(ids[i], rec);

      SourceTransactionPlan plan;
      plan.id = SourceTransactionId{unique[i].candidate->halo_key, interval_index, SourceChannel::kBhSeedConversion, 0U};
      plan.topology_epoch = state.cellIndexGeneration();
      plan.intended_time_code = event_time_code;
      GasCellIncrement inc;
      inc.gas_cell_id = state.gas_cells.gas_cell_id[row];
      inc.local_row = row;
      inc.withdrawal_fraction = f;
      inc.delta.mass_code = -par.seed_mass_code;
      double v2 = 0.0;
      for (std::size_t a = 0; a < 3; ++a) {
        inc.delta.momentum_code[a] = -par.seed_mass_code * v[a];
        v2 += v[a] * v[a];
      }
      inc.delta.total_energy_code = -(thermal + 0.5 * par.seed_mass_code * v2);
      for (std::size_t e = 0; e < k_chemical_element_count; ++e) {
        inc.delta.element_mass_code[e] = -rec.captured_element_mass_code[e];
      }
      inc.delta.metal_mass_code = -rec.captured_metal_mass_code;
      plan.cells.push_back(inc);
      plan.source_increment = inc.delta.negated();
      // Donor image (RBA-F06): what the staged BH record and particle receive,
      // read back from them rather than from the gas delta.
      plan.donor.declared = true;
      plan.donor.after.mass_code = rec.horizon_mass_code;
      for (std::size_t a = 0; a < 3; ++a) plan.donor.after.momentum_code[a] = rec.horizon_mass_code * v[a];
      plan.donor.after.total_energy_code =
          rec.cumulative_captured_gas_energy_code + 0.5 * rec.horizon_mass_code * v2;
      plan.donor.after.element_mass_code = rec.captured_element_mass_code;
      plan.donor.after.metal_mass_code = rec.captured_metal_mass_code;
      out.gas->add(std::move(plan));

      core::ParticleMigrationRecord record;
      record.particle_id = ids[i];
      record.sfc_key = ids[i];
      record.species_tag = static_cast<std::uint32_t>(core::ParticleSpecies::kBlackHole);
      record.owning_rank = exchange.worldRank();
      record.position_x_comoving = state.cells.center_x_comoving[row];
      record.position_y_comoving = state.cells.center_y_comoving[row];
      record.position_z_comoving = state.cells.center_z_comoving[row];
      record.velocity_x_peculiar = v[0];
      record.velocity_y_peculiar = v[1];
      record.velocity_z_peculiar = v[2];
      record.mass_code = par.seed_mass_code;
      // A04: born at the committed epoch (no drift from t = 0, no double drift).
      record.last_drift_time_code = event_time_code;
      record.last_drift_scale_factor = par.event_scale_factor;
      // The workflow assigns the species softening after publication.
      record.has_gravity_softening_value = !state.particle_sidecar.gravity_softening_comoving.empty() ||
                                           !state.particle_sidecar.has_gravity_softening_override.empty();
      record.has_black_hole_fields = true;
      record.black_hole_fields.host_gas_cell_id = state.gas_cells.gas_cell_id[row];
      record.black_hole_fields.subgrid_mass_code = par.seed_mass_code;
      commit.inbound_records.push_back(std::move(record));

      ++out.report.seeded;
      out.report.seeded_mass_code += par.seed_mass_code;
      out.report.seeded_particle_ids.push_back(ids[i]);
    }
    if (!out.gas->prepare(state) || !out.gas->validate() || !out.gas->authorize(true)) {
      throw std::runtime_error("applyHaloSeeding: seed conversion rejected: " + out.gas->report().failure);
    }
    new_ids.assign(ids.begin(), ids.end());
    std::sort(new_ids.begin(), new_ids.end());
    commit.replaced_module_blocks.push_back(staged_store->buildBlock(state, new_ids));
  });

  // Capacity and memory admission for the growth, before the new tables. It is
  // collective on the workflow registry, so every rank calls it, also with no
  // seed; a failure is voted on in the next stage.
  std::exception_ptr growth_failure;
  try {
    registry.preparePopulationGrowth(state, unique.size(), core::ParticleSpecies::kBlackHole);
  } catch (...) {
    growth_failure = std::current_exception();
  }
  collectiveStage(exchange, "bh.seed.publish_prepare", [&] {
    if (growth_failure) std::rethrow_exception(growth_failure);
    if (unique.empty() && commit.replaced_module_blocks.empty()) return;
    out.new_particles = unique.size();
    if (par.memory_governor != nullptr) {
      std::uint64_t bytes = core::particleMigrationStagingBytes(state, commit.inbound_records.size());
      if (scheduler != nullptr && !unique.empty()) {
        // The copy, and its reallocation when the newborns are appended.
        bytes = core::checkedMemoryBytesAdd(
            bytes, core::checkedMemoryBytesMultiply(scheduler->ownedCapacityBytes(), 3U, "seed scheduler copy"),
            "seed staged tables");
      }
      out.staging_memory =
          par.memory_governor->reserve(core::MemoryClass::kPhaseResident, bytes, "bh.seed.staged_tables");
    }
    out.particles.emplace(state.prepareParticleMigration(commit));
    if (unique.empty()) return;
    if (scheduler != nullptr) {
      if (scheduler->currentTick() == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("applyHaloSeeding: newborn activation tick overflows uint64");
      }
      out.scheduler.emplace(*scheduler);
      out.scheduler->appendElements(static_cast<std::uint32_t>(unique.size()), 0U, scheduler->currentTick() + 1U);
    }
  });
  return out;
}

void publishHaloSeeding(core::SimulationState& state, PreparedHaloSeeding& prepared,
                        core::HierarchicalTimeBinScheduler* scheduler) noexcept {
  if (prepared.particles.has_value()) {
    state.publishParticleMigration(std::move(*prepared.particles));
    // Sized and authorized in prepare(): the commit does not allocate.
    if (prepared.new_particles > 0U) {
      prepared.report.touched_gas_rows = prepared.gas->commit(state);
      state.notifyParticleMassMutation();
    }
    if (scheduler != nullptr && prepared.scheduler.has_value()) scheduler->publishStaged(std::move(*prepared.scheduler));
    prepared.particles.reset();
  }
  // The gravity-source generation is advanced once, collectively, by the
  // workflow at the end of the discrete source epoch (communicator-consistent).
  prepared.lease.reset();
}

BhSeedingReport applyHaloSeeding(core::SimulationState& state, std::span<const BhHaloSeedCandidate> candidates,
                                 const BhSeedingParameters& par, std::uint64_t step_index,
                                 std::uint64_t interval_index, double event_time_code,
                                 ParticleIdPrecommit& registry) {
  LocalBhSupportExchange exchange;
  PreparedHaloSeeding prepared = prepareHaloSeeding(state, candidates, par, step_index, interval_index,
                                                    event_time_code, registry, exchange, nullptr);
  publishHaloSeeding(state, prepared, nullptr);
  return std::move(prepared.report);
}

}  // namespace cosmosim::physics

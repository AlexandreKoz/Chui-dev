#pragma once

// CHUI-RT-BH-AGN-REF-v1, BH companion section 2: canonical advanced BH state.
//
// Authority (amendment A2): the reference engine's persistent per-BH truth is
// a particle-indexed module sidecar `chui_bh_engine_v1` keyed by the stable BH
// particle ID. It migrates with the particle, survives reorder/compaction and
// is persisted in native restart through the existing ModuleSidecarBlock
// machinery (independent schema version). It is allocated only for BH rows of
// runs that select physics.bh_engine_model=reference_v1; there is no cost per
// DM/gas particle. BlackHoleParticleSidecar lanes keep their legacy meaning;
// for the reference engine `subgrid_mass_code` mirrors the horizon mass and
// `accretion_rate_code` the accepted inner-engine rate (derived mirrors,
// refreshed at every commit). Particle gravitating mass is
//   m_dyn = M_bh + M_disk + M_pending_ejecta     (no double counting).
// Derived quantities (a*, L/L_Edd, r_B/dx, kernel radius) are diagnostics.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cosmosim/physics/baryon_composition.hpp"

namespace cosmosim::core {
class SimulationState;
struct ModuleSidecarBlock;
}

namespace cosmosim::physics {

inline constexpr const char* k_bh_engine_module = "chui_bh_engine_v1";
// Pass 02: schema 2 APPENDS trailing fields (exactly-once cursors, birth
// epoch, receipted radiation delivery). Schema-1 rows (stride
// k_bh_engine_record_v1_bytes) are read and zero-extended; the store always
// writes schema 2. No schema-1 field changes meaning or offset.
// Schema 3 (order C2) appends the persistent loss ledgers; schema-1 and
// schema-2 rows are read and zero-extended.
inline constexpr std::uint32_t k_bh_engine_schema = 4U;
inline constexpr std::uint32_t k_bh_engine_schema_v3 = 3U;
inline constexpr std::uint32_t k_bh_engine_schema_v2 = 2U;
inline constexpr std::uint32_t k_bh_engine_schema_v1 = 1U;

enum BhEngineFlag : std::uint32_t {
  kBhFlagInitialized = 1U << 0U,
  kBhFlagKernelInadequate = 1U << 1U,     // fewer than kernel_min_cells / no support
  kBhFlagBondiUnresolved = 1U << 2U,      // r_B < dx (always true for subgrid Bondi)
  kBhFlagTorqueInadequate = 1U << 3U,     // decomposition samples/axis unreliable
  kBhFlagEddingtonCapped = 1U << 4U,
  kBhFlagSupportTruncated = 1U << 5U,     // rate limited by availability/floors
  kBhFlagPendingFeedbackHeld = 1U << 6U,  // feedback held (no support / dilution / velocity domain)
  kBhFlagSeededByHalo = 1U << 7U,
  kBhFlagMergedRemnant = 1U << 8U,
  // Pass 03 (P1 spin/state runtime; previously reserved-zero bits, so no
  // schema change: schema-2 rows written by pass 02 carry 0 here).
  kBhFlagCounterAlignedDisk = 1U << 9U,   // King criterion selected the retrograde ISCO
  kBhFlagSlimState = 1U << 10U,           // thin_slim_madau2014 radiated below the thin value
  kBhFlagBindingLimited = 1U << 11U,      // mechanical channels limited by the ISCO binding energy
  kBhFlagNrRemnant = 1U << 12U,           // BR2009/BMR2012 remnant applied at the last merger
  // Inner rate below 1e-3 mdot_E (mdot_E = 16 L_E/c^2): the thin-regime
  // continuation was used. NOT validated; the thick state is order C8.
  kBhFlagLowAccretionContinuation = 1U << 13U,
  kBhFlagHeadOnMerger = 1U << 14U,         // zero orbital angular momentum at the last merger
  kBhFlagInflowLimitedByDisk = 1U << 15U,  // disk angular momentum could not supply the inflow
};

// Trivially copyable, fixed-layout row (bytes are the persistent schema).
struct BlackHoleEngineRecord {
  double horizon_mass_code = 0.0;   // physical horizon/gravitational mass M_bh
  double disk_mass_code = 0.0;      // unresolved baryonic disk reservoir M_d
  std::array<double, k_chemical_element_count> disk_element_mass_code{};
  double disk_metal_mass_code = 0.0;  // legacy total-metal mirror of the disk
  std::array<double, 3> disk_angular_momentum_code{};  // J_d (captured orbital J; P1 evolves it)
  std::array<double, 3> spin_angular_momentum_code{};  // J_bh (P1; zero in P0)
  // Pending feedback budgets (restart truth until released or explicitly lost).
  double pending_thermal_energy_code = 0.0;
  double pending_kick_energy_code = 0.0;
  double pending_wind_energy_code = 0.0;
  double pending_wind_mass_code = 0.0;
  std::array<double, k_chemical_element_count> pending_wind_element_mass_code{};
  double pending_wind_metal_mass_code = 0.0;
  double pending_jet_energy_code = 0.0;
  double pending_radiation_energy_code = 0.0;
  double pending_magnetic_energy_code = 0.0;  // P1 (always zero in pass 01 production)
  // Cumulative ledgers (actual transfers, not requests).
  double cumulative_supply_requested_mass_code = 0.0;
  double cumulative_withdrawn_mass_code = 0.0;
  double cumulative_unmet_supply_mass_code = 0.0;
  double cumulative_inner_inflow_mass_code = 0.0;   // dm0 after disk winds
  double cumulative_disk_wind_mass_code = 0.0;
  double cumulative_mass_defect_code = 0.0;         // relativistic ledger: eps_acc dm0 (+ spin)
  double cumulative_radiated_energy_code = 0.0;
  double cumulative_mechanical_energy_code = 0.0;   // generated (thermal+kick+wind+jet)
  double cumulative_deposited_energy_code = 0.0;    // actually injected into gas
  double cumulative_escaped_radiation_energy_code = 0.0;
  double cumulative_captured_gas_energy_code = 0.0; // thermal+kinetic of withdrawn gas (unresolved reservoir)
  double cumulative_capture_dissipation_code = 0.0; // inelastic capture KE loss (unresolved reservoir)
  double cumulative_df_reservoir_energy_code = 0.0; // dynamical friction work not represented in resolved KE
  double cumulative_spin_extracted_energy_code = 0.0;
  // Last-interval diagnostics (cache; refreshed each interval).
  double last_supply_rate_code = 0.0;
  double last_inner_rate_code = 0.0;
  double last_eddington_rate_ratio = 0.0;       // mdot / mdot_Edd,ref
  double last_luminosity_eddington_ratio = 0.0; // L / L_Edd
  double last_kernel_radius_proper_code = 0.0;
  double last_bondi_radius_over_dx = 0.0;
  double last_hot_gas_mass_code = 0.0;
  double last_cold_gas_mass_code = 0.0;
  double source_time_code = 0.0;                // end time of the last accepted interval
  std::uint64_t interval_index = 0U;
  std::uint64_t event_sequence = 0U;
  std::uint64_t seed_halo_key = 0U;
  std::uint64_t merger_count = 0U;
  std::uint64_t last_merged_partner_id = 0U;
  std::uint64_t rng_counter = 0U;
  std::uint32_t flags = 0U;
  std::uint32_t reserved = 0U;
  // ---------------------------------------------------- schema 2 (pass 02)
  // Birth epoch of the BH particle (A04): proper code time and scale factor
  // of the committed seeding event (0 for adopted legacy / schema-1 rows).
  double birth_time_code = 0.0;
  double birth_scale_factor = 0.0;
  // Radiation energy whose RT emission receipt was COMMITTED (A07); the
  // pending budget is debited by exactly this amount at the RT commit.
  double cumulative_rt_delivered_energy_code = 0.0;
  // Exactly-once cursors (A09): 1 + interval index of the last committed
  // event of the channel family (0 = none). Plans at or before the cursor
  // are replays and are refused by SourceTransactionBatch.
  std::uint64_t radiation_emission_cursor = 0U;
  std::uint64_t mechanical_event_cursor = 0U;
  std::uint64_t schema2_reserved = 0U;
  // ---------------------------------------------------- schema 3 (order C2)
  // Persistent vector loss ledgers (code units). Together with the disk and
  // spin vectors they close the angular momentum of everything captured.
  std::array<double, 3> radiated_angular_momentum_code{};          // excess over the 0.998 spin cap
  std::array<double, 3> jet_angular_momentum_code{};               // removed by the BZ jet
  std::array<double, 3> wind_angular_momentum_code{};              // left the disk with the wind
  std::array<double, 3> untracked_angular_momentum_code{};         // inner share when no spin is evolved
  std::array<double, 3> merger_unresolved_angular_momentum_code{};  // unresolved inspiral plus GW loss
  std::array<double, 3> gw_momentum_code{};                        // (E/c^2) v_cm of merger GW losses
  std::array<double, 3> mass_defect_momentum_code{};               // (dm_defect) v of the escaping mass-energy
  double gw_energy_code = 0.0;
  double low_accretion_mass_code = 0.0;  // inner mass accreted below 1e-3 mdot_E
  double low_accretion_time_code = 0.0;  // proper time spent there while accreting
  double held_inflow_mass_code = 0.0;    // inflow refused for lack of disk angular momentum (stayed in disk)
  // ---------------------------------------------------- schema 4 (order C6)
  // Elements and metals of the gas converted into the hole at seeding. They
  // never enter the disk, the wind or the feedback budgets.
  std::array<double, k_chemical_element_count> captured_element_mass_code{};
  double captured_metal_mass_code = 0.0;

  [[nodiscard]] double pendingEjectaMassCode() const noexcept { return pending_wind_mass_code; }
  [[nodiscard]] double dynamicalMassCode() const noexcept {
    return horizon_mass_code + disk_mass_code + pending_wind_mass_code;
  }
};

// Byte size of a schema-1 row: every schema-2 field is appended after it
// (schema 1 ended with two uint32 lanes, so the first appended double starts
// exactly at the old sizeof).
inline constexpr std::size_t k_bh_engine_record_v1_bytes = offsetof(BlackHoleEngineRecord, birth_time_code);

inline constexpr std::size_t k_bh_engine_record_v2_bytes =
    offsetof(BlackHoleEngineRecord, radiated_angular_momentum_code);
inline constexpr std::size_t k_bh_engine_record_v3_bytes =
    offsetof(BlackHoleEngineRecord, captured_element_mass_code);

// Refuses invalid persistent input: non-finite values, non-positive horizon
// mass, negative reservoirs, or |a| > 1 beyond rounding when (G, c) are given.
void validateBlackHoleEngineRecord(const BlackHoleEngineRecord& record, double newton_g_code = 0.0,
                                   double speed_of_light_code = 0.0);

// Cursor helpers: interval -> stored cursor and back.
[[nodiscard]] constexpr std::uint64_t bhEventCursorFor(std::uint64_t interval_index) noexcept {
  return interval_index + 1U;
}
[[nodiscard]] constexpr bool bhEventCursorInterval(std::uint64_t cursor, std::uint64_t& interval_index) noexcept {
  if (cursor == 0U) return false;
  interval_index = cursor - 1U;
  return true;
}

class BlackHoleEngineStore {
 public:
  BlackHoleEngineStore() = default;
  // Load the module sidecar (empty store when absent). Throws on schema or
  // stride mismatch (never reinterprets foreign bytes).
  explicit BlackHoleEngineStore(const core::SimulationState& state);

  [[nodiscard]] bool has(std::uint64_t particle_id) const;
  [[nodiscard]] BlackHoleEngineRecord get(std::uint64_t particle_id) const;
  void put(std::uint64_t particle_id, const BlackHoleEngineRecord& record);
  void erase(std::uint64_t particle_id);
  // Initialize records of BH rows that have none, adopting the legacy lanes
  // (horizon = subgrid mass; disk/pending zero). Returns rows initialized.
  std::size_t adoptLegacyBlackHoles(const core::SimulationState& state);
  // Replace the module sidecar. Rows of particles that no longer exist
  // locally are dropped; a live BH row without a record is refused.
  void store(core::SimulationState& state) const;
  // Pass 03 (E03): the fallible half of store(): builds and validates the
  // replacement block (live-row filtering, payload serialization) WITHOUT
  // touching `state`. Transactions call
  //   auto prepared = state.sidecars.prepare(store.buildBlock(state, extra));
  // before their collective vote and state.sidecars.publish(prepared)
  // (noexcept) in the publication phase. `extra_live_ids` (sorted) are BH
  // particles that will exist at publication but are not yet in the
  // particle tables (seeding stages its new particles alongside).
  [[nodiscard]] core::ModuleSidecarBlock buildBlock(const core::SimulationState& state,
                                                    const std::vector<std::uint64_t>& extra_live_ids = {},
                                                    const std::vector<std::uint64_t>& retired_ids = {}) const;
  [[nodiscard]] std::size_t size() const noexcept { return m_ids.size(); }
  [[nodiscard]] const std::vector<std::uint64_t>& ids() const noexcept { return m_ids; }

 private:
  std::vector<std::uint64_t> m_ids;  // sorted stable particle IDs
  std::vector<BlackHoleEngineRecord> m_records;
};

}  // namespace cosmosim::physics

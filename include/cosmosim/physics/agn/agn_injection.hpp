#pragma once

// CHUI-RT-BH-AGN-REF-v1, AGN companion (AGN01-AGN05): conservative injection
// of the BH engine's pending channel budgets into owned leaf gas.
//
// Budgets come only from the chui_bh_engine_v1 pending lanes (the injector
// never recomputes a luminosity). Channels (P0):
//  * thermal   continuous: dE_i = omega_i/sum(omega) Q_th (omega_i = integral_cell K dV);
//              reservoir : released when Q >= dT sum_i w_i m_i c_v,i with c_v,i = u_i/T_i
//              (actual cell EOS ratio; ideal-gas constant c_v assumption) and distributed
//              proportional to w_i m_i c_v,i (uniform dT on the kernel-weighted mass).
//  * kicks     radial pattern q_i = omega_i r_hat_i; amplitude from the energy-consistent
//              quadratic C A^2 + B A = Q including pre-existing gas velocities and the BH
//              recoil (B -= Q_net . v_bh, C += |Q_net|^2/(2 M_bh)); stable root.
//  * jets      bipolar cones (half opening angle) about the disk angular-momentum axis;
//              each lobe normalized independently so the lobe momenta are exactly equal
//              and opposite (zero recoil); amplitude from the same quadratic. Mass is the
//              ambient gas (entrainment transfers momentum, never creates mass).
//  * winds     mass from the disk-wind reservoir (pending_wind_mass), radial in the BH
//              rest frame at v_w; dp = dm v_w r_hat + dm v_bh, dE = dm (u_w + |v_w|^2/2)
//              + v_bh . dp_rest + dm |v_bh|^2/2; u_w from the energy remainder; if the
//              budget cannot launch the mass at v_w only the launchable mass is ejected
//              (rest stays pending, flagged). Recoil R = sum dm v_w r_hat goes to the BH
//              and its kinetic change is charged to the wind budget.
//  * radiation none -> recorded as escaping; local_empirical -> declared fraction to the
//              thermal channel (no RT); rt_transport -> left pending for the RT source
//              provider (transported exactly once).
// The per-cell update is the conservative transaction convention: the thermal
// increment is dE - dK with dK = |p+dp|^2/(2(m+dm)) - |p|^2/(2m) (never the
// requested kinetic energy deposited again as heat). Magnetic faces are never
// touched (MHD authority). Nonrelativistic domain: any cell velocity increment
// above max_velocity_c_fraction c holds the channel (rejected, never capped).
// Missing support (no owned leaf cells, empty lobe, undefined axis) retains
// the budget with a diagnostic flag.
//
// Pass 02 corrections:
//  * A05 sequential channel staging. Channels are applied in the fixed order
//    thermal -> kick -> jet -> wind on the evolving staged state. The jet
//    quadratic includes the kick cross term: for cell i at fixed mass,
//    dK_i = v.dp_k + |dp_k|^2/2m + v.dp_j + |dp_j|^2/2m + dp_k.dp_j/m, so the
//    jet linear coefficient is B_j + A_k X with X = sum_lobes s omega^2 (r.n)/(m W).
//    Distinct sources never stack momentum in one cell within an interval:
//    when two or more momentum-carrying sources share a support cell, only
//    the source with the smallest interval-rotated priority hash
//    (splitmix64(bh_id ^ interval)) injects momentum channels; the others
//    retain their kick/jet/wind budgets (held_overlap). Independent of rank
//    layout and threading (each cell's owner sees every routed source).
//  * A06 recoil frame. A mass-loaded release (wind, mass-loaded jet) is
//    boosted with the BH velocity AFTER the kick recoil, v_b'. The closed-
//    system energy drawn from the budget is E_rest + |P|^2/(2 M') (P = rest-
//    frame net ejected momentum, M' = dynamical mass after release); the
//    v_b'.P and dm|v_b'|^2/2 terms cancel between gas and BH and are not
//    charged to the budget (the pass-01 -v_bh.P term was wrong).
//  * A11 jet models: momentum_entrainment (energy-constrained, derived speed;
//    effective lobe velocity reported) or mass_loaded_disk (velocity-
//    constrained, m_j = 2 E_j / v_j^2 from the disk-wind reservoir, equal
//    masses per lobe, rest-frame net momentum zero; mass-limited releases
//    keep the unused energy pending).
//  * A14 adequacy uses the COARSEST recipient width (and the kernel-weighted
//    unresolved mass fraction), not the finest; requests feed the production
//    AMR forced-refinement path; hold_until_resolved retains budgets.
//  * Owner closure gate BEFORE commit: per source, the planned gas energy plus
//    the predicted BH kinetic change must equal the released budget; the
//    collective vote includes this gate (no post-mutation first check).
//    The gate allows 1e-10 of the released energy; with an active kick or momentum
//    jet it also allows the round-off of the kinetic terms that cancel (n eps S).
//  * Exactly-once: the record's mechanical_event_cursor is advanced at commit;
//    a source already committed for the interval is not re-injected.

#include <array>
#include <cstdint>
#include <vector>

#include "cosmosim/core/config_rt_bh_agn.hpp"
#include "cosmosim/physics/black_hole/bh_neighborhood.hpp"
#include "cosmosim/physics/rt_bh_agn_frame.hpp"

namespace cosmosim::core {
class SimulationState;
class MemoryGovernor;
}

namespace cosmosim::physics {

// Nonnegative root of C A^2 + B A = Q (Q >= 0, C >= 0). Returns false when
// no nonnegative root exists (C = 0 and B <= 0 with Q > 0).
[[nodiscard]] bool solveEnergyConsistentAmplitude(double c, double b, double q, double& amplitude) noexcept;
[[nodiscard]] double cellKineticIncrement(double m, const std::array<double, 3>& p, double dm,
                                          const std::array<double, 3>& dp) noexcept;

struct AgnRefinementRequest {
  std::uint64_t bh_id = 0U;
  std::array<double, 3> position_stored{};
  double support_radius_stored = 0.0;
  double required_cell_width_proper = 0.0;  // injection diameter / N_j
  double current_cell_width_proper = 0.0;   // pass 02: COARSEST recipient width
  double unresolved_mass_fraction = 0.0;    // pass 02: kernel-weighted mass in cells wider than required
  // Pass 03 (E06): typed request fields (stored-coordinate widths for the
  // regrid lattice cover, origin interval for chronology/diagnostics).
  std::uint64_t interval_index = 0U;
  double required_cell_width_stored = 0.0;
  double coarsest_cell_width_stored = 0.0;
};

// AGN specification 8: one black hole's part in one evaluation, kept by its
// owner rank. Energies and masses are the applied amounts in code units (proper
// frame); "pending_*" is the reservoir left after the evaluation. Rows exist for
// every black hole with a pending channel or radiation to dispose of.
struct AgnSourceHistory {
  std::uint64_t bh_id = 0U;
  double eddington_rate_ratio = 0.0;
  double thermal_code = 0.0;
  double kinetic_budget_code = 0.0;
  double jet_budget_code = 0.0;
  double wind_budget_code = 0.0;
  double wind_mass_code = 0.0;
  double jet_mass_code = 0.0;
  double radiation_escaped_code = 0.0;
  double radiation_coupled_code = 0.0;
  double pending_thermal_code = 0.0;
  double pending_kick_code = 0.0;
  double pending_jet_code = 0.0;
  double pending_wind_code = 0.0;
  double pending_wind_mass_code = 0.0;
  double recoil_velocity_x = 0.0;  // change of the black hole's peculiar velocity
  double recoil_velocity_y = 0.0;
  double recoil_velocity_z = 0.0;
  double lobe_imbalance = 0.0;
  double kernel_radius_proper = 0.0;
  double support_cells = 0.0;
  double coarsest_cell_width_proper = 0.0;
  double support_temperature = 0.0;  // kernel-mass-weighted, before the deposit
  double energy_residual = 0.0;      // |gas + black hole change - released| / released
  double momentum_residual = 0.0;    // relative to the larger momentum change
  std::uint64_t resolution_inadequate = 0U;
  std::uint64_t held = 0U;  // a mechanical budget was held back
  std::uint64_t accretion_flags = 0U;  // the engine record's BlackHoleEngineFlag bits
  // C14, zero without the jet tracer lane. Jet material in the gas cells that
  // are closer to this black hole than to any other (ties: lower ID), after the
  // deposit. Mass counts all of it; volume (proper) and radius (proper, to the
  // farthest cell centre) count cells with at least k_agn_jet_tracer_cutoff.
  double jet_tracer_mass_code = 0.0;
  double jet_tracer_volume_code = 0.0;
  double jet_tracer_radius_code = 0.0;
};

// Owner, 31 December 2026: 1% of the cell's mass.
inline constexpr double k_agn_jet_tracer_cutoff = 0.01;

struct AgnInjectionReport {
  std::uint64_t sources = 0U;
  std::uint64_t held_no_support = 0U;
  std::uint64_t held_lobe_imbalance = 0U;
  std::uint64_t held_velocity_domain = 0U;
  std::uint64_t held_axis_undefined = 0U;
  std::uint64_t reservoir_waiting = 0U;
  std::uint64_t unresolved_injection = 0U;
  std::uint64_t held_overlap = 0U;            // pass 02 (A05): momentum channels deferred (shared support)
  std::uint64_t held_unresolved = 0U;         // pass 02 (A14): hold_until_resolved
  std::uint64_t replay_skipped = 0U;          // pass 02: interval already committed (cursor)
  double max_unresolved_mass_fraction = 0.0;  // pass 02 (A14): kernel-weighted mass in under-resolved cells
  double max_jet_effective_velocity_code = 0.0;  // pass 02 (A11): entrainment jets, max lobe cell dv
  double jet_mass_injected_code = 0.0;        // pass 02 (A11): mass-loaded jets
  double thermal_injected_code = 0.0;
  double kinetic_budget_injected_code = 0.0;
  double jet_budget_injected_code = 0.0;
  double wind_budget_injected_code = 0.0;
  double wind_mass_injected_code = 0.0;
  double radiation_escaped_code = 0.0;
  double radiation_locally_coupled_code = 0.0;
  double max_energy_closure_residual = 0.0;
  double max_lobe_imbalance = 0.0;
  std::vector<std::uint32_t> touched_gas_rows;
  // Pass 02 (A10): committed rows with their pre-commit specific internal
  // energy, for the single thermodynamic refresh contract before any
  // dependent stage (RT) reads temperature/pressure caches.
  std::vector<SourceTouchedRow> thermodynamic_touches;
  std::vector<AgnRefinementRequest> refinement_requests;
  std::vector<AgnSourceHistory> source_history;  // this rank's black holes, ordered by ID
  bool gas_mutated = false;
};

struct AgnInjectionContext {
  ProperFrameContext frame{};
  double time_end_code = 0.0;
  std::uint64_t interval_index = 0U;
  BhOwnedLeafView leaves{};
  PeriodicBox box{};
  double mass_floor_code = 1.0e-20;
  double specific_internal_energy_floor_code = 0.0;
  // Optional. The owner-side lists (one entry per local black hole) are
  // reserved here before they are built; a refusal rejects on every rank.
  core::MemoryGovernor* memory_governor = nullptr;
};

class AgnFeedbackInjector {
 public:
  explicit AgnFeedbackInjector(core::AgnFeedbackConfig config);
  // Collective. Reads/writes pending budgets in the chui_bh_engine_v1 store.
  [[nodiscard]] AgnInjectionReport apply(core::SimulationState& state, const AgnInjectionContext& context,
                                         BhSupportExchange& exchange) const;
  [[nodiscard]] const core::AgnFeedbackConfig& config() const noexcept { return m_config; }

 private:
  core::AgnFeedbackConfig m_config;
};

}  // namespace cosmosim::physics

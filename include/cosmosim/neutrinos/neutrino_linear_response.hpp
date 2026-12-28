#pragma once

// CHUI-EXT-PHYS-REF-v1 N03: massive-neutrino long-range source models for
// the periodic PM operator (gravity::PmSpectralSourceHook). Two DISTINCT,
// separately admitted models:
//
// (a) kTransferRatio — instantaneous ratio R(k, a) = delta_ncdm / delta_cb
//     interpolated from versioned Boltzmann tables (spectral::
//     BoltzmannTransferSet). The neutrino perturbation is slaved to the
//     current cold mode with a PRESCRIBED linear-theory correlation; it does
//     not respond to the simulated potential. Never labelled linear response.
//
// (b) kLinearResponse — Newtonian collisionless linear response to the
//     evolving cold + neutrino potential (derivation in
//     docs/architecture/chui_extended_physics_numerical_contracts_pass01.md,
//     section N03). In superconformal time ds = dt / a^2, comoving x, with
//     u = q / m the conserved canonical velocity of the nonrelativistic
//     Fermi-Dirac distribution and F(y) = <sinc(y x)>_FD its characteristic
//     function (x = q c / (k T_nu,0), y = k u_0 tau, u_0 = k T_nu,0 / (m c)):
//
//       delta_nu(k, s) = [delta_nu,i - theta_nu,i (s - s_i)] F(k u_0 (s - s_i))
//         + int_{s_i}^{s} ds' (s - s') F(k u_0 (s - s')) 4 pi G a(s')^4
//               [rho_cb(s') delta_cb(k, s') + rho_nu(s') delta_nu(k, s')],
//
//     theta_s = i k . dx/ds (continuity d delta/ds = -theta_s; theta_s = a
//     theta_conformal). The cold history enters through the PHASE-COHERENT
//     amplitude approximation delta_cb(k, s') = delta_cb(k, s) A(k, s')/A(k, s)
//     with A the measured rms amplitude of the deposited cold density in |k|
//     bins (Ali-Haimoud & Bird 2013 style; recalled lead). The (s - s')
//     weight vanishes at s' = s, so the update is explicit. Domain:
//     <|p|>/(m c) below the admitted bound at a_begin for every eigenstate,
//     sub-horizon PM wavenumbers, periodic box.
//
//     Unequal masses: eigenstates of equal mass form one group g with its own
//     velocity scale u_g and its own delta_g, obeying the equation above with
//     F(k u_g tau) and the source 4 pi G a^4 [rho_cb delta_cb +
//     sum_h rho_h delta_h]. R = sum_g rho_g R_g / sum_g rho_g. Initial values
//     per group come from the per-eigenstate table columns (class_tk).
//
// State: per |k| bin a bounded history (s, a, A, R). It is authoritative run
// state: persisted as the whole-block module sidecar `chui_neutrino_response_v1`
// (restart round trip, replicated identically on every rank after the
// collective reduction) and replayed deterministically on retry: a solve at a
// scale factor <= the newest history entry truncates the later entries
// before recomputing (rollback-safe without a separate journal). A full
// history REFUSES (never drops entries).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/gravity/pm_spectral_hook.hpp"
#include "cosmosim/parallel/distributed_memory.hpp"
#include "cosmosim/spectral/boltzmann_tables.hpp"

namespace cosmosim::neutrinos {

inline constexpr const char* k_neutrino_response_module = "chui_neutrino_response_v1";
// Corrective pass 04 (A02-02): schema 2 added a physics/table identity hash;
// continuation (A04-10) schema 3 extends it to every expansion input
// (Lambda, curvature, radiation lanes, N_ur). Schemas 1/2 are restored only
// through restoreFrom(registry, outer_config_hash_verified = true).
inline constexpr std::uint32_t k_neutrino_response_schema = 3U;
// Unequal masses (A8): the initial rows and every history ratio row carry one
// block of bins per mass group. Equal masses keep schema 3 unchanged.
inline constexpr std::uint32_t k_neutrino_response_schema_unequal_masses = 4U;

// Characteristic function of the nonrelativistic FD velocity distribution,
// F(y) = int x^2 f(x) sinc(x y) dx / int x^2 f(x) dx, f = 1/(e^x + 1).
// Table on y in [0, 50] (step 0.01, 4-point Lagrange) and the asymptotic
// series F ~ (1/(2y^4) + 1/(2y^6) + 3/(2y^8)) / ((3/2) zeta(3)) beyond.
[[nodiscard]] double fermiDiracCharacteristicFunction(double y);
// Direct oscillatory quadrature (reference for tests; panel count grows with y).
[[nodiscard]] double fermiDiracCharacteristicFunctionQuadrature(double y);

// Superconformal-time interval s(a1) - s(a0) = int da / (a^3 H) [SI s].
[[nodiscard]] double superconformalTimeIntervalSi(const core::LambdaCdmBackground& background, double a0, double a1);

struct NeutrinoSourceSettings {
  core::NeutrinoMethodConfig method = core::NeutrinoMethodConfig::kTransferRatio;
  std::size_t k_bins = 64U;
  std::size_t history_capacity = 4096U;
  double k_min_h_mpc = 0.0;
  double k_max_h_mpc = 0.0;
  double hubble_param = 0.0;           // converts k [1/Mpc] -> [h/Mpc]
  double code_length_mpc = 1.0;        // converts PM k [1/code length] -> [1/Mpc]
  double omega_baryon = 0.0;
};

// Species spectrum of one PM solve: the deposited cold field measured on the
// PM mesh, and the neutrino ratio applied at the same epoch.
struct SpeciesSpectrumSnapshot {
  double scale_factor = 0.0;
  double neutrino_fraction = 0.0;    // f_nu = rho_nu / (rho_cb + rho_nu)
  std::vector<double> k_h_mpc;       // bin centers [h/Mpc]
  std::vector<double> modes;         // mesh modes per bin (all ranks)
  std::vector<double> cold_power;    // P_cc per bin [(Mpc/h)^3], 0 where modes = 0
  std::vector<double> ratio;         // delta_nu / delta_cb per bin
};

// CSV of one snapshot: cold, cross, neutrino and total matter P(k) with
// P_cn = R P_cc and P_nn = R^2 P_cc. Empty bins are omitted. The cold shot
// noise is reported, never subtracted.
[[nodiscard]] std::string formatSpeciesSpectrumCsv(const SpeciesSpectrumSnapshot& snapshot, double cold_shot_noise);

class NeutrinoSpectralSource final : public gravity::PmSpectralSourceHook {
 public:
  NeutrinoSpectralSource(const core::LambdaCdmBackground& background, spectral::BoltzmannTransferSet tables,
                         NeutrinoSourceSettings settings, const parallel::MpiContext* mpi,
                         core::MemoryGovernor* governor);

  // Builds the engine from a frozen configuration (loads and verifies the
  // tables). Returns null for methods that need no PM hook.
  [[nodiscard]] static std::unique_ptr<NeutrinoSpectralSource> fromConfig(const core::SimulationConfig& config,
                                                                          const parallel::MpiContext* mpi,
                                                                          core::MemoryGovernor* governor);

  // gravity::PmSpectralSourceHook
  void beginSolve(double scale_factor) override;
  [[nodiscard]] bool needsObservation() const noexcept override;
  [[nodiscard]] std::size_t binCount() const noexcept override { return m_bin_k_h_mpc.size(); }
  [[nodiscard]] std::size_t binIndex(double k_pm) const noexcept override;
  void finalizeObservation(std::span<const double> local_bin_power, std::span<const double> local_bin_modes) override;
  void requireWavenumberDomain(double k_min_pm, double k_max_pm) const override;
  [[nodiscard]] double multiplier(double k_pm) const noexcept override;
  [[nodiscard]] std::uint64_t fingerprint() const noexcept override;
  [[nodiscard]] bool needsSpectrum() const noexcept override { return m_capture_spectrum && !m_solve_is_rebuild; }
  void recordSpectrum(std::span<const double> local_bin_power, std::span<const double> local_bin_modes) override;

  // The next solve rebuilds the mesh of an already accepted PM field (after a
  // rejected step) and is not a new epoch: when its scale factor is the newest
  // history entry, the history and multipliers are left as they are.
  void markNextSolveAsRebuild() noexcept { m_next_solve_is_rebuild = true; }
  void enableSpectrumCapture() noexcept { m_capture_spectrum = true; }
  // Snapshot of the latest solve; empty spans until a captured solve ran.
  [[nodiscard]] const SpeciesSpectrumSnapshot& latestSpectrum() const noexcept { return m_spectrum; }
  // Number of distinct eigenstate masses (1 for degenerate masses).
  [[nodiscard]] std::size_t massGroupCount() const noexcept { return m_groups.size(); }

  // Current R(k) = delta_nu / delta_cb per bin (after the last solve), all
  // eigenstates weighted by their densities.
  [[nodiscard]] std::span<const double> responseRatio() const noexcept { return m_current_ratio; }
  [[nodiscard]] std::span<const double> binCentersHMpc() const noexcept { return m_bin_k_h_mpc; }
  [[nodiscard]] std::size_t historySize() const noexcept { return m_history_s.size(); }
  // rho_nu(a) / rho_cb(a) from the background authority.
  [[nodiscard]] double densityFraction(double scale_factor) const;
  // Upper bound of the neglected short-range neutrino force: M(k) - 1 at k.
  [[nodiscard]] double shortRangeOmissionBound(double k_pm) const noexcept { return multiplier(k_pm) - 1.0; }

  // Persistence (whole-block module sidecar).
  [[nodiscard]] core::ModuleSidecarBlock serialize() const;
  void restore(const core::ModuleSidecarBlock& block);
  void storeTo(core::ModuleSidecarRegistry& registry) const { registry.upsert(serialize()); }
  // Restores when the sidecar exists; returns whether it did. An absent
  // sidecar leaves the live state untouched (fresh-run first use). The
  // caller decides whether absence is legal (GravityRuntime startup
  // initialization refuses a restart that requires history, A02-01).
  [[nodiscard]] bool restoreFrom(const core::ModuleSidecarRegistry& registry);
  // Legacy-schema migration (A04-10): the restart owner passes true only
  // after verifying the checkpoint's normalized configuration hash.
  [[nodiscard]] bool restoreFrom(const core::ModuleSidecarRegistry& registry, bool outer_config_hash_verified);
  [[nodiscard]] double lastHistoryScaleFactor() const noexcept;
  [[nodiscard]] std::size_t serializedBytes() const noexcept;
  [[nodiscard]] std::uint64_t identityHash() const noexcept { return m_identity_hash; }

  // Pass 04 (M04-01): bounded rollback journal driven by the gravity cycle
  // transaction owner (GravityRuntime begin/commit/rollbackCycleTransaction).
  // beginTransaction() records the opening accepted state: history length,
  // current ratio/multiplier, the first-use initial-epoch fields (including
  // the empty-history status) and any accepted history entries a replay
  // truncation pops during the transaction (bounded by
  // k_journal_max_saved_entries; exceeding it refuses the solve, never drops
  // data). rollbackTransaction() restores exactly that state without
  // allocation (history vectors keep their reserved capacity), so no rejected
  // node survives and no accepted node is counted twice. Outside a
  // transaction the source behaves as before.
  static constexpr std::size_t k_journal_max_saved_entries = 8U;
  void beginTransaction();
  void commitTransaction() noexcept;
  void rollbackTransaction() noexcept;
  [[nodiscard]] bool transactionOpen() const noexcept { return m_journal_open; }

  // Pure evaluation of the linear-response ratio for one bin given an
  // explicit history (exposed for analytic tests): s nodes ascending,
  // amplitude ratios A(s_j)/A(s_now), ratios R_h(s_j) flattened
  // [j * massGroupCount() + h], scale factors a_j; returns R of `group`.
  [[nodiscard]] double evaluateLinearResponse(std::size_t bin, double s_now, double a_now,
                                              std::span<const double> s_nodes, std::span<const double> a_nodes,
                                              std::span<const double> amplitude_over_now,
                                              std::span<const double> ratio_nodes, std::size_t group = 0U) const;

 private:
  struct MassGroup {
    std::vector<std::size_t> species;  // eigenstate indices sharing one mass
    double velocity_scale_m_s = 0.0;   // u_0 = k T_nu,0 / (m c)
  };
  [[nodiscard]] double groupDensityParameter(std::size_t group, double scale_factor) const;
  void computeTransferRatio(double scale_factor);
  void computeLinearResponse(double scale_factor, std::span<const double> amplitude);
  [[nodiscard]] double superconformalTimeSi(double scale_factor) const;

  core::LambdaCdmBackground m_background;
  spectral::BoltzmannTransferSet m_tables;
  NeutrinoSourceSettings m_settings;
  const parallel::MpiContext* m_mpi = nullptr;
  core::MemoryReservation m_reservation;
  std::uint64_t m_identity_hash = 0U;    // A02-02 restart provenance identity
  bool m_allow_legacy_identity = false;  // A04-10 (set only inside restoreFrom(.., true))
  std::vector<MassGroup> m_groups;       // ordered by first eigenstate index
  double m_pm_k_to_si = 0.0;             // 1/Mpc -> 1/m
  double m_initial_scale_factor = 0.0;
  std::vector<double> m_initial_delta_ratio;   // delta_nu,i / delta_cb,i [group * bins + bin]
  std::vector<double> m_initial_theta_ratio_s; // theta_nu,i (s-time, 1/s) / delta_cb,i per bin
  std::vector<double> m_bin_k_h_mpc;
  std::vector<double> m_bin_ln_edges;          // ln(k [h/Mpc]) edges, size bins + 1
  // History (bounded): amplitude [entry * bins + bin], ratio
  // [(entry * groups + group) * bins + bin].
  std::vector<double> m_history_s;
  std::vector<double> m_history_a;
  std::vector<double> m_history_amplitude;
  std::vector<double> m_history_ratio;
  std::vector<double> m_current_ratio;
  std::vector<double> m_current_multiplier;
  double m_solve_scale_factor = 0.0;
  bool m_solve_open = false;
  // Rollback journal (pass 04, M04-01). Capacities reserved at construction.
  bool m_journal_open = false;
  std::size_t m_journal_size = 0U;       // opening history length
  std::size_t m_journal_min_size = 0U;   // smallest length reached while open
  double m_journal_initial_scale_factor = 0.0;
  std::vector<double> m_journal_initial_delta_ratio;
  std::vector<double> m_journal_initial_theta_ratio_s;
  std::vector<double> m_journal_current_ratio;
  std::vector<double> m_journal_current_multiplier;
  // Accepted entries popped by a replay truncation, in increasing index order
  // after rollback sorting: (s, a) and bins-sized amplitude/ratio rows.
  std::vector<std::size_t> m_journal_saved_index;
  std::vector<double> m_journal_saved_s;
  std::vector<double> m_journal_saved_a;
  std::vector<double> m_journal_saved_amplitude;
  std::vector<double> m_journal_saved_ratio;
  // A02-04 per-solve workspaces (reserved at construction).
  std::vector<double> m_work_history_amplitude_ratio;
  std::vector<double> m_work_history_ratio;
  std::vector<double> m_work_new_row;
  bool m_capture_spectrum = false;
  bool m_next_solve_is_rebuild = false;
  bool m_solve_is_rebuild = false;
  SpeciesSpectrumSnapshot m_spectrum;
  std::vector<double> m_work_power;
  std::vector<double> m_work_modes;
  std::vector<double> m_work_amplitude;
  std::vector<std::size_t> m_work_observed;
};

}  // namespace cosmosim::neutrinos

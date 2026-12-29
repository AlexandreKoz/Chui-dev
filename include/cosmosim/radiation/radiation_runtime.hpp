#pragma once

// CHUI-RT-BH-AGN-REF-v1 radiation runtime (RT01-RT07 composition):
// canonical state allocation, two-stage PD-ARS IMEX subcycling over one
// accepted source interval, time-integrated emission, cosmological edge
// transfer, staged atomic radiation+matter commit and ledgers.
//
// IMEX (He, Wibking & Krumholz 2024, MNRAS 531, 1228, eqs. 28-29; first
// stage evaluated at the END time t_{n+1}, both stages implicit in S):
//   U*      = U^n + dt T(U^n, t_n)     + dt   S(U*, t_{n+1})
//   U^{n+1} = U^n + dt/2 [T(U^n,t_n) + T(U*,t_{n+1})] + dt/2 [S(U*) + S(U^{n+1})]
// S(U*) is recovered exactly as (U* - U_rhs)/dt from the stage-1 solve (no
// re-evaluation). Emission j is part of T, so the PD-ARS weights integrate a
// constant luminosity exactly once over the substep (never full luminosity
// in both stages). Streaming is second order; asymptotic diffusion is
// first-order in time — no global second-order claim. The explicit
// reference integrator (kExplicitReference) uses U^{n+1} = U^n + dt T(U^n)
// followed by the implicit S(dt) solve (split comparator only).
// Transport CFL always applies (dt_rt = cfl / sum_d c_hat/dx_phys,d); the
// last substep is shortened to land exactly on the interval end; rejected
// substeps roll back and retry with dt/2 up to max_retries; exhaustion
// throws with cell/regime information (no partial commit).
// Commit: the radiation lanes and the matter exchange (gas total energy and
// momentum through SourceTransactionBatch, channel kRtMatterExchange) are
// staged together and applied only after the whole interval succeeded.

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/config_rt_bh_agn.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/physics/rt_bh_agn_frame.hpp"
#include "cosmosim/physics/radiation_background.hpp"
#include "cosmosim/radiation/radiation_matter_coupling.hpp"
#include "cosmosim/radiation/radiation_spectrum.hpp"
#include "cosmosim/radiation/radiation_transport.hpp"

namespace cosmosim::radiation {

enum class RadiationCouplingModel : std::uint8_t { kNone = 0, kGreyThermalReference = 1, kPhotoionization = 2 };

struct RadiationRuntimeSettings {
  core::RadiationTransportConfig config{};
  RadiationSpectralDefinition spectrum{};
  RadiationTransportSettings transport{};
  RadiationCouplingConstants coupling{};
  RadiationCouplingModel coupling_model = RadiationCouplingModel::kNone;
  // CHUI-EXT-PHYS-REF-v1 F01: optional governor; when set, the interval work
  // copies are reserved (kPhaseResident) BEFORE allocation and released at
  // the end of advanceInterval (radiationIntervalWorkspaceBytes). Not owned.
  core::MemoryGovernor* governor = nullptr;
  // Pass 03: joint photoionization + radiative recombination stage
  // (PhotochemistryCell::joint_recombination). Default OFF. Admission keeps
  // physics.rt_opacity_model=photoionization FAIL_CLOSED: the species-
  // evolving thermochemistry backend would recombine the same species a
  // second time until it excludes them for RT-coupled cells (not
  // implemented). Available to the reference API and tests.
  bool joint_recombination = false;
  // Joint mode: T_CMB(z=0) for Compton exchange in cosmological runs, 0 off.
  double compton_t_cmb0_k = 0.0;
  // Test hook, 0 in production: advanceInterval rejects this many substep
  // attempts after their solves have run, as if a local solve had not
  // converged, so the retry path can be tested.
  std::uint32_t test_rejected_substeps = 0U;
};

// Pass 04 v03 (M01/M02) live allocation formula of
// RadiationRuntime::advanceInterval (source estimate, not RSS):
//  * three RadiationWorkState copies of four lanes (u, ustar, rate) — the
//    low-storage PD-ARS identity (see advanceInterval) replaced the former
//    six copies (u, t0, t1, tmp, ustar, unew) and the dense source lane;
//  * the sparse source list (value index, rate) per deposit;
//  * coupled modes: GasConst once (row + density [+ T/u grey]) and GasVar
//    twice (4 lanes, +8 photochemistry lanes), the patch-id map and the
//    commit staging (increment + composition transfer per cell);
//  * record offsets and the 6 x groups per-cell scratch.
// Topology/halo buffers are admitted separately (RadiationTopology bounds).
[[nodiscard]] std::uint64_t radiationIntervalWorkspaceBytes(std::size_t nvalues, std::size_t ncells,
                                                            RadiationCouplingModel model, std::size_t source_terms,
                                                            std::uint32_t groups, std::size_t hydro_patches);

// Time-integrated source deposit: comoving energy-density rate added to one
// record cell and group over the whole interval (isotropic: no net flux).
// Pass 02 (A08): `comoving_energy_rate` is the PHYSICAL emission rate of the
// donor (a^4 x proper energy per proper volume per proper time). The runtime
// converts it once into the radiation-moment credit of the selected time
// evolution: x (c_hat / c) under the mixed-frame RSLA of RT companion 6, so
// the closed-source invariant E_gas + (c/c_hat) sum E_g gains exactly the
// donor's physical energy (identity at full c).
struct RadiationSourceDeposit {
  std::uint32_t record = 0U;
  std::uint32_t cell = 0U;
  std::uint32_t group = 0U;
  double comoving_energy_rate = 0.0;
};

struct RadiationIntervalInputs {
  double dt_proper_code = 0.0;
  double scale_factor_begin = 1.0;
  double scale_factor_end = 1.0;
  double hubble_begin_code = 0.0;
  double hubble_end_code = 0.0;
  std::uint64_t interval_index = 0U;
  physics::ProperFrameContext frame_end{};
  std::vector<RadiationSourceDeposit> sources;
  // Joint mode: UV background at this interval (zero: none) and whether it is
  // self-shielded. The transported groups must not contain it.
  physics::UvBackgroundRates background{};
  bool background_self_shielding = false;
};

struct RadiationIntervalReport {
  std::uint32_t substeps = 0U;
  std::uint32_t retries = 0U;
  std::uint64_t newton_iterations = 0U;
  std::uint64_t first_order_fallbacks = 0U;
  std::uint64_t hll_fallback_faces = 0U;
  double emitted_comoving_energy = 0.0;           // radiation-moment credit (x c_hat/c), accepted weights
  double emitted_physical_comoving_energy = 0.0;  // donor physical energy (pass 02 A08; equal at full c)
  // Accepted-path boundary ledger (pass 02 D05): PD-ARS h/2 (B0 + B1), the
  // explicit comparator h B0, the first-order fallback h B_f. Rejected and
  // discarded stages never contribute.
  double boundary_outflow_comoving_energy = 0.0;
  double redshift_leaked_comoving_energy = 0.0;
  double gas_energy_exchange_code = 0.0;          // proper energy given to gas (sum)
  double radiation_energy_change_comoving = 0.0;  // sum E_comov V_comov change
  double rsla_invariant_residual = 0.0;           // |d(E_gas + (c/c_hat) E_rad) - sources + outflow| / scale
  // Pass 02 (A08): gate applied BEFORE the collective commit vote whenever
  // the residual is defined (isolated frames, grey exchange). Provisional,
  // fixed before qualification (master 8: <= 1e-9 cumulative ledger).
  static constexpr double k_rsla_invariant_gate = 1.0e-9;
  std::vector<std::uint32_t> touched_gas_rows;
  // Pass 04 v03 (A05-01..03): photochemistry exchange of the accepted
  // interval, applied to the composition lanes by this commit (no rate cache).
  // Counts are volume-weighted totals (comoving density x comoving cm^3, i.e.
  // numbers of photons/atoms), independent of AMR cell size and of a.
  double photo_events_count = 0.0;          // GROSS photo-ionizations of the accepted path
  double photo_recombinations_count = 0.0;  // gross recombinations (joint mode only)
  double photo_background_ionizations_count = 0.0;  // by the UV background (joint mode)
  double photo_background_energy_erg = 0.0;         // its heating plus ionization energy
  double photo_net_ionizations_count = 0.0; // from the committed composition deltas
  double photo_species_residual = 0.0;      // |net - (events - recombinations)| / (events + recombinations); 0 with no events
  double photo_recombination_emission_erg = 0.0;  // leaves the gas (case B in joint mode)
  double photo_collisional_ionizations_count = 0.0;  // joint mode only
  double photo_cooling_energy_erg = 0.0;             // joint mode: radiated thermal energy (signed)
  static constexpr double k_species_ledger_gate = 1.0e-9;
  // Energy closure of the photochemistry exchange (EXP-A06-01). absorbed =
  // gas gain + ionization energy change + recombination light + radiated
  // cooling + representation.
  double photo_absorbed_energy_erg = 0.0;         // radiation lane loss, less the carried rounding
  double photo_rounding_energy_erg = 0.0;         // carried lane rounding (each solve within 8 ulp)
  double photo_chemical_energy_change_erg = 0.0;  // from the committed species lanes
  double photo_energy_residual = 0.0;             // GLOBAL |mismatch| / (|absorbed| + recombination light); the round-off floor can let an accepted interval exceed the gate
  static constexpr double k_photo_energy_gate = 1.0e-9;
  double photons_absorbed_count = 0.0;      // radiation side, same accepted weights
  double photon_event_residual = 0.0;       // |events - photons| / photons (gate 1e-9)
  double photoheating_erg = 0.0;            // added to gas total energy
  double photo_ionization_energy_erg = 0.0; // to the chemical reservoir
  double photo_representation_energy_erg = 0.0;  // sum (eps_g - E_abs): group representation
  double photo_pressure_work_erg = 0.0;     // impulse kinetic energy (part of photoheating)
  std::uint64_t capped_absorber_solves = 0U;
  std::uint64_t photo_species_rows = 0U;
  // ---------------------------------------------------------------- pass 03
  // E01: GLOBAL signed ledger of the accepted interval. Every rank forms its
  // local signed increments (sum over its own leaf cells of per-cell
  // increments, compensated summation; never a difference of totals) and the
  // physical-boundary/source terms of the accepted path; the vector is then
  // all-gathered and summed in rank order (deterministic, identical on every
  // rank, independent of the reduction tree). Internal MPI and AMR interface
  // fluxes cancel in the global sums because they are neither sources nor
  // boundary terms. The invariants are those of the evolved mixed-frame RSLA
  // equations (identity at full c):
  //   energy:   E_gas + (c/c_hat) sum_g E_g        (proper volume)
  //   momentum: p_gas + sum_g F_g/(c c_hat) = p_gas + sum_g G_g / c_hat^2
  // with G = F c_hat / c the evolved flux. The donor physical energy Q
  // enters the moment state as (c_hat/c) Q, so the energy invariant gains Q.
  double global_gas_energy_exchange_code = 0.0;        // sum dE_gas (proper code energy)
  double global_radiation_energy_change_comoving = 0.0;
  double global_emitted_comoving_energy = 0.0;          // moment credit, accepted weights
  double global_boundary_outflow_comoving_energy = 0.0;
  std::array<double, 3> global_gas_momentum_exchange_code{};
  std::array<double, 3> global_radiation_flux_change_comoving{};   // sum dG V_comov
  std::array<double, 3> global_boundary_flux_outflow_comoving{};
  std::array<double, 3> boundary_flux_outflow_comoving{};          // local, accepted weights
  double global_energy_invariant_residual = 0.0;   // |change| / scale (isolated frames)
  double global_momentum_invariant_residual = 0.0;
  bool global_ledger_gated = false;                 // the isolated closed-source gate was applied
  double global_photo_events_count = 0.0;
  double global_photons_absorbed_count = 0.0;
  double global_photo_recombinations_count = 0.0;
  double global_photo_net_ionizations_count = 0.0;
  double global_photo_collisional_ionizations_count = 0.0;
  double global_photo_background_ionizations_count = 0.0;
  static constexpr double k_momentum_invariant_gate = 1.0e-9;
};

// Pass 03 (E03): a fully validated, globally agreed but UNPUBLISHED interval.
// prepareInterval() is COLLECTIVE and never mutates canonical state; the
// candidate holds the accepted moments, the staged matter increments and
// composition transfers, and the governor lease of the workspace. Publishing
// is noexcept (copies into pre-sized canonical lanes, applies pre-validated
// increments into existing rows, no allocation). A caller that couples the RT
// commit to another owner (AGN donor receipts) prepares that owner's
// postimage, votes once collectively, and then publishes both.
struct RadiationIntervalCandidate {
  RadiationIntervalReport report;
  std::vector<double> e, gx, gy, gz;  // accepted state: e comoving, g = evolved flux G (x c/c_hat at publish)
  struct GasDelta {
    std::uint32_t row = 0U;
    double energy = 0.0;
    std::array<double, 3> momentum{};
  };
  struct SpeciesTransfer {
    std::uint32_t row = 0U;
    std::uint32_t cell = 0U;             // radiation cell (remainder index / 5)
    std::array<double, 3> event_mass{};  // net HI, HeI and HeII ionization (code mass)
  };
  std::vector<GasDelta> gas_deltas;
  std::vector<SpeciesTransfer> transfers;
  // Zero remainder lane, staged when the state holds none; swapped in at publish.
  core::AlignedVector<double> fresh_species_remainder;
  std::array<std::size_t, 5> species_lane{};
  double flux_scale = 1.0;            // c / c_hat
  double scale_factor_end = 1.0;
  std::size_t canonical_values = 0U;  // canonical lane size the candidate was prepared against
  // EXP-A06-06 seal: what the candidate was solved from. gas_deltas and
  // transfers hold dense rows, so publication is legal only while all of
  // these still match (RadiationRuntime::candidateIsCurrent).
  std::uint64_t cell_index_generation = 0U;
  std::uint64_t radiation_geometry_digest = 0U;  // leaf records, group count, spectrum
  std::uint64_t radiation_input_digest = 0U;     // moments, remainder lane, scale factor
  std::uint64_t matter_digest = 0U;              // gas identity, mass, momentum, energy, composition per row
  core::MemoryReservation workspace;
  bool ready = false;
};

// Allocate zero (vacuum) moments on the owned leaf patches of `state`.
void allocateRadiationState(core::SimulationState& state, const RadiationSpectralDefinition& spectrum,
                            double c_hat_over_c, double scale_factor, std::uint32_t world_rank);
// Pass 03 (E02): the fallible half of allocateRadiationState (no mutation);
// callers publish the result by move after their collective agreement.
[[nodiscard]] core::RadiationMomentSoa buildRadiationState(const core::SimulationState& state,
                                                           const RadiationSpectralDefinition& spectrum,
                                                           double c_hat_over_c, double scale_factor,
                                                           std::uint32_t world_rank);
// Verify the radiation records still match the leaf patch tiling (epoch).
// Continuation (F03): conservative (exact volume-average) remap of the M1
// moments onto the current owned leaf tiling after a production regrid;
// realizability-preserving, first order. Admits the new lanes through
// `governor` (may be null) and hands the retained capacity to the baseline.
void remapRadiationAfterRegrid(core::SimulationState& state, std::uint32_t world_rank,
                               core::MemoryGovernor* governor);

[[nodiscard]] bool radiationRecordsMatchPatches(const core::SimulationState& state, std::uint32_t world_rank,
                                                std::string* reason = nullptr);
// Pass 02 (R05/D06): acceptance of a (re)published radiation state, used
// by the joint regrid transaction BEFORE topology publication and by the
// RMHD restart verifier: record/leaf geometric identity (incl. widths and
// generation), lane consistency, finiteness, E >= 0 and |F| <= c E (relative
// tolerance 1e-12). Pure; returns false with a reason.
[[nodiscard]] bool verifyRadiationState(const core::SimulationState& state, std::uint32_t world_rank,
                                        std::string* reason = nullptr);
// Predicted canonical bytes: 4 lanes * G * 8 * N_cells (PERF01 scale law).
[[nodiscard]] std::uint64_t radiationCanonicalBytes(std::uint64_t cells, std::uint32_t groups);

class RadiationRuntime {
 public:
  explicit RadiationRuntime(RadiationRuntimeSettings settings);
  [[nodiscard]] const RadiationRuntimeSettings& settings() const noexcept { return m_settings; }
  // prepare + publish (RT-only callers; the RT commit is atomic by itself).
  [[nodiscard]] RadiationIntervalReport advanceInterval(core::SimulationState& state,
                                                        const RadiationIntervalInputs& inputs) const;
  // Pass 03 (E03): COLLECTIVE, no canonical mutation. Throws on every rank
  // (agreed) when the interval cannot be accepted.
  [[nodiscard]] RadiationIntervalCandidate prepareInterval(const core::SimulationState& state,
                                                           const RadiationIntervalInputs& inputs) const;
  // LOCAL, noexcept. Applies a ready candidate (its report, including the
  // sorted touched rows, was completed at prepare); terminates on a contract
  // violation (candidate prepared against another canonical layout).
  // True while `state` still matches the seal of `candidate`. Rank-local, no
  // allocation: distributed callers agree on it before their commit vote.
  [[nodiscard]] static bool candidateIsCurrent(const core::SimulationState& state,
                                               const RadiationIntervalCandidate& candidate) noexcept;
  // Terminates on a candidate that is not ready or not current.
  static void publishInterval(core::SimulationState& state, RadiationIntervalCandidate& candidate) noexcept;
  void setMemoryGovernor(core::MemoryGovernor* governor) noexcept { m_settings.governor = governor; }
  // Joint mode: T_CMB(z=0) for Compton exchange, 0 in non-cosmological runs.
  void setComptonCmbTemperature(double t_cmb0_k) noexcept { m_settings.compton_t_cmb0_k = t_cmb0_k; }

 private:
  RadiationRuntimeSettings m_settings;
};

}  // namespace cosmosim::radiation

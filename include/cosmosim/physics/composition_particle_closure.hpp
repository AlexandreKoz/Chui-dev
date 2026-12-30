#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/gas_composition_sidecar.hpp"
#include "cosmosim/hydro/gas_thermodynamic_refresh.hpp"
#include "cosmosim/physics/baryon_composition.hpp"

namespace cosmosim::physics {

// Pass 19 (M07-09/M07-10, REF 8.1/9, N05/N06): the single authoritative
// gas-particle closure of an active composition sidecar.
//
// Definitions (per gas row, extensive lanes M_l in code mass units):
//   composition mass   M_c = sum(element lanes) + sum(dust lanes)
//                          (the composition owner's donor-fraction denominator,
//                          reconciled to the hydro cell mass);
//   particle content   P   = sum_l nu_l M_l   [code mass / amu per particle]
//                          so that N_particles = P / m_u and
//                          mu_amu = M_c / P,  n_phys = rho_phys / (mu_amu m_u),
//                          T = p_phys / (n_phys k_B) = mu_amu m_u p_phys / (k_B rho_phys).
// The weights nu_l are fixed by the composition model and are those of
// ThermochemistrySolver::particleDensity + totalElectronDensity:
//   * light species s (HI, HII, H-, H2, H2+, HeI, HeII, HeIII):
//       nu = (1 + charge_s) / A_s   (one particle plus its electron donation);
//   * gas-phase metal element lanes e >= 2 (C ... Fe): nu = 1 / A_e
//       (one particle per nucleus; H and He are carried by the species);
//   * detailed rows only (NL97 C/O): C+ donates one electron (nu = 1/A_C+),
//       CO merges one C and one O nucleus (nu = -1/A_CO), so carbon and oxygen
//       contribute n_C+ + n_CO + n_O,atomic particles, never a double count;
//   * detailed rows with metal-ion ladders: stage k of element e donates k
//       electrons per nucleus (nu = k / A_e); with a carbon ladder the C+
//       electron is owned by the ladder (the C+ species term is removed);
//   * dust lanes, H/He element lanes and the SGS energy lane: nu = 0.
// Hybrid-tagged rows of an adaptive (sparse detailed) layout use the light
// weights plus the electron of their stored C+ (all gas carbon for a row that
// was never detailed), exactly like the hybrid solver that owns them. They
// count no CO merger and no ladder electrons, and with a carbon ladder (where
// the kCII lane is all atomic carbon) no carbon electron.
//
// The ladder electron term is the linear form sum_k k M_k / A_e. The
// thermochemistry operator evaluates nuclei_e * sum_k k f_k with
// f_k = M_k / sum_k M_k and nuclei_e from the element lane (minus CO for C,
// O); both agree exactly whenever the ladder stage sum equals the gas-phase
// nuclei mass, the invariant every chemistry commit restores. mu is a derived
// cache (GasCompositionSidecar::mean_molecular_weight); this closure never
// reads it.
enum class CompositionParticleClosureKind : std::uint8_t {
  // Composition disabled: the runtime-wide Part-1 reference convention
  // (k_part1_reference_mean_molecular_weight, proton masses) applies.
  kReferenceNoComposition = 0,
  // analytic_reference thermochemistry: mu is the model constant
  // (0.59 amu, written by every commit); P = M_c / mu_amu.
  kAnalyticConstant = 1,
  // fixed_hybrid / fixed_detailed (dense or adaptive sparse, with or without
  // ladders and dust): P from the stored species/element/ion lanes.
  kStoredSpecies = 2,
  // equilibrium_primordial: species are equilibrium functions of T and are
  // not stored, so mu(T) has no lane closure (refused for T-dependent use).
  kUnsupported = 3,
};

// Pass 20A (R20-03): why a row has no particle closure (kNone = valid). A row
// with a defect is NEVER given a default mu: temperature-dependent
// coefficient consumers refuse it.
enum class CompositionParticleDefect : std::uint8_t {
  kNone = 0,
  kLayout,           // no stored closure, row/lane/delta shape or tag-lane mismatch
  kNonFiniteLane,    // a carried lane (stored + delta) is not finite
  kNegativeLane,     // negative beyond the transport clip band
  kInvalidTag,       // adaptive layout with a chemistry tag that is not 0/1
  kSpeciesCensus,    // H/He nuclei in species disagree with the element lanes
  kElectronCensus,   // net electron content negative beyond round-off
  kNoMass,           // M_c is not positive
  kNoParticles,      // P is not positive
};

// Relative (to M_c) agreement required between the H (He) nuclei carried by
// the species lanes and the H (He) element lane. The species masses are
// neutral-weight sums, so the two agree to the network's element residual by
// construction (baryon_composition.cpp). This is a coarse census that refuses
// never-initialized or foreign species lanes, whose particle count would be
// meaningless; it is not a conservation check.
inline constexpr double k_composition_species_census_tolerance = 1.0e-2;

struct CompositionParticleSample {
  double composition_mass_code = 0.0;
  double particle_content_code = 0.0;
  // Electron part of particle_content (diagnostic; must be >= 0).
  double electron_content_code = 0.0;
  bool valid = false;
  CompositionParticleDefect defect = CompositionParticleDefect::kLayout;
};

class CompositionParticleClosure final : public hydro::GasMeanMolecularWeightClosure {
 public:
  CompositionParticleClosure() = default;
  // Throws std::invalid_argument when the descriptor is not a known CHUI
  // layout or disagrees with the configured backend.
  [[nodiscard]] static CompositionParticleClosure make(
      const core::PhysicsConfig& physics, const core::GasCompositionLayoutDescriptor& descriptor);

  // Rank-invariant construction from the configuration alone (the layout
  // descriptor the configured backend builds): every rank of a run obtains
  // the same kind and weights, including ranks that hold no composition row.
  // Callers with a live sidecar additionally check matchesLayout().
  [[nodiscard]] static CompositionParticleClosure makeFromConfig(const core::PhysicsConfig& physics);
  [[nodiscard]] bool matchesLayout(const core::GasCompositionLayoutDescriptor& descriptor) const noexcept {
    return m_layout_signature == descriptor.layout_signature && m_lane_count == descriptor.lane_count;
  }
  [[nodiscard]] CompositionParticleClosureKind kind() const noexcept { return m_kind; }
  // Empty unless kind() == kUnsupported.
  [[nodiscard]] const std::string& refusal() const noexcept { return m_refusal; }
  // Model constant in amu (kAnalyticConstant only).
  [[nodiscard]] double constantMeanMolecularWeightAmu() const noexcept { return m_constant_mu_amu; }

  // Closure of row `row` with an optional private lanes x rows delta
  // (row-major by lane, `delta.size() == lanes * rows` or empty): every lane
  // value is sidecar.value(l, row) + delta[l * rows + row]. Never throws and
  // never allocates; `valid` is false, with the reason in `defect`, unless
  //  * every carried lane (all but the SGS energy lane, which carries no
  //    particles) is finite and non-negative. With a delta, negatives within
  //    the transport clip band (k_composition_clip_tolerance x cell mass) are
  //    evaluated as zero, exactly the value CompositionFluxAccumulator::commit
  //    publishes; stored negatives are refused;
  //  * an adaptive layout row carries the tag 0 (detailed) or 1 (hybrid);
  //  * the H/He nuclei of the species lanes agree with the element lanes to
  //    k_composition_species_census_tolerance (stored-species closures);
  //  * the electron content is finite and non-negative beyond round-off;
  //  * M_c > 0 and P > 0.
  // The commit's single per-row round-off normalization scales M_c and P
  // alike, so P / M_c (hence mu and T) is that of the accepted composition.
  [[nodiscard]] CompositionParticleSample sample(const core::GasCompositionSidecar& sidecar,
                                                 std::size_t row,
                                                 std::span<const double> delta = {}) const noexcept;

  // Lane weight nu_l for a row of the given chemistry tag (0 = detailed,
  // 1 = hybrid); exposed for the independent test oracle and the ledger.
  [[nodiscard]] double laneWeight(std::size_t lane, std::uint8_t chemistry_tag) const noexcept;
  [[nodiscard]] bool rowTagged() const noexcept { return m_row_tagged; }

  // Re-derive the DERIVED mean_molecular_weight cache (amu) of `rows` (all
  // rows when empty) from the committed lanes after a composition commit:
  // M_c / P for stored-species closures (NaN for a row whose closure is
  // invalid), the model constant for kAnalyticConstant. Returns false and
  // leaves the cache untouched for kinds without a lane closure
  // (equilibrium_primordial: the next chemistry commit re-derives it; no
  // composition) or when the sidecar layout does not match.
  // Pass 20A: implements the single thermodynamic refresh contract's mu
  // closure (hydro::GasThermodynamicRefreshPolicy::mean_molecular_weight).
  bool refreshMeanMolecularWeight(core::GasCompositionSidecar& sidecar,
                                  std::span<const std::uint32_t> rows = {}) const noexcept override;

  // Capacity retained by the weight vectors (MemoryGovernor admission).
  [[nodiscard]] std::uint64_t ownedCapacityBytes() const noexcept {
    return (m_weight_detailed.capacity() + m_electron_detailed.capacity() + m_weight_hybrid.capacity() +
            m_electron_hybrid.capacity()) * sizeof(double);
  }

 private:
  CompositionParticleClosureKind m_kind = CompositionParticleClosureKind::kReferenceNoComposition;
  std::string m_refusal;
  double m_constant_mu_amu = 0.0;
  bool m_row_tagged = false;     // adaptive: per-row detailed/hybrid weights
  bool m_detailed_default = false;
  std::uint32_t m_lane_count = 0U;
  std::uint64_t m_layout_signature = 0U;
  std::uint32_t m_element_begin = 0U;
  std::uint32_t m_element_count = 0U;
  std::uint32_t m_dust_begin = 0U;
  std::uint32_t m_dust_count = 0U;
  std::uint32_t m_sgs_lane = core::GasCompositionLayoutDescriptor::k_no_lane;
  std::uint32_t m_species_begin = 0U;
  std::uint32_t m_species_count = 0U;
  // H and He nuclei mass per unit species mass (census only).
  std::array<double, k_chemical_species_count> m_hydrogen_per_species{};
  std::array<double, k_chemical_species_count> m_helium_per_species{};
  // Weights for detailed rows and for hybrid rows (lanes; electron part kept
  // separately for the non-negativity check).
  std::vector<double> m_weight_detailed;
  std::vector<double> m_electron_detailed;
  std::vector<double> m_weight_hybrid;
  std::vector<double> m_electron_hybrid;
};

}  // namespace cosmosim::physics

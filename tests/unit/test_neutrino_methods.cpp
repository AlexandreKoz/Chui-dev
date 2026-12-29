// CHUI-EXT-PHYS-REF-v1 gate VN (N03-N06): free-streaming kernel, superconformal
// time, transfer-ratio multiplier, linear-response cold-limit against an
// independent RK4 integration of the joint growth ODE, persistence/replay/
// capacity refusal, delta-f weights and signed-mass refusal, nonrelativistic
// drift, FD sampling moments, species spectra normalization and noise.
// NOT RUN in pass 01 (source-only campaign).
#include "../support/test_require.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/core/internal/sha256.hpp"
#include "cosmosim/core/build_config.hpp"
#include "cosmosim/core/constants.hpp"
#include "cosmosim/gravity/pm_solver.hpp"
#include "cosmosim/gravity/tree_pm_coupling.hpp"
#include "cosmosim/io/restart_checkpoint.hpp"
#include "cosmosim/workflows/reference_workflow.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/neutrinos/neutrino_linear_response.hpp"
#include "cosmosim/neutrinos/neutrino_particles.hpp"
#include "cosmosim/neutrinos/species_power_spectrum.hpp"
#include "cosmosim/spectral/boltzmann_tables.hpp"
#if COSMOSIM_ENABLE_MPI
#include <mpi.h>
#endif

namespace c = cosmosim::core;
namespace k = cosmosim::core::constants;
namespace nu = cosmosim::neutrinos;
namespace s = cosmosim::spectral;

namespace {

bool closeRel(double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

std::string num(double v) {
  std::ostringstream text;
  text.precision(17);
  text << v;
  return text.str();
}

c::CosmologyBackgroundConfig neutrinoBackground(double mass_ev) {
  c::CosmologyBackgroundConfig cfg;
  cfg.hubble_param = 0.674;
  cfg.omega_matter = 0.3;
  cfg.radiation_species.enabled = true;
  cfg.radiation_species.t_cmb0_k = 2.7255;
  cfg.radiation_species.n_ur = 0.0;
  cfg.radiation_species.ncdm_masses_ev = {mass_ev};
  cfg.radiation_species.ncdm_temperature_ratio = c::instantaneousDecouplingNeutrinoTemperatureRatio();
  const double h0 = cfg.hubble_param * k::k_hubble_100_km_s_mpc_si;
  const double rho_crit0 = 3.0 * h0 * h0 / (8.0 * k::k_pi * k::k_newton_g_si);
  const double omega_gamma = k::k_radiation_constant_si * std::pow(2.7255, 4) /
                             (k::k_speed_of_light_si * k::k_speed_of_light_si * rho_crit0);
  cfg.omega_lambda = 1.0 - cfg.omega_matter - omega_gamma;
  return cfg;
}

std::string epochText(double z, double delta_ratio, double theta_ratio_class) {
  std::string text =
      "# schema: chui_boltzmann_transfer_v1\n# source_code: synthetic_test\n# source_version: 0\n# gauge: newtonian\n"
      "# redshift: " + num(z) + "\n# k_unit: h/Mpc\n# ncdm_masses_ev: " + num(1.0) +
      "\n# columns: k delta_cb delta_ncdm theta_cb theta_ncdm\n";
  for (double kk : {1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0}) {
    text += num(kk) + " 1 " + num(delta_ratio) + " " + num(theta_ratio_class) + " " + num(theta_ratio_class) + "\n";
  }
  return text;
}

s::BoltzmannTransferSet syntheticSet(const c::LambdaCdmBackground& bg, double z_early, double z_late,
                                     double delta_ratio, double theta_ratio_class) {
  s::BoltzmannLoadRequest req;
  req.format = c::BoltzmannTableFormatConfig::kChuiV1;
  req.declared_gauge = c::BoltzmannGaugeConfig::kNewtonian;
  req.omega_baryon = 0.05;
  req.path = "early";
  req.declared_redshift = z_early;
  auto e0 = s::parseBoltzmannTransferEpoch(epochText(z_early, delta_ratio, theta_ratio_class), req, bg);
  req.path = "late";
  req.declared_redshift = z_late;
  auto e1 = s::parseBoltzmannTransferEpoch(epochText(z_late, delta_ratio, theta_ratio_class), req, bg);
  return s::BoltzmannTransferSet({e0, e1});
}

// Synthetic CLASS-format Newtonian transfer file with one column pair per
// eigenstate. The numbers only exercise the code; they are not physics.
std::string classText(double z, const std::vector<double>& delta_ratio, double theta = 0.0) {
  std::ostringstream text;
  text.precision(17);
  text << "# z=" << z << "\n# 1:k (h/Mpc)  2:d_cdm  3:d_b";
  std::size_t column = 4;
  for (std::size_t i = 0; i < delta_ratio.size(); ++i) text << "  " << column++ << ":d_ncdm[" << i << "]";
  text << "  " << column++ << ":t_cdm  " << column++ << ":t_b";
  for (std::size_t i = 0; i < delta_ratio.size(); ++i) text << "  " << column++ << ":t_ncdm[" << i << "]";
  text << "\n";
  for (const double kk : {1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0}) {
    text << kk << " 1 1";
    for (const double r : delta_ratio) text << ' ' << r;
    text << ' ' << theta << ' ' << theta;
    for (std::size_t i = 0; i < delta_ratio.size(); ++i) text << ' ' << theta;
    text << "\n";
  }
  return text.str();
}

s::BoltzmannTransferSet classSet(const c::LambdaCdmBackground& bg, double z_early, double z_late,
                                  const std::vector<double>& delta_ratio, double theta) {
  s::BoltzmannLoadRequest req;
  req.format = c::BoltzmannTableFormatConfig::kClassTk;
  req.declared_gauge = c::BoltzmannGaugeConfig::kNewtonian;
  req.omega_baryon = 0.05;
  req.path = "early";
  req.declared_redshift = z_early;
  auto e0 = s::parseBoltzmannTransferEpoch(classText(z_early, delta_ratio, theta), req, bg);
  req.path = "late";
  req.declared_redshift = z_late;
  auto e1 = s::parseBoltzmannTransferEpoch(classText(z_late, delta_ratio, theta), req, bg);
  return s::BoltzmannTransferSet({e0, e1});
}

// EXT-N03-T01: FD characteristic function.
void testCharacteristicFunction() {
  CHUI_REQUIRE(closeRel(nu::fermiDiracCharacteristicFunction(0.0), 1.0, 1.0e-12));
  const double x2_mean = 22.5 * k::k_zeta_5 / (1.5 * k::k_zeta_3);
  // <x^4> = Gamma(7) eta(7) / (Gamma(3) eta(3)), eta(7) = (63/64) zeta(7).
  // The quartic term is 3.3e-8 at y = 0.01.
  constexpr double k_zeta_7 = 1.0083492773819228;
  const double x4_mean = 720.0 * (63.0 / 64.0) * k_zeta_7 / (1.5 * k::k_zeta_3);
  const double y = 0.01;
  CHUI_REQUIRE(std::abs(nu::fermiDiracCharacteristicFunction(y) -
                        (1.0 - y * y * x2_mean / 6.0 + y * y * y * y * x4_mean / 120.0)) < 1.0e-10);
  for (double yy = 0.05; yy < 50.0; yy *= 1.21) {
    CHUI_REQUIRE(std::abs(nu::fermiDiracCharacteristicFunction(yy) - nu::fermiDiracCharacteristicFunctionQuadrature(yy)) <
                 2.0e-7);
  }
  // Asymptotic branch matches quadrature beyond the table.
  CHUI_REQUIRE(closeRel(nu::fermiDiracCharacteristicFunction(60.0), nu::fermiDiracCharacteristicFunctionQuadrature(60.0),
                        1.0e-5));
}

// EXT-N03-T02: superconformal time in Einstein-de Sitter, s = -2 a^-1/2 / H0.
void testSuperconformalTime() {
  c::CosmologyBackgroundConfig eds;
  eds.hubble_param = 0.7;
  eds.omega_matter = 1.0;
  eds.omega_lambda = 0.0;
  const c::LambdaCdmBackground bg(eds);
  const double expected = 2.0 * (1.0 / std::sqrt(0.02) - 1.0 / std::sqrt(0.5)) / bg.hubble0Si();
  CHUI_REQUIRE(closeRel(nu::superconformalTimeIntervalSi(bg, 0.02, 0.5), expected, 1.0e-12));
}

// EXT-N03-T03: transfer ratio multiplier M = 1 + (rho_nu/rho_cb) R.
void testTransferRatio() {
  const c::LambdaCdmBackground bg(neutrinoBackground(1.0));
  nu::NeutrinoSourceSettings settings;
  settings.method = c::NeutrinoMethodConfig::kTransferRatio;
  settings.k_bins = 16;
  settings.k_min_h_mpc = 1.0e-3;
  settings.k_max_h_mpc = 1.0;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  nu::NeutrinoSpectralSource source(bg, syntheticSet(bg, 49.0, 0.0, 0.25, 0.0), settings, nullptr, nullptr);
  source.beginSolve(0.5);
  CHUI_REQUIRE(!source.needsObservation());
  source.finalizeObservation({}, {});
  const double f = source.densityFraction(0.5);
  CHUI_REQUIRE(closeRel(source.multiplier(0.674 * 0.1), 1.0 + f * 0.25, 1.0e-12));
  // The PM wavenumber is comoving 1/code length: k[h/Mpc] = k_code / (h * L_code[Mpc]).
  // The same physical mode expressed in 1/kpc must stay inside the same domain.
  nu::NeutrinoSourceSettings kpc_settings = settings;
  kpc_settings.code_length_mpc = 1.0e-3;
  nu::NeutrinoSpectralSource kpc_source(bg, syntheticSet(bg, 49.0, 0.0, 0.25, 0.0), kpc_settings, nullptr, nullptr);
  kpc_source.beginSolve(0.5);
  kpc_source.finalizeObservation({}, {});
  CHUI_REQUIRE(closeRel(kpc_source.multiplier(0.674 * 0.1 * 1.0e-3), 1.0 + f * 0.25, 1.0e-12));
  kpc_source.requireWavenumberDomain(0.674 * 0.01 * 1.0e-3, 0.674 * 0.5 * 1.0e-3);
  bool kpc_threw = false;
  try {
    kpc_source.requireWavenumberDomain(0.674 * 0.01, 0.674 * 0.5);  // 1/Mpc values are 1000x too large here
  } catch (const std::runtime_error&) {
    kpc_threw = true;
  }
  CHUI_REQUIRE(kpc_threw);
  bool threw = false;
  try {
    source.requireWavenumberDomain(0.674 * 1.0e-4, 0.674 * 0.5);  // below k_min
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
}

// EXT-N03-T04: cold limit. Neutrinos and cold matter with identical initial
// density and velocity obey the same ODE d^2 delta/ds^2 = 4 pi G a^4 rho_m delta
// when free streaming is negligible (k u0 tau << 1, heavy 1 eV eigenstate,
// k <= 1e-3 h/Mpc), so R must stay 1. The cold history comes from an
// independent RK4 integration in s of (a, delta, delta').
void testLinearResponseColdLimit(const std::vector<double>& masses = {1.0}) {
  auto config = neutrinoBackground(1.0);
  config.radiation_species.ncdm_masses_ev = masses;
  const c::LambdaCdmBackground bg(config);
  const auto make_set = [&](double theta) {
    return masses.size() == 1U ? syntheticSet(bg, 49.0, 9.0, 1.0, theta)
                               : classSet(bg, 49.0, 9.0, std::vector<double>(masses.size(), 1.0), theta);
  };
  const double rho_crit0 = bg.criticalDensity0Si();
  const auto rho_m = [&](double a) {
    return (bg.coldMatterDensityParameter0() / (a * a * a) + bg.totalMassiveNeutrinoDensityParameter(a)) * rho_crit0;
  };
  const double a_i = 1.0 / 50.0;
  // Initial data: delta = 1, d delta/ds = a^2 H delta (any data works: both species share it).
  double a = a_i;
  double delta = 1.0;
  double ddelta = a * a * bg.hubbleSi(a);
  const double theta_s_over_delta = -ddelta;                      // continuity: d delta/ds = -theta_s
  const double theta_class = theta_s_over_delta / (a_i * k::k_speed_of_light_si / k::k_megaparsec_si);
  nu::NeutrinoSourceSettings settings;
  settings.method = c::NeutrinoMethodConfig::kLinearResponse;
  settings.k_bins = 8;
  settings.history_capacity = 2048;
  settings.k_min_h_mpc = 1.0e-4;
  settings.k_max_h_mpc = 1.0e-3;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  nu::NeutrinoSpectralSource source(bg, make_set(theta_class), settings, nullptr, nullptr);
  const double total_s = nu::superconformalTimeIntervalSi(bg, a_i, 0.1);
  constexpr int steps = 800;
  const double ds = total_s / steps;
  const auto rhs = [&](double aa, double dd, double dp, double out[3]) {
    out[0] = aa * aa * aa * bg.hubbleSi(aa);                         // da/ds
    out[1] = dp;                                                     // d delta/ds
    out[2] = 4.0 * k::k_pi * k::k_newton_g_si * std::pow(aa, 4) * rho_m(aa) * dd;
  };
  const std::vector<double> modes(8, 1.0);
  for (int step = 0; step <= steps; ++step) {
    if (step % 4 == 0) {  // every 4th RK4 step is a "PM solve"
      source.beginSolve(a);
      const std::vector<double> power(8, delta * delta);
      source.finalizeObservation(power, modes);
    }
    double k1[3], k2[3], k3[3], k4[3];
    rhs(a, delta, ddelta, k1);
    rhs(a + 0.5 * ds * k1[0], delta + 0.5 * ds * k1[1], ddelta + 0.5 * ds * k1[2], k2);
    rhs(a + 0.5 * ds * k2[0], delta + 0.5 * ds * k2[1], ddelta + 0.5 * ds * k2[2], k3);
    rhs(a + ds * k3[0], delta + ds * k3[1], ddelta + ds * k3[2], k4);
    a += ds / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
    delta += ds / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
    ddelta += ds / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]);
  }
  for (const double ratio : source.responseRatio()) CHUI_REQUIRE(std::abs(ratio - 1.0) < 2.0e-3);
  // EXT-N03-T05: persistence round trip and deterministic replay.
  const c::ModuleSidecarBlock block = source.serialize();
  nu::NeutrinoSpectralSource restored(bg, make_set(theta_class), settings, nullptr, nullptr);
  restored.restore(block);
  CHUI_REQUIRE(restored.historySize() == source.historySize());
  CHUI_REQUIRE(restored.fingerprint() == source.fingerprint());
  const std::size_t before = source.historySize();
  source.beginSolve(0.05);  // earlier epoch: later entries are discarded
  CHUI_REQUIRE(source.historySize() < before);
}

// Corrective pass 04 (A02-02): restore validates semantics and identity in
// the first (no-copy) pass; every refusal leaves the live state unchanged.
void testRestoreSemanticValidation() {
  const c::LambdaCdmBackground bg(neutrinoBackground(1.0));
  nu::NeutrinoSourceSettings settings;
  settings.method = c::NeutrinoMethodConfig::kLinearResponse;
  settings.k_bins = 8;
  settings.history_capacity = 64;
  settings.k_min_h_mpc = 1.0e-4;
  settings.k_max_h_mpc = 1.0e-3;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  const auto make = [&]() {
    return nu::NeutrinoSpectralSource(bg, syntheticSet(bg, 49.0, 9.0, 1.0, 0.0), settings, nullptr, nullptr);
  };
  nu::NeutrinoSpectralSource source = make();
  const std::vector<double> modes(8, 1.0);
  for (const double a : {0.03, 0.04, 0.05}) {
    source.beginSolve(a);
    source.finalizeObservation(std::vector<double>(8, a * a), modes);
  }
  const c::ModuleSidecarBlock good = source.serialize();
  CHUI_REQUIRE(good.schema_version == 3U);
  CHUI_REQUIRE(good.payload.size() == source.serializedBytes());  // A04-10 exact single allocation
  // Payload layout: u64 method, u64 bins, u64 identity, f64 kmin, f64 kmax,
  // f64 a_initial, then length-prefixed arrays delta, theta, s, a, amplitude,
  // ratio, current ratio, current multiplier.
  const auto array_offset = [&](const c::ModuleSidecarBlock& block, std::size_t which) {
    std::size_t offset = 6U * 8U;
    for (std::size_t i = 0; i < which; ++i) {
      std::uint64_t n = 0;
      std::memcpy(&n, block.payload.data() + offset, 8U);
      offset += 8U + static_cast<std::size_t>(n) * 8U;
    }
    return offset;  // points at the length prefix of array `which`
  };
  const auto with_value = [&](std::size_t which, std::size_t index, double value) {
    c::ModuleSidecarBlock block = good;
    const std::size_t at = array_offset(block, which) + 8U + index * 8U;
    std::memcpy(block.payload.data() + at, &value, 8U);
    return block;
  };
  const auto refused = [&](const c::ModuleSidecarBlock& block) {
    nu::NeutrinoSpectralSource target = make();
    const c::ModuleSidecarBlock before = target.serialize();
    try {
      target.restore(block);
    } catch (const std::runtime_error&) {
      return target.serialize().payload == before.payload;  // unchanged live state
    }
    return false;
  };
  CHUI_REQUIRE(refused(with_value(4, 0, 0.0)));                                     // zero amplitude
  CHUI_REQUIRE(refused(with_value(5, 1, std::numeric_limits<double>::quiet_NaN())));  // NaN ratio
  CHUI_REQUIRE(refused(with_value(3, 2, 0.035)));                                   // decreasing a
  CHUI_REQUIRE(refused(with_value(2, 1, -1.0)));                                    // decreasing s
  CHUI_REQUIRE(refused(with_value(7, 0, -2.0)));                                    // negative multiplier
  {
    // Identity mismatch: same layout, different background/table identity.
    c::ModuleSidecarBlock block = good;
    std::uint64_t wrong = source.identityHash() ^ 0x1ULL;
    std::memcpy(block.payload.data() + 16U, &wrong, 8U);
    CHUI_REQUIRE(refused(block));
  }
  {
    // Non-empty history with an empty initial delta row.
    c::ModuleSidecarBlock block = good;
    const std::size_t at = array_offset(block, 0);
    std::uint64_t n = 0;
    std::memcpy(&n, block.payload.data() + at, 8U);
    block.payload.erase(block.payload.begin() + static_cast<std::ptrdiff_t>(at + 8U),
                        block.payload.begin() + static_cast<std::ptrdiff_t>(at + 8U + n * 8U));
    const std::uint64_t zero = 0;
    std::memcpy(block.payload.data() + at, &zero, 8U);
    CHUI_REQUIRE(refused(block));
  }
  nu::NeutrinoSpectralSource restored = make();
  restored.restore(good);
  CHUI_REQUIRE(restored.serialize().payload == good.payload);
  // A04-10: a legacy schema-2 block is refused by a plain restore and
  // accepted only through the config-hash-verified migration path.
  {
    c::ModuleSidecarBlock legacy = good;
    legacy.schema_version = 2U;
    CHUI_REQUIRE(refused(legacy));
    c::ModuleSidecarRegistry registry;
    registry.upsert(legacy);
    nu::NeutrinoSpectralSource migrated = make();
    CHUI_REQUIRE(migrated.restoreFrom(registry, true));
    CHUI_REQUIRE(migrated.lastHistoryScaleFactor() == 0.05);
  }
  // A04-10: a different curvature/Lambda split changes the identity.
  {
    auto cfg = neutrinoBackground(1.0);
    cfg.omega_curvature = 1.0e-3;
    cfg.omega_lambda -= 1.0e-3;
    const c::LambdaCdmBackground curved(cfg);
    nu::NeutrinoSpectralSource other(curved, syntheticSet(curved, 49.0, 9.0, 1.0, 0.0), settings, nullptr, nullptr);
    CHUI_REQUIRE(other.identityHash() != source.identityHash());
  }
}

// EXT-N03-T06: bounded history refuses instead of dropping entries.
void testHistoryCapacity() {
  const c::LambdaCdmBackground bg(neutrinoBackground(1.0));
  nu::NeutrinoSourceSettings settings;
  settings.method = c::NeutrinoMethodConfig::kLinearResponse;
  settings.k_bins = 8;
  settings.history_capacity = 16;
  settings.k_min_h_mpc = 1.0e-4;
  settings.k_max_h_mpc = 1.0e-3;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  nu::NeutrinoSpectralSource source(bg, syntheticSet(bg, 49.0, 9.0, 1.0, 0.0), settings, nullptr, nullptr);
  const std::vector<double> ones(8, 1.0);
  bool threw = false;
  try {
    for (int i = 0; i < 17; ++i) {
      source.beginSolve(0.02 + 0.001 * i);
      source.finalizeObservation(ones, ones);
    }
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHUI_REQUIRE(threw && source.historySize() == 16U);
}

// Pass 04 (M04-01): transactional rollback of the live linear-response
// history. A rejected interval containing PM refreshes must leave the live
// history, current ratio/multiplier and fingerprint exactly equal to the
// opening accepted state; the retried (shortened) trajectory must equal a
// fresh direct run with the same accepted refresh epochs. Covers first use
// (empty history), repeated retries, and the replay truncation of an accepted
// node at the opening scale factor. NOT_RUN (source-only pass 04).
void testLinearResponseTransactionRollback() {
  const c::LambdaCdmBackground bg(neutrinoBackground(1.0));
  nu::NeutrinoSourceSettings settings;
  settings.method = c::NeutrinoMethodConfig::kLinearResponse;
  settings.k_bins = 8;
  settings.history_capacity = 64;
  settings.k_min_h_mpc = 1.0e-4;
  settings.k_max_h_mpc = 1.0e-3;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  const auto make = [&]() {
    return nu::NeutrinoSpectralSource(bg, syntheticSet(bg, 49.0, 9.0, 1.0, 0.0), settings, nullptr, nullptr);
  };
  const std::vector<double> modes(8, 1.0);
  const auto refresh = [&](nu::NeutrinoSpectralSource& source, double a, double amplitude) {
    source.beginSolve(a);
    const std::vector<double> power(8, amplitude * amplitude);
    source.finalizeObservation(power, modes);
  };
  const auto same_state = [](const nu::NeutrinoSpectralSource& lhs, const nu::NeutrinoSpectralSource& rhs) {
    CHUI_REQUIRE(lhs.historySize() == rhs.historySize());
    CHUI_REQUIRE(lhs.fingerprint() == rhs.fingerprint());
    const c::ModuleSidecarBlock left = lhs.serialize();
    const c::ModuleSidecarBlock right = rhs.serialize();
    CHUI_REQUIRE(left.payload == right.payload);  // bitwise: history, ratios, initial rows
  };

  // (1) First use inside a rejected attempt: rollback restores the empty
  //     history (including the initial-epoch status).
  {
    nu::NeutrinoSpectralSource source = make();
    const nu::NeutrinoSpectralSource pristine = make();
    source.beginTransaction();
    refresh(source, 0.020, 1.0);
    refresh(source, 0.021, 1.05);
    CHUI_REQUIRE(source.historySize() == 2U);
    source.rollbackTransaction();
    CHUI_REQUIRE(!source.transactionOpen());
    same_state(source, pristine);
  }
  // (2) Rejected attempt with refreshes AFTER accepted history, retried twice
  //     with shorter intervals; compare with a direct run of the accepted
  //     epochs only.
  {
    nu::NeutrinoSpectralSource source = make();
    nu::NeutrinoSpectralSource direct = make();
    refresh(source, 0.020, 1.0);
    refresh(direct, 0.020, 1.0);
    for (int retry = 0; retry < 2; ++retry) {
      source.beginTransaction();
      refresh(source, 0.026 - 0.002 * retry, 1.3);  // rejected epochs beyond the retry
      source.rollbackTransaction();
    }
    source.beginTransaction();
    refresh(source, 0.022, 1.1);
    source.commitTransaction();
    refresh(direct, 0.022, 1.1);
    same_state(source, direct);
    // Subsequent accepted solves stay identical (no rejected node survived).
    refresh(source, 0.025, 1.2);
    refresh(direct, 0.025, 1.2);
    same_state(source, direct);
  }
  // (3) A replay at the opening scale factor pops an ACCEPTED node; a rollback
  //     must restore it exactly.
  {
    nu::NeutrinoSpectralSource source = make();
    refresh(source, 0.020, 1.0);
    refresh(source, 0.022, 1.1);
    const c::ModuleSidecarBlock opening = source.serialize();
    nu::NeutrinoSpectralSource reference = make();
    reference.restore(opening);
    source.beginTransaction();
    refresh(source, 0.022, 1.4);  // truncates the accepted node at a = 0.022
    refresh(source, 0.023, 1.5);
    source.rollbackTransaction();
    same_state(source, reference);
  }
  // (4) Commit keeps the attempt; a later rollback of a NEW transaction does
  //     not touch committed nodes.
  {
    nu::NeutrinoSpectralSource source = make();
    source.beginTransaction();
    refresh(source, 0.020, 1.0);
    source.commitTransaction();
    const c::ModuleSidecarBlock committed = source.serialize();
    source.beginTransaction();
    refresh(source, 0.030, 2.0);
    source.rollbackTransaction();
    CHUI_REQUIRE(source.serialize().payload == committed.payload);
  }
}

// EXT-N04-T01: delta-f weights, signed-mass refusal, NR drift, sampling moments.
void testParticleKernels() {
  const nu::NeutrinoSpeciesScales scales{1.0, c::instantaneousDecouplingNeutrinoTemperatureRatio() * 2.7255};
  nu::NeutrinoMarker marker = nu::sampleThermalMarker(scales, 1234U, 7U, {0.0, 0.0, 0.0}, 1.0);
  CHUI_REQUIRE(std::abs(nu::deltaFWeight(marker, scales)) < 1.0e-12);  // sampled from f_ref
  // A kick that lowers |q| raises f_ref(q) above f_i: weight becomes negative (not clipped).
  const double q = std::hypot(marker.momentum_si[0], marker.momentum_si[1], marker.momentum_si[2]);
  for (std::size_t i = 0; i < 3U; ++i) marker.momentum_si[i] *= 0.5;
  CHUI_REQUIRE(nu::deltaFWeight(marker, scales) < 0.0);
  const double signed_mass = nu::deltaFGravitationalMass(marker, scales, 0.5);
  bool threw = false;
  try {
    const std::array<double, 2> masses{1.0, signed_mass};
    nu::requireNonNegativeTreeMasses(masses);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHUI_REQUIRE(threw);
  // Nonrelativistic drift: dx = (q/m) int dt/a^2 = (q/m) Delta s for a heavy marker at late times.
  c::CosmologyBackgroundConfig eds;
  eds.hubble_param = 0.7;
  eds.omega_matter = 1.0;
  eds.omega_lambda = 0.0;
  const c::LambdaCdmBackground bg(eds);
  const nu::NeutrinoSpeciesScales heavy{1.0e3, 1.0};
  nu::NeutrinoMarker slow;
  slow.momentum_si = {1.0e-3 * heavy.momentumScaleSi(), 0.0, 0.0};
  nu::driftMarker(slow, heavy, bg, 0.5, 1.0);
  const double expected = slow.momentum_si[0] / heavy.massKg() * nu::superconformalTimeIntervalSi(bg, 0.5, 1.0);
  CHUI_REQUIRE(closeRel(slow.position_m[0], expected, 1.0e-9));
  static_cast<void>(q);
  // Sample mean of x = |q| c / (k T) -> 7 pi^4 / 120 / (1.5 zeta 3) = 3.1514 (6 sigma tolerance).
  double sum = 0.0;
  constexpr int n = 100000;
  for (int i = 0; i < n; ++i) sum += nu::sampleFermiDiracMomentumMagnitude(nu::neutrinoCounterUniform(99U, i, 0U));
  CHUI_REQUIRE(std::abs(sum / n - c::fermiDiracMeanMomentumOverTemperature()) < 0.035);
}

// EXT-N05-T01: a single cosine mode on the mesh and noise normalizations.
// A constant multiplier with the spectrum capture switched on, binned exactly
// like neutrinos::crossPowerSpectrum so the two can be compared bin by bin.
class CapturingHook final : public cosmosim::gravity::PmSpectralSourceHook {
 public:
  CapturingHook(double multiplier, std::size_t bins, double k_fundamental, double k_nyquist)
      : power(bins, 0.0), modes(bins, 0.0), m_multiplier(multiplier), m_kf(k_fundamental), m_kn(k_nyquist) {}
  void beginSolve(double) override {}
  bool needsObservation() const noexcept override { return false; }
  std::size_t binCount() const noexcept override { return power.size(); }
  std::size_t binIndex(double k) const noexcept override {
    if (k > m_kn) return k_no_bin;
    const auto bin = static_cast<std::size_t>((k - 0.5 * m_kf) / (m_kn - 0.5 * m_kf) * static_cast<double>(power.size()));
    return std::min(bin, power.size() - 1U);
  }
  void finalizeObservation(std::span<const double>, std::span<const double>) override {}
  bool needsSpectrum() const noexcept override { return true; }
  void recordSpectrum(std::span<const double> p, std::span<const double> m) override {
    power.assign(p.begin(), p.end());
    modes.assign(m.begin(), m.end());
  }
  void requireWavenumberDomain(double, double) const override {}
  double multiplier(double) const noexcept override { return m_multiplier; }
  std::uint64_t fingerprint() const noexcept override { return 1U; }

  std::vector<double> power;
  std::vector<double> modes;

 private:
  double m_multiplier;
  double m_kf;
  double m_kn;
};

// The captured deposited-density spectrum against the independent mesh estimator.
void testCapturedSpectrumMatchesMeshEstimator() {
  constexpr std::size_t n = 16U;
  constexpr std::size_t bins = 6U;
  constexpr double box = 100.0;
  constexpr double two_pi = 6.283185307179586476925286766559;
  std::vector<double> x, y, z, mass;
  std::vector<std::array<double, 3>> positions;
  std::uint64_t seed = 12345U;
  const auto uniform = [&seed]() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(seed >> 11U) / 9007199254740992.0;
  };
  double total_mass = 0.0;
  for (std::size_t i = 0; i < 500U; ++i) {
    positions.push_back({box * uniform(), box * uniform(), box * uniform()});
    x.push_back(positions.back()[0]);
    y.push_back(positions.back()[1]);
    z.push_back(positions.back()[2]);
    mass.push_back(1.0 + uniform());
    total_mass += mass.back();
  }
  const cosmosim::gravity::PmGridShape shape{n, n, n};
  cosmosim::gravity::PmGridStorage grid(shape);
  cosmosim::gravity::PmSolver solver(shape);
  CapturingHook hook(1.0, bins, two_pi / box, two_pi / box * static_cast<double>(n / 2U));
  cosmosim::gravity::PmSolveOptions options;
  options.box_size_mpc_comoving = box;
  options.spectral_source_hook = &hook;
  solver.assignDensity(grid, x, y, z, mass, options, nullptr);
  solver.solvePoissonPeriodic(grid, options, nullptr);
  // The estimator's mesh is cell centred and the PM mesh is node centred.
  for (auto& position : positions) {
    for (double& component : position) component += 0.5 * box / static_cast<double>(n);
  }
  const nu::SpeciesMesh mesh =
      nu::depositCloudInCell(positions, mass, n, box, total_mass / (box * box * box));
  const auto expected = nu::crossPowerSpectrum(mesh, mesh, bins, true);
  for (std::size_t i = 0; i < bins; ++i) {
    CHUI_REQUIRE(hook.modes[i] == static_cast<double>(expected[i].modes));
    const double got = hook.power[i] / hook.modes[i];
    CHUI_REQUIRE(std::abs(got - expected[i].power) <= 1.0e-10 * std::abs(expected[i].power));
  }
}

// One Fourier mode through the TreePM long-range operator. The Gaussian split
// filters the cold source only, because the tree has no neutrino counterpart, so
// the mesh force is [exp(-k^2 r_s^2) + M - 1] F_Newton, not M exp(-k^2 r_s^2).
void testLongRangeForceSplitWithMultiplier() {
  constexpr double two_pi = 6.283185307179586476925286766559;
  constexpr double multiplier = 1.07;
  const cosmosim::gravity::PmGridShape shape{16, 8, 8};
  cosmosim::gravity::PmGridStorage plain(shape), split(shape);
  cosmosim::gravity::PmSolver solver(shape);
  cosmosim::gravity::PmSolveOptions options;
  options.box_size_mpc_comoving = 1.0;
  options.scale_factor = 0.5;
  const double k = 2.0 * two_pi;
  for (std::size_t ix = 0; ix < shape.nx; ++ix) {
    const double x = (static_cast<double>(ix) + 0.5) / static_cast<double>(shape.nx);
    for (std::size_t iy = 0; iy < shape.ny; ++iy) {
      for (std::size_t iz = 0; iz < shape.nz; ++iz) {
        plain.density()[plain.linearIndex(ix, iy, iz)] = std::sin(k * x);
        split.density()[split.linearIndex(ix, iy, iz)] = std::sin(k * x);
      }
    }
  }
  solver.solvePoissonPeriodic(plain, options, nullptr);
  CapturingHook hook(multiplier, 4U, two_pi, two_pi * 4.0);
  options.spectral_source_hook = &hook;
  options.tree_pm_split_scale_comoving = 0.08;
  solver.solvePoissonPeriodic(split, options, nullptr);
  const double expected = std::exp(-k * k * 0.08 * 0.08) + multiplier - 1.0;
  double largest = 0.0;
  for (const double f : plain.force_x()) largest = std::max(largest, std::abs(f));
  CHUI_REQUIRE(largest > 0.0);
  for (std::size_t i = 0; i < plain.force_x().size(); ++i) {
    CHUI_REQUIRE(std::abs(split.force_x()[i] - expected * plain.force_x()[i]) <= 1.0e-12 * largest);
  }
}

// A17: zoom runs take the neutrino term from the global mesh only. The term the
// hook adds must be the same with and without the focused zoom correction, so
// nothing is counted twice, and the hook still sees all cold matter.
void testZoomKeepsNeutrinoTermGlobal() {
  namespace g = cosmosim::gravity;
  const std::vector<double> x{0.49, 0.52, 0.51, 0.20, 0.80}, y{0.50, 0.50, 0.53, 0.20, 0.80};
  const std::vector<double> z{0.50, 0.50, 0.47, 0.20, 0.80}, mass{1.0, 1.1, 0.9, 2.0, 2.5};
  const std::vector<std::uint8_t> high_res{1, 1, 1, 0, 0};
  const std::vector<std::uint32_t> active{0, 1, 2, 3, 4};
  const std::size_t n = x.size();

  g::TreePmOptions options;
  options.pm_options.box_size_mpc_comoving = 1.0;
  options.pm_options.gravitational_constant_code = 1.0;
  options.tree_options.gravitational_constant_code = 1.0;
  options.tree_options.softening.epsilon_comoving = 1.0e-3;
  options.split_policy = g::makeTreePmSplitPolicyFromMeshSpacing(1.25, 3.0, 1.0 / 16.0);
  options.zoom_focused_pm_shape = {16, 16, 16};
  options.source_is_high_res = high_res;
  options.active_is_high_res = high_res;
  options.zoom_region_center_x_comoving = 0.5;
  options.zoom_region_center_y_comoving = 0.5;
  options.zoom_region_center_z_comoving = 0.5;
  options.zoom_region_radius_comoving = 0.1;
  options.zoom_contamination_radius_comoving = 0.15;

  struct Result {
    std::vector<double> a, power;
  };
  const auto solve = [&](bool zoom, bool neutrinos) {
    constexpr double two_pi = 6.283185307179586476925286766559;
    CapturingHook hook(1.5, 4U, two_pi, two_pi * 8.0);
    g::TreePmOptions local = options;
    local.enable_zoom_long_range_correction = zoom;
    local.pm_options.spectral_source_hook = neutrinos ? &hook : nullptr;
    std::vector<double> ax(n, 0.0), ay(n, 0.0), az(n, 0.0);
    g::TreePmForceAccumulatorView accumulator{active, ax, ay, az, {}};
    g::TreePmCoordinator coordinator(g::PmGridShape{16, 16, 16});
    coordinator.solveActiveSet(x, y, z, mass, accumulator, local);
    Result result{ax, hook.power};
    result.a.insert(result.a.end(), ay.begin(), ay.end());
    result.a.insert(result.a.end(), az.begin(), az.end());
    return result;
  };

  const Result zoom_cold = solve(true, false);
  const Result zoom_nu = solve(true, true);
  const Result flat_cold = solve(false, false);
  const Result flat_nu = solve(false, true);
  double scale = 0.0, correction = 0.0, term = 0.0;
  for (std::size_t i = 0; i < 3U * n; ++i) {
    scale = std::max(scale, std::abs(flat_nu.a[i]));
    correction = std::max(correction, std::abs(zoom_cold.a[i] - flat_cold.a[i]));
    term = std::max(term, std::abs(flat_nu.a[i] - flat_cold.a[i]));
  }
  CHUI_REQUIRE(correction > 1.0e-5 * scale);  // the focused correction acts
  CHUI_REQUIRE(term > 1.0e-5 * scale);        // and so does the neutrino term
  for (std::size_t i = 0; i < 3U * n; ++i) {
    CHUI_REQUIRE(std::abs((zoom_nu.a[i] - zoom_cold.a[i]) - (flat_nu.a[i] - flat_cold.a[i])) <= 1.0e-12 * scale);
  }
  CHUI_REQUIRE(zoom_nu.power == flat_nu.power);
}

// A9 (EXP-N04): the stateless particle model, relativistic factors and step limit.
void testRunParticleModel() {
  nu::NeutrinoParticleModel model;
  model.masses_ev = {0.02, 0.1};
  model.temperature_k = 1.95;
  model.seed = 77U;
  model.velocity_si_per_code = 1.0e3;
  const double c_code = model.lightSpeedCode();
  CHUI_REQUIRE(model.eigenstate(4U) == 0U && model.eigenstate(5U) == 1U);
  const double a = 0.25;
  for (std::uint64_t id = 0; id < 8U; ++id) {
    const auto u = model.thermalVelocityCode(id, a);
    CHUI_REQUIRE(u == model.thermalVelocityCode(id, a));  // pure function of (seed, ID)
    const double u_sq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    // q = m a u recovers the sampled Fermi-Dirac momentum.
    CHUI_REQUIRE(std::abs(model.momentumX(id, u_sq, a) / model.thermalX(id) - 1.0) < 1.0e-12);
    CHUI_REQUIRE(std::abs(model.weight(id, u_sq, a, 0.0)) < 1.0e-12);
    // An initial overdensity gives a positive weight delta / (1 + delta) at unchanged momentum.
    CHUI_REQUIRE(std::abs(model.weight(id, u_sq, a, 0.25) - 0.2) < 1.0e-12);
    // Slowing down raises f_ref(q): signed, never clipped.
    CHUI_REQUIRE(model.weight(id, 0.25 * u_sq, a, 0.0) < 0.0);
  }
  // u = gamma v, so u / gamma < c for any u.
  const double u_sq = 9.0 * c_code * c_code;
  const double gamma = std::sqrt(10.0);
  CHUI_REQUIRE(std::abs(nu::relativisticDriftFactor(u_sq, c_code) - 1.0 / gamma) < 1.0e-15);
  CHUI_REQUIRE(std::abs(nu::relativisticKickFactor(u_sq, c_code) - (2.0 * gamma - 1.0 / gamma)) < 1.0e-14);
  CHUI_REQUIRE(nu::relativisticKickFactor(0.0, c_code) == 1.0);
  // Step limit: 0.5 cells of size 2 at a = 0.25 with coordinate rate |u/gamma| / a.
  CHUI_REQUIRE(nu::neutrinoDriftStepLimit(5.0, a, 2.0, 0.5) == 0.05);
  CHUI_REQUIRE(std::isinf(nu::neutrinoDriftStepLimit(0.0, a, 2.0, 0.5)));
}

// A9 (EXP-N05-b): periodic shell accumulation around halo centres.
void testHaloShells() {
  const std::vector<double> edges = nu::logarithmicShellEdges(1.0, 4.0, 2U);
  CHUI_REQUIRE(edges.size() == 3U);
  CHUI_REQUIRE(std::abs(edges[0] - 1.0) < 1.0e-14 && std::abs(edges[1] - 2.0) < 1.0e-14 &&
               std::abs(edges[2] - 4.0) < 1.0e-14);
  const std::vector<std::array<double, 3>> centres{{0.5, 5.0, 5.0}};
  // Distances 0.25, 1.0 (through the periodic face), 3.0 and 4.5 (outside).
  const std::vector<std::array<double, 3>> positions{{0.75, 5.0, 5.0}, {9.5, 5.0, 5.0}, {0.5, 8.0, 5.0},
                                                     {5.0, 5.0, 5.0}};
  const std::vector<double> masses{2.0, -3.0, 5.0, 7.0};
  std::vector<nu::NeutrinoShellSums> sums(edges.size());
  nu::accumulateHaloShells(centres, positions, masses, {10.0, 10.0, 10.0}, edges, sums);
  CHUI_REQUIRE(sums[0].count == 1.0 && sums[0].mass == 2.0);
  CHUI_REQUIRE(sums[1].count == 1.0 && sums[1].mass == -3.0 && sums[1].mass_sq == 9.0);
  CHUI_REQUIRE(sums[2].count == 1.0 && sums[2].mass == 5.0);
}

// A9 (EXP-N04): signed mesh-only masses act through the mesh without the
// Gaussian split and never through the tree. One Fourier mode on mesh nodes has
// the exact force a_x = -4 pi G (dm / dx^3) sin(k x) / k.
void testMeshOnlySignedForce() {
  namespace g = cosmosim::gravity;
  constexpr std::size_t n = 8U;
  const double dx = 1.0 / static_cast<double>(n);
  const double amplitude = 0.01;
  std::vector<double> x, y, z, tree_mass, signed_mass;
  std::vector<std::uint32_t> active;
  for (std::size_t ix = 0; ix < n; ++ix) {
    for (std::size_t iy = 0; iy < n; ++iy) {
      for (std::size_t iz = 0; iz < n; ++iz) {
        active.push_back(static_cast<std::uint32_t>(x.size()));
        x.push_back(dx * static_cast<double>(ix));
        y.push_back(dx * static_cast<double>(iy));
        z.push_back(dx * static_cast<double>(iz));
        tree_mass.push_back(0.0);  // a neutrino row is no tree source
        signed_mass.push_back(amplitude * std::cos(2.0 * k::k_pi * x.back()));
      }
    }
  }
  g::TreePmOptions options;
  options.pm_options.box_size_mpc_comoving = 1.0;
  options.pm_options.gravitational_constant_code = 1.0;
  options.tree_options.gravitational_constant_code = 1.0;
  options.tree_options.softening.epsilon_comoving = 0.01 * dx;
  options.split_policy = g::makeTreePmSplitPolicyFromMeshSpacing(1.25, 3.0, dx);

  for (const bool enabled : {false, true}) {
    options.mesh_only_sources = {.enabled = enabled, .pos_x_comoving = x, .pos_y_comoving = y,
                                 .pos_z_comoving = z, .mass_code = signed_mass};
    std::vector<double> ax(x.size(), 0.0), ay(x.size(), 0.0), az(x.size(), 0.0);
    g::TreePmForceAccumulatorView accumulator{active, ax, ay, az, {}};
    g::TreePmCoordinator coordinator(g::PmGridShape{n, n, n});
    coordinator.solveActiveSet(x, y, z, tree_mass, accumulator, options);
    const double wavenumber = 2.0 * k::k_pi;
    const double peak = 4.0 * k::k_pi * amplitude / (dx * dx * dx) / wavenumber;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double expected = enabled ? -peak * std::sin(wavenumber * x[i]) : 0.0;
      CHUI_REQUIRE(std::abs(ax[i] - expected) < 1.0e-10 * peak);
      CHUI_REQUIRE(std::abs(ay[i]) < 1.0e-10 * peak && std::abs(az[i]) < 1.0e-10 * peak);
    }
  }
}

void testSpeciesSpectra() {
  const std::size_t n = 16;
  nu::SpeciesMesh mesh;
  mesh.n = n;
  mesh.box_size = 100.0;
  mesh.delta.assign(n * n * n, 0.0);
  const double amplitude = 0.1;
  for (std::size_t ix = 0; ix < n; ++ix) {
    for (std::size_t iy = 0; iy < n; ++iy) {
      for (std::size_t iz = 0; iz < n; ++iz) {
        mesh.delta[(ix * n + iy) * n + iz] = amplitude * std::cos(2.0 * k::k_pi * static_cast<double>(ix) / n);
      }
    }
  }
  const auto bins = nu::crossPowerSpectrum(mesh, mesh, 12, false);
  // 12 bins of width 0.625 k_f: bin 0 holds only the 6 fundamental modes; two carry V A^2 / 4 each.
  const double volume = 1.0e6;
  CHUI_REQUIRE(bins[0].modes == 6U);
  CHUI_REQUIRE(closeRel(bins[0].power, 2.0 * volume * amplitude * amplitude / 4.0 / 6.0, 1.0e-12));
  const std::vector<double> equal(1000, 2.0);
  CHUI_REQUIRE(closeRel(nu::shotNoisePower(equal, volume), volume / 1000.0, 1.0e-14));
  const auto spectra = nu::crossSpectraFromRatio(bins, std::vector<double>(12, 0.5), 0.1);
  CHUI_REQUIRE(closeRel(spectra.total[0].power, (0.9 + 0.1 * 0.5) * (0.9 + 0.1 * 0.5) * bins[0].power, 1.0e-12));
}

}  // namespace


// Pass 05 (M05-06): transaction scope for EVERY method and a strongly safe,
// non-materializing restore. (a) transfer_ratio: begin/rollback after a solve
// restore the opening state bitwise (journal rows pre-reserved, no
// allocation in the noexcept rollback); (b) a corrupt sidecar (inconsistent
// history lengths, trailing bytes) is refused and leaves the live history
// bitwise unchanged; (c) restart authority (A02-01/A02-03): a restore inside
// an open transaction is refused without touching the state; history restored
// before the first attempt survives a rejected attempt bitwise.
void testTransactionScopeAllMethodsAndSafeRestore() {
  const c::LambdaCdmBackground bg(neutrinoBackground(1.0));
  nu::NeutrinoSourceSettings settings;
  settings.k_bins = 8;
  settings.history_capacity = 64;
  settings.k_min_h_mpc = 1.0e-4;
  settings.k_max_h_mpc = 1.0e-3;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  const std::vector<double> modes(8, 1.0);
  // (a) transfer_ratio
  {
    settings.method = c::NeutrinoMethodConfig::kTransferRatio;
    nu::NeutrinoSpectralSource source(bg, syntheticSet(bg, 49.0, 9.0, 1.0, 0.0), settings, nullptr,
                                      nullptr);
    const c::ModuleSidecarBlock opening = source.serialize();
    source.beginTransaction();
    source.beginSolve(0.05);
    source.rollbackTransaction();
    CHUI_REQUIRE(!source.transactionOpen());
    CHUI_REQUIRE(source.serialize().payload == opening.payload);
  }
  settings.method = c::NeutrinoMethodConfig::kLinearResponse;
  const auto make = [&]() {
    return nu::NeutrinoSpectralSource(bg, syntheticSet(bg, 49.0, 9.0, 1.0, 0.0), settings, nullptr,
                                      nullptr);
  };
  const auto refresh = [&](nu::NeutrinoSpectralSource& source, double a, double amplitude) {
    source.beginSolve(a);
    const std::vector<double> power(8, amplitude * amplitude);
    source.finalizeObservation(power, modes);
  };
  // (b) corrupt sidecar refused, live state untouched
  {
    nu::NeutrinoSpectralSource source = make();
    refresh(source, 0.020, 1.0);
    refresh(source, 0.022, 1.1);
    const c::ModuleSidecarBlock live = source.serialize();
    c::ModuleSidecarBlock trailing = live;
    trailing.payload.push_back(std::byte{0});
    bool refused = false;
    try {
      source.restore(trailing);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHUI_REQUIRE(refused);
    CHUI_REQUIRE(source.serialize().payload == live.payload);
  }
  // (c) restore is a pre-transaction startup operation
  {
    nu::NeutrinoSpectralSource writer = make();
    refresh(writer, 0.020, 1.0);
    refresh(writer, 0.022, 1.1);
    const c::ModuleSidecarBlock checkpoint = writer.serialize();
    nu::NeutrinoSpectralSource resumed = make();
    const c::ModuleSidecarBlock empty = resumed.serialize();
    resumed.beginTransaction();
    bool refused = false;
    try {
      resumed.restore(checkpoint);
    } catch (const std::logic_error&) {
      refused = true;
    }
    CHUI_REQUIRE(refused);
    resumed.rollbackTransaction();
    CHUI_REQUIRE(resumed.serialize().payload == empty.payload);
    resumed.restore(checkpoint);
    CHUI_REQUIRE(resumed.serialize().payload == checkpoint.payload);
    resumed.beginTransaction();
    refresh(resumed, 0.024, 1.2);
    CHUI_REQUIRE(resumed.serialize().payload != checkpoint.payload);
    resumed.rollbackTransaction();
    CHUI_REQUIRE(resumed.serialize().payload == checkpoint.payload);
  }
}

std::string workflowDeck(const std::filesystem::path& root, const std::string& masses,
                         const std::vector<double>& delta_ratio, const std::string& run_name) {
  std::string paths;
  std::string hashes;
  for (const double z : {10.0, 8.0}) {
    const std::filesystem::path path = root / (run_name + "_z" + std::to_string(static_cast<int>(z)) + "_tk.dat");
    const std::string bytes = classText(z, delta_ratio);
    std::ofstream(path, std::ios::binary) << bytes;
    paths += (paths.empty() ? "" : ", ") + path.string();
    hashes += (hashes.empty() ? "" : ", ") + c::internal::sha256Hex(bytes);
  }
  return "schema_version = 1\n[mode]\nmode = cosmo_cube\nic_file = generated\n"
         "[cosmology]\nomega_matter = 0.315\nomega_lambda = 0.68494556227208325\nomega_baryon = 0.049\n"
         "hubble_param = 0.674\nradiation_background = photons_neutrinos\nt_cmb0_k = 2.7255\nn_ur = 0.0\n"
         "ncdm_masses_ev = " + masses + "\nncdm_temperature_ratio = 0.71611\nbox_size = 500.0\n"
         "[numerics]\na_begin = 0.1\na_end = 0.11\n"
         "max_global_steps = 4\nhierarchical_max_rung = 2\ntreepm_pm_grid = 16\ntreepm_update_cadence_steps = 2\ntreepm_pm_reuse_policy = multirate_outer_kick\n"
         "[physics]\nenable_cooling = false\nenable_star_formation = false\nenable_feedback = false\n"
         "enable_stellar_evolution = false\n"
         "[neutrinos]\nmethod = linear_response\ntable_format = class_tk\ntable_gauge = newtonian\n"
         "table_paths = " + paths + "\ntable_sha256 = " + hashes + "\ntable_redshifts = 10, 8\n"
         "response_k_bins = 8\nresponse_history_capacity = 64\nresponse_max_mean_velocity_c = 0.1\n"
         "response_k_min_h_mpc = 0.005\nresponse_k_max_h_mpc = 3.0\n"
         "[output]\nrun_name = " + run_name + "\noutput_directory = " + root.string() + "\n"
         "output_stem = snapshot\nrestart_stem = restart\nsnapshot_interval_steps = 1\nwrite_restarts = true\n";
}

// 64 dark-matter particles with a smooth displacement (hierarchical KDK needs a
// collisionless population).
c::SimulationState particleState() {
  c::SimulationState state;
  state.resizeParticles(64U);
  for (std::uint32_t i = 0; i < 64U; ++i) {
    const double x = (static_cast<double>(i % 4U) + 0.5) * 125.0;
    state.particle_sidecar.particle_id[i] = 1001U + i;
    state.particle_sidecar.species_tag[i] = static_cast<std::uint32_t>(c::ParticleSpecies::kDarkMatter);
    state.particle_sidecar.owning_rank[i] = 0U;
    state.particles.position_x_comoving[i] = x + 3.0 * std::sin(2.0 * k::k_pi * x / 500.0);
    state.particles.position_y_comoving[i] = (static_cast<double>((i / 4U) % 4U) + 0.5) * 125.0;
    state.particles.position_z_comoving[i] = (static_cast<double>(i / 16U) + 0.5) * 125.0;
    state.particles.mass_code[i] = 1.0e5;
  }
  state.species.count_by_species[static_cast<std::size_t>(c::ParticleSpecies::kDarkMatter)] = 64U;
  state.rebuildSpeciesIndex();
  return state;
}

const c::ModuleSidecarBlock& historyBlock(const cosmosim::io::RestartReadResult& restart) {
  const c::ModuleSidecarBlock* block = restart.state.sidecars.find(nu::k_neutrino_response_module);
  CHUI_REQUIRE(block != nullptr);
  return *block;
}

// A8: a real workflow run with a linear-response source. Restart continuation
// is bit for bit, a well-formed but older history is refused (EXP-A06-03) and
// the species spectra of every accepted PM refresh are written (EXP-N05-a).
void testWorkflowRestartAndSpectra(const std::string& masses, const std::vector<double>& delta_ratio,
                                   const std::string& label, std::uint32_t expected_schema) {
  namespace wf = cosmosim::workflows;
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / ("chui_a8_" + label);
  fs::remove_all(root);
  fs::create_directories(root);
  const c::FrozenConfig frozen =
      c::loadFrozenConfigFromString(workflowDeck(root, masses, delta_ratio, label), "a8_workflow");
  const wf::ReferenceWorkflowRunner runner(frozen);
  const c::SimulationState initial = particleState();
  const auto run = [&](const std::string& out, const cosmosim::io::RestartReadResult* restart, std::uint64_t steps) {
    wf::ReferenceWorkflowOptions options;
    options.initial_state_override = restart == nullptr ? &initial : nullptr;
    options.restart_state_override = restart;
    options.max_steps_override = steps;
    const auto report = runner.run(root / out, options);
    CHUI_REQUIRE(report.restart_roundtrip_ok);
    return std::pair{report, cosmosim::io::readRestartCheckpointHdf5(report.restart_path)};
  };
  const auto full = run("full", nullptr, 4U);
  const auto first = run("first", nullptr, 2U);
  const auto resumed = run("resumed", &first.second, 2U);
  CHUI_REQUIRE(historyBlock(full.second).schema_version == expected_schema);
  CHUI_REQUIRE(historyBlock(resumed.second).payload == historyBlock(full.second).payload);

  std::size_t spectra = 0U;
  for (const auto& entry : fs::recursive_directory_iterator(root / "full")) {
    if (entry.path().filename().string().rfind("species_power_spectrum_pm", 0) != 0U) continue;
    ++spectra;
    std::ifstream input(entry.path());
    std::string line;
    bool has_rows = false;
    while (std::getline(input, line)) has_rows = has_rows || (!line.empty() && line[0] != '#' && line[0] != 'k');
    CHUI_REQUIRE(has_rows);
  }
  CHUI_REQUIRE(spectra >= 2U);

  // Drop the newest history entry: still well formed, but older than the
  // accepted PM field of the checkpoint.
  cosmosim::io::RestartReadResult stale = first.second;
  const auto source = nu::NeutrinoSpectralSource::fromConfig(frozen.config, nullptr, nullptr);
  source->restore(historyBlock(stale));
  const double last = source->lastHistoryScaleFactor();
  const std::size_t entries = source->historySize();
  CHUI_REQUIRE(entries >= 2U);
  source->beginSolve(last);  // replay drops entries at a >= last
  CHUI_REQUIRE(source->historySize() == entries - 1U);
  source->storeTo(stale.state.sidecars);
  std::string reason;
  try {
    static_cast<void>(run("stale", &stale, 1U));
  } catch (const std::exception& error) {
    reason = error.what();
  }
  CHUI_REQUIRE(reason.find("stale sidecar") != std::string::npos);
  fs::remove_all(root);
}

// A8: rebuilding the mesh of an accepted field after a rejected step is not a
// new epoch, whatever the positions look like by then.
void testRebuildKeepsHistory() {
  const c::LambdaCdmBackground bg(neutrinoBackground(1.0));
  nu::NeutrinoSourceSettings settings;
  settings.method = c::NeutrinoMethodConfig::kLinearResponse;
  settings.k_bins = 8;
  settings.history_capacity = 64;
  settings.k_min_h_mpc = 1.0e-4;
  settings.k_max_h_mpc = 1.0e-3;
  settings.hubble_param = 0.674;
  settings.omega_baryon = 0.05;
  nu::NeutrinoSpectralSource source(bg, syntheticSet(bg, 49.0, 9.0, 1.0, 0.0), settings, nullptr, nullptr);
  const std::vector<double> modes(8, 1.0);
  for (const double a : {0.03, 0.04}) {
    source.beginSolve(a);
    source.finalizeObservation(std::vector<double>(8, a * a), modes);
  }
  const c::ModuleSidecarBlock accepted = source.serialize();
  source.markNextSolveAsRebuild();
  source.beginSolve(0.04);
  CHUI_REQUIRE(!source.needsObservation());
  source.finalizeObservation({}, {});
  CHUI_REQUIRE(source.serialize().payload == accepted.payload);
  source.beginSolve(0.05);
  CHUI_REQUIRE(source.needsObservation());
  source.finalizeObservation(std::vector<double>(8, 1.0), modes);
  CHUI_REQUIRE(source.historySize() == 3U);
}

// A8: two masses that differ by 1e-9 form two groups but must reproduce the
// degenerate answer, with free streaming and self-gravity both active. This
// checks the per-group kernel, the shared potential and the density weights.
void testMassGroupsReduceToDegenerate() {
  const auto response = [](const std::vector<double>& masses) {
    auto config = neutrinoBackground(0.2);
    config.radiation_species.ncdm_masses_ev = masses;
    const c::LambdaCdmBackground bg(config);
    nu::NeutrinoSourceSettings settings;
    settings.method = c::NeutrinoMethodConfig::kLinearResponse;
    settings.k_bins = 8;
    settings.history_capacity = 64;
    settings.k_min_h_mpc = 1.0e-2;
    settings.k_max_h_mpc = 0.5;
    settings.hubble_param = 0.674;
    settings.omega_baryon = 0.05;
    nu::NeutrinoSpectralSource source(bg, classSet(bg, 19.0, 1.0, {0.4, 0.4}, 0.0), settings, nullptr, nullptr);
    const std::vector<double> modes(8, 1.0);
    for (int i = 0; i <= 30; ++i) {
      const double a = 0.1 + 0.01 * i;
      source.beginSolve(a);
      source.finalizeObservation(std::vector<double>(8, a * a * 100.0), modes);
    }
    return std::vector<double>(source.responseRatio().begin(), source.responseRatio().end());
  };
  const auto one = response({0.2, 0.2});
  const auto two = response({0.2, 0.2 * (1.0 + 1.0e-9)});
  for (std::size_t b = 0; b < one.size(); ++b) CHUI_REQUIRE(std::abs(one[b] - two[b]) < 1.0e-7);
  CHUI_REQUIRE(std::abs(one.front() - one.back()) > 1.0e-2);  // free streaming is active
  const auto split = response({0.1, 0.3});
  CHUI_REQUIRE(std::abs(split.back() - one.back()) > 1.0e-3);
}

// 24^3 gas cells filling the box as one root patch, beside the particles.
c::SimulationState magnetizedState() {
  constexpr std::uint32_t n = 16U;
  constexpr std::uint32_t cells = n * n * n;
  const double dx = 500.0 / n;
  c::SimulationState state = particleState();
  state.resizeCells(cells);
  state.resizePatches(1U);
  state.patches.patch_id[0] = 9101U;
  state.patches.cell_count[0] = cells;
  state.patches.extent_x_comoving[0] = 500.0;
  state.patches.extent_y_comoving[0] = 500.0;
  state.patches.extent_z_comoving[0] = 500.0;
  state.patches.cell_dim_x[0] = n;
  state.patches.cell_dim_y[0] = n;
  state.patches.cell_dim_z[0] = n;
  std::vector<c::GasCellIdentityRecord> ids;
  for (std::uint32_t row = 0; row < cells; ++row) {
    state.cells.center_x_comoving[row] = (row % n + 0.5) * dx;
    state.cells.center_y_comoving[row] = ((row / n) % n + 0.5) * dx;
    state.cells.center_z_comoving[row] = (row / (n * n) + 0.5) * dx;
    const double density = 1.0e-3 * (1.0 + 0.1 * std::sin(2.0 * k::k_pi * state.cells.center_x_comoving[row] / 500.0));
    state.cells.mass_code[row] = density * dx * dx * dx;
    state.cells.patch_index[row] = 0U;
    state.gas_cells.gas_cell_id[row] = 9301U + row;
    state.gas_cells.density_code[row] = density;
    state.gas_cells.pressure_code[row] = 1.0e-1;
    state.gas_cells.internal_energy_code[row] = 150.0;
    state.gas_cells.temperature_code[row] = 1.0e4;
    state.gas_cells.sound_speed_code[row] = 13.0;
    ids.push_back({.gas_cell_id = 9301U + row, .parent_particle_id = std::nullopt, .owning_patch_id = 9101U,
                   .local_cell_row = row});
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  state.rebuildSpeciesIndex();
  return state;
}

// A17: a real transfer_ratio run writes the species spectra of its accepted PM
// refreshes, with the neutrino columns given by the table ratio (0.5 here).
void testTransferRatioSpectra() {
  namespace wf = cosmosim::workflows;
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "chui_a17_transfer";
  fs::remove_all(root);
  fs::create_directories(root);
  std::string deck = workflowDeck(root, "0.1, 0.1, 0.1", {0.5, 0.5, 0.5}, "transfer");
  deck.replace(deck.find("method = linear_response"), std::string("method = linear_response").size(),
               "method = transfer_ratio");
  for (const std::string key : {"response_history_capacity = 64\n", "response_max_mean_velocity_c = 0.1\n"}) {
    deck.erase(deck.find(key), key.size());
  }
  const c::FrozenConfig frozen = c::loadFrozenConfigFromString(deck, "a17_transfer");
  const c::SimulationState initial = particleState();
  wf::ReferenceWorkflowOptions options;
  options.initial_state_override = &initial;
  options.max_steps_override = 2;
  const auto report = wf::ReferenceWorkflowRunner(frozen).run(root / "run", options);
  CHUI_REQUIRE(report.restart_roundtrip_ok);

  std::size_t rows = 0U;
  for (const auto& entry : fs::recursive_directory_iterator(root / "run")) {
    if (entry.path().filename().string().rfind("species_power_spectrum_pm", 0) != 0U) continue;
    std::ifstream input(entry.path());
    std::string line;
    while (std::getline(input, line)) {
      if (line.empty() || line[0] == '#' || line[0] == 'k') continue;
      std::vector<double> value;
      std::istringstream fields(line);
      std::string field;
      while (std::getline(fields, field, ',')) value.push_back(std::stod(field));
      CHUI_REQUIRE(value.size() == 7U);
      CHUI_REQUIRE(value[2] >= 0.0);
      CHUI_REQUIRE(closeRel(value[6], 0.5, 1.0e-12));
      CHUI_REQUIRE(closeRel(value[3], 0.5 * value[2], 1.0e-12));
      CHUI_REQUIRE(closeRel(value[4], 0.25 * value[2], 1.0e-12));
      ++rows;
    }
  }
  CHUI_REQUIRE(rows > 0U);
  fs::remove_all(root);
}

// A17: class_tk columns are matched to ncdm_masses_ev by position and the file
// carries no masses. A heavier eigenstate that clusters less than a lighter one
// means the columns are in the wrong order.
void testSwappedSpeciesColumnsRefused() {
  const auto build = [](const std::vector<double>& masses, const std::vector<double>& delta_ratio) {
    auto config = neutrinoBackground(0.1);
    config.radiation_species.ncdm_masses_ev = masses;
    const c::LambdaCdmBackground bg(config);
    nu::NeutrinoSourceSettings settings;
    settings.method = c::NeutrinoMethodConfig::kLinearResponse;
    settings.k_bins = 8;
    settings.history_capacity = 64;
    settings.k_min_h_mpc = 1.0e-2;
    settings.k_max_h_mpc = 0.5;
    settings.hubble_param = 0.674;
    settings.omega_baryon = 0.05;
    nu::NeutrinoSpectralSource source(bg, classSet(bg, 19.0, 1.0, delta_ratio, 0.0), settings, nullptr, nullptr);
  };
  build({0.06, 0.12}, {0.3, 0.7});
  build({0.12, 0.06}, {0.7, 0.3});
  build({0.06, 0.06, 0.12}, {0.3, 0.3, 0.7});
  for (const bool reversed : {false, true}) {
    std::string reason;
    try {
      build(reversed ? std::vector<double>{0.12, 0.06} : std::vector<double>{0.06, 0.12},
            reversed ? std::vector<double>{0.3, 0.7} : std::vector<double>{0.7, 0.3});
    } catch (const std::invalid_argument& error) {
      reason = error.what();
    }
    CHUI_REQUIRE(reason.find("column order") != std::string::npos);
  }
}

// A8: MHD with a linear-response source. A rejected global step leaves no trace
// in the response history: it equals a restart that takes half the step.
void testMagnetizedRetryWithLinearResponse() {
  namespace wf = cosmosim::workflows;
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "chui_a8_mhd";
  fs::remove_all(root);
  fs::create_directories(root);
  std::string deck = workflowDeck(root, "0.1, 0.1, 0.1", {0.5, 0.5, 0.5}, "mhd");
  const auto replace = [&](const std::string& from, const std::string& to) {
    deck.replace(deck.find(from), from.size(), to);
  };
  replace("hierarchical_max_rung = 2\n", "hierarchical_max_rung = 0\nglobal_step_max_retries = 1\n");
  replace("treepm_update_cadence_steps = 2\ntreepm_pm_reuse_policy = multirate_outer_kick\n",
          "treepm_update_cadence_steps = 1\n");
  replace("enable_cooling = false\n", "enable_cooling = false\nenable_black_hole_agn = false\n");
  deck += "[mhd]\nenabled = true\n[mhd_io]\ninitial_field_seed = uniform\n"
          "initial_field_uniform_b_x_comoving = 0.001\n";
  const c::FrozenConfig frozen = c::loadFrozenConfigFromString(deck, "a8_mhd");
  const wf::ReferenceWorkflowRunner runner(frozen);
  const c::SimulationState initial = magnetizedState();
  constexpr double k_dt = 2.0e-6;
  const auto opening = runner.run(root / "opening", {.dt_time_code = k_dt, .write_outputs = true,
                                                     .initial_state_override = &initial, .max_steps_override = 1});
  const auto opening_read = cosmosim::io::readRestartCheckpointHdf5(opening.restart_path);
  const auto clean = runner.run(root / "clean", {.dt_time_code = 0.5 * k_dt, .write_outputs = true,
                                                 .restart_state_override = &opening_read, .max_steps_override = 1});
  const auto retried = runner.run(
      root / "retried", {.dt_time_code = k_dt, .write_outputs = true, .initial_state_override = &initial,
                         .max_steps_override = 2,
                         .global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf,
                         .global_step_test_reject_step = 1U});
  const auto a = cosmosim::io::readRestartCheckpointHdf5(retried.restart_path);
  const auto b = cosmosim::io::readRestartCheckpointHdf5(clean.restart_path);
  CHUI_REQUIRE(a.integrator_state.current_time_code == b.integrator_state.current_time_code);
  CHUI_REQUIRE(a.state.gas_cells.density_code.size() == b.state.gas_cells.density_code.size());
  for (std::size_t i = 0; i < a.state.gas_cells.density_code.size(); ++i) {
    CHUI_REQUIRE(a.state.gas_cells.density_code[i] == b.state.gas_cells.density_code[i]);
  }
  CHUI_REQUIRE(historyBlock(a).payload == historyBlock(b).payload);
  fs::remove_all(root);
}

// A17: two 16^3 root patches filling a 500 x 250 x 250 box beside the particles,
// with one half dense enough to refine. Smaller patches exceed the MHD memory
// limit per active cell.
c::SimulationState magnetizedOctantState() {
  constexpr std::uint32_t n = 16U, roots = 2U, cells = n * n * n;
  const double extent = 250.0;
  const double dx = extent / n;
  c::SimulationState state = particleState();
  for (std::size_t i = 0; i < state.particles.size(); ++i) {  // the box is 500 x 250 x 250 here
    state.particles.position_y_comoving[i] *= 0.5;
    state.particles.position_z_comoving[i] *= 0.5;
  }
  state.resizeCells(roots * cells);
  state.resizePatches(roots);
  std::vector<c::GasCellIdentityRecord> ids;
  for (std::uint32_t p = 0; p < roots; ++p) {
    const double x0 = p * extent, y0 = 0.0, z0 = 0.0;
    state.patches.patch_id[p] = 9101U + p;
    state.patches.first_cell[p] = p * cells;
    state.patches.cell_count[p] = cells;
    state.patches.origin_x_comoving[p] = x0;
    state.patches.origin_y_comoving[p] = y0;
    state.patches.origin_z_comoving[p] = z0;
    state.patches.extent_x_comoving[p] = extent;
    state.patches.extent_y_comoving[p] = extent;
    state.patches.extent_z_comoving[p] = extent;
    state.patches.cell_dim_x[p] = n;
    state.patches.cell_dim_y[p] = n;
    state.patches.cell_dim_z[p] = n;
    const double density = p == 0U ? 4.0e-3 : 1.0e-3;
    for (std::uint32_t local = 0; local < cells; ++local) {
      const std::uint32_t row = p * cells + local;
      state.cells.center_x_comoving[row] = x0 + (local % n + 0.5) * dx;
      state.cells.center_y_comoving[row] = y0 + ((local / n) % n + 0.5) * dx;
      state.cells.center_z_comoving[row] = z0 + (local / (n * n) + 0.5) * dx;
      state.cells.mass_code[row] = density * dx * dx * dx;
      state.cells.patch_index[row] = p;
      state.gas_cells.gas_cell_id[row] = 9301U + row;
      state.gas_cells.density_code[row] = density;
      state.gas_cells.pressure_code[row] = 1.0e-1;
      state.gas_cells.internal_energy_code[row] = 150.0;
      state.gas_cells.temperature_code[row] = 1.0e4;
      state.gas_cells.sound_speed_code[row] = 13.0;
      ids.push_back({.gas_cell_id = 9301U + row, .parent_particle_id = std::nullopt, .owning_patch_id = 9101U + p,
                     .local_cell_row = row});
    }
  }
  state.replaceGasCellIdentityRecords(std::move(ids));
  state.rebuildSpeciesIndex();
  return state;
}

// Everything the gas, the field and the response publish, bit for bit.
void requireSameMagnetizedState(const cosmosim::io::RestartReadResult& a, const cosmosim::io::RestartReadResult& b) {
  const auto same = [](const auto& x, const auto& y) {
    CHUI_REQUIRE(x.size() == y.size());
    for (std::size_t i = 0; i < x.size(); ++i) CHUI_REQUIRE(x[i] == y[i]);
  };
  CHUI_REQUIRE(a.integrator_state.current_time_code == b.integrator_state.current_time_code);
  same(a.state.patches.patch_id, b.state.patches.patch_id);
  same(a.state.patches.level, b.state.patches.level);
  same(a.state.gas_cells.density_code, b.state.gas_cells.density_code);
  same(a.state.gas_cells.internal_energy_code, b.state.gas_cells.internal_energy_code);
  same(a.state.gas_cells.velocity_x_peculiar, b.state.gas_cells.velocity_x_peculiar);
  CHUI_REQUIRE(!a.state.magnetic_faces.face_flux_x_comoving.empty());
  same(a.state.magnetic_faces.face_flux_x_comoving, b.state.magnetic_faces.face_flux_x_comoving);
  same(a.state.magnetic_faces.face_flux_y_comoving, b.state.magnetic_faces.face_flux_y_comoving);
  same(a.state.magnetic_faces.face_flux_z_comoving, b.state.magnetic_faces.face_flux_z_comoving);
  CHUI_REQUIRE(historyBlock(a).payload == historyBlock(b).payload);
}

// A8 leftover (A17): MHD with a linear-response source on a refined grid. A
// restart continuation and a rejected step both reproduce gas, magnetic face
// fluxes and response history bit for bit.
void testRefinedMagnetizedLinearResponse() {
  namespace wf = cosmosim::workflows;
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "chui_a17_mhd_amr";
  fs::remove_all(root);
  fs::create_directories(root);
  std::string deck = workflowDeck(root, "0.1, 0.1, 0.1", {0.5, 0.5, 0.5}, "mhd_amr");
  const auto replace = [&](const std::string& from, const std::string& to) {
    deck.replace(deck.find(from), from.size(), to);
  };
  // 4e-3 * 15.625^3 is about 15.3 per cell in the dense patch, 3.8 in the other.
  replace("hierarchical_max_rung = 2\n",
          "hierarchical_max_rung = 0\nglobal_step_max_retries = 1\namr_regrid_mode = automatic\n"
          "amr_regrid_interval_steps = 1\namr_max_level = 1\namr_refine_jeans_cells = 0\n"
          "amr_refine_cell_mass_code = 8\namr_derefine_hysteresis = 0.01\n");
  replace("treepm_update_cadence_steps = 2\ntreepm_pm_reuse_policy = multirate_outer_kick\n",
          "treepm_update_cadence_steps = 1\n");
  replace("enable_cooling = false\n", "enable_cooling = false\nenable_black_hole_agn = false\n");
  replace("box_size = 500.0\n", "box_size_x = 500.0\nbox_size_y = 250.0\nbox_size_z = 250.0\n");
  replace("treepm_pm_grid = 16\n", "treepm_pm_grid_nx = 32\ntreepm_pm_grid_ny = 16\ntreepm_pm_grid_nz = 16\n");
  deck += "[mhd]\nenabled = true\n[mhd_io]\ninitial_field_seed = uniform\n"
          "initial_field_uniform_b_x_comoving = 0.001\n";
  const c::FrozenConfig frozen = c::loadFrozenConfigFromString(deck, "a17_mhd_amr");
  const wf::ReferenceWorkflowRunner runner(frozen);
  const c::SimulationState initial = magnetizedOctantState();
  constexpr double k_dt = 2.0e-6;
  const auto run = [&](const std::string& out, const cosmosim::io::RestartReadResult* restart, std::uint64_t steps,
                       double dt, std::uint64_t reject_step) {
    wf::ReferenceWorkflowOptions options{.dt_time_code = dt, .write_outputs = true,
                                         .initial_state_override = restart == nullptr ? &initial : nullptr,
                                         .restart_state_override = restart, .max_steps_override = steps};
    if (reject_step != 0U) {
      options.global_step_test_reject_point = wf::GlobalStepTestRejectPoint::kAfterSecondSourceHalf;
      options.global_step_test_reject_step = reject_step;
    }
    const auto report = runner.run(root / out, options);
    return cosmosim::io::readRestartCheckpointHdf5(report.restart_path);
  };
  const auto opening = run("opening", nullptr, 1U, k_dt, 0U);
  CHUI_REQUIRE(opening.state.patches.size() > 8U);  // the dense patch refined, the other did not
  const auto levels = std::minmax_element(opening.state.patches.level.begin(), opening.state.patches.level.end());
  CHUI_REQUIRE(*levels.first == 0 && *levels.second == 1);

  const auto full = run("full", nullptr, 2U, k_dt, 0U);
  const auto resumed = run("resumed", &opening, 1U, k_dt, 0U);
  requireSameMagnetizedState(full, resumed);

  const auto clean = run("clean", &opening, 1U, 0.5 * k_dt, 0U);
  const auto retried = run("retried", nullptr, 2U, k_dt, 1U);
  requireSameMagnetizedState(retried, clean);
  fs::remove_all(root);
}

int main(int argc, char** argv) {
#if COSMOSIM_ENABLE_MPI
  MPI_Init(&argc, &argv);
#endif
  // Optional single-case selector for the fail-first runs.
  const std::string only = argc > 1 ? argv[1] : "";
  // The TreePM workflow cases need the production FFT backend. A build without
  // FFTW skips these cases only.
  const bool tree_pm = cosmosim::gravity::treePmSupportedByBuild();
  if (!tree_pm) std::cout << "skipping TreePM workflow cases: no production FFT backend\n";
  if (tree_pm && (only == "workflow_equal" || only.empty())) {
    testWorkflowRestartAndSpectra("0.1, 0.1, 0.1", {0.5, 0.5, 0.5}, "equal", 3U);
  }
  if (tree_pm && (only == "workflow_unequal" || only.empty())) {
    testWorkflowRestartAndSpectra("0.06, 0.06, 0.12", {0.3, 0.3, 0.7}, "unequal", 4U);
  }
  if (tree_pm && (only == "mhd" || only.empty())) testMagnetizedRetryWithLinearResponse();
  if (tree_pm && (only == "transfer" || only.empty())) testTransferRatioSpectra();
  if (tree_pm && only == "mhd_amr") testRefinedMagnetizedLinearResponse();
  if (only == "pm" || only.empty()) {
    testCapturedSpectrumMatchesMeshEstimator();
    testLongRangeForceSplitWithMultiplier();
  }
  if (tree_pm && (only == "zoom" || only.empty())) testZoomKeepsNeutrinoTermGlobal();
  if (only == "groups" || only.empty()) {
    testLinearResponseColdLimit({1.0, 2.0});
    testMassGroupsReduceToDegenerate();
    testSwappedSpeciesColumnsRefused();
    testRebuildKeepsHistory();
  }
  if (!only.empty()) {
#if COSMOSIM_ENABLE_MPI
    MPI_Finalize();
#endif
    return 0;
  }
  testCharacteristicFunction();
  testSuperconformalTime();
  testTransferRatio();
  testLinearResponseColdLimit();
  testHistoryCapacity();
  testLinearResponseTransactionRollback();
  testTransactionScopeAllMethodsAndSafeRestore();
  testRestoreSemanticValidation();
  testParticleKernels();
  testRunParticleModel();
  testHaloShells();
  testMeshOnlySignedForce();
  testSpeciesSpectra();
#if COSMOSIM_ENABLE_MPI
  MPI_Finalize();
#endif
  return 0;
}

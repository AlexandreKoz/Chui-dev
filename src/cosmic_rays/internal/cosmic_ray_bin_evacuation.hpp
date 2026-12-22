#pragma once

#include <cmath>
#include <limits>

// Internal to src/cosmic_rays: the forward-Euler momentum update of one bin.
namespace cosmosim::cosmic_rays::internal {

// True when every particle of a bin leaves through its single downwind edge
// within dt. The Euler edge flux f(p_edge) p_dot removes a fraction of the bin
// proportional to 1 / (distance of the content from the edge), so a bin that
// has narrowed onto its downwind edge (always the case for the trailing bin of
// a spectrum with a cutoff) would be overdrawn. Criterion: the mean kinetic
// energy after this step's in-bin work has reached the edge energy, while the
// drift stays below one bin width (a longer step is refused by the caller).
// The caller then moves (N, N T_edge) across the edge with in-bin work
// N T_edge - E: number and energy stay exactly conserved and ledgered.
[[nodiscard]] inline bool binEvacuates(double lo, double hi, double number, double energy, double work_dt,
                                       double rate_lo, double rate_hi, double t_lo, double t_hi, double dt) noexcept {
  if (!(number > 0.0)) return false;
  const double width = std::log(hi / lo);
  if (!(dt * std::abs(rate_lo) / lo <= width) || !(dt * std::abs(rate_hi) / hi <= width)) return false;
  if (rate_lo < 0.0 && !(rate_hi > 0.0)) return energy + work_dt <= number * t_lo;
  if (rate_hi > 0.0 && !(rate_lo < 0.0)) return energy + work_dt >= number * t_hi;
  return false;
}

// An edge transfer whose number or energy is so small that adding it to an
// empty bin yields subnormal moments cannot carry a representable mean energy
// (E / N loses all precision). It stays in the donor: conservative, and more
// than 280 orders of magnitude below any resolved population.
[[nodiscard]] inline bool edgeTransferRepresentable(double transferred_number, double transferred_energy) noexcept {
  constexpr double k_floor = std::numeric_limits<double>::min() / std::numeric_limits<double>::epsilon();
  return std::abs(transferred_number) >= k_floor && std::abs(transferred_energy) >= k_floor;
}

}  // namespace cosmosim::cosmic_rays::internal

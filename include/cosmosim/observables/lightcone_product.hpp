#pragma once

// EXP-S03-b evolving lightcone, accumulated while the run runs.
//
// Observer and rays
//   One observer at lightcone.observer_*_mpc_comoving, at a_obs = numerics.a_end.
//   Radial comoving rays through a gnomonic (tangent plane) square field of
//   view: with n the field centre (theta, phi), e1 = (-sin phi, cos phi, 0),
//   e2 = n x e1 and t = tan(field_of_view / 2), pixel (i, j) looks along
//   n + t (2 (i + 1/2) / N - 1) e1 + t (2 (j + 1/2) / N - 1) e2, normalized.
//   The periodic box is tiled with a fixed orientation: structures repeat.
//   With lightcone.pixelization=healpix_ring the rays go to the centres of all
//   12 nside^2 HEALPix pixels (RING ordering, box axes: theta from +z, phi from
//   +x), and the final maps are HEALPix binary tables. A pixel holds the value
//   along its centre ray, not an average over its area.
//
// Shells and time interpolation
//   A step accepted from a0 to a1 owns the comoving radii between
//   D(a1) - D(a_obs) and D(a0) - D(a_obs), D = comoving distance. At radius s
//   the emission scale factor is a(s) and the gas is interpolated linearly in
//   a between the states at a0 and a1, at a fixed comoving position:
//   comoving electron density a^3 n_e, temperature and peculiar velocity.
//   Each piece between cell faces of either state is integrated with two-point
//   Gauss quadrature, so a regrid or migration between the states is exact in
//   geometry.
//
// Maps (axis 1 = i, axis 2 = j; one axis of HEALPix pixels for healpix_ring)
//   compton_y, tau_e, ksz_dt_over_t (screened by the electrons between the
//   scatterer and the observer, across shells) and dispersion_measure [m^-2]
//   (observer frame: n_e dl / (1 + z_obs), 1 + z_obs = (a_obs / a(s))
//   (1 + v_los / c), v_los the interpolated radial peculiar velocity).
//
// Persistence
//   Every shell is one FITS file with four planes (y, tau, kSZ screened inside
//   the shell, DM), listed with its SHA-256 in <stem>_lightcone_manifest.txt.
//   record() is called only for accepted steps. begin() changes nothing on
//   disk. It refuses if the remaining shells do not reach the restored state,
//   if a finished lightcone (one with its summary) would be replaced, or if a
//   run starting at step 0 finds shells of an earlier run. On restart, the
//   shells later than the restored step are moved to
//   <stem>_lightcone_superseded/ before the first new shell is written; nothing
//   is deleted. If the live shells do not reach the restored state (a resume
//   from an older checkpoint moved them aside and was then stopped), they are
//   copied back from <stem>_lightcone_superseded/ after their SHA-256 is
//   checked. The final maps are written by finalize() once the run has reached
//   a_obs, and the summary lists their SHA-256. A finished lightcone whose maps
//   no longer match its summary is rebuilt from the shells.
//
// begin(), record() and finalize() are COLLECTIVE under MPI. Only the root
// reads and writes files.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cosmosim/core/config.hpp"
#include "cosmosim/core/cosmology.hpp"
#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/simulation_state.hpp"
#include "cosmosim/core/units.hpp"
#include "cosmosim/lightcone/lightcone_plan.hpp"
#include "cosmosim/lightcone/ray_geometry.hpp"

namespace cosmosim::parallel {
class MpiContext;
}

namespace cosmosim::observables {

struct LightconeShellRecord {
  std::uint64_t step = 0;
  double a_begin = 0.0;  // earliest emission scale factor held by the shell
  double a_end = 0.0;    // accepted state that closed the shell
  std::string sha256;
  std::string file;  // relative to the output directory
};

class LightconeRecorder {
 public:
  // `mpi` (not owned) is required for a distributed run.
  explicit LightconeRecorder(const core::SimulationConfig& config, const parallel::MpiContext* mpi = nullptr);

  // The state the run starts or resumes from. Everything is written under
  // `directory` (the run directory).
  void begin(const std::filesystem::path& directory, const core::SimulationState& state, std::uint64_t step,
             double scale_factor, core::MemoryGovernor* governor = nullptr);
  // One accepted step ending in `state`.
  void record(const core::SimulationState& state, std::uint64_t step, double a_begin, double a_end,
              core::MemoryGovernor* governor = nullptr);
  // Writes the final maps if the recorded shells reach a_obs; returns whether
  // the finished maps exist.
  bool finalize(std::uint64_t step, core::MemoryGovernor* governor = nullptr);

  [[nodiscard]] const std::vector<LightconeShellRecord>& shells() const noexcept { return m_shells; }

 private:
  struct CellValues {
    double n_e_comoving = 0.0;  // a^3 n_e [m^-3]
    double temperature_k = 0.0;
    std::array<double, 3> velocity_m_s{};
  };
  // What the next shell needs of an accepted state: its owned leaves and gas.
  struct Snapshot {
    double a = 0.0;
    std::array<double, 3> domain_origin{};
    std::array<double, 3> domain_extent{};
    double finest_width = 0.0;  // global
    std::optional<lightcone::LeafGeometry> geometry;
    std::vector<CellValues> cells;  // by cell row
    core::MemoryReservation reservation;
  };

  [[nodiscard]] Snapshot capture(const core::SimulationState& state, double a, core::MemoryGovernor* governor) const;
  [[nodiscard]] double emissionLimit() const noexcept;  // earliest scale factor recorded
  [[nodiscard]] std::filesystem::path manifestPath() const;
  [[nodiscard]] bool distributed() const noexcept;
  [[nodiscard]] bool isRoot() const noexcept;
  void writeManifest() const;
  void reconcile(std::uint64_t step, double a, core::MemoryGovernor* governor);
  void setAsideSuperseded();
  [[nodiscard]] bool recoverSetAside(std::uint64_t step, double scale_factor);
  void applyPending();

  const parallel::MpiContext* m_mpi = nullptr;
  core::SimulationConfig m_config;
  core::UnitSystem m_units;
  core::LambdaCdmBackground m_background;
  std::unique_ptr<lightcone::ComovingDistanceTable> m_distance;
  double m_a_observer = 1.0;
  std::array<double, 3> m_observer_code{};
  std::filesystem::path m_directory;
  std::string m_config_hash;
  std::optional<Snapshot> m_previous;
  std::vector<LightconeShellRecord> m_shells;  // root only
  std::vector<std::string> m_superseded;       // root only: replaced by this run, not yet moved
  // root only: set-aside shells to copy back (source, file), not yet done
  std::vector<std::pair<std::filesystem::path, std::string>> m_restore;
  std::uint64_t m_restored_step = 0;           // root only
  bool m_complete = false;                     // root only: already finished on disk
};

}  // namespace cosmosim::observables

#include "lifecycle_record.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "cosmosim/mhd/mhd_runtime_adapter.hpp"
#include "cosmosim/physics/baryon_composition.hpp"

// The structured bindings below name every member of each record type on
// purpose: a member added to one of them stops this file compiling, so a new
// stored field cannot go uncompared without a choice being made here.

namespace cosmosim::test_support::lifecycle {
namespace co = cosmosim::core;

// Twelve digits: the same place computed from another patch decomposition can
// differ in the last bit.
std::string point(double x, double y, double z) {
  char buffer[80];
  std::snprintf(buffer, sizeof(buffer), "%.12g,%.12g,%.12g", x, y, z);
  return buffer;
}

std::string cellPoint(const co::SimulationState& state, std::size_t row) {
  return point(state.cells.center_x_comoving[row], state.cells.center_y_comoving[row],
               state.cells.center_z_comoving[row]);
}

namespace {


double digest(const std::string& text) { return static_cast<double>(std::hash<std::string>{}(text) >> 12U); }

struct Writer {
  Record& record;
  int rank;

  void put(const std::string& field, const std::string& entity, double value) {
    if (!record.emplace(Key{field, entity}, value).second) {
      throw std::runtime_error("lifecycle: duplicate entity " + field + " " + entity);
    }
  }
  void exact(const std::string& field, const std::string& entity, double value) {
    put(field, entity, value);
    record.emplace(Key{k_exact_marker, field}, 1.0);
  }
  // Floating values take tolerances; everything else is exact.
  template <class T>
  void value(const std::string& field, const std::string& entity, const T& v) {
    if constexpr (std::is_floating_point_v<T>) {
      if (std::isnan(v)) {
        exact(field + ".is_nan", entity, 1.0);
      } else {
        put(field, entity, static_cast<double>(v));
      }
    } else if constexpr (std::is_same_v<T, std::string>) {
      exact(field, entity, digest(v));
    } else {
      const auto wide = static_cast<std::uint64_t>(v);
      exact(field, entity, static_cast<double>(wide & 0xffffffffULL));
      if ((wide >> 32U) != 0U) exact(field + ".high", entity, static_cast<double>(wide >> 32U));
    }
  }
  [[nodiscard]] std::string mine(const std::string& sub = {}) const {
    return "rank" + std::to_string(rank) + (sub.empty() ? "" : "|" + sub);
  }
  template <class T>
  void run(const std::string& field, const T& v, const std::string& sub = {}) {
    value(field, mine(sub), v);
  }
  // One lane over rows named by `entity`. A lane that a state does not hold
  // (size 0) adds nothing, and the comparison then reports the missing values.
  template <class Lane, class Entity>
  void lane(const std::string& field, const Lane& data, std::size_t rows, const Entity& entity) {
    if (data.size() == 0U) return;
    if (data.size() != rows) throw std::runtime_error("lifecycle: lane " + field + " does not cover its rows");
    for (std::size_t i = 0; i < rows; ++i) value(field, entity(i), data[i]);
  }
};

std::string patchPoint(const co::SimulationState& state, std::size_t p) {
  return "L" + std::to_string(state.patches.level[p]) + "," +
      point(state.patches.origin_x_comoving[p], state.patches.origin_y_comoving[p],
            state.patches.origin_z_comoving[p]);
}

void recordParticles(const co::SimulationState& state, Writer& out) {
  const auto& [px, py, pz, vx, vy, vz, mass, time_bin] = state.particles;
  const auto& [id, sfc_key, species_tag, flags, owner, drift_time, drift_a, softening, softening_override,
               neutrino] = state.particle_sidecar;
  static_cast<void>(time_bin);
  static_cast<void>(sfc_key);
  static_cast<void>(species_tag);
  static_cast<void>(flags);
  static_cast<void>(owner);
  static_cast<void>(drift_time);
  static_cast<void>(drift_a);
  for (std::size_t p = 0; p < state.particles.size(); ++p) {
    const bool gas = state.particleSpeciesTag(p) == static_cast<std::uint32_t>(co::ParticleSpecies::kGas);
    const std::string group = gas ? "gas_mirror." : "particle.";
    const std::string at = std::to_string(id[p]);
    out.value(group + "position_x", at, px[p]);
    out.value(group + "position_y", at, py[p]);
    out.value(group + "position_z", at, pz[p]);
    out.value(group + "velocity_x", at, vx[p]);
    out.value(group + "velocity_y", at, vy[p]);
    out.value(group + "velocity_z", at, vz[p]);
    out.value(group + "mass", at, mass[p]);
    // These have compact forms for uniform populations; read the logical value.
    out.value(group + "time_bin", at, state.particleTimeBin(p));
    out.value(group + "sfc_key", at, state.particleSfcKey(p));
    out.value(group + "species", at, state.particleSpeciesTag(p));
    out.value(group + "flags", at, state.particleFlags(p));
    out.value(group + "owning_rank", at, state.particleOwningRank(p));
    out.value(group + "last_drift_time", at, state.particleLastDriftTimeCode(p));
    out.value(group + "last_drift_scale_factor", at, state.particleLastDriftScaleFactor(p));
    if (!softening.empty()) out.value(group + "softening", at, softening[p]);
    if (!softening_override.empty()) out.value(group + "softening_override", at, softening_override[p]);
    if (!neutrino.empty()) out.value(group + "neutrino_density_contrast", at, neutrino[p]);
  }
}

void recordCells(const co::SimulationState& state, const co::GasCompositionSidecar* composition, Writer& out) {
  const std::size_t rows = state.cells.size();
  const auto at = [&](std::size_t row) { return cellPoint(state, row); };
  const auto& [cx, cy, cz, mass, time_bin, patch_index] = state.cells;
  static_cast<void>(cx);
  static_cast<void>(cy);
  static_cast<void>(cz);
  out.lane("cell.mass", mass, rows, at);
  out.lane("cell.time_bin", time_bin, rows, at);
  out.lane("cell.patch_index", patch_index, rows, at);
  if (state.patches.size() > 0U) {
    for (std::size_t row = 0; row < rows; ++row) {
      out.value("cell.level", at(row), state.patches.level[patch_index[row]]);
    }
  }
  const auto& [gas_id, parent_id, vx, vy, vz, density, pressure, energy, metals, temperature, sound] =
      state.gas_cells;
  out.lane("cell.gas_cell_id", gas_id, rows, at);
  out.lane("cell.parent_particle_id", parent_id, rows, at);
  out.lane("cell.velocity_x", vx, rows, at);
  out.lane("cell.velocity_y", vy, rows, at);
  out.lane("cell.velocity_z", vz, rows, at);
  out.lane("cell.density", density, rows, at);
  out.lane("cell.pressure", pressure, rows, at);
  out.lane("cell.internal_energy", energy, rows, at);
  out.lane("cell.metal_mass", metals, rows, at);
  out.lane("cell.temperature", temperature, rows, at);
  out.lane("cell.sound_speed", sound, rows, at);
  std::map<std::uint64_t, std::size_t> row_of_cell;
  for (std::size_t row = 0; row < rows; ++row) row_of_cell.emplace(gas_id[row], row);
  for (const co::GasCellIdentityRecord& identity : state.gas_cell_identity.records()) {
    const auto& [cell, parent, patch, local_row] = identity;
    const auto found = row_of_cell.find(cell);
    if (found == row_of_cell.end()) throw std::runtime_error("lifecycle: identity record without a cell");
    const std::string where = at(found->second);
    out.value("cell.identity_parent_id", where, parent.value_or(0U));
    out.value("cell.identity_patch_id", where, patch);
    out.value("cell.identity_local_row", where, local_row);
  }
  if (composition != nullptr) {
    for (std::size_t row = 0; row < rows; ++row) {
      const std::vector<double> lanes = composition->packRow(row);
      // packRow is the lanes followed by these row values.
      static constexpr std::array<const char*, co::GasCompositionSidecar::k_packed_metadata_count> names{
          "chemistry_model_tag", "ism_regime_tag", "model_dwell_years", "ism_regime_dwell_years",
          "last_temperature_k", "last_cooling_time_seconds", "last_error_estimate",
          "last_element_fraction_residual", "last_charge_residual", "cumulative_radiative_loss_erg",
          "cumulative_heating_gain_erg", "detailed_materialized"};
      const std::size_t lane_count = composition->descriptor().lane_count;
      for (std::size_t i = 0; i < lanes.size(); ++i) {
        out.value("composition." + (i < lane_count ? "lane_" + std::to_string(i)
                                                   : std::string(names.at(i - lane_count))),
                  at(row), lanes[i]);
      }
    }
  }
}

void recordPatches(const co::SimulationState& state, Writer& out) {
  const auto& [id, level, first_cell, cell_count, parent_id, morton, ox, oy, oz, ex, ey, ez, nx, ny, nz, owner] =
      state.patches;
  static_cast<void>(ox);
  static_cast<void>(oy);
  static_cast<void>(oz);
  const std::size_t rows = state.patches.size();
  const auto at = [&](std::size_t p) { return patchPoint(state, p); };
  out.lane("patch.patch_id", id, rows, at);
  out.lane("patch.level", level, rows, at);
  out.lane("patch.first_cell", first_cell, rows, at);
  out.lane("patch.cell_count", cell_count, rows, at);
  out.lane("patch.parent_patch_id", parent_id, rows, at);
  out.lane("patch.morton_key", morton, rows, at);
  out.lane("patch.extent_x", ex, rows, at);
  out.lane("patch.extent_y", ey, rows, at);
  out.lane("patch.extent_z", ez, rows, at);
  out.lane("patch.cell_dim_x", nx, rows, at);
  out.lane("patch.cell_dim_y", ny, rows, at);
  out.lane("patch.cell_dim_z", nz, rows, at);
  out.lane("patch.owning_rank", owner, rows, at);
}

// Visits every face or cell of one patch record with its centre.
template <class Visit>
void forEachPlace(const std::array<double, 3>& origin, const std::array<double, 3>& width,
                  const std::array<std::size_t, 3>& count, int face_axis, const Visit& visit) {
  std::array<std::size_t, 3> extent = count;
  if (face_axis >= 0) ++extent[static_cast<std::size_t>(face_axis)];
  std::size_t index = 0;
  for (std::size_t k = 0; k < extent[2]; ++k) {
    for (std::size_t j = 0; j < extent[1]; ++j) {
      for (std::size_t i = 0; i < extent[0]; ++i, ++index) {
        const std::array<std::size_t, 3> at{i, j, k};
        std::array<double, 3> centre{};
        for (std::size_t d = 0; d < 3U; ++d) {
          centre[d] = origin[d] +
              (static_cast<double>(at[d]) + (static_cast<int>(d) == face_axis ? 0.0 : 0.5)) * width[d];
        }
        visit(index, point(centre[0], centre[1], centre[2]));
      }
    }
  }
}

void recordMagnetic(const co::SimulationState& state, Writer& out) {
  const auto& faces = state.magnetic_faces;
  if (faces.patches.empty() && faces.face_flux_x_comoving.empty()) return;
  out.run("magnetic.contract", faces.contract);
  out.run("magnetic.coefficient_table_sha256", faces.coefficient_table_sha256);
  out.run("magnetic.divergence_max_normalized", faces.divergence_max_normalized);
  for (const co::MagneticFacePatchRecord& patch : faces.patches) {
    const auto& [patch_id, generation, level, nx, ny, nz, ox, oy, oz, dx, dy, dz, offset_x, offset_y, offset_z] =
        patch;
    const std::string prefix = "L" + std::to_string(level) + ",";
    const std::string name = prefix + point(ox, oy, oz);
    out.value("face_patch.patch_id", name, patch_id);
    out.value("face_patch.geometry_generation", name, generation);
    const auto lane = [&](int axis, const char* field, const auto& values, std::uint64_t offset) {
      forEachPlace({ox, oy, oz}, {dx, dy, dz}, {nx, ny, nz}, axis, [&](std::size_t i, const std::string& at) {
        // A face that two patches share is stored twice and must agree.
        const Key key{field, prefix + at};
        const double value = values[offset + i];
        const auto [it, added] = out.record.emplace(key, value);
        if (!added && std::abs(it->second - value) > 1.0e-12 * std::max(std::abs(it->second), std::abs(value))) {
          throw std::runtime_error(std::string("lifecycle: patches disagree on ") + field + " " + key.second);
        }
      });
    };
    lane(0, "face.flux_x", faces.face_flux_x_comoving, offset_x);
    lane(1, "face.flux_y", faces.face_flux_y_comoving, offset_y);
    lane(2, "face.flux_z", faces.face_flux_z_comoving, offset_z);
  }
}

void recordRadiation(const co::SimulationState& state, Writer& out) {
  const auto& radiation = state.radiation;
  if (radiation.empty() && !radiation.initialized()) return;
  out.run("radiation.contract", radiation.contract);
  out.run("radiation.spectral_profile", radiation.spectral_profile);
  out.run("radiation.spectral_definition_sha256", radiation.spectral_definition_sha256);
  out.run("radiation.group_count", radiation.group_count);
  for (std::size_t g = 0; g < radiation.group_edges_ev.size(); ++g) {
    out.run("radiation.group_edge_ev", radiation.group_edges_ev[g], std::to_string(g));
  }
  out.run("radiation.c_hat_over_c", radiation.c_hat_over_c);
  out.run("radiation.scale_factor", radiation.scale_factor);
  out.run("radiation.speed_of_light_code", radiation.speed_of_light_code);
  for (const co::RadiationPatchRecord& patch : radiation.patches) {
    const auto& [patch_id, generation, level, nx, ny, nz, ox, oy, oz, dx, dy, dz, offset] = patch;
    const std::string prefix = "L" + std::to_string(level) + ",";
    const std::string name = prefix + point(ox, oy, oz);
    out.value("radiation_patch.patch_id", name, patch_id);
    out.value("radiation_patch.geometry_generation", name, generation);
    const std::size_t cells = static_cast<std::size_t>(nx) * ny * nz;
    for (std::uint32_t g = 0; g < radiation.group_count; ++g) {
      forEachPlace({ox, oy, oz}, {dx, dy, dz}, {nx, ny, nz}, -1, [&](std::size_t cell, const std::string& at) {
        const std::size_t i = offset + static_cast<std::size_t>(g) * cells + cell;
        const std::string where = prefix + at + "#" + std::to_string(g);
        out.value("radiation.energy_density", where, radiation.energy_density_comoving[i]);
        out.value("radiation.flux_x", where, radiation.flux_x_comoving[i]);
        out.value("radiation.flux_y", where, radiation.flux_y_comoving[i]);
        out.value("radiation.flux_z", where, radiation.flux_z_comoving[i]);
      });
    }
    if (!radiation.species_remainder_mass_code.empty()) {
      constexpr std::size_t k = co::RadiationMomentSoa::k_species_remainder_count;
      const std::size_t base = radiation.speciesRemainderOffset(patch);
      forEachPlace({ox, oy, oz}, {dx, dy, dz}, {nx, ny, nz}, -1, [&](std::size_t cell, const std::string& at) {
        for (std::size_t s = 0; s < k; ++s) {
          out.value("radiation.species_remainder", prefix + at + "#" + std::to_string(s),
                    radiation.species_remainder_mass_code[base + cell * k + s]);
        }
      });
    }
  }
}

void recordSources(const co::SimulationState& state, Writer& out) {
  const auto particle = [&](std::uint32_t row) { return std::to_string(state.particle_sidecar.particle_id[row]); };
  const auto cell = [&](std::uint32_t row) {
    return row < state.cells.size() ? cellPoint(state, row) : std::string("none");
  };
  {
    const auto& [index, formation_a, birth_mass, metallicity, birth_key, parent_cell, birth_tick, birth_ordinal, age,
                 returned_mass, returned_metals, synthesized, feedback, carry_mass, carry_metals, carry_energy,
                 carry_momentum, deposited_mass, deposited_metals, deposited_energy, channel_mass, channel_metals,
                 channel_energy] = state.star_particles;
    const std::size_t rows = state.star_particles.size();
    const auto at = [&](std::size_t s) { return particle(index[s]); };
    out.lane("star.formation_scale_factor", formation_a, rows, at);
    out.lane("star.birth_mass", birth_mass, rows, at);
    out.lane("star.metallicity", metallicity, rows, at);
    out.lane("star.birth_key", birth_key, rows, at);
    out.lane("star.parent_gas_cell_id", parent_cell, rows, at);
    out.lane("star.birth_tick", birth_tick, rows, at);
    out.lane("star.birth_ordinal", birth_ordinal, rows, at);
    out.lane("star.age_years", age, rows, at);
    out.lane("star.returned_mass", returned_mass, rows, at);
    out.lane("star.returned_metals", returned_metals, rows, at);
    out.lane("star.synthesized_metals", synthesized, rows, at);
    out.lane("star.feedback_energy", feedback, rows, at);
    out.lane("star.carry_mass", carry_mass, rows, at);
    out.lane("star.carry_metals", carry_metals, rows, at);
    out.lane("star.carry_energy", carry_energy, rows, at);
    out.lane("star.carry_momentum", carry_momentum, rows, at);
    out.lane("star.deposited_mass", deposited_mass, rows, at);
    out.lane("star.deposited_metals", deposited_metals, rows, at);
    out.lane("star.deposited_energy", deposited_energy, rows, at);
    for (std::size_t c = 0; c < 3U; ++c) {
      const std::string channel = "_channel" + std::to_string(c);
      out.lane("star.returned_mass" + channel, channel_mass[c], rows, at);
      out.lane("star.returned_metals" + channel, channel_metals[c], rows, at);
      out.lane("star.feedback_energy" + channel, channel_energy[c], rows, at);
    }
  }
  {
    const auto& [index, host, mass, rate, feedback, eddington, accreted, cumulative_feedback, active, total] =
        state.black_holes;
    for (std::size_t b = 0; b < state.black_holes.size(); ++b) {
      const std::string at = particle(index[b]);
      out.value("bh.host_cell", at, cell(host[b]));
      out.value("bh.subgrid_mass", at, mass[b]);
      out.value("bh.accretion_rate", at, rate[b]);
      out.value("bh.feedback_energy", at, feedback[b]);
      out.value("bh.eddington_ratio", at, eddington[b]);
      out.value("bh.accreted_mass", at, accreted[b]);
      out.value("bh.cumulative_feedback_energy", at, cumulative_feedback[b]);
      out.value("bh.duty_active_time", at, active[b]);
      out.value("bh.duty_total_time", at, total[b]);
    }
  }
  {
    const auto& [index, parent, injected, host, fraction, host_mass, exchanged] = state.tracers;
    for (std::size_t t = 0; t < state.tracers.size(); ++t) {
      const std::string at = particle(index[t]);
      out.value("tracer.parent_particle_id", at, parent[t]);
      out.value("tracer.injection_step", at, injected[t]);
      out.value("tracer.host_cell", at, cell(host[t]));
      out.value("tracer.mass_fraction_of_host", at, fraction[t]);
      out.value("tracer.last_host_mass", at, host_mass[t]);
      out.value("tracer.exchanged_mass", at, exchanged[t]);
    }
  }
}

void recordSynchronization(const co::SimulationState& state, Writer& out) {
  std::map<std::uint64_t, std::size_t> row_of_cell;
  for (std::size_t row = 0; row < state.cells.size(); ++row) row_of_cell.emplace(state.gas_cells.gas_cell_id[row], row);
  const auto cell = [&](std::uint64_t id) {
    const auto found = row_of_cell.find(id);
    return found == row_of_cell.end() ? "id" + std::to_string(id) : cellPoint(state, found->second);
  };
  for (const co::PendingFluxRegisterRecord& r : state.pending_flux_registers.records()) {
    const auto& [key, patch, gas_cell, cell_index, level, axis, orientation, area, coarse_area, fine_area, start, end,
                 coarse_dt, expected, completed, coverage, coarse_faces, fine_faces, identity_generation,
                 geometry_generation, cm, cpx, cpy, cpz, ce, cz, fm, fpx, fpy, fpz, fe, fz] = r;
    char when[40];
    std::snprintf(when, sizeof(when), "%.12g", start);
    const std::string at = cell(gas_cell) + "/" + std::to_string(level) + "," + std::to_string(axis) + "," +
        std::to_string(orientation) + "," + when;
    out.value("flux_register.register_key", at, key);
    out.value("flux_register.coarse_patch_id", at, patch);
    out.value("flux_register.coarse_gas_cell_id", at, gas_cell);
    out.value("flux_register.coarse_cell_index", at, cell_index);
    out.value("flux_register.expected_area", at, area);
    out.value("flux_register.coarse_area", at, coarse_area);
    out.value("flux_register.fine_area", at, fine_area);
    out.value("flux_register.interval_end", at, end);
    out.value("flux_register.coarse_dt", at, coarse_dt);
    out.value("flux_register.expected_substeps", at, expected);
    out.value("flux_register.completed_substeps", at, completed);
    out.value("flux_register.coverage_mask", at, coverage);
    out.value("flux_register.coarse_faces", at, coarse_faces);
    out.value("flux_register.fine_faces", at, fine_faces);
    out.value("flux_register.identity_generation", at, identity_generation);
    out.value("flux_register.geometry_generation", at, geometry_generation);
    const std::array<double, 12> fluxes{cm, cpx, cpy, cpz, ce, cz, fm, fpx, fpy, fpz, fe, fz};
    for (std::size_t i = 0; i < fluxes.size(); ++i) {
      out.value("flux_register.flux_" + std::to_string(i), at, fluxes[i]);
    }
  }
  for (const co::AmrTemporalBoundaryHistoryRecord& r : state.amr_temporal_boundary_history.records()) {
    const auto& [patch, level, fingerprint, identity_generation, start, end, end_valid, cells] = r;
    char when[40];
    std::snprintf(when, sizeof(when), "%.12g", start);
    for (const co::AmrTemporalBoundaryHistoryCellRecord& c : cells) {
      const auto& [gas_cell, local, sm, spx, spy, spz, se, sz, em, epx, epy, epz, ee, ez, si, ei] = c;
      const std::string at = cell(gas_cell) + "/" + std::to_string(level) + "," + when;
      out.value("temporal.patch_id", at, patch);
      out.value("temporal.geometry_fingerprint", at, fingerprint);
      out.value("temporal.identity_generation", at, identity_generation);
      out.value("temporal.interval_end", at, end);
      out.value("temporal.end_valid", at, end_valid);
      out.value("temporal.patch_local_cell", at, local);
      const std::array<double, 14> values{sm, spx, spy, spz, se, sz, em, epx, epy, epz, ee, ez, si, ei};
      for (std::size_t i = 0; i < values.size(); ++i) out.value("temporal.value_" + std::to_string(i), at, values[i]);
    }
  }
}

void recordSidecars(const co::SimulationState& state, bool composition_recorded, Writer& out) {
  for (const co::ModuleSidecarBlock* block : state.sidecars.blocksSortedByName()) {
    const std::string name = "sidecar." + block->module_name;
    // The composition block is a per-rank image of the lanes, which are
    // recorded cell by cell instead; restoring it refuses an unknown schema.
    if (composition_recorded && block->module_name == physics::k_gas_composition_module) continue;
    out.run(name + ".schema_version", block->schema_version);
    if (block->isParticleIndexed()) {
      for (std::size_t row = 0; row < block->rowCount(); ++row) {
        const auto bytes = block->rowPayload(row);
        out.exact(name + ".row", std::to_string(block->particle_id_by_row[row]),
                  digest(std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size())));
      }
      continue;
    }
    // The configuration hash line names the run, not its state.
    std::istringstream lines(
        std::string(reinterpret_cast<const char*>(block->payload.data()), block->payload.size()));
    std::string kept;
    for (std::string line; std::getline(lines, line);) {
      if (!line.starts_with("configuration_hash=")) kept += line + "\n";
    }
    out.exact(name, out.mine(), digest(kept));
  }
}

}  // namespace

void recordMagneticFaces(const co::SimulationState& state, int rank, Record& record) {
  Writer out{record, rank};
  recordMagnetic(state, out);
}

void recordState(const co::SimulationState& state, int rank, const co::GasCompositionSidecar* composition,
                 Record& record) {
  Writer out{record, rank};
  recordParticles(state, out);
  recordCells(state, composition, out);
  recordPatches(state, out);
  recordMagnetic(state, out);
  recordRadiation(state, out);
  recordSources(state, out);
  recordSynchronization(state, out);
  recordSidecars(state, composition != nullptr, out);
  // Species counts add up over ranks, so they are compared as totals.
  for (std::size_t species = 0; species < state.species.count_by_species.size(); ++species) {
    const std::string field = "species.count_" + std::to_string(species);
    out.record[Key{field, "total"}] = static_cast<double>(state.species.count_by_species[species]);
    out.record[Key{k_exact_marker, field}] = 1.0;
  }
  const auto& [schema_version, run_name, config_hash, config_hash_hex, step_index, scale_factor, snapshot_stem,
               restart_stem] = state.metadata;
  out.run("metadata.schema_version", schema_version);
  out.run("metadata.run_name", run_name);
  out.run("metadata.config_hash", config_hash);
  out.run("metadata.config_hash_hex", config_hash_hex);
  out.run("metadata.step_index", step_index);
  out.run("metadata.scale_factor", scale_factor);
  out.run("metadata.snapshot_stem", snapshot_stem);
  out.run("metadata.restart_stem", restart_stem);
}

void recordCheckpoint(const io::RestartReadResult& checkpoint, int rank, Record& record) {
  Writer out{record, rank};
  const co::SimulationState& state = checkpoint.state;
  const auto particle = [&](std::size_t row) { return std::to_string(state.particle_sidecar.particle_id[row]); };
  std::map<std::uint64_t, std::size_t> row_of_cell;
  for (std::size_t row = 0; row < state.cells.size(); ++row) row_of_cell.emplace(state.gas_cells.gas_cell_id[row], row);
  const auto cell = [&](std::uint64_t id) {
    const auto found = row_of_cell.find(id);
    if (found == row_of_cell.end()) throw std::runtime_error("lifecycle: checkpoint entry for an unknown gas cell");
    return cellPoint(state, found->second);
  };
  {
    const auto& [time, a, redshift, hubble, si_per_code, dt, drift, first_kick, second_kick, first_drag, second_drag,
                 boundary, last_boundary, inside, restart_safe, step, scheme, time_bins, pm_sync, pm_refresh,
                 pm_valid, pm_generation] = checkpoint.integrator_state;
    out.run("integrator.time", time);
    out.run("integrator.scale_factor", a);
    out.run("integrator.redshift", redshift);
    out.run("integrator.hubble_rate", hubble);
    out.run("integrator.time_si_per_code", si_per_code);
    out.run("integrator.dt", dt);
    out.run("integrator.drift_factor", drift);
    out.run("integrator.first_kick_factor", first_kick);
    out.run("integrator.second_kick_factor", second_kick);
    out.run("integrator.first_hubble_drag", first_drag);
    out.run("integrator.second_hubble_drag", second_drag);
    out.run("integrator.boundary", boundary);
    out.run("integrator.last_boundary", last_boundary);
    out.run("integrator.inside_kdk", inside);
    out.run("integrator.restart_safe", restart_safe);
    out.run("integrator.step_index", step);
    out.run("integrator.scheme", scheme);
    out.run("integrator.hierarchical", time_bins.hierarchical_enabled);
    out.run("integrator.active_bin", time_bins.active_bin);
    out.run("integrator.max_bin", time_bins.max_bin);
    out.run("integrator.pm_refresh", pm_refresh);
    out.run("integrator.pm_field_valid", pm_valid);
    out.run("integrator.pm_source_generation", pm_generation);
    const auto [cadence, opportunity, last_opportunity, version, last_step, last_a, pending, pending_opportunity,
                pending_version] = pm_sync.exportPersistentState();
    out.run("pm_sync.cadence", cadence);
    out.run("pm_sync.opportunity", opportunity);
    out.run("pm_sync.last_opportunity", last_opportunity);
    out.run("pm_sync.field_version", version);
    out.run("pm_sync.last_step", last_step);
    out.run("pm_sync.last_scale_factor", last_a);
    out.run("pm_sync.refresh_pending", pending);
    out.run("pm_sync.pending_opportunity", pending_opportunity);
    out.run("pm_sync.pending_version", pending_version);
  }
  const auto scheduler = [&](const std::string& group, const co::TimeBinPersistentState& bins, const auto& entity) {
    const auto& [tick, max_bin, bin, next, active, pending] = bins;
    out.run(group + ".current_tick", tick);
    out.run(group + ".max_bin", max_bin);
    for (std::size_t i = 0; i < bin.size(); ++i) {
      const std::string at = entity(i);
      out.value(group + ".bin", at, bin[i]);
      out.value(group + ".next_activation_tick", at, next.at(i));
      out.value(group + ".active", at, active.at(i));
      out.value(group + ".pending_bin", at, pending.at(i));
    }
  };
  scheduler("scheduler", checkpoint.scheduler_state, [&](std::size_t i) {
    return checkpoint.scheduler_state.bin_index.size() == state.particles.size() ? particle(i)
                                                                                 : out.mine(std::to_string(i));
  });
  scheduler("cell_scheduler", checkpoint.gas_cell_scheduler_state, [&](std::size_t i) {
    return i < checkpoint.gas_cell_scheduler_ids.size() ? cell(checkpoint.gas_cell_scheduler_ids[i])
                                                        : out.mine(std::to_string(i));
  });
  {
    const auto& [valid, particle_id, cell_id, pax, pay, paz, cax, cay, caz, hierarchical, hierarchical_version, tx,
                 ty, tz, mx, my, mz, nearest] = checkpoint.gravity_force_cache;
    out.run("force.valid", valid);
    for (std::size_t i = 0; i < pax.size(); ++i) {
      const std::string at = std::to_string(particle_id.at(i));
      out.value("force.particle_x", at, pax[i]);
      out.value("force.particle_y", at, pay.at(i));
      out.value("force.particle_z", at, paz.at(i));
    }
    for (std::size_t i = 0; i < cax.size(); ++i) {
      const std::string at = cell(cell_id.at(i));
      out.value("force.cell_x", at, cax[i]);
      out.value("force.cell_y", at, cay.at(i));
      out.value("force.cell_z", at, caz.at(i));
    }
    out.run("force.hierarchical_valid", hierarchical);
    out.run("force.hierarchical_pm_version", hierarchical_version);
    const std::array<const std::vector<double>*, 7> lanes{&tx, &ty, &tz, &mx, &my, &mz, &nearest};
    for (std::size_t l = 0; l < lanes.size(); ++l) {
      for (std::size_t i = 0; i < lanes[l]->size(); ++i) {
        out.value("force.hierarchical_" + std::to_string(l),
                  i < particle_id.size() ? std::to_string(particle_id[i]) : out.mine(std::to_string(i)),
                  (*lanes[l])[i]);
      }
    }
  }
  {
    const auto& [enabled, restarts, snapshot_due, checkpoint_due, last_step, interval, next_step, interval_time,
                 next_time, snapshot_stem, restart_stem] = checkpoint.output_cadence_state;
    out.run("output_cadence.enabled", enabled);
    out.run("output_cadence.write_restarts", restarts);
    out.run("output_cadence.snapshot_due", snapshot_due);
    out.run("output_cadence.checkpoint_due", checkpoint_due);
    out.run("output_cadence.last_step", last_step);
    out.run("output_cadence.interval_steps", interval);
    out.run("output_cadence.next_step", next_step);
    out.run("output_cadence.interval_time", interval_time);
    out.run("output_cadence.next_time", next_time);
    out.run("output_cadence.snapshot_stem", snapshot_stem);
    out.run("output_cadence.restart_stem", restart_stem);
  }
  for (const io::StochasticModulePersistentState& module : checkpoint.stochastic_state.modules) {
    const auto& [name, schema, policy, seed, offset, last_step, deterministic] = module;
    out.run("stochastic." + name + ".schema_version", schema);
    out.run("stochastic." + name + ".rng_policy", policy);
    out.run("stochastic." + name + ".seed", seed);
    out.run("stochastic." + name + ".rank_offset", offset);
    out.run("stochastic." + name + ".last_step", last_step);
    out.run("stochastic." + name + ".deterministic", deterministic);
  }
  {
    const auto& gravity = checkpoint.distributed_gravity_state;
    out.run("gravity_state.schema_version", gravity.schema_version);
    out.run("gravity_state.decomposition_epoch", gravity.decomposition_epoch);
    out.run("gravity_state.world_size", gravity.world_size);
    out.run("gravity_state.pm_grid_nx", gravity.pm_grid_nx);
    out.run("gravity_state.pm_grid_ny", gravity.pm_grid_ny);
    out.run("gravity_state.pm_grid_nz", gravity.pm_grid_nz);
    out.run("gravity_state.pm_decomposition", gravity.pm_decomposition_mode);
    out.run("gravity_state.kick_opportunity", gravity.gravity_kick_opportunity);
    out.run("gravity_state.cadence_steps", gravity.pm_update_cadence_steps);
    out.run("gravity_state.field_version", gravity.long_range_field_version);
    out.run("gravity_state.last_refresh_opportunity", gravity.last_long_range_refresh_opportunity);
    out.run("gravity_state.built_step", gravity.long_range_field_built_step_index);
    out.run("gravity_state.built_scale_factor", gravity.long_range_field_built_scale_factor);
    out.run("gravity_state.restart_policy", gravity.long_range_restart_policy);
    for (std::size_t i = 0; i < gravity.owning_rank_by_item.size(); ++i) {
      out.value("gravity_state.owning_rank_by_item",
                gravity.owning_rank_by_item.size() == state.particles.size() ? particle(i)
                                                                             : out.mine(std::to_string(i)),
                gravity.owning_rank_by_item[i]);
    }
    for (std::size_t r = 0; r < gravity.pm_slab_begin_x_by_rank.size(); ++r) {
      out.run("gravity_state.slab_begin", gravity.pm_slab_begin_x_by_rank[r], std::to_string(r));
      out.run("gravity_state.slab_end", gravity.pm_slab_end_x_by_rank.at(r), std::to_string(r));
    }
  }
}

void mergeInto(const Record& from, Record& into) {
  for (const auto& [key, value] : from) {
    const auto [it, added] = into.emplace(key, value);
    if (added || key.first == k_exact_marker) continue;
    if (key.first.starts_with("species.count_")) {
      it->second += value;
      continue;
    }
    const bool shared_face = key.first.starts_with("face.") &&
        std::abs(it->second - value) <= 1.0e-12 * std::max(std::abs(it->second), std::abs(value));
    if (!shared_face) {
      throw std::runtime_error("lifecycle: two ranks hold " + key.first + " " + key.second);
    }
  }
}

void collapseRankValues(int world_size, Record& record) {
  // {field, sub-entity} -> the values of the ranks that hold it.
  std::map<Key, std::vector<std::pair<Key, double>>> groups;
  for (const auto& [key, value] : record) {
    if (key.first == k_exact_marker || !key.second.starts_with("rank")) continue;
    const auto bar = key.second.find('|');
    const std::string sub = bar == std::string::npos ? "" : key.second.substr(bar + 1U);
    groups[Key{key.first, sub}].push_back({key, value});
  }
  for (const auto& [group, values] : groups) {
    const bool same = values.size() == static_cast<std::size_t>(world_size) &&
        std::all_of(values.begin(), values.end(), [&](const auto& v) { return v.second == values.front().second; });
    if (!same) continue;
    for (const auto& value : values) record.erase(value.first);
    record[Key{group.first, group.second.empty() ? "all" : "all|" + group.second}] = values.front().second;
  }
}

}  // namespace cosmosim::test_support::lifecycle

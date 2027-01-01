#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "cosmosim/core/memory_governor.hpp"
#include "cosmosim/core/memory_accounting.hpp"
#include "cosmosim/hydro/hydro_core_solver.hpp"
#include "cosmosim/workflows/gravity_runtime.hpp"

namespace cosmosim::workflows::internal {

// Gravity work on gas from the mass flux of the gas update (Springel 2010,
// arXiv:0901.4107, eq. 94), for numerics.gas_gravity_work = mass_flux.
//
// Over one global step a cell gains W = g . D / a, with g the mean of the
// opening and closing accelerations and D = sum over faces of
// (mass out) * (x_face - x_cell). The two half kicks already changed the
// kinetic energy by dK, so the internal energy takes W - dK. Both cells of a
// face receive the same moment, so the total work equals the change of the
// potential energy of the moved mass.
//
// Transient: opened at the first half kick, consumed at the end of the hydro
// stage (before any regrid renumbers the rows). Nothing is restart state.
class GasGravityWorkLedger final : public hydro::HydroFaceMassFluxSink {
 public:
  // Another sink that must see the same face transfers (composition).
  void setForward(hydro::HydroFaceMassFluxSink* forward) noexcept { m_forward = forward; }

  void open(std::size_t cell_count, core::MemoryGovernor* governor,
            const GravityAccelerationProvider* gravity) {
    m_gravity = gravity;
    if (governor != nullptr && cell_count > m_cells.capacity()) {
      m_reservation = {};
      m_reservation = governor->reserve(
          core::MemoryClass::kPhaseResident,
          core::checkedMemoryBytesMultiply(cell_count, sizeof(Cell), "gas gravity work ledger"),
          "hydro.gas_gravity_work");
    }
    m_cells.assign(cell_count, Cell{});
    m_open = true;
  }
  void close() noexcept { m_open = false; }
  [[nodiscard]] bool isOpen(std::size_t cell_count) const noexcept { return m_open && m_cells.size() == cell_count; }

  // Opening half kick: acceleration used and the kinetic energy it added.
  void recordOpeningKick(std::size_t row, const std::array<double, 3>& accel, double kinetic_change) {
    Cell& cell = m_cells.at(row);
    cell.accel = accel;
    cell.opening_kinetic_change = kinetic_change;
  }

  [[nodiscard]] const GravityAccelerationProvider& gravity() const {
    if (m_gravity == nullptr) throw std::logic_error("gas gravity work: no gravity provider");
    return *m_gravity;
  }

  struct Closing {
    std::array<double, 3> moment;
    std::array<double, 3> opening_accel;
    double opening_kinetic_change;
  };
  [[nodiscard]] Closing cell(std::size_t row) const {
    const Cell& c = m_cells.at(row);
    return {c.moment, c.accel, c.opening_kinetic_change};
  }

  void beginAdvance(const hydro::HydroPatchGeometry& geometry,
                    std::span<const std::uint32_t> dense_row_by_real_cell,
                    std::span<const std::uint64_t> ghost_origin_gas_cell_id_by_slot) override {
    m_geometry = &geometry;
    m_dense_rows = dense_row_by_real_cell;
    if (m_forward != nullptr) {
      m_forward->beginAdvance(geometry, dense_row_by_real_cell, ghost_origin_gas_cell_id_by_slot);
    }
  }
  void endAdvance() noexcept override {
    m_geometry = nullptr;
    m_dense_rows = {};
    if (m_forward != nullptr) m_forward->endAdvance();
  }
  void reserveFaceRecords(std::size_t maximum_new_records, core::MemoryGovernor* governor) override {
    if (m_forward != nullptr) m_forward->reserveFaceRecords(maximum_new_records, governor);
  }
  void recordFaceMassTransfer(std::size_t face_index, std::size_t owner_cell,
                              std::size_t neighbor_cell, double mass_transfer_code) override {
    if (m_forward != nullptr) {
      m_forward->recordFaceMassTransfer(face_index, owner_cell, neighbor_cell, mass_transfer_code);
    }
    if (!m_open) return;
    if (m_geometry == nullptr || face_index >= m_geometry->faces.size()) {
      throw std::logic_error("gas gravity work: face transfer outside an advance");
    }
    const hydro::HydroFace& face = m_geometry->faces[face_index];
    const std::array<double, 3> normal{face.normal_x, face.normal_y, face.normal_z};
    const std::array<double, 3> width{m_geometry->cell_width_x_comoving,
                                      m_geometry->cell_width_y_comoving,
                                      m_geometry->cell_width_z_comoving};
    for (const std::size_t solver_cell : {owner_cell, neighbor_cell}) {
      if (solver_cell >= m_dense_rows.size() || m_dense_rows[solver_cell] >= m_cells.size()) continue;
      // Owner: mass out along +n to x = +n w/2. Neighbour: mass in from
      // x = -n w/2. Both give the same moment.
      for (std::size_t axis = 0; axis < 3U; ++axis) {
        m_cells[m_dense_rows[solver_cell]].moment[axis] += 0.5 * width[axis] * normal[axis] * mass_transfer_code;
      }
    }
  }
  void recordRefluxMassTransfer(std::size_t row, std::size_t axis, bool upper_face,
                                double extra_mass_out_code, double cell_width_comoving) override {
    if (m_open && row < m_cells.size()) {
      m_cells[row].moment.at(axis) += (upper_face ? 0.5 : -0.5) * cell_width_comoving * extra_mass_out_code;
    }
  }

 private:
  struct Cell {
    std::array<double, 3> accel{};
    std::array<double, 3> moment{};
    double opening_kinetic_change = 0.0;
  };
  std::vector<Cell> m_cells;
  core::MemoryReservation m_reservation;
  hydro::HydroFaceMassFluxSink* m_forward = nullptr;
  const GravityAccelerationProvider* m_gravity = nullptr;
  const hydro::HydroPatchGeometry* m_geometry = nullptr;
  std::span<const std::uint32_t> m_dense_rows{};
  bool m_open = false;
};

}  // namespace cosmosim::workflows::internal

#include "lifecycle_snapshot.hpp"

#include <hdf5.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "cosmosim/io/mhd_restart_state.hpp"
#include "cosmosim/physics/baryon_composition.hpp"

namespace cosmosim::test_support::lifecycle {
namespace {

namespace co = cosmosim::core;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("lifecycle: snapshot: " + what);
}

// Datasets whose values the snapshot reader puts into its state.
const std::set<std::string> k_loaded_by_reader{
    "Coordinates", "Velocities", "Masses", "ParticleIDs", "GravitySofteningComoving",
    "GravitySofteningOverrideMask", "CHUI_NeutrinoDensityContrast", "InternalEnergy", "Density", "Pressure",
    "CHUI_TemperatureCode", "CHUI_SoundSpeedCode", "Metallicity", "GasCellIDs", "ParentParticleIDs",
    "HasParentParticle", "StellarFormationTime", "BirthMass", "StarFormationBirthKey", "ParentGasCellID",
    "BirthIntegrationTick", "BirthOrdinal", "CHUI_StellarAgeYearsLast", "CHUI_StellarReturnedMassCumulative",
    "CHUI_StellarReturnedMetalsCumulative", "CHUI_StellarNewlySynthesizedMetalsCumulative",
    "CHUI_StellarFeedbackEnergyCumulativeErg", "CHUI_StellarDepositedMassCumulative",
    "CHUI_StellarDepositedMetalsCumulative", "CHUI_StellarDepositedFeedbackEnergyCumulativeErg",
    "TracerParentParticleID", "TracerInjectionStep", "TracerHostCellIndex", "TracerMassFractionOfHost",
    "TracerLastHostMassCode", "TracerCumulativeExchangedMassCode", "CHUI_BHSubgridMass",
    "CHUI_BHAccretionRateMsunPerYr", "CHUI_BHFeedbackEnergyCode", "CHUI_BHEddingtonRatio",
    "CHUI_BHCumulativeAccretedMass", "CHUI_BHCumulativeFeedbackEnergyCode", "CHUI_BHDutyCycleActiveTimeCode",
    "CHUI_BHDutyCycleTotalTimeCode", "CHUI_BHHostCellIndex"};

struct Column {
  std::vector<double> values;
  std::size_t rows = 0;
  std::size_t width = 1;
};

Column readColumn(hid_t file, const std::string& path) {
  const hid_t dataset = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
  require(dataset >= 0, "cannot open " + path);
  const hid_t space = H5Dget_space(dataset);
  std::array<hsize_t, 2> extent{1, 1};
  const int rank = H5Sget_simple_extent_ndims(space);
  require(rank == 1 || rank == 2, "unexpected rank of " + path);
  H5Sget_simple_extent_dims(space, extent.data(), nullptr);
  Column column;
  column.rows = static_cast<std::size_t>(extent[0]);
  column.width = rank == 2 ? static_cast<std::size_t>(extent[1]) : 1U;
  column.values.resize(column.rows * column.width);
  const bool ok = column.values.empty() ||
      H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, column.values.data()) >= 0;
  H5Sclose(space);
  H5Dclose(dataset);
  require(ok, "cannot read " + path);
  return column;
}

herr_t collect(hid_t group, const char* name, const H5L_info_t* /*info*/, void* data) {
  const hid_t object = H5Oopen(group, name, H5P_DEFAULT);
  if (object < 0) return -1;
  if (H5Iget_type(object) == H5I_DATASET) static_cast<std::vector<std::string>*>(data)->push_back(name);
  H5Oclose(object);
  return 0;
}

// The composition lanes a dataset holds, as mass fractions, or its row value.
bool compositionValues(const co::GasCompositionSidecar& sidecar, const std::string& name, std::size_t row,
                       std::vector<double>& out) {
  const co::GasCompositionLayoutDescriptor& layout = sidecar.descriptor();
  const double gas = physics::compositionGasMass(sidecar, row);
  const auto fractions = [&](std::uint32_t begin, std::uint32_t count) {
    for (std::uint32_t l = 0; l < count; ++l) out.push_back(gas > 0.0 ? sidecar.value(begin + l, row) / gas : 0.0);
  };
  if (name == "CHUI_ElementMassFractions") fractions(layout.element_lane_begin, layout.element_lane_count);
  else if (name == "CHUI_SpeciesMassFractions") fractions(layout.species_lane_begin, layout.species_lane_count);
  else if (name == "CHUI_DustMassFractions") fractions(layout.dust_lane_begin, layout.dust_lane_count);
  else if (name == "CHUI_IonStageMassFractions") fractions(layout.ion_lane_begin, layout.ion_lane_count);
  else if (name == "CHUI_SgsSpecificEnergy") fractions(layout.sgs_energy_lane, 1U);
  // A checkpoint does not store mu (it is derived), so a restored state has
  // none: the dataset then needs naming.
  else if (name == "CHUI_MeanMolecularWeight") {
    if (std::isnan(sidecar.mean_molecular_weight[row])) return false;
    out.push_back(sidecar.mean_molecular_weight[row]);
  }
  else if (name == "CHUI_ChemistryModelDwellYears") out.push_back(sidecar.model_dwell_years[row]);
  else if (name == "CHUI_IsmRegimeDwellYears") out.push_back(sidecar.ism_regime_dwell_years[row]);
  else if (name == "CHUI_ChemistryModelTag") out.push_back(sidecar.chemistry_model_tag[row]);
  else if (name == "CHUI_IsmRegimeTag") out.push_back(sidecar.ism_regime_tag[row]);
  else if (name == "CHUI_DetailedChemistryStateMaterialized") out.push_back(sidecar.hasExplicitSparseRow(row));
  else if (name == "CHUI_ChemistryLastTemperatureK") out.push_back(sidecar.chemistry_last_temperature_k[row]);
  else if (name == "CHUI_ChemistryLastCoolingTimeSeconds")
    out.push_back(sidecar.chemistry_last_cooling_time_seconds[row]);
  else if (name == "CHUI_ChemistryLastErrorEstimate") out.push_back(sidecar.chemistry_last_error_estimate[row]);
  else if (name == "CHUI_ChemistryLastElementFractionResidual")
    out.push_back(sidecar.chemistry_last_element_fraction_residual[row]);
  else if (name == "CHUI_ChemistryLastChargeResidual") out.push_back(sidecar.chemistry_last_charge_residual[row]);
  else if (name == "CHUI_ChemistryCumulativeRadiativeLossErg")
    out.push_back(sidecar.chemistry_cumulative_radiative_loss_erg[row]);
  else if (name == "CHUI_ChemistryCumulativeHeatingGainErg")
    out.push_back(sidecar.chemistry_cumulative_heating_gain_erg[row]);
  else return false;
  return true;
}

bool isComposition(const std::string& name) {
  static const std::set<std::string> names{
      "CHUI_ElementMassFractions", "CHUI_SpeciesMassFractions", "CHUI_DustMassFractions",
      "CHUI_IonStageMassFractions", "CHUI_SgsSpecificEnergy", "CHUI_MeanMolecularWeight",
      "CHUI_ChemistryModelDwellYears", "CHUI_IsmRegimeDwellYears", "CHUI_ChemistryModelTag", "CHUI_IsmRegimeTag",
      "CHUI_DetailedChemistryStateMaterialized", "CHUI_ChemistryLastTemperatureK",
      "CHUI_ChemistryLastCoolingTimeSeconds", "CHUI_ChemistryLastErrorEstimate",
      "CHUI_ChemistryLastElementFractionResidual", "CHUI_ChemistryLastChargeResidual",
      "CHUI_ChemistryCumulativeRadiativeLossErg", "CHUI_ChemistryCumulativeHeatingGainErg"};
  return names.contains(name);
}

}  // namespace

void recordSnapshotDatasets(const std::vector<std::filesystem::path>& members, const co::SimulationState& state,
                            const co::GasCompositionSidecar* composition, double scale_factor, Record& expected,
                            Record& from_files) {
  require(!members.empty(), "no snapshot file");
  // This rank's side of the datasets read here.
  std::set<std::string> read_here;
  for (const std::filesystem::path& member : members) {
    const hid_t file = H5Fopen(member.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    require(file >= 0, "cannot open " + member.string());
    std::vector<std::string> datasets;
    require(H5Lvisit(file, H5_INDEX_NAME, H5_ITER_NATIVE, collect, &datasets) >= 0, "cannot list " + member.string());
    std::map<std::uint64_t, std::string> place_of_cell;
    for (const std::string& path : datasets) {
      const auto slash = path.find('/');
      const std::string group = path.substr(0U, slash);
      const std::string name = path.substr(path.rfind('/') + 1U);
      const bool part = group.starts_with("PartType") && path.find('/', slash + 1U) == std::string::npos;
      if (part && k_loaded_by_reader.contains(name)) continue;
      if (path.starts_with("MHD/FaceFlux/")) continue;  // read as a whole below
      const std::string field = "dataset:" + path;
      if (group == "PartType0" && (isComposition(name) || name == "OwningPatchIDs")) {
        const Column ids = readColumn(file, "PartType0/ParticleIDs");
        const Column column = readColumn(file, path);
        require(column.rows == ids.rows, "row count of " + path);
        std::map<std::uint64_t, std::size_t> row_of_cell;
        for (std::size_t row = 0; row < state.cells.size(); ++row) {
          row_of_cell.emplace(state.gas_cells.gas_cell_id[row], row);
        }
        for (std::size_t i = 0; i < column.rows; ++i) {
          const auto id = static_cast<std::uint64_t>(ids.values[i]);
          for (std::size_t c = 0; c < column.width; ++c) {
            require(from_files
                        .emplace(Key{field, "id" + std::to_string(id) + "#" + std::to_string(c)},
                                 column.values[i * column.width + c])
                        .second,
                    "a gas cell appears twice in " + path);
          }
        }
        read_here.insert(path);
        continue;
      }
      const Column column = readColumn(file, path);
      from_files[Key{field, "all"}] += static_cast<double>(column.rows);
    }
    if (H5Lexists(file, "MHD", H5P_DEFAULT) > 0 && H5Lexists(file, "MHD/FaceFlux", H5P_DEFAULT) > 0) {
      co::SimulationState faces;
      const io::MhdRestartExpectation expectation{
          .reference_contract = std::string(io::k_mhd_restart_reference_contract),
          .coefficient_table_sha256 = state.magnetic_faces.coefficient_table_sha256,
          .scale_factor = scale_factor};
      faces.magnetic_faces = io::readMhdRestartGroup(static_cast<std::int64_t>(file), expectation, nullptr,
                                                     "/MHD/FaceFlux");
      Record values;
      recordMagneticFaces(faces, 0, values);
      collapseRankValues(1, values);
      for (const auto& [key, value] : values) from_files[key] = value;
    }
    H5Fclose(file);
  }
  // The state's side, keyed like the files: by gas cell ID.
  for (const std::string& path : read_here) {
    const std::string name = path.substr(path.rfind('/') + 1U);
    const std::string field = "dataset:" + path;
    for (std::size_t row = 0; row < state.cells.size(); ++row) {
      const std::string id = "id" + std::to_string(state.gas_cells.gas_cell_id[row]);
      std::vector<double> values;
      if (name == "OwningPatchIDs") {
        const auto* identity = state.gas_cell_identity.findByGasCellId(state.gas_cells.gas_cell_id[row]);
        require(identity != nullptr, "cell without identity");
        values.push_back(static_cast<double>(identity->owning_patch_id));
      } else if (composition == nullptr || !compositionValues(*composition, name, row, values)) {
        continue;  // the state does not hold it: the file's values stay extra
      }
      for (std::size_t c = 0; c < values.size(); ++c) {
        expected.emplace(Key{field, id + "#" + std::to_string(c)}, values[c]);
      }
    }
    if (name == "OwningPatchIDs") expected[Key{k_exact_marker, field}] = 1.0;
  }
  // A run with a composition must have written it.
  if (composition != nullptr && state.cells.size() > 0U &&
      !read_here.contains("PartType0/CHUI_ElementMassFractions")) {
    expected[Key{"dataset:PartType0/CHUI_ElementMassFractions", "all"}] = 1.0;
  }
}

}  // namespace cosmosim::test_support::lifecycle

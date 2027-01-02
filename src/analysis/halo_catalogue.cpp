#include "cosmosim/analysis/halo_catalogue.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

#include "cosmosim/analysis/subhalo_matching.hpp"

namespace cosmosim::analysis {
namespace {

using Vec3 = std::array<double, 3>;

class UnionFind {
 public:
  explicit UnionFind(std::size_t n) : m_parent(n) { std::iota(m_parent.begin(), m_parent.end(), 0U); }
  [[nodiscard]] std::size_t find(std::size_t i) {
    while (m_parent[i] != i) {
      m_parent[i] = m_parent[m_parent[i]];
      i = m_parent[i];
    }
    return i;
  }
  void unite(std::size_t a, std::size_t b) {
    a = find(a);
    b = find(b);
    if (a != b) m_parent[std::max(a, b)] = std::min(a, b);
  }

 private:
  std::vector<std::size_t> m_parent;
};

// Cubic periodic cell list over a set of points.
class PeriodicGrid {
 public:
  PeriodicGrid(std::span<const Vec3> points, double box, double cell) : m_points(points), m_box(box) {
    const double wanted = std::floor(box / cell);
    const double limit = std::max(1.0, std::floor(2.0 * std::cbrt(static_cast<double>(points.size()))));
    m_n = static_cast<std::int64_t>(std::clamp(wanted, 1.0, limit));
    m_width = box / static_cast<double>(m_n);
    for (std::size_t i = 0; i < points.size(); ++i) m_cells[key(cellOf(points[i]))].push_back(i);
  }

  [[nodiscard]] double distance2(const Vec3& a, const Vec3& b) const {
    double r2 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
      double d = a[k] - b[k];
      d -= m_box * std::nearbyint(d / m_box);
      r2 += d * d;
    }
    return r2;
  }

  // Calls visit(point index) for every point in the cells within `reach` cells.
  template <typename Visit>
  void around(const Vec3& point, std::int64_t reach, Visit&& visit) const {
    const auto centre = cellOf(point);
    const std::int64_t span = std::min(2 * reach + 1, m_n);
    for (std::int64_t dx = 0; dx < span; ++dx) {
      for (std::int64_t dy = 0; dy < span; ++dy) {
        for (std::int64_t dz = 0; dz < span; ++dz) {
          const auto it = m_cells.find(key({wrap(centre[0] - reach + dx), wrap(centre[1] - reach + dy),
                                            wrap(centre[2] - reach + dz)}));
          if (it == m_cells.end()) continue;
          for (const std::size_t i : it->second) visit(i);
        }
      }
    }
  }

  // Nearest point; equal distances go to the smaller index. Needs points.
  [[nodiscard]] std::size_t nearest(const Vec3& point) const {
    std::size_t best = 0;
    double best2 = std::numeric_limits<double>::infinity();
    for (std::int64_t reach = 1;; reach *= 2) {
      around(point, reach, [&](std::size_t i) {
        const double r2 = distance2(point, m_points[i]);
        if (r2 < best2 || (r2 == best2 && i < best)) {
          best2 = r2;
          best = i;
        }
      });
      // Every point closer than reach * width has been seen.
      const double seen = static_cast<double>(reach) * m_width;
      if (best2 <= seen * seen || 2 * reach + 1 >= m_n) return best;
    }
  }

  [[nodiscard]] double width() const { return m_width; }

 private:
  [[nodiscard]] std::int64_t wrap(std::int64_t c) const { return ((c % m_n) + m_n) % m_n; }
  [[nodiscard]] std::array<std::int64_t, 3> cellOf(const Vec3& p) const {
    std::array<std::int64_t, 3> c{};
    for (std::size_t k = 0; k < 3; ++k) {
      const double wrapped = p[k] - m_box * std::floor(p[k] / m_box);
      c[k] = std::min(m_n - 1, static_cast<std::int64_t>(wrapped / m_width));
    }
    return c;
  }
  [[nodiscard]] std::uint64_t key(const std::array<std::int64_t, 3>& c) const {
    return static_cast<std::uint64_t>((c[0] * m_n + c[1]) * m_n + c[2]);
  }

  std::span<const Vec3> m_points;
  double m_box = 0.0;
  double m_width = 0.0;
  std::int64_t m_n = 1;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> m_cells;
};

[[nodiscard]] bool isTracer(std::uint32_t species) {
  return species != static_cast<std::uint32_t>(SubfindSpecies::kGas);
}

[[nodiscard]] std::string escape(const std::string& value) {
  std::string out;
  for (const char c : value) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(static_cast<unsigned char>(c) < 0x20 ? ' ' : c);
  }
  return out;
}

template <typename Array>
void writeArray(std::ostream& out, const Array& values) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) out << (i == 0 ? "" : ",") << values[i];
  out << ']';
}

void publish(const std::filesystem::path& path, const auto& writer) {
  const std::filesystem::path partial = path.string() + ".partial";
  std::error_code ignored;
  try {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open halo catalogue file " + partial.string());
    writer(out);
    out.close();
    if (!out) throw std::runtime_error("cannot write halo catalogue file " + partial.string());
    std::filesystem::rename(partial, path);
  } catch (...) {
    std::filesystem::remove(partial, ignored);
    throw;
  }
}

}  // namespace

HaloSubhaloCatalogue buildHaloCatalogue(std::span<const CatalogueRecord> records, const CatalogueConfig& config) {
  const double box = config.subfind.unbinding.box_size_comoving;
  if (!(box > 0.0) || !(config.linking_length_factor > 0.0) || config.min_group_dark_matter < 1U) {
    throw std::invalid_argument("halo catalogue needs a periodic box, a linking length and a group size");
  }
  HaloSubhaloCatalogue catalogue;
  catalogue.config = config;

  std::vector<std::size_t> order(records.size());
  std::iota(order.begin(), order.end(), 0U);
  // Particles by ID, then gas cells by ID.
  const auto key = [&](std::size_t i) {
    return std::pair{records[i].species == static_cast<std::uint32_t>(SubfindSpecies::kGas), records[i].id};
  };
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return key(a) < key(b); });
  for (std::size_t i = 1; i < order.size(); ++i) {
    if (key(order[i]) == key(order[i - 1U])) {
      throw std::runtime_error("halo catalogue received one member ID twice");
    }
  }

  std::vector<std::size_t> dark;  // record indices, in ID order
  for (const std::size_t i : order) {
    if (records[i].species == static_cast<std::uint32_t>(SubfindSpecies::kDarkMatter)) dark.push_back(i);
  }
  if (dark.empty()) return catalogue;
  std::vector<Vec3> dark_positions;
  dark_positions.reserve(dark.size());
  for (const std::size_t i : dark) dark_positions.push_back(records[i].position_comoving);

  const double linking = config.linking_length_factor * box / std::cbrt(static_cast<double>(dark.size()));
  const PeriodicGrid grid(dark_positions, box, linking);
  UnionFind sets(dark.size());
  const auto reach = static_cast<std::int64_t>(std::ceil(linking / grid.width()));
  for (std::size_t i = 0; i < dark.size(); ++i) {
    grid.around(dark_positions[i], reach, [&](std::size_t j) {
      if (j > i && grid.distance2(dark_positions[i], dark_positions[j]) <= linking * linking) sets.unite(i, j);
    });
  }

  std::vector<std::size_t> dark_count(dark.size(), 0U);
  for (std::size_t i = 0; i < dark.size(); ++i) ++dark_count[sets.find(i)];
  // Groups in the order of their smallest dark matter ID (their union-find root).
  constexpr std::size_t none = static_cast<std::size_t>(-1);
  std::vector<std::size_t> group_of_root(dark.size(), none);
  std::vector<std::vector<std::size_t>> members;
  for (std::size_t i = 0; i < dark.size(); ++i) {
    if (sets.find(i) == i && dark_count[i] >= config.min_group_dark_matter) {
      group_of_root[i] = members.size();
      members.emplace_back();
    }
  }
  std::size_t next_dark = 0;
  for (const std::size_t i : order) {
    const bool is_dark = records[i].species == static_cast<std::uint32_t>(SubfindSpecies::kDarkMatter);
    const std::size_t anchor = is_dark ? next_dark++ : grid.nearest(records[i].position_comoving);
    const std::size_t group = group_of_root[sets.find(anchor)];
    if (group != none) members[group].push_back(i);
  }

  for (std::size_t g = 0; g < members.size(); ++g) {
    std::vector<SubfindMember> input;
    input.reserve(members[g].size());
    CatalogueGroup group;
    group.group_id = (config.step_index << 32U) | (g + 1U);
    group.member_count = members[g].size();
    for (const std::size_t i : members[g]) {
      const CatalogueRecord& r = records[i];
      // The finder needs a unique number per member only to order ties.
      input.push_back(SubfindMember{
          .state = UnbindingMember{.id = input.size(), .position_comoving = r.position_comoving,
                                   .velocity_peculiar = r.velocity_peculiar, .mass_code = r.mass_code,
                                   .thermal_energy_specific_code = r.thermal_energy_specific_code,
                                   .softening_comoving = r.softening_comoving},
          .species = static_cast<SubfindSpecies>(r.species)});
      group.mass_code += r.mass_code;
      group.mass_by_species_code.at(r.species) += r.mass_code;
      if (r.species == static_cast<std::uint32_t>(SubfindSpecies::kDarkMatter)) ++group.dark_matter_count;
    }
    const SubfindResult found = findSubhalos(input, config.subfind);
    group.first_subhalo = catalogue.subhalos.size();
    group.subhalo_count = found.subhalos.size();
    for (const Subhalo& sub : found.subhalos) {
      CatalogueSubhalo out;
      out.subhalo_id = (config.step_index << 32U) | (catalogue.subhalos.size() + 1U);
      out.group = catalogue.groups.size();
      out.parent = sub.parent == k_no_subhalo ? k_no_subhalo : group.first_subhalo + sub.parent;
      out.depth = sub.depth;
      out.centre_comoving = sub.centre_comoving;
      for (double& x : out.centre_comoving) x -= box * std::floor(x / box);
      out.velocity_peculiar = sub.velocity_peculiar;
      out.bound_mass_code = sub.bound_mass_code;
      out.mass_by_species_code = sub.mass_by_species_code;
      for (const std::uint32_t m : sub.members) {
        out.member_species.push_back(static_cast<std::uint32_t>(input[m].species));
        out.member_ids.push_back(records[members[g][m]].id);
      }
      catalogue.subhalos.push_back(std::move(out));
    }
    catalogue.groups.push_back(group);
  }
  return catalogue;
}

void linkToPrevious(HaloSubhaloCatalogue& catalogue, const TracerFile& previous) {
  std::vector<TracedStructure> before;
  before.reserve(previous.subhalos.size());
  for (const SubhaloTracers& s : previous.subhalos) before.push_back({.id = s.subhalo_id, .tracer_ids = s.ids});
  std::vector<TracedStructure> now;
  now.reserve(catalogue.subhalos.size());
  for (const CatalogueSubhalo& s : catalogue.subhalos) {
    TracedStructure traced{.id = s.subhalo_id, .tracer_ids = {}};
    for (std::size_t i = 0; i < s.member_ids.size(); ++i) {
      if (isTracer(s.member_species[i])) traced.tracer_ids.push_back(s.member_ids[i]);
    }
    now.push_back(std::move(traced));
  }
  const StructureLinks links = linkStructures(before, now);
  catalogue.previous_step_index = previous.step_index;
  catalogue.descendants.clear();
  for (std::size_t i = 0; i < before.size(); ++i) {
    const std::size_t d = links.descendant_of_previous[i];
    catalogue.descendants.push_back({before[i].id, d == k_no_match ? 0U : now[d].id});
  }
  for (std::size_t i = 0; i < now.size(); ++i) {
    const std::size_t p = links.progenitor_of_current[i];
    catalogue.subhalos[i].progenitor_id = p == k_no_match ? 0U : before[p].id;
  }
}

void writeHaloCatalogue(const HaloSubhaloCatalogue& catalogue, const std::filesystem::path& directory,
                        const std::string& stem) {
  std::filesystem::create_directories(directory);
  const CatalogueConfig& config = catalogue.config;
  const std::string name = stem + "_step_" + std::to_string(config.step_index);
  // Tracers first: a catalogue that exists always has its tracer file. If the
  // catalogue then fails, the tracer file goes too.
  publish(directory / (name + ".tracers"), [&](std::ostream& out) {
    out << "cosmosim_subhalo_tracers_v1 " << config.step_index << ' ' << config.normalized_config_hash << ' '
        << catalogue.subhalos.size() << '\n';
    for (const CatalogueSubhalo& s : catalogue.subhalos) {
      std::size_t count = 0;
      for (const std::uint32_t species : s.member_species) count += isTracer(species) ? 1U : 0U;
      out << s.subhalo_id << ' ' << count;
      for (std::size_t i = 0; i < s.member_ids.size(); ++i) {
        if (isTracer(s.member_species[i])) out << ' ' << s.member_ids[i];
      }
      out << '\n';
    }
  });
  const auto write_catalogue = [&](std::ostream& out) {
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::size_t with_stars = 0;
    for (const CatalogueSubhalo& s : catalogue.subhalos) with_stars += s.mass_by_species_code[2] > 0.0 ? 1U : 0U;
    out << "{\n\"format\":\"cosmosim_halo_catalog_v3\",\n\"schema_version\":" << k_halo_catalogue_schema_version
        << ",\n\"run_name\":\"" << escape(config.run_name)
        << "\",\n\"normalized_config_hash\":" << config.normalized_config_hash
        << ",\n\"snapshot_step_index\":" << config.step_index
        << ",\n\"snapshot_scale_factor\":" << config.scale_factor
        << ",\n\"halo_finder\":\"fof_dark_matter+subfind\""
        << ",\n\"linking_length_factor\":" << config.linking_length_factor
        << ",\n\"min_group_dark_matter\":" << config.min_group_dark_matter
        << ",\n\"min_subhalo_members\":" << config.subfind.unbinding.min_bound_count
        << ",\n\"mass_order\":[\"dark_matter\",\"gas\",\"star\",\"black_hole\"]"
        << ",\n\"subhalos_with_stars\":" << with_stars << ",\n\"groups\":[";
    for (std::size_t g = 0; g < catalogue.groups.size(); ++g) {
      const CatalogueGroup& group = catalogue.groups[g];
      out << (g == 0 ? "\n" : ",\n") << "{\"group_id\":" << group.group_id
          << ",\"dark_matter_count\":" << group.dark_matter_count << ",\"member_count\":" << group.member_count
          << ",\"mass_code\":" << group.mass_code << ",\"mass_by_species_code\":";
      writeArray(out, group.mass_by_species_code);
      out << ",\"first_subhalo\":" << group.first_subhalo << ",\"subhalo_count\":" << group.subhalo_count << '}';
    }
    out << "\n],\n\"subhalos\":[";
    for (std::size_t i = 0; i < catalogue.subhalos.size(); ++i) {
      const CatalogueSubhalo& s = catalogue.subhalos[i];
      out << (i == 0 ? "\n" : ",\n") << "{\"subhalo_id\":" << s.subhalo_id
          << ",\"group_id\":" << catalogue.groups[s.group].group_id << ",\"parent_id\":"
          << (s.parent == k_no_subhalo ? 0U : catalogue.subhalos[s.parent].subhalo_id) << ",\"depth\":" << s.depth
          << ",\"central\":" << (s.depth == 0 ? "true" : "false") << ",\"progenitor_id\":" << s.progenitor_id
          << ",\"bound_mass_code\":" << s.bound_mass_code << ",\"mass_by_species_code\":";
      writeArray(out, s.mass_by_species_code);
      out << ",\"centre_comoving\":";
      writeArray(out, s.centre_comoving);
      out << ",\"velocity_peculiar\":";
      writeArray(out, s.velocity_peculiar);
      out << ",\"member_species\":";
      writeArray(out, s.member_species);
      out << ",\"member_ids\":";
      writeArray(out, s.member_ids);
      out << '}';
    }
    out << "\n],\n\"previous_step_index\":";
    if (catalogue.previous_step_index) {
      out << *catalogue.previous_step_index;
    } else {
      out << "null";
    }
    out << ",\n\"descendants\":[";
    for (std::size_t i = 0; i < catalogue.descendants.size(); ++i) {
      out << (i == 0 ? "" : ",");
      writeArray(out, catalogue.descendants[i]);
    }
    out << "]\n}\n";
  };
  try {
    publish(directory / (name + ".json"), write_catalogue);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(directory / (name + ".tracers"), ignored);
    throw;
  }
}

namespace {

// The step of the latest committed catalogue of this configuration before `before_step`.
std::optional<std::uint64_t> latestCatalogueStep(const std::filesystem::path& directory, const std::string& stem,
                                                 std::uint64_t before_step, std::uint64_t config_hash) {
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error)) return std::nullopt;
  const std::string prefix = stem + "_step_";
  std::optional<std::uint64_t> best;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const std::string name = entry.path().filename().string();
    if (entry.path().extension() != ".tracers" || name.rfind(prefix, 0) != 0) continue;
    std::uint64_t step = 0;
    const char* first = name.data() + prefix.size();
    const char* last = name.data() + name.size() - std::string_view(".tracers").size();
    const auto parsed = std::from_chars(first, last, step);
    if (parsed.ec != std::errc{} || parsed.ptr != last || step >= before_step) continue;
    if (best && step <= *best) continue;
    // Only a committed catalogue of this configuration can be linked to.
    if (!std::filesystem::is_regular_file(std::filesystem::path(entry.path()).replace_extension(".json"), error)) {
      continue;
    }
    std::ifstream header(entry.path());
    std::string magic;
    std::uint64_t header_step = 0;
    std::uint64_t header_hash = 0;
    if (!(header >> magic >> header_step >> header_hash)) {
      throw std::runtime_error("unreadable subhalo tracer file " + entry.path().string());
    }
    if (header_hash == config_hash) best = step;
  }
  return best;
}

}  // namespace

void carryPreviousCatalogue(const std::filesystem::path& source, const std::filesystem::path& destination,
                            const std::string& stem, std::uint64_t before_step, std::uint64_t config_hash) {
  std::error_code error;
  if (std::filesystem::equivalent(source, destination, error)) return;
  const std::optional<std::uint64_t> step = latestCatalogueStep(source, stem, before_step, config_hash);
  if (!step) return;
  std::filesystem::create_directories(destination);
  const std::string name = stem + "_step_" + std::to_string(*step);
  // The catalogue marks the pair as committed, so it goes away first and lands last.
  std::filesystem::remove(destination / (name + ".json"));
  for (const char* extension : {".tracers", ".json"}) {
    const std::filesystem::path target = destination / (name + extension);
    const std::filesystem::path staged = destination / (name + extension + ".tmp");
    std::filesystem::copy_file(source / (name + extension), staged, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::rename(staged, target);
  }
}

std::optional<TracerFile> readPreviousTracers(const std::filesystem::path& directory, const std::string& stem,
                                              std::uint64_t before_step, std::uint64_t config_hash) {
  const std::string prefix = stem + "_step_";
  const std::optional<std::uint64_t> best = latestCatalogueStep(directory, stem, before_step, config_hash);
  if (!best) return std::nullopt;
  const std::filesystem::path path = directory / (prefix + std::to_string(*best) + ".tracers");
  std::ifstream in(path);
  std::string magic;
  TracerFile file;
  std::uint64_t hash = 0;
  std::size_t count = 0;
  if (!(in >> magic >> file.step_index >> hash >> count) || magic != "cosmosim_subhalo_tracers_v1" ||
      file.step_index != *best) {
    throw std::runtime_error("unreadable subhalo tracer file " + path.string());
  }
  for (std::size_t s = 0; s < count; ++s) {
    SubhaloTracers tracers;
    std::size_t n = 0;
    if (!(in >> tracers.subhalo_id >> n)) throw std::runtime_error("truncated subhalo tracer file " + path.string());
    for (std::size_t i = 0; i < n; ++i) {
      std::uint64_t id = 0;
      if (!(in >> id)) throw std::runtime_error("truncated subhalo tracer file " + path.string());
      tracers.ids.push_back(id);
    }
    file.subhalos.push_back(std::move(tracers));
  }
  return file;
}

}  // namespace cosmosim::analysis

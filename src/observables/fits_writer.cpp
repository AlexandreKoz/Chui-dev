// CHUI-EXT-PHYS-REF-v1 O01 FITS writer (source only, NOT compiled in pass 01).

#include "cosmosim/observables/fits_writer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace cosmosim::observables {
namespace {

constexpr std::size_t k_block = 2880U;

[[nodiscard]] std::string pad80(std::string card) {
  if (card.size() > 80U) throw std::invalid_argument("FITS card longer than 80 characters: " + card);
  card.resize(80U, ' ');
  return card;
}

[[nodiscard]] std::string keyword(const std::string& key) {
  if (key.empty() || key.size() > 8U) throw std::invalid_argument("FITS keyword must have 1-8 characters: " + key);
  for (const char c : key) {
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    if (!ok) throw std::invalid_argument("FITS keyword has an illegal character: " + key);
  }
  std::string k = key;
  k.resize(8U, ' ');
  return k;
}

[[nodiscard]] std::string logicalCard(const std::string& key, bool value) {
  std::string v(20U, ' ');
  v[19] = value ? 'T' : 'F';
  return pad80(keyword(key) + "= " + v);
}

[[nodiscard]] std::string integerCard(const std::string& key, long long value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%20lld", value);
  return pad80(keyword(key) + "= " + buffer);
}

[[nodiscard]] std::string realCard(const std::string& key, double value) {
  if (!std::isfinite(value)) throw std::invalid_argument("FITS real keyword must be finite: " + key);
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%20.13E", value);
  return pad80(keyword(key) + "= " + buffer);
}

[[nodiscard]] std::string stringCard(const std::string& key, const std::string& value) {
  std::string escaped;
  for (const char c : value) {
    if (c < 32 || c > 126) throw std::invalid_argument("FITS string values must be printable ASCII");
    escaped += c;
    if (c == '\'') escaped += '\'';
  }
  if (escaped.size() > 68U) throw std::invalid_argument("FITS string value too long for one card: " + key);
  std::string quoted = "'" + escaped;
  if (quoted.size() < 9U) quoted.resize(9U, ' ');
  quoted += "'";
  return pad80(keyword(key) + "= " + quoted);
}

}  // namespace

std::string fitsHeader(const FitsImage& image) {
  return fitsHeaderForCount(image, image.data.size());
}

std::string fitsHeaderForCount(const FitsImage& image, std::uint64_t value_count) {
  if (image.axes.empty() || image.axes.size() > 4U) throw std::invalid_argument("FITS image needs 1-4 axes");
  std::uint64_t count = 1;
  for (const FitsAxis& a : image.axes) {
    if (a.length == 0U) throw std::invalid_argument("FITS axis length must be > 0");
    if (count > std::numeric_limits<std::uint64_t>::max() / a.length) {
      throw std::overflow_error("FITS axis product overflows uint64");
    }
    count *= a.length;
  }
  if (count != value_count) throw std::invalid_argument("FITS data size does not match the axes");
  std::string header;
  header += logicalCard("SIMPLE", true);
  header += integerCard("BITPIX", -64);
  header += integerCard("NAXIS", static_cast<long long>(image.axes.size()));
  for (std::size_t i = 0; i < image.axes.size(); ++i) {
    header += integerCard("NAXIS" + std::to_string(i + 1U), static_cast<long long>(image.axes[i].length));
  }
  for (std::size_t i = 0; i < image.axes.size(); ++i) {
    const std::string n = std::to_string(i + 1U);
    const FitsAxis& a = image.axes[i];
    if (!a.ctype.empty()) header += stringCard("CTYPE" + n, a.ctype);
    if (!a.cunit.empty()) header += stringCard("CUNIT" + n, a.cunit);
    header += realCard("CRPIX" + n, a.crpix);
    header += realCard("CRVAL" + n, a.crval);
    header += realCard("CDELT" + n, a.cdelt);
  }
  if (!image.bunit.empty()) header += stringCard("BUNIT", image.bunit);
  for (const auto& [key, value] : image.string_keys) header += stringCard(key, value);
  for (const auto& [key, value] : image.real_keys) header += realCard(key, value);
  for (const std::string& text : image.history) {
    for (std::size_t pos = 0; pos < text.size(); pos += 72U) {
      std::string chunk = text.substr(pos, 72U);
      for (char& c : chunk) {
        if (c < 32 || c > 126) c = ' ';
      }
      header += pad80("HISTORY " + chunk);
    }
  }
  header += pad80("END");
  header.resize((header.size() + k_block - 1U) / k_block * k_block, ' ');
  return header;
}

namespace {

[[nodiscard]] std::uint64_t byteSwap64(std::uint64_t bits) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    bits = ((bits & 0x00000000000000FFULL) << 56U) | ((bits & 0x000000000000FF00ULL) << 40U) |
           ((bits & 0x0000000000FF0000ULL) << 24U) | ((bits & 0x00000000FF000000ULL) << 8U) |
           ((bits & 0x000000FF00000000ULL) >> 8U) | ((bits & 0x0000FF0000000000ULL) >> 24U) |
           ((bits & 0x00FF000000000000ULL) >> 40U) | ((bits & 0xFF00000000000000ULL) >> 56U);
  }
  return bits;
}

}  // namespace

FitsStreamWriter::FitsStreamWriter(std::string path, const FitsImage& header_only)
    : m_path(std::move(path)), m_partial(m_path + ".partial") {
  std::uint64_t count = 1;
  for (const FitsAxis& a : header_only.axes) {
    if (a.length == 0U) throw std::invalid_argument("FITS axis length must be > 0");
    if (count > std::numeric_limits<std::uint64_t>::max() / a.length) {
      throw std::overflow_error("FITS axis product overflows uint64");
    }
    count *= a.length;
  }
  const std::string header = fitsHeaderForCount(header_only, count);
  m_expected = count;
  m_header_bytes = header.size();
  m_out.open(m_partial, std::ios::binary | std::ios::trunc);
  if (!m_out) throw std::runtime_error("cannot open FITS output '" + m_partial + "'");
  m_out.write(header.data(), static_cast<std::streamsize>(header.size()));
  if (!m_out) throw std::runtime_error("FITS header write failed for '" + m_partial + "'");
}

FitsStreamWriter::~FitsStreamWriter() {
  if (!m_finished) {
    m_out.close();
    std::error_code ignored;
    std::filesystem::remove(m_partial, ignored);
  }
}

void FitsStreamWriter::append(std::span<const double> values) {
  if (m_finished) throw std::logic_error("FITS stream already finished");
  if (values.size() > m_expected - m_written) throw std::length_error("FITS stream exceeds its declared axes");
  for (const double v : values) {
    const std::uint64_t bits = byteSwap64(std::bit_cast<std::uint64_t>(v));
    char bytes[8];
    std::memcpy(bytes, &bits, 8U);
    m_out.write(bytes, 8);
  }
  m_written += values.size();
  if (!m_out) throw std::runtime_error("FITS stream write failed for '" + m_partial + "'");
}

void FitsStreamWriter::finish() {
  if (m_finished) return;
  if (m_written != m_expected) throw std::logic_error("FITS stream finished with a short data unit");
  const std::uint64_t data_bytes = m_written * 8U;
  const std::size_t pad = static_cast<std::size_t>((k_block - data_bytes % k_block) % k_block);
  const std::string zeros(pad, '\0');
  m_out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  m_out.close();
  if (!m_out) throw std::runtime_error("FITS stream close failed for '" + m_partial + "'");
  std::filesystem::rename(m_partial, m_path);
  m_finished = true;
}

void readFitsDoubles(const std::string& path, std::uint64_t header_bytes, std::uint64_t first,
                     std::span<double> out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open FITS product '" + path + "'");
  in.seekg(static_cast<std::streamoff>(header_bytes + first * 8U));
  for (double& v : out) {
    char bytes[8];
    in.read(bytes, 8);
    std::uint64_t bits = 0;
    std::memcpy(&bits, bytes, 8U);
    v = std::bit_cast<double>(byteSwap64(bits));
  }
  if (!in) throw std::runtime_error("FITS read beyond the data unit of '" + path + "'");
}

void writeFitsImage(const std::string& path, const FitsImage& image) {
  const std::string header = fitsHeader(image);
  const std::string partial = path + ".partial";
  {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open FITS output '" + partial + "'");
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::size_t written = 0;
    for (const double v : image.data) {
      std::uint64_t bits = std::bit_cast<std::uint64_t>(v);
      if constexpr (std::endian::native == std::endian::little) {
        bits = ((bits & 0x00000000000000FFULL) << 56U) | ((bits & 0x000000000000FF00ULL) << 40U) |
               ((bits & 0x0000000000FF0000ULL) << 24U) | ((bits & 0x00000000FF000000ULL) << 8U) |
               ((bits & 0x000000FF00000000ULL) >> 8U) | ((bits & 0x0000FF0000000000ULL) >> 24U) |
               ((bits & 0x00FF000000000000ULL) >> 40U) | ((bits & 0xFF00000000000000ULL) >> 56U);
      }
      char bytes[8];
      std::memcpy(bytes, &bits, 8U);
      out.write(bytes, 8);
      written += 8U;
    }
    const std::size_t pad = (k_block - written % k_block) % k_block;
    const std::string zeros(pad, '\0');
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    if (!out) throw std::runtime_error("FITS write failed for '" + partial + "'");
  }
  std::filesystem::rename(partial, path);
}

}  // namespace cosmosim::observables

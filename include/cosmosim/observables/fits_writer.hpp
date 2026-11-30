#pragma once

// CHUI-EXT-PHYS-REF-v1 O01/RA05: minimal FITS (NASA/IAU FITS standard 4.0)
// primary-HDU writer for native sky products: BITPIX = -64 (IEEE double,
// big-endian), NAXIS <= 4 with linear WCS per axis (CTYPEn, CUNITn, CRPIXn,
// CRVALn, CDELTn), BUNIT, and provenance as HISTORY cards (68 characters per
// card, long text split, never truncated silently). Header and data are each
// padded to 2880-byte blocks. The file is written to `<path>.partial` and
// renamed on success, so readers never see a half-written product. No
// external process is invoked (no shell).

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cosmosim::observables {

struct FitsAxis {
  std::size_t length = 0;
  std::string ctype;   // e.g. "VRAD", "FREQ", "OFFSET_X" (max 8 characters per FITS keyword value is not required)
  std::string cunit;   // e.g. "m/s", "Hz", "Mpc", "rad"
  double crpix = 1.0;  // 1-based reference pixel
  double crval = 0.0;
  double cdelt = 1.0;
};

struct FitsImage {
  std::vector<FitsAxis> axes;   // axis 1 varies fastest in `data`
  std::vector<double> data;
  std::string bunit;
  std::vector<std::pair<std::string, std::string>> string_keys;  // extra 8-character keywords
  std::vector<std::pair<std::string, double>> real_keys;
  std::vector<std::string> history;
};

// Builds the header card image (multiple of 2880 bytes); exposed for tests.
[[nodiscard]] std::string fitsHeader(const FitsImage& image);
// Same header for a data unit of `value_count` values declared by the axes
// (image.data is ignored; used by the streaming writer).
[[nodiscard]] std::string fitsHeaderForCount(const FitsImage& image, std::uint64_t value_count);
void writeFitsImage(const std::string& path, const FitsImage& image);

// Corrective pass 04 (A01-02): streaming primary-HDU writer. The header is
// written at construction (axes declare the value count), values are
// appended in FITS order (axis 1 fastest) in bounded batches, finish()
// verifies the count, pads to 2880 bytes and renames `<path>.partial` ->
// `<path>`. A writer destroyed before finish() removes its partial file, so
// a refused or failed product never leaves a readable half file.
class FitsStreamWriter {
 public:
  FitsStreamWriter(std::string path, const FitsImage& header_only);
  ~FitsStreamWriter();
  FitsStreamWriter(const FitsStreamWriter&) = delete;
  FitsStreamWriter& operator=(const FitsStreamWriter&) = delete;
  void append(std::span<const double> values);
  void finish();
  [[nodiscard]] std::uint64_t headerBytes() const noexcept { return m_header_bytes; }
  [[nodiscard]] std::uint64_t valueCount() const noexcept { return m_expected; }
  [[nodiscard]] const std::string& path() const noexcept { return m_path; }

 private:
  std::string m_path;
  std::string m_partial;
  std::ofstream m_out;
  std::uint64_t m_header_bytes = 0;
  std::uint64_t m_expected = 0;
  std::uint64_t m_written = 0;
  bool m_finished = false;
};

// Bounded random-access read of `out.size()` IEEE doubles starting at value
// index `first` of a BITPIX = -64 primary HDU (big-endian on disk).
void readFitsDoubles(const std::string& path, std::uint64_t header_bytes, std::uint64_t first,
                     std::span<double> out);

}  // namespace cosmosim::observables

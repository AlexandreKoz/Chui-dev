#include "cosmosim/io/ic_reader.hpp"
#include "io/internal/transactional_file.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <variant>

namespace cosmosim::io {
namespace {

constexpr std::size_t kMaxManifestJsonBytes = 16U * 1024U * 1024U;
constexpr std::size_t kMaxManifestJsonStringBytes = 1U * 1024U * 1024U;
constexpr std::size_t kMaxManifestJsonDepth = 64U;
constexpr std::size_t kMaxManifestJsonCollectionEntries = 1U << 20U;

[[nodiscard]] std::string escapeJson(std::string_view value) {
  static constexpr char HEX[] = "0123456789abcdef";
  std::string result;
  result.reserve(value.size());
  for (const char character : value) {
    const auto byte = static_cast<unsigned char>(character);
    const char ch = static_cast<char>(byte);
    switch (ch) {
      case '\\': result += "\\\\"; break;
      case '"': result += "\\\""; break;
      case '\b': result += "\\b"; break;
      case '\f': result += "\\f"; break;
      case '\n': result += "\\n"; break;
      case '\r': result += "\\r"; break;
      case '\t': result += "\\t"; break;
      default:
        if (byte < 0x20U) {
          result += "\\u00";
          result.push_back(HEX[(byte >> 4U) & 0x0fU]);
          result.push_back(HEX[byte & 0x0fU]);
        } else {
          result.push_back(ch);
        }
        break;
    }
  }
  return result;
}

[[nodiscard]] std::string_view dialectName(IcDialect value) {
  switch (value) {
    case IcDialect::kChuiCanonicalV1: return "chui_canonical_v1";
    case IcDialect::kGadgetArepoBridgeV1: return "gadget_arepo_bridge_v1";
  }
  throw std::invalid_argument("unknown IC dialect");
}
[[nodiscard]] IcDialect parseDialect(std::string_view value) {
  if (value == "chui_canonical_v1") return IcDialect::kChuiCanonicalV1;
  if (value == "gadget_arepo_bridge_v1") return IcDialect::kGadgetArepoBridgeV1;
  throw std::invalid_argument("unsupported IC dialect: " + std::string(value));
}
[[nodiscard]] std::string_view frameName(IcCoordinateFrame value) {
  return value == IcCoordinateFrame::kComoving ? "comoving" : "physical";
}
[[nodiscard]] IcCoordinateFrame parseFrame(std::string_view value) {
  if (value == "comoving") return IcCoordinateFrame::kComoving;
  if (value == "physical") return IcCoordinateFrame::kPhysical;
  throw std::invalid_argument("unsupported IC coordinate frame: " + std::string(value));
}
[[nodiscard]] std::string_view velocityConventionName(IcVelocityConvention value) {
  switch (value) {
    case IcVelocityConvention::kNotVelocity: return "not_velocity";
    case IcVelocityConvention::kPhysicalPeculiar: return "physical_peculiar";
    case IcVelocityConvention::kSqrtAScaledPeculiar: return "sqrt_a_scaled_peculiar";
    case IcVelocityConvention::kGadgetArepoStoredPeculiar: return "gadget_arepo_stored_peculiar";
    case IcVelocityConvention::kComovingCoordinateRate: return "comoving_coordinate_rate";
  }
  throw std::invalid_argument("unknown IC velocity convention");
}
[[nodiscard]] IcVelocityConvention parseVelocityConvention(std::string_view value) {
  if (value == "not_velocity") return IcVelocityConvention::kNotVelocity;
  if (value == "physical_peculiar") return IcVelocityConvention::kPhysicalPeculiar;
  if (value == "sqrt_a_scaled_peculiar") return IcVelocityConvention::kSqrtAScaledPeculiar;
  if (value == "gadget_arepo_stored_peculiar") return IcVelocityConvention::kGadgetArepoStoredPeculiar;
  if (value == "comoving_coordinate_rate") return IcVelocityConvention::kComovingCoordinateRate;
  throw std::invalid_argument("unsupported IC velocity convention: " + std::string(value));
}
[[nodiscard]] std::string_view semanticsName(IcFieldSemantics value) {
  switch (value) {
    case IcFieldSemantics::kCoordinate: return "coordinate";
    case IcFieldSemantics::kVelocity: return "velocity";
    case IcFieldSemantics::kExtensive: return "extensive";
    case IcFieldSemantics::kIntensive: return "intensive";
    case IcFieldSemantics::kSpecific: return "specific";
    case IcFieldSemantics::kIdentifier: return "identifier";
  }
  throw std::invalid_argument("unknown IC field semantics");
}
[[nodiscard]] IcFieldSemantics parseSemantics(std::string_view value) {
  if (value == "coordinate") return IcFieldSemantics::kCoordinate;
  if (value == "velocity") return IcFieldSemantics::kVelocity;
  if (value == "extensive") return IcFieldSemantics::kExtensive;
  if (value == "intensive") return IcFieldSemantics::kIntensive;
  if (value == "specific") return IcFieldSemantics::kSpecific;
  if (value == "identifier") return IcFieldSemantics::kIdentifier;
  throw std::invalid_argument("unsupported IC field semantics: " + std::string(value));
}
[[nodiscard]] std::string_view dispositionName(IcFieldDisposition value) {
  switch (value) {
    case IcFieldDisposition::kConverted: return "converted";
    case IcFieldDisposition::kPreserved: return "preserved";
    case IcFieldDisposition::kDefaulted: return "defaulted";
    case IcFieldDisposition::kDropped: return "dropped";
    case IcFieldDisposition::kRejected: return "rejected";
  }
  throw std::invalid_argument("unknown IC field disposition");
}
[[nodiscard]] IcFieldDisposition parseDisposition(std::string_view value) {
  if (value == "converted") return IcFieldDisposition::kConverted;
  if (value == "preserved") return IcFieldDisposition::kPreserved;
  if (value == "defaulted") return IcFieldDisposition::kDefaulted;
  if (value == "dropped") return IcFieldDisposition::kDropped;
  if (value == "rejected") return IcFieldDisposition::kRejected;
  throw std::invalid_argument("unsupported IC field disposition: " + std::string(value));
}
[[nodiscard]] std::string_view speciesPolicyName(IcSpeciesPolicy value) {
  switch (value) {
    case IcSpeciesPolicy::kReject: return "reject";
    case IcSpeciesPolicy::kGas: return "gas";
    case IcSpeciesPolicy::kDarkMatter: return "dark_matter";
    case IcSpeciesPolicy::kCollisionlessFamily2AsDarkMatter: return "family2_as_dark_matter";
    case IcSpeciesPolicy::kCollisionlessFamily3AsDarkMatter: return "family3_as_dark_matter";
    case IcSpeciesPolicy::kStar: return "star";
    case IcSpeciesPolicy::kBlackHole: return "black_hole";
    case IcSpeciesPolicy::kTracer: return "tracer";
    case IcSpeciesPolicy::kNeutrino: return "neutrino";
  }
  throw std::invalid_argument("unknown IC species policy");
}
[[nodiscard]] IcSpeciesPolicy parseSpeciesPolicy(std::string_view value) {
  if (value == "reject") return IcSpeciesPolicy::kReject;
  if (value == "gas") return IcSpeciesPolicy::kGas;
  if (value == "dark_matter") return IcSpeciesPolicy::kDarkMatter;
  if (value == "family2_as_dark_matter") return IcSpeciesPolicy::kCollisionlessFamily2AsDarkMatter;
  if (value == "family3_as_dark_matter") return IcSpeciesPolicy::kCollisionlessFamily3AsDarkMatter;
  if (value == "star") return IcSpeciesPolicy::kStar;
  if (value == "black_hole") return IcSpeciesPolicy::kBlackHole;
  if (value == "tracer") return IcSpeciesPolicy::kTracer;
  if (value == "neutrino") return IcSpeciesPolicy::kNeutrino;
  throw std::invalid_argument("unsupported IC species policy: " + std::string(value));
}
[[nodiscard]] std::string_view missingFieldPolicyName(
    IcMissingFieldPolicy value) {
  switch (value) {
    case IcMissingFieldPolicy::kReject: return "reject";
    case IcMissingFieldPolicy::kReconstruct: return "reconstruct";
    case IcMissingFieldPolicy::kUseConfigValue: return "use_config_value";
    case IcMissingFieldPolicy::kDialectDefinedDefault:
      return "dialect_defined_default";
    case IcMissingFieldPolicy::kPreserveUnavailable:
      return "preserve_unavailable";
  }
  throw std::invalid_argument("unknown IC missing-field policy");
}
[[nodiscard]] IcMissingFieldPolicy parseMissingFieldPolicy(
    std::string_view value) {
  if (value == "reject") return IcMissingFieldPolicy::kReject;
  if (value == "reconstruct") return IcMissingFieldPolicy::kReconstruct;
  if (value == "use_config_value") {
    return IcMissingFieldPolicy::kUseConfigValue;
  }
  if (value == "dialect_defined_default") {
    return IcMissingFieldPolicy::kDialectDefinedDefault;
  }
  if (value == "preserve_unavailable") {
    return IcMissingFieldPolicy::kPreserveUnavailable;
  }
  throw std::invalid_argument(
      "unsupported IC missing-field policy: " + std::string(value));
}
[[nodiscard]] std::string_view scalarClassName(IcScalarClass value) {
  return value == IcScalarClass::kFloatingPoint ? "floating_point" : "integer";
}
[[nodiscard]] IcScalarClass parseScalarClass(std::string_view value) {
  if (value == "floating_point") return IcScalarClass::kFloatingPoint;
  if (value == "integer") return IcScalarClass::kInteger;
  throw std::invalid_argument("unsupported IC scalar class: " + std::string(value));
}
[[nodiscard]] std::string_view byteOrderName(IcByteOrder value) {
  switch (value) {
    case IcByteOrder::kNotApplicable: return "not_applicable";
    case IcByteOrder::kLittleEndian: return "little_endian";
    case IcByteOrder::kBigEndian: return "big_endian";
    case IcByteOrder::kNative: return "native";
  }
  throw std::invalid_argument("unknown IC byte order");
}
[[nodiscard]] IcByteOrder parseByteOrder(std::string_view value) {
  if (value == "not_applicable") return IcByteOrder::kNotApplicable;
  if (value == "little_endian") return IcByteOrder::kLittleEndian;
  if (value == "big_endian") return IcByteOrder::kBigEndian;
  if (value == "native") return IcByteOrder::kNative;
  throw std::invalid_argument("unsupported IC byte order: " + std::string(value));
}

struct JsonValue {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject };

  Kind kind = Kind::kNull;
  bool bool_value = false;
  std::string text;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : m_input(input) {}

  [[nodiscard]] JsonValue parse() {
    skipSpace();
    JsonValue value = parseValue(0U);
    skipSpace();
    if (m_pos != m_input.size()) {
      fail("trailing content");
    }
    return value;
  }

 private:
  [[noreturn]] void fail(std::string_view message) const {
    throw std::invalid_argument(
        "invalid IC manifest JSON at byte " + std::to_string(m_pos) +
        ": " + std::string(message));
  }

  void skipSpace() {
    while (m_pos < m_input.size()) {
      const char character = m_input[m_pos];
      if (character != ' ' && character != '\n' && character != '\r' &&
          character != '\t') {
        break;
      }
      ++m_pos;
    }
  }

  [[nodiscard]] bool consume(char expected) {
    skipSpace();
    if (m_pos >= m_input.size() || m_input[m_pos] != expected) {
      return false;
    }
    ++m_pos;
    return true;
  }

  void require(char expected) {
    if (!consume(expected)) {
      fail(std::string("expected '") + expected + "'");
    }
  }

  [[nodiscard]] JsonValue parseValue(std::size_t depth) {
    skipSpace();
    if (depth > kMaxManifestJsonDepth) {
      fail("maximum JSON nesting depth exceeded");
    }
    if (m_pos >= m_input.size()) {
      fail("unexpected end of input");
    }

    const char character = m_input[m_pos];
    if (character == '{') {
      return parseObject(depth + 1U);
    }
    if (character == '[') {
      return parseArray(depth + 1U);
    }
    if (character == '"') {
      JsonValue value;
      value.kind = JsonValue::Kind::kString;
      value.text = parseString();
      return value;
    }
    if (character == '-' || (character >= '0' && character <= '9')) {
      return parseNumber();
    }
    if (m_input.substr(m_pos, 4) == "true") {
      m_pos += 4;
      JsonValue value;
      value.kind = JsonValue::Kind::kBool;
      value.bool_value = true;
      return value;
    }
    if (m_input.substr(m_pos, 5) == "false") {
      m_pos += 5;
      JsonValue value;
      value.kind = JsonValue::Kind::kBool;
      return value;
    }
    if (m_input.substr(m_pos, 4) == "null") {
      m_pos += 4;
      return {};
    }
    fail("unexpected token");
  }

  [[nodiscard]] JsonValue parseObject(std::size_t depth) {
    require('{');
    JsonValue value;
    value.kind = JsonValue::Kind::kObject;
    if (consume('}')) {
      return value;
    }

    while (true) {
      skipSpace();
      if (m_pos >= m_input.size() || m_input[m_pos] != '"') {
        fail("object key must be a string");
      }
      std::string key = parseString();
      require(':');
      if (!value.object.emplace(std::move(key), parseValue(depth)).second) {
        fail("duplicate object key");
      }
      if (value.object.size() > kMaxManifestJsonCollectionEntries) {
        fail("object entry budget exceeded");
      }
      if (consume('}')) {
        break;
      }
      require(',');
    }
    return value;
  }

  [[nodiscard]] JsonValue parseArray(std::size_t depth) {
    require('[');
    JsonValue value;
    value.kind = JsonValue::Kind::kArray;
    if (consume(']')) {
      return value;
    }

    while (true) {
      value.array.push_back(parseValue(depth));
      if (value.array.size() > kMaxManifestJsonCollectionEntries) {
        fail("array entry budget exceeded");
      }
      if (consume(']')) {
        break;
      }
      require(',');
    }
    return value;
  }

  [[nodiscard]] std::uint32_t parseHex4() {
    if (m_pos + 4U > m_input.size()) {
      fail("truncated unicode escape");
    }
    std::uint32_t value = 0U;
    for (std::size_t i = 0; i < 4U; ++i) {
      const char ch = m_input[m_pos++];
      std::uint32_t digit = 0U;
      if (ch >= '0' && ch <= '9') digit = static_cast<std::uint32_t>(ch - '0');
      else if (ch >= 'a' && ch <= 'f') digit = 10U + static_cast<std::uint32_t>(ch - 'a');
      else if (ch >= 'A' && ch <= 'F') digit = 10U + static_cast<std::uint32_t>(ch - 'A');
      else fail("invalid hexadecimal digit in unicode escape");
      value = (value << 4U) | digit;
    }
    return value;
  }

  void appendUtf8(std::string& out, std::uint32_t codepoint) {
    if (codepoint > 0x10ffffU ||
        (codepoint >= 0xd800U && codepoint <= 0xdfffU)) {
      fail("invalid Unicode code point");
    }
    if (codepoint <= 0x7fU) {
      out.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffU) {
      out.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
      out.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else if (codepoint <= 0xffffU) {
      out.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      out.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
      out.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
      out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
      out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      out.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
    if (out.size() > kMaxManifestJsonStringBytes) {
      fail("JSON string byte budget exceeded");
    }
  }

  [[nodiscard]] std::string parseString() {
    require('"');
    std::string result;
    while (m_pos < m_input.size()) {
      unsigned char byte = static_cast<unsigned char>(m_input[m_pos++]);
      const char character = static_cast<char>(byte);
      if (character == '"') {
        return result;
      }
      if (byte < 0x20U) {
        fail("unescaped control character in string");
      }
      if (character != '\\') {
        result.push_back(character);
        if (result.size() > kMaxManifestJsonStringBytes) {
          fail("JSON string byte budget exceeded");
        }
        continue;
      }
      if (m_pos >= m_input.size()) {
        fail("truncated escape");
      }
      const char escaped = m_input[m_pos++];
      switch (escaped) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case '/': result.push_back('/'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        case 'u': {
          std::uint32_t codepoint = parseHex4();
          if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
            if (m_pos + 2U > m_input.size() ||
                m_input[m_pos] != '\\' || m_input[m_pos + 1U] != 'u') {
              fail("high surrogate must be followed by a low surrogate");
            }
            m_pos += 2U;
            const std::uint32_t low = parseHex4();
            if (low < 0xdc00U || low > 0xdfffU) {
              fail("invalid low surrogate");
            }
            codepoint = 0x10000U +
                ((codepoint - 0xd800U) << 10U) + (low - 0xdc00U);
          } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
            fail("unexpected low surrogate");
          }
          appendUtf8(result, codepoint);
          break;
        }
        default: fail("unsupported string escape");
      }
      if (result.size() > kMaxManifestJsonStringBytes) {
        fail("JSON string byte budget exceeded");
      }
    }
    fail("unterminated string");
  }

  [[nodiscard]] JsonValue parseNumber() {
    const std::size_t begin = m_pos;
    if (m_input[m_pos] == '-') {
      ++m_pos;
    }
    requireDigit("invalid number");

    if (m_input[m_pos] == '0') {
      ++m_pos;
    } else {
      consumeDigits();
    }

    if (m_pos < m_input.size() && m_input[m_pos] == '.') {
      ++m_pos;
      requireDigit("invalid fraction");
      consumeDigits();
    }

    if (m_pos < m_input.size() &&
        (m_input[m_pos] == 'e' || m_input[m_pos] == 'E')) {
      ++m_pos;
      if (m_pos < m_input.size() &&
          (m_input[m_pos] == '+' || m_input[m_pos] == '-')) {
        ++m_pos;
      }
      requireDigit("invalid exponent");
      consumeDigits();
    }

    JsonValue value;
    value.kind = JsonValue::Kind::kNumber;
    value.text = std::string(m_input.substr(begin, m_pos - begin));
    return value;
  }

  void requireDigit(std::string_view message) const {
    if (m_pos >= m_input.size() || m_input[m_pos] < '0' ||
        m_input[m_pos] > '9') {
      fail(message);
    }
  }

  void consumeDigits() {
    while (m_pos < m_input.size() && m_input[m_pos] >= '0' &&
           m_input[m_pos] <= '9') {
      ++m_pos;
    }
  }

  std::string_view m_input;
  std::size_t m_pos = 0;
};

[[nodiscard]] const JsonValue& member(
    const JsonValue& object,
    std::string_view name) {
  if (object.kind != JsonValue::Kind::kObject) {
    throw std::invalid_argument(
        "IC manifest root/member must be an object");
  }
  const auto it = object.object.find(std::string(name));
  if (it == object.object.end()) {
    throw std::invalid_argument(
        "IC manifest missing required member: " + std::string(name));
  }
  return it->second;
}

[[nodiscard]] std::string asString(
    const JsonValue& value,
    std::string_view name) {
  if (value.kind != JsonValue::Kind::kString) {
    throw std::invalid_argument(
        "IC manifest member must be string: " + std::string(name));
  }
  return value.text;
}

[[nodiscard]] bool asBool(
    const JsonValue& value,
    std::string_view name) {
  if (value.kind != JsonValue::Kind::kBool) {
    throw std::invalid_argument(
        "IC manifest member must be bool: " + std::string(name));
  }
  return value.bool_value;
}

[[nodiscard]] std::uint64_t asU64(
    const JsonValue& value,
    std::string_view name) {
  if (value.kind != JsonValue::Kind::kNumber ||
      value.text.find_first_of("-.eE") != std::string::npos) {
    throw std::invalid_argument(
        "IC manifest member must be unsigned integer: " + std::string(name));
  }
  std::uint64_t result_value = 0;
  const auto result = std::from_chars(
      value.text.data(), value.text.data() + value.text.size(), result_value);
  if (result.ec != std::errc{} ||
      result.ptr != value.text.data() + value.text.size()) {
    throw std::invalid_argument(
        "IC manifest unsigned integer out of range: " + std::string(name));
  }
  return result_value;
}

[[nodiscard]] std::int64_t asI64(
    const JsonValue& value,
    std::string_view name) {
  if (value.kind != JsonValue::Kind::kNumber ||
      value.text.find_first_of(".eE") != std::string::npos) {
    throw std::invalid_argument(
        "IC manifest member must be signed integer: " + std::string(name));
  }
  std::int64_t result_value = 0;
  const auto result = std::from_chars(
      value.text.data(), value.text.data() + value.text.size(), result_value);
  if (result.ec != std::errc{} ||
      result.ptr != value.text.data() + value.text.size()) {
    throw std::invalid_argument(
        "IC manifest signed integer out of range: " + std::string(name));
  }
  return result_value;
}

template <typename T>
[[nodiscard]] T checkedU64Narrow(
    std::uint64_t value,
    std::string_view name) {
  static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>);
  if (value > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) {
    throw std::invalid_argument(
        "IC manifest unsigned integer does not fit target type: " +
        std::string(name));
  }
  return static_cast<T>(value);
}

template <typename T>
[[nodiscard]] T checkedI64Narrow(
    std::int64_t value,
    std::string_view name) {
  static_assert(std::is_integral_v<T> && std::is_signed_v<T>);
  if (value < static_cast<std::int64_t>(std::numeric_limits<T>::min()) ||
      value > static_cast<std::int64_t>(std::numeric_limits<T>::max())) {
    throw std::invalid_argument(
        "IC manifest signed integer does not fit target type: " +
        std::string(name));
  }
  return static_cast<T>(value);
}

[[nodiscard]] double asDouble(
    const JsonValue& value,
    std::string_view name) {
  if (value.kind != JsonValue::Kind::kNumber) {
    throw std::invalid_argument(
        "IC manifest member must be number: " + std::string(name));
  }
  std::size_t used = 0;
  double result = 0.0;
  try {
    result = std::stod(value.text, &used);
  } catch (...) {
    throw std::invalid_argument(
        "invalid IC manifest number: " + std::string(name));
  }
  if (used != value.text.size() || !std::isfinite(result)) {
    throw std::invalid_argument(
        "invalid IC manifest finite number: " + std::string(name));
  }
  return result;
}

[[nodiscard]] const std::vector<JsonValue>& asArray(
    const JsonValue& value,
    std::string_view name) {
  if (value.kind != JsonValue::Kind::kArray) {
    throw std::invalid_argument(
        "IC manifest member must be array: " + std::string(name));
  }
  return value.array;
}

[[nodiscard]] std::vector<std::string> stringArray(
    const JsonValue& value,
    std::string_view name) {
  std::vector<std::string> result;
  for (const auto& item : asArray(value, name)) {
    result.push_back(asString(item, name));
  }
  return result;
}

template <typename T>
void writeNumericArray(std::ostringstream& output, const T& values) {
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    output << (index == 0 ? "" : ", ") << values[index];
  }
  output << ']';
}

void writeStringArray(
    std::ostringstream& output,
    const std::vector<std::string>& values) {
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    output << (index == 0 ? "" : ", ") << '"'
           << escapeJson(values[index]) << '"';
  }
  output << ']';
}

}  // namespace

std::string_view icExternalIdMappingName(
    IcExternalIdMapping mapping) noexcept {
  switch (mapping) {
    case IcExternalIdMapping::kIdentity:
      return "identity";
    case IcExternalIdMapping::kZeroPresentPlusOneV1:
      return "zero_present_plus_one_v1";
  }
  return "unknown";
}

void validateIcManifest(const IcManifest& manifest) {

  if (manifest.schema_name != kIcAuditManifestSchemaName ||
      manifest.schema_version != kIcAuditManifestSchemaVersion) {
    throw std::invalid_argument(
        "IcManifest requires schema " + std::string(kIcAuditManifestSchemaName) +
        " version " + std::to_string(kIcAuditManifestSchemaVersion) +
        "; earlier versions apply ambiguous field-coupled conversion/default "
        "semantics and are intentionally not reinterpreted");
  }

  if (manifest.converter_version.empty() || manifest.dialect_version.empty()) {
    throw std::invalid_argument(
        "IcManifest converter/dialect versions are required");
  }
  const auto valid_sha256 = [](std::string_view value) {
    return value.size() == 64U &&
        std::all_of(value.begin(), value.end(), [](char character) {
          return (character >= '0' && character <= '9') ||
              (character >= 'a' && character <= 'f');
        });
  };
  if (manifest.canonical_source_manifest_verified) {
    if (manifest.dialect != IcDialect::kChuiCanonicalV1 ||
        !valid_sha256(manifest.canonical_source_manifest_sha256)) {
      throw std::invalid_argument(
          "IcManifest canonical verification state requires a canonical dialect and verified SHA-256");
    }
  } else if (!manifest.canonical_source_manifest_sha256.empty()) {
    throw std::invalid_argument(
        "IcManifest canonical digest must be empty when verification is false");
  }

  if (manifest.source_files.empty()) {
    throw std::invalid_argument(
        "IcManifest requires at least one source file");
  }
  const std::size_t file_count = manifest.source_files.size();
  const bool has_complete_file_metadata =
      manifest.num_files_per_snapshot == file_count &&
      manifest.num_part_this_file.size() == file_count &&
      manifest.source_provenance_ids.size() == file_count &&
      manifest.source_file_sizes_bytes.size() == file_count &&
      manifest.source_sha256.size() == file_count &&
      manifest.original_header_attributes.size() == file_count;
  if (!has_complete_file_metadata) {
    throw std::invalid_argument(
        "IcManifest requires one count/hash/size/header record per source "
        "file");
  }
  std::unordered_set<std::string> paths;

  for (std::size_t index = 0; index < file_count; ++index) {
    const std::string path =
        manifest.source_files[index].lexically_normal().generic_string();
    if (path.empty() || !paths.insert(path).second) {
      throw std::invalid_argument(
          "IcManifest source files must be non-empty and unique");
    }
    const bool source_metadata_complete =
        manifest.source_file_sizes_bytes[index] != 0U &&
        manifest.source_sha256[index].size() == 64U &&
        manifest.source_provenance_ids[index] ==
            "sha256:" + manifest.source_sha256[index] &&
        !manifest.original_header_attributes[index].empty();
    if (!source_metadata_complete) {
      throw std::invalid_argument(
          "IcManifest source hashes, sizes, provenance IDs, and original "
          "headers must be complete");
    }
  }

  const bool physical_cosmology =
      manifest.scale_factor > 0.0 &&
      std::isfinite(manifest.scale_factor) &&
      std::isfinite(manifest.redshift) &&
      manifest.hubble_param > 0.0 &&
      std::isfinite(manifest.hubble_param) &&
      manifest.box_size > 0.0 &&
      std::isfinite(manifest.box_size) &&
      std::isfinite(manifest.omega_matter) &&
      std::isfinite(manifest.omega_lambda);
  if (!physical_cosmology) {
    throw std::invalid_argument(
        "IcManifest cosmology, BoxSize, h, and epoch must be finite and "
        "physical");
  }
  const double expected_z = 1.0 / manifest.scale_factor - 1.0;
  const double redshift_tolerance =
      1.0e-10 * std::max(1.0, std::abs(expected_z));
  if (std::abs(expected_z - manifest.redshift) > redshift_tolerance) {
    throw std::invalid_argument(
        "IcManifest Time/Redshift values are inconsistent");
  }

  for (std::size_t type = 0; type < 6; ++type) {
    if ((manifest.num_part_total[type] >> 32U) !=
        manifest.num_part_total_high_word[type]) {
      throw std::invalid_argument(
          "IcManifest high word disagrees with 64-bit total");
    }
    std::uint64_t sum = 0;
    for (const auto& per_file : manifest.num_part_this_file) {
      if (sum > std::numeric_limits<std::uint64_t>::max() - per_file[type]) {
        throw std::overflow_error("IcManifest particle count overflow");
      }
      sum += per_file[type];
    }
    if (sum != manifest.num_part_total[type]) {
      throw std::invalid_argument(
          "IcManifest per-file counts do not sum to total");
    }
    if (sum > 0U && manifest.species_policy[type] == IcSpeciesPolicy::kReject) {
      throw std::invalid_argument(
          "IcManifest populated particle type has reject species policy");
    }
    if (!std::isfinite(manifest.mass_table[type]) ||
        manifest.mass_table[type] < 0.0) {
      throw std::invalid_argument(
          "IcManifest MassTable values must be finite and non-negative");
    }
  }
  std::unordered_set<std::string> field_keys;

  for (const IcFieldManifest& field : manifest.fields) {
    const std::string key =
        std::to_string(field.source_file_index) + ":" + field.dataset_path;
    const bool field_identity_complete =
        field.source_file_index < file_count &&
        !field.dataset_path.empty() &&
        !field.selected_alias.empty() &&
        !field.scalar_type.empty() &&
        field_keys.insert(key).second;
    if (!field_identity_complete) {
      throw std::invalid_argument(
          "IcManifest field source/path/type/alias must be complete and "
          "unique per file");
    }
    const bool scalar_shape =
        field.rank == 0U && field.dimensions.empty() &&
        field.record_count == 1U;
    const bool array_shape =
        field.rank > 0U && field.rank == field.dimensions.size() &&
        !field.dimensions.empty() &&
        field.dimensions.front() == field.record_count;
    if (field.byte_width == 0U || (!scalar_shape && !array_shape)) {
      throw std::invalid_argument(
          "IcManifest field datatype/rank/dimensions/count are inconsistent");
    }
    const bool conversion_contract_complete =
        field.base_unit_to_si > 0.0 &&
        std::isfinite(field.base_unit_to_si) &&
        std::isfinite(field.hubble_exponent) &&
        std::isfinite(field.scale_factor_exponent) &&
        std::isfinite(field.frame_scale_factor_exponent) &&
        !field.source_unit.empty() &&
        !field.target_unit.empty() &&
        !field.conversion_equation.empty();
    if (!conversion_contract_complete) {
      throw std::invalid_argument(
          "IcManifest field conversion contract must be complete and finite");
    }
    if (field.length_power < -8 || field.length_power > 8 ||
        field.mass_power < -8 || field.mass_power > 8 ||
        field.time_power < -8 || field.time_power > 8 ||
        field.velocity_convention_power > 4U) {
      throw std::invalid_argument(
          "IcManifest field dimensional powers exceed the supported range");
    }
    if (field.disposition == IcFieldDisposition::kConverted) {
      const auto require_dimension = [&](IcFieldSemantics semantics,
                                         int length_power,
                                         int mass_power,
                                         int time_power) {
        if (field.semantics != semantics ||
            field.length_power != length_power ||
            field.mass_power != mass_power ||
            field.time_power != time_power) {
          throw std::invalid_argument(
              "IcManifest field has an inconsistent physical-dimension contract: " +
              field.dataset_path);
        }
      };
      if (field.dataset_path.ends_with("/Coordinates") ||
          field.dataset_path == "/Header/BoxSize") {
        require_dimension(IcFieldSemantics::kCoordinate, 1, 0, 0);
        const double expected_frame_exponent =
            field.coordinate_frame == IcCoordinateFrame::kPhysical ? -1.0 : 0.0;
        if (field.frame_scale_factor_exponent != expected_frame_exponent) {
          throw std::invalid_argument(
              "IcManifest coordinate frame transform is inconsistent: " +
              field.dataset_path);
        }
      } else if (field.dataset_path.ends_with("/Velocities")) {
        require_dimension(IcFieldSemantics::kVelocity, 1, 0, -1);
      } else if (field.dataset_path.ends_with("/Density")) {
        require_dimension(IcFieldSemantics::kIntensive, -3, 1, 0);
        const double expected_frame_exponent =
            field.coordinate_frame == IcCoordinateFrame::kPhysical ? 3.0 : 0.0;
        if (field.frame_scale_factor_exponent != expected_frame_exponent) {
          throw std::invalid_argument(
              "IcManifest density frame transform is inconsistent");
        }
      } else if (field.dataset_path.ends_with("/InternalEnergy")) {
        require_dimension(IcFieldSemantics::kSpecific, 2, 0, -2);
      } else if (field.dataset_path.ends_with("/BH_Mdot")) {
        require_dimension(IcFieldSemantics::kIntensive, 0, 1, -1);
        if (field.frame_scale_factor_exponent != 0.0) {
          throw std::invalid_argument(
              "IcManifest black-hole accretion must not inherit coordinate-frame scaling");
        }
      } else if (field.dataset_path.ends_with("/Masses") ||
                 field.dataset_path.ends_with("/InitialMass") ||
                 field.dataset_path.ends_with("/BH_Mass") ||
                 field.dataset_path.ends_with("/LastHostMass") ||
                 field.dataset_path.ends_with("/CumulativeExchangedMass") ||
                 field.dataset_path == "/Header/MassTable") {
        require_dimension(IcFieldSemantics::kExtensive, 0, 1, 0);
      } else if (field.dataset_path.ends_with("/ParticleIDs") ||
                 field.dataset_path.ends_with("/ParentParticleIDs") ||
                 field.dataset_path.ends_with("/InjectionStep") ||
                 field.dataset_path.ends_with("/HostCellIndex")) {
        require_dimension(IcFieldSemantics::kIdentifier, 0, 0, 0);
      } else if (field.dataset_path.ends_with("/StellarFormationTime") ||
                 field.dataset_path.ends_with("/Metallicity") ||
                 field.dataset_path.ends_with("/MassFractionOfHost")) {
        require_dimension(IcFieldSemantics::kIntensive, 0, 0, 0);
      }
    }
    const bool is_velocity_field =
        field.semantics == IcFieldSemantics::kVelocity;
    const std::uint8_t expected_velocity_power = is_velocity_field ? 1U : 0U;
    if (field.velocity_convention_power != expected_velocity_power) {
      throw std::invalid_argument(
          "IcManifest velocity convention power must follow the field semantics rather than its dataset path: " +
          field.dataset_path);
    }
    if (is_velocity_field &&
        field.velocity_convention == IcVelocityConvention::kNotVelocity) {
      throw std::invalid_argument(
          "IcManifest velocity field requires a velocity convention");
    }
    if (!is_velocity_field &&
        field.velocity_convention != IcVelocityConvention::kNotVelocity) {
      throw std::invalid_argument(
          "IcManifest non-velocity field must not inherit a velocity-storage convention: " +
          field.dataset_path);
    }
  }
  std::unordered_set<std::string> missing_paths;
  for (const IcMissingFieldContract& contract :
       manifest.missing_field_contracts) {
    const std::string key = std::to_string(contract.source_file_index) + ":" +
        contract.field_path;
    if (contract.source_file_index >= file_count ||
        contract.field_path.empty() || contract.resolution.empty() ||
        !missing_paths.insert(key).second) {
      throw std::invalid_argument(
          "IcManifest missing-field contracts require unique paths and explicit resolutions");
    }
    if (!std::isfinite(contract.configured_value_code)) {
      throw std::invalid_argument(
          "IcManifest missing-field configured values must be finite");
    }
    if (contract.policy == IcMissingFieldPolicy::kReject) {
      throw std::invalid_argument(
          "IcManifest must not contain a resolved missing-field contract with reject policy");
    }
    if (contract.policy == IcMissingFieldPolicy::kReconstruct ||
        contract.policy == IcMissingFieldPolicy::kPreserveUnavailable) {
      throw std::invalid_argument(
          "IcManifest v4 does not support unresolved reconstruction or unavailable-sidecar contracts");
    }
  }
}


double icStoredToSiMultiplier(
    const IcFieldManifest& field,
    double hubble_param,
    double scale_factor) {
  if (!(field.base_unit_to_si > 0.0) || !(hubble_param > 0.0) ||
      !(scale_factor > 0.0)) {
    throw std::invalid_argument(
        "IC unit conversion requires positive base unit, h, and scale factor");
  }
  return field.base_unit_to_si *
      std::pow(hubble_param, field.hubble_exponent) *
      std::pow(scale_factor, field.scale_factor_exponent);
}

double icVelocityConventionMultiplier(
    IcVelocityConvention convention,
    double scale_factor) {
  if (!(scale_factor > 0.0)) {
    throw std::invalid_argument(
        "IC velocity conversion requires scale_factor > 0");
  }
  switch (convention) {
    case IcVelocityConvention::kNotVelocity:
    case IcVelocityConvention::kPhysicalPeculiar:
      return 1.0;
    case IcVelocityConvention::kSqrtAScaledPeculiar:
      return 1.0 / std::sqrt(scale_factor);
    case IcVelocityConvention::kGadgetArepoStoredPeculiar:
      return std::sqrt(scale_factor);
    case IcVelocityConvention::kComovingCoordinateRate:
      return scale_factor;
  }
  throw std::invalid_argument("unknown IC velocity convention");
}

double icTargetSiPerCode(
    const IcFieldManifest& field,
    const core::UnitSystem& target_units) {
  const auto integer_power = [](double base, int exponent) {
    if (!(base > 0.0) || !std::isfinite(base)) {
      throw std::invalid_argument(
          "IC target unit conversion requires positive finite base units");
    }
    const double value = std::pow(base, static_cast<double>(exponent));
    if (!(value > 0.0) || !std::isfinite(value)) {
      throw std::overflow_error("IC target unit power is non-finite");
    }
    return value;
  };
  const double target =
      integer_power(target_units.length_si_per_code, field.length_power) *
      integer_power(target_units.mass_si_per_code, field.mass_power) *
      integer_power(target_units.timeSiPerCode(), field.time_power);
  if (!(target > 0.0) || !std::isfinite(target)) {
    throw std::overflow_error("IC target SI-per-code multiplier is invalid");
  }
  return target;
}

double icFieldConversionMultiplier(
    const IcFieldManifest& field,
    const IcManifest& manifest,
    const core::UnitSystem& target_units) {
  double factor = icStoredToSiMultiplier(
      field, manifest.hubble_param, manifest.scale_factor);
  if (field.frame_scale_factor_exponent != 0.0) {
    factor *= std::pow(
        manifest.scale_factor, field.frame_scale_factor_exponent);
  }
  if (field.velocity_convention_power > 0U) {
    factor *= std::pow(
        icVelocityConventionMultiplier(
            field.velocity_convention, manifest.scale_factor),
        static_cast<double>(field.velocity_convention_power));
  }
  factor /= icTargetSiPerCode(field, target_units);
  if (!std::isfinite(factor)) {
    throw std::overflow_error("IC field conversion multiplier is non-finite");
  }
  return factor;
}

std::string serializeIcManifestJson(const IcManifest& manifest) {
  validateIcManifest(manifest);
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10);

  out << "{\n"
      << "  \"schema_name\": \"" << escapeJson(manifest.schema_name)
      << "\",\n"
      << "  \"schema_version\": " << manifest.schema_version << ",\n"
      << "  \"converter_version\": \""
      << escapeJson(manifest.converter_version) << "\",\n"
      << "  \"dialect\": \"" << dialectName(manifest.dialect) << "\",\n"
      << "  \"dialect_version\": \""
      << escapeJson(manifest.dialect_version) << "\",\n"
      << "  \"num_files_per_snapshot\": "
      << manifest.num_files_per_snapshot << ",\n";

  out << "  \"source_files\": [";
  for (std::size_t i = 0; i < manifest.source_files.size(); ++i) {
    out << (i == 0U ? "" : ", ") << '"'
        << escapeJson(manifest.source_files[i].generic_string()) << '"';
  }
  out << "],\n  \"source_provenance_ids\": ";
  writeStringArray(out, manifest.source_provenance_ids);
  out << ",\n  \"source_file_sizes_bytes\": ";
  writeNumericArray(out, manifest.source_file_sizes_bytes);
  out << ",\n  \"source_sha256\": ";
  writeStringArray(out, manifest.source_sha256);
  out << ",\n"
      << "  \"source_manifest_file\": \""
      << escapeJson(manifest.source_manifest_file) << "\",\n"
      << "  \"source_manifest_sha256\": \""
      << escapeJson(manifest.source_manifest_sha256) << "\",\n"
      << "  \"canonical_source_manifest_verified\": "
      << (manifest.canonical_source_manifest_verified ? "true" : "false")
      << ",\n"
      << "  \"canonical_source_manifest_sha256\": \""
      << escapeJson(manifest.canonical_source_manifest_sha256) << "\",\n"
      << "  \"original_header_attributes\": ";
  writeStringArray(out, manifest.original_header_attributes);

  out << ",\n  \"num_part_this_file\": [";
  for (std::size_t i = 0; i < manifest.num_part_this_file.size(); ++i) {
    if (i != 0U) {
      out << ", ";
    }
    writeNumericArray(out, manifest.num_part_this_file[i]);
  }
  out << "],\n  \"num_part_total\": ";
  writeNumericArray(out, manifest.num_part_total);
  out << ",\n  \"num_part_total_high_word\": ";
  writeNumericArray(out, manifest.num_part_total_high_word);
  out << ",\n  \"mass_table\": ";
  writeNumericArray(out, manifest.mass_table);
  out << ",\n"
      << "  \"box_size\": " << manifest.box_size << ",\n"
      << "  \"time\": " << manifest.scale_factor << ",\n"
      << "  \"redshift\": " << manifest.redshift << ",\n"
      << "  \"omega_matter\": " << manifest.omega_matter << ",\n"
      << "  \"omega_lambda\": " << manifest.omega_lambda << ",\n"
      << "  \"hubble_param\": " << manifest.hubble_param << ",\n"
      << "  \"species_policy\": [";
  for (std::size_t i = 0; i < manifest.species_policy.size(); ++i) {
    out << (i == 0U ? "" : ", ") << '"'
        << speciesPolicyName(manifest.species_policy[i]) << '"';
  }

  out << "],\n  \"fields\": [";
  for (std::size_t i = 0; i < manifest.fields.size(); ++i) {
    const IcFieldManifest& field = manifest.fields[i];
    out << (i == 0U ? "\n" : ",\n")
        << "    {\"source_file_index\": " << field.source_file_index
        << ", \"dataset_path\": \"" << escapeJson(field.dataset_path)
        << "\", \"selected_alias\": \"" << escapeJson(field.selected_alias)
        << "\", \"scalar_type\": \"" << escapeJson(field.scalar_type)
        << "\", \"scalar_class\": \"" << scalarClassName(field.scalar_class)
        << "\", \"byte_width\": " << static_cast<unsigned>(field.byte_width)
        << ", \"is_signed\": " << (field.is_signed ? "true" : "false")
        << ", \"byte_order\": \"" << byteOrderName(field.byte_order)
        << "\", \"rank\": " << static_cast<unsigned>(field.rank)
        << ", \"dimensions\": ";
    writeNumericArray(out, field.dimensions);
    out << ", \"record_count\": " << field.record_count
        << ", \"base_unit_to_si\": " << field.base_unit_to_si
        << ", \"hubble_exponent\": " << field.hubble_exponent
        << ", \"scale_factor_exponent\": " << field.scale_factor_exponent
        << ", \"length_power\": " << static_cast<int>(field.length_power)
        << ", \"mass_power\": " << static_cast<int>(field.mass_power)
        << ", \"time_power\": " << static_cast<int>(field.time_power)
        << ", \"frame_scale_factor_exponent\": "
        << field.frame_scale_factor_exponent
        << ", \"velocity_convention_power\": "
        << static_cast<unsigned>(field.velocity_convention_power)
        << ", \"coordinate_frame\": \"" << frameName(field.coordinate_frame)
        << "\", \"velocity_convention\": \""
        << velocityConventionName(field.velocity_convention)
        << "\", \"semantics\": \"" << semanticsName(field.semantics)
        << "\", \"disposition\": \"" << dispositionName(field.disposition)
        << "\", \"source_unit\": \"" << escapeJson(field.source_unit)
        << "\", \"target_unit\": \"" << escapeJson(field.target_unit)
        << "\", \"conversion_equation\": \""
        << escapeJson(field.conversion_equation) << "\"}";
  }
  out << (manifest.fields.empty() ? "" : "\n") << "  ],\n";

  out << "  \"missing_field_contracts\": [";
  for (std::size_t i = 0; i < manifest.missing_field_contracts.size(); ++i) {
    const IcMissingFieldContract& contract =
        manifest.missing_field_contracts[i];
    out << (i == 0U ? "\n" : ",\n")
        << "    {\"source_file_index\": " << contract.source_file_index
        << ", \"field_path\": \"" << escapeJson(contract.field_path)
        << "\", \"policy\": \"" << missingFieldPolicyName(contract.policy)
        << "\", \"configured_value_code\": "
        << contract.configured_value_code << ", \"resolution\": \""
        << escapeJson(contract.resolution) << "\"}";
  }
  out << (manifest.missing_field_contracts.empty() ? "" : "\n")
      << "  ],\n";

  const auto write_named_strings = [&](std::string_view name,
                                       const std::vector<std::string>& values,
                                       bool final = false) {
    out << "  \"" << name << "\": ";
    writeStringArray(out, values);
    out << (final ? "\n" : ",\n");
  };
  write_named_strings("defaulted_fields", manifest.defaulted_fields);
  write_named_strings("converted_fields", manifest.converted_fields);
  write_named_strings("dropped_fields", manifest.dropped_fields);
  write_named_strings("rejected_fields", manifest.rejected_fields);
  write_named_strings(
      "preserved_auxiliary_fields", manifest.preserved_auxiliary_fields);
  write_named_strings("conversion_equations", manifest.conversion_equations);
  write_named_strings("warnings", manifest.warnings, true);
  out << "}\n";
  return out.str();
}

IcManifest deserializeIcManifestJson(std::string_view json_text) {
  if (json_text.size() > kMaxManifestJsonBytes) {
    throw std::length_error("IC manifest exceeds bounded JSON byte budget");
  }
  const JsonValue root = JsonParser(json_text).parse();
  IcManifest manifest;
  manifest.schema_name =
      asString(member(root, "schema_name"), "schema_name");
  manifest.schema_version = checkedU64Narrow<std::uint32_t>(
      asU64(member(root, "schema_version"), "schema_version"),
      "schema_version");
  manifest.converter_version =
      asString(member(root, "converter_version"), "converter_version");
  manifest.dialect = parseDialect(
      asString(member(root, "dialect"), "dialect"));
  manifest.dialect_version =
      asString(member(root, "dialect_version"), "dialect_version");
  manifest.num_files_per_snapshot = checkedU64Narrow<std::uint32_t>(
      asU64(
          member(root, "num_files_per_snapshot"),
          "num_files_per_snapshot"),
      "num_files_per_snapshot");

  for (const JsonValue& value :
       asArray(member(root, "source_files"), "source_files")) {
    manifest.source_files.emplace_back(asString(value, "source_files"));
  }
  manifest.source_provenance_ids = stringArray(
      member(root, "source_provenance_ids"), "source_provenance_ids");
  for (const JsonValue& value : asArray(
           member(root, "source_file_sizes_bytes"),
           "source_file_sizes_bytes")) {
    manifest.source_file_sizes_bytes.push_back(
        asU64(value, "source_file_sizes_bytes"));
  }
  manifest.source_sha256 =
      stringArray(member(root, "source_sha256"), "source_sha256");
  manifest.source_manifest_file = asString(
      member(root, "source_manifest_file"), "source_manifest_file");
  manifest.source_manifest_sha256 = asString(
      member(root, "source_manifest_sha256"), "source_manifest_sha256");
  manifest.canonical_source_manifest_verified = asBool(
      member(root, "canonical_source_manifest_verified"),
      "canonical_source_manifest_verified");
  manifest.canonical_source_manifest_sha256 = asString(
      member(root, "canonical_source_manifest_sha256"),
      "canonical_source_manifest_sha256");
  manifest.original_header_attributes = stringArray(
      member(root, "original_header_attributes"),
      "original_header_attributes");

  for (const JsonValue& row : asArray(
           member(root, "num_part_this_file"), "num_part_this_file")) {
    const auto& values = asArray(row, "num_part_this_file row");
    if (values.size() != 6U) {
      throw std::invalid_argument(
          "num_part_this_file rows require six values");
    }
    std::array<std::uint64_t, 6> counts{};
    for (std::size_t i = 0; i < counts.size(); ++i) {
      counts[i] = asU64(values[i], "num_part_this_file");
    }
    manifest.num_part_this_file.push_back(counts);
  }

  const auto fill_u64_six = [&](std::string_view name, auto& target) {
    const auto& values = asArray(member(root, name), name);
    if (values.size() != target.size()) {
      throw std::invalid_argument(
          std::string(name) + " requires six values");
    }
    using TargetValue = typename std::remove_reference_t<decltype(target)>::value_type;
    for (std::size_t i = 0; i < target.size(); ++i) {
      if constexpr (std::is_same_v<TargetValue, std::uint64_t>) {
        target[i] = asU64(values[i], name);
      } else {
        target[i] = checkedU64Narrow<TargetValue>(asU64(values[i], name), name);
      }
    }
  };
  fill_u64_six("num_part_total", manifest.num_part_total);
  fill_u64_six(
      "num_part_total_high_word", manifest.num_part_total_high_word);

  const auto& mass_table =
      asArray(member(root, "mass_table"), "mass_table");
  if (mass_table.size() != manifest.mass_table.size()) {
    throw std::invalid_argument("mass_table requires six values");
  }
  for (std::size_t i = 0; i < manifest.mass_table.size(); ++i) {
    manifest.mass_table[i] = asDouble(mass_table[i], "mass_table");
  }

  manifest.box_size = asDouble(member(root, "box_size"), "box_size");
  manifest.scale_factor = asDouble(member(root, "time"), "time");
  manifest.redshift = asDouble(member(root, "redshift"), "redshift");
  manifest.omega_matter =
      asDouble(member(root, "omega_matter"), "omega_matter");
  manifest.omega_lambda =
      asDouble(member(root, "omega_lambda"), "omega_lambda");
  manifest.hubble_param =
      asDouble(member(root, "hubble_param"), "hubble_param");

  const auto& species_policy =
      asArray(member(root, "species_policy"), "species_policy");
  if (species_policy.size() != manifest.species_policy.size()) {
    throw std::invalid_argument("species_policy requires six values");
  }
  for (std::size_t i = 0; i < manifest.species_policy.size(); ++i) {
    manifest.species_policy[i] =
        parseSpeciesPolicy(asString(species_policy[i], "species_policy"));
  }

  for (const JsonValue& item :
       asArray(member(root, "fields"), "fields")) {
    IcFieldManifest field;
    field.source_file_index = checkedU64Narrow<std::uint32_t>(
        asU64(member(item, "source_file_index"), "source_file_index"),
        "source_file_index");
    field.dataset_path =
        asString(member(item, "dataset_path"), "dataset_path");
    field.selected_alias =
        asString(member(item, "selected_alias"), "selected_alias");
    field.scalar_type =
        asString(member(item, "scalar_type"), "scalar_type");
    field.scalar_class = parseScalarClass(
        asString(member(item, "scalar_class"), "scalar_class"));
    field.byte_width = checkedU64Narrow<std::uint8_t>(
        asU64(member(item, "byte_width"), "byte_width"), "byte_width");
    field.is_signed = asBool(member(item, "is_signed"), "is_signed");
    field.byte_order = parseByteOrder(
        asString(member(item, "byte_order"), "byte_order"));
    field.rank = checkedU64Narrow<std::uint8_t>(
        asU64(member(item, "rank"), "rank"), "rank");
    for (const JsonValue& dimension :
         asArray(member(item, "dimensions"), "dimensions")) {
      field.dimensions.push_back(asU64(dimension, "dimensions"));
    }
    field.record_count =
        asU64(member(item, "record_count"), "record_count");
    field.base_unit_to_si =
        asDouble(member(item, "base_unit_to_si"), "base_unit_to_si");
    field.hubble_exponent =
        asDouble(member(item, "hubble_exponent"), "hubble_exponent");
    field.scale_factor_exponent = asDouble(
        member(item, "scale_factor_exponent"), "scale_factor_exponent");
    field.length_power = checkedI64Narrow<std::int8_t>(
        asI64(member(item, "length_power"), "length_power"),
        "length_power");
    field.mass_power = checkedI64Narrow<std::int8_t>(
        asI64(member(item, "mass_power"), "mass_power"),
        "mass_power");
    field.time_power = checkedI64Narrow<std::int8_t>(
        asI64(member(item, "time_power"), "time_power"),
        "time_power");
    field.frame_scale_factor_exponent = asDouble(
        member(item, "frame_scale_factor_exponent"),
        "frame_scale_factor_exponent");
    field.velocity_convention_power = checkedU64Narrow<std::uint8_t>(
        asU64(
            member(item, "velocity_convention_power"),
            "velocity_convention_power"),
        "velocity_convention_power");
    field.coordinate_frame = parseFrame(
        asString(member(item, "coordinate_frame"), "coordinate_frame"));
    field.velocity_convention = parseVelocityConvention(asString(
        member(item, "velocity_convention"), "velocity_convention"));
    field.semantics = parseSemantics(
        asString(member(item, "semantics"), "semantics"));
    field.disposition = parseDisposition(
        asString(member(item, "disposition"), "disposition"));
    field.source_unit =
        asString(member(item, "source_unit"), "source_unit");
    field.target_unit =
        asString(member(item, "target_unit"), "target_unit");
    field.conversion_equation = asString(
        member(item, "conversion_equation"), "conversion_equation");
    manifest.fields.push_back(std::move(field));
  }

  for (const JsonValue& item : asArray(
           member(root, "missing_field_contracts"),
           "missing_field_contracts")) {
    IcMissingFieldContract contract;
    contract.source_file_index = checkedU64Narrow<std::uint32_t>(
        asU64(member(item, "source_file_index"), "source_file_index"),
        "source_file_index");
    contract.field_path =
        asString(member(item, "field_path"), "field_path");
    contract.policy = parseMissingFieldPolicy(
        asString(member(item, "policy"), "policy"));
    contract.configured_value_code = asDouble(
        member(item, "configured_value_code"), "configured_value_code");
    contract.resolution =
        asString(member(item, "resolution"), "resolution");
    manifest.missing_field_contracts.push_back(std::move(contract));
  }

  manifest.defaulted_fields = stringArray(
      member(root, "defaulted_fields"), "defaulted_fields");
  manifest.converted_fields = stringArray(
      member(root, "converted_fields"), "converted_fields");
  manifest.dropped_fields =
      stringArray(member(root, "dropped_fields"), "dropped_fields");
  manifest.rejected_fields =
      stringArray(member(root, "rejected_fields"), "rejected_fields");
  manifest.preserved_auxiliary_fields = stringArray(
      member(root, "preserved_auxiliary_fields"),
      "preserved_auxiliary_fields");
  manifest.conversion_equations = stringArray(
      member(root, "conversion_equations"), "conversion_equations");
  manifest.warnings = stringArray(member(root, "warnings"), "warnings");
  validateIcManifest(manifest);
  return manifest;
}

IcManifest readIcManifestJson(const std::filesystem::path& input_path) {
  std::error_code size_error;
  const std::uintmax_t file_bytes = std::filesystem::file_size(input_path, size_error);
  if (size_error) {
    throw std::runtime_error(
        "failed to inspect IC manifest size: " + input_path.string() +
        ": " + size_error.message());
  }
  if (file_bytes > kMaxManifestJsonBytes) {
    throw std::length_error(
        "IC manifest exceeds bounded JSON byte budget: " + input_path.string());
  }
  std::ifstream input(input_path, std::ios::binary);
  if (!input) {
    throw std::runtime_error(
        "failed to open IC manifest: " + input_path.string());
  }
  std::string text(static_cast<std::size_t>(file_bytes), '\0');
  if (!text.empty()) {
    input.read(text.data(), static_cast<std::streamsize>(text.size()));
  }
  if (!input || static_cast<std::size_t>(input.gcount()) != text.size()) {
    throw std::runtime_error(
        "failed to read complete IC manifest: " + input_path.string());
  }
  return deserializeIcManifestJson(text);
}

void writeIcManifestJson(
    const IcManifest& manifest,
    const std::filesystem::path& output_path) {
  internal::writeTextFileTransactionally(
      output_path,
      serializeIcManifestJson(manifest),
      internal::FileDurability::kDurablePublication);
}

}  // namespace cosmosim::io

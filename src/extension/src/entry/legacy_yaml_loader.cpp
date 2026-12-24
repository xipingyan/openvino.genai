// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Isolated legacy YAML front-end — implementation. The only translation unit that references yaml-cpp.

#include "entry/legacy_yaml_loader.hpp"

#include "engine/core/exceptions.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {
namespace ext {

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Scalar resolution: PyYAML's implicit resolver table, transcribed.
// ---------------------------------------------------------------------------------------------------------------
//
// The AST must equal yaml.safe_load() on every input, so the rules are PyYAML's YAML 1.1 coercions
// (yaml/resolver.py + yaml/constructor.py), not the YAML 1.2 core schema. The spellings that diverge, and are pinned
// by the parity tests:
//   .5 / 2. / 1.0e+3 / 2:30          -> numbers
//   1e-5 / 1.5e3 / -.5 / +.5 / 1e3   -> strings (the float resolver needs a digit before '.', which must come before
//                                       any exponent, and the exponent sign is mandatory: 1.0e+3, never 1.0e3)
//   0x10 / 017 / 0b1010 / 1_000      -> ints 16 / 15 / 10 / 1000;  0o17 and 08 -> strings;  0012 -> int 10 (YAML 1.1
//                                       octal);  1:30 -> int 90
//   yes / off                        -> bools;  y / n -> strings (PyYAML drops the single-letter YAML 1.1 bools)
//   !!float 10 / !!int '010'         -> a standard tag written in the document re-casts its scalar (10.0 / 8)
// Underscores follow "whatever Python's int()/float() accept", quirks included (1__0 -> 10, 0x_1 -> 1, 1.5_ -> 1.5).

enum class ImplicitType { Str, Null, Bool, Int, Float };

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

/// Whether [begin, begin + count) holds a decimal run with no exponent (the integer part of a number).
bool all_digits(const std::string& text, std::size_t begin, std::size_t end) {
    if (begin >= end) {
        return false;
    }
    for (std::size_t i = begin; i < end; ++i) {
        if (!is_digit(text[i])) {
            return false;
        }
    }
    return true;
}

/// PyYAML float (yaml/resolver.py, class Resolver), one regexp covering all five alternatives:
///   ^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?   |   # 1.5 / 1.5e+3 / 2.
///       \.[0-9][0-9_]*(?:[eE][-+][0-9]+)?                     |   # .5 / .5e+3     (no sign)
///       [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*          |   # 1:30.5        (sexagesimal)
///       [-+]?\.(?:inf|Inf|INF)                               |   # .inf / -.inf
///       \.(?:nan|NaN|NAN))$                                      # .nan          (no sign)
bool is_pyyaml_float(const std::string& text) {
    const std::size_t n = text.size();
    if (n == 0) {
        return false;
    }
    const bool signed_form = text[0] == '+' || text[0] == '-';
    const std::size_t body = signed_form ? 1 : 0;

    // .inf / -.inf / .nan
    const std::string tail = text.substr(body);
    auto is_one_of = [&tail](std::initializer_list<const char*> spellings) {
        for (const char* spelling : spellings) {
            if (tail == spelling) {
                return true;
            }
        }
        return false;
    };
    if (signed_form ? is_one_of({".inf", ".Inf", ".INF"})
                    : is_one_of({".inf", ".Inf", ".INF", ".nan", ".NaN", ".NAN"})) {
        return true;
    }

    // '[eE][-+][0-9]+': the exponent sign is mandatory, so 1.0e3 is a string while 1.0e+3 is a float.
    std::size_t i = n;
    // '[eE][-+][0-9]+': the exponent sign is mandatory, so 1.0e3 is a string while 1.0e+3 is a float.
    auto digits_and_underscores = [&](std::size_t& pos) {
        while (pos < n && (is_digit(text[pos]) || text[pos] == '_')) {
            ++pos;
        }
    };
    auto exponent = [&](std::size_t pos) {
        if (pos >= n || (text[pos] != 'e' && text[pos] != 'E')) {
            return pos;
        }
        std::size_t probe = pos + 1;
        if (probe >= n || (text[probe] != '+' && text[probe] != '-')) {
            return pos;  // not an exponent: the caller then rejects the trailing characters
        }
        ++probe;
        const std::size_t digits_begin = probe;
        while (probe < n && is_digit(text[probe])) {
            ++probe;
        }
        return probe == digits_begin ? pos : probe;
    };
    // The alternatives are alternatives of one ^...$ regexp, so a shape that does not reach the end of the scalar makes
    // the whole match fail (no prefix success) -- exactly what the try_* helpers below report.
    auto try_decimal = [&](std::size_t pos) {
        // [-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+][0-9]+)?
        if (!(pos < n && is_digit(text[pos]))) {
            return false;
        }
        digits_and_underscores(pos);
        if (pos >= n || text[pos] != '.') {
            return false;
        }
        ++pos;
        digits_and_underscores(pos);
        i = exponent(pos);
        return i == n;
    };
    auto try_leading_dot = [&](std::size_t pos) {
        // \.[0-9][0-9_]*(?:[eE][-+][0-9]+)?  -- no sign: the sign belongs to the [-+]?\.[0-9]* branch only
        if (signed_form || !(pos < n && text[pos] == '.')) {
            return false;
        }
        ++pos;
        if (!(pos < n && is_digit(text[pos]))) {
            return false;
        }
        digits_and_underscores(pos);
        i = exponent(pos);
        return i == n;
    };
    auto try_sexagesimal = [&](std::size_t pos) {
        // [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*   -- the only alternative with more than one way to split, so it
        // is matched with an explicit backtracking search over the group boundaries.
        // (?::[0-5]?[0-9])+\.[0-9_]* from a digit run already consumed: an explicit search over the group boundaries,
        // because '[0-5]?' makes '3' followed by ':' splittable either way (1:2:3.4).
        struct Search {
            const std::string& text;
            std::size_t n;
            bool found = false;
            bool groups(std::size_t pos) {
                // Stop repeating here: '\.[0-9_]*' must consume the rest of the scalar.
                if (pos < n && text[pos] == '.') {
                    std::size_t probe = pos + 1;
                    while (probe < n && (is_digit(text[probe]) || text[probe] == '_')) {
                        ++probe;
                    }
                    if (probe == n) {
                        return true;
                    }
                }
                return group(pos);  // or take one more (?:...)
            }
            bool group(std::size_t pos) {
                if (pos >= n || text[pos] != ':') {
                    return false;
                }
                ++pos;
                if (pos < n && text[pos] >= '0' && text[pos] <= '5' && pos + 1 < n && is_digit(text[pos + 1]) &&
                    groups(pos + 2)) {
                    return true;  // [0-5] took a digit
                }
                return pos < n && is_digit(text[pos]) && groups(pos + 1);  // [0-5]? matched nothing
            }
        } search{text, n};
        if (!(pos < n && is_digit(text[pos]))) {
            return false;
        }
        digits_and_underscores(pos);
        if (!search.groups(pos)) {
            return false;
        }
        i = n;
        return true;
    };
    if (!(try_decimal(body) || try_leading_dot(body) || try_sexagesimal(body))) {
        return false;
    }
    if (i < n && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        if (i >= n || (text[i] != '+' && text[i] != '-')) {
            return false;
        }
        ++i;
        const std::size_t digits_begin = i;
        while (i < n && is_digit(text[i])) {
            ++i;
        }
        if (i == digits_begin) {
            return false;
        }
    }
    return i == n;
}

/// PyYAML int, transcribed from yaml/resolver.py (Resolver.add_implicit_resolver + the SafeConstructor
/// additions). The alternatives are indexed by their first character, exactly as PyYAML stores them:
///   '+-0123456789'  ^[-+]?0b[0-1_]+$ | ^[-+]?0[0-7_]+$ | ^[-+]?(?:0|[1-9][0-9_]*)$
///   '+-0123456789'  ^[-+]?0x[0-9a-fA-F_]+$ (capital-only prefixes like 0B/0X are NOT YAML 1.1)
///   '+-123456789'   ^[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+$
bool is_pyyaml_int(const std::string& text) {
    const std::size_t n = text.size();
    std::size_t i = (!text.empty() && (text[0] == '+' || text[0] == '-')) ? 1 : 0;
    if (i >= n) {
        return false;
    }
    auto run = [&](auto&& accept) {
        const std::size_t begin = i;
        while (i < n && accept(text[i])) {
            ++i;
        }
        return i > begin;
    };
    const auto is_bin = [](char c) { return c == '0' || c == '1' || c == '_'; };
    const auto is_oct = [](char c) { return (c >= '0' && c <= '7') || c == '_'; };
    const auto is_dec = [](char c) { return is_digit(c) || c == '_'; };
    const auto is_hex = [](char c) {
        return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == '_';
    };

    if (text[i] == '0' && i + 1 < n && text[i + 1] == 'b') {
        i += 2;
        return run(is_bin) && i == n;
    }
    if (text[i] == '0' && i + 1 < n && text[i + 1] == 'x') {
        i += 2;
        return run(is_hex) && i == n;
    }
    if (text[i] == '0' && i + 1 < n && is_oct(text[i + 1])) {
        run(is_oct);
        return i == n;
    }
    if (text[i] == '0') {
        ++i;
        if (i < n && text[i] >= '1' && text[i] <= '9') {  // (?:0|[1-9][0-9_]*)
            run(is_dec);
        }
        return i == n;
    }
    if (text[i] >= '1' && text[i] <= '9') {
        run(is_dec);
        if (i == n) {
            return true;
        }
        while (i < n && text[i] == ':') {  // (?::[0-5]?[0-9])+
            ++i;
            if (i < n && text[i] >= '0' && text[i] <= '5' && i + 1 < n && is_digit(text[i + 1])) {
                i += 2;  // [0-5]? took the first digit, [0-9] the second
            } else if (i < n && is_digit(text[i])) {
                ++i;  // [0-5]? matched nothing
            } else {
                return false;
            }
        }
        return i == n;
    }
    return false;
}

/// Digits of `text` as Python's int(text, base) accepts them: '_' separators (leading, doubled and trailing ones
/// included, which Python tolerates) and, for base 8, any of the YAML 1.1 octal digits -- `normalized` is Python's
/// literal with its '0o'/'0x'/'0b' prefix removed, so `08` (a normalized 8) is rejected here and PyYAML then keeps the
/// original text as a string.
/// Result of transcribing Python's int(text, base), mirroring the ways PyYAML's constructor can react to a scalar:
///   Ok          the int
///   Empty       no digits at all ('0b', '-0x'): PyYAML calls int('', base), the ValueError escapes and a plain scalar
///               such as '0b' therefore makes yaml.safe_load() fail
///   InvalidDigit an out-of-range digit ('08' read as a YAML 1.1 octal): PyYAML catches the ValueError and keeps the
///               original text as a string
///   OutOfRange  a Python int beyond int64 (Python has no limit; JSON does)
enum class IntParse { Ok, Empty, InvalidDigit, OutOfRange };

IntParse python_int_parse(const std::string& normalized, int base, std::int64_t& out) {
    std::string digits;
    for (char c : normalized) {
        if (c != '_') {
            digits.push_back(c);
        }
    }
    // The sign is part of the direction callers pass to int() themselves (the octal and sexagesimal branches keep it),
    // so the magnitude limit has to account for every '-' that is still in `digits`.
    bool negative = false;
    std::size_t i = 0;
    if (!digits.empty() && (digits[0] == '+' || digits[0] == '-')) {
        negative = digits[0] == '-';
        i = 1;
    }
    if (i >= digits.size()) {
        return IntParse::Empty;
    }
    // A value that does not fit int64 is "too large for a JSON integer": the caller keeps the string form instead.
    // int64 min (-9223372036854775808) is reachable only through the negative limit, so INT64_MIN must not overflow.
    const std::uint64_t limit = negative ? static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1u
                                         : static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    std::uint64_t value = 0;
    for (; i < digits.size(); ++i) {
        const char c = digits[i];
        int digit = -1;
        if (is_digit(c)) {
            digit = c - '0';
        } else if (c >= 'a' && c <= 'z') {
            digit = c - 'a' + 10;
        } else if (c >= 'A' && c <= 'Z') {
            digit = c - 'A' + 10;
        }
        if (digit < 0 || digit >= base) {
            return IntParse::InvalidDigit;
        }
        if (value > (limit - static_cast<std::uint64_t>(digit)) / static_cast<std::uint64_t>(base)) {
            return IntParse::OutOfRange;
        }
        value = value * static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(digit);
    }
    if (negative) {
        out = value == limit ? std::numeric_limits<std::int64_t>::min() : -static_cast<std::int64_t>(value);
    } else {
        out = static_cast<std::int64_t>(value);
    }
    return IntParse::Ok;
}

/// The value a PyYAML int scalar becomes (SafeConstructor.construct_yaml_int), including the two ways it does not
/// produce a number: PyYAML lets a Python ValueError escape (a bare '0b', an out-of-range octal digit), and a Python int
/// is unbounded, so a value outside int64 is reported separately.
enum class IntBuild { Ok, Empty, InvalidDigit, OutOfRange };

IntBuild python_build_int(const std::string& text, std::int64_t& out) {
    std::string body = text;
    bool negative = false;
    if (!body.empty() && (body[0] == '+' || body[0] == '-')) {
        negative = body[0] == '-';
        body.erase(body.begin());
    }
    auto signed_result = [negative](std::int64_t value) {
        return negative ? -value : value;
    };
    // `negate_number`: the parsed magnitude still needs the scalar's sign applied (the radix branches parse an
    // unsigned body). The decimal branch parses the sign itself, so that int('-9223372036854775808') stays inside int64.
    auto apply = [&](IntParse status, bool negate_number) {
        switch (status) {
        case IntParse::Ok:
            out = negate_number ? signed_result(out) : out;
            return IntBuild::Ok;
        case IntParse::Empty:
            return IntBuild::Empty;
        case IntParse::InvalidDigit:
            return IntBuild::InvalidDigit;
        case IntParse::OutOfRange:
        default:
            return IntBuild::OutOfRange;
        }
    };
    if (body.size() > 1 && body[0] == '0' && body[1] == 'b') {
        return apply(python_int_parse(body.substr(2), 2, out), true);
    }
    if (body.size() > 1 && body[0] == '0' && body[1] == 'x') {
        return apply(python_int_parse(body.substr(2), 16, out), true);
    }
    if (body.size() > 1 && body[0] == '0') {  // YAML 1.1 octal of the unsigned body, then the sign
        return apply(python_int_parse(body, 8, out), true);
    }
    if (body.find(':') != std::string::npos) {
        // Sexagesimal, base 60. PyYAML applies the scalar's sign to the whole magnitude:
        // '-1:30' -> -(1 * 60 + 30) = -90.
        const std::uint64_t limit = negative
                                        ? static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1u
                                        : static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        std::uint64_t total = 0;
        std::size_t begin = 0;
        while (true) {
            const std::size_t end = body.find(':', begin);
            const std::string segment =
                body.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
            std::int64_t value = 0;
            const IntParse status = python_int_parse(segment, 10, value);
            if (status != IntParse::Ok) {
                return apply(status, false);
            }
            const auto mag = static_cast<std::uint64_t>(value);
            if (mag > limit || total > (limit - mag) / 60u) {
                return IntBuild::OutOfRange;
            }
            total = total * 60u + mag;
            if (end == std::string::npos) {
                break;
            }
            begin = end + 1;
        }
        if (negative) {
            out = total == limit ? std::numeric_limits<std::int64_t>::min() : -static_cast<std::int64_t>(total);
        } else {
            out = static_cast<std::int64_t>(total);
        }
        return IntBuild::Ok;
    }
    // Decimal: the sign stays in the text, so the int64 range check sees int('-9223372036854775808') and accepts int64
    // min (stripping it first would compare every value against the positive limit).
    return apply(python_int_parse(std::string(negative ? "-" : "") + body, 10, out), false);
}

/// Parses one number the way Python's float() does.
///
/// Design decision (documented in tests/entry/legacy_yaml_loader_tests.cpp): a value that PyYAML turns into an int of
/// its unbounded type but that does not fit int64 (9223372036854775808, 12345678901234567890, |x| > 1.797e308 for a
/// float) reaches the engine as its exact lexical string form, preserving the 17-significant-digit contract of GA-14),
/// because dropping a config value would be worse than keeping it as text the typed readers can reject with a message.
bool python_strtod_exact(const std::string& text, double& out) {
    if (text.empty()) {
        return false;
    }
    // Python's float(): strtod, so an underflow yields 0.0 and an overflow yields +-inf without raising -- unlike
    // PyYAML's int(), which is unbounded and therefore has no overflow at all.
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size()) {
        return false;
    }
    out = value;
    return true;
}

/// The double a PyYAML float scalar becomes (SafeConstructor.construct_yaml_float).
bool python_build_float(const std::string& text, double& out) {
    std::string body = text;
    for (char& c : body) {
        if (c == '_') {
            c = ' ';  // PyYAML normalises underscores to spaces, i.e. drops them
        }
    }
    body.erase(std::remove(body.begin(), body.end(), ' '), body.end());
    std::string normalized;
    for (char c : body) {
        normalized.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (normalized.find(".inf") != std::string::npos) {
        out = (!normalized.empty() && normalized[0] == '-') ? -std::numeric_limits<double>::infinity()
                                                            : std::numeric_limits<double>::infinity();
        return true;
    }
    if (normalized.find(".nan") != std::string::npos) {
        out = std::numeric_limits<double>::quiet_NaN();
        return true;
    }
    if (normalized.find(':') != std::string::npos) {
        // Sexagesimal float, base 60, with the sign prepended to every segment exactly as in the int case above:
        // '-1:30.5' -> float('-1') * 60 + float('-30.5') = -90.5.
        const char* const segment_sign = (!normalized.empty() && normalized[0] == '-') ? "-" : "";
        double total = 0.0;
        std::size_t begin = 0;
        while (true) {
            const std::size_t end = normalized.find(':', begin);
            const std::string segment =
                normalized.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
            double value = 0.0;
            if (!python_strtod_exact(std::string(segment_sign) + segment, value)) {
                return false;
            }
            total = total * 60.0 + value;
            if (end == std::string::npos) {
                break;
            }
            begin = end + 1;
        }
        out = total;
        return true;
    }
    return python_strtod_exact(normalized, out);
}

/// The implicit type PyYAML's resolver table gives a plain scalar (first match wins), Str when none matches.
ImplicitType implicit_type(const std::string& text) {
    if (text.empty() || text == "~" || text == "null" || text == "Null" || text == "NULL") {
        return ImplicitType::Null;
    }
    if (text == "yes" || text == "Yes" || text == "YES" || text == "no" || text == "No" || text == "NO" ||
        text == "true" || text == "True" || text == "TRUE" || text == "false" || text == "False" || text == "FALSE" ||
        text == "on" || text == "On" || text == "ON" || text == "off" || text == "Off" || text == "OFF") {
        return ImplicitType::Bool;
    }
    if (is_pyyaml_float(text)) {
        return ImplicitType::Float;
    }
    if (is_pyyaml_int(text)) {
        return ImplicitType::Int;
    }
    return ImplicitType::Str;
}

bool is_true_spelling(const std::string& text) {
    return text == "yes" || text == "Yes" || text == "YES" || text == "true" || text == "True" || text == "TRUE" ||
           text == "on" || text == "On" || text == "ON";
}

constexpr const char* kTagStr = "tag:yaml.org,2002:str";
constexpr const char* kTagNull = "tag:yaml.org,2002:null";
constexpr const char* kTagBool = "tag:yaml.org,2002:bool";
constexpr const char* kTagInt = "tag:yaml.org,2002:int";
constexpr const char* kTagFloat = "tag:yaml.org,2002:float";

/// Resolves one scalar exactly as PyYAML's SafeConstructor would.
///
/// yaml-cpp reports how a scalar was written through its tag: "?" is a plain (unquoted) scalar, the only form the
/// implicit resolvers see; "!" is a quoted or block scalar, always a string; anything else is a tag written in the
/// document. A standard YAML tag re-casts its scalar (!!float 10 -> 10.0, !!int '010' -> 8); an unknown application
/// tag (!mytag abc) keeps the content as text.
nlohmann::ordered_json resolve_scalar(const YAML::Node& node) {
    const std::string text = node.Scalar();
    const std::string tag = node.Tag();

    if (tag == "!") {
        return text;  // quoted / block: never resolved
    }

    ImplicitType type = ImplicitType::Str;
    const bool has_explicit_tag = !tag.empty() && tag != "?";
    if (has_explicit_tag) {
        if (tag == kTagStr || tag == "!!str") {
            return text;
        }
        if (tag == kTagNull || tag == "!!null") {
            return nlohmann::ordered_json(nullptr);
        }
        if (tag == kTagBool || tag == "!!bool") {
            return is_true_spelling(text);
        }
        if (tag == kTagInt || tag == "!!int") {
            type = ImplicitType::Int;
        } else if (tag == kTagFloat || tag == "!!float") {
            type = ImplicitType::Float;
        } else {
            // PyYAML's SafeLoader has no constructor for an application tag and fails the whole document; keeping the
            // text would make the JSON front-end accept a config the migration tool (yaml_to_json.py) cannot convert.
            throw YamlParseException("legacy pipeline config uses the unsupported YAML tag '" + tag +
                                     "'; PyYAML's safe_load() cannot construct it either.");
        }
    } else {
        type = implicit_type(text);
    }

    switch (type) {
    case ImplicitType::Null:
        return nlohmann::ordered_json(nullptr);
    case ImplicitType::Bool:
        return is_true_spelling(text);
    case ImplicitType::Int: {
        std::int64_t value = 0;
        switch (python_build_int(text, value)) {
        case IntBuild::Ok:
            return value;
        case IntBuild::Empty:
            // yaml.safe_load() raises here too ('0b' -> int('', 2)), so the front-ends stay in step on a broken config.
            throw YamlParseException("legacy pipeline config has an integer scalar '" + text +
                                     "' that PyYAML cannot construct (no digits).");
        case IntBuild::InvalidDigit:
        case IntBuild::OutOfRange:
        default:
            // PyYAML keeps the text of an unconstructible octal ('08'); beyond int64 it is kept for int64 parity: see
            // the note above python_strtod_exact().
            return text;
        }
    }
    case ImplicitType::Float: {
        double value = 0.0;
        return python_build_float(text, value) ? nlohmann::ordered_json(value) : nlohmann::ordered_json(text);
    }
    case ImplicitType::Str:
    default:
        return text;
    }
}

/// Maximum nesting depth of the converted AST: a self-referential alias (a: &a [*a]) composes to an infinitely deep
/// node, so the limit turns it into a diagnostic instead of a stack overflow.
constexpr int kMaxDepth = 64;

/// (line, column) of every node on the conversion path, typed as YAML::Mark reports them.
using EntryMark = std::pair<decltype(YAML::Mark::line), decltype(YAML::Mark::column)>;
using EntryStack = std::vector<EntryMark>;

/// Fails on a node that is already an ancestor of itself. yaml-cpp resolves an alias to the anchored node, whose Mark()
/// is the anchor's position (verified on yaml-cpp 0.8.0), so an entry on the current path with the same mark means the
/// document is cyclic.
void guard_cycle(const YAML::Node& node, const EntryStack& stack) {
    const YAML::Mark mark = node.Mark();
    for (const auto& entry : stack) {
        if (entry.first == mark.line && entry.second == mark.column) {
            throw YamlParseException("legacy pipeline config has a recursive alias at line " +
                                     std::to_string(mark.line + 1) + ", column " +
                                     std::to_string(mark.column + 1) + "; a JSON pipeline config must be a tree.");
        }
    }
}

nlohmann::ordered_json convert(const YAML::Node& node, EntryStack& stack, int depth);

nlohmann::ordered_json convert_children(const YAML::Node& node, EntryStack& stack, int depth) {
    switch (node.Type()) {
    case YAML::NodeType::Null:
        return nlohmann::ordered_json(nullptr);
    case YAML::NodeType::Scalar:
        return resolve_scalar(node);
    case YAML::NodeType::Sequence: {
        nlohmann::ordered_json array = nlohmann::ordered_json::array();
        for (std::size_t i = 0; i < node.size(); ++i) {
            array.push_back(convert(node[i], stack, depth + 1));
        }
        return array;
    }
    case YAML::NodeType::Map: {
        nlohmann::ordered_json object = nlohmann::ordered_json::object();
        for (auto it = node.begin(); it != node.end(); ++it) {
            if (it->first.IsScalar() && it->first.Tag() == "?" && it->first.Scalar() == "<<") {
                // PyYAML merges '<<: *anchor' into the mapping; a JSON AST has no merge key, so the front-ends would
                // diverge silently. Reject it, like the other "the two front-ends cannot agree" constructs.
                throw YamlParseException("legacy pipeline config uses a YAML merge key '<<', which PyYAML expands but "
                                         "a JSON pipeline config cannot express; spell the merged keys out.");
            }
            const nlohmann::ordered_json key = convert(it->first, stack, depth + 1);
            if (!key.is_string()) {
                throw YamlParseException("legacy pipeline config uses a non-string mapping key; JSON object keys "
                                         "must be strings.");
            }
            if (object.contains(key.get<std::string>())) {
                throw YamlParseException("legacy pipeline config declares duplicate key '" + key.get<std::string>() +
                                         "'.");
            }
            object[key.get<std::string>()] = convert(it->second, stack, depth + 1);
        }
        return object;
    }
    case YAML::NodeType::Undefined:
    default:
        return nlohmann::ordered_json(nullptr);
    }
}

nlohmann::ordered_json convert(const YAML::Node& node, EntryStack& stack, int depth) {
    if (depth > kMaxDepth) {
        throw YamlParseException("legacy pipeline config is nested deeper than " + std::to_string(kMaxDepth) +
                                 " levels; refusing to convert it.");
    }
    if (node.Type() == YAML::NodeType::Scalar || node.Type() == YAML::NodeType::Null ||
        node.Type() == YAML::NodeType::Undefined) {
        return convert_children(node, stack, depth);
    }
    guard_cycle(node, stack);
    const YAML::Mark mark = node.Mark();
    stack.emplace_back(mark.line, mark.column);
    struct PopScope {
        EntryStack& stack;
        ~PopScope() { stack.pop_back(); }
    } pop{stack};
    return convert_children(node, stack, depth);
}

// Rule G14: same Fail-Fast as the JSON core (json_config_utils.cpp reject_library_keys).
void reject_library_keys(const nlohmann::ordered_json& node, const std::string& where) {
    if (!node.is_object()) {
        return;
    }
    for (const char* key : {"model_provider_paths", "plugin"}) {
        if (node.contains(key)) {
            throw YamlParseException("Key '" + std::string(key) + "' is not allowed in " + where +
                                     " (rule G14: pipeline config must not reference dynamic libraries; load "
                                     "extensions with ov::genai::add_extension()).");
        }
    }
    const auto global_context = node.find("global_context");
    if (global_context != node.end()) {
        reject_library_keys(*global_context, "'global_context'");
    }
}

std::string config_label(const std::string& where) {
    return "'" + where + "'";
}

}  // namespace

nlohmann::ordered_json parse_legacy_yaml(const std::string& text, const std::string& where) {
    YAML::Node root;
    try {
        root = YAML::Load(text);
    } catch (const YAML::Exception& ex) {
        throw YamlParseException("legacy pipeline config " + config_label(where) + " is not valid YAML: " + ex.what());
    }
    if (root.IsNull() || !root.IsMap()) {
        throw YamlParseException("legacy pipeline config " + config_label(where) + " must be a YAML mapping.");
    }

    EntryStack stack;
    nlohmann::ordered_json ast = convert(root, stack, 0);
    reject_library_keys(ast, "the top level of " + config_label(where));
    return ast;
}

nlohmann::ordered_json load_legacy_yaml_file(const std::filesystem::path& path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(path.string());
    } catch (const YAML::Exception& ex) {
        throw YamlParseException("cannot load legacy pipeline config " + config_label(path.string()) + ": " + ex.what());
    }
    if (root.IsNull() || !root.IsMap()) {
        throw YamlParseException("legacy pipeline config " + config_label(path.string()) + " must be a YAML mapping.");
    }
    EntryStack stack;
    nlohmann::ordered_json ast = convert(root, stack, 0);
    reject_library_keys(ast, "the top level of " + config_label(path.string()));
    return ast;
}

}  // namespace ext
}  // namespace pipeline
}  // namespace ov

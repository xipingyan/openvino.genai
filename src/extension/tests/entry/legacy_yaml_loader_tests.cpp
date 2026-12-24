// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Tests of the JSON native core config utilities and of the isolated legacy YAML front-end (GA-3 / GA-14).
//
// The legacy half is compiled only when GENAI_EXT_WITH_LEGACY_YAML=ON; with it OFF the same binary asserts that a
// pure JSON build stays clean and that a .yaml config fails fast instead of being mis-parsed.

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engine/utils/json_cfg_auto_padding.hpp"
#include "engine/utils/json_config_utils.hpp"

#if defined(GENAI_EXT_WITH_LEGACY_YAML) && defined(LEGACY_YAML_FIXTURE_DIR)
#define GENAI_EXT_LEGACY_YAML_TESTS 1
#include "entry/legacy_yaml_loader.hpp"
#endif

namespace {

namespace fs = std::filesystem;

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.good()) << path;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

/// The canonical AST form both sides of the parity check are reduced to.
///
/// A plain json::operator== is NOT enough: nlohmann::json compares 2 == 2.0 as true, so an AST that silently turned an
/// integer into a double would pass. Every value is therefore wrapped into a tagged object that keeps its JSON type
/// ({i: 2} != {f: 2.0}), objects are key-sorted (PyYAML's json.dumps(sort_keys=True) does the same), and NaN/inf -- the
/// two doubles JSON cannot spell -- become the strings {f: "nan"} / {f: "inf"}, matching the oracle's representation.
nlohmann::ordered_json canonical(const nlohmann::json& node) {
    using nlohmann::ordered_json;
    if (node.is_object()) {
        ordered_json out = ordered_json::object();
        std::vector<std::string> keys;
        for (auto it = node.begin(); it != node.end(); ++it) {
            keys.push_back(it.key());
        }
        std::sort(keys.begin(), keys.end());
        for (const auto& key : keys) {
            out[key] = canonical(node.at(key));
        }
        return out;
    }
    if (node.is_array()) {
        ordered_json out = ordered_json::array();
        for (const auto& item : node) {
            out.push_back(canonical(item));
        }
        return out;
    }
    // One tag for integers: json.loads() turns a non-negative Python int into a uint64, the loader emits int64 for every
    // JSON integer (it is what the engine reads), and the value of a non-negative integer is the same either way.
    // Integer vs float is the distinction that matters and it is preserved: {i: 2} != {f: 2.0}.
    if (node.is_number_unsigned()) {
        return ordered_json{{"i", node.get<std::uint64_t>()}};
    }
    if (node.is_number_integer()) {
        return ordered_json{{"i", node.get<std::int64_t>()}};
    }
    if (node.is_number_float()) {
        const double value = node.get<double>();
        if (std::isnan(value)) {
            return ordered_json{{"f", "nan"}};
        }
        if (std::isinf(value)) {
            return ordered_json{{"f", value > 0 ? "inf" : "-inf"}};
        }
        return ordered_json{{"f", value}};
    }
    if (node.is_boolean()) {
        return ordered_json{{"b", node.get<bool>()}};
    }
    if (node.is_null()) {
        return ordered_json{{"n", true}};
    }
    return ordered_json{{"s", node.get<std::string>()}};
}

/// Runs the PyYAML AST oracle and reports how it ended.
struct OracleRun {
    int exit_code = -1;
    std::string output;
};

/// tools/../tests/python/yaml_to_json_oracle.py FIXTURE, i.e. json.dumps(yaml.safe_load(FIXTURE)).
/// Exit code 2 means "PyYAML is not installed" (the oracle is a test-only dependency); any other non-zero exit code is a
/// real failure and the caller fails the test instead of skipping it.
OracleRun python_oracle(const fs::path& fixture) {
    OracleRun run;
    if (std::string(PYTHON3_EXECUTABLE).empty() || std::string(YAML_TO_JSON_ORACLE).empty()) {
        run.exit_code = 2;  // no interpreter configured: treated like a missing PyYAML
        return run;
    }
    const std::string command = "\"" + std::string(PYTHON3_EXECUTABLE) + "\" \"" + YAML_TO_JSON_ORACLE + "\" \"" +
                                fixture.string() + "\"";
    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        run.exit_code = -1;
        return run;
    }
    std::string output;
    std::array<char, 4096> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    const int status = pclose(pipe);
    // Shell exit status -> the child's exit code (WIFEXITED / WEXITSTATUS from <sys/wait.h>).
    run.exit_code = (status != -1 && (status & 0x7f) == 0) ? ((status >> 8) & 0xff) : -1;
    run.output = output;
    return run;
}

/// Compares one fixture against PyYAML, skipping ONLY when PyYAML is missing (oracle exit code 2).
void expect_parity_with_pyyaml(const fs::path& fixture) {
    const OracleRun oracle = python_oracle(fixture);
    if (oracle.exit_code == 2) {
        GTEST_SKIP() << "PyYAML/Python3 not available (oracle exit code 2): the yaml_to_json.py oracle cannot run";
    }
    ASSERT_EQ(oracle.exit_code, 0) << "the yaml_to_json.py oracle failed (exit code " << oracle.exit_code
                                   << ") for " << fixture << "; PyYAML is installed, so this is a real difference";
    const auto expected = canonical(nlohmann::json::parse(oracle.output));
    const auto actual = canonical(ov::pipeline::ext::load_legacy_yaml_file(fixture));
    EXPECT_EQ(actual, expected) << "AST mismatch for " << fixture;
}

nlohmann::json minimal_config() {
    return nlohmann::json::parse(R"({
        "global_context": {"model_type": "demo"},
        "pipeline_modules": {
            "pipeline_params": {"type": "ParameterModule",
                                "outputs": [{"name": "x", "type": "OVTensor"}]},
            "scale_add": {"type": "ScaleAddModule",
                          "inputs": [{"name": "x", "type": "OVTensor", "source": "pipeline_params.x"}],
                          "outputs": [{"name": "y", "type": "OVTensor"}],
                          "params": {"scale": "2.0"}},
            "pipeline_result": {"type": "ResultModule",
                                "inputs": [{"name": "y", "type": "OVTensor", "source": "scale_add.y"}]}
        }
    })");
}

// ---------------------------------------------------------------------------------------------------------------
// JSON native core config utilities
// ---------------------------------------------------------------------------------------------------------------

TEST(JsonConfigUtils, LoadsPipelineModulesAndParams) {
    auto desc = ov::pipeline::utils::load_config_from_string(minimal_config().dump());
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->model_type, "demo");
    ASSERT_EQ(desc->main_pipeline_desc.count("scale_add"), 1u);
    const auto& scale_add = *desc->main_pipeline_desc.at("scale_add");
    EXPECT_EQ(scale_add.type_name, "ScaleAddModule");
    EXPECT_EQ(scale_add.device, "CPU");
    EXPECT_EQ(scale_add.params.at("scale"), "2.0");
    ASSERT_EQ(scale_add.inputs.size(), 1u);
    EXPECT_EQ(scale_add.inputs[0].source_module_name, "pipeline_params");
    EXPECT_EQ(scale_add.inputs[0].source_module_out_name, "x");
}

// GA-14 #1: a typed double property reaches module params with full precision instead of the 6 significant digits a
// float-formatted string would keep.
TEST(JsonConfigUtils, DoubleParamKeepsFullPrecision) {
    // The contract is a lossless round trip (GA-14), NOT a particular spelling: comparing the text to a hand-written
    // "%.17g" literal would break on any other rounding or on a different libc's formatter.
    for (const double precise : {0.123456789012345, 1.0 / 3.0, 2.2250738585072014e-308, 1.7976931348623157e308,
                                 -0.1, 1e-17}) {
        nlohmann::json config = minimal_config();
        config["pipeline_modules"]["scale_add"]["params"]["scale"] = precise;
        auto desc = ov::pipeline::utils::load_config_from_node(config);
        const std::string scale = desc->main_pipeline_desc.at("scale_add")->params.at("scale");
        EXPECT_EQ(std::stod(scale), precise) << scale;
        EXPECT_LT(std::abs(std::stod(scale) - precise), std::numeric_limits<double>::epsilon() * std::abs(precise))
            << scale;
    }
}

TEST(JsonConfigUtils, ComplexParamIsPreservedAsPlaceholder) {
    nlohmann::json config = minimal_config();
    config["pipeline_modules"]["scale_add"]["params"]["nested"] = {{"a", 1}};
    config["pipeline_modules"]["scale_add"]["params"]["list"] = nlohmann::json::array({1, 2});
    auto desc = ov::pipeline::utils::load_config_from_node(config);
    const auto& params = desc->main_pipeline_desc.at("scale_add")->params;
    EXPECT_EQ(params.at("nested"), "[Complex Value]");
    EXPECT_EQ(params.at("list"), "[Complex Value]");
}

TEST(JsonConfigUtils, AutoPaddingAddsIoModulesForSingleModulePipeline) {
    nlohmann::json config = {
        {"global_context", {{"model_type", "demo"}}},
        {"pipeline_modules",
         {{"only", {{"type", "ScaleAddModule"},
                    {"inputs", {{{"name", "x"}, {"type", "OVTensor"}}}},
                    {"outputs", {{{"name", "y"}, {"type", "OVTensor"}}}}}}}}};
    {
        ov::pipeline::utils::ordered_json ordered = config;
        ov::pipeline::utils::json_cfg_auto_padding(ordered);
        config = ordered;
    }
    EXPECT_TRUE(config["pipeline_modules"].contains("pipeline_params"));
    EXPECT_TRUE(config["pipeline_modules"].contains("pipeline_results"));
    EXPECT_EQ(config["pipeline_modules"]["pipeline_params"]["outputs"][0]["name"], "x");
    EXPECT_EQ(config["pipeline_modules"]["only"]["inputs"][0]["source"], "pipeline_params.x");
    EXPECT_EQ(config["pipeline_modules"]["pipeline_results"]["inputs"][0]["source"], "only.y");
}

// The auto-padding name guard: a sub_modules entry carries its own 'name' key, which is not a module. Reading the
// module name before the guard wired ResultModule sources to "name.<port>".
TEST(JsonConfigUtils, AutoPaddingSubPipelineIgnoresTheNameKey) {
    ov::pipeline::utils::ordered_json config = nlohmann::ordered_json::parse(R"({
        "global_context": {"model_type": "demo"},
        "pipeline_modules": {
            "pipeline_params": {"type": "ParameterModule",
                                "outputs": [{"name": "x", "type": "OVTensor"}]},
            "pipeline_result": {"type": "ResultModule",
                                "inputs": [{"name": "y", "type": "OVTensor", "source": "body.y"}]}
        },
        "sub_modules": [
            {"body": {"type": "ScaleAddModule",
                      "inputs": [{"name": "x", "type": "OVTensor"}],
                      "outputs": [{"name": "y", "type": "OVTensor"}]},
             "name": "sub_one"}
        ]
    })");
    ov::pipeline::utils::json_cfg_auto_padding(config);
    const auto& sub = config["sub_modules"][0];
    ASSERT_TRUE(sub.contains("pipeline_results")) << sub.dump();
    EXPECT_EQ(sub["pipeline_results"]["inputs"][0]["source"], "body.y") << "the padded results follow the real module";
    EXPECT_TRUE(sub.contains("pipeline_params"));
}

TEST(JsonConfigUtils, RejectsLibraryKeysInCore) {
    nlohmann::json config = minimal_config();
    config["plugin"] = "libevil.so";
    EXPECT_NE(error_of([&] { ov::pipeline::utils::load_config_from_node(config); }).find("'plugin'"),
              std::string::npos);

    nlohmann::json nested = minimal_config();
    nested["global_context"]["model_provider_paths"] = nlohmann::json::array({"/tmp/libevil.so"});
    EXPECT_NE(
        error_of([&] { ov::pipeline::utils::load_config_from_node(nested); }).find("model_provider_paths"),
        std::string::npos);
}

TEST(JsonConfigUtils, RejectsMalformedSchemas) {
    nlohmann::json missing_model_type = minimal_config();
    missing_model_type["global_context"].erase("model_type");
    EXPECT_FALSE(error_of([&] { ov::pipeline::utils::load_config_from_node(missing_model_type); }).empty());

    nlohmann::json bad_source = minimal_config();
    bad_source["pipeline_modules"]["scale_add"]["inputs"][0]["source"] = "pipeline_params";
    EXPECT_NE(error_of([&] { ov::pipeline::utils::load_config_from_node(bad_source); }).find("format"),
              std::string::npos);

    nlohmann::json unknown_module = minimal_config();
    unknown_module["pipeline_modules"]["scale_add"]["inputs"][0]["source"] = "ghost.x";
    EXPECT_NE(error_of([&] { ov::pipeline::utils::load_config_from_node(unknown_module); }).find("ghost"),
              std::string::npos);

    nlohmann::json bad_json = minimal_config();
    EXPECT_NE(error_of([&] { ov::pipeline::utils::load_config_from_string("{ not json"); }).find("not valid JSON"),
              std::string::npos);
}

TEST(JsonConfigUtils, ScalarToParamStringCoversEveryScalarKind) {
    using ov::pipeline::utils::scalar_to_param_string;
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json(true)), "true");
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json(false)), "false");
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json(std::int64_t{-7})), "-7");
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json(std::uint64_t{7})), "7");
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json("text")), "text");
    EXPECT_EQ(std::stod(scalar_to_param_string("k", nlohmann::json(1.0e-3))), 1.0e-3);
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json(2.0)), "2.0") << "an integral double keeps its '.0'";
    EXPECT_EQ(scalar_to_param_string("k", nlohmann::json(2.5)), "2.5");
    EXPECT_NE(error_of([&] { scalar_to_param_string("k", nlohmann::json(nullptr)); }).find("must be a string"),
              std::string::npos);
}

// ---------------------------------------------------------------------------------------------------------------
// Pure JSON mode (always compiled, also with GENAI_EXT_WITH_LEGACY_YAML=OFF)
// ---------------------------------------------------------------------------------------------------------------

TEST(LegacyYamlFrontend, JsonConfigIsTheDefaultAndNeedsNoYamlSupport) {
    auto desc = ov::pipeline::utils::load_config_from_string(minimal_config().dump());
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->main_pipeline_desc.size(), 3u);
#if defined(GENAI_EXT_WITH_LEGACY_YAML)
    SUCCEED() << "legacy YAML front-end built in";
#else
    SUCCEED() << "pure JSON build: no yaml-cpp linked";
#endif
}

#ifdef GENAI_EXT_LEGACY_YAML_TESTS

// ---------------------------------------------------------------------------------------------------------------
// Legacy YAML front-end
// ---------------------------------------------------------------------------------------------------------------
//
// AST parity: legacy_yaml_loader(x.yaml) == tools/yaml_to_json.py(x.yaml), i.e. == yaml.safe_load(x.yaml).
// yaml_to_json.py writes json.dumps(yaml.safe_load(text)); comparing the loader against safe_load itself therefore
// pins the exact contract the migration tool relies on.

class LegacyYamlParity : public ::testing::TestWithParam<const char*> {};

TEST_P(LegacyYamlParity, MatchesYamlToJsonTool) {
    expect_parity_with_pyyaml(fs::path(LEGACY_YAML_FIXTURE_DIR) / GetParam());
}

INSTANTIATE_TEST_SUITE_P(Fixtures,
                         LegacyYamlParity,
                         ::testing::Values("demo_scale_add/openvino_genai_pipeline.yaml",
                                           "legacy_yaml/types.yaml"));

/// The spellings where PyYAML's YAML 1.1 resolvers and the YAML 1.2 core schema disagree, one key each. The fixture is
/// generated in the test (a fixed raw string), so PyYAML's own answer -- not a hand-written expectation -- is the
/// reference: this is the case that catches an inference table that quietly drifts back to the core schema.
const char* const kDivergentScalarsFixture = R"(
value_1e_minus_5: 1e-5
value_1p5e3: 1.5e3
value_neg_leading_dot: -.5
value_pos_leading_dot: +.5
value_leading_dot: .5
value_trailing_dot: 2.
value_exp_signed: 1.0e+3
value_exp_upper: 1.0E+10
value_exp_no_dot: 1e3
value_exp_no_dot_plus: 1e+3
value_hex: 0x10
value_hex_neg: -0x1F
value_hex_upper: 0xABCDEF
value_bin: 0b1010
value_bin_under: 0b_1010
value_octal_1_1: 017
value_octal_under: 0_17
value_0o_string: 0o17
value_zero8: 08
value_zeroes: 0012
value_underscore: 1_000
value_hex_under: 0xF_F
value_hex_bad_under: 0x_1
value_double_underscore: 1__0
value_sexagesimal_int: 1:30
value_sexagesimal_neg: -1:30
value_sexagesimal_float: 1:30.5
value_sexagesimal_hist: 1:2:3.4
value_sixty: 60
value_plus_decimal: +42
value_zero: 0
value_neg_zero: -0
value_float_zero: 0.0
value_int64_max: 9223372036854775807
value_int64_min: -9223372036854775808
value_yes: yes
value_off: off
value_y: y
value_tilde: ~
value_float_under: 1_0.5_0
value_float_trailing_under: 1.5_
value_cast_float: !!float 10
value_cast_int: !!int '010'
quoted_1e_minus_5: '1e-5'
quoted_0x10: "0x10"
quoted_08: '08'
)";

TEST(LegacyYamlParity, DivergentScalarSpellingsMatchPyYaml) {
    const fs::path fixture = fs::temp_directory_path() / "genai_ext_legacy_scalars_parity.yaml";
    {
        std::ofstream out(fixture, std::ios::binary);
        ASSERT_TRUE(out.good()) << fixture;
        out << kDivergentScalarsFixture;
    }
    expect_parity_with_pyyaml(fixture);
    fs::remove(fixture);
}

TEST(LegacyYamlLoader, CoreSchemaTypeInference) {
    const auto ast =
        ov::pipeline::ext::load_legacy_yaml_file(fs::path(LEGACY_YAML_FIXTURE_DIR) / "legacy_yaml/types.yaml");
    EXPECT_TRUE(ast.at("plain_string").is_string());
    EXPECT_TRUE(ast.at("quoted_int").is_string()) << "a quoted number stays a string";
    EXPECT_EQ(ast.at("quoted_int"), "3");
    EXPECT_TRUE(ast.at("quoted_float").is_string());
    EXPECT_TRUE(ast.at("quoted_bool").is_string());
    EXPECT_TRUE(ast.at("int_decimal").is_number_integer());
    EXPECT_EQ(ast.at("int_decimal"), 3);
    EXPECT_EQ(ast.at("int_negative"), -7);
    EXPECT_TRUE(ast.at("float_plain").is_number_float());
    EXPECT_EQ(ast.at("float_exponent"), 1.5e-3);
    EXPECT_TRUE(ast.at("bool_true").is_boolean());
    EXPECT_EQ(ast.at("bool_yes"), true) << "YAML 1.1 spelling resolved by PyYAML too";
    EXPECT_EQ(ast.at("bool_no"), false);
    EXPECT_TRUE(ast.at("null_tilde").is_null());
    EXPECT_TRUE(ast.at("null_word").is_null());
    EXPECT_TRUE(ast.at("null_empty").is_null());
    const auto& sequence = ast.at("a_sequence");
    ASSERT_TRUE(sequence.is_array());
    ASSERT_EQ(sequence.size(), 6u);
    EXPECT_EQ(sequence[0], 1);
    EXPECT_EQ(sequence[1], 2.5);
    EXPECT_EQ(sequence[2], "plain");
    EXPECT_EQ(sequence[3], true);
    EXPECT_TRUE(sequence[4].is_null());
    EXPECT_EQ(sequence[5].at("name"), "nested");
    EXPECT_TRUE(ast.at("a_mapping").at("inner").at("enabled").is_boolean());
}

/// PyYAML's answers for the divergent spellings, pinned without PyYAML: the AST parity test above proves them against
/// the real safe_load(), this one keeps the expectations readable and runs on every build.
TEST(LegacyYamlLoader, DivergentScalarSpellingsHavePyYamlTypes) {
    const auto ast = ov::pipeline::ext::parse_legacy_yaml(kDivergentScalarsFixture, "scalars.yaml");

    auto expect_string = [&ast](const char* key, const char* text) {
        SCOPED_TRACE(key);
        ASSERT_TRUE(ast.at(key).is_string()) << ast.at(key).dump();
        EXPECT_EQ(ast.at(key).get<std::string>(), text);
    };
    auto expect_int = [&ast](const char* key, std::int64_t value) {
        SCOPED_TRACE(key);
        ASSERT_TRUE(ast.at(key).is_number_integer()) << ast.at(key).dump();
        EXPECT_FALSE(ast.at(key).is_number_float()) << "an integer never becomes a double: " << ast.at(key).dump();
        EXPECT_EQ(ast.at(key).get<std::int64_t>(), value);
    };
    auto expect_double = [&ast](const char* key, double value) {
        SCOPED_TRACE(key);
        ASSERT_TRUE(ast.at(key).is_number_float()) << ast.at(key).dump();
        EXPECT_EQ(ast.at(key).get<double>(), value);
    };

    // Floats: a digit before '.', and the exponent sign is mandatory -- 1e-5 / 1.5e3 / -.5 / +.5 / 1e3 are STRINGS.
    expect_string("value_1e_minus_5", "1e-5");
    expect_string("value_1p5e3", "1.5e3");
    expect_string("value_neg_leading_dot", "-.5");
    expect_string("value_pos_leading_dot", "+.5");
    expect_string("value_exp_no_dot", "1e3");
    expect_string("value_exp_no_dot_plus", "1e+3");
    expect_double("value_leading_dot", 0.5);
    expect_double("value_trailing_dot", 2.0);
    expect_double("value_exp_signed", 1000.0);
    expect_double("value_exp_upper", 1.0e10);
    expect_double("value_float_under", 10.5);
    expect_double("value_float_trailing_under", 1.5);
    expect_double("value_sexagesimal_float", 90.5);
    expect_double("value_sexagesimal_hist", 3723.4);
    expect_double("value_float_zero", 0.0);
    expect_double("value_cast_float", 10.0);

    // Integers: YAML 1.1 radix prefixes and octal, which the core schema would read as strings.
    expect_int("value_hex", 16);
    expect_int("value_hex_neg", -31);
    expect_int("value_hex_upper", 11259375);
    expect_int("value_bin", 10);
    expect_int("value_bin_under", 10);
    expect_int("value_octal_1_1", 15);
    expect_int("value_octal_under", 15);
    expect_int("value_zeroes", 10);
    expect_int("value_underscore", 1000);
    expect_int("value_hex_under", 255);
    expect_int("value_hex_bad_under", 1);
    expect_int("value_double_underscore", 10);
    expect_int("value_sexagesimal_int", 90);
    expect_int("value_sexagesimal_neg", -90);  // PyYAML prepends the sign to every segment
    expect_int("value_sixty", 60);
    expect_int("value_plus_decimal", 42);
    expect_int("value_zero", 0);
    expect_int("value_neg_zero", 0);
    expect_int("value_int64_max", std::numeric_limits<std::int64_t>::max());
    expect_int("value_int64_min", std::numeric_limits<std::int64_t>::min());
    expect_int("value_cast_int", 8);  // !!int '010' is octal

    // 0o17 / 08 are not YAML 1.1 spellings: PyYAML keeps them as strings.
    expect_string("value_0o_string", "0o17");
    expect_string("value_zero8", "08");

    // Booleans: the three-case spellings only; PyYAML dropped the single-letter y/n.
    EXPECT_TRUE(ast.at("value_yes").get<bool>());
    EXPECT_FALSE(ast.at("value_off").get<bool>());
    expect_string("value_y", "y");
    EXPECT_TRUE(ast.at("value_tilde").is_null());
    expect_string("quoted_1e_minus_5", "1e-5");
    expect_string("quoted_0x10", "0x10");
    expect_string("quoted_08", "08");
}

/// A value beyond int64 (PyYAML would keep a Python int of unbounded width) stays its exact lexical form: keeping the
/// digits is the GA-14 contract, and a typed reader then reports the value instead of the engine silently dropping it.
TEST(LegacyYamlLoader, IntegersBeyondInt64KeepTheirExactText) {
    const auto ast = ov::pipeline::ext::parse_legacy_yaml("big: 9223372036854775808\nneg: -9223372036854775809\n",
                                                         "big.yaml");
    ASSERT_TRUE(ast.at("big").is_string());
    EXPECT_EQ(ast.at("big").get<std::string>(), "9223372036854775808");
    EXPECT_EQ(ast.at("neg").get<std::string>(), "-9223372036854775809");
}

/// The int64 boundary from the negative side. int64 min has no positive counterpart, so a parser that strips the sign
/// and compares the magnitude against INT64_MAX rejects -9223372036854775808 as out of range (or, worse, overflows
/// when negating). Both boundary values are integers; one step past each end stays its exact text.
TEST(LegacyYamlLoader, NegativeInt64BoundaryIsExact) {
    const auto ast = ov::pipeline::ext::parse_legacy_yaml(
        "min: -9223372036854775808\nmax: 9223372036854775807\nbelow_min: -9223372036854775809\n"
        "just_inside: -9223372036854775807\n",
        "int64.yaml");
    EXPECT_TRUE(ast.at("min").is_number_integer()) << ast.at("min").dump();
    EXPECT_EQ(ast.at("min").get<std::int64_t>(), std::numeric_limits<std::int64_t>::min());
    EXPECT_EQ(ast.at("max").get<std::int64_t>(), std::numeric_limits<std::int64_t>::max());
    EXPECT_TRUE(ast.at("just_inside").is_number_integer());
    EXPECT_EQ(ast.at("just_inside").get<std::int64_t>(), std::numeric_limits<std::int64_t>::min() + 1);
    ASSERT_TRUE(ast.at("below_min").is_string()) << ast.at("below_min").dump();
    EXPECT_EQ(ast.at("below_min").get<std::string>(), "-9223372036854775809");
}

/// A sexagesimal literal is folded segment by segment (`total * 60 + segment`), so its magnitude grows ~6 digits per
/// segment and overflows int64 long before the text looks unusual. Each step must be range-checked: an unchecked
/// `total * 60` wraps silently, turning an enormous value into an arbitrary integer that reaches a typed reader as a
/// plausible number. Beyond int64 the scalar keeps its exact text, like every other out-of-range integer here.
TEST(LegacyYamlLoader, SexagesimalBeyondInt64KeepsItsExactText) {
    // "1:0:0:...:0" -- the leading 1 followed by `segments - 1` zero segments.
    const auto sexagesimal = [](int segments) {
        std::string text = "1";
        for (int i = 1; i < segments; ++i) {
            text += ":0";
        }
        return text;
    };
    // 1:0 x11 == 60^10 == 604661760000000000 (< 2^63-1): still an integer, and still exact.
    const std::string in_range = sexagesimal(11);
    // One more segment multiplies the previous value by 60: 36279705600000000000, which no longer fits int64.
    const std::string overflowing = sexagesimal(12);
    const std::string negative_overflowing = "-" + overflowing;

    const auto ast = ov::pipeline::ext::parse_legacy_yaml(
        "ok: " + in_range + "\nover: " + overflowing + "\nneg_over: " + negative_overflowing + "\n",
        "sexagesimal.yaml");

    ASSERT_TRUE(ast.at("ok").is_number_integer()) << ast.at("ok").dump();
    EXPECT_EQ(ast.at("ok").get<std::int64_t>(), 604661760000000000LL);

    ASSERT_TRUE(ast.at("over").is_string()) << ast.at("over").dump();
    EXPECT_EQ(ast.at("over").get<std::string>(), overflowing);
    ASSERT_TRUE(ast.at("neg_over").is_string()) << ast.at("neg_over").dump();
    EXPECT_EQ(ast.at("neg_over").get<std::string>(), negative_overflowing);
}

/// The negative sexagesimal boundary: the sign applies to the whole folded magnitude, and the negative side has one more
/// value available than the positive one, so this is the case a magnitude-only limit gets wrong.
TEST(LegacyYamlLoader, SexagesimalNegativeBoundary) {
    const auto ast = ov::pipeline::ext::parse_legacy_yaml("neg: -1:0\nplain: 1:30\n", "sexagesimal_sign.yaml");
    ASSERT_TRUE(ast.at("neg").is_number_integer());
    EXPECT_EQ(ast.at("neg").get<std::int64_t>(), -60);
    EXPECT_EQ(ast.at("plain").get<std::int64_t>(), 90);
}

/// The two ways a radix prefix can end: '0b' is a plain string for PyYAML (the int resolver needs at least one
/// [0-1_]), while '0b_' resolves to int and then int('', 2) raises -- both front-ends must react the same way instead of
/// turning the scalar into a different value.
TEST(LegacyYamlLoader, UnconstructibleIntegerFailsLikePyYaml) {
    const auto plain = ov::pipeline::ext::parse_legacy_yaml("value: 0b\n", "broken.yaml");
    ASSERT_TRUE(plain.at("value").is_string()) << plain.at("value").dump();
    EXPECT_EQ(plain.at("value").get<std::string>(), "0b");

    auto msg = error_of([&] { ov::pipeline::ext::parse_legacy_yaml("broken: 0b_\n", "broken.yaml"); });
    EXPECT_NE(msg.find("'0b_'"), std::string::npos) << msg;
}

// The typed reads of the core layer must see exactly the types they expect: a YAML float param becomes a JSON double
// that survives to the descriptor with every digit (no float formatting in between, GA-14).
TEST(LegacyYamlLoader, TypedParamsReachTheDescriptorUnchanged) {
    const std::string yaml = R"(
global_context:
  model_type: demo
pipeline_modules:
  scale_add:
    type: ScaleAddModule
    params:
      scale: 0.123456789012345
      max_iterations: 3
      reset_between_calls: false
      loop_carried: "y:x"
)";
    auto ast = ov::pipeline::ext::parse_legacy_yaml(yaml, "typed.yaml");
    EXPECT_TRUE(ast["pipeline_modules"]["scale_add"]["params"]["scale"].is_number_float());
    EXPECT_TRUE(ast["pipeline_modules"]["scale_add"]["params"]["max_iterations"].is_number_integer());
    EXPECT_TRUE(ast["pipeline_modules"]["scale_add"]["params"]["reset_between_calls"].is_boolean());
    EXPECT_TRUE(ast["pipeline_modules"]["scale_add"]["params"]["loop_carried"].is_string());

    auto desc = ov::pipeline::utils::load_config_from_node(ast);
    const auto& params = desc->main_pipeline_desc.at("scale_add")->params;
    EXPECT_EQ(params.at("scale"), "0.123456789012345") << "double param survives at full precision";
    EXPECT_EQ(std::stod(params.at("scale")), 0.123456789012345);
    EXPECT_EQ(params.at("max_iterations"), "3") << "int64 param read by str_to_size_t()";
    EXPECT_EQ(params.at("reset_between_calls"), "false") << "bool param read by str_to_bool()";
    EXPECT_EQ(params.at("loop_carried"), "y:x") << "quoted 'y:x' stays a param string, never a mapping";
}

TEST(LegacyYamlLoader, RejectsLibraryKeysFailFast) {
    for (const char* key : {"model_provider_paths", "plugin"}) {
        const std::string top_level = std::string(key) + R"(: [libevil.so]
global_context:
  model_type: demo
pipeline_modules:
  only:
    type: ScaleAddModule
)";
        auto msg = error_of([&] { ov::pipeline::ext::parse_legacy_yaml(top_level, "fixture.yaml"); });
        EXPECT_NE(msg.find(key), std::string::npos) << msg;
        EXPECT_NE(msg.find("add_extension"), std::string::npos) << msg;

        const std::string in_global_context = std::string(R"(
global_context:
  model_type: demo
  )") + key + R"(: libevil.so
pipeline_modules:
  only:
    type: ScaleAddModule
)";
        auto nested = error_of([&] { ov::pipeline::ext::parse_legacy_yaml(in_global_context, "fixture.yaml"); });
        EXPECT_NE(nested.find(key), std::string::npos) << nested;
        EXPECT_NE(nested.find("add_extension"), std::string::npos) << nested;
    }
}

TEST(LegacyYamlLoader, RejectsNonMappingAndMalformedYaml) {
    EXPECT_NE(error_of([&] { ov::pipeline::ext::parse_legacy_yaml("- a\n- b\n", "list.yaml"); }).find("mapping"),
              std::string::npos);
    EXPECT_NE(error_of([&] { ov::pipeline::ext::parse_legacy_yaml("a: [1, 2\nb: 3\n", "bad.yaml"); }).find("YAML"),
              std::string::npos);
}

// A recursive alias composes to an infinitely deep node in yaml-cpp: it must be a diagnostic, never a stack overflow.
TEST(LegacyYamlLoader, RejectsRecursiveAlias) {
    auto msg = error_of([&] { ov::pipeline::ext::parse_legacy_yaml("loop: &loop [*loop]\n", "recursive.yaml"); });
    EXPECT_NE(msg.find("recursive alias"), std::string::npos) << msg;

    // A plain alias (the same anchored node used twice) is a DAG, not a cycle, and stays supported.
    const auto shared = ov::pipeline::ext::parse_legacy_yaml(
        "base: &base\n  k: 1\ncopy: *base\n", "shared.yaml");
    EXPECT_EQ(shared.at("copy"), shared.at("base"));
}

// Depth is bounded: an endless alias chain is rejected long before the stack gives out, and a normal config is not.
TEST(LegacyYamlLoader, RejectsNestingDeeperThanTheLimit) {
    std::string deep = "a: ";
    for (int i = 0; i < 100; ++i) {
        deep += "[";
    }
    deep += "1";
    for (int i = 0; i < 100; ++i) {
        deep += "]";
    }
    deep += "\n";
    EXPECT_NE(error_of([&] { ov::pipeline::ext::parse_legacy_yaml(deep, "deep.yaml"); }).find("nested deeper"),
              std::string::npos);

    std::string shallow = "a: ";
    for (int i = 0; i < 20; ++i) {
        shallow += "[";
    }
    shallow += "1";
    for (int i = 0; i < 20; ++i) {
        shallow += "]";
    }
    shallow += "\n";
    EXPECT_NO_THROW(ov::pipeline::ext::parse_legacy_yaml(shallow, "shallow.yaml"));
}

// The two constructs PyYAML supports but a JSON AST cannot express must fail fast instead of diverging silently.
TEST(LegacyYamlLoader, RejectsConstructsAJsonConfigCannotExpress) {
    auto merge = error_of(
        [&] { ov::pipeline::ext::parse_legacy_yaml("base: &b\n  k: 1\nchild:\n  <<: *b\n", "merge.yaml"); });
    EXPECT_NE(merge.find("merge key"), std::string::npos) << merge;

    auto tag = error_of([&] { ov::pipeline::ext::parse_legacy_yaml("custom: !mytag abc\n", "tag.yaml"); });
    EXPECT_NE(tag.find("!mytag"), std::string::npos) << tag;
}

// A standard YAML tag written in the document re-casts its scalar exactly as PyYAML does.
TEST(LegacyYamlLoader, ExplicitStandardTagsRecastTheirScalar) {
    const auto ast = ov::pipeline::ext::parse_legacy_yaml(
        "f: !!float 10\ni: !!int '010'\ns: !!str 5\nb: !!bool yes\nn: !!null ~\n", "tags.yaml");
    ASSERT_TRUE(ast.at("f").is_number_float());
    EXPECT_EQ(ast.at("f").get<double>(), 10.0);
    ASSERT_TRUE(ast.at("i").is_number_integer());
    EXPECT_EQ(ast.at("i").get<std::int64_t>(), 8);
    EXPECT_EQ(ast.at("s"), "5");
    EXPECT_TRUE(ast.at("b").get<bool>());
    EXPECT_TRUE(ast.at("n").is_null());
}

TEST(LegacyYamlLoader, RejectsDuplicateKeys) {
    auto msg = error_of(
        [&] { ov::pipeline::ext::parse_legacy_yaml("a: 1\na: 2\n", "dup.yaml"); });
    EXPECT_NE(msg.find("duplicate key 'a'"), std::string::npos) << msg;
}

// The legacy fixture loads through the same core path as JSON, so it must produce the identical descriptor.
TEST(LegacyYamlLoader, LegacyConfigYieldsTheSameDescriptorAsJson) {
    const fs::path dir = LEGACY_YAML_FIXTURE_DIR;
    auto from_yaml = ov::pipeline::utils::load_config_from_node(
        ov::pipeline::ext::load_legacy_yaml_file(dir / "demo_scale_add/openvino_genai_pipeline.yaml"), dir.string());
    auto from_json = ov::pipeline::utils::load_config_from_node(
        nlohmann::json::parse(read_text(dir / "demo_scale_add/openvino_genai_pipeline.json")), dir.string());
    ASSERT_EQ(from_yaml->main_pipeline_desc.size(), from_json->main_pipeline_desc.size());
    for (const auto& [name, module] : from_json->main_pipeline_desc) {
        ASSERT_EQ(from_yaml->main_pipeline_desc.count(name), 1u) << name;
        const auto& legacy = *from_yaml->main_pipeline_desc.at(name);
        EXPECT_EQ(legacy.type_name, module->type_name);
        EXPECT_EQ(legacy.device, module->device);
        EXPECT_EQ(legacy.params, module->params);
        EXPECT_EQ(legacy.inputs.size(), module->inputs.size());
        for (size_t i = 0; i < module->inputs.size(); ++i) {
            EXPECT_EQ(legacy.inputs[i].source_module_name, module->inputs[i].source_module_name);
            EXPECT_EQ(legacy.inputs[i].source_module_out_name, module->inputs[i].source_module_out_name);
        }
    }
}

#endif  // GENAI_EXT_LEGACY_YAML_TESTS

}  // namespace

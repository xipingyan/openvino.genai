// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Capability layer tests: dispatch by model_type, spec composition, registration errors and the factory integration.
// CPU only, no model data.

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

#include "capabilities/module_registrar.hpp"
#include "pipeline/engine/core/pipeline_runtime_context.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace {

using namespace ov::pipeline;

constexpr const char* kCapability = "TestCapabilityModule";

// Each strategy records what the shell asked of it, so a test can tell which row was instantiated.
struct Probe {
    static inline std::string last_constructed;
    static inline int initialize_calls = 0;
};

class AlphaStrategy final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "alpha";
    static void extend_spec(ModuleSpec& spec) {
        spec.add_param("alpha_only", "1", true);
    }
    explicit AlphaStrategy(ModuleHost& host) : m_host(host) {
        Probe::last_constructed = kModelType;
    }
    bool initialize() override {
        ++Probe::initialize_calls;
        return true;
    }
    bool supports_dynamic_weights() const override {
        return true;
    }
    void run() override {}

private:
    ModuleHost& m_host;
};

class BetaStrategy final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "beta";
    static bool serves(const std::string& model_type) {
        return model_type.rfind("beta", 0) == 0;
    }
    explicit BetaStrategy(ModuleHost&) {
        Probe::last_constructed = kModelType;
    }
    bool initialize() override {
        return true;
    }
    void run() override {}
};

class BroadStrategy final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "broad";
    static bool serves(const std::string&) {
        return true;
    }
    explicit BroadStrategy(ModuleHost&) {}
    bool initialize() override {
        return true;
    }
    void run() override {}
};

class RedeclaresCommonStrategy final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "dup";
    static void extend_spec(ModuleSpec& spec) {
        spec.add_param("model_path", "again");
    }
    explicit RedeclaresCommonStrategy(ModuleHost&) {}
    bool initialize() override {
        return true;
    }
    void run() override {}
};

ModuleSpec common_spec() {
    ModuleSpec spec(kCapability, "test_capability");
    spec.add_param("model_path", "model");
    return spec;
}

IBaseModuleDesc::CONST_PTR make_desc(const std::string& model_type,
                                     const std::unordered_map<std::string, std::string>& params = {}) {
    auto desc = IBaseModuleDesc::create();
    desc->name = "module";
    desc->type_name = kCapability;
    desc->model_type = model_type;
    desc->params = params;
    desc->params.emplace("model_path", "m");
    return desc;
}

IBaseModule::PTR create(ModuleFactory& factory, const IBaseModuleDesc::CONST_PTR& desc) {
    auto module = factory.create(kCapability,
                                 desc,
                                 PipelineDesc::create(),
                                 PipelineRuntimeContext::create(),
                                 std::make_shared<ov::Core>());
    EXPECT_NE(module, nullptr);
    return module;
}

std::string error_of(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST(CapabilityRegistry, ComposesSpecPerRow) {
    CapabilityRegistry registry;
    registry.declare(common_spec());
    registry.add_specialization(kCapability, {"alpha", nullptr, &AlphaStrategy::extend_spec, [](ModuleHost& h) {
                                                  return std::make_unique<AlphaStrategy>(h);
                                              }});
    EXPECT_EQ(registry.spec(kCapability, "alpha").params().size(), 2u);
    EXPECT_EQ(registry.spec(kCapability, "unknown").params().size(), 1u) << "no row: the common spec";
    EXPECT_EQ(registry.supported_model_types(kCapability), "alpha");
}

TEST(CapabilityRegistry, RejectsRegistrationErrors) {
    CapabilityRegistry registry;
    registry.declare(common_spec());
    EXPECT_ANY_THROW(registry.declare(common_spec())) << "capability declared twice";
    EXPECT_ANY_THROW(registry.add_specialization("Undeclared", {"alpha", nullptr, nullptr, [](ModuleHost& h) {
                                                                    return std::make_unique<AlphaStrategy>(h);
                                                                }}));
    EXPECT_ANY_THROW(registry.add_specialization(kCapability,
                                                 {"dup",
                                                  nullptr,
                                                  &RedeclaresCommonStrategy::extend_spec,
                                                  [](ModuleHost& h) {
                                                      return std::make_unique<RedeclaresCommonStrategy>(h);
                                                  }}))
        << "extension re-declares model_path";

    registry.add_specialization(kCapability, {"broad", &BroadStrategy::serves, nullptr, [](ModuleHost& h) {
                                                  return std::make_unique<BroadStrategy>(h);
                                              }});
    EXPECT_ANY_THROW(registry.add_specialization(kCapability,
                                                 {"alpha",
                                                  nullptr,
                                                  nullptr,
                                                  [](ModuleHost& h) {
                                                      return std::make_unique<AlphaStrategy>(h);
                                                  }}))
        << "an earlier broad row shadows the new one";
}

TEST(ModuleRegistrar, DispatchesByModelTypeAcrossFamilies) {
    ModuleFactory factory;
    ModuleRegistrar registrar(factory);
    registrar.declare_capability(common_spec());
    // Two families plug into the same capability: neither registers a module type of its own.
    registrar.add_specialization<AlphaStrategy>(kCapability);
    registrar.add_specialization<BetaStrategy>(kCapability);
    EXPECT_TRUE(factory.has_creator(kCapability));

    Probe::initialize_calls = 0;
    auto alpha = create(factory, make_desc("alpha", {{"alpha_only", "2"}}));
    EXPECT_EQ(Probe::last_constructed, "alpha");
    EXPECT_TRUE(alpha->initialize());
    EXPECT_EQ(Probe::initialize_calls, 1);
    EXPECT_TRUE(alpha->supports_dynamic_weights()) << "the shell forwards the strategy's answer";

    auto beta = create(factory, make_desc("beta-v2"));
    EXPECT_EQ(Probe::last_constructed, "beta");
    EXPECT_FALSE(beta->supports_dynamic_weights());
}

TEST(ModuleRegistrar, UnknownModelTypeListsSupportedOnes) {
    ModuleFactory factory;
    ModuleRegistrar registrar(factory);
    registrar.declare_capability(common_spec());
    registrar.add_specialization<AlphaStrategy>(kCapability);
    registrar.add_specialization<BetaStrategy>(kCapability);

    const std::string error = error_of([&] {
        create(factory, make_desc("gamma"));
    });
    EXPECT_NE(error.find("no specialization for model_type 'gamma'"), std::string::npos) << error;
    EXPECT_NE(error.find("alpha, beta"), std::string::npos) << error;
}

TEST(ModuleRegistrar, ValidatesDescriptorAgainstTheRowsSpec) {
    ModuleFactory factory;
    ModuleRegistrar registrar(factory);
    registrar.declare_capability(common_spec());
    registrar.add_specialization<AlphaStrategy>(kCapability);
    registrar.add_specialization<BetaStrategy>(kCapability);

    // `alpha_only` belongs to the alpha row only.
    EXPECT_NO_THROW(create(factory, make_desc("alpha", {{"alpha_only", "1"}})));
    const std::string error = error_of([&] {
        create(factory, make_desc("beta", {{"alpha_only", "1"}}));
    });
    EXPECT_NE(error.find("unknown param: alpha_only"), std::string::npos) << error;
}

TEST(ModuleRegistrar, TypeNamesAreUniqueInTheFactory) {
    ModuleFactory factory;
    ModuleRegistrar registrar(factory);
    registrar.declare_capability(common_spec());
    EXPECT_ANY_THROW(registrar.declare_capability(common_spec()));
    // A family-private module must not take the name of a capability.
    EXPECT_ANY_THROW(factory.register_creator(kCapability, [](auto&&...) {
        return IBaseModule::PTR{};
    }));
}

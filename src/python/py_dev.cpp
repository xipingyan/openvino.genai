// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <exception>
#include <memory>
#include <mutex>

#include "openvino/genai/dev/extension_export.hpp"
#include "openvino/genai/dev/extensions.hpp"
#include "openvino/genai/dev/generic_pipeline.hpp"
#include "openvino/runtime/tensor.hpp"

namespace py = pybind11;

namespace {

ov::element::Type dtype_to_element_type(const py::dtype& dtype) {
    if (dtype.is(py::dtype::of<uint8_t>())) return ov::element::u8;
    if (dtype.is(py::dtype::of<int8_t>())) return ov::element::i8;
    if (dtype.is(py::dtype::of<uint16_t>())) return ov::element::u16;
    if (dtype.is(py::dtype::of<int16_t>())) return ov::element::i16;
    if (dtype.is(py::dtype::of<uint32_t>())) return ov::element::u32;
    if (dtype.is(py::dtype::of<int32_t>())) return ov::element::i32;
    if (dtype.is(py::dtype::of<uint64_t>())) return ov::element::u64;
    if (dtype.is(py::dtype::of<int64_t>())) return ov::element::i64;
    if (dtype.is(py::dtype::of<float>())) return ov::element::f32;
    if (dtype.is(py::dtype::of<double>())) return ov::element::f64;
    if (dtype.is(py::dtype::of<bool>())) return ov::element::boolean;
    if (dtype.attr("kind").cast<std::string>() == "f" && dtype.attr("itemsize").cast<int>() == 2) {
        return ov::element::f16;
    }
    throw py::type_error("unsupported numpy dtype for GenericPipeline: " + py::repr(dtype).cast<std::string>());
}

py::dtype element_type_to_dtype(const ov::element::Type& type) {
    switch (type) {
    case ov::element::Type_t::u8: return py::dtype::of<uint8_t>();
    case ov::element::Type_t::i8: return py::dtype::of<int8_t>();
    case ov::element::Type_t::u16: return py::dtype::of<uint16_t>();
    case ov::element::Type_t::i16: return py::dtype::of<int16_t>();
    case ov::element::Type_t::u32: return py::dtype::of<uint32_t>();
    case ov::element::Type_t::i32: return py::dtype::of<int32_t>();
    case ov::element::Type_t::u64: return py::dtype::of<uint64_t>();
    case ov::element::Type_t::i64: return py::dtype::of<int64_t>();
    case ov::element::Type_t::f32: return py::dtype::of<float>();
    case ov::element::Type_t::f64: return py::dtype::of<double>();
    case ov::element::Type_t::boolean: return py::dtype::of<bool>();
    case ov::element::Type_t::f16: return py::dtype("float16");
    default:
        throw py::type_error("unsupported ov::Tensor element type for numpy: " + type.get_type_name());
    }
}

// Zero copy view; the capsule keeps the ov::Tensor (and therefore its buffer and allocator) alive.
py::object tensor_to_numpy(const ov::Tensor& tensor) {
    auto* holder = new ov::Tensor(tensor);
    py::capsule owner(holder, [](void* ptr) {
        delete static_cast<ov::Tensor*>(ptr);
    });
    std::vector<py::ssize_t> shape(tensor.get_shape().begin(), tensor.get_shape().end());
    std::vector<py::ssize_t> strides;
    for (const auto s : tensor.get_strides()) {
        strides.push_back(static_cast<py::ssize_t>(s));
    }
    return py::array(element_type_to_dtype(tensor.get_element_type()), shape, strides, tensor.data(), owner);
}

// Input conversion. Contiguous copies of strided arrays live in `keepalive` until generate() returns.
struct InputContext {
    std::vector<py::object> keepalive;
    std::shared_ptr<std::exception_ptr> callback_error = std::make_shared<std::exception_ptr>();
};

ov::AnyMap dict_to_any_map(const py::dict& dict, InputContext& ctx, const std::string& path);

ov::Tensor ndarray_to_tensor(const py::array& array, InputContext& ctx) {
    py::array contiguous = py::array::ensure(array, py::array::c_style);
    if (!contiguous) {
        throw py::type_error("cannot convert array to a C-contiguous array");
    }
    ctx.keepalive.push_back(contiguous);
    std::vector<size_t> shape(contiguous.shape(), contiguous.shape() + contiguous.ndim());
    return ov::Tensor(dtype_to_element_type(contiguous.dtype()), ov::Shape(shape), const_cast<void*>(contiguous.data()));
}

ov::genai::dev::GenericStreamerCallback wrap_callback(const py::object& callable, InputContext& ctx) {
    auto error = ctx.callback_error;
    // Python objects must only be destroyed with the GIL held.
    auto holder = std::shared_ptr<py::object>(new py::object(callable), [](py::object* obj) {
        py::gil_scoped_acquire gil;
        delete obj;
    });
    return [holder, error](const ov::AnyMap& chunk) -> ov::genai::StreamingStatus {
        py::gil_scoped_acquire gil;
        if (*error) {
            return ov::genai::StreamingStatus::CANCEL;
        }
        try {
            py::dict py_chunk;
            for (const auto& [key, value] : chunk) {
                py::object converted;
                if (value.is<ov::Tensor>()) {
                    converted = tensor_to_numpy(value.as<ov::Tensor>());
                } else if (value.is<bool>()) {
                    converted = py::cast(value.as<bool>());
                } else if (value.is<int64_t>()) {
                    converted = py::cast(value.as<int64_t>());
                } else if (value.is<double>()) {
                    converted = py::cast(value.as<double>());
                } else if (value.is<std::string>()) {
                    converted = py::cast(value.as<std::string>());
                } else {
                    continue;
                }
                py_chunk[py::str(key)] = converted;
            }
            py::object result = (*holder)(py_chunk);
            if (result.is_none()) {
                return ov::genai::StreamingStatus::RUNNING;
            }
            if (py::isinstance<ov::genai::StreamingStatus>(result)) {
                return result.cast<ov::genai::StreamingStatus>();
            }
            return result.cast<bool>() ? ov::genai::StreamingStatus::STOP : ov::genai::StreamingStatus::RUNNING;
        } catch (...) {
            *error = std::current_exception();
            return ov::genai::StreamingStatus::CANCEL;
        }
    };
}

ov::Any py_to_any(const py::handle& obj, InputContext& ctx, const std::string& path) {
    py::module_ numpy = py::module_::import("numpy");
    if (obj.is_none()) {
        return ov::Any{};
    }
    if (py::isinstance<py::bool_>(obj)) {
        return ov::Any(obj.cast<bool>());
    }
    if (py::isinstance<py::int_>(obj)) {
        try {
            return ov::Any(obj.cast<int64_t>());
        } catch (const py::cast_error&) {
            return ov::Any(obj.cast<uint64_t>());
        }
    }
    if (py::isinstance<py::float_>(obj)) {
        return ov::Any(obj.cast<double>());
    }
    if (py::isinstance<py::str>(obj)) {
        return ov::Any(obj.cast<std::string>());
    }
    if (py::isinstance(obj, numpy.attr("ndarray"))) {
        return ov::Any(ndarray_to_tensor(obj.cast<py::array>(), ctx));
    }
    if (py::isinstance(obj, numpy.attr("generic"))) {
        return py_to_any(obj.attr("item")(), ctx, path);
    }
    if (py::isinstance<ov::Tensor>(obj)) {
        return ov::Any(obj.cast<ov::Tensor>());
    }
    if (py::isinstance<py::dict>(obj)) {
        return ov::Any(dict_to_any_map(obj.cast<py::dict>(), ctx, path));
    }
    if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj)) {
        py::sequence seq = obj.cast<py::sequence>();
        const auto n = seq.size();
        if (n == 0) {
            return ov::Any(std::vector<int64_t>{});
        }
        bool all_bool = true, all_int = true, all_number = true, all_str = true, all_dict = true, all_tensor = true;
        for (const auto& item : seq) {
            const bool is_bool = py::isinstance<py::bool_>(item);
            const bool is_int = py::isinstance<py::int_>(item) && !is_bool;
            const bool is_float = py::isinstance<py::float_>(item);
            all_bool &= is_bool;
            all_int &= is_int;
            all_number &= (is_int || is_float);
            all_str &= py::isinstance<py::str>(item);
            all_dict &= py::isinstance<py::dict>(item);
            all_tensor &= (py::isinstance(item, numpy.attr("ndarray")) || py::isinstance<ov::Tensor>(item));
        }
        if (all_bool) return ov::Any(obj.cast<std::vector<bool>>());
        if (all_int) return ov::Any(obj.cast<std::vector<int64_t>>());
        if (all_number) return ov::Any(obj.cast<std::vector<double>>());
        if (all_str) return ov::Any(obj.cast<std::vector<std::string>>());
        if (all_dict) {
            std::vector<ov::AnyMap> maps;
            size_t i = 0;
            for (const auto& item : seq) {
                maps.push_back(dict_to_any_map(item.cast<py::dict>(), ctx, path + "[" + std::to_string(i++) + "]"));
            }
            return ov::Any(std::move(maps));
        }
        if (all_tensor) {
            std::vector<ov::Tensor> tensors;
            for (const auto& item : seq) {
                tensors.push_back(py_to_any(item, ctx, path).as<ov::Tensor>());
            }
            return ov::Any(std::move(tensors));
        }
        throw py::type_error(path + ": list elements must all be of one canonical type");
    }
    if (PyCallable_Check(obj.ptr())) {
        return ov::Any(wrap_callback(py::reinterpret_borrow<py::object>(obj), ctx));
    }
    throw py::type_error(path + ": unsupported Python type '" + py::str(py::type::of(obj).attr("__name__")).cast<std::string>() +
                         "' (not in the canonical value set)");
}

ov::AnyMap dict_to_any_map(const py::dict& dict, InputContext& ctx, const std::string& path) {
    ov::AnyMap result;
    for (const auto& item : dict) {
        const std::string key = py::str(item.first).cast<std::string>();
        result.emplace(key, py_to_any(item.second, ctx, path.empty() ? key : path + "." + key));
    }
    return result;
}

py::object any_to_py(const ov::Any& value);

py::dict any_map_to_dict(const ov::AnyMap& map) {
    py::dict result;
    for (const auto& [key, value] : map) {
        result[py::str(key)] = any_to_py(value);
    }
    return result;
}

py::object any_to_py(const ov::Any& value) {
    if (value.empty()) return py::none();
    if (value.is<bool>()) return py::cast(value.as<bool>());
    if (value.is<int64_t>()) return py::cast(value.as<int64_t>());
    if (value.is<uint64_t>()) return py::cast(value.as<uint64_t>());
    if (value.is<double>()) return py::cast(value.as<double>());
    if (value.is<std::string>()) return py::cast(value.as<std::string>());
    if (value.is<ov::Tensor>()) return tensor_to_numpy(value.as<ov::Tensor>());
    if (value.is<std::vector<ov::Tensor>>()) {
        py::list list;
        for (const auto& t : value.as<std::vector<ov::Tensor>>()) list.append(tensor_to_numpy(t));
        return list;
    }
    if (value.is<std::vector<bool>>()) return py::cast(value.as<std::vector<bool>>());
    if (value.is<std::vector<int64_t>>()) return py::cast(value.as<std::vector<int64_t>>());
    if (value.is<std::vector<uint64_t>>()) return py::cast(value.as<std::vector<uint64_t>>());
    if (value.is<std::vector<double>>()) return py::cast(value.as<std::vector<double>>());
    if (value.is<std::vector<std::string>>()) return py::cast(value.as<std::vector<std::string>>());
    if (value.is<ov::AnyMap>()) return any_map_to_dict(value.as<ov::AnyMap>());
    if (value.is<std::vector<ov::AnyMap>>()) {
        py::list list;
        for (const auto& m : value.as<std::vector<ov::AnyMap>>()) list.append(any_map_to_dict(m));
        return list;
    }
    throw py::type_error("cannot convert GenericPipeline output to Python: unsupported type");
}

ov::AnyMap kwargs_to_properties(const py::kwargs& kwargs) {
    InputContext ctx;
    return dict_to_any_map(kwargs, ctx, "properties");
}

}  // namespace

void init_dev(py::module_& main_module) {
    py::module_ m = main_module.def_submodule("dev", "Experimental extension API (openvino_genai.dev)");
    m.def(
        "add_extension",
        [](const std::filesystem::path& path) {
            py::gil_scoped_release release;
            ov::genai::dev::add_extension(path);
        },
        py::arg("library_path"),
        "Loads an OpenVINO runtime extension and / or a GenAI extension library. Repeated calls with the same path are no-ops.");
    m.def(
        "add_extension",
        [](const std::shared_ptr<ov::Extension>& extension) {
            ov::genai::dev::add_extension(extension);
        },
        py::arg("extension"));
    m.def(
        "add_extension",
        [](const std::vector<std::shared_ptr<ov::Extension>>& extensions) {
            ov::genai::dev::add_extension(extensions);
        },
        py::arg("extensions"));
    m.def(
        "export_model_with_extensions",
        [](const std::string& model_type,
           const std::filesystem::path& model_dir,
           const std::filesystem::path& output_dir,
           const py::dict& options,
           bool dry_run) -> py::object {
            InputContext ctx;
            const ov::AnyMap props = dict_to_any_map(options, ctx, "options");
            std::optional<ov::AnyMap> report;
            {
                py::gil_scoped_release release;
                report = ov::genai::dev::export_model_with_extensions(model_type, model_dir, output_dir, props, dry_run);
            }
            if (!report) {
                return py::none();
            }
            return any_map_to_dict(*report);
        },
        py::arg("model_type"),
        py::arg("model_dir"),
        py::arg("output_dir"),
        py::arg("options") = py::dict(),
        py::arg("dry_run") = false,
        "Converts a checkpoint of `model_type` with the loaded GenAI extension that declares it and returns the report "
        "(dict: `submodels`, `ov_extensions`), or None if no loaded extension declares `model_type`. `options` are the "
        "genai-cli export options by long name with '_'; the extension raises for options it does not support. "
        "dry_run only validates and describes the result.");

    py::class_<ov::genai::dev::GenericPipeline>(m,
                                           "GenericPipeline",
                                           "Task agnostic pipeline served by an extension loaded with add_extension().")
        .def(py::init([](const std::string& task_type,
                         const std::filesystem::path& models_path,
                         const std::string& device,
                         const py::kwargs& kwargs) {
                 auto props = kwargs_to_properties(kwargs);
                 py::gil_scoped_release release;
                 return std::make_unique<ov::genai::dev::GenericPipeline>(task_type, models_path, device, props);
             }),
             py::arg("task_type"),
             py::arg("models_path"),
             py::arg("device"))
        .def(py::init([](const std::filesystem::path& models_path, const std::string& device, const py::kwargs& kwargs) {
                 auto props = kwargs_to_properties(kwargs);
                 py::gil_scoped_release release;
                 return std::make_unique<ov::genai::dev::GenericPipeline>(models_path, device, props);
             }),
             py::arg("models_path"),
             py::arg("device"))
        .def("task_type", &ov::genai::dev::GenericPipeline::task_type)
        .def(
            "generate",
            [](ov::genai::dev::GenericPipeline& pipe, const py::object& inputs, const py::kwargs& kwargs) {
                InputContext ctx;
                ov::AnyMap in;
                if (!inputs.is_none()) {
                    if (!py::isinstance<py::dict>(inputs)) {
                        throw py::type_error("inputs must be a dict");
                    }
                    in = dict_to_any_map(inputs.cast<py::dict>(), ctx, "inputs");
                }
                for (auto& [key, value] : dict_to_any_map(kwargs, ctx, "inputs")) {
                    in[key] = value;
                }
                ov::AnyMap out;
                {
                    py::gil_scoped_release release;
                    try {
                        out = pipe.generate(in);
                    } catch (...) {
                        py::gil_scoped_acquire gil;
                        if (*ctx.callback_error) {
                            std::rethrow_exception(*ctx.callback_error);
                        }
                        throw;
                    }
                }
                if (*ctx.callback_error) {
                    std::rethrow_exception(*ctx.callback_error);
                }
                return any_map_to_dict(out);
            },
            py::arg("inputs") = py::none(),
            "Runs the pipeline. Inputs: dict and / or keyword arguments restricted to canonical types "
            "(numpy arrays, str, int, float, bool, lists, dicts, callables).");
}

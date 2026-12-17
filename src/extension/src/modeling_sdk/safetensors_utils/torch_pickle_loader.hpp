// Copyright (C) 2026 Intel Corporation

#pragma once

#include "openvino/runtime/tensor.hpp"

#include <filesystem>
#include <map>
#include <string>

namespace ov {
namespace pipeline {
namespace safetensors {

// Reader for `torch.save()`-produced archives (`.ckpt` / `.pth`), so a C++ tool can consume an
// upstream PyTorch checkpoint directly instead of requiring a Python pre-conversion pass.
//
// Format (PyTorch >= 1.6 "zipfile serialization"): a ZIP archive, always STORE-compressed, laid out
// as
//     <prefix>/data.pkl      -- a pickle-protocol-2 stream holding the object graph
//     <prefix>/data/<N>      -- the raw bytes of storage N (one flat buffer per storage)
//     <prefix>/version, <prefix>/byteorder, <prefix>/.data/serialization_id
// Tensors appear in the pickle as `torch._utils._rebuild_tensor_v2((storage, storage_offset, size,
// stride, requires_grad, backward_hooks))`, where `storage` is a persistent id
// `("storage", <TypedStorage class>, <key>, <location>, <numel>)`. `storage_offset` and `numel` are
// counted in ELEMENTS, not bytes, and several tensors routinely share one storage (TCDecoder.ckpt
// packs all 66 parameters into a single `data/0`).
//
// Only the opcode subset PyTorch actually emits is implemented; anything else raises. This is
// deliberately not a general-purpose unpickler -- it never constructs arbitrary Python objects, and
// the only callables it honours are `collections.OrderedDict` and
// `torch._utils._rebuild_tensor_v2`. Any other `GLOBAL`/`REDUCE` yields an opaque placeholder that
// cannot be executed, so loading an untrusted checkpoint cannot lead to code execution the way
// `torch.load()` can.
//
// Returns the archive's top-level `state_dict` as `name -> tensor`. When the archive's root object
// is a bare tensor rather than a dict (e.g. `prompt_tensor/posi_prompt.pth`), it is returned under
// the empty key `""`. Element types are mapped 1:1 (`FloatStorage` -> f32, `BFloat16Storage` ->
// bf16, ...) with no conversion; use `torch_tensor_to_f32()` when a float32 copy is wanted.
std::map<std::string, ov::Tensor> load_torch_checkpoint(const std::filesystem::path& path);

// Converts f32/f16/bf16/f64 tensors to a freshly-allocated f32 tensor (f32 input is copied
// unchanged). Any other element type raises.
ov::Tensor torch_tensor_to_f32(const ov::Tensor& src);

}  // namespace safetensors
}  // namespace pipeline
}  // namespace ov

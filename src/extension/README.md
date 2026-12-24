# OpenVINO GenAI extension

`libopenvino_genai_extension.so` adds pipeline based tasks to `ov::genai::dev::GenericPipeline` without changing the
GenAI core API. Tasks are provided by model families (`families.yaml`); the `demo_scale_add` family is a test fixture.

```cpp
// registers libopenvino_runtime_extension (ve1 ops + GPU kernels) it links against, too
ov::genai::dev::add_extension("<genai>/libopenvino_genai_extension.so");
ov::genai::dev::GenericPipeline pipe("/models/<model_dir>", "GPU", {{"cache_dir", "./ov_cache"}});
auto out = pipe.generate({{"<input>", tensor}, {"seed", 0}});
```

The extension must be built against the same OpenVINO and GenAI build as the host (`abi_tag` handshake). Nothing is
loaded implicitly; the library stays loaded until the process exits.

Build: `-DENABLE_GENAI_EXTENSION=ON` (add `-DENABLE_PYTHON=ON` for the Python tests). Rules and layout:
[AGENTS.md](AGENTS.md).

Pipeline properties (`GenericPipeline` constructor): `pipeline_config` (file name inside the model directory, default
`openvino_genai_pipeline.json`), `cache_dir` (prefix for every module that declares a `cache_dir` param), `<module>.<param>`
(overrides a module param). Other keys are rejected.

Checks: `../extension_sdk/tools/check_purity.py`. SPI headers and host tests: `../extension_sdk/`.

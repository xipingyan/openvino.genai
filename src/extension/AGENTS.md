# GenAI extension (`src/extension`)

Design: `design_doc/genai_extension_design_v3.md`. The host layer lives in `src/cpp/src/extension_host/`; this directory
is the extension library `libopenvino_genai_extension.so`, its engine, families and tests.

## Rules (checked by `tools/check_purity.py`)

- G1: do not edit existing genai sources beyond the whitelist in `check_purity.py` (`--genai-tree`).
- G4: the extension never links `libopenvino_genai`; it may include only the SPI header, `generic_pipeline.hpp`
  and `streamer_base.hpp` (header-only use). Link must pass `--no-undefined`. `NEEDED`: OpenVINO, TBB, system libs.
- G5: the only exported symbol is `ov_genai_query_extension`.
- G6: OV extension ops are created only through IR or `ov::create_op`.
- G8: a new family only adds `src/families/<name>/`, a row in `families.yaml`, docs and tests. Engine, entry and other
  families never include a family directory (except `families/family_registry.hpp`).
- G10: no global mutable state; never call `set_property` on the host `ov::Core` (it is process wide). Cache dirs and
  similar settings are per `compile_model` properties.
- G12: CMake sources are listed explicitly (no `file(GLOB)`).
- G14: `pipeline.yaml` must not name libraries; libraries are loaded only by `ov::genai::add_extension()`.

## Layout

- `src/engine`, `src/modules/common`: YAML pipeline engine (ported from openvino.pipeline.mx) and task independent modules.
- `src/entry`: handshake entry point, `ComposablePipelineProvider`, `PipelineRunner`.
- `src/families/<name>`: model families. `families.yaml` -> `cmake/families.cmake` generates `register_families.cpp`.
- `tests/`: host tests with `fixtures/mock_extension`, black-box tests of the real library (`families/*`).

## Adding a family

1. Row in `families.yaml` (`name`, `tasks`, `status`).
2. `src/families/<name>/family.cmake` (append sources to `GENAI_EXT_FAMILY_SOURCES`) and `register.cpp` defining
   `ov::genai::pipeline::ext::register_<name>(ov::pipeline::ModuleFactory&)`.
3. Modules derive from `ov::pipeline::IBaseModule`; see `families/demo_scale_add`.
4. A model directory contains `pipeline.yaml` with a top level `task:`; `${device}` is replaced by the constructor's device.

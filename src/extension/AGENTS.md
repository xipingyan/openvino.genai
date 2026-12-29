# GenAI extension (`src/extension`)

The host layer lives in `src/cpp/src/extension_host/`; this directory
is the extension library `libopenvino_genai_extension.so`, its engine, families and tests.

## Rules (checked by `../extension_sdk/tools/check_purity.py`)

- G1: do not edit existing genai sources beyond the whitelist in `check_purity.py` (`--genai-tree`).
- G4: the extension never links `libopenvino_genai`; it may include only `openvino/genai/extension_sdk/*`,
  `dev/generic_streamer.hpp`, `streamer_base.hpp` and `version.hpp` (header-only use). It may link
  `libopenvino_runtime_extension` and declare it in the manifest (the host registers it). Link must pass `--no-undefined`. `NEEDED`: OpenVINO, the Runtime extension, TBB, system libs.
- G5: the only exported symbol is `ov_genai_query_extension`.
- G6: OV extension ops are created only through IR or the developer API classes (`openvino/extension/dev/ops/ve1`).
- G8: a new family only adds `src/families/<name>/`, a row in `families.yaml`, docs and tests. Engine, entry and other
  families never include a family directory (except `families/family_registry.hpp`).
- G10: no global mutable state; never call `set_property` on the host `ov::Core` (it is process wide). Cache dirs and
  similar settings are per `compile_model` properties.
- G12: CMake sources are listed explicitly (no `file(GLOB)`).
- G14: `openvino_genai_pipeline*.json` must not name libraries; libraries are loaded only by `ov::genai::dev::add_extension()`.
- G15: dependencies point upwards only: `engine` <- `modules/common` <- `capabilities` <- `families`. A lower layer never
  includes a higher one; a capability never names a model.

## Layout

- `src/engine`, `src/modules/common`: JSON pipeline engine (with an optional isolated legacy YAML front-end, built only
  with `GENAI_EXT_WITH_LEGACY_YAML=ON`) and task independent modules. Ported from an internal reference engine; the port
  itself is history, not a dependency: nothing here needs the upstream repository.
- `src/capabilities/<category>/<capability>`: module types (the JSON `type` field) whose lifecycle, port contract and spec
  composition are owned by core. Models plug in; see below. Core maintained, changes are separate commits.
- `src/entry`: handshake entry point, `ComposablePipelineProvider`, `PipelineRunner`.
- `src/families/<name>`: model families, owned by the model team. `families.yaml` -> `cmake/families.cmake` generates
  `register_families.cpp`. A family holds `strategies/<capability>/` (its implementations of capabilities), `modules/` (module
  types only this family uses), `runtime/`, `pipeline_templates/`.
- `tests/`: capability tests, black-box tests of the real library (`families/*`). Host tests and `fixtures/mock_extension` live in `../extension_sdk/tests`.

## Capabilities and strategies

A capability (e.g. `VAEDecoderModule`) is one `CapabilityModule` class shared by every model: it implements `IBaseModule`
(ports, dynamic weights, session reset) and forwards the model dependent hooks to a `CapabilityStrategy`. The strategy for a
module is chosen by the descriptor's `model_type` (the engine copies `global_context.model_type` into every module).

- Core declares the capability with its common spec: only the ports/params every model honors (`capabilities/*/*/*.cpp`).
- A family registers a strategy: `registrar.add_specialization<MyStrategy>(kVaeDecoderCapability)` in `register_<name>()`.
  The strategy declares `static constexpr const char* kModelType`, `explicit MyStrategy(ModuleHost&)`, optional
  `static void extend_spec(ModuleSpec&)` (what only this model adds) and `static bool serves(const std::string&)`.
- A strategy never derives from `IBaseModule`; it uses `ModuleHost` (descriptor, core, ports, `prepare_inputs()`).
- The descriptor is validated against the row's spec (common + `extend_spec`) before the module exists, and an unknown
  `model_type` lists the registered ones. The registry is built per pipeline runner, so there is no global state (G10).
- A module type that only one family uses stays family private: `registrar.add_module<Module>("Type")`. Type names are
  unique in a runner's factory, a duplicate throws, so two families of one task cannot both register the same type.

Promote to a capability only when a second family needs the same contract (rule of two). A module whose ports and lifecycle
differ from every other model's beyond additions is not a specialization: keep it private under its own type name.
Tasks (shared pipeline templates) and components (shared algorithms) get their own directories on the same rule; there are
none yet.

### Registered POC exceptions (current state)

The capability layer holds exactly three capabilities today. They are registered as **POC exceptions**: each was promoted
ahead of the rule of two, because splitting the FlashVSR pipeline into plugin strategies was the way to prove the
capability/strategy split itself, so the contract of the shared module had to exist before a second model asked for it.

| Capability | Directory | Why it is an exception | Common to every model it serves |
| --- | --- | --- | --- |
| `VAEDecoderModule` | `src/capabilities/generation/vae_decoder/` | First capability written, to carry the streaming/`end()` lifecycle that no family-private module could express | latents in, u8 `[1, 3, F, H, W]` frames out, optional `video_streamer` sink |
| `VideoPreprocessModule` | `src/capabilities/preprocess/video_preprocess/` | Needed a spec the descriptor could be validated against while the JSON engine was being ported | source frames in, padded/resized frames + `video_geometry` out |
| `DenoiserLoopModule` | `src/capabilities/generation/denoiser_loop/` | Same reason; it also proved loop-carried ports (`cur_process_idx`, `has_next`) compose with capabilities | chunk index in, latents + loop controls out |

Conditions attached to the exception (all three must hold, otherwise the capability is demoted back to a family-private
module or fixed before merge):

1. The exception is temporary by construction: a capability is reviewed as such only while it has one family.
2. **Promotion rule stays unchanged for every new capability**: a new capability is adopted only when a second production
   family needs the same contract. A second family for an existing exception is what retires the exemption for it — the
   common spec and strategy hooks are then reviewed against both models, not just the first.
3. A capability never names a model (G15). Whatever only one model needs stays in that family's `extend_spec` or in a
   family-private module. The three rows above are single-family today, which is exactly why they are listed here rather
   than treated as settled API.

## Adding a family

1. Row in `families.yaml` (`name`, `tasks`, `status`).
2. `src/families/<name>/family.cmake` (append sources to `GENAI_EXT_FAMILY_SOURCES`) and `register.cpp` defining
   `ov::genai::pipeline::ext::register_<name>(ov::pipeline::ModuleRegistrar&)`.
3. Implement the capabilities you can as strategies (see `families/flashvsr/strategies`); the rest are private modules
   derived from `ov::pipeline::IBaseModule` (see `families/demo_scale_add`).
4. A model directory contains one or more `openvino_genai_pipeline*.json` (default `openvino_genai_pipeline.json`, others selected with the `pipeline_config`
   property), each with a top level `"task"` (JSON has no comments: use a `"_comment"` key or docs/) and `global_context.model_type`; `${device}` is replaced by the constructor's
   device. The family's source templates live in `families/<name>/pipeline_templates/`; the converter copies them into the
   model directory. There is no consistency check against any other repository.
5. A family with a converter (`converter:` other than `none` in `families.yaml`, plus `model_types`) defines
   `ov::AnyMap export_model_<name>(ov::Core& core, const ov::AnyMap& request)` (see `families/flashvsr/convert/export_model.cpp`;
   `core` is the host Core with the loaded OpenVINO runtime extensions) and
   lists its sources in `family.cmake` inside `if(GENAI_EXT_WITH_CONVERTER)`: the converter needs OpenVINO developer headers
   (`OpenVINODeveloperPackage`, i.e. the `openvino::core::dev` target found next to `OpenVINOConfig.cmake`, see
   `cmake/converter.cmake`); without them it is not built and the
   extension does not declare `ModelExporter`. Graph builders share the runtime headers of the family (constants, IO names)
   instead of redefining them. `genai-cli export --extension <lib>` calls it in process for that `model_type` (SPI
   `ModelExporter`): it validates the genai-cli options before reading a weight (`dry_run` only validates), converts the
   original checkpoint with the family's modeling code, writes the whole bundle and returns a report with the weight
   compression it wants per IR (genai-cli runs NNCF). Unsupported options must throw; options the user did not set use the
   family's defaults.

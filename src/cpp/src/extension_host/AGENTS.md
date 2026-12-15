# extension_host (GenAI extension host layer)

Host side of `ov::genai::add_extension()` and `ov::genai::GenericPipeline`. See `design_doc/genai_extension_design_v3.md`.

Rules (G1, G3, G14):
- Everything here is new code. Do not change function bodies of existing pipelines from this directory's PRs.
- Allowed includes: `openvino/**`, public genai headers, `utils.hpp` (only for `singleton_core()`).
  Never include `*ImplBase`, schedulers or other pipeline internals. Existing code must not include this directory.
- Never reference symbols of an extension library. The only contact is `dlsym("ov_genai_query_extension")`
  and the pure virtual SPI in `openvino/genai/extension/extension_spi.hpp`.
- Never read files from a model directory. Libraries are loaded only by explicit `add_extension()` calls.
- Only the canonical value set crosses the boundary (`canonical_value.hpp`).

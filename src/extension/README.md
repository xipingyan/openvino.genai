# OpenVINO GenAI extension

`libopenvino_genai_extension.so` adds YAML pipeline based tasks to `ov::genai::GenericPipeline` without changing the
GenAI core API. The first task is FlashVSR video super resolution (`video_super_resolution`).

```cpp
ov::genai::add_extension("<ov>/openvino_extensions/libopenvino_runtime_extension.so");  // ve1 ops + GPU kernels
ov::genai::add_extension("<genai>/libopenvino_genai_extension.so");
ov::genai::GenericPipeline pipe("/models/flashvsr_v1_1_tiny", "GPU", {{"cache_dir", "./ov_cache"}});
auto out = pipe.generate({{"video", u8_tensor_FHW3}, {"seed", 0}, {"video_streamer", on_chunk}});
```

Both libraries must be built against the same OpenVINO build as the host. Nothing is loaded implicitly.

Build: `-DENABLE_GENAI_EXTENSION=ON` (add `-DENABLE_PYTHON=ON` for the Python tests). Rules and layout:
[AGENTS.md](AGENTS.md).

Pipeline properties (`GenericPipeline` constructor): `pipeline_config` (yaml name inside the model directory, default
`pipeline.yaml`), `cache_dir` (prefix for every module that declares a `cache_dir` param), `<module>.<param>`
(overrides a module param). Other keys are rejected.

FlashVSR bundles ship `pipeline.yaml` (output resolution selected per call with the `out_w`/`out_h` inputs, multiples of
128, 0 = 1080p default) and variants such as `pipeline_1080p.yaml` (fixed 1080p) and `pipeline_long_video_*.yaml`
(per-chunk loop); see the headers in `src/families/flashvsr/pipeline_templates/`.

Python sample: [samples/python/generic_pipeline.py](samples/python/generic_pipeline.py) (FlashVSR). It reads and writes
video with OpenCV, like the other GenAI samples, so install the common sample requirements first:
`pip install -r ../../samples/deployment-requirements.txt` (provides `opencv-python`; `numpy` comes with OpenVINO). No
external `ffmpeg` is needed.

Checks: `tools/check_purity.py`.

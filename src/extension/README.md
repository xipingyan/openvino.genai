# OpenVINO GenAI extension

`libopenvino_genai_extension.so` adds pipeline based tasks to `ov::genai::dev::GenericPipeline` without changing the
GenAI core API. The first task is FlashVSR video super resolution (`video_super_resolution`).

```cpp
// registers libopenvino_runtime_extension (ve1 ops + GPU kernels) it links against, too
ov::genai::dev::add_extension("<genai>/libopenvino_genai_extension.so");
ov::genai::dev::GenericPipeline pipe("/models/flashvsr_v1_1_tiny", "GPU", {{"cache_dir", "./ov_cache"}});
auto out = pipe.generate({{"video", u8_tensor_FHW3}, {"seed", 0}, {"video_streamer", on_chunk}});
```

The extension must be built against the same OpenVINO and GenAI build as the host (`abi_tag` handshake). Nothing is
loaded implicitly; the library stays loaded until the process exits.

Build: `-DENABLE_GENAI_EXTENSION=ON` (add `-DENABLE_PYTHON=ON` for the Python tests). Rules and layout:
[AGENTS.md](AGENTS.md).

Pipeline properties (`GenericPipeline` constructor): `pipeline_config` (file name inside the model directory, default
`openvino_genai_pipeline.json`), `cache_dir` (prefix for every module that declares a `cache_dir` param), `<module>.<param>`
(overrides a module param). Other keys are rejected.

FlashVSR bundles ship `openvino_genai_pipeline.json` (output resolution selected per call with the `out_w`/`out_h` inputs, multiples of
128, 0 = 1080p default) and variants such as `openvino_genai_pipeline.1080p.json` (fixed 1080p) and `openvino_genai_pipeline.long_video_*.json`
(per-chunk loop); see [docs/families/flashvsr.md](docs/families/flashvsr.md).

Python sample: [samples/python/generic_pipeline.py](samples/python/generic_pipeline.py) (FlashVSR). It reads and writes
video with OpenCV, like the other GenAI samples, so install the common sample requirements first:
`pip install -r ../../samples/deployment-requirements.txt` (provides `opencv-python`; `numpy` comes with OpenVINO). No
external `ffmpeg` is needed.

Checks: `../extension_sdk/tools/check_purity.py`. SPI headers and host tests: `../extension_sdk/`.

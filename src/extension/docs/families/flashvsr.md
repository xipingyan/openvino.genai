# FlashVSR pipeline variants

The model directory contains `openvino_genai_pipeline.json` (default) and the variants below. A variant is selected with
the GenericPipeline property `pipeline_config` (for example `openvino_genai_pipeline.1080p.json`). JSON has no comments, so
the notes of each variant live here.

### openvino_genai_pipeline.json (default)

```text
Copyright (C) 2026 Intel Corporation

FlashVSR v1.1 tiny -- SINGLE-SHOT form with a RUNTIME-SELECTABLE output resolution.

Same wiring as `openvino_genai_pipeline.1080p.json` (see its notes below for the two ways the result leaves the pipeline), plus
two pipeline inputs, `out_w` and `out_h` (Int, pixels), that choose the output resolution of one
generate() call:
* both must be multiples of video_preprocess's `size_multiple` (128): the caller rounds up itself
(1080p -> 1920x1152, 720p -> 1280x768); anything else is an error. Setting only one is an error.
* 0 or no value selects the default below (video_preprocess target_width/target_height = 1920x1152,
i.e. 1080p). A request applies to that one call only; nothing is remembered between calls.
When the resolution changes, denoiser_loop and vae_decoder reshape lq_proj_in / tc_decoder to the new
STATIC shape and recompile before inferring (the first run at a new resolution is slow, later runs are
not; the compiled-model cache keeps one blob per resolution). An unchanged resolution recompiles
nothing. A module with a non-zero `target_video_*` always follows the video_geometry it is given;
`target_video_*` is then only the INITIAL resolution it compiles for, and should match
video_preprocess's default.

Default FlashVSR pipeline (`openvino_genai_pipeline.json`, used when `pipeline_config` is not set).

`out_w`/`out_h` are declared inputs of this pipeline: pass both on every generate() call (0 selects the
default). Use `openvino_genai_pipeline.1080p.json` when the resolution is fixed.

Run (pass out_w/out_h as often as needed):
python samples/python/generic_pipeline.py --models-path <bundle> \
--input in.mp4 --output out.avi --ov-extension <...> --genai-extension <...> \
--out-width 1280 --out-height 768 --max-frames 33
```

### openvino_genai_pipeline.1080p.json

```text
Copyright (C) 2026 Intel Corporation

FlashVSR v1.1 tiny -- SINGLE-SHOT form, fixed 1080p output (1920x1152).

One run() denoises the whole clip into one `video_latents` tensor and one run() decodes all of it, so
peak host memory is O(total frames) in the latents and, unless the output is streamed (below), in the
decoded u8 frames. For long videos use the per-chunk loop form (`openvino_genai_pipeline.long_video_dynamic.json`), which
keeps one chunk in memory at a time.

Two ways to get the result out (the pipeline has no file writer):
1. `video_streamer` (port type VideoStreamerVariantPtr), a generate() input supplied by the application.
With `drop_video_output_when_streaming` (true by default, set on vae_decoder below) the decoded clip is
never assembled: vae_decoder streams it to the application one decoder call (a few frames) at a time,
then calls end(), and `video` is left EMPTY. What to do with the chunks (encode, display, ...) is up
to the application.
2. `video` on the pipeline result. When the application passes no streamer, vae_decoder assembles the
whole clip and `video` carries it (u8 [1, 3, F, H, W]) -- the same JSON serves both.

Run (selected with the `pipeline_config` property of GenericPipeline):
python samples/python/generic_pipeline.py --models-path <bundle> --config openvino_genai_pipeline.1080p.json \
--input in.mp4 --output out.avi --ov-extension <...> --genai-extension <...> --max-frames 121
```

### openvino_genai_pipeline.long_video_dynamic.json

```text
Copyright (C) 2026 Intel Corporation

FlashVSR v1.1 tiny -- LONG-VIDEO form: per-chunk loop, result streamed to the application, with a
RUNTIME-SELECTABLE output resolution.

Pipeline inputs `out_w` and `out_h` (Int, pixels) choose the output resolution of one generate() call --
i.e. of one whole clip. Pass both on every generate() call:
* both must be multiples of `size_multiple` (128), the caller rounds up itself (1080p -> 1920x1152,
720p -> 1280x768); setting only one, or a non-multiple, is an error;
* 0 selects video_preprocess's default target (1920x1152, i.e. 1080p); a request applies to that one
generate() call only.
denoiser_loop and vae_decoder (non-zero `target_video_*`) recompile lq_proj_in / tc_decoder for a new
resolution at CHUNK 0 of the new clip; the models stay resident for the clip's remaining chunks, and a
resolution change after chunk 0 is rejected. `video_preprocess` runs outside the loop, so out_w/out_h
are wired to it only -- the loop body just sees the resulting `video_geometry`.

The 1080p default needs far more device memory than `openvino_genai_pipeline.long_video_scale_1.5.json`'s 1280x640
(see MEMORY).

Relationship to openvino_genai_pipeline.1080p.json
--------------------------------------------------
`openvino_genai_pipeline.1080p.json` is the SINGLE-SHOT form: one run() denoises the whole clip into one `video_latents`
tensor, then one run() decodes all of it. Its peak is therefore O(total frames) in the latents
(and, with drop_video_output_when_streaming: false, in the assembled u8 frames).

This config is the LOOP form. `chunk_loop` runs its body once per STREAMING CHUNK -- the exact
loop the reference runs, `for cur_process_idx in range(process_total_num)` in
diffsynth/pipelines/flashvsr_tiny_long.py. Each iteration denoises one chunk, decodes just that
chunk and hands its frames to the application, so neither the latents nor the decoded frames
ever exist for more than one chunk at a time.

The ports that make the loop work (all optional, all wired here):
denoiser_loop.cur_process_idx     <- loop-carried from denoiser_loop.next_process_idx
vae_decoder.latent_frame_offset   <- denoiser_loop.latent_frame_offset
vae_decoder.has_more              <- denoiser_loop.has_more_chunks  (also the loop's exit test)
Unwiring them reverts a module to its whole-clip behaviour, which is what `openvino_genai_pipeline.1080p.json` uses.

HOW THE RESULT LEAVES THE PIPELINE
----------------------------------
The body has no sink module. The application hands the pipeline a `video_streamer` (port type
VideoStreamerVariantPtr) and `vae_decoder` delivers every decoded chunk to it, as soon as that
chunk is decoded, through the streamer's write(): u8 [1, 3, F, H, W], F = 21 for the first chunk
and 8 afterwards, in playback order. After the last chunk it calls end(), so the application can
finalize whatever it is producing. What it does with the chunks (display, encode, send over a
network, ...) is its business.

pipeline_params.video_streamer      the application's streamer, declared as a pipeline input
chunk_loop / chunk_params           pass it through to the loop body (matched by port NAME)
vae_decoder.video_streamer          receives each chunk
vae_decoder.has_more                tells vae_decoder which chunk is the last, i.e. when to end()
(no save_video)                     nothing is written by the pipeline itself

The output frame rate is not known to the pipeline (it only ever sees pixels). The application that
owns the streamer decides it (the Python sample uses the frame rate of the input video).

If the streamer's write() returns anything but RUNNING, vae_decoder calls end() right away and
stops delivering chunks for that video; the loop itself still runs to completion.

With a streamer, the `video` output of vae_decoder is left empty (drop_video_output_when_streaming
defaults to true), and nothing consumes it here anyway.

WHAT STAYS OUTSIDE THE LOOP
---------------------------
`video_preprocess` runs ONCE: it produces the whole clip's source-resolution u8 `raw_data` plus
the companion `video_geometry`, and every chunk cuts its own windows out of that same tensor.
LoopModule seeds the body's inputs once before the first iteration, so this costs no copying per
iteration.

WHY THERE IS NO `enable_dynamic_weights` HERE
---------------------------------------------
`openvino_genai_pipeline.1080p.json` sets it on denoiser_loop and vae_decoder so the engine releases each compiled model
right after its run(), making the peak max(denoiser, vae) instead of their sum. That is safe
there because the whole clip is one run().

Inside this loop one run() is one CHUNK, and FlashVSR is a causal streaming model. Three pieces
of state link chunk i to chunk i+1: lq_proj_in's conv2 cache and dit's per-layer
cache_k/cache_v Variables (both inside the compiled models), and tc_decoder's mem-state double
buffer. Releasing weights per run would reset all of them at every chunk boundary. Both modules
therefore report supports_dynamic_weights()==false as soon as their per-chunk port is wired, so
the engine keeps their weights resident no matter what this file asks for.

The cost is the smaller of the two resident models; the loop repays it many times over by
removing buffers that otherwise grow without bound in the video's length.

MEMORY
------
The dit KV cache is a major resident allocation and is proportional to the OUTPUT area, not to the
video length: per layer and per k/v it is [kv_len+1, base_h*base_w, block_tokens, dim] f32
= [4, one_len, 128, 1536], i.e. one_len * 3 MiB, times 2 (k and v) times 30 layers
= one_len * 180 MiB, where one_len = (out_w/128) * (out_h/128).
At the 1080p default (1920x1152) one_len = 15 * 9 = 135, so the KV cache alone is ~24300 MiB
(~23.7 GiB); at 720p (1280x768) one_len = 60 and it is ~10.5 GiB. Model weights, activations, and the
decoder require additional memory. These are estimates, not tested minimums.

NOTE: vae_decoder must stay on GPU -- the exported tc_decoder graph does not compile on CPU.

Run (720p output):
python samples/python/generic_pipeline.py --models-path <bundle> \
--config openvino_genai_pipeline.long_video_dynamic.json --input in.mp4 --output out.avi \
--ov-extension <...> --genai-extension <...> --out-width 1280 --out-height 768 --max-frames 41
```

### openvino_genai_pipeline.long_video_scale_1.5.json

```text
Copyright (C) 2026 Intel Corporation

FlashVSR v1.1 tiny -- LONG-VIDEO form: per-chunk loop, result streamed to the application.

Relationship to openvino_genai_pipeline.1080p.json
--------------------------------------------------
`openvino_genai_pipeline.1080p.json` is the SINGLE-SHOT form: one run() denoises the whole clip into one `video_latents`
tensor, then one run() decodes all of it. Its peak is therefore O(total frames) in the latents
(and, with drop_video_output_when_streaming: false, in the assembled u8 frames).

This config is the LOOP form. `chunk_loop` runs its body once per STREAMING CHUNK -- the exact
loop the reference runs, `for cur_process_idx in range(process_total_num)` in
diffsynth/pipelines/flashvsr_tiny_long.py. Each iteration denoises one chunk, decodes just that
chunk and hands its frames to the application, so neither the latents nor the decoded frames
ever exist for more than one chunk at a time.

The ports that make the loop work (all optional, all wired here):
denoiser_loop.cur_process_idx     <- loop-carried from denoiser_loop.next_process_idx
vae_decoder.latent_frame_offset   <- denoiser_loop.latent_frame_offset
vae_decoder.has_more              <- denoiser_loop.has_more_chunks  (also the loop's exit test)
Unwiring them reverts a module to its whole-clip behaviour, which is what `openvino_genai_pipeline.1080p.json` uses.

HOW THE RESULT LEAVES THE PIPELINE
----------------------------------
The body has no sink module. The application hands the pipeline a `video_streamer` (port type
VideoStreamerVariantPtr) and `vae_decoder` delivers every decoded chunk to it, as soon as that
chunk is decoded, through the streamer's write(): u8 [1, 3, F, H, W], F = 21 for the first chunk
and 8 afterwards, in playback order. After the last chunk it calls end(), so the application can
finalize whatever it is producing. What it does with the chunks (display, encode, send over a
network, ...) is its business.

pipeline_params.video_streamer      the application's streamer, declared as a pipeline input
chunk_loop / chunk_params           pass it through to the loop body (matched by port NAME)
vae_decoder.video_streamer          receives each chunk
vae_decoder.has_more                tells vae_decoder which chunk is the last, i.e. when to end()
(no save_video)                     nothing is written by the pipeline itself

The output frame rate is not known to the pipeline (it only ever sees pixels). The application that
owns the streamer decides it (the Python sample uses the frame rate of the input video).

If the streamer's write() returns anything but RUNNING, vae_decoder calls end() right away and
stops delivering chunks for that video; the loop itself still runs to completion.

With a streamer, the `video` output of vae_decoder is left empty (drop_video_output_when_streaming
defaults to true), and nothing consumes it here anyway.

WHAT STAYS OUTSIDE THE LOOP
---------------------------
`video_preprocess` runs ONCE: it produces the whole clip's source-resolution u8 `raw_data` plus
the companion `video_geometry`, and every chunk cuts its own windows out of that same tensor.
LoopModule seeds the body's inputs once before the first iteration, so this costs no copying per
iteration.

WHY THERE IS NO `enable_dynamic_weights` HERE
---------------------------------------------
`openvino_genai_pipeline.1080p.json` sets it on denoiser_loop and vae_decoder so the engine releases each compiled model
right after its run(), making the peak max(denoiser, vae) instead of their sum. That is safe
there because the whole clip is one run().

Inside this loop one run() is one CHUNK, and FlashVSR is a causal streaming model. Three pieces
of state link chunk i to chunk i+1: lq_proj_in's conv2 cache and dit's per-layer
cache_k/cache_v Variables (both inside the compiled models), and tc_decoder's mem-state double
buffer. Releasing weights per run would reset all of them at every chunk boundary. Both modules
therefore report supports_dynamic_weights()==false as soon as their per-chunk port is wired, so
the engine keeps their weights resident no matter what this file asks for.

The cost is the smaller of the two resident models; the loop repays it many times over by
removing buffers that otherwise grow without bound in the video's length.

SCALE
-----
The configured `scale: 1.5` requires substantial GPU memory. The dit KV cache is a major
resident allocation and is proportional to the OUTPUT area, not to the video length:
per layer and per k/v it is [kv_len+1, base_h*base_w, block_tokens, dim] f32
= [4, one_len, 128, 1536], i.e. one_len * 3 MiB, times 2 (k and v) times 30 layers
= one_len * 180 MiB.
For an 868x504 input at scale 1.5: 1302x756 -> floored to the 128 grid ->
1280x640 output, so one_len = (1280/128) * (640/128) = 50 and the KV cache alone is
~9000 MiB (~8.8 GiB). Model weights, activations, and the decoder require additional memory.
This is an estimate, not a tested minimum; lower `scale` only after confirming the resulting
output resolution is supported by the model and calculating its KV cache requirement.

NOTE: vae_decoder must stay on GPU -- the exported tc_decoder graph does not compile on CPU.

Run:
python samples/python/generic_pipeline.py --models-path <bundle> \
--config openvino_genai_pipeline.long_video_scale_1.5.json --input in.mp4 --output out.avi \
--ov-extension <...> --genai-extension <...> --max-frames 41
```

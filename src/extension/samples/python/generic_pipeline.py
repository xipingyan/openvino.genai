#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Runs a FlashVSR model directory through ov_genai.dev.GenericPipeline. The input video is decoded and the output video is
written with OpenCV (MJPG in an AVI container, as in samples/python/video_generation/video_utils.py).

Requires opencv-python and numpy: pip install -r <genai>/samples/deployment-requirements.txt

  generic_pipeline.py --models-path DIR --input in.mp4 --output out.avi --genai-extension libopenvino_genai_extension.so [--device GPU] [--seed 0] [--max-frames 121] [--no-stream]
"""

import argparse
import time

import cv2
import numpy as np


def import_genai():
    # openvino_genai needs the OpenVINO python package; the build tree only has the standalone py_openvino_genai.
    try:
        import openvino_genai as ov_genai
    except ImportError:
        import py_openvino_genai as ov_genai
    return ov_genai


def decode(path, max_frames):
    """Decodes every frame (no frame rate conversion) to a u8 [F, H, W, 3] RGB array; returns (frames, fps)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open the video file: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while not max_frames or len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        # OpenCV decodes to BGR; GenAI video inputs are RGB.
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return np.stack(frames), fps


class Encoder:
    def __init__(self, path, fps, raw_path=None):
        self.path, self.fps, self.writer = path, fps, None
        self.raw = open(raw_path, "wb") if raw_path else None
        self.frames = 0
        self.hw = None  # (H, W) of the output frames
        self.chunks = 0
        self.save = True  # False: only count frames (timing iterations after the first)

    def write(self, video):  # u8 [1, 3, F, H, W]
        self.chunks += 1
        self.hw = tuple(video.shape[3:5])
        print(f"output #{self.chunks}: shape={tuple(video.shape)}")
        if not self.save:
            self.frames += video.shape[2]
            return
        frames = np.ascontiguousarray(video[0].transpose(1, 2, 3, 0))  # [F, H, W, 3] RGB
        if self.writer is None:
            h, w = frames.shape[1:3]
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self.writer = cv2.VideoWriter(self.path, cv2.CAP_OPENCV_MJPEG, fourcc, self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(f"VideoWriter failed to open: {self.path}")
        for frame in frames:
            self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if self.raw:
            self.raw.write(frames.tobytes())
        self.frames += frames.shape[0]

    def close(self):
        if self.writer:
            self.writer.release()
        if self.raw:
            self.raw.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-path", required=True, help="directory with the IR models and openvino_genai_pipeline*.json")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ov-extension", help="optional: the GenAI extension registers its OpenVINO runtime extension "
                    "itself; a second copy of that library is rejected")
    ap.add_argument("--genai-extension", required=True)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--config", help="pipeline config inside models-path (default openvino_genai_pipeline.json)")
    ap.add_argument("--raw-output", help="also write the raw rgb24 frames to this file")
    ap.add_argument("--no-stream", action="store_true", help="return the whole video instead of streaming it")
    ap.add_argument("--iterations", type=int, default=1,
                    help="number of generate() calls (performance test); the output file is written by the first one only")
    ap.add_argument("--out-width", type=int, help="output width (dynamic pipelines only; multiple of 128, 0 = default)")
    ap.add_argument("--out-height", type=int, help="output height (dynamic pipelines only; multiple of 128, 0 = default)")
    args = ap.parse_args()

    ov_genai = import_genai()
    if args.ov_extension:
        ov_genai.dev.add_extension(args.ov_extension)
    ov_genai.dev.add_extension(args.genai_extension)

    frames, fps = decode(args.input, args.max_frames)
    props = {"pipeline_config": args.config} if args.config else {}
    t0 = time.time()
    pipe = ov_genai.dev.GenericPipeline(args.models_path, args.device, **props)
    t1 = time.time()
    print(f"task={pipe.task_type()} input={frames.shape} load={t1 - t0:.1f}s")

    encoder = Encoder(args.output, fps, args.raw_output)
    inputs = {"video": frames, "seed": args.seed}
    if args.out_width is not None or args.out_height is not None:
        inputs["out_w"] = args.out_width or 0
        inputs["out_h"] = args.out_height or 0
    if not args.no_stream:
        def on_chunk(chunk):
            if "video" in chunk:
                encoder.write(chunk["video"])
            return ov_genai.StreamingStatus.RUNNING
        inputs["video_streamer"] = on_chunk
    times = []
    try:
        for i in range(max(args.iterations, 1)):
            encoder.save = i == 0
            encoder.frames = 0
            encoder.chunks = 0
            ti = time.time()
            out = pipe.generate(inputs)
            if out.get("video") is not None and out["video"].size:
                encoder.write(out["video"])
            times.append(time.time() - ti)
            if encoder.hw:
                print(f"output: {encoder.chunks} chunks, shape=({encoder.frames}, {encoder.hw[0]}, {encoder.hw[1]}, 3)")
            print(f"iteration {i + 1}/{args.iterations}: generate={times[-1]:.2f}s output_frames={encoder.frames} "
                  f"{times[-1] / max(encoder.frames, 1):.3f} s/frame")
            if i == 0:
                encoder.close()
    finally:
        encoder.close()
    if len(times) > 1:
        rest = times[1:]
        print(f"summary: first={times[0]:.2f}s  rest avg={sum(rest) / len(rest):.2f}s min={min(rest):.2f}s "
              f"max={max(rest):.2f}s ({len(rest)} runs)")
    print(f"generate={sum(times):.1f}s total -> {args.output}")


if __name__ == "__main__":
    main()

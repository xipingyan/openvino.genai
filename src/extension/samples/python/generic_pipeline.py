#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Runs a FlashVSR bundle through ov_genai.GenericPipeline. The input video is decoded with the external ffmpeg; the
output video is written with OpenCV (MJPG in an AVI container, as in samples/python/video_generation/video_utils.py).

  generic_pipeline.py --bundle DIR --input in.mp4 --output out.avi --ov-extension libopenvino_runtime_extension.so \
      --genai-extension libopenvino_genai_extension.so [--device GPU] [--seed 0] [--max-frames 121] [--no-stream]
"""

import argparse
import subprocess
import sys
import time

import cv2
import numpy as np


def import_genai(py_dir):
    if py_dir:
        sys.path.insert(0, py_dir)
        import py_openvino_genai as ov_genai
    else:
        import openvino_genai as ov_genai
    return ov_genai


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate",
         "-of", "csv=p=0", path], check=True, capture_output=True, text=True).stdout.strip().split(",")
    num, den = out[2].split("/")
    return int(out[0]), int(out[1]), float(num) / float(den)


def decode(path, max_frames):
    width, height, fps = probe(path)
    # rawvideo's default sync duplicates / drops frames of variable frame rate videos; keep one frame per decoded frame.
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    raw = subprocess.run(cmd + ["-"], check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    return frames, fps


class Encoder:
    def __init__(self, path, fps, raw_path=None):
        self.path, self.fps, self.writer = path, fps, None
        self.raw = open(raw_path, "wb") if raw_path else None
        self.frames = 0

    def write(self, video):  # u8 [1, 3, F, H, W]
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
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ov-extension", required=True)
    ap.add_argument("--genai-extension", required=True)
    ap.add_argument("--py-dir", help="directory containing py_openvino_genai (defaults to the openvino_genai package)")
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--config", help="pipeline yaml inside the bundle (default pipeline.yaml)")
    ap.add_argument("--raw-output", help="also write the raw rgb24 frames to this file")
    ap.add_argument("--no-stream", action="store_true", help="return the whole video instead of streaming it")
    args = ap.parse_args()

    ov_genai = import_genai(args.py_dir)
    ov_genai.add_extension(args.ov_extension)
    ov_genai.add_extension(args.genai_extension)

    frames, fps = decode(args.input, args.max_frames)
    props = {"pipeline_config": args.config} if args.config else {}
    t0 = time.time()
    pipe = ov_genai.GenericPipeline(args.bundle, args.device, **props)
    t1 = time.time()
    print(f"task={pipe.task_type()} input={frames.shape} load={t1 - t0:.1f}s")

    encoder = Encoder(args.output, fps, args.raw_output)
    inputs = {"video": frames, "seed": args.seed}
    if not args.no_stream:
        def on_chunk(chunk):
            if "video" in chunk:
                encoder.write(chunk["video"])
            return ov_genai.StreamingStatus.RUNNING
        inputs["video_streamer"] = on_chunk
    try:
        out = pipe.generate(inputs)
        if out.get("video") is not None:
            encoder.write(out["video"])
    finally:
        encoder.close()
    print(f"generate={time.time() - t1:.1f}s output_frames={encoder.frames} -> {args.output}")


if __name__ == "__main__":
    main()

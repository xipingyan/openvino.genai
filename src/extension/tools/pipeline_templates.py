#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""FlashVSR pipeline.yaml templates derived from the mx sample YAMLs.

Only three mechanical edits are allowed (design v3 5.2):
  1. a top level `task: video_super_resolution` line,
  2. model_path / cache_dir relative to the bundle directory,
  3. `device: GPU` becomes `device: ${device}`.

  pipeline_templates.py --check [--mx-dir DIR]     fail if a template differs from the transformed mx YAML
  pipeline_templates.py --generate [--mx-dir DIR]  rewrite the templates from the mx YAMLs
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATES = HERE.parent / "src/families/flashvsr/pipeline_templates"
DEFAULT_MX = Path("/home/xiping/mygithub/modular_genai/openvino.pipeline.mx/samples/config_yaml/flashvsr_v1_1_tiny")

# mx file -> template name. config_vae_decoder.yaml needs SaveVideoModule (test only module) and is not shipped.
FILES = {
    "config.yaml": "pipeline.yaml",
    "config_720p.yaml": "pipeline_720p.yaml",
    "config_512.yaml": "pipeline_512.yaml",
    "config_2k.yaml": "pipeline_2k.yaml",
    "config_dynamic.yaml": "pipeline_dynamic.yaml",
    "config_long_video.yaml": "pipeline_long_video.yaml",
    "config_long_video_dynamic.yaml": "pipeline_long_video_dynamic.yaml",
    "config_preprocess.yaml": "pipeline_preprocess.yaml",
}


def transform(text):
    text = re.sub(r'^(\s*model_path:\s*)"\./tests/test_models/flashvsr_v1_1_tiny_ir"', r'\1"."', text, flags=re.M)
    text = re.sub(r'^(\s*cache_dir:\s*)"\./ov_cache_dir/([^"]+)"', r'\1"./ov_cache/\2"', text, flags=re.M)
    text = re.sub(r"^(\s*device:\s*)GPU\b", r"\1${device}", text, flags=re.M)
    text, n = re.subn(r"^global_context:", "task: video_super_resolution\nglobal_context:", text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit("no top level global_context found")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--mx-dir", default=str(DEFAULT_MX))
    args = ap.parse_args()
    mx = Path(args.mx_dir)
    bad = 0
    for src_name, dst_name in FILES.items():
        expected = transform((mx / src_name).read_text())
        dst = TEMPLATES / dst_name
        if args.generate:
            TEMPLATES.mkdir(parents=True, exist_ok=True)
            dst.write_text(expected)
        elif not dst.exists() or dst.read_text() != expected:
            print(f"MISMATCH: {dst_name} differs from {src_name} beyond the allowed edits")
            bad += 1
    print("pipeline_templates: " + ("FAILED" if bad else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

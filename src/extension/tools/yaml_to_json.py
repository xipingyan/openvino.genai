#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""One-off migration of pipeline YAML templates to openvino_genai_pipeline*.json (design v4 section 7).

  yaml_to_json.py SRC.yaml DST.json [--comments-md DOC.md --title TITLE]

Writes the JSON file, verifies it loads to the same data as the YAML and optionally appends the comments of the YAML
(JSON has no comments) to a markdown file. Not part of the build.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--comments-md")
    ap.add_argument("--title")
    args = ap.parse_args()

    text = Path(args.src).read_text()
    data = yaml.safe_load(text)
    Path(args.dst).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if json.loads(Path(args.dst).read_text()) != data:
        print("JSON differs from YAML", file=sys.stderr)
        return 1

    if args.comments_md:
        comments = [line[1:].lstrip(" ") if line.startswith("#") else None for line in text.splitlines()]
        body = "\n".join(c for c in comments if c is not None).strip()
        if body:
            with open(args.comments_md, "a") as out:
                out.write(f"\n### {args.title or Path(args.dst).name}\n\n```text\n{body}\n```\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

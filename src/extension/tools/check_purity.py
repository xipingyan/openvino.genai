#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Checks the purity rules of the GenAI extension design (G1, G2, G3).

  check_purity.py --genai-tree [--base master]
      G1/G3: every change outside src/extension/ and src/cpp/src/extension_host/ must be on the whitelist and
      must only add lines to existing files; nothing outside extension_host/ may include it.
  check_purity.py --symbols LIB --baseline FILE
      G2: exports of LIB minus the baseline must be GenericPipeline / add_extension members, or weak
      ov::Any::Impl<...> template artifacts. `FILE` is `nm -D --defined-only -C <master lib>` with the address and
      type columns removed, sorted. Use --write-baseline to create it.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

OWN_PREFIXES = ("src/extension/", "src/cpp/src/extension_host/")

# Existing files that may receive additions (design §4.6).
MODIFIED_WHITELIST = {
    "src/cpp/include/openvino/genai/extensions.hpp",
    "src/python/py_openvino_genai.cpp",
    "src/python/openvino_genai/__init__.py",
    "src/python/openvino_genai/py_openvino_genai.pyi",
    "src/CMakeLists.txt",
}
# New public / binding files outside the own directories.
ADDED_WHITELIST = {
    "src/cpp/include/openvino/genai/generic_pipeline.hpp",
    "src/cpp/include/openvino/genai/extension/extension_spi.hpp",
    "src/python/py_generic_pipeline.cpp",
}

ALLOWED_NEW_EXPORT = re.compile(
    r"GenericPipeline|ov::genai::add_extension|ov::Any::Impl<|guard variable for ov::Any::Impl<|typeinfo (name )?for ov::Any::Impl<|typeinfo (name )?for std::(vector|_Vector_base|monostate)"
)


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout


def check_tree(base):
    errors = []
    status = git("diff", "--name-status", "--no-renames", base).splitlines()
    status += ["A\t" + p for p in git("ls-files", "--others", "--exclude-standard").splitlines()]
    numstat = {}
    for line in git("diff", "--numstat", "--no-renames", base).splitlines():
        added, deleted, path = line.split("\t")
        numstat[path] = (added, deleted)
    for line in status:
        code, path = line.split("\t", 1)
        if path.startswith(OWN_PREFIXES):
            continue
        if code == "A":
            if path not in ADDED_WHITELIST and path not in MODIFIED_WHITELIST:
                errors.append(f"G1: new file outside allowed places: {path}")
        elif code == "M":
            if path not in MODIFIED_WHITELIST:
                errors.append(f"G1: existing file modified but not whitelisted: {path}")
            elif numstat.get(path, ("0", "0"))[1] not in ("0",):
                errors.append(f"G1: whitelisted file has deleted/changed lines (must be add only): {path}")
        else:
            errors.append(f"G1: unexpected change {code} {path}")

    for path in (REPO / "src").rglob("*"):
        if path.suffix not in (".cpp", ".hpp", ".h", ".c") or not path.is_file():
            continue
        rel = path.relative_to(REPO).as_posix()
        if rel.startswith(OWN_PREFIXES) or "/build" in rel:
            continue
        if "extension_host/" in path.read_text(errors="ignore"):
            errors.append(f"G3: {rel} includes extension_host")

    for path in (REPO / "src/cpp/src/extension_host").glob("*.[ch]pp"):
        for i, text in enumerate(path.read_text().splitlines(), 1):
            m = re.match(r'#\s*include\s+"([^"]+)"', text)
            if m and not re.match(
                r"(extension_host/|openvino/|utils\.hpp$)", m.group(1)
            ):
                errors.append(f"G3: {path.name}:{i} includes disallowed header {m.group(1)}")
    return errors


def exports(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", "-C", lib], check=True, capture_output=True, text=True).stdout
    lines = set()
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            lines.add(parts[2])
    return lines


def check_symbols(lib, baseline):
    base = set(Path(baseline).read_text().splitlines())
    base_stripped = {b.strip() for b in base}
    new = {n for n in exports(lib) if n.strip() not in base_stripped}
    errors = [f"G2: unexpected new export: {n}" for n in sorted(new) if not ALLOWED_NEW_EXPORT.search(n)]
    if not any("add_extension" in n for n in new):
        errors.append("G2: add_extension is not exported")
    if not any("GenericPipeline" in n for n in new):
        errors.append("G2: GenericPipeline is not exported")
    needed = subprocess.run(["readelf", "-d", lib], capture_output=True, text=True).stdout
    if re.search(r"NEEDED.*extension", needed):
        errors.append("G2: host library links an extension library")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genai-tree", action="store_true")
    ap.add_argument("--base", default="master")
    ap.add_argument("--symbols")
    ap.add_argument("--baseline")
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args()

    errors = []
    if args.genai_tree:
        errors += check_tree(args.base)
    if args.symbols:
        if args.write_baseline:
            Path(args.baseline).write_text("\n".join(sorted(exports(args.symbols))) + "\n")
        else:
            errors += check_symbols(args.symbols, args.baseline)
    for e in errors:
        print(e)
    print("check_purity: " + ("FAILED" if errors else "OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

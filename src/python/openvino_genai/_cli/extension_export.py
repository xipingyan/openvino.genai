# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Conversion of models with the modeling code of OpenVINO GenAI extensions: ``genai-cli export --extension LIB ...``.

The libraries given with ``--extension`` are loaded with ``openvino_genai.dev.add_extension``. A GenAI extension
registers the OpenVINO runtime extension it links against itself, so usually only the GenAI extension is given. A loaded
GenAI extension declares the model types (``model_type`` of the checkpoint's config.json) it converts and converts them
itself, in this process (``openvino_genai.dev.export_model_with_extensions``); for every other model
``export_with_extensions`` returns None and genai-cli converts the model itself (natively or with optimum-intel).

The options of ``genai-cli export`` the user set are passed to the extension, which accepts the ones it supports and
rejects the others before it reads a weight. An option the user did not set is not passed: the extension uses its own
defaults. The extension resolves the weight compression options into a compression per IR (see its report); the NNCF
call is the shared one of genai-cli (``WeightCompressionConfig.compress``).
"""

import gc
import os
import re
import shutil
import signal
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

# genai-cli's own options that are not export options of the model.
_NOT_OPTIONS = {"command", "model", "output", "extension"}


def strip_extension_args(argv: list[str]) -> list[str]:
    """``argv`` without ``--extension LIB`` / ``--extension=LIB``: optimum-cli does not know them."""
    stripped, skip = [], False
    for item in argv:
        if skip:
            skip = False
        elif item == "--extension":
            skip = True
        elif not item.startswith("--extension="):
            stripped.append(item)
    return stripped


def _host():
    import openvino_genai

    return openvino_genai.dev


def _user_options(parser: ArgumentParser, args: Namespace) -> dict:
    """The export options the user set (different from the default), by long name with '_'."""
    defaults = vars(parser.parse_args(["export", "-m", "_", "_"]))
    return {
        key: value
        for key, value in vars(args).items()
        if key not in _NOT_OPTIONS and value != defaults.get(key)
    }


def _message(error: Exception) -> str:
    """The text of an OpenVINO exception without its `Exception from <source>:<line>:` and `Check '...' failed at
    <source>:<line>:` prefixes."""
    text = re.sub(r"Exception from \S+:\d+:", " ", str(error))
    text = re.sub(r"Check '.*?' failed at \S+:\d+:", " ", text)
    return " ".join(text.split())


def _compress_submodels(report: dict, bundle: Path) -> None:
    """Applies the weight compression the extension asked for, IR by IR (read, compress, save, release)."""
    submodels = [submodel for submodel in report.get("submodels", []) if "compression" in submodel]
    if not submodels:
        return
    import openvino as ov

    from openvino_genai._cli.exporters.common import WeightCompressionConfig

    # The IRs hold operations of the OpenVINO runtime extension: this Core needs it too.
    core = ov.Core()
    for library in report.get("ov_extensions", []):
        core.add_extension(library)
    for submodel in submodels:
        xml = bundle / submodel["file"]
        compressed = xml.with_name(xml.stem + ".nncf.xml")
        mode = submodel["compression"]["mode"]
        print(f"[genai-cli] {submodel['name']}: applying {mode} weight compression", file=sys.stderr)
        model = core.read_model(xml)
        model = WeightCompressionConfig(**submodel["compression"]).compress(model)
        # Not over the IR itself: its constants may still be memory mapped from the .bin.
        ov.save_model(model, compressed, compress_to_fp16=True)
        del model
        gc.collect()
        os.replace(compressed, xml)
        os.replace(compressed.with_suffix(".bin"), xml.with_suffix(".bin"))


def export_with_extensions(parser: ArgumentParser, args: Namespace, config: dict | None) -> int | None:
    """Exports the model with a GenAI extension given with ``--extension``. Returns the exit code, or None when no
    loaded extension converts the model (the caller converts it). Exits with a usage error (code 2) for options and
    checkpoints the extension rejects."""
    host = _host()
    for library in args.extension:
        try:
            host.add_extension(library)
        except Exception as error:
            parser.error(f"cannot load the extension {library}: {_message(error)}")

    model_type = config.get("model_type") if config else None
    if not model_type:
        return None
    model = Path(args.model)
    output = Path(args.output)
    staging = output.with_name(output.name + ".tmp")
    options = _user_options(parser, args)
    # Claim check and validation of the options: nothing is read or written.
    try:
        plan = host.export_model_with_extensions(model_type, model, staging, options, True)
    except Exception as error:
        parser.error(f"`{model_type}` models are converted by an extension, which rejects this export: {_message(error)}")
    if plan is None:
        return None

    if not model.is_dir():
        parser.error(f"`{model_type}` models are converted from a local checkpoint directory, got `{args.model}`.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"the output directory `{output}` exists and is not empty.")

    shutil.rmtree(staging, ignore_errors=True)
    print(f"[genai-cli] Exporting `{model_type}` with the extension", file=sys.stderr)
    # The conversion blocks in C++ for minutes: let Ctrl-C end the process instead of waiting for Python to see it.
    try:
        previous_handler = signal.signal(signal.SIGINT, signal.SIG_DFL)
    except ValueError:  # not the main thread
        previous_handler = None
    try:
        report = host.export_model_with_extensions(model_type, model, staging, options)
        _compress_submodels(report, staging)
        # Converted next to the output and moved at the end, so that a failed export leaves no partial model.
        os.replace(staging, output)
    except Exception as error:
        print(f"[genai-cli] The export of `{model_type}` failed: {_message(error)}", file=sys.stderr)
        shutil.rmtree(staging, ignore_errors=True)
        return 1
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    print(f"[genai-cli] Exported `{model_type}` to {output}", file=sys.stderr)
    return 0

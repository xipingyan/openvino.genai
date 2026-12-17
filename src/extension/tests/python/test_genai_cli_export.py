# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`genai-cli export --extension` (CPU only, no model data, no torch, no OpenVINO Python package).

The genai-cli sources are imported from the source tree and call the real host through py_openvino_genai. Two kinds of
extensions are used: the mock exporter (writes two fake IRs; tests the genai-cli side) and the real
libopenvino_genai_extension.so (tests the FlashVSR policy of the options with dry runs).

Environment:
  GENAI_EXT_LIBRARY     path to libopenvino_genai_extension.so
  MOCK_EXPORTER         path to the mock_exporter library (tests/fixtures/mock_extension, model type `mock_model`)
  OV_RUNTIME_EXTENSION  path to libopenvino_runtime_extension.so
  OV_GENAI_PY_DIR       directory containing py_openvino_genai
  GENAI_PY_SRC          src/python of the genai source tree (the openvino_genai/_cli sources)
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.environ["OV_GENAI_PY_DIR"])
import py_openvino_genai as host  # noqa: E402

# The CLI sources without the compiled openvino_genai package: only the _cli subpackage is used.
_package = types.ModuleType("openvino_genai")
_package.__path__ = [os.path.join(os.environ["GENAI_PY_SRC"], "openvino_genai")]
sys.modules["openvino_genai"] = _package

from openvino_genai._cli import extension_export, main as cli_main  # noqa: E402

GENAI_EXT_LIBRARY = os.environ["GENAI_EXT_LIBRARY"]
MOCK_EXPORTER = os.environ["MOCK_EXPORTER"]
OV_RUNTIME_EXTENSION = os.environ["OV_RUNTIME_EXTENSION"]


class ExportTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host.add_extension(OV_RUNTIME_EXTENSION)
        host.add_extension(GENAI_EXT_LIBRARY)
        host.add_extension(MOCK_EXPORTER)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        # genai-cli calls the host through openvino_genai: here the module of the build tree.
        patcher = mock.patch.object(extension_export, "_host", return_value=host)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.checkpoint = self.root / "ckpt"
        self.checkpoint.mkdir()
        self.output = self.root / "out"

    def checkpoint_with(self, model_type):
        (self.checkpoint / "config.json").write_text(json.dumps({"model_type": model_type}))

    def args(self, *argv):
        parser = cli_main._build_parser()
        args = parser.parse_args(
            ["export", "-m", str(self.checkpoint), "--extension", OV_RUNTIME_EXTENSION, "--extension",
             GENAI_EXT_LIBRARY, "--extension", MOCK_EXPORTER, *argv, str(self.output)]
        )
        return parser, args

    def export(self, *argv, config=None):
        parser, args = self.args(*argv)
        if config is None:
            config = json.loads((self.checkpoint / "config.json").read_text())
        return extension_export.export_with_extensions(parser, args, config)

    def rejected(self, *argv):
        """The usage error message of an export the extension rejects."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            self.export(*argv)
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "out.tmp").exists())
        return stderr.getvalue()


class MockExtensionExportTest(ExportTestBase):
    def test_declared_model_type_is_converted_in_process(self):
        self.checkpoint_with("mock_model")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.export(), 0)
        self.assertTrue((self.output / "dit.xml").read_text().startswith("ir from"))
        self.assertTrue((self.output / "small.xml").is_file())
        self.assertFalse((self.root / "out.tmp").exists())

    def test_other_model_types_are_left_to_genai_cli(self):
        self.checkpoint_with("llama")
        self.assertIsNone(self.export())
        self.assertFalse(self.output.exists())

    def test_failed_conversion_returns_1_and_leaves_nothing(self):
        self.checkpoint_with("mock_model")
        options = {"fail_after_write": True}
        stderr = io.StringIO()
        with mock.patch.object(extension_export, "_user_options", return_value=options), \
                contextlib.redirect_stderr(stderr):
            self.assertEqual(self.export(), 1)
        self.assertIn("conversion failed", stderr.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "out.tmp").exists())

    def test_extension_rejecting_an_option_is_a_usage_error_before_anything_is_written(self):
        self.checkpoint_with("mock_model")
        with mock.patch.object(extension_export, "_user_options", return_value={"unsupported": True}):
            message = self.rejected()
        self.assertIn("--unsupported is not supported", message)

    def test_model_must_be_a_local_directory_and_output_empty(self):
        self.checkpoint_with("mock_model")
        parser, args = self.args()
        args.model = str(self.root / "hub-id")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            extension_export.export_with_extensions(parser, args, {"model_type": "mock_model"})
        self.assertIn("local checkpoint directory", stderr.getvalue())
        self.output.mkdir()
        (self.output / "old").write_text("")
        self.assertIn("not empty", self.rejected_after_checks())

    def rejected_after_checks(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.export()
        return stderr.getvalue()

    def test_compression_of_the_report_is_executed_per_ir(self):
        """--weight-format int8: the extension asks for the compression of `dit` only; genai-cli runs it for that IR."""
        self.checkpoint_with("mock_model")
        calls = []

        def fake_compress(report, bundle):
            calls.append(([s["name"] for s in report["submodels"] if "compression" in s], Path(bundle)))

        with mock.patch.object(extension_export, "_compress_submodels", side_effect=fake_compress), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.export("--weight-format", "int8"), 0)
        self.assertEqual([names for names, _ in calls], [["dit"]])
        self.assertEqual(calls[0][1], self.root / "out.tmp")  # compressed in the staging directory, before the move

    def test_main_converts_before_the_export_requirements_are_checked(self):
        self.checkpoint_with("mock_model")
        argv = ["export", "-m", str(self.checkpoint), "--extension", OV_RUNTIME_EXTENSION, "--extension",
                GENAI_EXT_LIBRARY, "--extension", MOCK_EXPORTER, str(self.output)]
        # torch / transformers / nncf are not installed here: reaching the requirements check would exit with code 2.
        with mock.patch.object(cli_main, "_missing_export_requirements", side_effect=AssertionError("checked")):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli_main.main(argv), 0)
        self.assertTrue((self.output / "dit.xml").is_file())

    def test_openvino_exception_prefixes_are_removed(self):
        error = RuntimeError("GenAI extension '/x.so': Exception from /src/a.cpp:16:\nCheck 'a == b' failed at /src/b.cpp:62: "
                             "FlashVSR models do not support it")
        self.assertEqual(extension_export._message(error), "GenAI extension '/x.so': FlashVSR models do not support it")

    def test_strip_extension_args(self):
        self.assertEqual(
            extension_export.strip_extension_args(
                ["-m", "x", "--extension", "a.so", "--weight-format", "fp16", "--extension=b.so", "out"]
            ),
            ["-m", "x", "--weight-format", "fp16", "out"],
        )


class CompressSubmodelsTest(unittest.TestCase):
    """The NNCF step with fake openvino / WeightCompressionConfig modules: the IR is replaced after the save."""

    def test_ir_is_replaced_by_the_compressed_one_and_the_extensions_are_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / "dit.xml").write_text("original xml")
            (bundle / "dit.bin").write_text("original bin")
            (bundle / "small.xml").write_text("small xml")
            events = []

            class FakeCore:
                def add_extension(self, library):
                    events.append(("add_extension", library))

                def read_model(self, path):
                    events.append(("read_model", Path(path).name))
                    return "model"

            def save_model(model, path, compress_to_fp16):
                events.append(("save_model", model, Path(path).name, compress_to_fp16))
                Path(path).write_text("compressed xml")
                Path(path).with_suffix(".bin").write_text("compressed bin")

            class FakeConfig:
                def __init__(self, **kwargs):
                    events.append(("config", kwargs))

                def compress(self, model):
                    return "compressed " + model

            fake_ov = types.ModuleType("openvino")
            fake_ov.Core = FakeCore
            fake_ov.save_model = save_model
            fake_common = types.ModuleType("openvino_genai._cli.exporters.common")
            fake_common.WeightCompressionConfig = FakeConfig
            report = {
                "ov_extensions": ["/x/libopenvino_runtime_extension.so"],
                "submodels": [
                    {"name": "dit", "file": "dit.xml", "compression": {"mode": "int8_asym", "ratio": 1.0, "group_size": -1}},
                    {"name": "small", "file": "small.xml"},
                ],
            }
            with mock.patch.dict(sys.modules, {"openvino": fake_ov, "openvino_genai._cli.exporters.common": fake_common}), \
                    contextlib.redirect_stderr(io.StringIO()):
                extension_export._compress_submodels(report, bundle)

            self.assertEqual(events[0], ("add_extension", "/x/libopenvino_runtime_extension.so"))
            self.assertIn(("config", {"mode": "int8_asym", "ratio": 1.0, "group_size": -1}), events)
            self.assertIn(("save_model", "compressed model", "dit.nncf.xml", True), events)
            self.assertEqual((bundle / "dit.xml").read_text(), "compressed xml")
            self.assertEqual((bundle / "dit.bin").read_text(), "compressed bin")
            self.assertEqual((bundle / "small.xml").read_text(), "small xml")  # no compression asked for
            self.assertFalse((bundle / "dit.nncf.xml").exists())

    def test_nothing_to_compress_does_not_import_openvino(self):
        with mock.patch.dict(sys.modules, {"openvino": None}):
            extension_export._compress_submodels({"submodels": [{"name": "dit", "file": "dit.xml"}]}, Path("/nowhere"))


WITH_CONVERTER = os.environ.get("GENAI_EXT_WITH_CONVERTER", "ON") == "ON"


@unittest.skipUnless(WITH_CONVERTER, "the extension is built without the model converter")
class FlashvsrOptionsTest(ExportTestBase):
    """The FlashVSR policy of the real extension (dry runs: nothing is read or written)."""

    def plan(self, *options):
        parser, args = self.args(*options)
        return host.export_model_with_extensions("flashvsr", self.checkpoint, self.root / "out.tmp",
                                                 extension_export._user_options(parser, args), True)

    def test_default_is_fp16_without_compression(self):
        plan = self.plan()
        self.assertEqual([s["name"] for s in plan["submodels"]], ["lq_proj_in", "dit", "tc_decoder"])
        self.assertTrue(all("compression" not in s for s in plan["submodels"]))
        self.assertIn("ov_extensions", plan)  # added by the host

    def test_fp16_and_fp32_are_not_compressed(self):
        for weight_format in ("fp16", "fp32"):
            with self.subTest(weight_format=weight_format):
                plan = self.plan("--weight-format", weight_format, "--task", "video-super-resolution")
                self.assertTrue(all("compression" not in s for s in plan["submodels"]))

    def test_int8_compresses_the_dit_only(self):
        compression = {s["name"]: s.get("compression") for s in self.plan("--weight-format", "int8")["submodels"]}
        self.assertEqual(compression["dit"], {"mode": "int8_asym", "ratio": 1.0, "group_size": -1})
        self.assertIsNone(compression["lq_proj_in"])
        self.assertIsNone(compression["tc_decoder"])
        sym = {s["name"]: s.get("compression") for s in self.plan("--weight-format", "int8", "--sym")["submodels"]}
        self.assertEqual(sym["dit"]["mode"], "int8_sym")

    def test_unsupported_options_are_usage_errors(self):
        self.checkpoint_with("flashvsr")
        for argv, message in (
            (("--weight-format", "int4"), "fp16"),
            (("--weight-format", "nf4"), "fp16"),
            (("--weight-format", "fp16", "--sym"), "--sym needs --weight-format int8"),
            (("--weight-format", "int8", "--ratio", "0.5"), "--ratio is not supported"),
            (("--weight-format", "int8", "--group-size", "64"), "--group-size is not supported"),
            (("--weight-format", "int8", "--awq"), "data aware"),
            (("--quant-mode", "int8"), "data aware"),
            (("--weight-format", "int8", "--dataset", "wikitext2"), "data aware"),
            (("--task", "text-generation"), "video-super-resolution"),
            (("--pad-token-id", "1"), "--pad-token-id is not supported"),
            (("--disable-stateful",), "--disable-stateful is not supported"),
        ):
            with self.subTest(argv=argv):
                self.assertIn(message, self.rejected(*argv))


@unittest.skipIf(WITH_CONVERTER, "the extension is built with the model converter")
class WithoutConverterTest(ExportTestBase):
    """Without GENAI_EXT_WITH_CONVERTER the extension declares no ModelExporter: it claims no model type (G16)."""

    def test_flashvsr_is_not_claimed(self):
        self.checkpoint_with("flashvsr")
        parser, args = self.args()
        self.assertIsNone(host.export_model_with_extensions("flashvsr", self.checkpoint, self.root / "out.tmp",
                                                            extension_export._user_options(parser, args), True))


if __name__ == "__main__":
    unittest.main()

# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GenericPipeline Python tests with the real libopenvino_genai_extension and the demo_scale_add family (CPU).

Environment:
  GENAI_EXT_LIBRARY  path to libopenvino_genai_extension.so
  DEMO_FIXTURE_DIR   directory with the demo_scale_add openvino_genai_pipeline*.json
  OV_GENAI_PY_DIR    directory containing py_openvino_genai (defaults to the openvino_genai package)
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

if os.environ.get("OV_GENAI_PY_DIR"):
    sys.path.insert(0, os.environ["OV_GENAI_PY_DIR"])
    import py_openvino_genai as ov_genai
else:
    import openvino_genai as ov_genai

GENAI_EXT_LIBRARY = os.environ["GENAI_EXT_LIBRARY"]
DEMO_FIXTURE_DIR = os.environ["DEMO_FIXTURE_DIR"]


class DemoScaleAddTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="genai_ext_demo_py_")
        shutil.copytree(DEMO_FIXTURE_DIR, os.path.join(cls.root, "model"))
        cls.model = os.path.join(cls.root, "model")
        ov_genai.dev.add_extension(GENAI_EXT_LIBRARY)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_task_is_probed_from_pipeline_json(self):
        self.assertEqual(ov_genai.dev.GenericPipeline(self.model, "CPU").task_type(), "demo_scale_add")

    def test_scale_add_numpy_in_out(self):
        pipe = ov_genai.dev.GenericPipeline(self.model, "CPU")
        out = pipe.generate({"x": np.array([0.0, 1.0, -2.0, 0.5], dtype=np.float32)})
        np.testing.assert_array_equal(out["y"], np.array([1.0, 3.0, -3.0, 2.0], dtype=np.float32))

    def test_pipeline_is_reusable(self):
        pipe = ov_genai.dev.GenericPipeline(self.model, "CPU")
        self.assertEqual(float(pipe.generate(x=np.array([1.0], dtype=np.float32))["y"][0]), 3.0)
        self.assertEqual(float(pipe.generate(x=np.array([10.0], dtype=np.float32))["y"][0]), 21.0)

    def test_module_param_override(self):
        pipe = ov_genai.dev.GenericPipeline(self.model, "CPU", **{"scale_add.scale": 3.0, "scale_add.bias": 0})
        self.assertEqual(float(pipe.generate(x=np.array([2.0], dtype=np.float32))["y"][0]), 6.0)

    def test_unknown_property_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "unknown property 'bogus'"):
            ov_genai.dev.GenericPipeline(self.model, "CPU", bogus=1)


if __name__ == "__main__":
    unittest.main()

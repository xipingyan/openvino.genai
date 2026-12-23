# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GenericPipeline / add_extension Python tests using the mock GenAI extension.

Environment:
  MOCK_EXT_DIR      directory with mock_*.so (genai_ext_fixtures)
  OV_GENAI_PY_DIR   directory containing py_openvino_genai (defaults to the openvino_genai package)
"""

import gc
import os
import sys
import tempfile
import threading
import unittest

import numpy as np

if os.environ.get("OV_GENAI_PY_DIR"):
    sys.path.insert(0, os.environ["OV_GENAI_PY_DIR"])
    import py_openvino_genai as ov_genai
else:
    import openvino_genai as ov_genai

MOCK_EXT_DIR = os.environ["MOCK_EXT_DIR"]


def mock_path(name):
    return os.path.join(MOCK_EXT_DIR, name + ".so")


def model_dir(name, task="ext_echo"):
    path = os.path.join(tempfile.gettempdir(), f"genai_ext_py_{os.getpid()}", name)
    os.makedirs(path, exist_ok=True)
    if task:
        with open(os.path.join(path, "openvino_genai_pipeline.json"), "w") as f:
            f.write('{"task": "%s"}' % task)
    return path


class GenericPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ov_genai.dev.add_extension(mock_path("mock_ok"))

    def test_add_extension_idempotent(self):
        ov_genai.dev.add_extension(mock_path("mock_ok"))
        ov_genai.dev.add_extension(mock_path("mock_ok"))

    def test_add_extension_rejects_bad_library(self):
        with self.assertRaisesRegex(RuntimeError, "not an OpenVINO / GenAI extension"):
            ov_genai.dev.add_extension(mock_path("mock_no_entry"))
        with self.assertRaisesRegex(RuntimeError, "SPI version mismatch"):
            ov_genai.dev.add_extension(mock_path("mock_bad_spi"))

    def test_task_and_properties(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("props"), "GPU", cache_dir="./c", depth=3)
        self.assertEqual(pipe.task_type(), "ext_echo")
        out = pipe.generate()
        self.assertEqual(out["device"], "GPU@props")
        self.assertEqual(out["prop_keys"], ["cache_dir", "depth"])
        pipe2 = ov_genai.dev.GenericPipeline("ext_echo", model_dir("props2"), "CPU")
        self.assertEqual(pipe2.task_type(), "ext_echo")

    def test_no_provider(self):
        with self.assertRaisesRegex(RuntimeError, "needs a task_type or .openvino_genai_pipeline.json."):
            ov_genai.dev.GenericPipeline(model_dir("none", task=None), "CPU")

    def test_scalar_and_container_conversion(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("conv"), "CPU")
        out = pipe.generate(
            {"i": 7, "f": 1.5, "b": True, "s": "txt", "np_i": np.int32(5), "vi": [1, 2], "vd": [1, 2.5],
             "vs": ["a"], "m": {"inner": 3}, "vm": [{"k": 1}]},
        )
        self.assertEqual(out["type_of_i"], "int64")
        self.assertEqual(out["type_of_f"], "double")
        self.assertEqual(out["type_of_b"], "bool")
        self.assertEqual(out["type_of_np_i"], "int64")
        self.assertEqual(out["type_of_vi"], "vec_int64")
        self.assertEqual(out["type_of_vd"], "vec_double")
        self.assertEqual(out["type_of_vs"], "vec_string")
        self.assertEqual(out["type_of_m"], "map")
        self.assertEqual(out["type_of_vm"], "vec_map")
        self.assertEqual(out["i"], 7)
        self.assertEqual(out["m"], {"inner": 3})
        self.assertEqual(out["vm"], [{"k": 1}])

    def test_numpy_input_is_a_tensor(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("np"), "CPU")
        arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
        out = pipe.generate(x=arr)
        self.assertEqual(out["type_of_x"], "tensor")
        # strided input is made contiguous and still converted
        out = pipe.generate(x=arr[:, ::2])
        self.assertEqual(out["type_of_x"], "tensor")

    def test_output_numpy_zero_copy_and_outlives_pipeline(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("out"), "CPU")
        out = pipe.generate(make_tensor=16)
        del pipe
        gc.collect()
        arr = out["tensor"]
        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_array_equal(arr, np.arange(16, dtype=np.float32))
        self.assertFalse(arr.flags.owndata)

    def test_empty_tensor_dropped(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("empty"), "CPU")
        self.assertNotIn("empty", pipe.generate(empty_tensor=True))

    def test_non_canonical_inputs_rejected(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("bad"), "CPU")
        with self.assertRaisesRegex(TypeError, "inputs.x: unsupported Python type 'object'"):
            pipe.generate(x=object())
        with self.assertRaisesRegex(TypeError, "inputs.m.deep"):
            pipe.generate(m={"deep": object()})
        with self.assertRaisesRegex(TypeError, "inputs must be a dict"):
            pipe.generate([1, 2])

    def test_extension_exception_translated(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("throw"), "CPU")
        with self.assertRaisesRegex(RuntimeError, "boom 42"):
            pipe.generate(throw="boom 42")
        pipe.generate(k=1)

    def test_streaming_callback(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("stream"), "CPU")
        chunks, ended = [], []

        def cb(chunk):
            if "video" in chunk:
                chunks.append(int(chunk["video"].flat[0]))
            if "end" in chunk:
                ended.append(chunk["end"])

        out = pipe.generate(stream=3, video_streamer=cb)
        self.assertEqual(chunks, [0, 1, 2])
        self.assertEqual(ended, [True])
        self.assertEqual(out["chunks_sent"], 3)

    def test_streaming_stop_and_cancel(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("stop"), "CPU")
        for status in (ov_genai.StreamingStatus.STOP, ov_genai.StreamingStatus.CANCEL, True):
            seen = []

            def cb(chunk, status=status):
                if "video" in chunk:
                    seen.append(1)
                    if len(seen) == 2:
                        return status
                return ov_genai.StreamingStatus.RUNNING

            out = pipe.generate(stream=10, video_streamer=cb)
            self.assertEqual(len(seen), 2)
            self.assertEqual(out["chunks_sent"], 2)

    def test_exception_in_callback_propagates(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("cbexc"), "CPU")

        def cb(chunk):
            raise ValueError("callback failed")

        with self.assertRaisesRegex(ValueError, "callback failed"):
            pipe.generate(stream=3, video_streamer=cb)
        pipe.generate(k=1)

    def test_generate_releases_gil(self):
        pipe = ov_genai.dev.GenericPipeline(model_dir("gil"), "CPU")
        results = []

        def worker():
            for _ in range(20):
                results.append(pipe.generate(make_tensor=8)["tensor"].sum())

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 80)
        self.assertTrue(all(r == 28 for r in results))


if __name__ == "__main__":
    unittest.main()

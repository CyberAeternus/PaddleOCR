import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from paddleocr_ir import runner
from paddleocr_ir.adapter import PageResult, build_ir
from paddleocr_ir.cli import _build_parser, main
from paddleocr_ir.runner import (
    ALLOWED_ENGINES,
    ALLOWED_VL_BACKENDS,
    normalize_device,
    validate_engine_args,
)
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_raw_page


def _fake_paddleocr():
    mod = types.ModuleType("paddleocr")
    mod.__version__ = "3.8.0"

    class FakePaddleOCRVL:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    mod.PaddleOCRVL = FakePaddleOCRVL
    return mod


def _fake_pipeline():
    class FakePipeline:
        _common_args = {"engine": "paddle", "device": "gpu:0"}
        _merged_paddlex_config = {
            "SubModules": {
                "LayoutDetection": {"model_name": "PP-DocLayoutV4", "model_dir": None},
                "VLRecognition": {
                    "model_name": "PaddleOCR-VL-1.8-0.9B",
                    "model_dir": None,
                    "genai_config": {"backend": "native"},
                },
            }
        }

    return FakePipeline()


class TestValidateEngineArgs(unittest.TestCase):
    def test_defaults(self):
        opts = validate_engine_args()
        self.assertEqual(opts["engine"], "paddle")
        self.assertEqual(opts["vl_backend"], "native")
        self.assertIsNone(opts["vl_server_url"])
        self.assertIsNone(opts["device"])

    def test_device_normalization(self):
        self.assertEqual(normalize_device("gpu"), "gpu:0")
        self.assertEqual(normalize_device(" GPU "), "gpu:0")
        self.assertEqual(normalize_device("gpu:0"), "gpu:0")
        self.assertEqual(normalize_device("GPU:1"), "gpu:1")
        self.assertEqual(normalize_device("cuda"), "gpu:0")
        self.assertEqual(normalize_device("cpu"), "cpu")
        self.assertEqual(normalize_device(" CPU "), "cpu")
        self.assertIsNone(normalize_device(None))
        self.assertIsNone(normalize_device(""))
        self.assertIsNone(normalize_device("   "))
        self.assertEqual(validate_engine_args(device="gpu")["device"], "gpu:0")
        self.assertEqual(validate_engine_args(device="gpu:0")["device"], "gpu:0")
        self.assertEqual(validate_engine_args(device="cpu")["device"], "cpu")

    def test_allowed_engines_match_paddleocr(self):
        self.assertEqual(
            set(ALLOWED_ENGINES),
            {"paddle", "paddle_static", "paddle_dynamic", "transformers", "onnxruntime"},
        )
        for eng in ALLOWED_ENGINES:
            self.assertEqual(validate_engine_args(engine=eng)["engine"], eng)

    def test_allowed_vl_backends(self):
        self.assertEqual(
            set(ALLOWED_VL_BACKENDS),
            {
                "native",
                "vllm-server",
                "sglang-server",
                "fastdeploy-server",
                "mlx-vlm-server",
                "llama-cpp-server",
            },
        )
        for vb in ALLOWED_VL_BACKENDS:
            url = None if vb == "native" else "http://127.0.0.1:8118/v1"
            opts = validate_engine_args(vl_backend=vb, vl_server_url=url)
            self.assertEqual(opts["vl_backend"], vb)

    def test_invalid_engine(self):
        for bad in ("vllm", "tensorrt", "PADDLE", "gpu"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as cm:
                    validate_engine_args(engine=bad)
                self.assertIn("invalid --engine", str(cm.exception))

    def test_invalid_vl_backend(self):
        with self.assertRaises(ValueError) as cm:
            validate_engine_args(vl_backend="bogus")
        self.assertIn("invalid --vl-backend", str(cm.exception))

    def test_non_native_requires_server_url(self):
        with self.assertRaises(ValueError) as cm:
            validate_engine_args(vl_backend="vllm-server")
        self.assertIn("--vl-server-url", str(cm.exception))
        with self.assertRaises(ValueError):
            validate_engine_args(vl_backend="vllm-server", vl_server_url="   ")
        opts = validate_engine_args(
            vl_backend="vllm-server", vl_server_url=" http://127.0.0.1:8118/v1 "
        )
        self.assertEqual(opts["vl_server_url"], "http://127.0.0.1:8118/v1")


class TestMakePipeline(unittest.TestCase):
    def test_native_paddle_default(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            pipe = runner._make_pipeline("v1.8", engine="paddle", device="gpu:0")
        self.assertEqual(
            pipe.kwargs, {"pipeline_version": "v1.8", "engine": "paddle", "device": "gpu:0"}
        )
        self.assertNotIn("vl_rec_backend", pipe.kwargs)

    def test_explicit_native_does_not_pass_vl_rec_backend(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            pipe = runner._make_pipeline("v1.8", engine="paddle", vl_backend="native")
        self.assertNotIn("vl_rec_backend", pipe.kwargs)

    def test_transformers_engine(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            pipe = runner._make_pipeline("v1.8", engine="transformers", device="cpu")
        self.assertEqual(pipe.kwargs["engine"], "transformers")
        self.assertEqual(pipe.kwargs["device"], "cpu")

    def test_non_native_vl_backend_kwargs(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            pipe = runner._make_pipeline(
                "v1.8",
                engine="paddle",
                device="gpu:0",
                vl_backend="vllm-server",
                vl_server_url="http://127.0.0.1:8118/v1",
                vl_api_model_name="PaddleOCR-VL-1.8-0.9B",
            )
        self.assertEqual(pipe.kwargs["vl_rec_backend"], "vllm-server")
        self.assertEqual(pipe.kwargs["vl_rec_server_url"], "http://127.0.0.1:8118/v1")
        self.assertEqual(pipe.kwargs["vl_rec_api_model_name"], "PaddleOCR-VL-1.8-0.9B")

    def test_non_native_without_api_model_name(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            pipe = runner._make_pipeline(
                "v1.8",
                vl_backend="sglang-server",
                vl_server_url="http://127.0.0.1:8118/v1",
            )
        self.assertNotIn("vl_rec_api_model_name", pipe.kwargs)
        self.assertEqual(pipe.kwargs["vl_rec_backend"], "sglang-server")

    def test_chart_seal_deform_passthrough(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            pipe = runner._make_pipeline(
                "v1.8", chart=True, seal=True, deform=True, engine="paddle"
            )
        self.assertTrue(pipe.kwargs["use_chart_recognition"])
        self.assertTrue(pipe.kwargs["use_seal_recognition"])
        self.assertTrue(pipe.kwargs["use_layout_deform"])


class TestBackendInfo(unittest.TestCase):
    def test_backend_block_fields(self):
        fake = _fake_paddleocr()
        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            info = runner._backend_info(
                _fake_pipeline(),
                "v1.8",
                engine="paddle",
                device="gpu:0",
                vl_backend="native",
            )
        self.assertEqual(info["id"], "paddleocr_vl")
        self.assertEqual(info["profile"], "v1.8")
        self.assertEqual(info["engine"], "paddle")
        self.assertEqual(info["device"], "gpu:0")
        self.assertEqual(info["vl_backend"], "native")
        self.assertEqual(info["version"], "paddleocr 3.8.0")
        self.assertEqual(info["models"]["layout_detection"], "PP-DocLayoutV4")
        self.assertEqual(info["models"]["vl_recognition"], "PaddleOCR-VL-1.8-0.9B")

    def test_backend_device_normalized_and_vl_backend_from_arg(self):
        fake = _fake_paddleocr()

        class P:
            _common_args = {"engine": "paddle", "device": "gpu"}
            _merged_paddlex_config = {
                "SubModules": {"VLRecognition": {"genai_config": {"backend": "native"}}}
            }

        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            info = runner._backend_info(
                P(), "v1.8", engine="paddle", device="gpu", vl_backend="vllm-server"
            )
        self.assertEqual(info["device"], "gpu:0")
        self.assertEqual(info["vl_backend"], "vllm-server")

    def test_backend_engine_transformers(self):
        fake = _fake_paddleocr()

        class P:
            _common_args = {"engine": "transformers", "device": "cpu"}
            _merged_paddlex_config = {"SubModules": {}}

        with mock.patch.dict(sys.modules, {"paddleocr": fake}):
            info = runner._backend_info(
                P(), "v1.8", engine="transformers", device="cpu", vl_backend="native"
            )
        self.assertEqual(info["engine"], "transformers")
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["vl_backend"], "native")


class TestBackendSchema(unittest.TestCase):
    def _ir(self):
        return build_ir(
            [PageResult(index=0, raw=make_raw_page([make_block("text", [0, 0, 50, 20], "x", block_order=0)]), width=100, height=100)],
            source_file="x.pdf",
            sha256="a" * 64,
        )

    def test_backend_device_and_vl_backend_accepted(self):
        ir = self._ir()
        ir["backend"].update({"engine": "paddle", "device": "gpu:0", "vl_backend": "native"})
        ir["backend"]["engine"] = "paddle"
        self.assertEqual(validate_ir(ir), [])

    def test_backend_device_null_accepted(self):
        ir = self._ir()
        ir["backend"].update({"device": None, "vl_backend": None})
        self.assertEqual(validate_ir(ir), [])

    def test_backend_device_bad_type_rejected(self):
        ir = self._ir()
        ir["backend"]["device"] = 123
        self.assertTrue(any("backend.device" in e for e in validate_ir(ir)))
        ir = self._ir()
        ir["backend"]["vl_backend"] = ""
        self.assertTrue(any("backend.vl_backend" in e for e in validate_ir(ir)))


class TestNoCellsNoPolygonsCombined(unittest.TestCase):
    def test_combined_flags_capabilities_and_fallback(self):
        parsing = [
            make_block("table", [20, 20, 80, 80], "<table><tr><td>vl</td></tr></table>", block_order=0),
        ]
        raw = make_raw_page(
            parsing,
            [],
            page_index=0,
        )
        # add a block_quad so --no-polygons has something to suppress
        raw["res"]["parsing_res_list"][0]["block_quad"] = [[20, 20], [80, 20], [80, 80], [20, 80]]
        page = PageResult(index=0, raw=raw, width=100, height=100)
        rec = {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0],
            "error": None,
            "table_res": {
                "cell_box_list": [[20, 20, 50, 50], [50, 20, 80, 50]],
                "pred_html": "<table><tr><td>a</td><td>b</td></tr></table>",
                "table_ocr_pred": {"rec_boxes": [[22, 22, 45, 40], [52, 22, 75, 40]], "rec_texts": ["a", "b"]},
            },
        }
        ir = build_ir(
            [page],
            source_file="x.pdf",
            sha256="c" * 64,
            table_records={"p0-t0": rec},
            cells=False,
            polygons=False,
        )
        self.assertEqual(validate_ir(ir), [])
        caps = ir["capabilities"]
        self.assertFalse(caps["cell_bbox"])
        self.assertFalse(caps["polygon"])
        self.assertEqual(ir["table_cells"], [])
        t = ir["tables"][0]
        self.assertEqual(t["html"], t["html_vl18"])  # falls back to 1.8 HTML
        self.assertIsNone(t["cells_source"])
        self.assertEqual((t["n_row"], t["n_col"]), (1, 1))
        self.assertTrue(all(b["polygon"] is None for b in ir["blocks"]))

    def test_cells_enabled_polygons_disabled(self):
        parsing = [make_block("text", [10, 10, 40, 30], "hi", block_order=0)]
        raw = make_raw_page(parsing, [])
        raw["res"]["parsing_res_list"][0]["block_quad"] = [[10, 10], [40, 10], [40, 30], [10, 30]]
        page = PageResult(index=0, raw=raw, width=100, height=100)
        ir = build_ir([page], source_file="x.pdf", sha256="d" * 64, polygons=False)
        self.assertEqual(validate_ir(ir), [])
        self.assertTrue(ir["capabilities"]["cell_bbox"])
        self.assertFalse(ir["capabilities"]["polygon"])
        self.assertIsNone(ir["blocks"][0]["polygon"])


class TestCliEngineAndCombos(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _png(self, td):
        from PIL import Image

        p = Path(td) / "in.png"
        Image.new("RGB", (64, 64), (255, 255, 255)).save(p, format="PNG")
        return p

    def test_parser_accepts_workbench_flag_combinations(self):
        parser = _build_parser()
        combos = [
            ["--input", "a.pdf", "--output-dir", "out", "--no-cells", "--no-polygons", "--device", "cpu"],
            ["--input", "a.pdf", "--output-dir", "out", "--no-cells", "--no-polygons", "--device", "gpu"],
            ["--input", "a.pdf", "--output-dir", "out", "--device", "gpu:0"],
            ["--input", "a.pdf", "--output-dir", "out", "--engine", "paddle", "--vl-backend", "native"],
            ["--input", "a.pdf", "--output-dir", "out", "--engine", "transformers", "--device", "cpu"],
            [
                "--input", "a.pdf", "--output-dir", "out",
                "--engine", "paddle", "--vl-backend", "vllm-server", "--vl-server-url", "http://127.0.0.1:8118/v1",
                "--vl-api-model-name", "PaddleOCR-VL-1.8-0.9B",
            ],
            ["--probe", "a.pdf", "--orientation", "off", "--no-cells", "--no-polygons", "--device", "cpu"],
        ]
        for argv in combos:
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertIsNotNone(args)

    def test_cli_passes_flags_to_run_pipeline(self):
        captured = {}

        def fake_run_pipeline(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            captured["input"] = str(input_path)
            captured["output_dir"] = str(output_dir)
            return {
                "schema_version": "ocr-ir/1",
                "pages": [{"index": 0}],
                "blocks": [],
                "tables": [],
                "table_cells": [],
            }

        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            with mock.patch("paddleocr_ir.runner.run_pipeline", fake_run_pipeline):
                rc, out, err = self._run(
                    [
                        "--input", str(p), "--output-dir", str(Path(td) / "out"),
                        "--no-cells", "--no-polygons", "--device", "gpu",
                        "--engine", "paddle", "--vl-backend", "native",
                    ]
                )
        self.assertEqual(rc, 0, err)
        self.assertFalse(captured["cells"])
        self.assertFalse(captured["polygons"])
        self.assertEqual(captured["device"], "gpu")
        self.assertEqual(captured["engine"], "paddle")
        self.assertEqual(captured["vl_backend"], "native")
        self.assertIsNone(captured["vl_server_url"])

    def test_cli_non_native_flags_passed(self):
        captured = {}

        def fake_run_pipeline(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            return {"pages": [{"index": 0}], "blocks": [], "tables": [], "table_cells": []}

        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            with mock.patch("paddleocr_ir.runner.run_pipeline", fake_run_pipeline):
                rc, out, err = self._run(
                    [
                        "--input", str(p), "--output-dir", str(Path(td) / "out"),
                        "--device", "gpu:0",
                        "--engine", "paddle",
                        "--vl-backend", "vllm-server",
                        "--vl-server-url", "http://127.0.0.1:8118/v1",
                        "--vl-api-model-name", "PaddleOCR-VL-1.8-0.9B",
                    ]
                )
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured["device"], "gpu:0")
        self.assertEqual(captured["vl_backend"], "vllm-server")
        self.assertEqual(captured["vl_server_url"], "http://127.0.0.1:8118/v1")
        self.assertEqual(captured["vl_api_model_name"], "PaddleOCR-VL-1.8-0.9B")

    def test_cli_invalid_engine_exits_1_without_loading_paddle(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            rc, out, err = self._run(
                ["--input", str(p), "--output-dir", str(Path(td) / "out"), "--engine", "bogus"]
            )
        self.assertEqual(rc, 1)
        self.assertIn("invalid --engine", err)
        self.assertNotIn("paddleocr", sys.modules)

    def test_cli_invalid_vl_backend_exits_1(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            rc, out, err = self._run(
                ["--input", str(p), "--output-dir", str(Path(td) / "out"), "--vl-backend", "bogus"]
            )
        self.assertEqual(rc, 1)
        self.assertIn("invalid --vl-backend", err)

    def test_cli_non_native_without_url_exits_1(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            rc, out, err = self._run(
                ["--input", str(p), "--output-dir", str(Path(td) / "out"), "--vl-backend", "vllm-server"]
            )
        self.assertEqual(rc, 1)
        self.assertIn("--vl-server-url", err)

    def test_cli_missing_output_dir_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            try:
                rc, out, err = self._run(["--input", str(p)])
            except SystemExit as exc:
                rc = exc.code
        self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

"""PaddleOCR-VL -> ocr-ir/1 adapter package.

Pure-python (no PaddleOCR import required) IR construction lives in
:mod:`paddleocr_ir.adapter`; the PaddleOCR-VL runtime driver lives in
:mod:`paddleocr_ir.runner` (imports ``paddleocr`` lazily).
"""

__all__ = ["__version__"]

__version__ = "0.1.0"

"""Allow ``python -m paddleocr_ir``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Top-level launcher for HTR-XDNA Server."""
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from openai_server import main  # noqa: E402

if __name__ == "__main__":
    main()

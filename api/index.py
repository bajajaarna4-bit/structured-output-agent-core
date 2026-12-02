"""Vercel Serverless Function entrypoint for the Structured Output Agent FastAPI app."""

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from structured_agent.api import app  # noqa: E402, F401

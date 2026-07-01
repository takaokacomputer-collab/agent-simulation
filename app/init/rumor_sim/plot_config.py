"""Matplotlib runtime configuration."""

from __future__ import annotations

import os
from pathlib import Path


def configure_matplotlib_cache() -> None:
    cache_dir = Path.cwd() / ".cache" / "matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("MPLBACKEND", "Agg")

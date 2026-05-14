"""Shared repository paths for the public GridGuard release."""

from __future__ import annotations

import os
from pathlib import Path


def _find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "benchmarks" / "ieee123" / "task_set").exists():
            return candidate
    return start.parent


PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT
PROJECT_ROOT = _find_project_root(PACKAGE_ROOT)
BENCHMARKS_DIR = Path(os.getenv("GRIDGUARD_BENCHMARKS_DIR", PROJECT_ROOT / "benchmarks"))
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_IEEE123_TASK_SET_DIR = BENCHMARKS_DIR / "ieee123" / "task_set"
HF_CACHE_DIR = Path(
    os.getenv("GRIDGUARD_HF_CACHE")
    or os.getenv("HUGGINGFACE_HUB_CACHE")
    or os.getenv("HF_HUB_CACHE")
    or (Path.home() / ".cache" / "huggingface" / "hub")
)


def default_output_path(filename: str) -> Path:
    """Return a path under ``outputs/`` without creating the file."""
    return DEFAULT_OUTPUTS_DIR / filename

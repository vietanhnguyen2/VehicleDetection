"""Build the standalone Kaggle FCOS notebook (kept for existing commands and tests).

Usage:
    uv run python scripts/build_fcos_kaggle_notebook.py

Equivalent to `scripts/build_kaggle_notebook.py --model fcos`.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_kaggle_notebook import (  # noqa: E402
    NOTEBOOK_SPECS,
    build_default_settings,
)
from scripts.build_kaggle_notebook import build_notebook as _build_notebook  # noqa: E402
from scripts.build_kaggle_notebook import main as _main  # noqa: E402

SPEC = NOTEBOOK_SPECS["fcos"]
CONFIG_ASSETS = SPEC.config_assets
SETTINGS = build_default_settings(SPEC)


def build_notebook(project_root, output_path=None) -> dict:
    """Build the FCOS notebook dict and optionally write it to disk."""
    return _build_notebook(project_root, output_path, model="fcos")


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:], default_model="fcos"))

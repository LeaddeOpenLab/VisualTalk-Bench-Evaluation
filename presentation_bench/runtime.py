"""User-owned runtime paths, independent of the source checkout/install directory."""

import os
from pathlib import Path
import sys


PACKAGE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("VISUALBENCH_WORKSPACE", Path.cwd())).expanduser().resolve()
MODELS = Path(os.environ.get("VISUALBENCH_MODELS", WORKSPACE / "models")).expanduser().resolve()
CACHE = Path(os.environ.get("VISUALBENCH_CACHE", WORKSPACE / ".cache" / "visualbench")).expanduser().resolve()
RESULTS = WORKSPACE / "results"
POSE_PYTHON = Path(os.environ.get("VISUALBENCH_POSE_PYTHON", sys.executable)).expanduser().absolute()

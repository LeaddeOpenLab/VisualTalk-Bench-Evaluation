"""User-owned runtime paths, independent of the source checkout/install directory."""

import os
from pathlib import Path
import sys


PACKAGE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("VISUALBENCH_WORKSPACE", Path.cwd())).expanduser().resolve()
MODELS = Path(os.environ.get("VISUALBENCH_MODELS", WORKSPACE / "models")).expanduser().resolve()
CACHE = Path(os.environ.get("VISUALBENCH_CACHE", WORKSPACE / ".cache" / "visualbench")).expanduser().resolve()
RESULTS = WORKSPACE / "results"
MOUTH_PYTHON = Path(os.environ.get("VISUALBENCH_MOUTH_PYTHON", sys.executable)).expanduser().absolute()
METRICS_PYTHON = Path(os.environ.get("VISUALBENCH_METRICS_PYTHON", sys.executable)).expanduser().absolute()
SYNCNET = Path(os.environ.get("VISUALBENCH_SYNCNET", WORKSPACE / "third_party" / "syncnet")).expanduser().resolve()

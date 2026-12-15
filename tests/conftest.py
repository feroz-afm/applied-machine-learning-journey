"""Load example scripts by path (folders start with numbers, so normal imports fail)."""
import importlib.util
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")  # no window: plots are drawn off-screen in tests and CI
ROOT = Path(__file__).resolve().parents[1]


def _load(relative_path):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def load():
    return _load

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.model_service import ModelService  # noqa: E402


@pytest.fixture()
def service(tmp_path):
    s = ModelService(tmp_path / "data", tmp_path / "models")
    s.generate_data(1500)
    return s

"""Configuration: all paths are resolved relative to the project root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DEFAULT_ROWS = int(os.getenv("DEFAULT_ROWS", "20000"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

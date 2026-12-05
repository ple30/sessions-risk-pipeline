"""All settings in one place. Every value can be overridden with an environment variable.

Relative paths are resolved against the repository root, never the current directory,
so the project runs the same from any working directory and on any machine.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(env_name: str, default: str) -> Path:
    p = Path(os.environ.get(env_name, default))
    return p if p.is_absolute() else ROOT / p


TRAIN_PATH = _path("SESSIONRISK_TRAIN_PATH", "data/sessions_train.csv")
STREAM_PATH = _path("SESSIONRISK_STREAM_PATH", "data/stream_sessions.csv")
MODEL_PATH = _path("SESSIONRISK_MODEL_PATH", "models/model.joblib")
META_PATH = _path("SESSIONRISK_META_PATH", "models/model_meta.json")
OUTPUT_DIR = _path("SESSIONRISK_OUTPUT_DIR", "output")

# Pause between replayed records, to imitate arrival over time. 0 = as fast as possible.
REPLAY_DELAY_MS = float(os.environ.get("SESSIONRISK_REPLAY_DELAY_MS", "0"))
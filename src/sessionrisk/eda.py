"""EXPORATORY DATA ANALYSIS (EDA). Inspect the training data."

Usage (from the repo root):
    PYTHONPATH=src .venv/bin/python -m sessionrisk.eda
"""
import json
from pathlib import Path

import pandas as pd

from sessionrisk.config import TRAIN_PATH


def get_sensor_names(path: Path = TRAIN_PATH) -> list[str]:
    """Sorted unique sensor names found in sensor_payload of the training data.
    Unparseable or non-dict payloads are skipped."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=["sensor_payload"])
    names: set[str] = set()
    for raw in df["sensor_payload"]:
        try:
            payload = json.loads(raw)
        except ValueError:
            continue
        if isinstance(payload, dict):
            names.update(payload.keys())
    return sorted(names)


CATEGORICAL_COLUMNS = ["connection_type", "os_family", "app_build_channel"]


def get_categorical_values(path: Path = TRAIN_PATH) -> dict[str, list[str]]:
    """Sorted unique values for each categorical column in the training data."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=CATEGORICAL_COLUMNS)
    return {col: sorted(df[col].str.strip().str.lower().unique().tolist()) for col in CATEGORICAL_COLUMNS}


if __name__ == "__main__":
    print(get_sensor_names())
    print(get_categorical_values())

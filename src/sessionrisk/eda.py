"""Exploratory data analysis: derive vocabularies from the training data.

Usage (from the repo root):
    PYTHONPATH=src python -m sessionrisk.eda
"""
import json
from pathlib import Path

import pandas as pd

from sessionrisk.config import TRAIN_PATH


def training_sensors(path: Path = TRAIN_PATH) -> list[str]:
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


if __name__ == "__main__":
    print(training_sensors())

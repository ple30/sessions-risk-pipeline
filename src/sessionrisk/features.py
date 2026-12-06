"""FEATURE ENGINEERING: raw features -> model features.

The same feature engineering functions are used for both training and the stream, so the two cannot 
drift apart.

Missing or invalid values become NaN in the model features. Report any data issues at the end.
"""
import json
import math
import re
from datetime import datetime, timezone

import pandas as pd

NAN = float("nan")

TIME_COLUMNS = ["utc_hour_of_day", "day_of_week"]

# derived from: PYTHONPATH=src .venv/bin/python -m sessionrisk.eda
SENSOR_NAMES = ["accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot"]
SENSOR_COLUMNS = (
    # Per-sensor mean, var, present dropped: univariate PR-AUC and LR coefficients showed
    # no additional signal beyond the aggregates below. To verify, uncomment and re-run
    # PYTHONPATH=src .venv/bin/python -m sessionrisk.feature_selection or make train.
    # [f"sensor_{s}_mean" for s in SENSOR_NAMES]
    # + [f"sensor_{s}_var" for s in SENSOR_NAMES]
    # + [f"sensor_{s}_present" for s in SENSOR_NAMES]
    # +
    ["n_sensors", "sensor_mean_avg", "sensor_var_avg"])

PERMISSION_COLUMNS = ["n_permissions"]

UA_PATTERN = re.compile(r"gcapp[^\d]*(\d+)\.(\d+)\.(\d+)", re.IGNORECASE)
UA_COLUMNS = ["app_major", "app_minor", "app_patch"]

# Numeric columns used as-is
NUMERIC_COLUMNS = [
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
#    "hour_of_day", "noise_a", "noise_b", "noise_c" 
#     dropped: same reason as the per-sensor features above. To verify, uncomment and re-run
]

# derived from: PYTHONPATH=src .venv/bin/python -m sessionrisk.eda. An unseen value -> all zeros + an issue.
CATEGORIES = {
    "connection_type": ["wifi", "cellular", "ethernet", "unknown"],
    "os_family": ["os_a", "os_b", "os_c"],
    "app_build_channel": ["stable", "beta", "internal"],
}

CATEGORY_COLUMNS = [f"{col}={val}" for col, vals in CATEGORIES.items() for val in vals]

FEATURE_COLUMNS = (
    TIME_COLUMNS + SENSOR_COLUMNS + PERMISSION_COLUMNS
    + UA_COLUMNS + NUMERIC_COLUMNS 
#    + CATEGORY_COLUMNS
    # dropped: same reason as the per-sensor features above. To verify, uncomment lines 57 and 190 and re-run
    # PYTHONPATH=src .venv/bin/python -m sessionrisk.feature_selection or make train.
)


def _time_features(value, issues: list) -> dict:
    """Extract UTC hour and weekday from event_ts. Missing or invalid values become NaN."""
    out = {"utc_hour_of_day": NAN, "day_of_week": NAN}
    s = "" if value is None else str(value).strip()
    if not s:
        issues.append("missing_event_ts")
        return out
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        issues.append("invalid_event_ts")
        return out
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    out["utc_hour_of_day"] = float(dt.hour)    # UTC, not the user's local time
    out["day_of_week"] = float(dt.weekday())   # 0 = Monday
    return out

def _sensor_features(value, issues: list) -> dict:
    """Parse sensor_payload JSON and extract features. Missing or invalid values become NaN."""
    out = {k: NAN for k in SENSOR_COLUMNS}
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):            # None, "", truncated JSON
        issues.append("bad_sensor_payload")
        return out
    if not isinstance(payload, dict):
        issues.append("bad_sensor_payload")
        return out

    # Payload parsed: initialise present flags (not present = 0.0, present = 1.0 later)
    for s in SENSOR_NAMES:
        out[f"sensor_{s}_present"] = 0.0

    out["n_sensors"] = float(len(payload))
    means: list[float] = []
    variances: list[float] = []

    for name, reading in payload.items():
        if not isinstance(reading, dict):
            continue
        if name in SENSOR_NAMES:
            out[f"sensor_{name}_present"] = 1.0

        m = reading.get("mean")
        if isinstance(m, (int, float)) and not isinstance(m, bool) and math.isfinite(float(m)):
            m = float(m)
            if name in SENSOR_NAMES:
                out[f"sensor_{name}_mean"] = m
            means.append(m)

        v = reading.get("var")
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            v = float(v)
            if name in SENSOR_NAMES:
                out[f"sensor_{name}_var"] = v
            variances.append(v)

    if means:
        out["sensor_mean_avg"] = sum(means) / len(means)
    if variances:
        out["sensor_var_avg"] = sum(variances) / len(variances)
    return out

def _permission_features(value) -> dict:
    """Count the number of granted permissions. Missing or empty -> 0."""
    s = "" if value is None else str(value)
    return {"n_permissions": float(len([p for p in s.split(";") if p.strip()]))}


def _ua_features(value, issues: list) -> dict:
    """Parse client_ua string and extract app_major, app_minor, app_patch. 
    Missing or invalid values become NaN."""
    out = {"app_major": NAN, "app_minor": NAN, "app_patch": NAN}
    s = "" if value is None else str(value).strip()
    m = UA_PATTERN.search(s)
    if m:
        out["app_major"], out["app_minor"], out["app_patch"] = (float(g) for g in m.groups())
        return out
    issues.append("unparsed_client_ua")
    return out


def _to_float(value, name: str, issues: list) -> float:
    """For numeric columns: Empty/absent -> NaN. Garbage -> NaN + issue."""
    if value is None:
        return NAN
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
    else:
        s = str(value).strip()
        if s == "":
            return NAN
        try:
            v = float(s)
        except ValueError:
            issues.append(f"bad_numeric:{name}")
            return NAN
    if not math.isfinite(v):
        if not math.isnan(v):
            issues.append(f"bad_numeric:{name}")
        return NAN
    return v

def _category_features(rec: dict, issues: list) -> dict:
    """One-hot encode categorical columns. Missing or unseen values become all zeros + an issue."""
    out = {}
    for col, vocab in CATEGORIES.items():
        raw = rec.get(col)
        val = "" if raw is None else str(raw).strip().lower()
        if val and val not in vocab:
            issues.append(f"unseen_category:{col}")
        for v in vocab:
            out[f"{col}={v}"] = float(val == v)
    return out


def featurize_row(rec: dict):
    """Convert a single row (dict of strings) -> (features dict with every FEATURE_COLUMNS key, issues list).
    Used by both training and the stream, one row at a time"""
    issues: list = []
    feats: dict = {c: _to_float(rec.get(c), c, issues) for c in NUMERIC_COLUMNS}
    feats.update(_time_features(rec.get("event_ts"), issues))
    feats.update(_permission_features(rec.get("granted_permissions")))
    feats.update(_ua_features(rec.get("client_ua"), issues))
    feats.update(_sensor_features(rec.get("sensor_payload"), issues))
#    feats.update(_category_features(rec, issues))
    return {c: feats[c] for c in FEATURE_COLUMNS}, issues


def featurize_frame(df: pd.DataFrame):
    """Batch version for training. Read the CSV with dtype=str, keep_default_na=False
    so rows look exactly like the strings the stream reader produces."""
    results = [featurize_row(r) for r in df.to_dict("records")]
    X = pd.DataFrame([f for f, _ in results], columns=FEATURE_COLUMNS, index=df.index)
    return X, [i for _, i in results]

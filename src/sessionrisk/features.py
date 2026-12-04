"""FEATURE ENGINEERING: raw session features -> model features.

The same feature engineering functions are used for both training and the stream, so the two cannot 
drift apart.

Missing or invalid values become NaN in the model features. Report data issues
"""
import json
import math
import re
from datetime import datetime, timezone

import pandas as pd

NAN = float("nan")

# Numeric columns used as-is. Deliberately left out:
#   noise_a/b/c   - look like pure noise (TODO(you): confirm with a noise-control check)
#   hour_of_day   - unrelated to event_ts in the training data, so not trusted as local time
NUMERIC_COLUMNS = [
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
]

# Fixed vocabularies (taken from the training data). An unseen value -> all zeros + an issue.
CATEGORIES = {
    "connection_type": ["wifi", "cellular", "ethernet", "unknown"],
    "os_family": ["os_a", "os_b", "os_c"],
    "app_build_channel": ["stable", "beta", "internal"],
}

TIME_COLUMNS = ["utc_hour_of_day", "day_of_week"]
PERMISSION_COLUMNS = ["n_permissions"]
UA_COLUMNS = ["app_major", "app_minor", "app_patch"]
SENSOR_COLUMNS = ["n_sensors", "sensor_var_mean"]
CATEGORY_COLUMNS = [f"{col}={val}" for col, vals in CATEGORIES.items() for val in vals]

FEATURE_COLUMNS = (
    NUMERIC_COLUMNS + TIME_COLUMNS + PERMISSION_COLUMNS
    + UA_COLUMNS + SENSOR_COLUMNS + CATEGORY_COLUMNS
)

# The client_ua string comes in three layouts; each carries the app version.
UA_PATTERNS = [
    re.compile(r"^gcapp-(\d+)\.(\d+)\.(\d+)-\w+ os_\w$", re.IGNORECASE),
    re.compile(r"^GCApp/(\d+)\.(\d+)\.(\d+) \(os_\w; build=\w+\)$", re.IGNORECASE),
    re.compile(r"^os_\w GCApp v(\d+)\.(\d+)\.(\d+) \[\w+\]$", re.IGNORECASE),
]


def _to_float(value, name: str, issues: list) -> float:
    """Empty/absent -> NaN silently (legitimately missing). Garbage -> NaN + issue."""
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
        issues.append("invalid_event_ts") # malformed iso8601 string"
        return out
    if dt.tzinfo is None:                      # assume UTC if no zone is given
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    out["utc_hour_of_day"] = float(dt.hour)    # UTC, not the user's local time
    out["day_of_week"] = float(dt.weekday())   # 0 = Monday
    return out

def _sensor_features(value, issues: list) -> dict:
    out = {k: NAN for k in SENSOR_COLUMNS}
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):            # None, "", truncated JSON, ...
        issues.append("bad_sensor_payload")
        return out
    if not isinstance(payload, dict):
        issues.append("bad_sensor_payload")
        return out
    variances = []
    for reading in payload.values():
        if isinstance(reading, dict):
            v = reading.get("var")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                variances.append(float(v))
    out["n_sensors"] = float(len(payload))
    if variances:
        out["sensor_var_mean"] = sum(variances) / len(variances)
    return out

def _permission_features(value) -> dict:
    s = "" if value is None else str(value)
    return {"n_permissions": float(len([p for p in s.split(";") if p.strip()]))}


def _ua_features(value, issues: list) -> dict:
    out = {"app_major": NAN, "app_minor": NAN, "app_patch": NAN}
    s = "" if value is None else str(value).strip()
    for pat in UA_PATTERNS:
        m = pat.match(s)
        if m:
            out["app_major"], out["app_minor"], out["app_patch"] = (float(g) for g in m.groups())
            return out
    issues.append("unparsed_client_ua")
    return out


def _category_features(rec: dict, issues: list) -> dict:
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
    """Raw record (dict of strings) -> (features dict with every FEATURE_COLUMNS key, issues list)."""
    issues: list = []
    feats: dict = {c: _to_float(rec.get(c), c, issues) for c in NUMERIC_COLUMNS}
    feats.update(_time_features(rec.get("event_ts"), issues))
    feats.update(_permission_features(rec.get("granted_permissions")))
    feats.update(_ua_features(rec.get("client_ua"), issues))
    feats.update(_sensor_features(rec.get("sensor_payload"), issues))
    feats.update(_category_features(rec, issues))
    return feats, issues


def featurize_frame(df: pd.DataFrame):
    """Batch version for training. Read the CSV with dtype=str, keep_default_na=False
    so rows look exactly like the strings the stream reader produces."""
    results = [featurize_row(r) for r in df.to_dict("records")]
    X = pd.DataFrame([f for f, _ in results], columns=FEATURE_COLUMNS, index=df.index)
    return X, [i for _, i in results]

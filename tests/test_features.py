import math

from sessionrisk.features import FEATURE_COLUMNS, featurize_frame, featurize_row

GOOD = {
    "session_id": "s_1",
    "account_id": "acct_1",
    "event_ts": "2026-10-26T20:27:09.288624Z",
    "sensor_payload": '{"gyro":{"mean":0.1,"var":0.5,"n":10},"mag":{"mean":0.2,"var":1.5,"n":12}}',
    "granted_permissions": "camera;sms;wifi.state",
    "client_ua": "GCApp/5.9.0 (os_a; build=stable)",
    "handshake_ms": "33.18", "retry_count": "0", "sensor_consistency": "0.84",
    "session_duration_s": "252.2", "scan_duration_ms": "1355", "visible_network_count": "5",
    "battery_level": "0.29", "storage_free_ratio": "0.37", "ram_used_ratio": "0.62",
    "process_count": "93", "step_ratio": "0.0001",
    "connection_type": "wifi", "os_family": "os_a", "app_build_channel": "stable",
}


def test_good_row_has_all_columns_and_no_issues():
    feats, issues = featurize_row(GOOD)
    assert issues == []
    assert set(feats) == set(FEATURE_COLUMNS)
    assert feats["utc_hour_of_day"] == 20 and feats["day_of_week"] == 0   # a Monday
    assert feats["n_permissions"] == 3
    assert (feats["app_major"], feats["app_minor"], feats["app_patch"]) == (5, 9, 0)
    assert feats["n_sensors"] == 2 and feats["sensor_var_avg"] == 1.0


def test_truncated_json_degrades_instead_of_raising():
    rec = dict(GOOD, sensor_payload='{"baro":{"mean":-1.05,"var":1.275,"n":28},"rot":{"mean":1.')
    feats, issues = featurize_row(rec)
    assert "bad_sensor_payload" in issues
    assert math.isnan(feats["n_sensors"])


def test_missing_timestamp():
    feats, issues = featurize_row(dict(GOOD, event_ts=""))
    assert "missing_event_ts" in issues and math.isnan(feats["utc_hour_of_day"])


def test_text_where_number_expected():
    feats, issues = featurize_row(dict(GOOD, handshake_ms="N/A", retry_count="-"))
    assert "bad_numeric:handshake_ms" in issues and "bad_numeric:retry_count" in issues
    assert math.isnan(feats["handshake_ms"])


def test_empty_numeric_is_missing_not_an_issue():
    feats, issues = featurize_row(dict(GOOD, battery_level=""))
    assert issues == [] and math.isnan(feats["battery_level"])


def test_all_three_ua_layouts_give_same_version():
    uas = ["gcapp-4.6.1-STABLE os_b", "GCApp/4.6.1 (os_b; build=stable)", "OS_B GCApp v4.6.1 [stable]"]
    for ua in uas:
        feats, issues = featurize_row(dict(GOOD, client_ua=ua))
        assert issues == []
        assert (feats["app_major"], feats["app_minor"], feats["app_patch"]) == (4, 6, 1)


def test_unknown_ua_is_flagged():
    feats, issues = featurize_row(dict(GOOD, client_ua="curl/8.0"))
    assert "unparsed_client_ua" in issues
    assert math.isnan(feats["app_major"])


def test_missing_fields_do_not_raise():
    feats, issues = featurize_row({})
    assert set(feats) == set(FEATURE_COLUMNS)


def test_batch_equals_per_row():
    import pandas as pd
    df = pd.DataFrame([GOOD, dict(GOOD, session_id="s_2", event_ts="")])
    X, issues = featurize_frame(df)
    one, _ = featurize_row(df.iloc[0].to_dict())
    assert X.iloc[0].to_dict() == one

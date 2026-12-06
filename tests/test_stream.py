import csv
import json

import numpy as np

from sessionrisk.stream import run_stream
from test_features import GOOD


class StubModel:
    """Stands in for the trained model so the test needs no training data."""

    def predict_proba(self, X):
        return np.tile([0.9, 0.1], (len(X), 1))


def write_stream(path, rows, raw_lines=()):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(GOOD))
        w.writeheader()
        for r in rows:
            w.writerow(r)
        for line in raw_lines:
            fh.write(line)


def test_bad_records_do_not_stop_the_stream(tmp_path):
    rows = [
        dict(GOOD, session_id="a"),
        dict(GOOD, session_id="b", event_ts=""),                    # missing timestamp
        dict(GOOD, session_id="c", sensor_payload='{"gyro":{"me'),  # truncated JSON
        dict(GOOD, session_id="d", handshake_ms="N/A"),             # text for number
        dict(GOOD, session_id=""),                                  # no session id -> rejected
        dict(GOOD, session_id="e"),                                 # a good record AFTER the bad ones
    ]
    stream = tmp_path / "stream.csv"
    write_stream(stream, rows, raw_lines=["x,y\n"])                 # short garbage line
    out = tmp_path / "out"

    stats = run_stream(stream, out, StubModel())

    assert stats["read"] == 7
    assert stats["ok"] == 2                 # a, e
    assert stats["degraded"] == 3           # b, c, d are scored but flagged
    assert stats["rejected"] == 2           # empty id + short garbage line

    scored = list(csv.DictReader(open(out / "scored_sessions.csv")))
    assert [r["session_id"] for r in scored][-1] == "e"             # stream kept going
    assert {r["session_id"]: r["status"] for r in scored}["b"] == "degraded"

    rejected = [json.loads(l) for l in open(out / "rejected.jsonl")]
    assert len(rejected) == 2 and all("reason" in r for r in rejected)

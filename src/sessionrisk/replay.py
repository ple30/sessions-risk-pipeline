"""Replay stream_sessions.csv through the HTTP scoring service.

Run:  make replay   (requires the service to be running: make serve)
  or: PYTHONPATH=src .venv/bin/python -m sessionrisk.replay

Override the service URL: SESSIONRISK_SERVICE_URL=http://host:port make replay
Current default service URL: http://localhost:8000
"""
import csv
import json
import os
import sys
import time

import requests

from sessionrisk import config
from sessionrisk.stream import iter_records

SERVICE_URL = os.environ.get("SESSIONRISK_SERVICE_URL", "http://localhost:8000")


def main() -> None:
    if not config.STREAM_PATH.exists():
        sys.exit(f"FATAL: stream file not found: {config.STREAM_PATH}")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"read": 0, "ok": 0, "degraded": 0, "rejected": 0}
    t0 = time.time()

    with open(config.OUTPUT_DIR / "scored_sessions.csv", "w", newline="", encoding="utf-8") as sf, \
         open(config.OUTPUT_DIR / "rejected.jsonl", "w", encoding="utf-8") as rf:
        scored = csv.writer(sf, lineterminator="\n")
        scored.writerow(["session_id", "risk_score", "status", "issues"])

        def reject(line_no, reason, record=None):
            stats["rejected"] += 1
            rf.write(json.dumps({"line": line_no, "reason": reason, "record": record}) + "\n")
            rf.flush()

        print(f"Replaying {config.STREAM_PATH.name} -> {SERVICE_URL}/score")
        for line_no, record, err in iter_records(config.STREAM_PATH):
            stats["read"] += 1
            if config.REPLAY_DELAY_MS > 0:
                time.sleep(config.REPLAY_DELAY_MS / 1000.0)
            if err:
                reject(line_no, err)
                continue
            try:
                resp = requests.post(f"{SERVICE_URL}/score", json=record, timeout=5)
                resp.raise_for_status()
                result = resp.json()
            except Exception as e:
                reject(line_no, f"http_error: {e}", record)
                continue

            status = result["status"]
            if status == "rejected":
                reject(line_no, result["issues"][0] if result["issues"] else "rejected", record)
            else:
                stats[status] += 1
                scored.writerow([
                    result["session_id"],
                    f"{result['risk_score']:.6f}",
                    status,
                    ";".join(result["issues"]),
                ])
                sf.flush()

            if stats["read"] % 1000 == 0:
                print(f"  ... {stats['read']:,} records processed", flush=True)

    elapsed = round(time.time() - t0, 1)
    print(f"Done in {elapsed}s: read {stats['read']:,} | scored ok {stats['ok']:,} | "
          f"degraded {stats['degraded']:,} | rejected {stats['rejected']:,}")
    print(f"Scores:   {config.OUTPUT_DIR / 'scored_sessions.csv'}")
    print(f"Rejected: {config.OUTPUT_DIR / 'rejected.jsonl'}")


if __name__ == "__main__":
    main()

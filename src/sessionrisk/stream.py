"""Replay stream_sessions.csv one record at a time, score each session, write the results.

Run:  make run      (or: PYTHONPATH=src .venv/bin/python -m sessionrisk.stream)

Outputs (in OUTPUT_DIR):
  scored_sessions.csv  session_id, risk_score, status, issues
                       status = "ok" or "degraded" (scored, but some field was bad -> NaN)
  rejected.jsonl       records that could not be scored at all, with the reason

Failure policy:
  * a bad field          -> NaN feature, record still scored, flagged "degraded"
  * an unscoreable record -> written to rejected.jsonl, stream continues
  * a model that will not load / wrong feature list -> fail fast at startup (exit 2),
    because scoring with a wrong model is worse than not scoring.
"""
import csv
import json
import sys
import time

import joblib
import pandas as pd

from sessionrisk import config
from sessionrisk.features import FEATURE_COLUMNS, featurize_row


class RejectRecord(Exception):
    """Raised when a record cannot be scored at all."""


def load_model(model_path, meta_path):
    try:
        model = joblib.load(model_path)
    except Exception as e:  # missing file, corrupt pickle, incompatible library version...
        sys.exit(f"FATAL: cannot load model {model_path}: {type(e).__name__}: {e}\n"
                 f"Hint: run `make train`, and use the pinned requirements.txt.")
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as e:
        sys.exit(f"FATAL: cannot read model metadata {meta_path}: {e}")
    if meta.get("feature_columns") != FEATURE_COLUMNS:
        sys.exit("FATAL: model was trained on a different feature list than the code "
                 "in features.py. Retrain with `make train`.")
    return model


def iter_records(path):
    """Yield (line_number, record_or_None, csv_error_or_None). 
    Bad lines are yielded with an error instead of crashing."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        while True:
            try:
                record = next(reader)
            except StopIteration:
                return
            except csv.Error as e:
                yield reader.line_num, None, f"csv_error: {e}"
                continue
            yield reader.line_num, record, None


def score_record(record: dict, model):
    # Wrong number of fields means the columns are probably shifted, so any value we
    # read could belong to the wrong column. Reject rather than score misaligned data.
    if record.get(None) is not None:
        raise RejectRecord("too_many_columns")
    if any(v is None for v in record.values()):
        raise RejectRecord("too_few_columns")
    session_id = (record.get("session_id") or "").strip()
    if not session_id:
        raise RejectRecord("missing_session_id")
    feats, issues = featurize_row(record)
    X = pd.DataFrame([feats], columns=FEATURE_COLUMNS)
    score = float(model.predict_proba(X)[0, 1])
    return session_id, score, ("degraded" if issues else "ok"), issues


def run_stream(stream_path, output_dir, model, delay_ms: float = 0.0) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {"read": 0, "ok": 0, "degraded": 0, "rejected": 0}
    t0 = time.time()

    with open(output_dir / "scored_sessions.csv", "w", newline="", encoding="utf-8") as sf, \
         open(output_dir / "rejected.jsonl", "w", encoding="utf-8") as rf:
        scored = csv.writer(sf, lineterminator="\n")
        scored.writerow(["session_id", "risk_score", "status", "issues"])

        def reject(line_no, reason, record=None):
            stats["rejected"] += 1
            rf.write(json.dumps({"line": line_no, "reason": reason, "record": record}) + "\n")
            rf.flush()

        for line_no, record, err in iter_records(stream_path):
            stats["read"] += 1
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            if err:
                reject(line_no, err)
                continue
            try:
                sid, score, status, issues = score_record(record, model)
            except RejectRecord as e:
                reject(line_no, str(e), record)
                continue
            except Exception as e:          # one bad record must never stop the stream
                reject(line_no, f"unexpected_error: {type(e).__name__}: {e}", record)
                continue
            stats[status] += 1
            scored.writerow([sid, f"{score:.6f}", status, ";".join(issues)])
            sf.flush()                      # output is inspectable while the stream runs
            if stats["read"] % 1000 == 0:
                print(f"  ... {stats['read']:,} records processed", flush=True)

    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def main() -> None:
    if not config.STREAM_PATH.exists():
        sys.exit(f"FATAL: stream file not found: {config.STREAM_PATH}")
    model = load_model(config.MODEL_PATH, config.META_PATH)
    print(f"Replaying {config.STREAM_PATH.name} -> {config.OUTPUT_DIR}")
    s = run_stream(config.STREAM_PATH, config.OUTPUT_DIR, model, config.REPLAY_DELAY_MS)
    print(f"Done in {s['seconds']}s: read {s['read']:,} | scored ok {s['ok']:,} | "
          f"degraded {s['degraded']:,} | rejected {s['rejected']:,}")
    print(f"Scores:   {config.OUTPUT_DIR / 'scored_sessions.csv'}")
    print(f"Rejected: {config.OUTPUT_DIR / 'rejected.jsonl'}")


if __name__ == "__main__":
    main()
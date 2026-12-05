"""HTTP scoring service for session risk.

Start: PYTHONPATH=src uvicorn sessionrisk.app:app --host 0.0.0.0 --port 8000
    or: make serve

POST /score   body: raw session record as JSON object
              returns: {session_id, risk_score, status, issues}
              status = "ok" | "degraded" | "rejected"
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from sessionrisk import config
from sessionrisk.stream import RejectRecord, load_model, score_record

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = load_model(config.MODEL_PATH, config.META_PATH)
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/score")
def score(record: dict) -> dict:
    try:
        session_id, risk_score, status, issues = score_record(record, model)
        return {"session_id": session_id, "risk_score": risk_score, "status": status, "issues": issues}
    except RejectRecord as e:
        session_id = (record.get("session_id") or "").strip()
        return {"session_id": session_id, "risk_score": None, "status": "rejected", "issues": [str(e)]}
    except Exception as e:
        session_id = (record.get("session_id") or "").strip()
        return {"session_id": session_id, "risk_score": None, "status": "rejected",
                "issues": [f"unexpected_error: {type(e).__name__}: {e}"]}

"""SQLite storage for saved review cards."""

from pathlib import Path
import json
import os
import sqlite3
from uuid import UUID

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from common import Request


app = FastAPI(title="MixTrial review records")

path = Path(os.environ.get("DB_PATH", "mixtrial.sqlite3"))
path.parent.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(path) as db:
    db.execute(
        "CREATE TABLE IF NOT EXISTS reviews("
        "id TEXT PRIMARY KEY, payload TEXT NOT NULL, "
        "created TEXT DEFAULT CURRENT_TIMESTAMP)"
    )


class Record(BaseModel):
    request: Request
    comparison: dict
    note_sources: list[dict]
    note: str
    origin: str = "agent"


class FinalAnswer(BaseModel):
    answer: str
    final_answer_sources: list[dict]


@app.get("/health")
def health():
    return {"ready": True}


@app.get("/reviews/{key}")
def get(key: UUID):
    with sqlite3.connect(path) as db:
        row = db.execute(
            "SELECT payload,created FROM reviews WHERE id=?", (str(key),)
        ).fetchone()
    if not row:
        raise HTTPException(404, "No saved card")
    result = {
        "id": str(key),
        "created_utc": row[1],
        **json.loads(row[0]),
    }
    result["status"] = "Pending human review"
    result["record_state"] = "finalized" if result.get("final_answer") else "draft_saved"
    return result


@app.post("/reviews")
def save(item: Record):
    if not (item.request.save and item.request.pair and item.comparison and item.note_sources and item.note.strip()):
        raise HTTPException(422, "Missing consent or review evidence")

    key = str(item.request.request_id)
    payload = json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT OR IGNORE INTO reviews(id,payload) VALUES(?,?)",
            (key, payload),
        )
        old = db.execute("SELECT payload FROM reviews WHERE id=?", (key,)).fetchone()[0]
        if json.loads(old)["request"] != json.loads(payload)["request"]:
            raise HTTPException(409, "Reused ID with changed request")
    record = get(item.request.request_id)
    return {
        "id": key,
        "status": record["status"],
        "record_state": record["record_state"],
        "record": record,
    }


@app.post("/reviews/{key}/answer")
def attach_answer(key: UUID, item: FinalAnswer):
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT payload FROM reviews WHERE id=?", (str(key),)).fetchone()
        if not row:
            raise HTTPException(404, "No saved card")
        record = json.loads(row[0])
        # A completed review is immutable. Repeating the same request returns
        # the original validated answer rather than overwriting it.
        if record.get("final_answer"):
            return get(key)
        record["final_answer"] = item.answer
        record["final_answer_sources"] = item.final_answer_sources
        payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
        db.execute("UPDATE reviews SET payload=? WHERE id=?", (payload, str(key)))
    return get(key)

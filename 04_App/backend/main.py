"""Public FastAPI gateway for the MixTrial services."""

from uuid import UUID

from fastapi import FastAPI

from common import Mix, Pair, Question, Request, call, compare


app = FastAPI(
    title="MixTrial laboratory review",
    version="0.1",
    description="Research planning only. Never use as approval for structural work.",
)


@app.get("/health")
def health():
    return {"api": "up"}


@app.get("/model-info")
def info():
    """Feature order, training ranges, regression metrics and version."""
    return call("MODEL", "/model-info")


@app.post("/predict")
def predict(m: Mix):
    """Predict MPa at a specified age from seven material quantities in kg/m3."""
    return call("MODEL", "/predict", m.model_dump())


@app.post("/compare")
def assess(pair: Pair):
    """Predict twice at the same age and compare strengths and cement amounts."""
    return compare(pair)


@app.post("/retrieve")
def retrieve(q: Question):
    """Top three passages with document and section IDs. No text generation."""
    return call("RAG", "/retrieve", q.model_dump())


@app.post("/qa")
def answer(q: Question):
    """Use hosted Gemini and return a grounded answer with source references."""
    return call("RAG", "/qa", q.model_dump())


@app.post("/agent")
def agent(request: Request):
    """Let the Gemini-backed Haystack agent call the review tools."""
    return call("AGENT", "/agent", request.model_dump(mode="json"))


@app.get("/reviews/{key}")
def card(key: UUID):
    """Look up a saved laboratory review card."""
    return call("RECORDS", "/reviews/" + str(key))

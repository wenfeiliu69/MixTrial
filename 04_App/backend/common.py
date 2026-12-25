"""Shared request models and calls between services."""

import os
from uuid import UUID

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Mix(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    cement: float = Field(gt=0, description="Cement, kg/m3")
    slag: float = Field(ge=0, description="Blast furnace slag, kg/m3")
    ash: float = Field(ge=0, description="Fly ash, kg/m3")
    water: float = Field(gt=0, description="Water, kg/m3")
    superplastic: float = Field(ge=0, description="Superplasticizer, kg/m3")
    coarseagg: float = Field(gt=0, description="Coarse aggregate, kg/m3")
    fineagg: float = Field(gt=0, description="Fine aggregate, kg/m3")
    age: int = Field(ge=1, le=365, description="Planned test age in days")


class Pair(BaseModel):
    reference: Mix
    candidate: Mix

    @model_validator(mode="after")
    def check_same_age(self):
        if self.reference.age != self.candidate.age:
            raise ValueError("Compare at the same planned age")
        return self


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=900)


class Request(Question):
    pair: Pair | None = None
    save: bool = False
    request_id: UUID


def call(service, path, body=None):
    host = os.environ.get(service + "_URL", "http://" + service.lower() + ":8000")
    try:
        with httpx.Client(timeout=180, trust_env=False) as client:
            if body is None:
                r = client.get(host + path)
            else:
                r = client.post(host + path, json=body)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", "Service error")
            except ValueError:
                detail = r.text[:300] or "Service error"
            raise HTTPException(r.status_code, detail)
        return r.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(503, "Unavailable service: " + service) from None


def compare(pair):
    left = call("MODEL", "/predict", pair.reference.model_dump())
    right = call("MODEL", "/predict", pair.candidate.model_dump())
    # Decide at model precision; rounded numbers are for presentation only.
    raw_gap = float(right.get("mpa_raw", right["mpa"])) - float(left.get("mpa_raw", left["mpa"]))
    margin = float(right.get("training_cv_mae_raw", right["training_cv_mae"]))
    close = abs(raw_gap) <= margin
    # Display the difference between the three-decimal strengths shown to the
    # user; only the warning decision uses the unrounded values above.
    gap = round(right["mpa"] - left["mpa"], 3)
    if close:
        note = "Small predicted difference. Prioritise paired testing before ranking."
    else:
        note = "Record the estimated difference for physical verification."
    # Keep the model's internal precision fields out of the public/saved payload.
    left = {k: v for k, v in left.items() if not k.endswith("_raw")}
    right = {k: v for k, v in right.items() if not k.endswith("_raw")}
    return {
        "reference": left,
        "candidate": right,
        "age_days": pair.reference.age,
        "candidate_minus_reference_mpa": gap,
        "cement_reduction_kg_m3": round(pair.reference.cement - pair.candidate.cement, 3),
        "close_gap": close,
        "review_note": note,
        "limitation": "The comparison band is one training CV MAE. It is a project heuristic, not a tolerance or confidence interval. No certification, safety or emissions claim.",
    }

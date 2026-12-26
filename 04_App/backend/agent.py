"""Tool-calling review agent. Each request keeps its own tool state."""

import json
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Annotated

from fastapi import FastAPI, HTTPException
from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.tools import tool

from common import Request, call, compare
from llm import generator


app = FastAPI(title="MixTrial review agent")


def cited_ids(text):
    groups = re.findall(r"\[([^\]]+)\]", text)
    ids = set()
    for group in groups:
        ids.update(re.findall(r"D\d{2}-\d+", group))
    return ids


def drop_metric_citations(text):
    """Remove bracketed IDs from sentences about predictions or model metrics."""
    cleaned_lines = []
    for line in text.splitlines():
        cleaned = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            metric_words = r"\bMPa\b|close[_ ]gap|prediction|predicted|training CV|MAE"
            if re.search(metric_words, sentence, re.I):
                sentence = re.sub(r"\s*\[[^\]]+\]", "", sentence)
            cleaned.append(sentence)
        cleaned_lines.append(" ".join(cleaned))
    return "\n".join(cleaned_lines)


MPA_VALUE = re.compile(r"(?<![\w.])([+\-\u2212]?\d+(?:\.\d+)?)\s*(?:MPa|megapascals?)\b", re.I)
CV_WRONG = re.compile(r"\bcoefficient\s+of\s+(?:variation|variance)\b", re.I)
REFERENCE_ROLE = re.compile(r"\breference\b", re.I)
CANDIDATE_ROLE = re.compile(r"\bcandidate\b", re.I)
DIFFERENCE_ROLE = re.compile(
    r"\b(?:difference|gap|delta)\b|\bcandidate\s*(?:minus|less|-)\s*reference\b",
    re.I,
)
CV_ROLE = re.compile(
    r"\b(?:training\s+)?(?:cv|cross[-\s]?validation)(?:\s+mae)?"
    r"(?:\s+(?:warning\s+)?threshold)?\b|\bmae\b",
    re.I,
)


def _reported_as(number_text, truth):
    """Whether a stated MPa value is a faithful rounding of an authoritative value."""
    try:
        value = Decimal(number_text)
        exact = Decimal(str(truth))
        places = max(0, -value.as_tuple().exponent)
        return value == exact.quantize(Decimal(1).scaleb(-places))
    except (InvalidOperation, ValueError):
        return False


def _roles_before(segment):
    """Return the metric role(s) named immediately before a reported MPa value."""
    reference = list(REFERENCE_ROLE.finditer(segment))
    candidate = list(CANDIDATE_ROLE.finditer(segment))
    metric_hits = []
    for match in DIFFERENCE_ROLE.finditer(segment):
        end = match.end()
        # "difference between the candidate and the reference" names both
        # mixtures inside the difference label; the number is still a difference.
        if re.match(r"\s+(?:between|from|versus|vs\.?|against|of)\b", segment[end:], re.I):
            if re.search(r"\breference\b|\bcandidate\b", segment[end:], re.I):
                end = len(segment)
        metric_hits.append((end, "difference"))
    metric_hits += [(m.end(), "training CV MAE") for m in CV_ROLE.finditer(segment)]
    names_end = max([m.end() for m in reference + candidate], default=0)
    if metric_hits:
        end, role = max(metric_hits)
        if end >= names_end:
            return {role}
    if reference and candidate:
        # With equal predictions, a sentence may assign one number to both roles
        # only when it explicitly says both/each/same. Otherwise use the nearest
        # named role; a missing candidate label must not be inferred from a value.
        if re.search(r"\b(?:both|each|equally|identical)\b|\bthe same\b", segment, re.I):
            return {"reference", "candidate"}
        return {"reference" if reference[-1].end() > candidate[-1].end() else "candidate"}
    if reference:
        return {"reference"}
    if candidate:
        return {"candidate"}
    return set()


def numeric_issues(answer, comparison, require_core=False):
    """Check each stated MPa value against the role label that owns it."""
    issues = []
    answer = answer.replace("\u2212", "-")
    claims = list(MPA_VALUE.finditer(answer))
    if comparison is not None:
        values = {
            "reference": comparison["reference"]["mpa"],
            "candidate": comparison["candidate"]["mpa"],
            "difference": comparison["candidate_minus_reference_mpa"],
            "training CV MAE": comparison["candidate"]["training_cv_mae"],
        }
        bound = set()
        previous_end = 0
        for claim in claims:
            number = claim.group(1)
            roles = _roles_before(answer[previous_end:claim.start()])
            previous_end = claim.end()
            if not roles:
                issues.append("MPa value is not assigned to a named metric")
                continue
            for role in sorted(roles):
                bound.add(role)
                if not _reported_as(number, values[role]):
                    issues.append(role + " value does not match the prediction tool output")
        if require_core:
            for role in values:
                if role not in bound:
                    issues.append(role + " value is missing from the answer")
    if CV_WRONG.search(answer):
        issues.append("CV is incorrectly defined as coefficient of variation; here CV means cross-validation")
    return issues


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/agent")
def run(q: Request):
    if q.save and q.pair is None:
        return {
            "answer": "Please provide both the Reference Mix and the Candidate Mix before saving a review card. No record was saved.",
            "tools_used": [],
            "prediction": None,
            "sources": [],
            "saved_id": None,
            "status": "missing input",
            "record_state": None,
            "attempts": [],
        }

    state = {"comparison": None, "evidence": {}, "saved_id": None}

    @tool
    def predict_pair() -> str:
        """Use the two submitted mix records to call the prediction API for both at the same age."""
        if not q.pair:
            return "Missing input. Ask for a pair."
        if not state["comparison"]:
            state["comparison"] = compare(q.pair)
        return json.dumps(state["comparison"])

    @tool
    def find_evidence(query: Annotated[str, "A focused English question for the FHWA knowledge base"]) -> str:
        """Retrieve actual source passages on materials or testing. Return the matching IDs and evidence."""
        passages = call("RAG", "/retrieve", {"question": query})["passages"]
        for item in passages:
            state["evidence"][item["id"]] = item
        return json.dumps(passages)

    @tool
    def save_review(note: Annotated[str, "Short physical testing review note, with exact [D01-1] style citations"]) -> str:
        """Save a pending review card after prediction and retrieval. Cite only material or testing claims in the note, not predictions."""
        if not q.save:
            return "Saving is not permitted."
        if not q.pair or not state["comparison"]:
            return "Call predict_pair first or request missing inputs."

        note = drop_metric_citations(note)
        cited = cited_ids(note)
        if not cited or not cited.issubset(state["evidence"]):
            return "Retrieve and cite actual evidence first."
        metric_problems = numeric_issues(note, state["comparison"])
        if metric_problems:
            return "The note conflicts with the prediction tool output. Keep predictions and model metrics out of the note."

        if not state["saved_id"]:
            payload = dict(
                request=q.model_dump(mode="json"),
                comparison=state["comparison"],
                note_sources=[state["evidence"][k] for k in sorted(cited)],
                note=note,
            )
            saved = call("RECORDS", "/reviews", payload)
            state["saved_id"] = saved["id"]
        return "Saved pending human review. ID " + state["saved_id"]

    agent = Agent(
        chat_generator=generator(),
        tools=[predict_pair, find_evidence, save_review],
        system_prompt=(
            "You help a research lab plan tests. For a document question call find_evidence. "
            "For a comparison use predict_pair and find_evidence with relevant material topics. Interpret the returned "
            "close_gap flag as a reason for paired trials. Do not infer causality. Never give structural approval, "
            "a recipe prescription or carbon savings. Use [D01-1] style citations for relevant claims. "
            "Cite only material or testing claims from the retrieved passages. Do not attach a document citation to a prediction, "
            "the close_gap flag or a model metric. If unsupported, say INSUFFICIENT EVIDENCE. Ask for missing data. "
            "CV always means cross-validation in this application; MAE means mean absolute error. The training CV MAE "
            "is an empirical warning threshold, not a confidence interval. In a mixture comparison, begin with four "
            "separate plain-text lines in this exact order, using the values returned by predict_pair:\n"
            "Reference: <reference strength> MPa\n"
            "Candidate: <candidate strength> MPa\n"
            "Difference: <candidate minus reference, with an explicit + or - sign> MPa\n"
            "Training CV MAE: <training CV MAE> MPa\n"
            "Difference is signed candidate minus reference and may be negative or zero. Even when the two predictions "
            "are equal, include both Reference and Candidate lines. Every MPa statement in the answer must use one of "
            "these role labels and the corresponding tool value. Do not invent other MPa values, swap roles, or repeat "
            "a value in unlabelled wording such as 'higher by'. Interpret a true close_gap "
            "as a small predicted difference that warrants paired testing, not as proof that either mix is better. "
            "Save only when requested and allowed, using save_review after both tools. Only confirm storage after receiving an ID. "
            "Write the answer as short plain-text paragraphs without Markdown, headings, bullets, bold or italics. "
            "If you used find_evidence, cite at least one passage ID that the tool returned."
        ),
        max_agent_steps=10,
    )

    msg = json.dumps({
        "request": q.question,
        "provided_pair": q.pair.model_dump() if q.pair else None,
        "may_save": q.save,
    })
    def check_answer(answer, used):
        ids = cited_ids(answer)
        issues = []
        if not ids.issubset(state["evidence"]):
            issues.append("unknown citation")
        if state["evidence"] and not ids and "INSUFFICIENT EVIDENCE" not in answer:
            issues.append("missing citation")
        if not used and not re.search(r"\b(provide|need|missing|please|require)\b", answer, re.I):
            issues.append("no tool called")
        if q.pair and state["comparison"] is None:
            issues.append("prediction missing")
        if q.pair and not state["evidence"]:
            issues.append("evidence missing")
        if q.pair and state["comparison"] is not None:
            for item in numeric_issues(answer, state["comparison"], require_core=True):
                if item not in issues:
                    issues.append(item)
        if q.save and state["saved_id"] is None:
            issues.append("save not confirmed")
        if q.save and "save_review" not in used:
            issues.append("save tool not called")
        if not q.save and ("save_review" in used or state["saved_id"] is not None):
            issues.append("save attempted without permission")
        return ids, issues

    def failure(code, message):
        detail = {"message": message}
        if state["saved_id"]:
            detail["saved_id"] = state["saved_id"]
            try:
                saved = call("RECORDS", "/reviews/" + state["saved_id"])
                actual = saved.get("record_state")
                detail["record_state"] = actual if actual in {"finalized", "draft_saved"} else "unknown"
            except HTTPException:
                detail["record_state"] = "unknown"
            detail["query"] = "GET /reviews/" + state["saved_id"]
        return HTTPException(code, detail)

    attempts = []
    answer = None
    final_issues = []
    for attempt in range(3):
        res = None
        try:
            res = agent.run(messages=[ChatMessage.from_user(msg)])
        except Exception:
            attempts.append({
                "attempt": attempt + 1,
                "tools_called": [],
                "valid": False,
                "issues": ["hosted model error"],
            })
            if attempt < 2:
                time.sleep(2)
            continue

        used = [c.tool_name for m in res["messages"] for c in m.tool_calls]
        answer = res["last_message"].text
        answer = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", answer).replace("**", "").replace("__", "")
        answer = drop_metric_citations(answer)
        ids, final_issues = check_answer(answer, used)
        attempts.append({
            "attempt": attempt + 1,
            "tools_called": used,
            "valid": not final_issues,
            "issues": final_issues,
        })
        if not final_issues:
            break

    if answer is None:
        raise failure(503, "The hosted model is busy. Please try again or query the saved record.")
    if final_issues:
        raise failure(502, "The agent could not complete the request: " + "; ".join(final_issues))

    final_sources = [state["evidence"][k] for k in sorted(ids)]
    if state["saved_id"]:
        try:
            stored = call(
                "RECORDS",
                "/reviews/" + state["saved_id"] + "/answer",
                {"answer": answer, "final_answer_sources": final_sources},
            )
            # If this request had already completed, the records service keeps
            # the original answer; return that stored result to the caller too.
            if stored.get("record_state") == "finalized":
                answer = stored["final_answer"]
                final_sources = stored.get("final_answer_sources", [])
        except HTTPException:
            raise failure(502, "The final answer could not be stored. Query the saved record.") from None

    return {
        "answer": answer,
        "tools_used": [name for item in attempts for name in item["tools_called"]],
        "attempts": attempts,
        "successful_attempt": len(attempts),
        "prediction": state["comparison"],
        "sources": final_sources,
        "saved_id": state["saved_id"],
        "status": "pending human review" if state["saved_id"] else "no write confirmed",
        "record_state": "finalized" if state["saved_id"] else None,
    }

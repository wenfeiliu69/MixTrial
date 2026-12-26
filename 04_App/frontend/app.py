"""Streamlit interface for MixTrial."""

from pathlib import Path
import json
import os
import uuid

import requests
import streamlit as st


st.set_page_config(page_title="MixTrial", layout="wide")

api = os.environ.get("API_URL", "http://127.0.0.1:8000")
demo = json.loads(Path(__file__).with_name("pair.json").read_text())

st.caption("MIXTRIAL / MATERIALS LAB / RESEARCH ONLY")
st.title("Review two trial mixes")
st.info("For planning physical tests. No structural approval, compliance decision or carbon claim.")

mode = st.radio("Mode", ["Agent", "Compare only", "Document QA"], horizontal=True)
if st.session_state.get("last_mode") != mode:
    st.session_state["last_mode"] = mode
    st.session_state.pop("result", None)

if mode != "Document QA":
    day = st.number_input("Common test age in days", 1, 365, 28, step=1)

labels = {
    "cement": "Cement",
    "slag": "Slag",
    "ash": "Fly ash",
    "water": "Water",
    "superplastic": "Superplasticizer",
    "coarseagg": "Coarse aggregate",
    "fineagg": "Fine aggregate",
}
field_labels = dict(labels, age="Age")


def shown_number(value):
    return format(float(value), "g")


def get_model_info():
    cached = st.session_state.get("model_info")
    if isinstance(cached, dict) and cached.get("minimum") and cached.get("maximum"):
        return cached
    try:
        response = requests.get(api + "/model-info", timeout=10)
        if response.ok:
            info = response.json()
            if isinstance(info, dict) and info.get("minimum") and info.get("maximum"):
                st.session_state["model_info"] = info
                return info
    except (requests.RequestException, ValueError):
        pass
    return None


def outside_range_messages(detail, submitted):
    """Turn the backend's outside_training_range fields into specific UI text."""
    if not isinstance(detail, dict) or not isinstance(detail.get("outside_training_range"), list):
        return []
    pair = submitted.get("pair", submitted) if isinstance(submitted, dict) else None
    info = get_model_info() if isinstance(pair, dict) else None
    if not info:
        return []
    messages = []
    for role in ("reference", "candidate"):
        mix = pair.get(role)
        if not isinstance(mix, dict):
            continue
        for name in detail["outside_training_range"]:
            if name not in field_labels or name not in mix:
                continue
            try:
                value = float(mix[name])
                low = float(info["minimum"][name])
                high = float(info["maximum"][name])
            except (KeyError, TypeError, ValueError):
                continue
            if low <= value <= high:
                continue
            unit = "days" if name == "age" else "kg/m³"
            messages.append(
                f"{role.title()} · {field_labels[name]} is {shown_number(value)} {unit}. "
                f"The training range is {shown_number(low)}–{shown_number(high)} {unit}."
            )
    return messages


def mix_form(role):
    st.subheader(role.title())
    values = {}
    for name, label in labels.items():
        values[name] = st.number_input(
            label + " (kg/m³)",
            min_value=0.0,
            value=float(demo[role][name]),
            step=0.1,
            key=role + name,
        )
    values["age"] = day
    return values


if mode != "Document QA":
    left, right = st.columns(2)
    with left:
        reference = mix_form("reference")
    with right:
        candidate = mix_form("candidate")
    pair = {"reference": reference, "candidate": candidate}

default_question = (
    "Compare these mixes for trial planning. Explain why ash and slag need physical checks with source IDs. "
    "If saving is enabled, save a review card."
)
if mode == "Document QA":
    default_question = "Why should the lab check a new fly ash source?"

question = None
if mode in ("Agent", "Document QA"):
    question = st.text_area("Request in English", default_question, key=mode)
save = False
if mode == "Agent":
    save = st.checkbox("I request a saved review card if the comparison has supporting evidence.")

current_input = {"mode": mode}
if mode != "Document QA":
    current_input["pair"] = pair
if mode == "Agent":
    current_input["question"] = question
    current_input["save"] = save
elif mode == "Document QA":
    current_input["question"] = question

if st.button("Run", type="primary"):
    if mode == "Agent":
        data = {"question": question, "pair": pair, "save": save}
        if st.session_state.get("last_request") != data:
            st.session_state["last_request"] = data.copy()
            st.session_state["req_id"] = str(uuid.uuid4())
        data["request_id"] = st.session_state["req_id"]
        endpoint = "/agent"
    elif mode == "Compare only":
        endpoint = "/compare"
        data = pair
    else:
        endpoint = "/qa"
        data = {"question": question}

    st.session_state.pop("result", None)
    try:
        with st.spinner("Checking the request…"):
            response = requests.post(api + endpoint, json=data, timeout=200)
            if response.ok:
                st.session_state["result"] = response.json()
                st.session_state["result_inputs"] = current_input
            else:
                try:
                    detail = response.json().get("detail")
                except ValueError:
                    detail = None
                if isinstance(detail, dict) and detail.get("saved_id"):
                    state = detail.get("record_state", "unknown")
                    if state == "finalized":
                        st.warning("A previously completed review is available. The new generation did not replace it.")
                    elif state == "draft_saved":
                        st.warning("A draft review was saved, but generation did not complete.")
                    else:
                        st.warning("The record status could not be verified.")
                    st.write("Review ID:", detail["saved_id"])
                    st.info("Click Read saved card below to inspect the stored record.")
                else:
                    messages = outside_range_messages(detail, data)
                    if messages:
                        for message in messages:
                            st.error(message)
                    else:
                        st.error(f"HTTP {response.status_code}. Check the inputs, key and service logs. No write confirmed.")
    except requests.RequestException:
        st.error("The service did not respond. Check the record before retrying.")

if "result" in st.session_state:
    if st.session_state.get("result_inputs") != current_input:
        st.warning("The input values have changed. Please click Run to update the prediction.")
    else:
        obj = st.session_state["result"]
        if obj.get("answer"):
            st.write(obj["answer"])
        result_data = obj.get("prediction") or obj
        if "reference" in result_data:
            a, b, c, d = st.columns(4)
            a.metric("Reference", str(result_data["reference"]["mpa"]) + " MPa")
            b.metric("Candidate", str(result_data["candidate"]["mpa"]) + " MPa")
            difference = float(result_data["candidate_minus_reference_mpa"])
            if difference == 0:
                difference = 0.0
            c.metric("Strength difference", f"{difference:+.3f} MPa")
            d.metric("Cement reduction", str(result_data["cement_reduction_kg_m3"]) + " kg/m³")
            st.write(result_data["review_note"])
        for source in obj.get("sources", []):
            label = source["id"] + " · " + source["title"]
            if source.get("pages"):
                label += " (PDF p. " + ", ".join(map(str, source["pages"])) + ")"
            st.link_button(label, source["url"])
        if obj.get("tools_used"):
            st.write("Tools", obj["tools_used"])
        if obj.get("saved_id"):
            st.success("Pending review · " + obj["saved_id"])
        with st.expander("Response and evidence"):
            st.json(obj)

key = st.text_input("Record ID", value=st.session_state.get("req_id", ""))
if st.button("Read saved card") and key:
    try:
        response = requests.get(api + "/reviews/" + str(uuid.UUID(key)), timeout=10)
        if response.ok:
            st.json(response.json())
        else:
            st.warning("Record unavailable.")
    except (ValueError, requests.RequestException):
        st.error("Check the ID and service.")

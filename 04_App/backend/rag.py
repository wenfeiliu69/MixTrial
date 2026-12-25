"""Document retrieval and grounded question answering."""

from pathlib import Path
import json
import os
import re
import time

from fastapi import FastAPI, HTTPException
from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.converters import TextFileToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.sentence_transformers import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

from common import Question
from llm import generator


def find_citations(text):
    return {i for group in re.findall(r"\[([^\]]+)\]", text) for i in re.findall(r"D\d{2}-\d+", group)}


root = Path(__file__).resolve().parents[2] / "02_Documents"
src = {d["id"]: d for d in json.loads((root / "sources.json").read_text(encoding="utf8"))}
sections = {s["id"]: s for d in src.values() for s in d["sections"]}
model = "sentence-transformers/all-MiniLM-L6-v2"
paths = sorted((root / "knowledge_base").glob("D*.txt"))

docs = TextFileToDocument().run(sources=paths)["documents"]
chunks = DocumentSplitter(split_by="passage", split_length=1).run(documents=docs)["documents"]

ids = set()
for d in chunks:
    match = re.match(r"\[(D\d\d-\d+)\]", d.content.strip())
    if not match:
        raise ValueError("Missing source tag")
    ids.add(match.group(1))

expected_ids = set(sections)
if ids != expected_ids or len(ids) != len(chunks):
    raise ValueError("Unexpected number of source passages")

store = ChromaDocumentStore(
    collection_name=os.getenv("COLLECTION_NAME", "mixtrial_v1"),
    persist_path=os.getenv("INDEX_PATH", "chroma_db"),
    distance_function="cosine",
)

# Rebuild this small collection at start-up so edited passages do not leave old chunks behind.
store.delete_all_documents()

indexing = Pipeline()
indexing.add_component("embedder", SentenceTransformersDocumentEmbedder(model=model, progress_bar=False))
indexing.add_component("writer", DocumentWriter(document_store=store, policy=DuplicatePolicy.OVERWRITE))
indexing.connect("embedder.documents", "writer.documents")
indexing.run({"embedder": {"documents": chunks}})

retrieval = Pipeline()
retrieval.add_component("text_embedder", SentenceTransformersTextEmbedder(model=model, progress_bar=False))
retrieval.add_component("retriever", ChromaEmbeddingRetriever(document_store=store, top_k=3))
retrieval.connect("text_embedder.embedding", "retriever.query_embedding")

app = FastAPI(title="MixTrial RAG service")


@app.get("/health")
def health():
    return {"input_passages": len(chunks), "indexed": store.count_documents(), "encoder": model}


@app.post("/retrieve")
def retrieve(q: Question):
    result = retrieval.run({"text_embedder": {"text": q.question}})
    passages = []
    for doc in result["retriever"]["documents"]:
        ident = doc.content.strip().split("]")[0][1:]
        source = src[ident.split("-")[0]]
        section = sections[ident]
        passages.append({
            "id": ident,
            "title": source["title"],
            "url": source["url"],
            "pages": section.get("pages", []),
            "section": section.get("loc", ""),
            "text": doc.content.strip(),
        })
    return {"passages": passages}


@app.post("/qa")
def answer(q: Question):
    passages = retrieve(q)["passages"]
    llm = generator()
    messages = [
        ChatMessage.from_system(
            "Use only these source passages as evidence. Answer the question from the passages. "
            "If a passage directly answers the question, give that answer. Cite every claim with "
            "its exact bracketed passage ID, for example [D01-1]. If the passages do not contain "
            "enough information to answer, say exactly INSUFFICIENT EVIDENCE. Do not approve a mix, "
            "predict safety, or invent cost or emissions. Use plain text without Markdown, headings, "
            "bullets, bold or italics. If only part of the question is supported by the retrieved "
            "documents, answer the supported part with citations. For the unsupported part, explicitly "
            "state that the available evidence is insufficient. Every answer except INSUFFICIENT EVIDENCE "
            "must include at least one source ID."
        ),
        ChatMessage.from_user("Evidence:\n{{ context }}\nQuestion:\n{{ question }}"),
    ]
    prompt = ChatPromptBuilder(template=messages, required_variables=["context", "question"]).run(
        context="\n".join(t["text"] for t in passages),
        question=q.question,
    )["prompt"]
    retrieved_ids = {t["id"] for t in passages}
    valid_answer = False
    refs = set()
    for attempt in range(3):
        try:
            text = llm.run(messages=prompt)["replies"][0].text
        except Exception:
            if attempt < 2:
                time.sleep(2)
            continue
        text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text).replace("**", "").replace("__", "")
        if text.strip() == "INSUFFICIENT EVIDENCE":
            text = "INSUFFICIENT EVIDENCE"
            refs = set()
            valid_answer = True
            break
        refs = find_citations(text)
        valid_answer = bool(refs) and refs.issubset(retrieved_ids)
        if valid_answer:
            break
    if not valid_answer:
        raise HTTPException(502, "Missing or unrecognised source ID. Check generated response.")
    cited = []
    seen = set()
    for item in passages:
        if item["id"] in refs and item["id"] not in seen:
            cited.append(item)
            seen.add(item["id"])
    return {"answer": text, "sources": cited, "passages": passages}

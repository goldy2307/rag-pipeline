"""Ingestion pipeline: load -> chunk -> filter -> checklist -> embed -> store.

Every inclusion/exclusion choice is written to the decision log with a reason.
"""
from __future__ import annotations

from dataclasses import dataclass

from .checklist import CheckResult, assert_passed, run_checklist
from .chunking import chunk_document
from .decisions import DecisionLog
from .embeddings import get_embedder
from .loaders import load_documents
from .store import add_chunks, collection_name, get_client, reset_collection

MIN_CHARS = 40


@dataclass
class IngestReport:
    collection: str
    n_docs: int
    n_chunks: int
    dropped_short: int
    dropped_duplicate: int
    checklist: list[CheckResult]


def ingest(docs_dir="data/docs", *, strategy="fixed", size=400, overlap=60,
           embedder="hash-word", persist_dir="chroma_db", log: DecisionLog | None = None,
           min_chars: int = MIN_CHARS) -> IngestReport:
    log = log or DecisionLog(None)
    docs = load_documents(docs_dir)
    docs_by_id = {d.doc_id: d for d in docs}

    # --- decisions about WHAT belongs in the index ---
    for d in docs:
        if d.body_start:
            log.record("index", "exclude", "front matter is metadata, not content; "
                       "title kept as chunk metadata for citations", doc=d.doc_id,
                       chars=d.body_start)

    raw = [c for d in docs for c in chunk_document(d, strategy, size, overlap)]

    kept, seen, short, dup = [], set(), 0, 0
    for c in raw:
        if len(c.text) < min_chars:
            short += 1
            log.record("index", "drop", f"chunk under {min_chars} chars carries too little "
                       "meaning to retrieve reliably", chunk=f"{c.doc_id}:{c.index}")
        elif c.text in seen:
            dup += 1
            log.record("index", "drop", "duplicate chunk text", chunk=f"{c.doc_id}:{c.index}")
        else:
            seen.add(c.text)
            kept.append(c)
    # re-number so ids stay contiguous per document
    counters: dict[str, int] = {}
    from .chunking import Chunk
    final = []
    for c in kept:
        i = counters.get(c.doc_id, 0)
        counters[c.doc_id] = i + 1
        final.append(Chunk(c.doc_id, i, c.text, c.start, c.end))

    log.record("prompt", "keep_out_of_index",
               "instructions, the user question and citation formatting are built at query "
               "time; they change per request and must not be embedded")
    log.record("index", "include", "chunk text + doc_id/title/start/end metadata; metadata is "
               "returned with hits so answers can cite source spans", n_chunks=len(final))

    results = run_checklist(docs, final, size=size, min_chars=min_chars)
    for r in results:
        log.record("checklist", "pass" if r.passed else "fail", r.detail, check=r.name)
    assert_passed(results)

    emb = get_embedder(embedder)
    client = get_client(persist_dir)
    name = collection_name(embedder, strategy, size, overlap)
    col = reset_collection(client, name)
    add_chunks(col, final, emb.embed([c.text for c in final]), docs_by_id)
    log.record("index", "stored", f"collection {name}", n_chunks=len(final), embedder=embedder)
    return IngestReport(name, len(docs), len(final), short, dup, results)

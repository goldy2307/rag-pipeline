"""Query path: embed question -> Chroma top-k -> extractive answer with source spans.

No LLM is required: the answer is the best-matching sentence(s) taken verbatim from
retrieved chunks, each with (doc_id, start, end) offsets into the original file.
`build_prompt` shows what an LLM would receive if you plug one in.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache

from .decisions import DecisionLog
from .embeddings import _STOP, _TOKEN, get_embedder
from .loaders import load_documents
from .store import collection_name, get_client

EXTRA_SENTENCE_RATIO = 0.75   # extra sentences need >=75% of the best sentence's score
SIM_FLOOR = 0.04          # degenerate case: nothing in the index resembles the question at all
MIN_COVERAGE = 0.45       # share of the question's content words found in the retrieved chunks

# Raw similarity cannot separate in-scope from off-topic questions (their score ranges overlap,
# see README), so abstention uses lexical coverage of the question's content words instead.
_QWORDS = {"who", "whom", "which", "when", "where", "why", "many", "much", "can", "i", "my", "me",
           "you", "your", "there", "have", "has", "was", "were", "will", "should", "would", "like",
           "per", "each", "after", "about", "must", "often", "long"}
_SENT = re.compile(r"[^.!?\n]+[.!?]?")


@dataclass
class Hit:
    doc_id: str
    title: str
    start: int
    end: int
    text: str
    score: float          # cosine similarity (higher is better)


@dataclass
class Source:
    doc_id: str
    title: str
    start: int
    end: int
    quote: str
    score: float


@dataclass
class Answer:
    text: str
    sources: list[Source]
    abstained: bool = False


def question_coverage(question: str, texts: list[str]) -> float:
    """Fraction of the question's content words that appear (prefix-matched) in `texts`."""
    terms = [t for t in _TOKEN.findall(question.lower()) if t not in _STOP and t not in _QWORDS]
    if not terms:
        return 1.0
    words = set(_TOKEN.findall(" ".join(texts).lower()))
    found = sum(any(w.startswith(t[:5]) or (t.startswith(w[:5]) and len(w) >= 4) for w in words)
                for t in terms)
    return found / len(terms)


def retrieve(question, *, k=4, strategy="fixed", size=400, overlap=60,
             embedder="hash-word", persist_dir="chroma_db", client=None) -> list[Hit]:
    emb = get_embedder(embedder)
    client = client or get_client(persist_dir)
    col = client.get_collection(collection_name(embedder, strategy, size, overlap))
    res = col.query(query_embeddings=emb.embed([question]), n_results=k)
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(Hit(meta["doc_id"], meta["title"], meta["start"], meta["end"], text,
                        1 - dist))
    return hits


@lru_cache(maxsize=8)
def _load_docs(docs_dir: str) -> dict:
    return {d.doc_id: d for d in load_documents(docs_dir)}


def _expand_sentence(text: str, s: int, e: int) -> tuple[int, int]:
    """Grow [s, e) to full sentence boundaries in the ORIGINAL document, so a chunk that was cut
    mid-sentence never produces a fragment as the cited quote."""
    while s > 0 and text[s - 1] != "\n" and not (text[s - 1].isspace() and s >= 2 and text[s - 2] in ".!?"):
        s -= 1
    while e < len(text) and text[e - 1] not in ".!?" and text[e] != "\n":
        e += 1
    while s < e and text[s].isspace():
        s += 1
    return s, e


def answer_question(question, *, k=4, max_sentences=2, embedder="hash-word",
                    log: DecisionLog | None = None, docs_dir: str | None = None, docs: dict | None = None,
                    **kw) -> Answer:
    hits = retrieve(question, k=k, embedder=embedder, **kw)
    coverage = question_coverage(question, [h.text for h in hits]) if hits else 0.0
    if not hits or hits[0].score < SIM_FLOOR or coverage < MIN_COVERAGE:
        if log:
            log.record("query", "abstain", "question's key terms are not found in the retrieved "
                       "text, so any answer would be a guess", question=question,
                       coverage=round(coverage, 2), best=hits[0].score if hits else None)
        return Answer("I couldn't find this in the indexed documents.", [], abstained=True)

    docs = docs or _load_docs(docs_dir or os.getenv("RAG_DOCS", "data/docs"))
    emb = get_embedder(embedder)
    cands: dict[tuple, tuple] = {}               # (doc_id, start, end) -> (quote, hit); dedupes overlaps
    for h in hits:
        text = docs[h.doc_id].text
        for m in _SENT.finditer(h.text):
            if len(m.group().strip()) < 15:
                continue
            s0 = h.start + m.start() + (len(m.group()) - len(m.group().lstrip()))
            s, e = _expand_sentence(text, s0, s0 + len(m.group().strip()))
            quote = text[s:e]
            if quote[-1] not in ".!?" and len(quote) < 60:
                continue                  # headings / list labels are not answers
            if e - s >= 15:
                cands[(h.doc_id, s, e)] = (quote, h)
    if not cands:
        return Answer(hits[0].text, [Source(hits[0].doc_id, hits[0].title, hits[0].start,
                                            hits[0].end, hits[0].text, hits[0].score)])
    keys = list(cands)
    qv = emb.embed([question])[0]
    svs = emb.embed([cands[key][0] for key in keys])
    scored = sorted(((sum(a * b for a, b in zip(qv, sv)), key) for sv, key in zip(svs, keys)),
                    key=lambda x: -x[0])
    best = scored[0][0]
    # extra sentences must be nearly as relevant as the best one, else they are noise
    chosen = [x for x in scored[:max_sentences] if x[0] >= EXTRA_SENTENCE_RATIO * best]
    chosen.sort(key=lambda x: (x[1][0], x[1][1]))             # read in document order
    sources = [Source(doc_id, cands[(doc_id, s, e)][1].title, s, e, cands[(doc_id, s, e)][0],
                      round(score, 3)) for score, (doc_id, s, e) in chosen]
    text = " ".join(s.quote for s in sources)
    if log:
        log.record("query", "answer", "extractive answer from top chunks",
                   question=question, spans=[(s.doc_id, s.start, s.end) for s in sources])
    return Answer(text, sources)


def build_prompt(question: str, hits: list[Hit]) -> str:
    """What would go to an LLM. Retrieved text goes in the prompt (not re-embedded);
    doc ids and spans are included so the model can cite them."""
    ctx = "\n\n".join(f"[{i + 1}] ({h.doc_id}, chars {h.start}-{h.end})\n{h.text}"
                      for i, h in enumerate(hits))
    return ("Answer using ONLY the context below. Cite sources like [1]. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:")

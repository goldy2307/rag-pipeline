import json

import pytest

from rag.checklist import ChecklistFailed
from rag.decisions import DecisionLog
from rag.ingest import ingest
from rag.loaders import load_documents
from rag.query import answer_question, build_prompt, retrieve


def test_ingest_reports_and_checklist_passes(docs_dir, db):
    r = ingest(docs_dir, persist_dir=db)
    assert r.n_docs == 5 and r.n_chunks >= 5
    assert all(c.passed for c in r.checklist)


def test_decisions_logged_with_reasons(docs_dir, db, tmp_path):
    path = tmp_path / "decisions.jsonl"
    log = DecisionLog(path)
    ingest(docs_dir, persist_dir=db, log=log)
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert {"index", "prompt", "checklist"} <= {e["stage"] for e in lines}
    assert all(e["reason"] for e in lines)
    assert any(e["decision"] == "exclude" and "front matter" in e["reason"] for e in lines)
    assert any(e["stage"] == "prompt" and e["decision"] == "keep_out_of_index" for e in lines)


def test_short_chunks_dropped_and_logged(docs_dir, db):
    log = DecisionLog(None)
    r = ingest(docs_dir, strategy="sentence", size=400, persist_dir=db, log=log, min_chars=150)
    assert r.dropped_short > 0 and log.by_decision("drop")


def test_checklist_blocks_bad_index(docs_dir, db):
    with pytest.raises(ChecklistFailed):
        ingest(docs_dir, strategy="paragraph", size=1, persist_dir=db, min_chars=1)  # oversized paras


def test_answer_has_verifiable_source_spans(docs_dir, db):
    ingest(docs_dir, persist_dir=db)
    docs = {d.doc_id: d for d in load_documents(docs_dir)}
    ans = answer_question("What is the daily meal allowance when travelling?", persist_dir=db)
    assert not ans.abstained and "70 dollars" in ans.text
    assert ans.sources
    for s in ans.sources:
        assert s.doc_id == "expense_policy"
        assert docs[s.doc_id].text[s.start:s.end] == s.quote


def test_abstains_on_out_of_scope_question(docs_dir, db):
    ingest(docs_dir, persist_dir=db)
    ans = answer_question("What is the capital of France?", persist_dir=db)
    assert ans.abstained and ans.sources == []


def test_prompt_contains_citations_and_instructions(docs_dir, db):
    ingest(docs_dir, persist_dir=db)
    hits = retrieve("hotel limit per night", persist_dir=db, k=2)
    p = build_prompt("hotel limit per night", hits)
    assert "ONLY the context" in p and "[1]" in p and hits[0].doc_id in p


def test_reingest_replaces_collection_not_duplicates(docs_dir, db):
    a = ingest(docs_dir, persist_dir=db)
    b = ingest(docs_dir, persist_dir=db)
    assert a.n_chunks == b.n_chunks
    assert len(retrieve("remote", persist_dir=db, k=50)) == b.n_chunks


OFF_TOPIC = ["What is the capital of France?", "How do I bake a chocolate cake?",
             "What is the price of bitcoin?", "How tall is Mount Everest?",
             "what is the meaning of life", "What is the weather like today?"]


@pytest.mark.parametrize("emb", ["hash-word", "hash-char"])
def test_off_topic_questions_abstain_for_every_embedder(docs_dir, db, emb):
    ingest(docs_dir, embedder=emb, persist_dir=db)
    for q in OFF_TOPIC:
        assert answer_question(q, embedder=emb, persist_dir=db).abstained, q


@pytest.mark.parametrize("emb", ["hash-word", "hash-char"])
def test_in_scope_questions_never_abstain(docs_dir, eval_path, db, emb):
    from rag.evaluation import load_eval_set
    ingest(docs_dir, embedder=emb, persist_dir=db)
    for item in load_eval_set(eval_path):
        assert not answer_question(item["question"], embedder=emb, persist_dir=db).abstained, item["id"]


def test_cited_quotes_are_whole_sentences_even_with_tiny_chunks(docs_dir, db):
    """Chunks cut mid-sentence must not leak fragments into the answer."""
    ingest(docs_dir, strategy="fixed", size=120, overlap=20, embedder="hash-char", persist_dir=db)
    docs = {d.doc_id: d for d in load_documents(docs_dir)}
    for q in ["How long is the probation period?", "What is the daily meal allowance when travelling?",
              "When must a lost laptop be reported?"]:
        ans = answer_question(q, strategy="fixed", size=120, overlap=20, embedder="hash-char",
                              persist_dir=db, docs_dir=docs_dir)
        assert not ans.abstained
        for s in ans.sources:
            assert docs[s.doc_id].text[s.start:s.end] == s.quote
            assert s.quote[0].isupper() and s.quote[-1] in ".!?", s.quote

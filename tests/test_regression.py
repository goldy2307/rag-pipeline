"""Retrieval-quality regression checks. Thresholds sit just under the numbers in
eval/results.md, so a change that makes retrieval worse fails the build.
Raise them when you improve the pipeline; never lower them silently."""
import pytest

from rag.evaluation import evaluate, load_eval_set
from rag.ingest import ingest

# (embedder, strategy, size, overlap, min recall@k, min MRR, min span accuracy)
BASELINES = [
    ("hash-char", "fixed", 400, 60, 0.95, 0.90, 0.80),
    ("hash-char", "sentence", 400, 0, 0.95, 0.90, 0.85),
    ("hash-word", "fixed", 800, 100, 0.95, 0.85, 0.65),
]


@pytest.mark.parametrize("emb,strategy,size,overlap,min_recall,min_mrr,min_span", BASELINES)
def test_retrieval_quality_does_not_regress(emb, strategy, size, overlap, min_recall,
                                            min_mrr, min_span, docs_dir, eval_path, db):
    ingest(docs_dir, strategy=strategy, size=size, overlap=overlap, embedder=emb, persist_dir=db)
    m = evaluate(load_eval_set(eval_path), strategy=strategy, size=size, overlap=overlap,
                 embedder=emb, persist_dir=db, docs_dir=docs_dir)
    assert m["recall_at_k"] >= min_recall, m["failures"]
    assert m["mrr"] >= min_mrr
    assert m["span_accuracy"] >= min_span


def test_eval_set_is_well_formed(eval_path, docs_dir):
    from rag.loaders import load_documents
    docs = {d.doc_id: d.text.lower() for d in load_documents(docs_dir)}
    items = load_eval_set(eval_path)
    assert len(items) >= 10 and len({i["id"] for i in items}) == len(items)
    for i in items:      # every eval fact must really exist in its source doc
        assert i["must_contain"].lower() in docs[i["doc_id"]], i["id"]

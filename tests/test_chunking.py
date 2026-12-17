import pytest

from rag.chunking import chunk_document
from rag.loaders import Document, load_documents, parse_front_matter

BODY = ("First sentence is here. Second sentence follows it.\n\n"
        + "A new paragraph starts now. It has two sentences. " * 6)
TEXT = "---\ntitle: T\n---\n" + BODY


def make_doc(text=TEXT):
    meta, start = parse_front_matter(text)
    return Document("d", text, start, meta)


@pytest.mark.parametrize("strategy", ["fixed", "sentence", "paragraph"])
def test_spans_reproduce_original_text(strategy):
    doc = make_doc()
    chunks = chunk_document(doc, strategy, size=120, overlap=20)
    assert chunks
    for c in chunks:
        assert doc.text[c.start:c.end] == c.text


def test_front_matter_excluded_from_chunks():
    doc = make_doc()
    assert doc.body_start > 0
    for c in chunk_document(doc, "fixed", size=100, overlap=10):
        assert "title: T" not in c.text and c.start >= doc.body_start


def test_fixed_chunks_overlap_and_cover_body():
    doc = make_doc()
    chunks = chunk_document(doc, "fixed", size=100, overlap=30)
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:]))   # overlapping windows
    assert chunks[0].start == doc.body_start and chunks[-1].end == len(doc.text.rstrip())


def test_smaller_size_gives_more_chunks():
    doc = make_doc()
    assert len(chunk_document(doc, "fixed", 80, 10)) > len(chunk_document(doc, "fixed", 300, 10))


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_document(make_doc(), "fixed", size=50, overlap=50)


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        chunk_document(make_doc(), "magic")


def test_loader_reads_sample_docs(docs_dir):
    docs = load_documents(docs_dir)
    assert len(docs) == 5
    assert all(d.meta["title"] and d.body_start > 0 for d in docs)

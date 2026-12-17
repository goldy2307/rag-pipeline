import pytest

from rag.checklist import ChecklistFailed, assert_passed, run_checklist
from rag.chunking import Chunk
from rag.loaders import Document

DOC = Document("d", "hello world this is a test document body", 0, {"title": "D"})


def result(chunks, **kw):
    return {r.name: r for r in run_checklist([DOC], chunks, size=kw.get("size", 400),
                                             min_chars=kw.get("min_chars", 5))}


def test_good_chunks_pass():
    r = run_checklist([DOC], [Chunk("d", 0, "hello world", 0, 11)], size=400, min_chars=5)
    assert all(x.passed for x in r)
    assert_passed(r)


def test_wrong_span_is_caught():
    assert not result([Chunk("d", 0, "hello world", 1, 12)])["spans_match_source"].passed


def test_duplicates_are_caught():
    c = Chunk("d", 0, "hello", 0, 5)
    assert not result([c, Chunk("d", 1, "hello", 0, 5)])["no_duplicates"].passed


def test_oversized_chunk_is_caught():
    assert not result([Chunk("d", 0, DOC.text, 0, len(DOC.text))], size=10)["chunk_size_bounded"].passed


def test_unindexed_document_is_caught():
    assert not result([])["every_doc_indexed"].passed


def test_assert_passed_raises_on_failure():
    with pytest.raises(ChecklistFailed):
        assert_passed(run_checklist([DOC], [], size=400, min_chars=5))

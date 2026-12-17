from pathlib import Path

import pytest

from rag.chunking import chunk_document
from rag.loaders import Document, parse_file
from rag.service import MAX_FILES, Config, RagService
from tests.conftest import make_pdf

PETS = ("Our office allows dogs on Fridays. Dogs must be vaccinated and kept on a leash "
        "in shared areas. Cats are not permitted in the building.")
CARS = ("Company cars may be booked for up to five days. Drivers must refuel before returning "
        "the car and report any damage within 24 hours.")


@pytest.fixture
def svc(tmp_path):
    return RagService(str(tmp_path / "docs"), str(tmp_path / "chroma"))


def test_txt_and_md_upload_answer_cites_the_uploaded_file(svc):
    r = svc.replace_documents({"pets.txt": PETS.encode(), "cars.md": CARS.encode()})
    assert r["accepted"] == ["pets.txt", "cars.md"] and r["rejected"] == []
    res = svc.ask("When are dogs allowed in the office?", Config("hash-char"))
    assert not res["abstained"] and "Fridays" in res["answer"]
    s = res["sources"][0]
    assert s["filename"] == "pets.txt" and s["page"] is None
    assert svc._docs[s["doc_id"]].text[s["start"]:s["end"]] == s["quote"]


def test_pdf_upload_gives_page_numbers(svc):
    pdf = make_pdf([PETS, CARS])
    assert svc.replace_documents({"policies.pdf": pdf})["accepted"] == ["policies.pdf"]
    res = svc.ask("How long can company cars be booked?", Config("hash-char"))
    s = res["sources"][0]
    assert "five days" in res["answer"] and s["filename"] == "policies.pdf" and s["page"] == 2
    res = svc.ask("Are cats permitted in the building?", Config("hash-char"))
    assert res["sources"][0]["page"] == 1


def test_reupload_replaces_old_documents(svc):
    svc.replace_documents({"pets.txt": PETS.encode()})
    assert not svc.ask("When are dogs allowed?", Config("hash-char"))["abstained"]
    svc.replace_documents({"cars.txt": CARS.encode()})
    assert svc.ask("When are dogs allowed?", Config("hash-char"))["abstained"]   # old doc is gone
    assert [d["filename"] for d in svc.documents()] == ["cars.txt"]


def test_two_sessions_are_isolated(tmp_path):
    a = RagService(str(tmp_path / "a" / "docs"), str(tmp_path / "a" / "db"))
    b = RagService(str(tmp_path / "b" / "docs"), str(tmp_path / "b" / "db"))
    a.replace_documents({"pets.txt": PETS.encode()})
    b.replace_documents({"cars.txt": CARS.encode()})
    assert "Fridays" in a.ask("When are dogs allowed?", Config("hash-char"))["answer"]
    assert b.ask("When are dogs allowed?", Config("hash-char"))["abstained"]


@pytest.mark.parametrize("name,data,reason", [
    ("virus.exe", b"MZ" + b"x" * 100, "unsupported"),
    ("empty.txt", b"hi", "no readable text"),
    ("broken.pdf", b"%PDF-1.4 not really a pdf at all", "could not read PDF"),
    ("huge.txt", b"a" * (5 * 1024 * 1024 + 1), "larger than"),
    ("blank.pdf", make_pdf([""]), "no readable text"),
])
def test_bad_files_are_rejected_with_a_reason_and_do_not_block_good_ones(svc, name, data, reason):
    r = svc.replace_documents({name: data, "pets.txt": PETS.encode()})
    assert r["accepted"] == ["pets.txt"]
    assert reason in r["rejected"][0]["reason"] and r["rejected"][0]["name"] == name


def test_path_traversal_filename_cannot_escape_docs_folder(svc, tmp_path):
    svc.replace_documents({"../../evil.txt": PETS.encode(), "..\\..\\evil2.txt": CARS.encode()})
    inside = {p.name for p in Path(svc.docs_dir).iterdir()}
    assert inside == {"evil.txt", "evil2.txt"}
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path.parent / "evil.txt").exists()


def test_file_count_limit(svc):
    files = {f"d{i}.txt": (PETS + f" Extra sentence number {i} for uniqueness.").encode()
             for i in range(MAX_FILES + 2)}
    r = svc.replace_documents(files)
    assert len(r["accepted"]) == MAX_FILES and len(r["rejected"]) == 2


def test_duplicate_stems_get_distinct_doc_ids(svc):
    svc.replace_documents({"notes.txt": PETS.encode(), "notes.md": CARS.encode()})
    ids = [d["doc_id"] for d in svc.documents()]
    assert len(ids) == len(set(ids)) == 2


def test_asking_with_no_documents_is_a_clear_error(svc):
    with pytest.raises(ValueError, match="upload"):
        svc.ask("anything?", Config())


def test_clear_documents(svc):
    svc.replace_documents({"pets.txt": PETS.encode()})
    svc.clear_documents()
    assert svc.documents() == [] and list(Path(svc.docs_dir).iterdir()) == []


def test_windows_line_endings_and_front_matter(svc):
    text = "---\r\ntitle: Dog Rules\r\n---\r\n" + PETS.replace(". ", ".\r\n")
    doc = parse_file("rules.md", text.encode())
    assert "\r" not in doc.text and doc.meta["title"] == "Dog Rules" and doc.body_start > 0


def test_large_document_is_indexed_in_batches(svc):
    big = " ".join(f"Sentence number {i} talks about topic {i % 7} in some detail." for i in range(7000))
    assert svc.replace_documents({"big.txt": big.encode()})["accepted"] == ["big.txt"]
    res = svc.ask("What does sentence number 4321 talk about?",
                  Config("hash-word", "fixed", size=50, overlap=0))     # 7k chunks > Chroma max batch of 5461
    assert not res["abstained"]


def test_pdf_hard_wrapped_lines_are_rejoined_into_sentences():
    pdf = make_pdf(["The quick brown fox jumps over the lazy dog. Pack my box with five dozen jugs."])
    doc = parse_file("fox.pdf", pdf)
    assert "lazy dog." in doc.text and doc.page_of(0) == 1


@pytest.mark.parametrize("strategy", ["sentence", "paragraph"])
def test_oversized_sentence_or_paragraph_is_split_to_respect_size(strategy):
    text = "word " * 400 + "end."              # one 2000-char sentence/paragraph
    doc = Document("d", text, 0, {"title": "T"})
    chunks = chunk_document(doc, strategy, size=200, overlap=0)
    assert len(chunks) > 5 and all(len(c.text) <= 215 for c in chunks)
    assert all(doc.text[c.start:c.end] == c.text for c in chunks)


def test_pdf_headings_stay_separate_from_the_following_sentence():
    from rag.loaders import _unwrap
    raw = ("Company Car Policy\nCompany cars may be booked for a maximum of five\nconsecutive days. "
           "Drivers must refuel the\ncar before returning it.")
    out = _unwrap(raw)
    assert out.startswith("Company Car Policy\n\nCompany cars")
    assert "five consecutive days." in out and "refuel the car" in out     # wrapped lines still joined


def test_headings_are_never_quoted_as_answers(svc):
    doc = ("Company Car Policy\n\nCompany cars may be booked for a maximum of five consecutive days. "
           "Drivers must refuel the car before returning it.\n\n## Fines\n\nFines are paid by the driver.")
    svc.replace_documents({"cars.md": doc.encode()})
    res = svc.ask("How many days can a company car be booked?", Config("hash-char"))
    assert res["answer"].startswith("Company cars may be booked")
    assert all(not s["quote"].startswith(("Company Car Policy", "##")) for s in res["sources"])

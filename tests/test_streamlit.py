import pathlib

import pytest
from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def at(tmp_path, docs_dir, monkeypatch):
    monkeypatch.setenv("RAG_DOCS", docs_dir)
    monkeypatch.setenv("RAG_DB", str(tmp_path / "chroma"))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Sample documents").run()     # default view is "My uploaded documents"
    assert not app.exception
    return app


def test_page_loads_with_controls(at):
    assert at.title[0].value.endswith("Document Q&A")
    assert len(at.sidebar.selectbox) == 2 and len(at.sidebar.slider) == 3 and at.sidebar.radio


def test_question_shows_answer_and_source(at):
    at.text_input(key="q").set_value("What is the hotel cost limit per night in major cities?").run()
    assert not at.exception
    assert "220 dollars" in at.success[0].value
    assert any("expense_policy.md" in e.label for e in at.expander)


def test_out_of_scope_shows_warning(at):
    at.text_input(key="q").set_value("What is the capital of France?").run()
    assert "couldn't find" in at.warning[0].value


def test_default_view_asks_for_an_upload(tmp_path, docs_dir, monkeypatch):
    monkeypatch.setenv("RAG_DOCS", docs_dir)
    monkeypatch.setenv("RAG_DB", str(tmp_path / "chroma"))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    assert any("Upload one or more" in i.value for i in app.info)
    assert not app.text_input        # no question box until documents exist

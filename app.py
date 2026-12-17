"""Streamlit page.   Run:  streamlit run app.py

Each visitor gets a private, temporary workspace: uploaded files and their search index are
stored in a per-session temp folder and never mixed with anyone else's.
"""
from __future__ import annotations

import html
import tempfile
from pathlib import Path

import streamlit as st

from rag.service import (ALLOWED_EMBEDDERS, MAX_FILE_BYTES, MAX_FILES, STRATEGIES, Config,
                         RagService)

st.set_page_config(page_title="Document Q&A", page_icon="🔎", layout="wide")

SAMPLE, MINE = "Sample documents", "My uploaded documents"


@st.cache_resource
def sample_service() -> RagService:                 # shared, read-only
    svc = RagService()
    svc.ensure_index(Config())
    return svc


def user_service() -> RagService:                   # one per browser session
    if "user_svc" not in st.session_state:
        base = tempfile.mkdtemp(prefix="rag_session_")
        st.session_state.user_svc = RagService(str(Path(base) / "docs"), str(Path(base) / "chroma"))
    return st.session_state.user_svc


# ---------------- sidebar ----------------
with st.sidebar:
    source = st.radio("Documents to search", [MINE, SAMPLE])
    if source == MINE:
        svc = user_service()
        gen = st.session_state.get("up_gen", 0)
        uploads = st.file_uploader(
            "Upload PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True,
            key=f"uploader_{gen}",
            help=f"Up to {MAX_FILES} files, {MAX_FILE_BYTES // 1024 // 1024} MB each. "
                 "Scanned (image-only) PDFs have no text to read.")
        sig = tuple((f.name, f.size) for f in uploads)
        if sig != st.session_state.get("up_sig"):
            with st.spinner("Reading your documents…"):
                st.session_state["up_result"] = svc.replace_documents({f.name: f.getvalue() for f in uploads})
            st.session_state["up_sig"] = sig
        for rej in st.session_state.get("up_result", {}).get("rejected", []):
            st.warning(f"**{rej['name']}** was skipped: {rej['reason']}")
        if svc.documents() and st.button("Clear my documents"):
            svc.clear_documents()
            st.session_state.update(up_gen=gen + 1, up_sig=None, up_result={})
            st.rerun()
        st.caption("Your files are processed on the server and kept in a temporary folder only "
                   "until you clear them or the app restarts. Don't upload sensitive documents to a "
                   "public deployment.")
    else:
        svc = sample_service()

    st.divider()
    st.header("Retrieval settings")
    embedder = st.selectbox("Embedding model", ALLOWED_EMBEDDERS, index=ALLOWED_EMBEDDERS.index("hash-char"),
                            help="hash-char tolerates typos; hash-word matches whole words.")
    strategy = st.selectbox("Chunking strategy", STRATEGIES)
    size = st.slider("Chunk size (chars)", 100, 1200, 400, step=50)
    overlap = st.slider("Overlap (chars)", 0, 200, 60, step=10,
                        disabled=strategy != "fixed", help="Only used by the 'fixed' strategy.")
    k = st.slider("Chunks to retrieve (k)", 1, 8, 4)
    st.divider()
    st.caption("Indexed documents")
    for d in svc.documents():
        pages = f" · {d['pages']} pages" if d["pages"] else ""
        st.write(f"• {d['filename']}{pages}")

cfg = Config(embedder, strategy, size, overlap if strategy == "fixed" else 0, k)

# ---------------- main ----------------
st.title("🔎 Document Q&A")
st.write("Ask a question about your documents. Answers are quoted from the files, with the exact "
         "source location.")

if not svc.documents():
    st.info("👈 Upload one or more PDF, TXT or MD files in the sidebar to get started, "
            "or switch to **Sample documents** to try it right away.")
    st.stop()

if source == SAMPLE:
    examples = ["How many days per week can I work remotely?",
                "What is the hotel cost limit per night in major cities?",
                "How long must a password be?",
                "How fast must on-call acknowledge a Severity 1 page?"]
    for col, ex in zip(st.columns(len(examples)), examples):
        if col.button(ex):
            st.session_state["q"] = ex

question = st.text_input("Your question", key="q", placeholder="Ask something your documents answer…")

if question.strip():
    try:
        with st.spinner("Searching…"):
            res = svc.ask(question, cfg)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    if res["abstained"]:
        st.warning(res["answer"])
    else:
        st.subheader("Answer")
        st.success(res["answer"])
        st.subheader("Sources")
        for i, s in enumerate(res["sources"], 1):
            ctx = svc.context(s["doc_id"], s["start"], s["end"])
            where = f" · page {s['page']}" if s["page"] else ""
            with st.expander(f"[{i}] {s['filename']}{where}  ·  score {s['score']}", expanded=(i == 1)):
                def esc(t):      # escape + keep newlines; stops source "##" from rendering as headings
                    return html.escape(t).replace("\n", "<br>")
                st.markdown(
                    f"<div style='line-height:1.6'>…{esc(ctx['before'])}"
                    f"<mark>{esc(ctx['span'])}</mark>{esc(ctx['after'])}…</div>",
                    unsafe_allow_html=True)
                st.caption(f"`{s['filename']}`{where} · extracted text[{s['start']}:{s['end']}]")

    with st.expander(f"Retrieved chunks ({len(res['retrieved_chunks'])})"):
        for h in res["retrieved_chunks"]:
            st.markdown(f"**{h['title']}** · chars {h['start']}–{h['end']} · similarity {h['score']:.3f}")
            st.text(h["text"])
    with st.expander("Decision log (this session)"):
        if svc.log.entries:
            st.dataframe([{k_: v for k_, v in e.items() if k_ in ("stage", "decision", "reason")}
                          for e in svc.log.entries])
        else:
            st.write("Nothing logged yet — the index for this setting was already built.")

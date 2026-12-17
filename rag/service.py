"""Shared service layer used by both the FastAPI app and the Streamlit page.

It builds an index on demand (first request for a given embedder/chunking config),
then answers questions. Both front ends call exactly this code, so they behave the same.
"""
from __future__ import annotations

import os
import re
import shutil
import threading
from pathlib import Path
from dataclasses import asdict, dataclass

from .decisions import DecisionLog
from .ingest import ingest
from .checklist import ChecklistFailed
from .loaders import SUPPORTED, load_documents, parse_file
from .query import answer_question, retrieve
from .store import collection_name, get_client

ALLOWED_EMBEDDERS = ["hash-word", "hash-char"]
if os.getenv("RAG_ALLOW_ST"):                      # opt-in: neural model, needs sentence-transformers
    ALLOWED_EMBEDDERS.append(os.environ["RAG_ALLOW_ST"])   # e.g. st:all-MiniLM-L6-v2
STRATEGIES = ["fixed", "sentence", "paragraph"]

# limits for user uploads (protect a small public server)
MAX_FILES = 10
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_CHARS = 1_000_000
MIN_DOC_CHARS = 40


def _safe_name(name: str) -> str:
    """Strip any directory part and odd characters so an upload can never escape its folder."""
    n = Path(name.replace("\\", "/")).name
    n = re.sub(r"[^\w.\- ]", "_", n).lstrip(".").strip()
    return n[:100] or "document"


@dataclass(frozen=True)
class Config:
    embedder: str = "hash-char"
    strategy: str = "fixed"
    size: int = 400
    overlap: int = 60
    k: int = 4

    def validate(self) -> None:
        if self.embedder not in ALLOWED_EMBEDDERS:
            raise ValueError(f"embedder must be one of {ALLOWED_EMBEDDERS}")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if not 50 <= self.size <= 4000:
            raise ValueError("size must be between 50 and 4000")
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be >= 0 and smaller than size")
        if not 1 <= self.k <= 10:
            raise ValueError("k must be between 1 and 10")


class RagService:
    def __init__(self, docs_dir: str | None = None, db_dir: str | None = None,
                 log_path: str | None = None):
        self.docs_dir = docs_dir or os.getenv("RAG_DOCS", "data/docs")
        self.db_dir = db_dir or os.getenv("RAG_DB", "chroma_db")
        self.log = DecisionLog(log_path if log_path is not None else None)
        self._lock = threading.Lock()
        Path(self.docs_dir).mkdir(parents=True, exist_ok=True)
        self._docs = {d.doc_id: d for d in load_documents(self.docs_dir)}

    # ---- index management -------------------------------------------------
    def _has_index(self, cfg: Config) -> bool:
        name = collection_name(cfg.embedder, cfg.strategy, cfg.size, cfg.overlap)
        try:
            return get_client(self.db_dir).get_collection(name).count() > 0
        except Exception:
            return False

    def ensure_index(self, cfg: Config) -> None:
        cfg.validate()
        if not self._docs:
            raise ValueError("no documents loaded; upload some first")
        with self._lock:                      # one builder at a time; others wait, then reuse
            if not self._has_index(cfg):
                try:
                    ingest(self.docs_dir, strategy=cfg.strategy, size=cfg.size, overlap=cfg.overlap,
                           embedder=cfg.embedder, persist_dir=self.db_dir, log=self.log)
                except ChecklistFailed as e:
                    raise ValueError(f"these documents failed the review checklist with this "
                                     f"setting ({e}); try the 'fixed' strategy") from e

    def reset_indexes(self) -> None:
        client = get_client(self.db_dir)
        for c in client.list_collections():
            client.delete_collection(getattr(c, "name", c))

    # ---- user uploads ------------------------------------------------------
    def replace_documents(self, files: dict[str, bytes]) -> dict:
        """Replace this service's documents with `files` ({filename: bytes}).
        Returns {"accepted": [names], "rejected": [{"name", "reason"}]}. Bad files are skipped,
        never fatal, so one broken PDF doesn't block the others."""
        accepted, rejected, keep, total, used = [], [], [], 0, set()
        for name, data in files.items():
            safe = _safe_name(name)
            if safe in used:                              # two uploads with the same name
                safe = f"{len(used)}_{safe}"
            reason = None
            if len(keep) >= MAX_FILES:
                reason = f"limit of {MAX_FILES} files per session"
            elif Path(safe).suffix.lower() not in SUPPORTED:
                reason = "unsupported file type; use PDF, TXT or MD"
            elif len(data) > MAX_FILE_BYTES:
                reason = f"file larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
            else:
                try:
                    doc = parse_file(safe, data)
                except ValueError as e:
                    reason = str(e)
                else:
                    if len(doc.text.strip()) < MIN_DOC_CHARS:
                        reason = "no readable text (scanned/image-only PDF or empty file)"
                    elif total + len(doc.text) > MAX_TOTAL_CHARS:
                        reason = "total text limit reached (about 1 million characters)"
                    else:
                        total += len(doc.text)
            if reason:
                rejected.append({"name": name, "reason": reason})
            else:
                used.add(safe)
                keep.append((safe, data))
                accepted.append(name)
        with self._lock:
            shutil.rmtree(self.docs_dir, ignore_errors=True)
            Path(self.docs_dir).mkdir(parents=True, exist_ok=True)
            for safe, data in keep:
                (Path(self.docs_dir) / safe).write_bytes(data)
            self._docs = {d.doc_id: d for d in load_documents(self.docs_dir)}
            self.reset_indexes()
            self.log.record("upload", "replace_documents", "user supplied documents replace the "
                            "previous set; all indexes dropped and rebuilt on demand",
                            accepted=len(accepted), rejected=len(rejected))
        return {"accepted": accepted, "rejected": rejected}

    def clear_documents(self) -> None:
        self.replace_documents({})

    # ---- queries -----------------------------------------------------------
    def documents(self) -> list[dict]:
        return [{"doc_id": d.doc_id, "title": d.meta["title"], "filename": d.filename or d.doc_id,
                 "chars": len(d.text), "pages": len({p[1] for p in d.pages}) or None}
                for d in self._docs.values()]

    def ask(self, question: str, cfg: Config | None = None) -> dict:
        cfg = cfg or Config()
        if not question.strip():
            raise ValueError("question must not be empty")
        self.ensure_index(cfg)
        kw = dict(strategy=cfg.strategy, size=cfg.size, overlap=cfg.overlap,
                  embedder=cfg.embedder, persist_dir=self.db_dir)
        ans = answer_question(question, k=cfg.k, log=self.log, docs=self._docs, **kw)
        hits = retrieve(question, k=cfg.k, **kw)
        return {
            "question": question,
            "answer": ans.text,
            "abstained": ans.abstained,
            "sources": [{**asdict(s), "filename": self._docs[s.doc_id].filename or s.doc_id,
                         "page": self._docs[s.doc_id].page_of(s.start)} for s in ans.sources],
            "retrieved_chunks": [asdict(h) for h in hits],
            "config": asdict(cfg),
        }

    def context(self, doc_id: str, start: int, end: int, pad: int = 160) -> dict:
        """Surrounding text for a cited span, split so a UI can highlight the middle."""
        text = self._docs[doc_id].text
        a, b = max(0, start - pad), min(len(text), end + pad)
        return {"before": text[a:start], "span": text[start:end], "after": text[end:b]}

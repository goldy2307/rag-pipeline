"""Load documents (.md, .txt, .pdf) and separate optional front matter from the body.

Chunk spans are always offsets into `Document.text` (the text we extracted), so a citation can be
verified with `text[start:end]`. For PDFs, `pages` maps offsets back to page numbers.
"""
from __future__ import annotations

import io
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}
_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


@dataclass
class Document:
    doc_id: str
    text: str                    # full extracted text
    body_start: int = 0          # offset where indexable body begins (after front matter)
    meta: dict = field(default_factory=dict)
    filename: str = ""
    pages: list[tuple[int, int]] = field(default_factory=list)   # (start_offset, page_number)

    @property
    def body(self) -> str:
        return self.text[self.body_start:]

    def page_of(self, offset: int) -> int | None:
        if not self.pages:
            return None
        i = bisect_right([p[0] for p in self.pages], offset) - 1
        return self.pages[max(i, 0)][1]


def parse_front_matter(text: str) -> tuple[dict, int]:
    m = _FRONT.match(text)
    if not m:
        return {}, 0
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.end()


def _unwrap(t: str) -> str:
    """PDF text comes hard-wrapped at line ends; join lines so sentences stay intact."""
    t = t.replace("\r\n", "\n")
    t = re.sub(r"-\n(?=[a-z])", "", t)              # de-hyphenate "exam-\nple"
    # a short line with no closing punctuation followed by a capitalised line is a heading:
    # keep it as its own paragraph so it doesn't get glued onto the next sentence
    t = re.sub(r"(?m)^([^\n]{1,50}[^\s.,;:!?-])\n(?=[A-Z0-9])", r"\1\n\n", t)
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)          # single newline -> space
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _extract_pdf(data: bytes) -> tuple[str, list[tuple[int, int]]]:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("PDF is password-protected")
        page_texts = [(p.extract_text() or "") for p in reader.pages]
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"could not read PDF ({type(e).__name__})") from e
    text, pages = "", []
    for no, raw in enumerate(page_texts, 1):
        t = _unwrap(raw)
        if not t:
            continue
        if text:
            text += "\n\n"
        pages.append((len(text), no))
        text += t
    return text, pages


def parse_file(name: str, data: bytes, doc_id: str | None = None) -> Document:
    """Turn raw file bytes into a Document. Raises ValueError with a user-readable reason."""
    ext = Path(name).suffix.lower()
    stem = Path(name).stem
    if ext in (".md", ".txt"):
        text = data.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        meta, body_start = parse_front_matter(text)
        pages = []
    elif ext == ".pdf":
        text, pages = _extract_pdf(data)
        meta, body_start = {}, 0
    else:
        raise ValueError(f"unsupported file type {ext or '(none)'}; use PDF, TXT or MD")
    meta.setdefault("title", re.sub(r"[_-]+", " ", stem).strip().title() or name)
    return Document(doc_id or stem, text, body_start, meta, filename=name, pages=pages)


def load_documents(directory: str | Path) -> list[Document]:
    docs, seen = [], set()
    for path in sorted(Path(directory).glob("**/*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        doc_id = path.stem if path.stem not in seen else f"{path.stem}_{path.suffix.lstrip('.')}"
        seen.add(doc_id)
        docs.append(parse_file(path.name, path.read_bytes(), doc_id))
    return docs

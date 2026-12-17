"""Chunking strategies. Every chunk carries (start, end) offsets into the original text.

Strategies (the knobs for chunk-size experiments):
  fixed     - sliding window of `size` chars with `overlap`, snapped to word boundaries
  sentence  - pack whole sentences until `size` chars is reached
  paragraph - split on blank lines, merge small paragraphs up to `size`
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str
    start: int      # offset in ORIGINAL document text
    end: int


def _snap_start(text: str, pos: int) -> int:
    while pos < len(text) and pos > 0 and not text[pos - 1].isspace():
        pos += 1
    return pos


def _snap_end(text: str, pos: int) -> int:
    while pos < len(text) and not text[pos].isspace():
        pos += 1
    return pos


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _spans_fixed(body: str, size: int, overlap: int) -> list[tuple[int, int]]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    spans, pos = [], 0
    while pos < len(body):
        end = _snap_end(body, min(pos + size, len(body)))
        spans.append((pos, end))
        if end >= len(body):
            break
        pos = _snap_start(body, max(end - overlap, pos + 1))
    return spans


_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _sentence_spans(body: str) -> list[tuple[int, int]]:
    spans, last = [], 0
    for m in _SENT.finditer(body):
        spans.append((last, m.start()))
        last = m.end()
    spans.append((last, len(body)))
    return [(s, e) for s, e in spans if e > s]


def _pack(units: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    out, cur = [], None
    for s, e in units:
        if cur is None:
            cur = [s, e]
        elif e - cur[0] <= size:
            cur[1] = e
        else:
            out.append(tuple(cur))
            cur = [s, e]
    if cur:
        out.append(tuple(cur))
    return out


def _split_long(units: list[tuple[int, int]], body: str, size: int) -> list[tuple[int, int]]:
    """A single sentence/paragraph longer than `size` is cut into fixed windows."""
    out = []
    for s, e in units:
        if e - s <= size:
            out.append((s, e))
        else:
            out.extend((s + a, s + b) for a, b in _spans_fixed(body[s:e], size, 0))
    return out


def _spans_paragraph(body: str, size: int) -> list[tuple[int, int]]:
    units, last = [], 0
    for m in re.finditer(r"\n\s*\n", body):
        units.append((last, m.start()))
        last = m.end()
    units.append((last, len(body)))
    return _pack(_split_long([(s, e) for s, e in units if e > s], body, size), size)


def chunk_document(doc, strategy: str = "fixed", size: int = 400, overlap: int = 60) -> list[Chunk]:
    body, off = doc.body, doc.body_start
    if strategy == "fixed":
        spans = _spans_fixed(body, size, overlap)
    elif strategy == "sentence":
        spans = _pack(_split_long(_sentence_spans(body), body, size), size)
    elif strategy == "paragraph":
        spans = _spans_paragraph(body, size)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    chunks = []
    for s, e in spans:
        s, e = _trim(body, s, e)
        if e > s:
            chunks.append(Chunk(doc.doc_id, len(chunks), body[s:e], s + off, e + off))
    return chunks

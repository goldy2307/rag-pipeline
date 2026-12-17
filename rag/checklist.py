"""Fixed review checklist run on every ingestion. Each check returns (passed, detail).

A failing check blocks the index from being used (ingest raises ChecklistFailed),
so bad chunking can't silently reach retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass


class ChecklistFailed(Exception):
    pass


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


def run_checklist(docs, chunks, *, size: int, min_chars: int) -> list[CheckResult]:
    by_id = {d.doc_id: d for d in docs}
    results = []

    # 1. every chunk's span must reproduce its text from the original document
    bad = [c for c in chunks if by_id[c.doc_id].text[c.start:c.end] != c.text]
    results.append(CheckResult("spans_match_source", not bad,
                               f"{len(bad)} chunk(s) whose span does not match source"))
    # 2. no empty / whitespace-only chunks
    empty = [c for c in chunks if not c.text.strip()]
    results.append(CheckResult("no_empty_chunks", not empty, f"{len(empty)} empty chunk(s)"))
    # 3. no chunk wildly bigger than target (allow one word of slack + paragraph merge limit)
    big = [c for c in chunks if len(c.text) > size * 2]
    results.append(CheckResult("chunk_size_bounded", not big,
                               f"{len(big)} chunk(s) over 2x target size {size}"))
    # 4. chunks under the minimum should have been dropped before indexing
    small = [c for c in chunks if len(c.text) < min_chars]
    results.append(CheckResult("min_length_enforced", not small,
                               f"{len(small)} chunk(s) under {min_chars} chars"))
    # 5. no duplicate chunk text in the index
    seen, dup = set(), 0
    for c in chunks:
        dup += c.text in seen
        seen.add(c.text)
    results.append(CheckResult("no_duplicates", dup == 0, f"{dup} duplicate chunk(s)"))
    # 6. every document contributed at least one chunk
    missing = [d.doc_id for d in docs if not any(c.doc_id == d.doc_id for c in chunks)]
    results.append(CheckResult("every_doc_indexed", not missing, f"missing docs: {missing}"))
    return results


def assert_passed(results: list[CheckResult]) -> None:
    failed = [r for r in results if not r.passed]
    if failed:
        raise ChecklistFailed("; ".join(f"{r.name}: {r.detail}" for r in failed))

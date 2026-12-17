"""Retrieval-quality evaluation and the chunk-size x embedder experiment grid.

An eval entry: {"id", "question", "doc_id", "must_contain"}.
A retrieved chunk is *relevant* when it comes from `doc_id` AND contains `must_contain`.
Metrics: recall@k and MRR. `span_accuracy` checks the final answer's cited span.
"""
from __future__ import annotations

import json
from pathlib import Path

from .ingest import ingest
from .loaders import load_documents
from .query import answer_question, retrieve


def load_eval_set(path="eval/eval_set.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(eval_set, *, k=4, strategy, size, overlap, embedder, persist_dir,
             docs_dir="data/docs") -> dict:
    docs = {d.doc_id: d for d in load_documents(docs_dir)}
    hits_at_k, rr, span_ok, failures = 0, 0.0, 0, []
    for item in eval_set:
        hits = retrieve(item["question"], k=k, strategy=strategy, size=size, overlap=overlap,
                        embedder=embedder, persist_dir=persist_dir)
        rank = next((i for i, h in enumerate(hits, 1)
                     if h.doc_id == item["doc_id"] and item["must_contain"].lower() in h.text.lower()),
                    None)
        hits_at_k += rank is not None
        rr += 1 / rank if rank else 0.0
        if rank is None:
            failures.append(item["id"])
        ans = answer_question(item["question"], k=k, strategy=strategy, size=size, overlap=overlap,
                              embedder=embedder, persist_dir=persist_dir, docs_dir=docs_dir)
        # grounding: every cited span must reproduce its quote from the source file,
        # and the answer must contain the expected fact
        grounded = all(docs[s.doc_id].text[s.start:s.end] == s.quote for s in ans.sources)
        span_ok += bool(grounded and item["must_contain"].lower() in ans.text.lower())
    n = len(eval_set)
    return {"embedder": embedder, "strategy": strategy, "size": size, "overlap": overlap,
            "k": k, "recall_at_k": round(hits_at_k / n, 3), "mrr": round(rr / n, 3),
            "span_accuracy": round(span_ok / n, 3), "failures": failures}


GRID = {
    "embedders": ["hash-word", "hash-char"],
    "configs": [("fixed", 200, 30), ("fixed", 400, 60), ("fixed", 800, 100),
                ("sentence", 400, 0), ("paragraph", 400, 0)],
}


def run_experiments(eval_set, docs_dir="data/docs", persist_dir="chroma_db", log=None,
                    embedders=None, configs=None, k=4) -> list[dict]:
    rows = []
    for emb in embedders or GRID["embedders"]:
        for strategy, size, overlap in configs or GRID["configs"]:
            ingest(docs_dir, strategy=strategy, size=size, overlap=overlap, embedder=emb,
                   persist_dir=persist_dir, log=log)
            rows.append(evaluate(eval_set, k=k, strategy=strategy, size=size, overlap=overlap,
                                 embedder=emb, persist_dir=persist_dir, docs_dir=docs_dir))
    return rows


def write_report(rows, out_dir="eval") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    lines = ["| embedder | strategy | size | overlap | recall@k | MRR | span acc. | failed ids |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (-r["mrr"], -r["recall_at_k"])):
        lines.append(f"| {r['embedder']} | {r['strategy']} | {r['size']} | {r['overlap']} | "
                     f"{r['recall_at_k']} | {r['mrr']} | {r['span_accuracy']} | "
                     f"{', '.join(r['failures']) or '-'} |")
    best = max(rows, key=lambda r: (r["mrr"], r["recall_at_k"]))
    summary = (f"# Experiment results\n\nBest by MRR: **{best['embedder']} / {best['strategy']} "
               f"size={best['size']} overlap={best['overlap']}** (recall@k={best['recall_at_k']}, "
               f"MRR={best['mrr']}).\n\n")
    (out / "results.md").write_text(summary + "\n".join(lines) + "\n")

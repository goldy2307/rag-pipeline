"""CLI: build the index.  `python ingest.py`  or  `python ingest.py --experiment`."""
import argparse

from rag.decisions import DecisionLog
from rag.evaluation import load_eval_set, run_experiments, write_report
from rag.ingest import ingest

DEFAULTS = {"strategy": "fixed", "size": 400, "overlap": 60, "embedder": "hash-word"}


def main():
    p = argparse.ArgumentParser(description="Ingest documents into Chroma")
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--db", default="chroma_db")
    p.add_argument("--strategy", default=DEFAULTS["strategy"], choices=["fixed", "sentence", "paragraph"])
    p.add_argument("--size", type=int, default=DEFAULTS["size"])
    p.add_argument("--overlap", type=int, default=DEFAULTS["overlap"])
    p.add_argument("--embedder", default=DEFAULTS["embedder"],
                   help="hash-word | hash-char | st:<sentence-transformers model>")
    p.add_argument("--experiment", action="store_true",
                   help="run chunk-size x embedder grid and write eval/results.md")
    a = p.parse_args()
    log = DecisionLog("logs/decisions.jsonl")

    if a.experiment:
        rows = run_experiments(load_eval_set(), a.docs, a.db, log)
        write_report(rows)
        print(open("eval/results.md").read())
        return
    r = ingest(a.docs, strategy=a.strategy, size=a.size, overlap=a.overlap,
               embedder=a.embedder, persist_dir=a.db, log=log)
    print(f"Indexed {r.n_chunks} chunks from {r.n_docs} docs into '{r.collection}' "
          f"(dropped: {r.dropped_short} short, {r.dropped_duplicate} duplicate)")
    for c in r.checklist:
        print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}")


if __name__ == "__main__":
    main()

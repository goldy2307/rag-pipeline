"""CLI: ask a question.  `python query.py "how many days can I work remotely?"`"""
import argparse

from ingest import DEFAULTS
from rag.decisions import DecisionLog
from rag.query import answer_question


def main():
    p = argparse.ArgumentParser(description="Query the document index")
    p.add_argument("question")
    p.add_argument("--db", default="chroma_db")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--strategy", default=DEFAULTS["strategy"])
    p.add_argument("--size", type=int, default=DEFAULTS["size"])
    p.add_argument("--overlap", type=int, default=DEFAULTS["overlap"])
    p.add_argument("--embedder", default=DEFAULTS["embedder"])
    a = p.parse_args()
    ans = answer_question(a.question, k=a.k, strategy=a.strategy, size=a.size,
                          overlap=a.overlap, embedder=a.embedder, persist_dir=a.db,
                          log=DecisionLog("logs/decisions.jsonl"))
    print(f"\nAnswer: {ans.text}\n")
    for i, s in enumerate(ans.sources, 1):
        print(f"  [{i}] {s.doc_id}.md  chars {s.start}-{s.end}  (score {s.score})")
        print(f"      \"{s.quote}\"")


if __name__ == "__main__":
    main()

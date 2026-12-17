"""Chroma vector store wrapper. We always pass our own embeddings, so Chroma never
downloads a model. One collection per (embedder, chunking config) so experiments
can live side by side in the same database."""
from __future__ import annotations

import re

import chromadb

DEFAULT_DB = "chroma_db"


def collection_name(embedder: str, strategy: str, size: int, overlap: int) -> str:
    raw = f"{embedder}-{strategy}-{size}-{overlap}"
    return re.sub(r"[^a-zA-Z0-9_-]", "_", raw)[:60]


def get_client(persist_dir: str | None = DEFAULT_DB):
    return chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()


def reset_collection(client, name: str):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    return client.create_collection(name, metadata={"hnsw:space": "cosine"})


def add_chunks(collection, chunks, embeddings, docs_by_id, batch: int = 500) -> None:
    for i in range(0, len(chunks), batch):      # Chroma caps the size of a single add()
        part = chunks[i:i + batch]
        collection.add(
            ids=[f"{c.doc_id}:{c.index}" for c in part],
            documents=[c.text for c in part],
            embeddings=embeddings[i:i + batch],
            metadatas=[{"doc_id": c.doc_id, "title": docs_by_id[c.doc_id].meta["title"],
                        "start": c.start, "end": c.end, "chunk_index": c.index} for c in part],
        )

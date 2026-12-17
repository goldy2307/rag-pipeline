"""FastAPI app.   Run:  uvicorn api:app --reload      Docs UI:  http://127.0.0.1:8000/docs"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from rag.service import ALLOWED_EMBEDDERS, STRATEGIES, Config, RagService

service: RagService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = RagService()
    service.ensure_index(Config())           # warm the default index so the first request is fast
    yield


app = FastAPI(title="Document RAG API", version="1.0.0", lifespan=lifespan,
              description="Ask questions about the indexed documents. Answers are quoted "
                          "from the source with character spans (start/end) for verification.")
app.add_middleware(CORSMiddleware,
                   allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, examples=["How many days can I work remotely?"])
    k: int = Field(4, ge=1, le=10, description="how many chunks to retrieve")
    embedder: str = Field("hash-char", description=f"one of {ALLOWED_EMBEDDERS}")
    strategy: Literal["fixed", "sentence", "paragraph"] = "fixed"
    size: int = Field(400, ge=50, le=4000)
    overlap: int = Field(60, ge=0)

    @model_validator(mode="after")
    def _check(self):
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        if self.embedder not in ALLOWED_EMBEDDERS:
            raise ValueError(f"embedder must be one of {ALLOWED_EMBEDDERS}")
        return self


class SourceOut(BaseModel):
    doc_id: str
    title: str
    start: int
    end: int
    quote: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    sources: list[SourceOut]
    retrieved_chunks: list[dict]
    config: dict


@app.get("/")
def root():
    return {"name": "Document RAG API", "docs": "/docs", "endpoints": ["/health", "/documents", "/ask"]}


@app.get("/health")
def health():
    return {"status": "ok", "embedders": ALLOWED_EMBEDDERS, "strategies": STRATEGIES}


@app.get("/documents")
def documents():
    return service.documents()


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        return service.ask(req.question, Config(req.embedder, req.strategy, req.size, req.overlap, req.k))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

# Document RAG Pipeline

![tests](https://github.com/goldy2307/rag-pipeline/actions/workflows/tests.yml/badge.svg)

Ingestion, chunking experiments and embedding comparison under a fixed review checklist.
Vectors live in **Chroma**. The query path returns answers with **source spans**, and
decisions about what belongs in the index vs the prompt are logged.

## Stack
Python · Chroma · embedding models · pytest

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ingest.py
pytest
python query.py "your question"
```
Try: `python query.py "What is the hotel cost limit per night in major cities?"`

Run the chunk-size x embedder experiment grid (writes `eval/results.md`):
```bash
python ingest.py --experiment
```

## Web UI (Streamlit): ask questions about your own documents
```bash
streamlit run app.py          # opens http://localhost:8501
```
Upload **PDF, TXT or MD** files in the sidebar and ask questions; answers quote your files with the
page number (PDFs) and highlight the sentence in its original context. Or switch to *Sample documents*.
- **Private per visitor:** each browser session gets its own temporary folder and its own index, so
  one visitor's files never appear in another's answers. *Clear my documents* wipes them.
- **Limits** (in `rag/service.py`): 10 files, 5 MB each, about 1 million characters in total.
  Bad files (corrupt, password-protected, scanned/image-only PDFs, wrong type) are skipped with a
  reason; the good ones still load. Filenames are sanitised so an upload cannot write outside its folder.
- **Not supported:** scanned PDFs (no text layer, there is no OCR), Word/Excel files, images.

Pick the embedding model, chunking strategy, size, overlap and k in the sidebar; the index for each
setting is built the first time you use it. Answers show the cited sentence **highlighted in its
original context** with its `text[start:end]` span, the retrieved chunks, and the decision log.

## API (FastAPI)
```bash
uvicorn api:app --reload      # http://127.0.0.1:8000/docs  (interactive Swagger UI)
```
```bash
curl -X POST http://127.0.0.1:8000/ask -H "content-type: application/json" \
     -d '{"question": "How long is the probation period?", "k": 4}'
```
| Endpoint | Purpose |
|---|---|
| `GET /health` | status and allowed embedders / strategies |
| `GET /documents` | list indexed documents |
| `POST /ask` | `{question, k, embedder, strategy, size, overlap}` -> `{answer, abstained, sources[{doc_id,title,start,end,quote,score}], retrieved_chunks, config}` |

Inputs are validated (422 on bad input). Only the built-in embedders are accepted, so callers cannot
make the server download arbitrary models. Set `CORS_ORIGINS` (comma-separated) to restrict browsers
allowed to call it; the default is `*`.

Both front ends call the same `rag/service.py`, so they always give the same answers. The API
searches the sample documents (or whatever `RAG_DOCS` points to); document upload is in the Streamlit page.

## Deploy
Push the repo to GitHub first, then pick one:

**Streamlit Community Cloud (the web page, with uploads)**
1. Go to share.streamlit.io and sign in with GitHub.
2. *Create app* -> choose your repo, branch `main`, main file `app.py`.
3. Under *Advanced settings* choose Python 3.12, then *Deploy*. You get a public `*.streamlit.app` link.
4. Uploaded files live only on the app's temporary disk. The free tier has limited memory and sleeps
   when idle, and anyone with the link can upload, so keep the limits in `rag/service.py` modest and
   tell users not to upload confidential documents.

**Render (the API)**
1. Go to render.com -> *New* -> *Blueprint* and select your repo. It reads `render.yaml`.
2. Deploy. Your API is at `https://<name>.onrender.com` (docs at `/docs`).
   On the free plan the service sleeps when idle and the first request after that is slow.

Environment variables (all optional): `RAG_DOCS` (documents folder, default `data/docs`),
`RAG_DB` (Chroma folder, default `chroma_db`), `CORS_ORIGINS`, `RAG_ALLOW_ST` (e.g.
`st:all-MiniLM-L6-v2` to allow a neural embedder, needs `sentence-transformers`).
Hosted disks are usually temporary, so the index is rebuilt from `RAG_DOCS` on start-up; this takes
seconds for small document sets.

## How it works
```
files -> loader (split front matter) -> chunker (fixed | sentence | paragraph)
      -> filters (drop short / duplicate, logged) -> REVIEW CHECKLIST (blocks on failure)
      -> embedder -> Chroma (one collection per embedder+chunk config)

question -> embed -> Chroma top-k -> pick best sentences -> answer + source spans
                                   \-> abstain if the question's key words are not in the retrieved text
```
- **Source spans:** every chunk and every cited sentence stores `(doc_id, start, end)` offsets
  into the *original* file, so `text[start:end]` reproduces the quote exactly. Cited sentences are
  expanded to full sentence boundaries, so a chunk cut mid-sentence never yields a fragment.
  Tests verify both.
- **Abstaining:** a raw similarity cutoff cannot tell in-scope from off-topic questions (the score
  ranges overlap for both embedders), so the pipeline checks that the question's content words appear
  in the retrieved text. This refuses "capital of France?" but is only a heuristic: an off-topic
  question that shares words with your documents (e.g. "how many people work at Google?") can still
  get an answer. A neural embedder plus an LLM judge would do better.
- **Review checklist** (`rag/checklist.py`), run on every ingest, a failure stops indexing:
  spans match source, no empty chunks, chunk size bounded, minimum length enforced,
  no duplicates, every document indexed.
- **Index vs prompt decisions** (`logs/decisions.jsonl`, one JSON line each, with a reason):
  front matter is excluded from the index but the title is kept as citation metadata; short and
  duplicate chunks are dropped; instructions and the question are built at query time and never
  embedded; retrieved text goes into the prompt (`build_prompt`) with ids and spans for citation.
- **Embedders:** `hash-word` (hashed word uni/bi-grams) and `hash-char` (hashed character
  3-5-grams) run offline with no downloads. For a neural model:
  `pip install sentence-transformers`, then `python ingest.py --embedder st:all-MiniLM-L6-v2`
  (use the same `--embedder` flag with `query.py`).
- **Answers are extractive** (verbatim sentences from the retrieved chunks), so no LLM or API key
  is needed. `rag/query.py::build_prompt` shows the prompt to hand to an LLM if you add one.

## Evaluation and regression checks
`eval/eval_set.json` holds question -> expected document + expected fact. Metrics: recall@k,
MRR, and span accuracy (the cited span must reproduce its quote and contain the fact).
`tests/test_regression.py` fails if retrieval quality drops below recorded baselines.

Latest results are in [`eval/results.md`](eval/results.md).

## Layout
| Path | Purpose |
|---|---|
| `rag/loaders.py` | Read `.md`/`.txt`/`.pdf` (PDF text and page numbers), split front matter |
| `rag/chunking.py` | Three chunking strategies with source offsets |
| `rag/embeddings.py` | Embedder registry (offline hash models + optional sentence-transformers) |
| `rag/checklist.py` | Fixed review checklist |
| `rag/decisions.py` | Index-vs-prompt decision log |
| `rag/store.py` | Chroma wrapper |
| `rag/ingest.py` / `rag/query.py` | Pipeline and query path |
| `rag/service.py` | Shared service layer (builds indexes on demand, answers questions) |
| `api.py` | FastAPI app |
| `app.py` | Streamlit page |
| `render.yaml`, `Procfile` | Deploy config for the API |
| `rag/evaluation.py` | recall@k, MRR, span accuracy, experiment grid |
| `data/docs/` | Sample corpus (5 fictional policy documents) |
| `tests/` | Chunking, embeddings, checklist, pipeline, regression, API and Streamlit tests |

## Use your own documents
Put `.md` or `.txt` files in a folder, then `python ingest.py --docs my_docs`. Write new
questions in `eval/eval_set.json` and re-run `python ingest.py --experiment` to pick the best
chunking and embedder for *your* data.

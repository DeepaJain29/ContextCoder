# ContextCoder

ContextCoder is a local, repository-aware code-assistance pipeline. It parses a
Python codebase, creates a natural-language summary for each function and
class, indexes those summaries with embeddings, and retrieves the most relevant
source code for a question. A small browser UI is included for searching the
indexed repository.

The checked-in demo data indexes the `requests` repository under
`data/requests`.

## What it does

```text
Repository source
  -> AST parser
  -> function/class summaries
  -> embedding model + FAISS index
  -> semantic retrieval
  -> source snippets in the local UI
```

The broader pipeline also includes planning, retrieval aggregation, and an
optional code-generation stage. The local UI provides reliable semantic
search and source targeting, and, for change/fix/add/update/refactor
requests, a "find this / replace with this" response built from the real
retrieval results. It deliberately never presents placeholder code as a
real answer: replacement code only appears when a real code-generation
backend is configured (see [Enable code generation for change
requests](#enable-code-generation-for-change-requests)); otherwise the UI
says so explicitly and shows exactly how to enable it.

## Project layout

| Path | Purpose |
| --- | --- |
| `parser/` | Extracts functions, methods, and classes using Python ASTs. |
| `summarizer/` | Produces one natural-language summary per extracted entity. |
| `embeddings/` | Embedding backends and FAISS index persistence/search. |
| `planner/` | Converts implementation tasks into an implementation plan and API needs. |
| `retrieval/` | Merges and filters index hits for a planned task. |
| `generator/` | Builds code-generation prompts and calls a generator backend. |
| `contextcoder/webapp.py` | Dependency-free local HTTP server for the browser UI. |
| `contextcoder/static/index.html` | Browser interface. |
| `data/index/` | Persisted FAISS index and metadata. |
| `TEST_QUESTIONS.md` | Prompts for testing the UI. |
| `examples/` | Runnable examples for each pipeline stage. |

## Setup

This project is run directly from its root, so prefix commands with
`PYTHONPATH=.`. Create and activate a virtual environment if you do not already
have one:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy faiss-cpu sentence-transformers torch
```

`sentence-transformers` downloads the BGE model the first time it is used. The
download is large, but is cached locally afterwards.

## Run the browser UI

The repository already contains a real BGE index at `data/index`, so you do not
need to rebuild it merely to search it.

```bash
PYTHONPATH=. python -m contextcoder.webapp --repo-root data/requests
```

Open <http://127.0.0.1:8000> in your browser. Use the result-count menu to
retrieve 3, 5, 10, 15, or 20 matches. Every result reports a path relative to
the indexed repository, such as `requests/src/requests/api.py`.

The UI uses `IIITLogo.png`, `IIITLogo.jpg`, or `IIITLogo0.png` from the project
root—whichever exists first.

Sample questions are in [`TEST_QUESTIONS.md`](TEST_QUESTIONS.md).

## Enable code generation for change requests

For a query containing a change word (add/change/fix/implement/modify/
refactor/remove/replace/update), the UI returns the highest-ranked
retrieval hit as a "find this / replace with this" response: target file,
qualified name, original snippet, generated replacement, instructions, and
a verification command.

By default the UI uses hosted Hugging Face inference with the open
`Qwen/Qwen2.5-Coder-32B-Instruct` model. It does not download or load model
weights locally. It generates a replacement only for the
highest-ranked source snippet and separately lists every retrieved file that
may need review. It never writes to or applies changes in the repository.

```bash
# Hosted Hugging Face generation (the default). Create an HF access token with
# Inference Providers permission, then set it in your terminal. Do not put the
# token in source code or commit it.
export HF_TOKEN="your-hugging-face-token"
PYTHONPATH=. python -m contextcoder.webapp --repo-root data/requests \
  --generator-backend hf-api

# Retrieval-only mode: disable generated replacement code.
PYTHONPATH=. python -m contextcoder.webapp --repo-root data/requests \
  --generator-backend none

# Your own backend: any class with a `name` attribute and a
# `generate(prompt, num_candidates) -> list[str]` method, importable
# with no constructor arguments.
PYTHONPATH=. python -m contextcoder.webapp --repo-root data/requests \
  --generator-backend custom:my_package.my_module:MyBackend
```

`RuleBasedGeneratorBackend` (used elsewhere in the pipeline for offline
dry runs) is never selectable here — it produces placeholder stubs, not
real code, and the UI must never present a placeholder as generated
replacement code.

## Build a real embedding index

Use this after changing `data/function_summaries.json` or after summarizing a
different repository:

```bash
PYTHONPATH=. python examples/example_build_index.py \
  data/function_summaries.json \
  --backend bge \
  --index-dir data/index \
  --query "send an HTTP request"
```

This uses `BAAI/bge-large-en-v1.5`, stores 1024-dimensional vectors in
`data/index/index.faiss`, and saves matching metadata in
`data/index/metadata.json`.

## Index another repository

```bash
# 1. Parse and summarize source code.
PYTHONPATH=. python examples/example_summarize_repo.py /path/to/repository \
  --out data/function_summaries.json

# 2. Embed the summaries and write a searchable index.
PYTHONPATH=. python examples/example_build_index.py data/function_summaries.json \
  --backend bge --index-dir data/index

# 3. Start the UI using the same repository root.
PYTHONPATH=. python -m contextcoder.webapp --repo-root /path/to/repository
```

The default summarizer is rule-based and offline. For model-generated summaries,
pass `--backend hf` to `example_summarize_repo.py` after installing
`transformers` and `torch`.

## Search the index from Python

```python
from contextcoder.embeddings import (
    EmbeddingConfig,
    FaissIndexBuilder,
    SentenceTransformerBackend,
)

backend = SentenceTransformerBackend()
index = FaissIndexBuilder(backend, EmbeddingConfig(embedding_dim=backend.dim))
index.load("data/index")

for result in index.search("how do I send a POST request?", top_k=5):
    print(result)
```

## Other examples

```bash
# Inspect entities extracted from a repository.
PYTHONPATH=. python examples/example_parse_repo.py data/requests

# Run the end-to-end offline demonstration pipeline.
PYTHONPATH=. python examples/example_full_pipeline.py data/requests
```

The full demonstration uses offline rule-based backends for planning and code
generation. They are useful for exercising the flow but are not substitutes for
real language models.

## Test

```bash
PYTHONPATH=. python -m pytest
```

## Notes

- `OfflineHashingBackend` is only a deterministic, dependency-free test/dry-run
  backend. It does not produce semantic embeddings.
- `SentenceTransformerBackend` with BGE is the real embedding backend used by
  the UI and current persisted index.
- The local UI binds to `127.0.0.1` by default, so it is available only on your
  computer.
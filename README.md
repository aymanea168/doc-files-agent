# AI Document Organisation Agent — Build Guide

An autonomous agent that explores a messy file system, understands each document with an LLM,
indexes everything in a vector database, decides where each file belongs using semantic retrieval,
proposes (and after human validation, executes) folder creation, renaming and relocation, and writes
an audit report explaining every decision.

Stack: Python · LangChain v1 · open-source LLM via Ollama · ChromaDB · Sentence-Transformers embeddings · FastAPI · Pandas

---

## 1. Architecture

```mermaid
flowchart LR
    A[Source folder] --> S1[1. Scanner<br/>metadata + SHA-256<br/>pandas]
    S1 --> S2[2. Extractor + LLM analysis<br/>structured output]
    S2 --> S3[3. Chunk + embed<br/>ChromaDB 'documents']
    S3 --> S4[4. Semantic retrieval<br/>similar docs + categories]
    S4 --> S5[5. LLM decision<br/>grounded in evidence]
    S5 --> P[(Action plan<br/>plan.json)]
    P --> H{Human validation<br/>CLI / API}
    H -->|approved| S6[6. Executor<br/>mkdir, rename, move/copy]
    H -->|rejected| P
    S6 --> T[Target folder]
    S1 & S2 & S5 & H & S6 --> L[(Audit log JSONL)]
    L --> S7[7. Audit report<br/>Markdown + CSV]
```

Two ways to drive the same building blocks:

| Mode | Command | When to use |
|---|---|---|
| **Pipeline** (deterministic) | `python cli.py run` | Large volumes; predictable cost and order |
| **Agent** (autonomous) | `python cli.py agent "..."` | Exploratory tasks; the LLM chooses tools itself |

In both modes the LLM can only **propose** file operations. The executor touches the disk only for
approved actions. That approval gate is the core safety boundary of the design.

### Project layout

```
doc-agent/
├── app/
│   ├── config.py        # settings from .env (pydantic-settings)
│   ├── state.py         # Action dataclass, plan store, analysis cache (atomic JSON)
│   ├── scanner.py       # STEP 1  scan + metadata + duplicate detection
│   ├── extractor.py     #         text extraction (pdf, docx, txt, md, csv, xlsx, html, json)
│   ├── llm.py           #         ChatOllama factory
│   ├── analyzer.py      # STEP 2  LLM analysis -> DocumentAnalysis (structured output)
│   ├── vectorstore.py   # STEP 3-4 embeddings, ChromaDB, semantic search
│   ├── classifier.py    # STEP 5  RAG-grounded decision + sanitisation + confidence
│   ├── actions.py       # STEP 6  approval gate, safe execution, undo
│   ├── audit.py         # STEP 7  audit log + report
│   ├── pipeline.py      #         orchestrates steps 1-7 (two-pass)
│   ├── agent.py         #         LangChain tool-calling agent
│   └── api.py           #         FastAPI endpoints
├── cli.py
├── scripts/make_sample_data.py
├── tests/test_actions.py
├── requirements.txt
└── .env.example
```

---

## 2. Setup

**Prerequisites:** Python 3.10+, ~8 GB RAM for a 7B model, and [Ollama](https://ollama.com).

```bash
# 1. Local open-source LLM (choose a model that supports tool calling)
ollama pull qwen2.5:7b-instruct        # alternatives: llama3.1:8b, mistral-nemo
ollama serve                            # if not already running as a service

# 2. Python environment
python -m venv .venv
source .venv/bin/activate               # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configuration
cp .env.example .env

# 4. Sanity checks
pytest -q                               # 8 safety tests, no LLM needed
python scripts/make_sample_data.py      # messy demo folder in data/inbox
python cli.py scan
```

The first run downloads the embedding model (~90 MB) from Hugging Face.

---

## 3. Build it step by step

Build the modules in this order; each one is testable on its own before the next.

### Step 0 — Config and state (`config.py`, `state.py`)
- All parameters live in one `Settings` class, overridable through `DOCAGENT_*` environment variables.
- `Action` is the central object: what the agent *wants* to do (source, category, new name,
  confidence, reasoning) and its lifecycle: `proposed → approved/rejected → executed/failed → undone`.
- `PlanStore` and `AnalysisCache` are JSON files written atomically (write to `.tmp`, then `replace`),
  so a crash never corrupts the plan. Re-proposing an action for the same document replaces the
  pending one, which makes re-runs idempotent.

### Step 1 — Scan (`scanner.py`)
- `rglob` the source folder, skip hidden files, collect metadata into a **pandas DataFrame**
  (size, dates, extension, MIME type, parent folder).
- Compute a **SHA-256** per file. `doc_id = sha256[:16]` identifies a document by its content, so it
  survives renames and moves, and drives caching.
- Exact duplicates fall out for free: `df.duplicated("sha256")`. They are quarantined, never deleted.

### Step 2 — Analyse with the LLM (`extractor.py`, `analyzer.py`)
- Extract text per type (`pypdf`, `python-docx`, `pandas`), truncate to `max_chars_for_llm`.
- Use `llm.with_structured_output(DocumentAnalysis)` so the model returns a validated Pydantic object
  (summary, type, topics, suggested category and filename) instead of free text to parse.
- Small local models sometimes emit bad JSON: the function retries once, then falls back to a
  filename-based analysis marked `Unsorted`, so one bad file never stops the run.

### Step 3 — Embed and index (`vectorstore.py`)
- Split text with `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap), embed with a
  Sentence-Transformers model, store in **ChromaDB** with `doc_id` in each chunk's metadata.
- Cosine space with normalised embeddings. Chroma metadata must be scalars, hence `_clean_metadata`.
- A second collection, **categories**, holds every known folder. It is seeded from folders that already
  exist in the target tree so the agent reuses your structure instead of inventing a parallel one.

### Step 4 — Semantic retrieval (`vectorstore.py`)
- `similar_documents()` searches chunks, then aggregates to the best score **per document**.
- `search_categories()` returns the closest existing categories.
- The query is built from the analysis (type + summary + topics), not raw text, which is more
  robust for long or noisy documents.

### Step 5 — Decide (`classifier.py`)
This is the RAG part: the LLM decides with retrieved evidence in its prompt (neighbours and
their categories, plus the closest existing categories), with explicit rules to prefer existing
categories and stay consistent. After the LLM answers:
- **Sanitisation**: category and filename are cleaned (ASCII, safe characters, no `..`, max depth),
  because LLM output must never be trusted as a file path.
- **Confidence calibration**: `0.7 × LLM self-assessment + 0.3 × agreement with similar documents'
  categories`. A model that is confident but contradicted by its neighbours gets pulled down.

**Why two passes** (`pipeline.py`): pass 1 analyses and indexes *every* document; pass 2 classifies.
Classifying while indexing would leave the first files with no neighbours to learn from. In pass 2,
each decision is fed back (`neighbor_categories[doc_id] = decision.category`), so later documents
converge on the categories chosen earlier.

### Step 6 — Act safely (`actions.py`)
- **Approval policy**: with `REQUIRE_APPROVAL_FOR_ALL=true` (default) every operation waits for a
  human. Otherwise, actions at or above `AUTO_APPROVE_MIN_CONFIDENCE` are auto-approved and the rest
  go to review. Duplicates always need a human.
- **Path containment**: `resolve_destination` resolves the final path and refuses anything outside
  `target_dir`.
- **No overwrite**: name collisions get `_1`, `_2`, ...
- **Copy mode by default**: originals stay untouched until you trust the results; set
  `FILE_OPERATION=move` for real reorganisation.
- **Undo**: each executed action records its operation, so `undo` moves files back or removes copies.

### Step 7 — Audit (`audit.py`)
- Every event (scan, analysis, proposal, approval with reviewer name, folder creation, move, failure,
  undo) is appended to `audit_log.jsonl`.
- `build_report()` produces a Markdown report (summary, categories, low-confidence items, then the
  reasoning behind each decision) and a CSV with the same rows for spreadsheet review.

### Agent mode (`agent.py`)
- Tools exposed to the LLM: `list_documents`, `read_document`, `analyze_and_index`,
  `find_similar_documents`, `find_existing_categories`, `propose_organization`, `show_plan`.
- Built with LangChain v1 `create_agent` (falls back to LangGraph's `create_react_agent` on older
  stacks). The model loops: reason → choose a tool → observe → repeat.
- **There is deliberately no "move file" tool.** The agent can only propose; execution stays behind
  the human gate.
- All file tools are sandboxed to `source_dir`, and the system prompt tells the model to treat
  document content as data. Together these limit prompt injection hidden inside a document.

### API (`api.py`)
FastAPI wraps everything; long pipeline runs execute as background tasks.

---

## 4. Running it

```bash
# Pipeline mode
python cli.py run --limit 50      # analyse, index, propose, write report
python cli.py review              # approve / reject / edit, lowest confidence first
python cli.py execute             # apply approved actions
python cli.py report              # print the audit report
python cli.py undo                # revert executed actions

# Agent mode
python cli.py agent "Organise the Downloads subfolder; keep client documents per client"

# API
python cli.py serve               # Swagger UI at http://127.0.0.1:8000/docs
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | status, model, file mode |
| POST | `/scan` | inventory summary |
| POST | `/runs` · GET `/runs/{id}` | start pipeline in background · poll it |
| POST | `/agent` | run the autonomous agent |
| GET | `/actions?status=proposed` | list the plan |
| POST | `/actions/{id}/approve` | approve, optionally overriding `category` / `new_filename` |
| POST | `/actions/{id}/reject` | reject |
| POST | `/actions/approve-all?min_confidence=0.85` | bulk approve |
| POST | `/actions/execute` · `/actions/undo` | apply · revert |
| GET | `/report` · `/audit` | Markdown report · raw audit events |

---

## 5. Configuration tips

- **Non-English documents**: set `DOCAGENT_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  (or `BAAI/bge-m3`), then `python cli.py reset` and re-run, since vectors from different models aren't comparable.
- **Better decisions**: a larger model (`qwen2.5:14b-instruct`) noticeably improves consistency.
- **Speed**: the analysis cache means re-runs only pay the LLM for new or changed files; `--force` re-analyses.
- `reset` clears the plan, cache and vector index but keeps the audit log.

---

## 6. Testing

`tests/test_actions.py` covers the safety-critical paths without any model: path traversal is
blocked, unapproved actions cannot execute, copies preserve originals, collisions never overwrite,
undo works, duplicates are detected, re-proposals replace pending actions.

To test the full flow without Ollama, monkeypatch `pipeline.analyze_document`,
`pipeline.classify_document` and `vectorstore.get_embeddings` (e.g. with
`langchain_core.embeddings.DeterministicFakeEmbedding`).

---

## 7. Extending the project

- **OCR** for scanned PDFs and images (`pytesseract` or `docling`) in `extractor.py`.
- **Native LangGraph interrupts** (`HumanInTheLoopMiddleware`) if you want approval inside the agent loop rather than in the plan.
- **Evaluation**: hand-label ~100 files and measure category accuracy and the share of decisions humans override; use it to tune the prompt, `k`, and the confidence weights.
- **Learning from reviewers**: when a human overrides a category, store it as a few-shot example for future prompts.
- **Near-duplicate detection** with embedding similarity (> 0.97), not just exact hashes.
- **Scale**: batch embeddings, process files in parallel workers, and swap Chroma for a server deployment (Chroma server, Qdrant, pgvector).
- **Watch mode** with `watchdog` to classify new files as they arrive.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` on port 11434 | Start Ollama: `ollama serve` |
| Agent never calls tools | Use a tool-calling model (qwen2.5, llama3.1); avoid base/non-instruct models |
| Many `Unsorted` results | Model too small or text extraction empty; check `inventory.csv` and the `chars` field in the cache |
| Categories inconsistent | Seed `target_dir` with your desired top-level folders before running |
| Changed embedding model, odd results | `python cli.py reset`, then re-run |
